"""Реєстрація всіх сторінок NiceGUI та точка запуску Web UI / окремого вікна."""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from nicegui import app, ui
from nicegui.storage import Storage
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import cookie_parser
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError
from app.services.workspace_service import WorkspaceService
from app.ui.dashboard import register_dashboard_page
from app.ui.glossary_page import register_glossary_page
from app.ui.import_export import register_import_export_page
from app.ui.reader import register_reader_page
from app.ui.settings_page import register_settings_page
from app.ui.supervisor_page import register_supervisor_page
from app.ui.theme import set_header_alerts_provider

DEFAULT_WINDOW_SIZE: tuple[int, int] = (1280, 860)
MIN_WINDOW_SIZE: tuple[int, int] = (960, 640)
_AUTH_COOKIE_NAME: str = "amalgam_auth"
_AUTH_COOKIE_MAX_AGE: int = 86400
_FORBIDDEN_HOST_CHARS: frozenset[str] = frozenset({"@", "/", "\\", "?", "#"})

_REGISTERED_SHUTDOWN_HANDLER: Any | None = None
_SECURITY_MIDDLEWARE_REGISTERED: bool = False


class _SecurityMiddlewareState:
    """Зберігає актуальну політику безпеки для ідемпотентно підключеного middleware."""

    def __init__(self) -> None:
        self.is_loopback: bool = True
        self.auth_token: str = ""


_SECURITY_STATE = _SecurityMiddlewareState()


def _is_valid_port(port_str: str) -> bool:
    """Перевіряє, що рядок порту містить лише ASCII-цифри у діапазоні 1..65535."""
    if not port_str or not port_str.isascii() or not port_str.isdigit():
        return False
    port = int(port_str)
    return 1 <= port <= 65535


def _extract_hostname(raw: str) -> str:
    """Суворо витягує хост із Host/netloc; повертає '' для некоректних значень."""
    value = raw.strip()
    if not value:
        return ""
    if any(
        ch.isspace() or ord(ch) < 32 or ord(ch) == 127 or ch in _FORBIDDEN_HOST_CHARS
        for ch in value
    ):
        return ""

    if value.startswith("["):
        end = value.find("]")
        if end == -1:
            return ""
        inner = value[1:end]
        rest = value[end + 1 :]
        if rest and (not rest.startswith(":") or not _is_valid_port(rest[1:])):
            return ""
        try:
            addr = ipaddress.ip_address(inner)
        except ValueError:
            return ""
        if not isinstance(addr, ipaddress.IPv6Address):
            return ""
        return inner.lower()

    if "[" in value or "]" in value:
        return ""

    if ":" in value:
        if value.count(":") > 1:
            try:
                addr = ipaddress.ip_address(value)
            except ValueError:
                return ""
            if not isinstance(addr, ipaddress.IPv6Address):
                return ""
            return value.lower()
        host_part, port_str = value.split(":", 1)
        if not host_part or not _is_valid_port(port_str):
            return ""
        return host_part.lower()

    return value.lower()


def _is_origin_allowed(
    origin_header: str,
    *,
    host_header: str,
    is_loopback: bool,
) -> bool:
    """Перевіряє, чи дозволений заголовок Origin для поточного режиму прив'язки."""
    parsed = urlparse(origin_header.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    origin_host = _extract_hostname(parsed.netloc)
    if not origin_host:
        return False
    if is_loopback:
        return _is_loopback_host(origin_host)
    expected_host = _extract_hostname(host_header)
    return bool(expected_host) and origin_host == expected_host


def _is_loopback_host(host: str) -> bool:
    """Повертає True лише для localhost, 127.0.0.1, ::1 та інших loopback IP."""
    hostname = _extract_hostname(host)
    if not hostname:
        return False
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _read_auth_token(settings: Settings | None = None) -> str:
    cfg = settings or get_settings()
    secret = cfg.app_auth_token
    if secret is None:
        return ""
    return secret.get_secret_value().strip()


def validate_web_ui_binding(host: str, settings: Settings | None = None) -> bool:
    """Перевіряє безпечність прив'язки Web UI; повертає True для loopback-адрес."""
    is_loopback = _is_loopback_host(host)
    token = _read_auth_token(settings)
    if not is_loopback and not token:
        raise ConfigurationError(
            f"Запуск Web UI на не-loopback адресі '{host}' без APP_AUTH_TOKEN заборонено. "
            "Встановіть APP_AUTH_TOKEN або використовуйте APP_HOST=127.0.0.1."
        )
    return is_loopback


def _compute_auth_cookie_value(token: str) -> str:
    return hmac.new(token.encode("utf-8"), b"amalgam_auth_v1", hashlib.sha256).hexdigest()


def _is_request_authorized(
    headers: Headers,
    cookies: dict[str, str],
    token: str,
) -> tuple[bool, bool]:
    """Перевіряє токен у заголовках/Basic/cookie; повертає (authorized, should_set_cookie)."""
    x_token = headers.get("x-amalgam-token", "").strip()
    if x_token and hmac.compare_digest(x_token, token):
        return True, True

    auth_header = headers.get("authorization", "").strip()
    if auth_header:
        scheme, _, credentials = auth_header.partition(" ")
        scheme_lower = scheme.lower()
        credentials = credentials.strip()
        if scheme_lower == "bearer" and credentials:
            if hmac.compare_digest(credentials, token):
                return True, True
        elif scheme_lower == "basic" and credentials:
            try:
                decoded = base64.b64decode(credentials, validate=True).decode("utf-8")
            except (ValueError, UnicodeDecodeError):
                decoded = ""
            if ":" in decoded:
                _, password = decoded.split(":", 1)
                if hmac.compare_digest(password, token):
                    return True, True

    cookie_val = cookies.get(_AUTH_COOKIE_NAME, "").strip()
    if cookie_val and hmac.compare_digest(cookie_val, _compute_auth_cookie_value(token)):
        return True, False

    return False, False


def _is_https_scope(scope: Scope, headers: Headers) -> bool:
    """Визначає, чи надійшов запит через HTTPS (напряму або за реверс-проксі)."""
    if str(scope.get("scheme", "")).lower() == "https":
        return True
    forwarded_proto = headers.get("x-forwarded-proto", "").split(",", 1)[0].strip().lower()
    return forwarded_proto == "https"


def _build_auth_cookie_header(token: str, *, secure: bool) -> str:
    """Формує значення заголовка Set-Cookie для сесійної автентифікації Amalgam."""
    cookie_value = _compute_auth_cookie_value(token)
    header = (
        f"{_AUTH_COOKIE_NAME}={cookie_value}; Path=/; HttpOnly; SameSite=Lax; "
        f"Max-Age={_AUTH_COOKIE_MAX_AGE}"
    )
    if secure:
        header += "; Secure"
    return header


async def _reject_connection(
    scope: Scope,
    receive: Receive,
    send: Send,
    *,
    status_code: int,
    detail: str,
    extra_headers: dict[str, str] | None = None,
) -> None:
    """Відхиляє HTTP-запит JSON-відповіддю або закриває WebSocket із кодом 1008."""
    if scope["type"] == "websocket":
        await send({"type": "websocket.close", "code": 1008})
        return
    response = JSONResponse(
        {"detail": detail},
        status_code=status_code,
        headers=extra_headers,
    )
    await response(scope, receive, send)


class LocalhostSecurityMiddleware:
    """Чистий ASGI-middleware: захист від DNS-rebinding, чужого Origin і APP_AUTH_TOKEN."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        is_loopback: bool | None = None,
        auth_token: str | None = None,
    ) -> None:
        self.app = app
        self._is_loopback_override = is_loopback
        self._auth_token_override = auth_token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope_type = scope["type"]
        if scope_type not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        is_loopback = (
            _SECURITY_STATE.is_loopback
            if self._is_loopback_override is None
            else self._is_loopback_override
        )
        auth_token = (
            _SECURITY_STATE.auth_token
            if self._auth_token_override is None
            else self._auth_token_override
        )

        headers = Headers(scope=scope)
        host_header = headers.get("host", "")

        if is_loopback and not _is_loopback_host(host_header):
            await _reject_connection(
                scope,
                receive,
                send,
                status_code=403,
                detail="Доступ дозволено лише через локальну адресу (Host).",
            )
            return

        origin_header = headers.get("origin")
        if (
            origin_header is not None
            and origin_header.strip()
            and not _is_origin_allowed(
                origin_header,
                host_header=host_header,
                is_loopback=is_loopback,
            )
        ):
            detail = (
                "Заборонений Origin для локального інтерфейсу."
                if is_loopback
                else "Заборонений Origin."
            )
            await _reject_connection(
                scope,
                receive,
                send,
                status_code=403,
                detail=detail,
            )
            return

        should_set_cookie = False
        if auth_token:
            raw_cookie = headers.get("cookie", "")
            cookies = cookie_parser(raw_cookie) if raw_cookie else {}
            authorized, should_set_cookie = _is_request_authorized(
                headers,
                cookies,
                auth_token,
            )
            if not authorized:
                await _reject_connection(
                    scope,
                    receive,
                    send,
                    status_code=401,
                    detail="Потрібна автентифікація (APP_AUTH_TOKEN).",
                    extra_headers={"WWW-Authenticate": 'Basic realm="Amalgam"'},
                )
                return

        if scope_type == "websocket":
            await self.app(scope, receive, send)
            return

        is_secure = _is_https_scope(scope, headers)

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                resp_headers = MutableHeaders(scope=message)
                resp_headers.setdefault("X-Content-Type-Options", "nosniff")
                resp_headers.setdefault("X-Frame-Options", "DENY")
                resp_headers.setdefault("Referrer-Policy", "no-referrer")
                if should_set_cookie and auth_token:
                    resp_headers.append(
                        "Set-Cookie",
                        _build_auth_cookie_header(auth_token, secure=is_secure),
                    )
            await send(message)

        await self.app(scope, receive, send_wrapper)


def _configure_security_middleware(host: str, settings: Settings | None = None) -> None:
    """Оновлює політику безпеки та ідемпотентно реєструє middleware на nicegui.app."""
    global _SECURITY_MIDDLEWARE_REGISTERED
    is_loopback = validate_web_ui_binding(host, settings)
    _SECURITY_STATE.is_loopback = is_loopback
    _SECURITY_STATE.auth_token = _read_auth_token(settings)
    if not _SECURITY_MIDDLEWARE_REGISTERED:
        already_present = any(
            m.cls is LocalhostSecurityMiddleware
            for m in getattr(app, "user_middleware", [])
        )
        if not already_present:
            app.add_middleware(LocalhostSecurityMiddleware)
        _SECURITY_MIDDLEWARE_REGISTERED = True


def register_all_pages(service: WorkspaceService | None = None) -> WorkspaceService:
    """Реєструє всі маршрути Web UI на базі єдиного WorkspaceService."""
    workspace_service = service or WorkspaceService()
    set_header_alerts_provider(workspace_service.get_unresolved_alert_counts)
    register_dashboard_page(workspace_service)
    register_settings_page(workspace_service)
    register_reader_page(workspace_service)
    register_glossary_page(workspace_service)
    register_import_export_page(workspace_service)
    register_supervisor_page(workspace_service)
    return workspace_service


def configure_native_window() -> None:
    """Налаштовує параметри окремого десктопного вікна pywebview."""
    app.native.window_args["resizable"] = True
    app.native.window_args["min_size"] = MIN_WINDOW_SIZE
    app.native.settings["ALLOW_DOWNLOADS"] = True


def _configure_nicegui_storage(storage_path: Path | None = None) -> Path:
    """Задає шлях сховища NiceGUI у директорії даних замість кореня проєкту."""
    default_path = (get_settings().resolved_data_dir / ".nicegui").resolve()
    if storage_path is not None:
        resolved = storage_path.resolve()
        os.environ["NICEGUI_STORAGE_PATH"] = str(resolved)
    else:
        os.environ.setdefault("NICEGUI_STORAGE_PATH", str(default_path))

    effective_path = Path(os.environ["NICEGUI_STORAGE_PATH"]).resolve()
    effective_path.mkdir(parents=True, exist_ok=True)
    Storage.path = effective_path

    general_storage = getattr(app.storage, "_general", None)
    if general_storage is not None and hasattr(general_storage, "filepath"):
        general_storage.filepath = effective_path / "storage-general.json"
    return effective_path


def _register_shutdown_hook(on_shutdown: Callable[[], Any] | None) -> None:
    """Реєструє обробник завершення без дублювання при повторному запуску."""
    global _REGISTERED_SHUTDOWN_HANDLER
    handlers = getattr(app, "_shutdown_handlers", None)
    if (
        _REGISTERED_SHUTDOWN_HANDLER is not None
        and isinstance(handlers, list)
        and _REGISTERED_SHUTDOWN_HANDLER in handlers
    ):
        handlers.remove(_REGISTERED_SHUTDOWN_HANDLER)
        _REGISTERED_SHUTDOWN_HANDLER = None

    if on_shutdown is None:
        return

    before_count = len(handlers) if isinstance(handlers, list) else 0
    app.on_shutdown(on_shutdown)
    if isinstance(handlers, list) and len(handlers) > before_count:
        _REGISTERED_SHUTDOWN_HANDLER = handlers[-1]
    else:
        _REGISTERED_SHUTDOWN_HANDLER = on_shutdown


def run_web_ui(
    *,
    host: str,
    port: int | None = None,
    show: bool = False,
    native: bool = False,
    window_size: tuple[int, int] = DEFAULT_WINDOW_SIZE,
    service: WorkspaceService | None = None,
    storage_path: Path | None = None,
    on_shutdown: Callable[[], Any] | None = None,
    settings: Settings | None = None,
) -> None:
    """Реєструє сторінки та запускає NiceGUI у браузері або як окреме вікно."""
    cfg = settings or get_settings()
    validate_web_ui_binding(host, cfg)
    _configure_security_middleware(host, cfg)
    _configure_nicegui_storage(storage_path)
    _register_shutdown_hook(on_shutdown)
    register_all_pages(service)
    if native:
        configure_native_window()
        ui.run(
            host=host,
            port=port,
            title="Amalgam",
            language="uk",
            native=True,
            window_size=window_size,
            show=False,
            reload=False,
            show_welcome_message=False,
            log_config=None,
        )
        return

    ui.run(
        host=host,
        port=port,
        title="Amalgam",
        language="uk",
        native=False,
        show=show,
        reload=False,
        show_welcome_message=False,
        log_config=None,
    )
