"""Централізоване налаштування логування Amalgam у консоль і ротований файл без секретів."""

from __future__ import annotations

import logging
import re
import sys
import threading
from collections.abc import Callable, Sequence
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import TracebackType
from typing import Any

from app.core.config import Settings, get_settings

LOG_FORMAT: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
DEFAULT_LOG_TAIL_BYTES: int = 262_144

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z_-]{8,}"), "[REDACTED]"),
    (re.compile(r"sk-[0-9A-Za-z_-]{8,}"), "[REDACTED]"),
    (re.compile(r"nvapi-[0-9A-Za-z_-]{8,}"), "[REDACTED]"),
    (re.compile(r"(?i)(Bearer\s+)\S+"), r"\1[REDACTED]"),
    (
        re.compile(
            r"(?i)\b(api[_-]?key|x-goog-api-key|x-api-key|authorization|"
            r"access_token|auth_token|token|password|secret)\s*([=:])\s*\S+"
        ),
        r"\1\2[REDACTED]",
    ),
    (re.compile(r"(?i)([?&](?:key|api_key|token)=)[^&\s'\"]+"), r"\1[REDACTED]"),
)

_THIRD_PARTY_PROPAGATE_LOGGERS: tuple[str, ...] = (
    "nicegui",
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
    "apscheduler",
    "httpx",
    "LiteLLM",
)

_ACTIVE_FILE_HANDLER: RotatingFileHandler | None = None
_HOOKS_INSTALLED: bool = False
_IN_EXCEPTHOOK: bool = False
_REAL_BASIC_CONFIG = logging.basicConfig
_ORIGINAL_SYS_EXCEPTHOOK = sys.excepthook
_ORIGINAL_THREADING_EXCEPTHOOK = threading.excepthook


def collect_configured_secrets(settings: Settings) -> tuple[str, ...]:
    """Збирає налаштовані API-ключі для гарантованого маскування в журналі логів."""
    secrets: list[str] = []
    for candidate in (
        settings.gemini_api_key,
        settings.anthropic_api_key,
        settings.openai_api_key,
        settings.openrouter_api_key,
        settings.nvidia_nim_api_key,
    ):
        if candidate is None:
            continue
        raw = candidate.get_secret_value().strip()
        if len(raw) >= 6:
            secrets.append(raw)
    return tuple(dict.fromkeys(secrets))


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Маскує API-ключі, токени та відомі секрети в тексті логів і трасувань."""
    if not text:
        return text
    masked = text
    for secret in extra_secrets:
        if len(secret) >= 6 and secret in masked:
            masked = masked.replace(secret, "[REDACTED]")
    for pattern, replacement in _SECRET_PATTERNS:
        masked = pattern.sub(replacement, masked)
    return masked


class RedactingFormatter(logging.Formatter):
    """Форматер логів, що маскує секрети у повідомленнях і traceback перед записом."""

    def __init__(
        self,
        fmt: str = LOG_FORMAT,
        datefmt: str = LOG_DATE_FORMAT,
        *,
        extra_secrets: Sequence[str] = (),
    ) -> None:
        super().__init__(fmt=fmt, datefmt=datefmt)
        self._extra_secrets: tuple[str, ...] = tuple(extra_secrets)

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        return redact_secrets(rendered, self._extra_secrets)


def _close_active_file_handler() -> None:
    """Закриває попередній файловий обробник журналу Amalgam без втрати буфера."""
    global _ACTIVE_FILE_HANDLER
    if _ACTIVE_FILE_HANDLER is None:
        return
    root_logger = logging.getLogger()
    if _ACTIVE_FILE_HANDLER in root_logger.handlers:
        root_logger.removeHandler(_ACTIVE_FILE_HANDLER)
    try:
        _ACTIVE_FILE_HANDLER.close()
    except OSError:
        logging.getLogger(__name__).debug(
            "Не вдалося закрити попередній файл логів.",
            exc_info=True,
        )
    finally:
        _ACTIVE_FILE_HANDLER = None


def _normalize_third_party_loggers() -> None:
    """Вмикає передачу подій NiceGUI, Uvicorn, APScheduler, httpx і LiteLLM у кореневий журнал."""
    for logger_name in _THIRD_PARTY_PROPAGATE_LOGGERS:
        ext_logger = logging.getLogger(logger_name)
        ext_logger.handlers.clear()
        ext_logger.propagate = True


def _install_exception_hooks() -> None:
    """Реєструє перехоплювачі необроблених винятків головного та фонових потоків."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return

    crash_logger = logging.getLogger("amalgam.uncaught")

    def _sys_hook(
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_tb: TracebackType | None,
    ) -> None:
        global _IN_EXCEPTHOOK
        if not issubclass(exc_type, KeyboardInterrupt) and not _IN_EXCEPTHOOK:
            _IN_EXCEPTHOOK = True
            try:
                crash_logger.critical(
                    "Необроблений виняток у головному потоці",
                    exc_info=(exc_type, exc_value, exc_tb),
                )
            finally:
                _IN_EXCEPTHOOK = False
        _ORIGINAL_SYS_EXCEPTHOOK(exc_type, exc_value, exc_tb)

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        global _IN_EXCEPTHOOK
        if (
            args.exc_type is not KeyboardInterrupt
            and args.exc_value is not None
            and not _IN_EXCEPTHOOK
        ):
            _IN_EXCEPTHOOK = True
            try:
                thread_name = args.thread.name if args.thread is not None else "unknown"
                crash_logger.critical(
                    "Необроблений виняток у фоновому потоці '%s'",
                    thread_name,
                    exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
                )
            finally:
                _IN_EXCEPTHOOK = False
        _ORIGINAL_THREADING_EXCEPTHOOK(args)

    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook
    _HOOKS_INSTALLED = True


def configure_logging(
    settings: Settings | None = None,
    *,
    level: int = logging.INFO,
    basic_config_fn: Callable[..., Any] | None = None,
    install_hooks: bool = True,
) -> Path:
    """Налаштовує централізоване логування у консоль та ротований файл data/logs/amalgam.log."""
    global _ACTIVE_FILE_HANDLER
    active_settings = settings or get_settings()
    active_settings.logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = active_settings.log_file_path

    secrets = collect_configured_secrets(active_settings)
    formatter = RedactingFormatter(extra_secrets=secrets)

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=active_settings.log_max_bytes,
        backupCount=active_settings.log_backup_count,
        encoding="utf-8",
        delay=True,
    )
    file_handler.setFormatter(formatter)

    config_impl = basic_config_fn or logging.basicConfig
    is_real_basic_config = config_impl is _REAL_BASIC_CONFIG
    if is_real_basic_config:
        _close_active_file_handler()

    config_impl(
        level=level,
        format=LOG_FORMAT,
        handlers=[console_handler, file_handler],
        force=True,
    )

    if is_real_basic_config:
        _ACTIVE_FILE_HANDLER = file_handler
        logging.captureWarnings(True)
        _normalize_third_party_loggers()
        if install_hooks:
            _install_exception_hooks()

    return log_path


def count_rotated_log_files(log_path: Path) -> int:
    """Підраховує кількість файлів журналу (основний + ротовані копії)."""
    parent = log_path.parent
    if not parent.is_dir():
        return 0
    prefix = f"{log_path.name}."
    count = 1 if log_path.is_file() else 0
    for item in parent.iterdir():
        if item.is_file() and item.name.startswith(prefix):
            count += 1
    return count


def read_log_tail(
    log_path: Path,
    *,
    max_lines: int = 200,
    max_bytes: int = DEFAULT_LOG_TAIL_BYTES,
    extra_secrets: Sequence[str] = (),
) -> list[str]:
    """Безпечно зчитує останні рядки файлу журналу з обмеженням пам'яті та маскуванням секретів."""
    if max_lines <= 0 or not log_path.is_file():
        return []

    file_size = log_path.stat().st_size
    if file_size == 0:
        return []

    with log_path.open("rb") as handle:
        if file_size > max_bytes:
            handle.seek(-max_bytes, 2)
            raw_bytes = handle.read(max_bytes)
            # Відкидаємо обрізаний перший рядок при зсуві з середини файлу
            newline_pos = raw_bytes.find(b"\n")
            if newline_pos != -1:
                raw_bytes = raw_bytes[newline_pos + 1 :]
        else:
            raw_bytes = handle.read()

    decoded = raw_bytes.decode("utf-8", errors="replace")
    lines = [redact_secrets(line, extra_secrets) for line in decoded.splitlines()]
    return lines[-max_lines:]


__all__ = [
    "DEFAULT_LOG_TAIL_BYTES",
    "LOG_DATE_FORMAT",
    "LOG_FORMAT",
    "RedactingFormatter",
    "collect_configured_secrets",
    "configure_logging",
    "count_rotated_log_files",
    "read_log_tail",
    "redact_secrets",
]
