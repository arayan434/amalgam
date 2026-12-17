"""Реєстрація всіх сторінок NiceGUI та точка запуску Web UI / окремого вікна."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nicegui import app, ui
from nicegui.storage import Storage

from app.core.config import get_settings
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

_REGISTERED_SHUTDOWN_HANDLER: Any | None = None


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
) -> None:
    """Реєструє сторінки та запускає NiceGUI у браузері або як окреме вікно."""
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
