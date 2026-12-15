"""Реєстрація всіх сторінок NiceGUI та точка запуску Web UI / окремого вікна."""

from __future__ import annotations

from nicegui import app, ui

from app.services.workspace_service import WorkspaceService
from app.ui.dashboard import register_dashboard_page
from app.ui.glossary_page import register_glossary_page
from app.ui.import_export import register_import_export_page
from app.ui.reader import register_reader_page
from app.ui.settings_page import register_settings_page
from app.ui.supervisor_page import register_supervisor_page

DEFAULT_WINDOW_SIZE: tuple[int, int] = (1280, 860)
MIN_WINDOW_SIZE: tuple[int, int] = (960, 640)


def register_all_pages(service: WorkspaceService | None = None) -> WorkspaceService:
    """Реєструє всі маршрути Web UI на базі єдиного WorkspaceService."""
    workspace_service = service or WorkspaceService()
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


def run_web_ui(
    *,
    host: str,
    port: int,
    show: bool = False,
    native: bool = False,
    window_size: tuple[int, int] = DEFAULT_WINDOW_SIZE,
    service: WorkspaceService | None = None,
) -> None:
    """Реєструє сторінки та запускає NiceGUI у браузері або як окреме вікно."""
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
    )
