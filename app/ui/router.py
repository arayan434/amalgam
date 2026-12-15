"""Реєстрація всіх сторінок NiceGUI та точка запуску локального Web UI."""

from __future__ import annotations

from nicegui import ui

from app.services.workspace_service import WorkspaceService
from app.ui.dashboard import register_dashboard_page
from app.ui.glossary_page import register_glossary_page
from app.ui.import_export import register_import_export_page
from app.ui.reader import register_reader_page
from app.ui.settings_page import register_settings_page
from app.ui.supervisor_page import register_supervisor_page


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


def run_web_ui(
    *,
    host: str,
    port: int,
    show: bool = False,
    service: WorkspaceService | None = None,
) -> None:
    """Реєструє сторінки та запускає локальний сервер NiceGUI."""
    register_all_pages(service)
    ui.run(
        host=host,
        port=port,
        title="Amalgam",
        language="uk",
        show=show,
        reload=False,
        show_welcome_message=False,
    )
