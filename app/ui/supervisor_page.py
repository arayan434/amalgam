"""Сторінка Stage 4 Центру уваги (AI-Супервізор), системних подій, Batch API та WAL-бекапів."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from nicegui import ui

from app.core.exceptions import AmalgamError
from app.services.workspace_service import ProjectCardDTO, WorkspaceService
from app.ui.supervisor_audit_panel import (
    _build_finding_deep_link,
    _handle_deep_audit_click,
    _handle_unlock_breaker,
    _navigate_to,
    _render_audit_section,
    _SupervisorPageState,
)
from app.ui.supervisor_events_panel import (
    _EVENT_LEVEL_OPTIONS,
    _render_critical_alerts_list,
    _render_events_list,
    _render_events_section,
    _resolve_event_and_refresh,
)
from app.ui.supervisor_ops_panel import _render_background_operations_section
from app.ui.theme import (
    build_page_shell,
    clear_pinned_project_if_matches,
    get_pinned_project,
    render_circuit_breaker_banner,
    render_empty_state,
)


def _resolve_initial_audit_project_id(
    route_project_id: int | None,
    projects: list[ProjectCardDTO],
    pinned_project_id: int | None,
) -> int | None:
    """Визначає початковий проєкт для глибокого аудиту за маршрутом або закріпленням."""
    if route_project_id is not None:
        return route_project_id
    if pinned_project_id is not None and any(p.id == pinned_project_id for p in projects):
        return pinned_project_id
    return projects[0].id if projects else None


def _normalize_event_level_filter(raw_level: str | None) -> str:
    """Нормалізує query-параметр фільтра рівня подій до канонічного ключа селектора."""
    cleaned = str(raw_level or "all").strip().lower()
    lookup = {key.lower(): key for key in _EVENT_LEVEL_OPTIONS}
    return lookup.get(cleaned, "all")


def _render_missing_project(project_id: int, message: str) -> None:
    """Рендерить коректний порожній стан, якщо запитаний проєкт не знайдено."""
    clear_pinned_project_if_matches(project_id)
    build_page_shell(
        page_title=f"Проєкт #{project_id} не знайдено",
        active_nav="supervisor",
        project_id=None,
        project_title=None,
    )
    render_empty_state(
        icon="warning",
        title="Проєкт не знайдено",
        subtitle=message,
        action_label="До списку проєктів",
        on_action=_navigate_to("/"),
    )


def _render_scope_filter_card(
    projects: list[ProjectCardDTO],
    state: _SupervisorPageState,
    on_scope_change: Callable[[int | None], Any],
) -> None:
    """Рендерить компактний фільтр проєкту на єдиній сторінці Супервізора."""
    options: dict[int, str] = {0: "Усі проєкти"}
    for item in projects:
        options[item.id] = item.title

    initial_val = state.scope_project_id if state.scope_project_id in options else 0
    with (
        ui.card().classes("amalgam-card !min-h-0 w-full p-4"),
        ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"),
    ):
        with ui.row().classes("items-center gap-2"):
            ui.icon("filter_alt", size="20px")
            ui.label("Фільтр центру уваги").classes("text-sm font-semibold")
        ui.select(
            options=options,
            value=initial_val,
            label="Проєкт",
            on_change=lambda e: on_scope_change(
                None if e.value in (None, 0, "0") else int(e.value)
            ),
        ).classes("min-w-[260px]")


async def _render_supervisor_view(
    service: WorkspaceService,
    project_id: int | None,
    *,
    initial_level: str | None = None,
) -> None:
    """Будує сторінку Центру уваги (AI-Супервізора) для всіх проєктів або одного проєкту."""
    project: ProjectCardDTO | None = None
    if project_id is not None:
        try:
            project = await asyncio.to_thread(service.get_project_card, project_id)
        except AmalgamError as exc:
            _render_missing_project(project_id, str(exc))
            return

    page_title = (
        f"Супервізор проєкту: {project.title}"
        if project is not None
        else "Центр уваги (Супервізор)"
    )
    build_page_shell(
        page_title=page_title,
        active_nav="supervisor",
        project_id=project_id,
        project_title=project.title if project is not None else None,
    )

    projects = [] if project_id is not None else await asyncio.to_thread(service.list_project_cards)
    pinned = get_pinned_project()
    state = _SupervisorPageState(
        scope_project_id=project_id,
        selected_audit_project_id=_resolve_initial_audit_project_id(
            project_id,
            projects,
            pinned[0] if pinned is not None else None,
        ),
        event_level_filter=_normalize_event_level_filter(initial_level),
    )

    batches_refresh_holder: list[Callable[[], Any]] = []
    audit_select_holder: list[ui.select | None] = [None]

    @ui.refreshable
    async def breaker_area() -> None:
        target_id = state.scope_project_id
        if target_id is None:
            return
        try:
            target_card = await asyncio.to_thread(service.get_project_card, target_id)
        except AmalgamError:
            return
        if target_card.circuit_breaker_tripped:
            pid = target_card.id

            async def _unlock_banner() -> None:
                await _handle_unlock_breaker(
                    service,
                    pid,
                    None,
                    refresh_events_and_alerts,
                )

            render_circuit_breaker_banner(
                project_title=target_card.title,
                on_unlock=_unlock_banner,
            )

    @ui.refreshable
    async def critical_area() -> None:
        await _render_critical_alerts_list(
            service, state.scope_project_id, refresh_events_and_alerts
        )

    @ui.refreshable
    async def events_area() -> None:
        await _render_events_list(
            service, state.scope_project_id, state, refresh_events_and_alerts
        )

    def refresh_events_and_alerts() -> None:
        breaker_area.refresh()
        critical_area.refresh()
        events_area.refresh()

    def _on_scope_change(selected_scope: int | None) -> None:
        state.scope_project_id = selected_scope
        if selected_scope is not None:
            state.selected_audit_project_id = selected_scope
            audit_select = audit_select_holder[0]
            if audit_select is not None and not audit_select.is_deleted:
                audit_select.set_value(selected_scope)
        breaker_area.refresh()
        critical_area.refresh()
        events_area.refresh()
        for refresh_batches in batches_refresh_holder:
            refresh_batches()

    with ui.column().classes("w-full max-w-6xl gap-6"):
        if project_id is None and projects:
            _render_scope_filter_card(projects, state, _on_scope_change)

        await breaker_area()

        with ui.card().classes("amalgam-card w-full p-5 gap-4"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("error", size="24px")
                ui.html("Критичні сповіщення", tag="h2").classes("text-lg font-semibold m-0")
            await critical_area()

        audit_select_holder[0] = _render_audit_section(
            service, project_id, projects, state, refresh_events_and_alerts
        )
        await _render_events_section(
            state, events_area, refresh_events_and_alerts
        )
        batches_refresh_holder.append(
            await _render_background_operations_section(
                service,
                lambda: state.scope_project_id,
                refresh_events_and_alerts,
            )
        )


def register_supervisor_page(service: WorkspaceService) -> None:
    """Реєструє маршрути Центру уваги (Супервізора) в NiceGUI."""

    @ui.page("/supervisor")
    async def _global_supervisor_page(level: str | None = None) -> None:
        await _render_supervisor_view(service, None, initial_level=level)

    @ui.page("/project/{project_id}/supervisor")
    async def _project_supervisor_page(project_id: int) -> None:
        await _render_supervisor_view(service, project_id)


__all__: list[str] = [
    "register_supervisor_page",
    "_build_finding_deep_link",
    "_resolve_event_and_refresh",
    "_handle_deep_audit_click",
    "_handle_unlock_breaker",
    "_resolve_initial_audit_project_id",
    "_normalize_event_level_filter",
]
