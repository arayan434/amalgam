"""Панель критичних сповіщень та стрічки системних подій Супервізора."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from nicegui import events, ui

from app.core.exceptions import AmalgamError
from app.db.models import EventLevel
from app.services.workspace_service import SystemEventDTO, WorkspaceService
from app.ui.supervisor_audit_panel import _navigate_to, _render_badge, _SupervisorPageState
from app.ui.theme import render_empty_state, render_partial_error_card

_EVENT_LEVEL_OPTIONS: dict[str, str] = {
    "all": "Усі рівні",
    EventLevel.CRITICAL.value: "Критичні (CRITICAL)",
    EventLevel.WARNING.value: "Попередження (WARNING)",
    EventLevel.INFO.value: "Інформація (INFO)",
}

_EVENT_META: dict[EventLevel, tuple[str, str, str]] = {
    EventLevel.CRITICAL: ("Критично", "error", "amalgam-badge-error"),
    EventLevel.WARNING: ("Попередження", "warning", "amalgam-badge-translated"),
    EventLevel.INFO: ("Інформація", "info", "amalgam-badge-extracted"),
}


async def _resolve_event_and_refresh(
    service: WorkspaceService,
    event_id: int,
    refresh_events: Callable[[], Any],
) -> None:
    """Позначає системну подію вирішеною у фоновому потоці та оновлює секції подій."""
    try:
        await asyncio.to_thread(service.resolve_system_event, event_id)
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return
    ui.notify("Системну подію позначено як вирішену.", type="positive")
    refresh_events()


def _render_critical_banner_card(
    service: WorkspaceService,
    evt: SystemEventDTO,
    refresh_events: Callable[[], Any],
) -> None:
    """Рендерить контрастну картку невирішеного критичного сповіщення."""
    timestamp = evt.created_at.strftime("%Y-%m-%d %H:%M")
    with ui.row().classes(
        "amalgam-critical-banner w-full items-center justify-between gap-4 flex-wrap"
    ):
        with ui.row().classes("items-start gap-3 flex-1 min-w-[260px]"):
            ui.icon("error", size="26px")
            with ui.column().classes("gap-1"):
                with ui.row().classes("items-center gap-2 flex-wrap"):
                    _render_badge(
                        icon="error",
                        text=f"Критично · {evt.category}",
                        badge_cls="amalgam-badge-error",
                    )
                    ui.label(timestamp).classes("text-xs opacity-80")
                ui.label(evt.message).classes("text-sm font-medium")
        with ui.row().classes("items-center gap-2 flex-wrap"):
            if evt.deep_link:
                ui.button(
                    "Перейти до проблеми",
                    icon="link",
                    on_click=_navigate_to(evt.deep_link),
                ).classes("min-h-[36px]")
            ui.button(
                "Позначити вирішеним",
                icon="check_circle",
                on_click=lambda eid=evt.id: _resolve_event_and_refresh(
                    service, eid, refresh_events
                ),
            ).props("outline").classes("min-h-[36px]")


async def _render_critical_alerts_list(
    service: WorkspaceService,
    project_id: int | None,
    refresh_events: Callable[[], Any],
) -> None:
    """Рендерить блок невирішених критичних сповіщень Супервізора."""
    try:
        events_list = await asyncio.to_thread(service.get_unresolved_critical_events, project_id)
    except AmalgamError as exc:
        render_partial_error_card(
            title="Не вдалося завантажити критичні сповіщення",
            message=str(exc),
            on_retry=refresh_events,
        )
        return

    if not events_list:
        with ui.row().classes(
            "w-full items-center gap-2 p-3 rounded-lg border "
            "border-[var(--amalgam-border-subtle)] bg-[var(--amalgam-success-bg)] "
            "text-[var(--amalgam-success-text)]"
        ):
            ui.icon("check_circle", size="20px")
            ui.label("Активних критичних сповіщень немає.").classes("text-sm font-medium")
        return

    with ui.column().classes("w-full gap-3"):
        for evt in events_list:
            _render_critical_banner_card(service, evt, refresh_events)


def _render_event_card(
    service: WorkspaceService,
    evt: SystemEventDTO,
    refresh_events: Callable[[], Any],
) -> None:
    """Рендерить картку системної події у стрічці Супервізора."""
    level_label, level_icon, level_cls = _EVENT_META.get(
        evt.level,
        ("Інформація", "info", "amalgam-badge-extracted"),
    )
    timestamp = evt.created_at.strftime("%Y-%m-%d %H:%M")

    with ui.row().classes(
        "w-full items-center justify-between gap-4 flex-wrap p-4 rounded-lg "
        "border border-[var(--amalgam-border-subtle)] bg-[var(--amalgam-surface-alt)]"
    ):
        with ui.column().classes("gap-1 flex-1 min-w-[260px]"):
            with ui.row().classes("items-center gap-2 flex-wrap"):
                _render_badge(icon=level_icon, text=level_label, badge_cls=level_cls)
                if evt.is_resolved:
                    _render_badge(
                        icon="check_circle",
                        text="Вирішено",
                        badge_cls="amalgam-badge-edited",
                    )
                else:
                    _render_badge(
                        icon="warning",
                        text="Активна",
                        badge_cls="amalgam-badge-new",
                    )
                ui.label(evt.category).classes(
                    "text-xs font-semibold uppercase text-[var(--amalgam-text-muted)]"
                )
                ui.label(timestamp).classes("text-xs text-[var(--amalgam-text-muted)]")
            ui.label(evt.message).classes("text-sm")

        with ui.row().classes("items-center gap-2 flex-wrap"):
            if evt.deep_link:
                ui.button(
                    "Перейти до проблеми",
                    icon="link",
                    on_click=_navigate_to(evt.deep_link),
                ).props("flat dense").classes("min-h-[36px]")
            if not evt.is_resolved:
                ui.button(
                    "Позначити вирішеним",
                    icon="check_circle",
                    on_click=lambda eid=evt.id: _resolve_event_and_refresh(
                        service, eid, refresh_events
                    ),
                ).props("outline dense").classes("min-h-[36px]")


async def _render_events_list(
    service: WorkspaceService,
    project_id: int | None,
    state: _SupervisorPageState,
    refresh_events: Callable[[], Any],
) -> None:
    """Завантажує у фоновому потоці та рендерить відфільтрований список системних подій."""
    selected_level = (
        EventLevel(state.event_level_filter) if state.event_level_filter != "all" else None
    )
    try:
        events_list = await asyncio.to_thread(
            service.list_system_events,
            project_id,
            level=selected_level,
            unresolved_only=state.unresolved_only,
            limit=100,
        )
    except AmalgamError as exc:
        render_partial_error_card(
            title="Не вдалося завантажити системні події",
            message=str(exc),
            on_retry=refresh_events,
        )
        return

    if not events_list:
        render_empty_state(
            icon="fact_check",
            title="Подій не знайдено",
            subtitle="За вибраними фільтрами системних подій немає.",
        )
        return

    with ui.column().classes("w-full gap-3"):
        for evt in events_list:
            _render_event_card(service, evt, refresh_events)


async def _render_events_section(
    state: _SupervisorPageState,
    events_area: Callable[[], Any],
    refresh_all_events: Callable[[], Any],
) -> None:
    """Рендерить секцію стрічки системних подій з фільтрами рівня та статусу."""

    def _on_level_change(e: events.ValueChangeEventArguments) -> None:
        state.event_level_filter = str(e.value or "all")
        refresh_all_events()

    def _on_unresolved_change(e: events.ValueChangeEventArguments) -> None:
        state.unresolved_only = bool(e.value)
        refresh_all_events()

    with ui.card().classes("amalgam-card w-full p-5 gap-4"):
        with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("fact_check", size="24px")
                ui.html("Стрічка системних подій", tag="h2").classes(
                    "text-lg font-semibold m-0"
                )
            ui.button(
                "Оновити",
                icon="sync",
                on_click=refresh_all_events,
            ).props("flat dense").classes("min-h-[36px]")

        with ui.row().classes("w-full items-center gap-4 flex-wrap"):
            ui.select(
                options=_EVENT_LEVEL_OPTIONS,
                value=state.event_level_filter,
                label="Рівень критичності",
                on_change=_on_level_change,
            ).classes("min-w-[240px]")
            ui.switch(
                "Тільки невирішені",
                value=state.unresolved_only,
                on_change=_on_unresolved_change,
            )

        await events_area()
