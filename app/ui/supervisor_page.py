"""Сторінка Stage 4 Центру уваги (AI-Супервізор), системних подій, Batch API та WAL-бекапів."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from nicegui import events, ui

from app.core.exceptions import AmalgamError
from app.db.models import EventLevel
from app.services.workspace_service import (
    BackupInfo,
    BatchJobDTO,
    ProjectCardDTO,
    SupervisorAuditReport,
    SupervisorFinding,
    SystemEventDTO,
    WorkspaceService,
)
from app.ui.theme import (
    build_page_shell,
    clear_pinned_project_if_matches,
    get_pinned_project,
    render_empty_state,
    safe_notify,
)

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

_FINDING_SEVERITY_META: dict[str, tuple[str, str, str]] = {
    "critical": ("Критично", "error", "amalgam-badge-error"),
    "warning": ("Попередження", "warning", "amalgam-badge-translated"),
    "info": ("Інформація", "info", "amalgam-badge-extracted"),
}

_SUGGESTED_ACTION_LABELS: dict[str, str] = {
    "targeted_reedit": "Рекомендовано точкову перередактуру",
    "confirm_term": "Підтвердити термін у глосарії",
    "manual_review": "Потрібна ручна перевірка",
    "unlock_breaker": "Розблокувати конвеєр",
    "none": "Додаткова дія не потрібна",
}

_BATCH_STATUS_META: dict[str, tuple[str, str, str]] = {
    "submitted": ("Надіслано", "sync", "amalgam-badge-extracted"),
    "in_progress": ("Виконується", "sync", "amalgam-badge-translated"),
    "completed": ("Завершено", "check_circle", "amalgam-badge-edited"),
    "failed": ("Помилка", "error", "amalgam-badge-error"),
    "cancelled": ("Скасовано", "cancel", "amalgam-badge-new"),
}

_ACTIVE_BATCH_STATES: frozenset[str] = frozenset({"submitted", "in_progress"})


@dataclass(slots=True)
class _SupervisorPageState:
    """Локальний стан сторінки Супервізора та фонових операцій."""

    scope_project_id: int | None = None
    selected_audit_project_id: int | None = None
    use_llm_audit: bool = True
    audit_report: SupervisorAuditReport | None = None
    event_level_filter: str = "all"
    unresolved_only: bool = True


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


def _render_badge(*, icon: str, text: str, badge_cls: str) -> None:
    """Рендерить бейдж із Material-іконкою та текстовою міткою (WCAG 2.2)."""
    with ui.element("span").classes(f"amalgam-badge {badge_cls}"):
        ui.icon(icon, size="15px")
        ui.label(text)


def _navigate_to(target: str) -> Callable[[], None]:
    """Повертає обробник переходу на внутрішній маршрут."""

    def _go() -> None:
        ui.navigate.to(target)

    return _go


def _close_dialog(dialog: ui.dialog) -> None:
    """Закриває модальний діалог і видаляє його з DOM NiceGUI."""
    if not dialog.is_deleted:
        dialog.close()
        dialog.delete()


def _bind_dialog_cleanup(dialog: ui.dialog) -> None:
    """Гарантує видалення діалогу при закритті (Esc або клік зовні)."""
    dialog.on("hide", lambda: dialog.delete() if not dialog.is_deleted else None)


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
    events_list = await asyncio.to_thread(service.get_unresolved_critical_events, project_id)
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


async def _handle_deep_audit_click(
    service: WorkspaceService,
    state: _SupervisorPageState,
    fixed_project_id: int | None,
    audit_btn: ui.button,
    refresh_audit: Callable[[], Any],
) -> None:
    """Запускає глибокий аудит проєкту у фоновому потоці без блокування UI."""
    target_project_id = (
        fixed_project_id if fixed_project_id is not None else state.selected_audit_project_id
    )
    if target_project_id is None:
        safe_notify(audit_btn, "Оберіть проєкт для запуску глибокого аудиту.", type="warning")
        return

    audit_btn.disable()
    try:
        report = await asyncio.to_thread(
            service.run_deep_audit,
            target_project_id,
            use_llm=state.use_llm_audit,
        )
    except AmalgamError as exc:
        safe_notify(audit_btn, str(exc), type="negative")
        return
    finally:
        with contextlib.suppress(RuntimeError):
            audit_btn.enable()

    state.audit_report = report
    try:
        refresh_audit()
    except RuntimeError:
        return
    safe_notify(
        audit_btn,
        f"Глибокий аудит завершено (знахідок: {len(report.findings)}).",
        type="positive",
    )


def _build_finding_deep_link(project_id: int | None, finding: SupervisorFinding) -> str:
    """Формує Deep Link для знахідки Супервізора або повертає наявний."""
    if finding.deep_link:
        return finding.deep_link
    if project_id is None:
        return ""
    if finding.suggested_action == "confirm_term" and finding.term_id is not None:
        return f"/project/{project_id}/glossary?term_id={finding.term_id}"
    if finding.chapter_id is not None:
        base = f"/project/{project_id}/reader/{finding.chapter_id}"
        if finding.paragraph_index is not None:
            return f"{base}?paragraph={finding.paragraph_index}"
        return base
    return ""


async def _handle_unlock_breaker(
    service: WorkspaceService,
    project_id: int,
    unlock_btn: ui.button,
    refresh_after: Callable[[], Any],
) -> None:
    """Розблоковує circuit breaker конвеєра у фоновому потоці."""
    unlock_btn.disable()
    try:
        await asyncio.to_thread(service.unlock_circuit_breaker, project_id)
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return
    finally:
        unlock_btn.enable()
    ui.notify("Запобіжник конвеєра розблоковано.", type="positive")
    refresh_after()


def _open_confirm_term_dialog(
    service: WorkspaceService,
    finding: SupervisorFinding,
    refresh_after: Callable[[], Any],
) -> None:
    """Відкриває модальний діалог затвердження терміна глосарію за знахідкою Супервізора."""
    if finding.term_id is None:
        return
    term_id = finding.term_id
    with ui.dialog() as dialog, ui.card().classes("w-full max-w-md p-5 gap-3"):
        _bind_dialog_cleanup(dialog)
        ui.label("Підтвердження терміна глосарію").classes("text-lg font-bold")
        ui.label(finding.title).classes("text-sm font-semibold")
        ui.label(finding.summary).classes("text-sm text-[var(--amalgam-text-muted)]")
        translated_input = ui.input(
            label="Уточнений переклад (необов'язково)",
            placeholder="Залиште порожнім, щоб затвердити поточний варіант",
        ).classes("w-full")

        async def _submit() -> None:
            override = str(translated_input.value or "").strip() or None
            confirm_btn.disable()
            try:
                await asyncio.to_thread(
                    service.confirm_glossary_term,
                    term_id,
                    translated_term=override,
                )
            except AmalgamError as exc:
                ui.notify(str(exc), type="negative")
                return
            finally:
                confirm_btn.enable()
            _close_dialog(dialog)
            refresh_after()
            ui.notify("Термін глосарію затверджено.", type="positive")

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Скасувати", on_click=lambda: _close_dialog(dialog)).props("flat")
            confirm_btn = ui.button(
                "Підтвердити термін",
                icon="check_circle",
                color="positive",
            ).classes("min-h-[38px]")
        confirm_btn.on_click(_submit)
    dialog.open()


def _open_targeted_reedit_dialog(
    service: WorkspaceService,
    finding: SupervisorFinding,
) -> None:
    """Відкриває модальний діалог запуску точкової перередактури глави."""
    if finding.chapter_id is None:
        return
    chapter_id = finding.chapter_id
    default_directive = f"{finding.title}: {finding.summary}".strip()

    with ui.dialog() as dialog, ui.card().classes("w-full max-w-lg p-5 gap-3"):
        _bind_dialog_cleanup(dialog)
        ui.label("Точкова перередактура глави").classes("text-lg font-bold")
        ui.label(finding.title).classes("text-sm font-medium text-[var(--amalgam-text-muted)]")
        directive_input = ui.textarea(
            label="Директива для редактора (Етап 3)",
            value=default_directive,
        ).classes("w-full")
        force_checkbox = ui.checkbox("Перезаписати главу з ручною правкою", value=False)

        async def _submit() -> None:
            directive = str(directive_input.value or "").strip()
            if not directive:
                ui.notify("Вкажіть директиву для перередактури.", type="warning")
                return
            submit_btn.disable()
            try:
                await asyncio.to_thread(
                    service.request_targeted_reedit,
                    chapter_id,
                    directive=directive,
                    force_overwrite=bool(force_checkbox.value),
                )
            except AmalgamError as exc:
                ui.notify(str(exc), type="negative")
                return
            finally:
                submit_btn.enable()
            _close_dialog(dialog)
            ui.notify("Главу успішно відправлено та перередаговано.", type="positive")

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Скасувати", on_click=lambda: _close_dialog(dialog)).props("flat")
            submit_btn = ui.button(
                "Запустити перередактуру",
                icon="auto_fix_high",
                color="primary",
            ).classes("min-h-[38px]")
        submit_btn.on_click(_submit)
    dialog.open()


def _render_finding_actions(
    service: WorkspaceService,
    finding: SupervisorFinding,
    project_id: int | None,
    refresh_after: Callable[[], Any],
) -> None:
    """Рендерить контекстні кнопки дій відповідно до suggested_action знахідки."""
    target_link = _build_finding_deep_link(project_id, finding)
    action = finding.suggested_action

    with ui.row().classes("items-center gap-2 flex-wrap mt-1"):
        if action == "unlock_breaker":
            if project_id is not None:
                unlock_btn = ui.button(
                    "Розблокувати конвеєр",
                    icon="lock_open",
                    color="warning",
                ).props("dense").classes("min-h-[34px]")
                unlock_btn.on_click(
                    lambda pid=project_id, b=unlock_btn: _handle_unlock_breaker(
                        service, pid, b, refresh_after
                    )
                )
            if target_link:
                ui.button(
                    "Перейти до проблеми",
                    icon="link",
                    on_click=_navigate_to(target_link),
                ).props("flat dense").classes("min-h-[34px]")
            return

        if action == "confirm_term":
            if finding.term_id is not None:
                ui.button(
                    "Підтвердити термін",
                    icon="check_circle",
                    color="positive",
                    on_click=lambda f=finding: _open_confirm_term_dialog(
                        service, f, refresh_after
                    ),
                ).props("dense").classes("min-h-[34px]")
            if target_link:
                ui.button(
                    "Відкрити в глосарії",
                    icon="menu_book",
                    on_click=_navigate_to(target_link),
                ).props("outline dense").classes("min-h-[34px]")
            return

        if action == "targeted_reedit":
            if finding.chapter_id is not None:
                ui.button(
                    "Точкова перередактура",
                    icon="auto_fix_high",
                    color="primary",
                    on_click=lambda f=finding: _open_targeted_reedit_dialog(service, f),
                ).props("dense").classes("min-h-[34px]")
            if target_link:
                ui.button(
                    "Відкрити в читалці",
                    icon="menu_book",
                    on_click=_navigate_to(target_link),
                ).props("outline dense").classes("min-h-[34px]")
            return

        if action == "manual_review":
            if target_link:
                ui.button(
                    "Перевірити вручну",
                    icon="open_in_new",
                    on_click=_navigate_to(target_link),
                ).props("outline dense").classes("min-h-[34px]")
            if finding.chapter_id is not None:
                ui.button(
                    "Точкова перередактура",
                    icon="auto_fix_high",
                    on_click=lambda f=finding: _open_targeted_reedit_dialog(service, f),
                ).props("flat dense").classes("min-h-[34px]")
            return

        if target_link:
            ui.button(
                "Перейти до проблеми",
                icon="link",
                on_click=_navigate_to(target_link),
            ).props("flat dense").classes("min-h-[34px]")


def _render_finding_card(
    service: WorkspaceService,
    finding: SupervisorFinding,
    project_id: int | None,
    refresh_after: Callable[[], Any],
) -> None:
    """Рендерить картку окремої знахідки AI-Супервізора з Deep Link та діями."""
    sev_label, sev_icon, sev_cls = _FINDING_SEVERITY_META.get(
        finding.severity,
        ("Інформація", "info", "amalgam-badge-extracted"),
    )
    action_hint = _SUGGESTED_ACTION_LABELS.get(
        finding.suggested_action,
        finding.suggested_action,
    )
    with ui.column().classes(
        "w-full p-4 rounded-lg border border-[var(--amalgam-border-subtle)] "
        "bg-[var(--amalgam-surface-alt)] gap-2"
    ):
        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
            with ui.row().classes("items-center gap-2 flex-wrap"):
                _render_badge(icon=sev_icon, text=sev_label, badge_cls=sev_cls)
                ui.label(finding.category).classes(
                    "text-xs font-semibold uppercase text-[var(--amalgam-text-muted)]"
                )
            ui.label(action_hint).classes("text-xs text-[var(--amalgam-text-muted)]")

        ui.label(finding.title).classes("text-sm font-semibold")
        ui.label(finding.summary).classes("text-sm text-[var(--amalgam-text-muted)]")

        _render_finding_actions(service, finding, project_id, refresh_after)


def _render_audit_report_content(
    service: WorkspaceService,
    report: SupervisorAuditReport | None,
    refresh_after: Callable[[], Any],
) -> None:
    """Рендерить підсумок і згруповані знахідки глибокого аудиту."""
    if report is None:
        render_empty_state(
            icon="manage_search",
            title="Аудит ще не виконувався",
            subtitle=(
                "Натисніть «Глибокий аудит», щоб проаналізувати прапорці перекладу, "
                "системні події та непідтверджені терміни."
            ),
        )
        return

    mode_icon = "auto_fix_high" if report.used_llm else "fact_check"
    mode_label = "LLM-аудит" if report.used_llm else "Детермінований офлайн-аудит"
    mode_cls = "amalgam-badge-extracted" if report.used_llm else "amalgam-badge-new"

    with ui.column().classes(
        "w-full p-4 rounded-lg border border-[var(--amalgam-border-subtle)] gap-2"
    ):
        with ui.row().classes("items-center justify-between gap-3 flex-wrap"):
            _render_badge(icon=mode_icon, text=mode_label, badge_cls=mode_cls)
            ui.label(
                f"Прапорців: {report.total_flags_analyzed} · "
                f"Подій: {report.unresolved_events_analyzed} · "
                f"Знахідок: {len(report.findings)}"
            ).classes("text-xs text-[var(--amalgam-text-muted)]")
        ui.label(report.summary).classes("text-sm font-medium")

    if not report.findings:
        render_empty_state(
            icon="check_circle",
            title="Проблем не виявлено",
            subtitle="За результатами аудиту критичних або підозрілих знахідок немає.",
        )
        return

    for severity_key in ("critical", "warning", "info"):
        grouped = [item for item in report.findings if item.severity == severity_key]
        if not grouped:
            continue
        sev_label, sev_icon, sev_cls = _FINDING_SEVERITY_META[severity_key]
        with ui.column().classes("w-full gap-2"):
            with ui.row().classes("items-center gap-2"):
                _render_badge(
                    icon=sev_icon,
                    text=f"{sev_label} ({len(grouped)})",
                    badge_cls=sev_cls,
                )
            for finding in grouped:
                _render_finding_card(service, finding, report.project_id, refresh_after)


def _render_audit_project_picker(
    project_id: int | None,
    projects: list[ProjectCardDTO],
    state: _SupervisorPageState,
) -> ui.select | None:
    """Рендерить вибір проєкту для аудиту або фіксує поточний проєкт."""
    if project_id is not None:
        state.selected_audit_project_id = project_id
        return None
    if not projects:
        ui.label("Створіть проєкт, щоб запускати глибокий аудит.").classes(
            "text-sm text-[var(--amalgam-text-muted)]"
        )
        return None

    options = {p.id: p.title for p in projects}
    if state.selected_audit_project_id not in options:
        state.selected_audit_project_id = projects[0].id
    return ui.select(
        options=options,
        value=state.selected_audit_project_id,
        label="Проєкт для аудиту",
        on_change=lambda e: setattr(
            state,
            "selected_audit_project_id",
            int(e.value) if e.value is not None else None,
        ),
    ).classes("min-w-[260px]")


def _render_audit_section(
    service: WorkspaceService,
    project_id: int | None,
    projects: list[ProjectCardDTO],
    state: _SupervisorPageState,
    refresh_events_and_alerts: Callable[[], Any],
) -> ui.select | None:
    """Рендерить секцію глибокого аудиту AI-Супервізора."""
    audit_project_select: ui.select | None = None
    with ui.card().classes("amalgam-card w-full p-5 gap-4"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("manage_search", size="24px")
            ui.html("Глибокий аудит (AI-Супервізор)", tag="h2").classes(
                "text-lg font-semibold m-0"
            )

        @ui.refreshable
        def audit_results_area() -> None:
            _render_audit_report_content(
                service, state.audit_report, refresh_events_and_alerts
            )

        with ui.row().classes("w-full items-center gap-4 flex-wrap"):
            audit_project_select = _render_audit_project_picker(project_id, projects, state)
            ui.switch(
                "Використовувати LLM-аудит (якщо налаштована модель)",
                value=state.use_llm_audit,
                on_change=lambda e: setattr(state, "use_llm_audit", bool(e.value)),
            )
            audit_btn = ui.button("Глибокий аудит", icon="manage_search").classes("min-h-[40px]")
            if project_id is None and not projects:
                audit_btn.disable()
            audit_btn.on_click(
                lambda: _handle_deep_audit_click(
                    service, state, project_id, audit_btn, audit_results_area.refresh
                )
            )

        ui.separator().classes("my-1")
        audit_results_area()
    return audit_project_select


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
    events_list = await asyncio.to_thread(
        service.list_system_events,
        project_id,
        level=selected_level,
        unresolved_only=state.unresolved_only,
        limit=100,
    )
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
    service: WorkspaceService,
    project_id: int | None,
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


async def _handle_poll_batches(
    service: WorkspaceService,
    poll_btn: ui.button,
    refresh_batches_and_events: Callable[[], Any],
) -> None:
    """Опитує активні Batch API завдання у фоновому потоці."""
    poll_btn.disable()
    try:
        polled = await asyncio.to_thread(service.poll_active_batches)
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return
    finally:
        poll_btn.enable()

    refresh_batches_and_events()
    ui.notify(f"Опитування завершено. Перевірено завдань: {len(polled)}.", type="positive")


async def _handle_cancel_batch(
    service: WorkspaceService,
    batch_job_id: int,
    cancel_btn: ui.button,
    refresh_batches_and_events: Callable[[], Any],
) -> None:
    """Скасовує активне Batch-завдання у фоновому потоці."""
    cancel_btn.disable()
    try:
        await asyncio.to_thread(service.cancel_batch_job, batch_job_id)
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return
    finally:
        cancel_btn.enable()

    refresh_batches_and_events()
    ui.notify(f"Batch-завдання #{batch_job_id} скасовано.", type="info")


def _render_batch_job_card(
    service: WorkspaceService,
    job: BatchJobDTO,
    refresh_batches_and_events: Callable[[], Any],
) -> None:
    """Рендерить картку окремого Batch API завдання."""
    status_label, status_icon, status_cls = _BATCH_STATUS_META.get(
        job.status,
        (job.status, "info", "amalgam-badge-new"),
    )
    timestamp = job.created_at.strftime("%Y-%m-%d %H:%M")

    with ui.row().classes(
        "w-full items-center justify-between gap-4 flex-wrap p-3 rounded-lg "
        "border border-[var(--amalgam-border-subtle)] bg-[var(--amalgam-surface-alt)]"
    ):
        with ui.column().classes("gap-1 flex-1 min-w-[240px]"):
            with ui.row().classes("items-center gap-2 flex-wrap"):
                _render_badge(icon=status_icon, text=status_label, badge_cls=status_cls)
                ui.label(f"{job.provider} · {job.stage}").classes("text-sm font-semibold")
                ui.label(timestamp).classes("text-xs text-[var(--amalgam-text-muted)]")
            ui.label(
                f"ID: {job.external_batch_id} · Глав у пакеті: {len(job.chapter_ids)}"
            ).classes("text-xs text-[var(--amalgam-text-muted)] break-all")

        if job.status in _ACTIVE_BATCH_STATES:
            cancel_btn = ui.button("Скасувати", icon="cancel", color="negative").props(
                "outline dense"
            ).classes("min-h-[34px]")
            cancel_btn.on_click(
                lambda jid=job.id, b=cancel_btn: _handle_cancel_batch(
                    service, jid, b, refresh_batches_and_events
                )
            )


async def _render_batch_jobs_list(
    service: WorkspaceService,
    project_id: int | None,
    refresh_batches_and_events: Callable[[], Any],
) -> None:
    """Рендерить список фонових Batch-завдань."""
    jobs = await asyncio.to_thread(service.list_batch_jobs, project_id)
    if not jobs:
        render_empty_state(
            icon="sync",
            title="Batch-завдання відсутні",
            subtitle="Активних або завершених пакетних завдань Batch API ще немає.",
        )
        return

    with ui.column().classes("w-full gap-2"):
        for job in jobs:
            _render_batch_job_card(service, job, refresh_batches_and_events)


async def _handle_create_backup(
    service: WorkspaceService,
    backup_btn: ui.button,
    refresh_backups: Callable[[], Any],
) -> None:
    """Створює гарячий WAL-бекап у фоновому потоці."""
    backup_btn.disable()
    try:
        info = await asyncio.to_thread(service.create_backup)
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return
    finally:
        backup_btn.enable()

    refresh_backups()
    ui.notify(f"Резервну копію створено: {info.filename}", type="positive")


def _open_restore_backup_dialog(
    service: WorkspaceService,
    backup: BackupInfo,
    refresh_after_restore: Callable[[], Any],
) -> None:
    """Відкриває діалог підтвердження відновлення бази даних із бекапу."""
    with ui.dialog() as dialog, ui.card().classes("w-full max-w-md p-5 gap-3"):
        _bind_dialog_cleanup(dialog)
        with ui.row().classes("items-center gap-2"):
            ui.icon("warning", size="24px")
            ui.label("Підтвердження відновлення БД").classes("text-lg font-bold")
        ui.label(
            f"Відновити базу даних із файлу «{backup.filename}»? "
            "Поточний стан БД буде перезаписано даними цієї копії."
        ).classes("text-sm text-[var(--amalgam-text-muted)]")

        async def _confirm_restore() -> None:
            confirm_btn.disable()
            try:
                await asyncio.to_thread(service.restore_backup, backup.filename)
            except AmalgamError as exc:
                ui.notify(str(exc), type="negative")
                return
            finally:
                confirm_btn.enable()
            _close_dialog(dialog)
            refresh_after_restore()
            ui.notify(f"Базу даних відновлено з «{backup.filename}».", type="positive")

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Скасувати", on_click=lambda: _close_dialog(dialog)).props("flat")
            confirm_btn = ui.button(
                "Відновити",
                icon="restore",
                color="negative",
            ).classes("min-h-[38px]")
        confirm_btn.on_click(_confirm_restore)
    dialog.open()


def _render_backup_row(
    service: WorkspaceService,
    backup: BackupInfo,
    refresh_after_restore: Callable[[], Any],
) -> None:
    """Рендерить картку окремої резервної копії SQLite WAL."""
    size_kb = max(1, backup.size_bytes // 1024)
    timestamp = backup.created_at.strftime("%Y-%m-%d %H:%M:%S")
    with ui.row().classes(
        "w-full items-center justify-between gap-4 flex-wrap p-3 rounded-lg "
        "border border-[var(--amalgam-border-subtle)] bg-[var(--amalgam-surface-alt)]"
    ):
        with ui.column().classes("gap-1 flex-1 min-w-[220px]"):
            ui.label(backup.filename).classes("text-sm font-semibold break-all")
            ui.label(f"Розмір: {size_kb} КБ · Створено: {timestamp}").classes(
                "text-xs text-[var(--amalgam-text-muted)]"
            )
        ui.button(
            "Відновити",
            icon="restore",
            on_click=lambda b=backup: _open_restore_backup_dialog(
                service, b, refresh_after_restore
            ),
        ).props("outline dense").classes("min-h-[34px]")


async def _render_backups_list(
    service: WorkspaceService,
    refresh_after_restore: Callable[[], Any],
) -> None:
    """Рендерить список резервних копій БД SQLite WAL."""
    backups = await asyncio.to_thread(service.list_backups)
    if not backups:
        render_empty_state(
            icon="backup",
            title="Резервні копії відсутні",
            subtitle="Натисніть «Створити бекап зараз», щоб виконати гарячу копію бази даних.",
        )
        return

    with ui.column().classes("w-full gap-2"):
        for backup in backups:
            _render_backup_row(service, backup, refresh_after_restore)


async def _render_batches_card(
    service: WorkspaceService,
    get_project_id: Callable[[], int | None],
    refresh_all: Callable[[], Any],
) -> Callable[[], Any]:
    """Рендерить картку фонових завдань Batch API та повертає колбек оновлення списку."""
    with ui.card().classes("amalgam-card flex-1 min-w-[320px] p-5 gap-4"):
        with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("sync", size="24px")
                ui.html("Batch API завдання", tag="h2").classes("text-lg font-semibold m-0")

            @ui.refreshable
            async def batches_area() -> None:
                await _render_batch_jobs_list(
                    service,
                    get_project_id(),
                    lambda: (batches_area.refresh(), refresh_all()),
                )

            poll_btn = ui.button("Опитати батчі зараз", icon="sync").classes("min-h-[38px]")
            poll_btn.on_click(
                lambda: _handle_poll_batches(
                    service,
                    poll_btn,
                    lambda: (batches_area.refresh(), refresh_all()),
                )
            )

        await batches_area()
    return batches_area.refresh


async def _render_backups_card(
    service: WorkspaceService,
    refresh_all: Callable[[], Any],
) -> None:
    """Рендерить картку створення та відновлення WAL-бекапів БД."""
    with ui.card().classes("amalgam-card flex-1 min-w-[320px] p-5 gap-4"):
        with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("backup", size="24px")
                ui.html("WAL-бекапи БД", tag="h2").classes("text-lg font-semibold m-0")

            @ui.refreshable
            async def backups_area() -> None:
                await _render_backups_list(
                    service,
                    lambda: (backups_area.refresh(), refresh_all()),
                )

            backup_btn = ui.button(
                "Створити бекап зараз",
                icon="backup",
            ).classes("min-h-[38px]")
            backup_btn.on_click(
                lambda: _handle_create_backup(service, backup_btn, backups_area.refresh)
            )

        await backups_area()


async def _render_background_operations_section(
    service: WorkspaceService,
    get_project_id: Callable[[], int | None],
    refresh_all: Callable[[], Any],
) -> Callable[[], Any]:
    """Рендерить секцію фонових операцій: Batch API та WAL-бекапи."""
    with ui.row().classes("w-full gap-6 items-start flex-wrap"):
        batches_refresh = await _render_batches_card(service, get_project_id, refresh_all)
        await _render_backups_card(service, refresh_all)
    return batches_refresh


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


def _normalize_event_level_filter(raw_level: str | None) -> str:
    """Нормалізує query-параметр фільтра рівня подій до канонічного ключа селектора."""
    cleaned = str(raw_level or "all").strip().lower()
    lookup = {key.lower(): key for key in _EVENT_LEVEL_OPTIONS}
    return lookup.get(cleaned, "all")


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
        critical_area.refresh()
        events_area.refresh()

    def _on_scope_change(selected_scope: int | None) -> None:
        state.scope_project_id = selected_scope
        if selected_scope is not None:
            state.selected_audit_project_id = selected_scope
            audit_select = audit_select_holder[0]
            if audit_select is not None and not audit_select.is_deleted:
                audit_select.set_value(selected_scope)
        critical_area.refresh()
        events_area.refresh()
        for refresh_batches in batches_refresh_holder:
            refresh_batches()

    with ui.column().classes("w-full max-w-6xl gap-6"):
        if project_id is None and projects:
            _render_scope_filter_card(projects, state, _on_scope_change)

        with ui.card().classes("amalgam-card w-full p-5 gap-4"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("error", size="24px")
                ui.html("Критичні сповіщення", tag="h2").classes("text-lg font-semibold m-0")
            await critical_area()

        audit_select_holder[0] = _render_audit_section(
            service, project_id, projects, state, refresh_events_and_alerts
        )
        await _render_events_section(
            service, state.scope_project_id, state, events_area, refresh_events_and_alerts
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
