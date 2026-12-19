"""Секція глибокого аудиту AI-Супервізора, знахідок та спільних помічників сторінки."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from nicegui import ui

from app.core.exceptions import AmalgamError
from app.services.workspace_service import (
    ProjectCardDTO,
    SupervisorAuditReport,
    SupervisorFinding,
    WorkspaceService,
)
from app.ui.theme import render_empty_state, safe_notify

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


@dataclass(slots=True)
class _SupervisorPageState:
    """Локальний стан сторінки Супервізора та фонових операцій."""

    scope_project_id: int | None = None
    selected_audit_project_id: int | None = None
    use_llm_audit: bool = True
    audit_report: SupervisorAuditReport | None = None
    event_level_filter: str = "all"
    unresolved_only: bool = True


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
    audit_btn.props(add="loading")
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
            audit_btn.props(remove="loading")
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
    unlock_btn: ui.button | None,
    refresh_after: Callable[[], Any],
) -> None:
    """Розблоковує circuit breaker конвеєра у фоновому потоці."""
    if unlock_btn is not None:
        unlock_btn.disable()
        unlock_btn.props(add="loading")
    try:
        await asyncio.to_thread(service.unlock_circuit_breaker, project_id)
    except AmalgamError as exc:
        safe_notify(unlock_btn, str(exc), type="negative")
        return
    finally:
        if unlock_btn is not None:
            with contextlib.suppress(RuntimeError):
                unlock_btn.props(remove="loading")
                unlock_btn.enable()
    safe_notify(unlock_btn, "Запобіжник конвеєра розблоковано.", type="positive")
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
                with contextlib.suppress(RuntimeError):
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
                with contextlib.suppress(RuntimeError):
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
