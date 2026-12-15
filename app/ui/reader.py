"""Екран 3-колонкової читалки, карток сумнівів, ручного редактора та порівняння версій."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from nicegui import ui
from nicegui.events import ValueChangeEventArguments

from app.core.exceptions import (
    AmalgamError,
    CircuitBreakerError,
    ManualEditProtectionError,
    SafetyRefusalError,
)
from app.db.models import RevisionReason, RevisionStage
from app.services.pipeline import FlagItem, FootnoteItem, PipelineRunResult
from app.services.workspace_service import (
    AlignedParagraphRow,
    ChapterSummaryDTO,
    ChapterWorkspaceDTO,
    RevisionDTO,
    WorkspaceService,
    compute_word_diff_html,
)
from app.ui.theme import (
    build_page_shell,
    render_circuit_breaker_banner,
    render_empty_state,
    status_badge_meta,
)

PipelineMode = Literal["full", "stage1", "stage2", "stage3"]

_PIPELINE_MODE_OPTIONS: dict[str, str] = {
    "full": "Повний конвеєр",
    "stage1": "Етап 1 (Глосарій)",
    "stage2": "Етап 2 (Чернетка)",
    "stage3": "Етап 3 (Редактура)",
}

_REVISION_STAGE_LABELS: dict[RevisionStage, str] = {
    RevisionStage.DRAFT: "Чорновик",
    RevisionStage.FINAL: "Фінал",
}

_REVISION_REASON_LABELS: dict[RevisionReason, str] = {
    RevisionReason.INITIAL: "первинний переклад",
    RevisionReason.MODEL_CHANGE: "зміна моделі",
    RevisionReason.TARGETED_REEDIT: "точкова перередактура",
    RevisionReason.MANUAL_EDIT: "ручна правка",
}


@dataclass(frozen=True, slots=True)
class _FlagEntry:
    """Нормалізований запис прапорця сумніву для правої панелі та перередактури."""

    stage_label: str
    paragraph_index: int
    flag: FlagItem


@dataclass(slots=True)
class _EditableFootnote:
    """Локальний редагований запис виноски зі стабільним ідентифікатором."""

    uid: str
    marker: str
    text: str


@dataclass(slots=True)
class _ReaderState:
    """Локальний стан читалки та редактора поточної глави."""

    ws: ChapterWorkspaceDTO
    selected_paragraph: int | None = None
    run_mode: PipelineMode = "full"
    force_overwrite: bool = False
    is_running: bool = False
    inline_diff_old_html: str = ""
    inline_diff_new_html: str = ""


def _resolve_paragraph_index(flag: FlagItem) -> int:
    if flag.matched_paragraph_index is not None:
        return flag.matched_paragraph_index
    return flag.paragraph_index


def _collect_flag_entries(ws: ChapterWorkspaceDTO) -> list[_FlagEntry]:
    entries: list[_FlagEntry] = [
        _FlagEntry("Чорновик", _resolve_paragraph_index(flag), flag)
        for flag in ws.draft_flags
    ]
    entries.extend(
        _FlagEntry("Фінал", _resolve_paragraph_index(flag), flag)
        for flag in ws.final_flags
    )
    entries.sort(key=lambda item: item.paragraph_index)
    return entries


def _flag_visual_meta(level: str) -> tuple[str, str, str]:
    if level == "critical":
        return ("error", "Критичне зауваження", "amalgam-badge-error")
    return ("warning", "Сумнів перекладу", "amalgam-badge-translated")


def _build_reedit_directive(entry: _FlagEntry) -> str:
    para_num = entry.paragraph_index + 1
    quote = entry.flag.quote.strip()
    explanation = entry.flag.explanation.strip()
    if quote:
        return f"Абзац #{para_num} («{quote}»): {explanation}"
    return f"Абзац #{para_num}: {explanation}"


def _format_revision_label(rev: RevisionDTO) -> str:
    stage_label = _REVISION_STAGE_LABELS.get(rev.stage, "Текст")
    reason_label = _REVISION_REASON_LABELS.get(rev.change_reason, "оновлення")
    return f"v{rev.version_num} ({stage_label} — {reason_label})"


def _create_auto_cleaned_dialog(card_classes: str) -> tuple[ui.dialog, ui.card]:
    """Створює модальне вікно, яке безпечно видаляється з DOM після закриття."""
    dialog = ui.dialog()
    deleted = {"done": False}

    def cleanup() -> None:
        if not deleted["done"]:
            deleted["done"] = True
            dialog.delete()

    dialog.on("hide", cleanup)
    with dialog:
        card = ui.card().classes(card_classes)
    return dialog, card


def register_reader_page(service: WorkspaceService) -> None:
    """Реєструє маршрути 3-колонкової читалки та редактора для проєкту."""

    @ui.page("/project/{project_id}/reader")
    def reader_default_page(project_id: int, paragraph: int | None = None) -> None:
        _render_reader_page(service, project_id, chapter_id=None, paragraph=paragraph)

    @ui.page("/project/{project_id}/reader/{chapter_id}")
    def reader_chapter_page(
        project_id: int,
        chapter_id: int,
        paragraph: int | None = None,
    ) -> None:
        _render_reader_page(service, project_id, chapter_id=chapter_id, paragraph=paragraph)


def _render_reader_page(
    service: WorkspaceService,
    project_id: int,
    chapter_id: int | None = None,
    paragraph: int | None = None,
) -> None:
    try:
        chapters = service.list_chapters(project_id)
    except AmalgamError as exc:
        _render_error_shell(project_id, str(exc))
        return

    if not chapters:
        build_page_shell(
            page_title="Читалка та редактор",
            active_nav="reader",
            project_id=project_id,
        )
        render_empty_state(
            icon="upload_file",
            title="У проєкті ще немає глав",
            subtitle="Імпортуйте файл книги (.txt, .md, .fb2, .epub), щоб розпочати роботу.",
            action_label="Перейти до імпорту",
            on_action=lambda: ui.navigate.to(f"/project/{project_id}/import"),
        )
        return

    target_id = _pick_target_chapter_id(chapters, chapter_id)
    try:
        ws = service.get_chapter_workspace(target_id)
    except AmalgamError as exc:
        _render_error_shell(project_id, str(exc))
        return

    _render_workspace_view(service, project_id, chapters, ws, paragraph=paragraph)


def _render_error_shell(project_id: int, message: str) -> None:
    build_page_shell(
        page_title="Читалка та редактор",
        active_nav="reader",
        project_id=project_id,
    )
    render_empty_state(
        icon="error",
        title="Не вдалося завантажити главу",
        subtitle=message,
        action_label="До огляду проєкту",
        on_action=lambda: ui.navigate.to(f"/project/{project_id}"),
    )


def _pick_target_chapter_id(
    chapters: Sequence[ChapterSummaryDTO],
    chapter_id: int | None,
) -> int:
    valid_ids = {c.id for c in chapters}
    if chapter_id is not None and chapter_id in valid_ids:
        return chapter_id
    return chapters[0].id


async def _compute_inline_diff(state: _ReaderState) -> None:
    """Оновлює HTML-порівняння між чорновиком та фіналом у потоковому виконанні."""
    if not state.ws.draft_text and not state.ws.final_text:
        state.inline_diff_old_html = ""
        state.inline_diff_new_html = ""
        return
    old_html, new_html = await asyncio.to_thread(
        compute_word_diff_html,
        state.ws.draft_text,
        state.ws.final_text,
    )
    state.inline_diff_old_html = old_html
    state.inline_diff_new_html = new_html


async def _reload_workspace_state(
    service: WorkspaceService,
    state: _ReaderState,
    refresh_all: Callable[[], None],
) -> bool:
    """Перезавантажує дані глави з БД, оновлює diff та перемальовує тіло читалки."""
    try:
        fresh_ws = await asyncio.to_thread(
            service.get_chapter_workspace,
            state.ws.chapter.id,
        )
    except AmalgamError as exc:
        ui.notify(f"Не вдалося оновити стан глави: {exc}", type="negative")
        return False

    state.ws = fresh_ws
    valid_indices = {row.index for row in fresh_ws.aligned_rows}
    if state.selected_paragraph is not None and state.selected_paragraph not in valid_indices:
        state.selected_paragraph = None

    await _compute_inline_diff(state)
    refresh_all()
    return True


def _schedule_deep_link_scroll(target_paragraph: int | None) -> None:
    """Планує плавне прокручування до абзацу з deep link після рендеру DOM."""
    if target_paragraph is None:
        return
    selector_js = json.dumps(f"#para-row-{target_paragraph}")
    ui.timer(
        0.15,
        lambda: ui.run_javascript(
            f"document.querySelector({selector_js})"
            "?.scrollIntoView({behavior: 'smooth', block: 'center'});"
        ),
        once=True,
    )


def _render_workspace_view(
    service: WorkspaceService,
    project_id: int,
    chapters: Sequence[ChapterSummaryDTO],
    ws: ChapterWorkspaceDTO,
    *,
    paragraph: int | None = None,
) -> None:
    build_page_shell(
        page_title=f"Глава {ws.chapter.chapter_number}: {ws.chapter.title}",
        active_nav="reader",
        project_id=project_id,
        project_title=ws.project_title,
    )

    valid_indices = {row.index for row in ws.aligned_rows}
    target_paragraph = paragraph if paragraph is not None and paragraph in valid_indices else None
    state = _ReaderState(ws=ws, selected_paragraph=target_paragraph)

    refresh_badges_holder: list[Callable[[], Any]] = []
    refresh_body_holder: list[Callable[[], Any]] = []

    def refresh_all() -> None:
        if refresh_badges_holder:
            refresh_badges_holder[0]()
        if refresh_body_holder:
            refresh_body_holder[0]()

    @ui.refreshable
    def toolbar_badges_view() -> None:
        _render_toolbar_badges(state.ws)

    refresh_badges_holder.append(toolbar_badges_view.refresh)

    _render_toolbar(
        service=service,
        project_id=project_id,
        chapters=chapters,
        state=state,
        badges_renderer=toolbar_badges_view,
        refresh_all=refresh_all,
    )

    @ui.refreshable
    def reader_body_view() -> None:
        _render_reader_body(
            service=service,
            project_id=project_id,
            state=state,
            refresh_all=refresh_all,
        )

    refresh_body_holder.append(reader_body_view.refresh)
    reader_body_view()

    async def init_inline_diff() -> None:
        await _compute_inline_diff(state)
        reader_body_view.refresh()

    if state.ws.draft_text or state.ws.final_text:
        ui.timer(0.05, init_inline_diff, once=True)

    _schedule_deep_link_scroll(target_paragraph)


def _render_reader_body(
    *,
    service: WorkspaceService,
    project_id: int,
    state: _ReaderState,
    refresh_all: Callable[[], None],
) -> None:
    """Рендерить оновлювану робочу область: запобіжник, 3 колонки, diff та бічну панель."""
    if state.ws.circuit_breaker_tripped:
        _render_breaker(service, project_id, state, refresh_all)

    refresh_doubts: list[Callable[[], Any]] = []

    def on_select_paragraph(idx: int) -> None:
        state.selected_paragraph = idx
        if refresh_doubts:
            refresh_doubts[0]()

    def on_open_reedit(entry: _FlagEntry) -> None:
        _open_reedit_dialog(
            service=service,
            state=state,
            entry=entry,
            refresh_all=refresh_all,
        )

    with ui.row().classes("w-full items-start gap-4 flex-nowrap flex-col lg:flex-row mt-3"):
        with ui.column().classes("flex-1 min-w-0 w-full gap-3"):
            _render_reader_columns(state.ws, state.selected_paragraph, on_select_paragraph)
            _render_inline_diff_card(state)
        doubt_refresher = _render_sidebar(
            service=service,
            state=state,
            open_reedit=on_open_reedit,
            refresh_all=refresh_all,
        )
        refresh_doubts.append(doubt_refresher)


def _render_breaker(
    service: WorkspaceService,
    project_id: int,
    state: _ReaderState,
    refresh_all: Callable[[], None],
) -> None:
    async def on_unlock() -> None:
        try:
            await asyncio.to_thread(service.unlock_circuit_breaker, project_id)
        except AmalgamError as exc:
            ui.notify(f"Помилка розблокування: {exc}", type="negative")
            return
        ui.notify("Конвеєр розблоковано.", type="positive")
        await _reload_workspace_state(service, state, refresh_all)

    with ui.column().classes("w-full mb-3"):
        render_circuit_breaker_banner(
            project_title=state.ws.project_title,
            on_unlock=on_unlock,
        )


def _notify_pipeline_result(result: PipelineRunResult) -> None:
    if result.paused_for_review:
        ui.notify(
            f"Етап виконано та зупинено на перевірку (прапорців: {len(result.flags)}).",
            type="warning",
        )
    elif result.flags:
        ui.notify(
            f"Обробку глави завершено. Виявлено сумнівів: {len(result.flags)}.",
            type="positive",
        )
    else:
        ui.notify("Обробку глави успішно завершено.", type="positive")


def _render_toolbar(
    *,
    service: WorkspaceService,
    project_id: int,
    chapters: Sequence[ChapterSummaryDTO],
    state: _ReaderState,
    badges_renderer: Callable[[], Any],
    refresh_all: Callable[[], None],
) -> None:
    chapter_options: dict[int, str] = {c.id: f"{c.chapter_number}. {c.title}" for c in chapters}

    def on_chapter_change(event: ValueChangeEventArguments) -> None:
        if event.value is None:
            return
        selected_id = int(event.value)
        if selected_id != state.ws.chapter.id:
            ui.navigate.to(f"/project/{project_id}/reader/{selected_id}")

    with (
        ui.card().classes("amalgam-card w-full p-3").style("min-height: auto"),
        ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"),
    ):
        with ui.row().classes("items-center gap-3 flex-wrap"):
            ui.select(
                options=chapter_options,
                label="Глава",
                value=state.ws.chapter.id,
                on_change=on_chapter_change,
            ).props("dense outlined").classes("min-w-[240px]")
            badges_renderer()

        with ui.row().classes("items-center gap-3 flex-wrap"):
            _render_pipeline_run_controls(service, state, refresh_all)
            _render_toolbar_actions(service, state, refresh_all)


def _render_pipeline_run_controls(
    service: WorkspaceService,
    state: _ReaderState,
    refresh_all: Callable[[], None],
) -> None:
    def on_mode_change(event: ValueChangeEventArguments) -> None:
        if event.value is not None:
            state.run_mode = cast(PipelineMode, str(event.value))

    def on_force_change(event: ValueChangeEventArguments) -> None:
        state.force_overwrite = bool(event.value)

    async def on_run_pipeline() -> None:
        if state.is_running:
            return
        state.is_running = True
        run_btn.disable()
        run_btn.props(add="loading")
        run_spinner.set_visibility(True)
        mode = state.run_mode
        force_overwrite = state.force_overwrite
        try:
            result = await asyncio.to_thread(
                service.run_chapter_pipeline,
                state.ws.chapter.id,
                mode=mode,
                force_overwrite=force_overwrite,
            )
        except CircuitBreakerError as exc:
            ui.notify(f"Спрацював запобіжник конвеєра: {exc}", type="negative")
            await _reload_workspace_state(service, state, refresh_all)
            return
        except SafetyRefusalError as exc:
            ui.notify(f"Модель відхилила запит (безпекові обмеження): {exc}", type="negative")
            await _reload_workspace_state(service, state, refresh_all)
            return
        except ManualEditProtectionError as exc:
            ui.notify(
                f"Главу захищено ручною правкою. Увімкніть перезапис: {exc}",
                type="warning",
            )
            return
        except AmalgamError as exc:
            ui.notify(f"Помилка виконання конвеєра: {exc}", type="negative")
            await _reload_workspace_state(service, state, refresh_all)
            return
        finally:
            state.is_running = False
            run_spinner.set_visibility(False)
            run_btn.props(remove="loading")
            run_btn.enable()

        await _reload_workspace_state(service, state, refresh_all)
        _notify_pipeline_result(result)

    with ui.row().classes("items-center gap-2 flex-wrap"):
        ui.select(
            options=_PIPELINE_MODE_OPTIONS,
            label="Режим запуску",
            value=state.run_mode,
            on_change=on_mode_change,
        ).props("dense outlined").classes("min-w-[190px]").tooltip(
            "Оберіть повний конвеєр або окремий етап обробки"
        )
        ui.checkbox(
            "Перезапис ручних правок",
            value=state.force_overwrite,
            on_change=on_force_change,
        ).tooltip("Дозволити конвеєру перезаписати текст, змінений вручну")
        run_btn = ui.button(
            "Перекласти главу",
            icon="play_arrow",
            on_click=on_run_pipeline,
        ).props("color=primary").tooltip("Запустити переклад або редактуру для поточної глави")
        run_spinner = ui.spinner(size="sm")
        run_spinner.set_visibility(False)


def _render_toolbar_badges(ws: ChapterWorkspaceDTO) -> None:
    status_label, status_icon, status_cls = status_badge_meta(ws.chapter.status)
    with ui.row().classes(f"amalgam-badge {status_cls}"):
        ui.icon(status_icon, size="16px")
        ui.label(status_label)
    if ws.chapter.is_manually_edited:
        with ui.row().classes("amalgam-badge amalgam-badge-extracted"):
            ui.icon("lock", size="16px")
            ui.label("Захищено ручною правкою")


def _render_toolbar_actions(
    service: WorkspaceService,
    state: _ReaderState,
    refresh_all: Callable[[], None],
) -> None:
    with ui.row().classes("items-center gap-2 flex-wrap"):
        ui.button(
            "Редагувати вручну",
            icon="edit",
            on_click=lambda: _open_manual_edit_dialog(service, state, refresh_all),
        ).props("outline").tooltip("Редагувати текст глави та виноски вручну")
        ui.button(
            "Історія та порівняння",
            icon="history",
            on_click=lambda: _open_diff_dialog(service, state, refresh_all),
        ).props("outline").tooltip(
            "Переглянути історію версій, порівняння змін або відкотити главу"
        )
        ui.button(
            "Хронологія",
            icon="timeline",
            on_click=lambda: _open_chronology_dialog(service, state, refresh_all),
        ).props("outline").classes("lg:hidden").tooltip(
            "Відкрити хронологію глави, арки сюжету та виноски"
        )


def _render_reader_columns(
    ws: ChapterWorkspaceDTO,
    highlighted_paragraph: int | None,
    on_select_paragraph: Callable[[int], None],
) -> None:
    with ui.element("div").classes("amalgam-reader-grid w-full"):
        for title, icon in (
            ("Оригінал", "menu_book"),
            ("Чорновик", "translate"),
            ("Фінал", "check_circle"),
        ):
            with ui.row().classes(
                "amalgam-reader-cell items-center gap-2 font-semibold text-sm"
            ).style("min-height: 2.75rem; background-color: var(--amalgam-surface-alt)"):
                ui.icon(icon, size="18px")
                ui.label(title)

    if not ws.aligned_rows:
        render_empty_state(
            icon="notes",
            title="Текст глави порожній",
            subtitle="Запустіть переклад глави або внесіть текст вручну.",
        )
        return

    for row in ws.aligned_rows:
        is_highlighted = highlighted_paragraph is not None and row.index == highlighted_paragraph
        _render_aligned_row(row, is_highlighted, on_select_paragraph)


def _render_aligned_row(
    row: AlignedParagraphRow,
    is_highlighted: bool,
    on_select_paragraph: Callable[[int], None],
) -> None:
    highlight_cls = (
        "ring-2 ring-[var(--amalgam-primary)] border border-[var(--amalgam-primary)] rounded-md"
        if is_highlighted
        else ""
    )
    row_cls = f"amalgam-reader-grid w-full {highlight_cls}".strip()
    with ui.element("div").props(f'id="para-row-{row.index}"').classes(row_cls):
        with ui.column().classes("amalgam-reader-cell gap-1"):
            ui.label(f"#{row.index + 1}").classes(
                "text-xs font-semibold text-[var(--amalgam-text-muted)]"
            )
            ui.label(row.raw_text or "—").classes("whitespace-pre-wrap text-sm")

        with ui.column().classes("amalgam-reader-cell gap-2"):
            ui.html(row.draft_html or "—", sanitize=True).classes("text-sm w-full")
            if row.draft_flags:
                _render_cell_flag_bar(row.index, row.draft_flags, on_select_paragraph)

        with ui.column().classes("amalgam-reader-cell gap-2"):
            ui.html(row.final_html or "—", sanitize=True).classes("text-sm w-full")
            if row.final_flags:
                _render_cell_flag_bar(row.index, row.final_flags, on_select_paragraph)


def _render_cell_flag_bar(
    paragraph_index: int,
    flags: tuple[FlagItem, ...],
    on_select: Callable[[int], None],
) -> None:
    has_critical = any(f.level == "critical" for f in flags)
    icon_name, _, badge_cls = _flag_visual_meta("critical" if has_critical else "warning")
    label_text = (
        f"Критично ({len(flags)}) · Абзац #{paragraph_index + 1}"
        if has_critical
        else f"Сумніви ({len(flags)}) · Абзац #{paragraph_index + 1}"
    )
    with ui.button(on_click=lambda: on_select(paragraph_index)).props("flat dense no-caps").classes(
        f"amalgam-badge {badge_cls} self-start"
    ):
        ui.icon(icon_name, size="14px")
        ui.label(label_text).classes("text-xs")


def _render_inline_diff_card(state: _ReaderState) -> None:
    """Рендерить згортаний блок миттєвого порівняння чорновика та фіналу."""
    if not state.ws.draft_text and not state.ws.final_text:
        return

    with (
        ui.card().classes("amalgam-card w-full p-2").style("min-height: auto"),
        ui.expansion("Порівняння змін (Чорновик і Фінал)", icon="difference").classes("w-full"),
    ):
        if not state.inline_diff_old_html and not state.inline_diff_new_html:
            ui.label("Обчислення порівняння змін...").classes(
                "text-sm text-[var(--amalgam-text-muted)] p-2"
            )
            return
        with ui.element("div").classes("grid grid-cols-1 md:grid-cols-2 gap-3 w-full pt-2"):
            with ui.column().classes("amalgam-reader-cell gap-1 max-h-80 overflow-y-auto"):
                ui.label("Чорновик").classes("text-xs font-semibold")
                ui.html(state.inline_diff_old_html or "—", sanitize=True).classes(
                    "text-sm w-full"
                )
            with ui.column().classes("amalgam-reader-cell gap-1 max-h-80 overflow-y-auto"):
                ui.label("Фінал").classes("text-xs font-semibold")
                ui.html(state.inline_diff_new_html or "—", sanitize=True).classes(
                    "text-sm w-full"
                )


def _render_sidebar(
    *,
    service: WorkspaceService,
    state: _ReaderState,
    open_reedit: Callable[[_FlagEntry], None],
    refresh_all: Callable[[], None],
) -> Callable[[], Any]:
    entries = _collect_flag_entries(state.ws)

    @ui.refreshable
    def doubt_cards_panel() -> None:
        with ui.card().classes("amalgam-card w-full p-4 gap-3"):
            with ui.row().classes("w-full items-center justify-between"):
                with ui.row().classes("items-center gap-2"):
                    ui.icon("warning", size="20px")
                    ui.label("Картка сумнівів").classes("font-bold text-base")
                ui.label(str(len(entries))).classes("amalgam-badge amalgam-badge-new")

            if not entries:
                with ui.row().classes(
                    "items-center gap-2 text-sm text-[var(--amalgam-text-muted)]"
                ):
                    ui.icon("check_circle", size="18px")
                    ui.label("Сумнівів перекладу не виявлено.")
                return

            selected_idx = state.selected_paragraph
            for entry in entries:
                _render_doubt_card(entry, selected_idx == entry.paragraph_index, open_reedit)

    sidebar_cls = (
        "w-full lg:w-[390px] lg:min-w-[390px] lg:max-w-[390px] shrink-0 gap-4 lg:sticky lg:top-4"
    )
    with ui.column().classes(sidebar_cls):
        doubt_cards_panel()
        with ui.column().classes("hidden lg:block w-full"):
            _render_chronology_section(service, state, refresh_all)
        _render_footnotes_section(state.ws.footnotes)

    return doubt_cards_panel.refresh


def _render_doubt_card(
    entry: _FlagEntry,
    is_selected: bool,
    on_reedit: Callable[[_FlagEntry], None],
) -> None:
    icon_name, level_label, badge_cls = _flag_visual_meta(entry.flag.level)
    highlight_cls = "ring-2 ring-[var(--amalgam-primary)]" if is_selected else ""
    card_cls = f"w-full p-3 rounded-md border border-[var(--amalgam-border-subtle)] {highlight_cls}"

    with ui.column().classes(card_cls).style("background-color: var(--amalgam-surface-alt)"):
        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
            with ui.row().classes(f"amalgam-badge {badge_cls}"):
                ui.icon(icon_name, size="14px")
                ui.label(level_label)
            ui.label(f"{entry.stage_label} · Абзац #{entry.paragraph_index + 1}").classes(
                "text-xs font-semibold text-[var(--amalgam-text-muted)]"
            )

        if entry.flag.quote.strip():
            ui.label(f"«{entry.flag.quote.strip()}»").classes(
                "text-xs italic px-2 py-1 rounded bg-[var(--amalgam-surface)] w-full"
            )

        ui.label(entry.flag.explanation).classes("text-sm")
        ui.button(
            "Відправити на перередактуру",
            icon="auto_fix_high",
            on_click=lambda: on_reedit(entry),
        ).props("dense outline").classes("self-start mt-1")


def _render_chronology_section(
    service: WorkspaceService,
    state: _ReaderState,
    refresh_all: Callable[[], None],
) -> None:
    with ui.card().classes("amalgam-card w-full p-4 gap-3"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("history", size="20px")
            ui.label("Хронологія глави та арки").classes("font-bold text-base")

        summary_area = (
            ui.textarea(label="Подієвий підсумок глави", value=state.ws.chapter_summary)
            .props("rows=3 outlined")
            .classes("w-full")
        )

        async def on_save_summary() -> None:
            save_btn.disable()
            try:
                await asyncio.to_thread(
                    service.save_chapter_summary,
                    state.ws.chapter.id,
                    summary_area.value or "",
                )
            except AmalgamError as exc:
                ui.notify(f"Помилка збереження підсумку: {exc}", type="negative")
                return
            finally:
                save_btn.enable()
            ui.notify("Подієвий підсумок глави збережено.", type="positive")
            await _reload_workspace_state(service, state, refresh_all)

        save_btn = ui.button("Зберегти підсумок", icon="save", on_click=on_save_summary).props(
            "dense outline"
        )
        _render_arc_and_recent_lists(state.ws)


def _render_arc_and_recent_lists(ws: ChapterWorkspaceDTO) -> None:
    ui.separator()
    ui.label("Арки сюжету").classes("text-xs font-semibold uppercase tracking-wider")
    if not ws.arc_summaries:
        ui.label("Зведень арок поки немає.").classes("text-xs text-[var(--amalgam-text-muted)]")
    else:
        for start_ch, end_ch, summary in ws.arc_summaries:
            with ui.column().classes("w-full gap-0.5"):
                ui.label(f"Глави {start_ch}–{end_ch}").classes("text-xs font-semibold")
                ui.label(summary).classes("text-xs text-[var(--amalgam-text-muted)]")

    ui.separator()
    ui.label("Нещодавня хронологія").classes("text-xs font-semibold uppercase tracking-wider")
    if not ws.recent_chronology:
        ui.label("Попередніх записів немає.").classes("text-xs text-[var(--amalgam-text-muted)]")
        return
    for ch_num, ch_title, ch_summary in ws.recent_chronology:
        with ui.column().classes("w-full gap-0.5"):
            ui.label(f"Глава {ch_num}: {ch_title}").classes("text-xs font-semibold")
            ui.label(ch_summary or "Підсумок відсутній.").classes(
                "text-xs text-[var(--amalgam-text-muted)]"
            )


def _render_footnotes_section(footnotes: Sequence[FootnoteItem]) -> None:
    with ui.card().classes("amalgam-card w-full p-4 gap-2"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("notes", size="20px")
            ui.label("Виноски").classes("font-bold text-base")

        if not footnotes:
            ui.label("Виносок для цієї глави немає.").classes(
                "text-sm text-[var(--amalgam-text-muted)]"
            )
            return

        for fn in footnotes:
            with ui.row().classes("w-full items-start gap-2 no-wrap"):
                ui.label(fn.marker).classes("amalgam-badge amalgam-badge-info shrink-0")
                ui.label(fn.text).classes("text-sm")


async def _execute_targeted_reedit(
    *,
    service: WorkspaceService,
    state: _ReaderState,
    directive: str,
    term_old: str,
    term_new: str,
    force_overwrite: bool,
    submit_btn: ui.button,
    dialog: ui.dialog,
    refresh_all: Callable[[], None],
) -> None:
    if not directive:
        ui.notify("Введіть директиву для перередактури.", type="warning")
        return
    submit_btn.disable()
    submit_btn.props(add="loading")
    try:
        await asyncio.to_thread(
            service.request_targeted_reedit,
            state.ws.chapter.id,
            directive=directive,
            term_old=term_old,
            term_new=term_new,
            force_overwrite=force_overwrite,
        )
    except ManualEditProtectionError as exc:
        ui.notify(f"Главу захищено ручною правкою: {exc}", type="warning")
        return
    except AmalgamError as exc:
        ui.notify(f"Помилка перередактури: {exc}", type="negative")
        return
    finally:
        submit_btn.props(remove="loading")
        submit_btn.enable()
    dialog.close()
    ui.notify("Точкову перередактуру завершено.", type="positive")
    await _reload_workspace_state(service, state, refresh_all)


def _dialog_header(icon: str, title: str) -> None:
    with ui.row().classes("items-center gap-2"):
        ui.icon(icon, size="22px")
        ui.label(title).classes("text-lg font-bold")


def _open_reedit_dialog(
    *,
    service: WorkspaceService,
    state: _ReaderState,
    entry: _FlagEntry,
    refresh_all: Callable[[], None],
) -> None:
    dialog, card = _create_auto_cleaned_dialog("w-full max-w-xl p-5 gap-3")
    with card:
        _dialog_header("auto_fix_high", "Точкова перередактура")
        directive_input = (
            ui.textarea(
                label="Директива для редактора",
                value=_build_reedit_directive(entry),
            )
            .props("rows=4 outlined")
            .classes("w-full")
        )
        term_old_input = (
            ui.input(label="Старий термін (необов'язково)").props("outlined").classes("w-full")
        )
        term_new_input = (
            ui.input(label="Новий термін (необов'язково)").props("outlined").classes("w-full")
        )
        force_cb = (
            ui.checkbox("Дозволити перезапис ручної правки", value=False)
            if state.ws.chapter.is_manually_edited
            else None
        )

        async def on_submit() -> None:
            await _execute_targeted_reedit(
                service=service,
                state=state,
                directive=(directive_input.value or "").strip(),
                term_old=(term_old_input.value or "").strip(),
                term_new=(term_new_input.value or "").strip(),
                force_overwrite=bool(force_cb.value) if force_cb is not None else False,
                submit_btn=submit_btn,
                dialog=dialog,
                refresh_all=refresh_all,
            )

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Скасувати", on_click=dialog.close).props("flat")
            submit_btn = ui.button(
                "Запустити перередактуру",
                icon="auto_fix_high",
                on_click=on_submit,
            )

    dialog.open()


async def _save_manual_edit_action(
    *,
    service: WorkspaceService,
    state: _ReaderState,
    stage_value: str,
    new_text: str,
    draft_footnotes: Sequence[_EditableFootnote],
    save_btn: ui.button,
    dialog: ui.dialog,
    refresh_all: Callable[[], None],
) -> None:
    items = [
        FootnoteItem(marker=row.marker.strip(), text=row.text.strip())
        for row in draft_footnotes
        if row.marker.strip() or row.text.strip()
    ]
    save_btn.disable()
    save_btn.props(add="loading")
    try:
        await asyncio.to_thread(
            service.save_manual_edit,
            state.ws.chapter.id,
            stage=RevisionStage(stage_value),
            new_text=new_text,
            footnotes=items,
        )
    except AmalgamError as exc:
        ui.notify(f"Помилка збереження правки: {exc}", type="negative")
        return
    finally:
        save_btn.props(remove="loading")
        save_btn.enable()
    dialog.close()
    ui.notify("Ручну правку збережено.", type="positive")
    await _reload_workspace_state(service, state, refresh_all)


def _open_manual_edit_dialog(
    service: WorkspaceService,
    state: _ReaderState,
    refresh_all: Callable[[], None],
) -> None:
    ws = state.ws
    is_draft = not ws.final_text and bool(ws.draft_text)
    initial_stage = RevisionStage.DRAFT.value if is_draft else RevisionStage.FINAL.value
    stage_buffers: dict[str, str] = {
        RevisionStage.FINAL.value: ws.final_text,
        RevisionStage.DRAFT.value: ws.draft_text,
    }
    current_stage: dict[str, str] = {"value": initial_stage}
    draft_footnotes: list[_EditableFootnote] = [
        _EditableFootnote(uid=uuid.uuid4().hex, marker=fn.marker, text=fn.text)
        for fn in ws.footnotes
    ]

    dialog, card = _create_auto_cleaned_dialog("w-full max-w-4xl p-5 gap-3")
    with card:
        _dialog_header("edit", "Ручне редагування глави")
        stage_select = ui.select(
            options={
                RevisionStage.FINAL.value: "Фінал (Етап 3)",
                RevisionStage.DRAFT.value: "Чорновик (Етап 2)",
            },
            label="Етап тексту",
            value=initial_stage,
        ).props("outlined dense").classes("w-64")
        text_area = (
            ui.textarea(label="Текст глави", value=stage_buffers[initial_stage])
            .props("rows=14 outlined")
            .classes("w-full")
        )

        def on_stage_change(event: ValueChangeEventArguments) -> None:
            prev_stage = current_stage["value"]
            stage_buffers[prev_stage] = text_area.value or ""
            next_stage = str(event.value or RevisionStage.FINAL.value)
            current_stage["value"] = next_stage
            text_area.value = stage_buffers.get(next_stage, "")

        stage_select.on_value_change(on_stage_change)
        _render_footnote_editor(draft_footnotes)

        async def on_save() -> None:
            await _save_manual_edit_action(
                service=service,
                state=state,
                stage_value=str(stage_select.value),
                new_text=text_area.value or "",
                draft_footnotes=draft_footnotes,
                save_btn=save_btn,
                dialog=dialog,
                refresh_all=refresh_all,
            )

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Скасувати", on_click=dialog.close).props("flat")
            save_btn = ui.button("Зберегти ручну правку", icon="save", on_click=on_save)

    dialog.open()


def _render_footnote_editor(draft_footnotes: list[_EditableFootnote]) -> None:
    @ui.refreshable
    def rows_view() -> None:
        if not draft_footnotes:
            ui.label("Виносок немає.").classes("text-xs text-[var(--amalgam-text-muted)]")
            return
        for item in draft_footnotes:
            _render_single_footnote_row(draft_footnotes, item, rows_view.refresh)

    def on_add() -> None:
        draft_footnotes.append(
            _EditableFootnote(
                uid=uuid.uuid4().hex,
                marker=f"[{len(draft_footnotes) + 1}]",
                text="",
            )
        )
        rows_view.refresh()

    with ui.row().classes("w-full items-center justify-between mt-1"):
        ui.label("Виноски (редагування)").classes("font-semibold text-sm")
        ui.button("Додати виноску", icon="add", on_click=on_add).props("dense outline")
    with ui.column().classes("w-full gap-2 max-h-48 overflow-y-auto"):
        rows_view()


def _render_single_footnote_row(
    draft_footnotes: list[_EditableFootnote],
    item: _EditableFootnote,
    refresh_fn: Callable[[], Any],
) -> None:
    def on_marker(event: ValueChangeEventArguments) -> None:
        item.marker = str(event.value or "")

    def on_text(event: ValueChangeEventArguments) -> None:
        item.text = str(event.value or "")

    def on_remove() -> None:
        draft_footnotes[:] = [row for row in draft_footnotes if row.uid != item.uid]
        refresh_fn()

    with ui.row().classes("w-full items-center gap-2 no-wrap"):
        ui.input(label="Маркер", value=item.marker, on_change=on_marker).props(
            "dense outlined"
        ).classes("w-28")
        ui.input(label="Текст виноски", value=item.text, on_change=on_text).props(
            "dense outlined"
        ).classes("flex-1")
        ui.button(icon="delete", on_click=on_remove).props("flat round dense").tooltip(
            "Видалити виноску"
        )


def _render_diff_panes() -> tuple[ui.html, ui.html]:
    with ui.element("div").classes("grid grid-cols-1 md:grid-cols-2 gap-3 w-full"):
        with ui.column().classes("amalgam-reader-cell gap-1 max-h-96 overflow-y-auto"):
            ui.label("Стара версія").classes("text-xs font-semibold")
            old_html_view = ui.html("—", sanitize=True).classes("text-sm w-full")
        with ui.column().classes("amalgam-reader-cell gap-1 max-h-96 overflow-y-auto"):
            ui.label("Нова версія").classes("text-xs font-semibold")
            new_html_view = ui.html("—", sanitize=True).classes("text-sm w-full")
    return old_html_view, new_html_view


async def _rollback_revision_action(
    *,
    service: WorkspaceService,
    state: _ReaderState,
    target_rev_id: Any,
    rollback_btn: ui.button,
    dialog: ui.dialog,
    refresh_all: Callable[[], None],
) -> None:
    if target_rev_id is None:
        ui.notify("Оберіть версію для відкату.", type="warning")
        return
    rollback_btn.disable()
    rollback_btn.props(add="loading")
    try:
        await asyncio.to_thread(
            service.rollback_to_revision,
            state.ws.chapter.id,
            int(target_rev_id),
        )
    except AmalgamError as exc:
        ui.notify(f"Помилка відкату: {exc}", type="negative")
        return
    finally:
        rollback_btn.props(remove="loading")
        rollback_btn.enable()
    dialog.close()
    ui.notify("Главу відкочено до вибраної версії.", type="positive")
    await _reload_workspace_state(service, state, refresh_all)


async def _run_diff_compare(
    *,
    rev_by_id: dict[int, RevisionDTO],
    old_id: Any,
    new_id: Any,
    old_html_view: ui.html,
    new_html_view: ui.html,
) -> None:
    old_rev = rev_by_id.get(int(old_id)) if old_id is not None else None
    new_rev = rev_by_id.get(int(new_id)) if new_id is not None else None
    if old_rev is None or new_rev is None:
        ui.notify("Оберіть обидві версії для порівняння.", type="warning")
        return
    old_html, new_html = await asyncio.to_thread(
        compute_word_diff_html,
        old_rev.text_content,
        new_rev.text_content,
    )
    old_html_view.set_content(old_html or "—")
    new_html_view.set_content(new_html or "—")


async def _open_diff_dialog(
    service: WorkspaceService,
    state: _ReaderState,
    refresh_all: Callable[[], None],
) -> None:
    if not await _reload_workspace_state(service, state, refresh_all):
        return
    revisions = state.ws.revisions

    dialog, card = _create_auto_cleaned_dialog("w-full max-w-5xl p-5 gap-3")
    with card:
        _dialog_header("history", "Історія версій та порівняння тексту")
        if not revisions:
            ui.label("Історія ревізій для цієї глави ще порожня.").classes(
                "text-sm text-[var(--amalgam-text-muted)]"
            )
            ui.button("Закрити", on_click=dialog.close).props("flat")
            dialog.open()
            return

        compare_fn = _populate_diff_dialog_body(
            service=service,
            state=state,
            revisions=revisions,
            dialog=dialog,
            refresh_all=refresh_all,
        )

    dialog.open()
    await compare_fn()


def _populate_diff_dialog_body(
    *,
    service: WorkspaceService,
    state: _ReaderState,
    revisions: Sequence[RevisionDTO],
    dialog: ui.dialog,
    refresh_all: Callable[[], None],
) -> Callable[[], Any]:
    rev_by_id: dict[int, RevisionDTO] = {r.id: r for r in revisions}
    rev_options: dict[int, str] = {r.id: _format_revision_label(r) for r in revisions}
    default_new = revisions[-1].id
    default_old = revisions[-2].id if len(revisions) >= 2 else revisions[0].id

    old_html_view: ui.html
    new_html_view: ui.html

    async def on_compare(_: ValueChangeEventArguments | None = None) -> None:
        await _run_diff_compare(
            rev_by_id=rev_by_id,
            old_id=old_select.value,
            new_id=new_select.value,
            old_html_view=old_html_view,
            new_html_view=new_html_view,
        )

    with ui.row().classes("w-full items-center gap-3 flex-wrap"):
        old_select = (
            ui.select(
                options=rev_options,
                label="Стара версія (або ціль відкату)",
                value=default_old,
                on_change=on_compare,
            )
            .props("dense outlined")
            .classes("flex-1 min-w-[220px]")
        )
        new_select = (
            ui.select(
                options=rev_options,
                label="Нова версія",
                value=default_new,
                on_change=on_compare,
            )
            .props("dense outlined")
            .classes("flex-1 min-w-[220px]")
        )

    old_html_view, new_html_view = _render_diff_panes()

    async def on_rollback() -> None:
        await _rollback_revision_action(
            service=service,
            state=state,
            target_rev_id=old_select.value,
            rollback_btn=rollback_btn,
            dialog=dialog,
            refresh_all=refresh_all,
        )

    with ui.row().classes("w-full justify-between items-center gap-2 flex-wrap mt-2"):
        rollback_btn = ui.button(
            "Відкотити до версії",
            icon="restore",
            color="warning",
            on_click=on_rollback,
        )
        with ui.row().classes("gap-2"):
            ui.button("Закрити", on_click=dialog.close).props("flat")
            ui.button("Порівняти версії", icon="history", on_click=lambda: on_compare())

    return on_compare


def _open_chronology_dialog(
    service: WorkspaceService,
    state: _ReaderState,
    refresh_all: Callable[[], None],
) -> None:
    dialog, card = _create_auto_cleaned_dialog("w-full max-w-2xl p-5 gap-3")
    with card:
        with ui.row().classes("w-full items-center justify-between"):
            _dialog_header("timeline", "Хронологія глави та виноски")
            ui.button("Закрити", on_click=dialog.close).props("flat")
        with ui.column().classes("w-full gap-3 max-h-[75vh] overflow-y-auto"):
            _render_chronology_section(service, state, refresh_all)
            _render_footnotes_section(state.ws.footnotes)
    dialog.open()
