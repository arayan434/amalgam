"""Екран 3-колонкової читалки, карток сумнівів, ручного редактора та візуального Diff."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from nicegui import ui
from nicegui.events import ValueChangeEventArguments

from app.core.exceptions import AmalgamError
from app.db.models import RevisionStage
from app.services.pipeline import FlagItem, FootnoteItem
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


@dataclass(frozen=True, slots=True)
class _FlagEntry:
    """Нормалізований запис прапорця сумніву для правої панелі та перередактури."""

    stage_label: str
    paragraph_index: int
    flag: FlagItem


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


def register_reader_page(service: WorkspaceService) -> None:
    """Реєструє маршрути 3-колонкової читалки та редактора для проєкту."""

    @ui.page("/project/{project_id}/reader")
    def reader_default_page(project_id: int) -> None:
        _render_reader_page(service, project_id, chapter_id=None)

    @ui.page("/project/{project_id}/reader/{chapter_id}")
    def reader_chapter_page(project_id: int, chapter_id: int) -> None:
        _render_reader_page(service, project_id, chapter_id=chapter_id)


def _render_reader_page(
    service: WorkspaceService,
    project_id: int,
    chapter_id: int | None = None,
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

    _render_workspace_view(service, project_id, chapters, ws)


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


def _render_workspace_view(
    service: WorkspaceService,
    project_id: int,
    chapters: Sequence[ChapterSummaryDTO],
    ws: ChapterWorkspaceDTO,
) -> None:
    build_page_shell(
        page_title=f"Глава {ws.chapter.chapter_number}: {ws.chapter.title}",
        active_nav="reader",
        project_id=project_id,
        project_title=ws.project_title,
    )

    if ws.circuit_breaker_tripped:
        _render_breaker(service, project_id, ws)

    open_reedit = _create_reedit_dialog(service, project_id, ws)
    manual_dialog = _create_manual_edit_dialog(service, project_id, ws)
    diff_dialog = _create_diff_dialog(service, project_id, ws)
    chronology_dialog = _create_chronology_dialog(service, project_id, ws)

    _render_toolbar(
        project_id=project_id,
        chapters=chapters,
        ws=ws,
        on_open_manual=manual_dialog.open,
        on_open_diff=diff_dialog.open,
        on_open_chronology=chronology_dialog.open,
    )

    selected_state: dict[str, int | None] = {"paragraph_index": None}
    refresh_doubts: list[Callable[[], Any]] = []

    def on_select_paragraph(idx: int) -> None:
        selected_state["paragraph_index"] = idx
        if refresh_doubts:
            refresh_doubts[0]()

    with ui.row().classes("w-full items-start gap-4 flex-nowrap flex-col lg:flex-row mt-3"):
        with ui.column().classes("flex-1 min-w-0 w-full gap-3"):
            _render_reader_columns(ws, on_select_paragraph)
        doubt_refresher = _render_sidebar(
            service=service,
            project_id=project_id,
            ws=ws,
            selected_state=selected_state,
            open_reedit=open_reedit,
        )
        refresh_doubts.append(doubt_refresher)


def _render_breaker(
    service: WorkspaceService,
    project_id: int,
    ws: ChapterWorkspaceDTO,
) -> None:
    def on_unlock() -> None:
        try:
            service.unlock_circuit_breaker(project_id)
        except AmalgamError as exc:
            ui.notify(f"Помилка розблокування: {exc}", type="negative")
            return
        ui.notify("Конвеєр розблоковано.", type="positive")
        ui.navigate.to(f"/project/{project_id}/reader/{ws.chapter.id}")

    with ui.column().classes("w-full mb-3"):
        render_circuit_breaker_banner(project_title=ws.project_title, on_unlock=on_unlock)


def _render_toolbar(
    *,
    project_id: int,
    chapters: Sequence[ChapterSummaryDTO],
    ws: ChapterWorkspaceDTO,
    on_open_manual: Callable[[], Any],
    on_open_diff: Callable[[], Any],
    on_open_chronology: Callable[[], Any],
) -> None:
    chapter_options: dict[int, str] = {c.id: f"{c.chapter_number}. {c.title}" for c in chapters}

    def on_chapter_change(event: ValueChangeEventArguments) -> None:
        if event.value is None:
            return
        selected_id = int(event.value)
        if selected_id != ws.chapter.id:
            ui.navigate.to(f"/project/{project_id}/reader/{selected_id}")

    with (
        ui.card().classes("amalgam-card w-full p-3").style("min-height: auto"),
        ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"),
    ):
        with ui.row().classes("items-center gap-3 flex-wrap"):
            ui.select(
                options=chapter_options,
                label="Глава",
                value=ws.chapter.id,
                on_change=on_chapter_change,
            ).props("dense outlined").classes("min-w-[240px]")
            _render_toolbar_badges(ws)
        _render_toolbar_actions(
            on_open_manual=on_open_manual,
            on_open_diff=on_open_diff,
            on_open_chronology=on_open_chronology,
        )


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
    *,
    on_open_manual: Callable[[], Any],
    on_open_diff: Callable[[], Any],
    on_open_chronology: Callable[[], Any],
) -> None:
    with ui.row().classes("items-center gap-2 flex-wrap"):
        ui.button("Редагувати вручну", icon="edit", on_click=on_open_manual).props("outline")
        ui.button("Історія та Diff", icon="history", on_click=on_open_diff).props("outline")
        ui.button(
            "Хронологія й виноски",
            icon="notes",
            on_click=on_open_chronology,
        ).props("outline")


def _render_reader_columns(
    ws: ChapterWorkspaceDTO,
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
        _render_aligned_row(row, on_select_paragraph)


def _render_aligned_row(
    row: AlignedParagraphRow,
    on_select_paragraph: Callable[[int], None],
) -> None:
    with ui.element("div").classes("amalgam-reader-grid w-full"):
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


def _render_sidebar(
    *,
    service: WorkspaceService,
    project_id: int,
    ws: ChapterWorkspaceDTO,
    selected_state: dict[str, int | None],
    open_reedit: Callable[[_FlagEntry], None],
) -> Callable[[], Any]:
    entries = _collect_flag_entries(ws)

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

            selected_idx = selected_state["paragraph_index"]
            for entry in entries:
                _render_doubt_card(entry, selected_idx == entry.paragraph_index, open_reedit)

    sidebar_cls = "w-full lg:w-[390px] lg:min-w-[390px] lg:max-w-[390px] shrink-0 gap-4"
    with ui.column().classes(sidebar_cls):
        doubt_cards_panel()
        _render_chronology_section(service, project_id, ws)
        _render_footnotes_section(ws.footnotes)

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
    project_id: int,
    ws: ChapterWorkspaceDTO,
) -> None:
    with ui.card().classes("amalgam-card w-full p-4 gap-3"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("history", size="20px")
            ui.label("Хронологія глави та арки").classes("font-bold text-base")

        summary_area = (
            ui.textarea(label="Подієве саммарі глави", value=ws.chapter_summary)
            .props("rows=3 outlined")
            .classes("w-full")
        )

        def on_save_summary() -> None:
            try:
                service.save_chapter_summary(ws.chapter.id, summary_area.value or "")
            except AmalgamError as exc:
                ui.notify(f"Помилка збереження саммарі: {exc}", type="negative")
                return
            ui.notify("Саммарі глави збережено.", type="positive")
            ui.navigate.to(f"/project/{project_id}/reader/{ws.chapter.id}")

        ui.button("Зберегти саммарі", icon="save", on_click=on_save_summary).props("dense outline")
        _render_arc_and_recent_lists(ws)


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
            ui.label(ch_summary or "Саммарі відсутнє.").classes(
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
    project_id: int,
    chapter_id: int,
    directive: str,
    term_old: str,
    term_new: str,
    force_overwrite: bool,
    submit_btn: ui.button,
    dialog: ui.dialog,
) -> None:
    if not directive:
        ui.notify("Введіть директиву для перередактури.", type="warning")
        return
    submit_btn.disable()
    try:
        await asyncio.to_thread(
            service.request_targeted_reedit,
            chapter_id,
            directive=directive,
            term_old=term_old,
            term_new=term_new,
            force_overwrite=force_overwrite,
        )
    except AmalgamError as exc:
        ui.notify(f"Помилка перередактури: {exc}", type="negative")
        return
    finally:
        submit_btn.enable()
    dialog.close()
    ui.notify("Точкову перередактуру завершено.", type="positive")
    ui.navigate.to(f"/project/{project_id}/reader/{chapter_id}")


def _dialog_header(icon: str, title: str) -> None:
    with ui.row().classes("items-center gap-2"):
        ui.icon(icon, size="22px")
        ui.label(title).classes("text-lg font-bold")


def _create_reedit_dialog(
    service: WorkspaceService,
    project_id: int,
    ws: ChapterWorkspaceDTO,
) -> Callable[[_FlagEntry], None]:
    with ui.dialog() as dialog, ui.card().classes("w-full max-w-xl p-5 gap-3"):
        _dialog_header("auto_fix_high", "Точкова перередактура")
        directive_input = (
            ui.textarea(label="Директива для редактора").props("rows=4 outlined").classes("w-full")
        )
        term_old_input = (
            ui.input(label="Старий термін (необов'язково)").props("outlined").classes("w-full")
        )
        term_new_input = (
            ui.input(label="Новий термін (необов'язково)").props("outlined").classes("w-full")
        )
        force_cb = (
            ui.checkbox("Дозволити перезапис ручної правки", value=False)
            if ws.chapter.is_manually_edited
            else None
        )

        async def on_submit() -> None:
            await _execute_targeted_reedit(
                service=service,
                project_id=project_id,
                chapter_id=ws.chapter.id,
                directive=(directive_input.value or "").strip(),
                term_old=(term_old_input.value or "").strip(),
                term_new=(term_new_input.value or "").strip(),
                force_overwrite=bool(force_cb.value) if force_cb is not None else False,
                submit_btn=submit_btn,
                dialog=dialog,
            )

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Скасувати", on_click=dialog.close).props("flat")
            submit_btn = ui.button(
                "Запустити перередактуру", icon="auto_fix_high", on_click=on_submit
            )

    def open_reedit(entry: _FlagEntry) -> None:
        directive_input.value = _build_reedit_directive(entry)
        term_old_input.value = ""
        term_new_input.value = ""
        if force_cb is not None:
            force_cb.value = False
        dialog.open()

    return open_reedit


def _save_manual_edit_action(
    *,
    service: WorkspaceService,
    project_id: int,
    chapter_id: int,
    stage_value: str,
    new_text: str,
    draft_footnotes: Sequence[dict[str, str]],
    dialog: ui.dialog,
) -> None:
    items = [
        FootnoteItem(marker=row["marker"].strip(), text=row["text"].strip())
        for row in draft_footnotes
        if row["marker"].strip() or row["text"].strip()
    ]
    try:
        service.save_manual_edit(
            chapter_id,
            stage=RevisionStage(stage_value),
            new_text=new_text,
            footnotes=items,
        )
    except AmalgamError as exc:
        ui.notify(f"Помилка збереження правки: {exc}", type="negative")
        return
    dialog.close()
    ui.notify("Ручну правку збережено.", type="positive")
    ui.navigate.to(f"/project/{project_id}/reader/{chapter_id}")


def _create_manual_edit_dialog(
    service: WorkspaceService,
    project_id: int,
    ws: ChapterWorkspaceDTO,
) -> ui.dialog:
    is_draft = not ws.final_text and bool(ws.draft_text)
    initial_stage = RevisionStage.DRAFT.value if is_draft else RevisionStage.FINAL.value
    initial_text = ws.draft_text if is_draft else ws.final_text
    draft_footnotes: list[dict[str, str]] = [
        {"marker": fn.marker, "text": fn.text} for fn in ws.footnotes
    ]

    with ui.dialog() as dialog, ui.card().classes("w-full max-w-4xl p-5 gap-3"):
        _dialog_header("edit", "Ручне редагування глави")
        stage_select = ui.select(
            options={
                RevisionStage.FINAL.value: "Фінал (Stage 3)",
                RevisionStage.DRAFT.value: "Чорновик (Stage 2)",
            },
            label="Етап тексту",
            value=initial_stage,
        ).props("outlined dense").classes("w-64")
        text_area = (
            ui.textarea(label="Текст глави", value=initial_text).props("rows=14 outlined").classes(
                "w-full"
            )
        )
        stage_select.on_value_change(
            lambda e: setattr(
                text_area,
                "value",
                ws.draft_text if e.value == RevisionStage.DRAFT.value else ws.final_text,
            )
        )
        _render_footnote_editor(draft_footnotes)

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Скасувати", on_click=dialog.close).props("flat")
            ui.button(
                "Зберегти ручну правку",
                icon="save",
                on_click=lambda: _save_manual_edit_action(
                    service=service,
                    project_id=project_id,
                    chapter_id=ws.chapter.id,
                    stage_value=str(stage_select.value),
                    new_text=text_area.value or "",
                    draft_footnotes=draft_footnotes,
                    dialog=dialog,
                ),
            )

    return dialog


def _render_footnote_editor(draft_footnotes: list[dict[str, str]]) -> None:
    @ui.refreshable
    def rows_view() -> None:
        if not draft_footnotes:
            ui.label("Виносок немає.").classes("text-xs text-[var(--amalgam-text-muted)]")
            return
        for idx, item in enumerate(draft_footnotes):
            _render_single_footnote_row(draft_footnotes, idx, item, rows_view.refresh)

    def on_add() -> None:
        draft_footnotes.append({"marker": f"[{len(draft_footnotes) + 1}]", "text": ""})
        rows_view.refresh()

    with ui.row().classes("w-full items-center justify-between mt-1"):
        ui.label("Виноски (редагування)").classes("font-semibold text-sm")
        ui.button("Додати виноску", icon="add", on_click=on_add).props("dense outline")
    with ui.column().classes("w-full gap-2 max-h-48 overflow-y-auto"):
        rows_view()


def _render_single_footnote_row(
    draft_footnotes: list[dict[str, str]],
    idx: int,
    item: dict[str, str],
    refresh_fn: Callable[[], Any],
) -> None:
    def on_marker(event: ValueChangeEventArguments) -> None:
        item["marker"] = str(event.value or "")

    def on_text(event: ValueChangeEventArguments) -> None:
        item["text"] = str(event.value or "")

    def on_remove() -> None:
        draft_footnotes.pop(idx)
        refresh_fn()

    with ui.row().classes("w-full items-center gap-2 no-wrap"):
        ui.input(label="Маркер", value=item["marker"], on_change=on_marker).props(
            "dense outlined"
        ).classes("w-28")
        ui.input(label="Текст виноски", value=item["text"], on_change=on_text).props(
            "dense outlined"
        ).classes("flex-1")
        ui.button(icon="delete", on_click=on_remove).props("flat round dense")


def _create_diff_dialog(
    service: WorkspaceService,
    project_id: int,
    ws: ChapterWorkspaceDTO,
) -> ui.dialog:
    with ui.dialog() as dialog, ui.card().classes("w-full max-w-5xl p-5 gap-3"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("history", size="22px")
            ui.label("Історія версій та візуальний Diff").classes("text-lg font-bold")

        if not ws.revisions:
            ui.label("Історія ревізій для цієї глави ще порожня.").classes(
                "text-sm text-[var(--amalgam-text-muted)]"
            )
            ui.button("Закрити", on_click=dialog.close).props("flat")
            return dialog

        _populate_diff_dialog_body(service, project_id, ws, dialog)

    return dialog


def _render_diff_panes() -> tuple[ui.html, ui.html]:
    with ui.element("div").classes("grid grid-cols-1 md:grid-cols-2 gap-3 w-full"):
        with ui.column().classes("amalgam-reader-cell gap-1 max-h-96 overflow-y-auto"):
            ui.label("Стара версія").classes("text-xs font-semibold")
            old_html_view = ui.html("—", sanitize=True).classes("text-sm w-full")
        with ui.column().classes("amalgam-reader-cell gap-1 max-h-96 overflow-y-auto"):
            ui.label("Нова версія").classes("text-xs font-semibold")
            new_html_view = ui.html("—", sanitize=True).classes("text-sm w-full")
    return old_html_view, new_html_view


def _rollback_revision_action(
    *,
    service: WorkspaceService,
    project_id: int,
    chapter_id: int,
    target_rev_id: Any,
    dialog: ui.dialog,
) -> None:
    if target_rev_id is None:
        ui.notify("Оберіть версію для відкату.", type="warning")
        return
    try:
        service.rollback_to_revision(chapter_id, int(target_rev_id))
    except AmalgamError as exc:
        ui.notify(f"Помилка відкату: {exc}", type="negative")
        return
    dialog.close()
    ui.notify("Главу відкочено до вибраної версії.", type="positive")
    ui.navigate.to(f"/project/{project_id}/reader/{chapter_id}")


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


def _populate_diff_dialog_body(
    service: WorkspaceService,
    project_id: int,
    ws: ChapterWorkspaceDTO,
    dialog: ui.dialog,
) -> None:
    rev_by_id: dict[int, RevisionDTO] = {r.id: r for r in ws.revisions}
    rev_options: dict[int, str] = {
        r.id: f"v{r.version_num} ({r.stage.value} — {r.change_reason.value})"
        for r in ws.revisions
    }
    default_new = ws.revisions[-1].id
    default_old = ws.revisions[-2].id if len(ws.revisions) >= 2 else ws.revisions[0].id

    with ui.row().classes("w-full items-center gap-3 flex-wrap"):
        old_select = ui.select(
            options=rev_options, label="Стара версія (або ціль відкату)", value=default_old
        ).props("dense outlined").classes("flex-1 min-w-[220px]")
        new_select = ui.select(
            options=rev_options, label="Нова версія", value=default_new
        ).props("dense outlined").classes("flex-1 min-w-[220px]")

    old_html_view, new_html_view = _render_diff_panes()

    async def on_compare() -> None:
        await _run_diff_compare(
            rev_by_id=rev_by_id,
            old_id=old_select.value,
            new_id=new_select.value,
            old_html_view=old_html_view,
            new_html_view=new_html_view,
        )

    with ui.row().classes("w-full justify-between items-center gap-2 flex-wrap mt-2"):
        ui.button(
            "Відкотити до версії",
            icon="restore",
            color="warning",
            on_click=lambda: _rollback_revision_action(
                service=service,
                project_id=project_id,
                chapter_id=ws.chapter.id,
                target_rev_id=old_select.value,
                dialog=dialog,
            ),
        )
        with ui.row().classes("gap-2"):
            ui.button("Закрити", on_click=dialog.close).props("flat")
            ui.button("Порівняти версії", icon="history", on_click=on_compare)


def _create_chronology_dialog(
    service: WorkspaceService,
    project_id: int,
    ws: ChapterWorkspaceDTO,
) -> ui.dialog:
    with ui.dialog() as dialog, ui.card().classes("w-full max-w-2xl p-5 gap-3"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("notes", size="22px")
                ui.label("Хронологія глави та виноски").classes("text-lg font-bold")
            ui.button("Закрити", on_click=dialog.close).props("flat")
        with ui.column().classes("w-full gap-3 max-h-[75vh] overflow-y-auto"):
            _render_chronology_section(service, project_id, ws)
            _render_footnotes_section(ws.footnotes)
    return dialog
