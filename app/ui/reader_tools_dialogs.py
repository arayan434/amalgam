"""Модальне вікно інструментів глави: сумніви, Diff, хронологія, ручні правки та відкат."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Sequence
from typing import Any

from nicegui import ui
from nicegui.events import ValueChangeEventArguments

from app.core.exceptions import AmalgamError, ManualEditProtectionError
from app.db.models import RevisionStage
from app.services.pipeline import FootnoteItem
from app.services.workspace_service import (
    AlignedParagraphRow,
    ChapterWorkspaceDTO,
    RevisionDTO,
    WorkspaceService,
    compute_word_diff_html,
)
from app.ui.reader_helpers import (
    _build_reedit_directive,
    _ChapterToolsState,
    _collect_flag_entries,
    _create_auto_cleaned_dialog,
    _dialog_header,
    _EditableFootnote,
    _flag_visual_meta,
    _FlagEntry,
    _format_revision_label,
)


async def _reload_tools_state(
    service: WorkspaceService,
    state: _ChapterToolsState,
    refresh_tools: Callable[[], Any],
    on_updated: Callable[[], Any],
) -> bool:
    try:
        ws = await asyncio.to_thread(service.get_chapter_workspace, state.ws.chapter.id)
    except AmalgamError as exc:
        ui.notify(f"Не вдалося оновити дані глави: {exc}", type="negative")
        return False
    state.ws = ws
    await _refresh_inline_diff(state)
    refresh_tools()
    on_updated()
    return True


async def _refresh_inline_diff(state: _ChapterToolsState) -> None:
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


async def _open_chapter_tools_dialog(
    *,
    service: WorkspaceService,
    chapter_id: int,
    on_updated: Callable[[], Any],
    initial_paragraph: int | None = None,
) -> None:
    """Відкриває модальне вікно інструментів глави (сумніви, правки, Diff, хронологія)."""
    try:
        ws = await asyncio.to_thread(service.get_chapter_workspace, chapter_id)
    except AmalgamError as exc:
        ui.notify(f"Не вдалося завантажити інструменти глави: {exc}", type="negative")
        return

    valid_para: int | None = None
    if initial_paragraph is not None and any(
        row.index == initial_paragraph for row in ws.aligned_rows
    ):
        valid_para = initial_paragraph

    state = _ChapterToolsState(ws=ws, selected_paragraph=valid_para)
    await _refresh_inline_diff(state)

    dialog, card = _create_auto_cleaned_dialog("w-full max-w-6xl p-5 gap-3")
    with card:
        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
            _dialog_header(
                "tune",
                f"Інструменти: Глава {ws.chapter.chapter_number}. {ws.chapter.title}",
            )
            with ui.row().classes("gap-2"):
                ui.button(
                    "Редагувати вручну",
                    icon="edit",
                    on_click=lambda: _open_manual_edit_dialog(
                        service=service,
                        state=state,
                        refresh_all=_refresh_tools_and_table,
                    ),
                ).props("outline dense")
                ui.button(
                    "Історія та порівняння",
                    icon="history",
                    on_click=lambda: _open_diff_dialog(
                        service=service,
                        state=state,
                        refresh_all=lambda: tools_view.refresh(),
                        on_updated=on_updated,
                    ),
                ).props("outline dense")
                ui.button(icon="close", on_click=dialog.close).props(
                    'flat round dense aria-label="Закрити"'
                )

        @ui.refreshable
        def tools_view() -> None:
            default_tab = "aligned" if state.selected_paragraph is not None else "doubts"
            with ui.tabs().classes("w-full") as tabs:
                tab_doubts = ui.tab("doubts", label="Картка сумнівів", icon="warning")
                tab_aligned = ui.tab("aligned", label="Абзаци", icon="view_column")
                tab_diff = ui.tab("diff", label="Зміни (Diff)", icon="difference")
                tab_chron = ui.tab("chronology", label="Хронологія та виноски", icon="history")

            with ui.tab_panels(tabs, value=default_tab).classes(
                "w-full max-h-[65vh] overflow-y-auto"
            ):
                with ui.tab_panel(tab_doubts).classes("p-2 gap-3"):
                    _render_doubt_list(
                        state=state,
                        open_reedit=lambda entry: _open_reedit_dialog(
                            service=service,
                            state=state,
                            entry=entry,
                            refresh_tools=_refresh_tools_and_table,
                            on_updated=on_updated,
                        ),
                    )
                with ui.tab_panel(tab_aligned).classes("p-2 gap-2"):
                    _render_tools_aligned_rows(state.ws.aligned_rows, state.selected_paragraph)
                with ui.tab_panel(tab_diff).classes("p-2"):
                    _render_inline_diff_panes(state)
                with ui.tab_panel(tab_chron).classes("p-2 gap-3"):
                    _render_chronology_section(
                        service, state, _refresh_tools_and_table, on_updated
                    )
                    _render_footnotes_section(state.ws.footnotes)

        def _refresh_tools_and_table() -> None:
            tools_view.refresh()
            on_updated()

        tools_view()

    dialog.open()


def _render_doubt_list(
    *,
    state: _ChapterToolsState,
    open_reedit: Callable[[_FlagEntry], None],
) -> None:
    entries = _collect_flag_entries(state.ws)
    if not entries:
        ui.label("Сумнівів перекладу для цієї глави не виявлено.").classes(
            "text-sm text-[var(--amalgam-text-muted)] py-2"
        )
        return

    for entry in entries:
        is_selected = (
            state.selected_paragraph is not None
            and entry.paragraph_index == state.selected_paragraph
        )
        _render_doubt_card(entry, is_selected, open_reedit)


def _render_doubt_card(
    entry: _FlagEntry,
    is_selected: bool,
    on_reedit: Callable[[_FlagEntry], None],
) -> None:
    icon_name, level_label, badge_cls = _flag_visual_meta(entry.flag.level)
    highlight_cls = "ring-2 ring-[var(--amalgam-accent)]" if is_selected else ""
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


def _render_tools_aligned_rows(
    rows: Sequence[AlignedParagraphRow],
    highlighted_paragraph: int | None,
) -> None:
    if not rows:
        ui.label("Абзаци відсутні.").classes("text-sm text-[var(--amalgam-text-muted)]")
        return

    for row in rows:
        is_highlighted = highlighted_paragraph is not None and row.index == highlighted_paragraph
        highlight_cls = (
            "ring-2 ring-[var(--amalgam-accent)] border border-[var(--amalgam-accent)] rounded-md"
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
            with ui.column().classes("amalgam-reader-cell gap-1"):
                ui.html(row.draft_html or "—", sanitize=True).classes("text-sm w-full")
            with ui.column().classes("amalgam-reader-cell gap-1"):
                ui.html(row.final_html or "—", sanitize=True).classes("text-sm w-full")


def _render_inline_diff_panes(state: _ChapterToolsState) -> None:
    if not state.ws.draft_text and not state.ws.final_text:
        ui.label("Недостатньо даних для порівняння чорновика та фіналу.").classes(
            "text-sm text-[var(--amalgam-text-muted)]"
        )
        return
    with ui.element("div").classes("grid grid-cols-1 md:grid-cols-2 gap-3 w-full"):
        with ui.column().classes("amalgam-reader-cell gap-1"):
            ui.label("Чорновик").classes("text-xs font-semibold")
            ui.html(state.inline_diff_old_html or "—", sanitize=True).classes("text-sm w-full")
        with ui.column().classes("amalgam-reader-cell gap-1"):
            ui.label("Фінал").classes("text-xs font-semibold")
            ui.html(state.inline_diff_new_html or "—", sanitize=True).classes("text-sm w-full")


def _render_chronology_section(
    service: WorkspaceService,
    state: _ChapterToolsState,
    refresh_tools: Callable[[], Any],
    on_updated: Callable[[], Any],
) -> None:
    with ui.card().classes("amalgam-card w-full p-4 gap-3"):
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
            await _reload_tools_state(service, state, refresh_tools, on_updated)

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


def _open_reedit_dialog(
    *,
    service: WorkspaceService,
    state: _ChapterToolsState,
    entry: _FlagEntry,
    refresh_tools: Callable[[], Any],
    on_updated: Callable[[], Any],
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
            directive = (directive_input.value or "").strip()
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
                    term_old=(term_old_input.value or "").strip(),
                    term_new=(term_new_input.value or "").strip(),
                    force_overwrite=bool(force_cb.value) if force_cb is not None else False,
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
            await _reload_tools_state(service, state, refresh_tools, on_updated)

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Скасувати", on_click=dialog.close).props("flat")
            submit_btn = ui.button(
                "Запустити перередактуру",
                icon="auto_fix_high",
                on_click=on_submit,
            )

    dialog.open()


def _open_manual_edit_dialog(
    *,
    service: WorkspaceService,
    state: _ChapterToolsState,
    refresh_all: Callable[[], Any],
    initial_stage_override: str | None = None,
) -> None:
    ws = state.ws
    if initial_stage_override in (RevisionStage.DRAFT.value, RevisionStage.FINAL.value):
        initial_stage = initial_stage_override
    else:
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
        stage_select = (
            ui.select(
                options={
                    RevisionStage.FINAL.value: "Фінал (Етап 3)",
                    RevisionStage.DRAFT.value: "Чорновик (Етап 2)",
                },
                label="Етап тексту",
                value=initial_stage,
            )
            .props("outlined dense")
            .classes("w-64")
        )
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
                    stage=RevisionStage(str(stage_select.value)),
                    new_text=text_area.value or "",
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
            try:
                updated_ws = await asyncio.to_thread(
                    service.get_chapter_workspace,
                    state.ws.chapter.id,
                )
            except AmalgamError:
                refresh_all()
                return
            state.ws = updated_ws
            await _refresh_inline_diff(state)
            refresh_all()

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
        ui.button(icon="delete", on_click=on_remove).props(
            'flat round dense aria-label="Видалити виноску"'
        ).tooltip("Видалити виноску")


async def _open_diff_dialog(
    *,
    service: WorkspaceService,
    state: _ChapterToolsState,
    refresh_all: Callable[[], Any],
    on_updated: Callable[[], Any],
) -> None:
    await _reload_tools_state(service, state, refresh_all, on_updated)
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

        rev_by_id: dict[int, RevisionDTO] = {r.id: r for r in revisions}
        rev_options: dict[int, str] = {r.id: _format_revision_label(r) for r in revisions}
        default_new = revisions[-1].id
        default_old = revisions[-2].id if len(revisions) >= 2 else revisions[0].id

        async def on_compare(_: ValueChangeEventArguments | None = None) -> None:
            old_id = old_select.value
            new_id = new_select.value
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

        with ui.element("div").classes("grid grid-cols-1 md:grid-cols-2 gap-3 w-full"):
            with ui.column().classes("amalgam-reader-cell gap-1 max-h-96 overflow-y-auto"):
                ui.label("Стара версія").classes("text-xs font-semibold")
                old_html_view = ui.html("—", sanitize=True).classes("text-sm w-full")
            with ui.column().classes("amalgam-reader-cell gap-1 max-h-96 overflow-y-auto"):
                ui.label("Нова версія").classes("text-xs font-semibold")
                new_html_view = ui.html("—", sanitize=True).classes("text-sm w-full")

        async def on_rollback() -> None:
            target_id = old_select.value
            if target_id is None:
                ui.notify("Оберіть версію для відкату.", type="warning")
                return
            rollback_btn.disable()
            rollback_btn.props(add="loading")
            try:
                await asyncio.to_thread(
                    service.rollback_to_revision,
                    state.ws.chapter.id,
                    int(target_id),
                )
            except AmalgamError as exc:
                ui.notify(f"Помилка відкату: {exc}", type="negative")
                return
            finally:
                rollback_btn.props(remove="loading")
                rollback_btn.enable()
            dialog.close()
            ui.notify("Главу відкочено до вибраної версії.", type="positive")
            await _reload_tools_state(service, state, refresh_all, on_updated)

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

    dialog.open()
    await on_compare()
