"""Екран Читалки: таблиця файлів етапів по розділах, переглядач файлів та інструменти."""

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
from app.db.models import ChapterStatus, RevisionReason, RevisionStage
from app.services.pipeline import FlagItem, FootnoteItem
from app.services.workspace_service import (
    AlignedParagraphRow,
    ChapterStageFileDTO,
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
ReaderStageKey = Literal["raw", "draft", "final"]

_PIPELINE_MODE_OPTIONS: dict[str, str] = {
    "full": "Повний конвеєр",
    "stage1": "Етап 1 (Глосарій)",
    "stage2": "Етап 2 (Чернетка)",
    "stage3": "Етап 3 (Редактура)",
}

_STATUS_FILTER_OPTIONS: dict[str, str] = {
    "all": "Усі статуси",
    ChapterStatus.NEW.value: "Нові",
    ChapterStatus.EXTRACTED.value: "Етап 1",
    ChapterStatus.TRANSLATED.value: "Перекладено",
    ChapterStatus.EDITED.value: "Відредаговано",
    ChapterStatus.ERROR.value: "Помилка",
}

_STAGE_FILE_META: dict[ReaderStageKey, tuple[str, str]] = {
    "raw": ("Оригінал", "menu_book"),
    "draft": ("Чорновик", "translate"),
    "final": ("Редактура", "check_circle"),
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
    """Нормалізований запис прапорця сумніву для інструментів глави та перередактури."""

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
class _ReaderListState:
    """Локальний стан списку файлів етапів у меню «Читалка»."""

    project_id: int
    project_title: str
    circuit_breaker_tripped: bool
    chapters: list[ChapterSummaryDTO]
    search_query: str = ""
    status_filter: str = "all"
    run_mode: PipelineMode = "full"
    force_overwrite: bool = False
    highlighted_chapter_id: int | None = None
    running_chapter_id: int | None = None


@dataclass(slots=True)
class _ChapterToolsState:
    """Локальний стан діалогу інструментів для окремої глави."""

    ws: ChapterWorkspaceDTO
    selected_paragraph: int | None = None
    inline_diff_old_html: str = ""
    inline_diff_new_html: str = ""


def _format_char_hint(char_count: int) -> str:
    """Форматує кількість символів для компактних кнопок файлів."""
    if char_count <= 0:
        return "0 симв."
    return f"{char_count:,}".replace(",", " ") + " симв."


def _format_stage_file_stats(dto: ChapterStageFileDTO) -> str:
    """Повертає статистику символів і слів для переглядача файла етапу."""
    if not dto.text.strip():
        return "Файл ще не сформовано"
    chars_label = f"{dto.char_count:,}".replace(",", " ")
    words_label = f"{dto.word_count:,}".replace(",", " ")
    return f"{chars_label} симв. · {words_label} слів"


def _filter_chapters(
    chapters: Sequence[ChapterSummaryDTO],
    *,
    search_query: str = "",
    status_filter: str = "all",
) -> list[ChapterSummaryDTO]:
    """Фільтрує список глав за пошуковим запитом та статусом."""
    needle = search_query.strip().lower()
    filtered: list[ChapterSummaryDTO] = []
    for chapter in chapters:
        if status_filter != "all" and chapter.status.value != status_filter:
            continue
        if needle:
            haystack = f"{chapter.chapter_number} глава {chapter.chapter_number} {chapter.title}"
            if needle not in haystack.lower():
                continue
        filtered.append(chapter)
    return filtered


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


def _dialog_header(icon: str, title: str) -> None:
    with ui.row().classes("items-center gap-2"):
        ui.icon(icon, size="22px")
        ui.label(title).classes("text-lg font-bold")


def register_reader_page(service: WorkspaceService) -> None:
    """Реєструє маршрути меню «Читалка» для проєкту."""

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
    *,
    chapter_id: int | None,
    paragraph: int | None,
) -> None:
    async def load_and_render() -> None:
        try:
            card = await asyncio.to_thread(service.get_project_card, project_id)
            chapters = await asyncio.to_thread(service.list_chapters, project_id)
        except AmalgamError as exc:
            _render_error_shell(project_id, f"Не вдалося відкрити читалку: {exc}")
            return

        build_page_shell(
            page_title=f"Читалка — {card.title}",
            active_nav="reader",
            project_id=project_id,
            project_title=card.title,
        )

        if not chapters:
            render_empty_state(
                icon="menu_book",
                title="У проєкті ще немає глав",
                subtitle="Імпортуйте текст твору, щоб переглядати та перекладати файли розділів.",
                action_label="Перейти до імпорту",
                on_action=lambda: ui.navigate.to(f"/project/{project_id}/import"),
            )
            return

        state = _ReaderListState(
            project_id=project_id,
            project_title=card.title,
            circuit_breaker_tripped=card.circuit_breaker_tripped,
            chapters=chapters,
            highlighted_chapter_id=chapter_id,
        )
        await _render_chapter_files_workspace(
            service=service,
            state=state,
            deep_link_chapter_id=chapter_id,
            deep_link_paragraph=paragraph,
        )

    ui.timer(0.01, load_and_render, once=True)


def _render_error_shell(project_id: int, message: str) -> None:
    build_page_shell(page_title="Читалка", active_nav="reader", project_id=project_id)
    render_empty_state(
        icon="error_outline",
        title="Помилка читалки",
        subtitle=message,
        action_label="До проєкту",
        on_action=lambda: ui.navigate.to(f"/project/{project_id}"),
    )


async def _reload_reader_list_state(
    service: WorkspaceService,
    state: _ReaderListState,
    refresh_body: Callable[[], Any],
) -> None:
    try:
        card = await asyncio.to_thread(service.get_project_card, state.project_id)
        chapters = await asyncio.to_thread(service.list_chapters, state.project_id)
    except AmalgamError as exc:
        ui.notify(f"Не вдалося оновити список розділів: {exc}", type="negative")
        return
    state.circuit_breaker_tripped = card.circuit_breaker_tripped
    state.chapters = chapters
    refresh_body()


async def _render_chapter_files_workspace(
    *,
    service: WorkspaceService,
    state: _ReaderListState,
    deep_link_chapter_id: int | None,
    deep_link_paragraph: int | None,
) -> None:
    @ui.refreshable
    def list_body() -> None:
        if state.circuit_breaker_tripped:
            _render_breaker(service, state, list_body.refresh)
        _render_filter_and_run_toolbar(state, list_body.refresh)
        _render_chapter_files_table(service, state, list_body.refresh)

    list_body()

    if deep_link_chapter_id is not None and deep_link_paragraph is not None:

        async def open_deep_link_tools() -> None:
            await _open_chapter_tools_dialog(
                service=service,
                chapter_id=deep_link_chapter_id,
                on_updated=lambda: asyncio.create_task(
                    _reload_reader_list_state(service, state, list_body.refresh)
                ),
                initial_paragraph=deep_link_paragraph,
            )

        ui.timer(0.1, open_deep_link_tools, once=True)


def _render_breaker(
    service: WorkspaceService,
    state: _ReaderListState,
    refresh_body: Callable[[], Any],
) -> None:
    async def on_unlock() -> None:
        try:
            await asyncio.to_thread(service.unlock_circuit_breaker, state.project_id)
        except AmalgamError as exc:
            ui.notify(f"Не вдалося розблокувати конвеєр: {exc}", type="negative")
            return
        ui.notify("Конвеєр розблоковано.", type="positive")
        await _reload_reader_list_state(service, state, refresh_body)

    render_circuit_breaker_banner(
        project_title=state.project_title,
        on_unlock=on_unlock,
    )


def _render_filter_and_run_toolbar(
    state: _ReaderListState,
    refresh_body: Callable[[], Any],
) -> None:
    with (
        ui.card().classes("amalgam-card !min-h-0 w-full p-4 mt-2"),
        ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"),
    ):
            with ui.row().classes("items-center gap-3 flex-wrap"):

                def on_search(event: ValueChangeEventArguments) -> None:
                    state.search_query = str(event.value or "")
                    refresh_body()

                ui.input(
                    label="Пошук розділу",
                    placeholder="Номер або назва...",
                    value=state.search_query,
                    on_change=on_search,
                ).props("dense outlined clearable").classes("w-56")

                def on_status(event: ValueChangeEventArguments) -> None:
                    state.status_filter = str(event.value or "all")
                    refresh_body()

                ui.select(
                    options=_STATUS_FILTER_OPTIONS,
                    label="Статус",
                    value=state.status_filter,
                    on_change=on_status,
                ).props("dense outlined").classes("w-44")

            with ui.row().classes("items-center gap-3 flex-wrap"):

                def on_mode(event: ValueChangeEventArguments) -> None:
                    val = str(event.value or "full")
                    if val in _PIPELINE_MODE_OPTIONS:
                        state.run_mode = cast(PipelineMode, val)

                ui.select(
                    options=_PIPELINE_MODE_OPTIONS,
                    label="Режим запуску",
                    value=state.run_mode,
                    on_change=on_mode,
                ).props("dense outlined").classes("w-48")

                def on_force(event: ValueChangeEventArguments) -> None:
                    state.force_overwrite = bool(event.value)

                ui.checkbox(
                    "Перезапис ручних правок",
                    value=state.force_overwrite,
                    on_change=on_force,
                )


_CHAPTER_TABLE_GRID_STYLE: str = (
    "display: grid; "
    "grid-template-columns: minmax(180px, 2.2fr) minmax(125px, 1.1fr) "
    "repeat(3, minmax(92px, 0.9fr)) minmax(185px, 1.6fr);"
)


def _render_chapter_files_table(
    service: WorkspaceService,
    state: _ReaderListState,
    refresh_body: Callable[[], Any],
) -> None:
    visible = _filter_chapters(
        state.chapters,
        search_query=state.search_query,
        status_filter=state.status_filter,
    )

    if not visible:
        render_empty_state(
            icon="search_off",
            title="Розділи за фільтром не знайдено",
            subtitle="Спробуйте очистити рядок пошуку або змінити фільтр статусу.",
        )
        return

    with (
        ui.card().classes("amalgam-card !min-h-0 w-full p-0 overflow-x-auto mt-3"),
        ui.column().classes("w-full min-w-[760px] gap-0"),
    ):
        with (
            ui.element("div")
            .classes(
                "w-full gap-2 items-center px-4 py-3 text-xs font-bold uppercase tracking-wider "
                "border-b-2 border-[var(--amalgam-border)]"
            )
            .style(
                f"{_CHAPTER_TABLE_GRID_STYLE} "
                "background-color: var(--amalgam-surface-alt); color: var(--amalgam-text);"
            )
        ):
            ui.label("Розділ")
            ui.label("Статус")
            ui.label("Оригінал").classes("text-center")
            ui.label("Чорновик").classes("text-center")
            ui.label("Редактура").classes("text-center")
            ui.label("Дії").classes("text-right")

        for chapter in visible:
            _render_single_chapter_row(
                service=service,
                state=state,
                chapter=chapter,
                refresh_body=refresh_body,
            )


def _render_single_chapter_row(
    *,
    service: WorkspaceService,
    state: _ReaderListState,
    chapter: ChapterSummaryDTO,
    refresh_body: Callable[[], Any],
) -> None:
    is_highlighted = (
        state.highlighted_chapter_id is not None and chapter.id == state.highlighted_chapter_id
    )
    row_cls = "w-full gap-2 items-center px-4 py-3 border-b border-[var(--amalgam-border-subtle)]"
    if is_highlighted:
        row_cls += " bg-[var(--amalgam-surface-alt)]"

    label_text, icon_name, badge_cls = status_badge_meta(chapter.status)
    is_busy = state.running_chapter_id == chapter.id

    async def open_stage_file(stage: ReaderStageKey) -> None:
        try:
            dto = await asyncio.to_thread(service.materialize_chapter_stage_file, chapter.id, stage)
        except AmalgamError as exc:
            ui.notify(f"Не вдалося відкрити файл етапу: {exc}", type="negative")
            return
        _open_stage_file_viewer_dialog(
            service=service,
            initial_dto=dto,
            on_updated=lambda: asyncio.create_task(
                _reload_reader_list_state(service, state, refresh_body)
            ),
        )

    async def on_run_chapter() -> None:
        if state.running_chapter_id is not None:
            ui.notify("Зачекайте завершення поточного перекладу глави.", type="warning")
            return
        state.running_chapter_id = chapter.id
        refresh_body()
        try:
            run_res = await asyncio.to_thread(
                service.run_chapter_pipeline,
                chapter.id,
                mode=state.run_mode,
                force_overwrite=state.force_overwrite,
            )
            flag_note = f" · сумнівів: {len(run_res.flags)}" if run_res.flags else ""
            ui.notify(
                f"Глава {chapter.chapter_number}: {run_res.final_status.value}{flag_note}",
                type="positive",
            )
        except CircuitBreakerError as exc:
            ui.notify(f"Circuit Breaker зупинив конвеєр: {exc}", type="negative")
        except SafetyRefusalError as exc:
            ui.notify(f"Фільтр безпеки ({exc.model_name}): {exc}", type="negative")
        except ManualEditProtectionError as exc:
            ui.notify(f"Ручна правка захищена: {exc}", type="warning")
        except AmalgamError as exc:
            ui.notify(f"Помилка перекладу: {exc}", type="negative")
        finally:
            state.running_chapter_id = None
            await _reload_reader_list_state(service, state, refresh_body)

    async def on_open_tools() -> None:
        await _open_chapter_tools_dialog(
            service=service,
            chapter_id=chapter.id,
            on_updated=lambda: asyncio.create_task(
                _reload_reader_list_state(service, state, refresh_body)
            ),
        )

    with ui.element("div").classes(row_cls).style(_CHAPTER_TABLE_GRID_STYLE):
        with ui.column().classes("gap-0.5 min-w-0"):
            ui.label(f"Глава {chapter.chapter_number}. {chapter.title}").classes(
                "font-semibold text-sm truncate w-full"
            )
            if chapter.is_manually_edited:
                ui.label("Захищено ручною правкою").classes(
                    "text-xs text-[var(--amalgam-info-text)]"
                )

        with (
            ui.row().classes("items-center"),
            ui.row().classes(f"amalgam-badge {badge_cls}"),
        ):
            ui.icon(icon_name, size="14px")
            ui.label(label_text)

        with ui.row().classes("items-center justify-center"):
            _render_stage_file_button(
                label="Файл",
                icon="menu_book",
                hint=_format_char_hint(chapter.char_count),
                available=chapter.char_count > 0,
                on_click=lambda: open_stage_file("raw"),
            )

        with ui.row().classes("items-center justify-center"):
            _render_stage_file_button(
                label="Файл",
                icon="translate",
                hint=_format_char_hint(chapter.draft_char_count),
                available=chapter.has_draft,
                on_click=lambda: open_stage_file("draft"),
            )

        with ui.row().classes("items-center justify-center"):
            _render_stage_file_button(
                label="Файл",
                icon="check_circle",
                hint=_format_char_hint(chapter.final_char_count),
                available=chapter.has_final,
                on_click=lambda: open_stage_file("final"),
            )

        with ui.row().classes("items-center justify-end gap-1.5"):
            run_btn = ui.button(
                "Перекласти",
                icon="play_arrow",
                on_click=on_run_chapter,
            ).props("dense outline no-caps")
            if is_busy:
                run_btn.props(add="loading")
            if state.running_chapter_id is not None:
                run_btn.disable()

            ui.button(
                "Інструменти",
                icon="tune",
                on_click=on_open_tools,
            ).props("dense flat no-caps").tooltip(
                "Сумніви, ручне редагування, історія/Diff, хронологія"
            )


def _render_stage_file_button(
    *,
    label: str,
    icon: str,
    hint: str,
    available: bool,
    on_click: Callable[[], Any],
) -> None:
    if not available:
        ui.label("—").classes("text-xs text-[var(--amalgam-text-muted)] px-2")
        return
    btn = ui.button(label, icon=icon, on_click=on_click).props("dense outline no-caps size=sm")
    btn.tooltip(f"Відкрити файл ({hint})")


def _open_stage_file_viewer_dialog(
    *,
    service: WorkspaceService,
    initial_dto: ChapterStageFileDTO,
    on_updated: Callable[[], Any],
) -> None:
    """Відкриває чистий вбудований переглядач файла етапу глави."""
    dialog, card = _create_auto_cleaned_dialog("w-full max-w-5xl p-5 gap-3")
    current_dto: dict[str, ChapterStageFileDTO] = {"value": initial_dto}

    with card:
        with ui.row().classes("w-full items-center justify-between gap-2"):
            _dialog_header(
                _STAGE_FILE_META[initial_dto.stage][1],
                f"Глава {initial_dto.chapter_number}. {initial_dto.chapter_title}",
            )
            ui.button(icon="close", on_click=dialog.close).props(
                'flat round dense aria-label="Закрити"'
            )

        with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"):
            stage_toggle = ui.toggle(
                {key: meta[0] for key, meta in _STAGE_FILE_META.items()},
                value=initial_dto.stage,
            ).props("no-caps dense")
            stats_label = ui.label("").classes("text-xs text-[var(--amalgam-text-muted)]")

        path_label = ui.label("").classes(
            "text-xs font-mono text-[var(--amalgam-text-muted)] break-all"
        )

        with ui.column().classes(
            "w-full max-h-[64vh] overflow-y-auto amalgam-code p-4 rounded-md"
        ):
            content_label = ui.label("").classes(
                "whitespace-pre-wrap text-sm leading-relaxed select-text w-full"
            )

        with ui.row().classes("w-full justify-between items-center gap-2 flex-wrap pt-1"):
            with ui.row().classes("gap-2 flex-wrap"):
                open_ext_btn = ui.button(
                    "Відкрити у системному редакторі",
                    icon="open_in_new",
                )
                download_btn = ui.button("Завантажити .txt", icon="download").props("outline")
                copy_btn = ui.button("Копіювати текст", icon="content_copy").props("outline")
                edit_btn = ui.button("Редагувати вручну", icon="edit").props("outline")
            ui.button("Закрити", on_click=dialog.close).props("flat")

        def apply_dto(dto: ChapterStageFileDTO) -> None:
            current_dto["value"] = dto
            stats_label.text = _format_stage_file_stats(dto)
            path_label.text = f"Файл: {dto.file_path}" if dto.file_path else "Файл ще не створено"
            has_text = bool(dto.text.strip()) and dto.file_path is not None
            if has_text:
                content_label.text = dto.text
                content_label.classes(remove="italic text-[var(--amalgam-text-muted)]")
                open_ext_btn.enable()
                download_btn.enable()
                copy_btn.enable()
            else:
                content_label.text = (
                    f"Файл етапу «{dto.stage_label}» для цієї глави ще не сформовано."
                )
                content_label.classes(add="italic text-[var(--amalgam-text-muted)]")
                open_ext_btn.disable()
                download_btn.disable()
                copy_btn.disable()
            if dto.stage in ("draft", "final"):
                edit_btn.enable()
            else:
                edit_btn.disable()

        async def on_stage_change(event: ValueChangeEventArguments) -> None:
            next_stage_str = str(event.value or "raw")
            if next_stage_str not in _STAGE_FILE_META:
                return
            next_stage = cast(ReaderStageKey, next_stage_str)
            try:
                dto = await asyncio.to_thread(
                    service.materialize_chapter_stage_file,
                    current_dto["value"].chapter_id,
                    next_stage,
                )
            except AmalgamError as exc:
                ui.notify(f"Не вдалося завантажити етап: {exc}", type="negative")
                return
            if not dialog.is_deleted:
                apply_dto(dto)

        async def on_open_external() -> None:
            dto = current_dto["value"]
            if dto.file_path is None:
                return
            try:
                await asyncio.to_thread(service.open_chapter_stage_in_system_editor, dto.file_path)
            except (AmalgamError, OSError) as exc:
                ui.notify(f"Не вдалося відкрити файл у системі: {exc}", type="negative")
                return
            ui.notify(f"Відкрито файл: {dto.file_path.name}", type="positive")

        def on_download() -> None:
            dto = current_dto["value"]
            if dto.file_path is None or not dto.text.strip():
                return
            ui.download(dto.text.encode("utf-8"), filename=dto.file_path.name)

        async def on_copy() -> None:
            text_to_copy = current_dto["value"].text
            if not text_to_copy.strip():
                return
            await ui.run_javascript(f"navigator.clipboard.writeText({json.dumps(text_to_copy)})")
            ui.notify("Текст файлу скопійовано", type="positive")

        async def on_edit_manual() -> None:
            dto = current_dto["value"]
            try:
                ws = await asyncio.to_thread(service.get_chapter_workspace, dto.chapter_id)
            except AmalgamError as exc:
                ui.notify(f"Не вдалося відкрити редактор: {exc}", type="negative")
                return
            tools_state = _ChapterToolsState(ws=ws)
            dialog.close()
            _open_manual_edit_dialog(
                service=service,
                state=tools_state,
                refresh_all=on_updated,
                initial_stage_override=(
                    RevisionStage.DRAFT.value if dto.stage == "draft" else RevisionStage.FINAL.value
                ),
            )

        stage_toggle.on_value_change(on_stage_change)
        open_ext_btn.on_click(on_open_external)
        download_btn.on_click(on_download)
        copy_btn.on_click(on_copy)
        edit_btn.on_click(on_edit_manual)
        apply_dto(initial_dto)

    dialog.open()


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
                        refresh_all=lambda: tools_view.refresh(),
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
            def refresh_and_sync() -> None:
                tools_view.refresh()
                on_updated()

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
                            refresh_tools=refresh_and_sync,
                            on_updated=on_updated,
                        ),
                    )
                with ui.tab_panel(tab_aligned).classes("p-2 gap-2"):
                    _render_tools_aligned_rows(state.ws.aligned_rows, state.selected_paragraph)
                with ui.tab_panel(tab_diff).classes("p-2"):
                    _render_inline_diff_panes(state)
                with ui.tab_panel(tab_chron).classes("p-2 gap-3"):
                    _render_chronology_section(service, state, refresh_and_sync, on_updated)
                    _render_footnotes_section(state.ws.footnotes)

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
        ui.button(icon="delete", on_click=on_remove).props("flat round dense").tooltip(
            "Видалити виноску"
        )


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
