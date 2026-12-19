"""Екран Читалки: таблиця файлів етапів по розділах, переглядач файлів та інструменти."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, cast

from nicegui import ui
from nicegui.events import ValueChangeEventArguments

from app.core.exceptions import (
    AmalgamError,
    CircuitBreakerError,
    ManualEditProtectionError,
    SafetyRefusalError,
)
from app.services.workspace_service import ChapterSummaryDTO, WorkspaceService
from app.ui.reader_helpers import (
    _CHAPTER_TABLE_GRID_STYLE,
    _PIPELINE_MODE_OPTIONS,
    _STATUS_FILTER_OPTIONS,
    PAGE_SIZE,
    SEARCH_DEBOUNCE_SECONDS,
    PipelineMode,
    ReaderStageKey,
    _filter_chapters,
    _format_char_hint,
    _format_stage_file_stats,
    _paginate_items,
    _ReaderListState,
)
from app.ui.reader_stage_viewer import (
    _open_stage_file_viewer_dialog,
    _render_stage_file_button,
)
from app.ui.reader_tools_dialogs import _open_chapter_tools_dialog
from app.ui.theme import (
    build_page_shell,
    render_circuit_breaker_banner,
    render_empty_state,
    render_pagination_controls,
    set_pinned_project,
    status_badge_meta,
)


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
    build_page_shell(page_title="Читалка", active_nav="reader", project_id=project_id)
    body_container = ui.column().classes("w-full gap-3")
    with (
        body_container,
        ui.card().classes(
            "amalgam-card w-full p-8 items-center justify-center gap-3"
        ),
    ):
        ui.spinner(size="lg")
        ui.label("Завантаження читалки...").classes(
            "text-sm text-[var(--amalgam-text-muted)]"
        )

    async def load_and_render() -> None:
        try:
            card = await asyncio.to_thread(service.get_project_card, project_id)
            chapters = await asyncio.to_thread(service.list_chapters, project_id)
        except AmalgamError as exc:
            if body_container.is_deleted:
                return
            body_container.clear()
            with body_container:
                render_empty_state(
                    icon="error_outline",
                    title="Помилка читалки",
                    subtitle=f"Не вдалося відкрити читалку: {exc}",
                    action_label="До проєкту",
                    on_action=lambda: ui.navigate.to(f"/project/{project_id}"),
                )
            return

        if body_container.is_deleted:
            return
        set_pinned_project(project_id, card.title)
        body_container.clear()
        with body_container:
            ui.label(f"Проєкт: {card.title}").classes(
                "text-sm font-medium text-[var(--amalgam-text-muted)]"
            )
            if not chapters:
                render_empty_state(
                    icon="menu_book",
                    title="У проєкті ще немає глав",
                    subtitle=(
                        "Імпортуйте текст твору, щоб переглядати та перекладати файли розділів."
                    ),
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
        _render_chapter_files_table(service, state, list_body.refresh)

    _render_filter_and_run_toolbar(state, list_body.refresh)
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
        ui.card().classes("amalgam-card !min-h-0 w-full p-4 mt-1"),
        ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"),
    ):
        with ui.row().classes("items-center gap-3 flex-wrap"):

            def on_search(event: ValueChangeEventArguments) -> None:
                state.search_query = str(event.value or "")
                if state.search_timer is not None:
                    state.search_timer.cancel()
                    state.search_timer = None

                def _fire_search() -> None:
                    state.search_timer = None
                    state.current_page = 1
                    refresh_body()

                state.search_timer = ui.timer(SEARCH_DEBOUNCE_SECONDS, _fire_search, once=True)

            ui.input(
                label="Пошук розділу",
                placeholder="Номер або назва...",
                value=state.search_query,
                on_change=on_search,
            ).props("dense outlined clearable").classes("w-56")

            def on_status(event: ValueChangeEventArguments) -> None:
                state.status_filter = str(event.value or "all")
                state.current_page = 1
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

    page_items, safe_page, total_pages = _paginate_items(visible, state.current_page, PAGE_SIZE)
    state.current_page = safe_page

    with (
        ui.card().classes("amalgam-card !min-h-0 w-full p-0 overflow-x-auto mt-2"),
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

        for chapter in page_items:
            _render_single_chapter_row(
                service=service,
                state=state,
                chapter=chapter,
                refresh_body=refresh_body,
            )

    def _on_page_change(next_page: int) -> None:
        state.current_page = next_page
        refresh_body()

    render_pagination_controls(
        current_page=safe_page,
        total_pages=total_pages,
        total_items=len(visible),
        on_page_change=_on_page_change,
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
                with ui.row().classes("amalgam-badge amalgam-badge-info w-fit mt-0.5"):
                    ui.icon("lock", size="13px")
                    ui.label("Захищено ручною правкою")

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


__all__: list[str] = [
    "register_reader_page",
    "_filter_chapters",
    "_format_char_hint",
    "_format_stage_file_stats",
    "_paginate_items",
]
