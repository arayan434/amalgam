"""Екран імпорту та експорту книг для проєкту Amalgam (NiceGUI)."""

from __future__ import annotations

import asyncio
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nicegui import events, ui

from app.core.exceptions import AmalgamError
from app.services.ingestor import IngestCommitResult, IngestPreview
from app.services.workspace_service import BookExportSummaryDTO, WorkspaceService
from app.ui.theme import build_page_shell, render_empty_state

MAX_UPLOAD_BYTES: int = 50 * 1024 * 1024
MAX_UPLOAD_SIZE_BYTES: int = MAX_UPLOAD_BYTES
SUPPORTED_IMPORT_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md", ".fb2", ".epub"})
EXPORT_FORMAT_OPTIONS: dict[str, str] = {
    "epub": "EPUB (електронна книга)",
    "fb2": "FB2 (FictionBook 2.0)",
    "md": "Markdown (.md)",
    "txt": "Звичайний текст (.txt)",
}


@dataclass(slots=True)
class _ImportExportPageState:
    """Локальний стан сторінки імпорту та експорту в межах однієї сесії перегляду."""

    uploaded_name: str | None = None
    uploaded_bytes: bytes | None = None
    preview: IngestPreview | None = None
    commit_result: IngestCommitResult | None = None
    export_summary: BookExportSummaryDTO | None = None


def _sanitize_upload_filename(raw_name: str) -> str:
    """Повертає безпечне базове ім'я файлу та перевіряє дозволене розширення."""
    cleaned = raw_name.replace("\x00", "").strip()
    basename = Path(cleaned).name.strip()
    if not basename or basename in {".", ".."}:
        raise AmalgamError("Некоректне ім'я завантаженого файлу.")
    if Path(basename).suffix.lower() not in SUPPORTED_IMPORT_EXTENSIONS:
        raise AmalgamError(
            "Непідтримуваний формат файлу. Дозволені формати: .txt, .md, .fb2, .epub."
        )
    return basename


def _preview_uploaded_bytes(
    service: WorkspaceService,
    filename: str,
    payload: bytes,
    custom_pattern: str | None,
) -> IngestPreview:
    """Зберігає байти в ізольовану тимчасову директорію, парсить книгу й гарантує очищення."""
    if len(payload) > MAX_UPLOAD_BYTES:
        raise AmalgamError("Розмір файлу перевищує ліміт 50 МБ.")

    safe_name = _sanitize_upload_filename(filename)
    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="amalgam_import_")
    try:
        tmp_root = Path(tmp_dir_obj.name).resolve()
        temp_file = (tmp_root / safe_name).resolve()
        if not temp_file.is_relative_to(tmp_root):
            raise AmalgamError("Виявлено небезпечний шлях тимчасового файлу.")
        temp_file.write_bytes(payload)
        return service.preview_import_file(temp_file, custom_pattern=custom_pattern)
    finally:
        tmp_dir_obj.cleanup()


def _chapter_table_columns() -> list[dict[str, Any]]:
    """Опис колонок таблиці попереднього перегляду глав."""
    return [
        {
            "name": "chapter_number",
            "label": "№",
            "field": "chapter_number",
            "align": "left",
            "sortable": True,
        },
        {
            "name": "title",
            "label": "Назва глави",
            "field": "title",
            "align": "left",
            "sortable": True,
        },
        {
            "name": "char_count",
            "label": "Символів",
            "field": "char_count",
            "align": "right",
            "sortable": True,
        },
        {
            "name": "media_count",
            "label": "Медіа",
            "field": "media_count",
            "align": "right",
            "sortable": True,
        },
    ]


def _build_chapter_rows(preview: IngestPreview) -> list[dict[str, Any]]:
    """Перетворює розпізнані глави у рядки для таблиці NiceGUI."""
    return [
        {
            "chapter_number": chapter.chapter_number,
            "title": chapter.title,
            "char_count": chapter.char_count,
            "media_count": len(chapter.media_anchors),
        }
        for chapter in preview.chapters
    ]


def _render_missing_project(project_id: int, message: str) -> None:
    """Рендерить коректний порожній стан, якщо проєкт не знайдено."""
    build_page_shell(
        page_title=f"Проєкт #{project_id} не знайдено",
        active_nav="import",
        project_id=None,
        project_title=None,
    )
    render_empty_state(
        icon="warning",
        title="Проєкт не знайдено",
        subtitle=message,
        action_label="До списку проєктів",
        on_action=lambda: ui.navigate.to("/"),
    )


def _render_stat_tile(label: str, value: str) -> None:
    """Рендерить компактну плитку метаданих або статистики."""
    with ui.column().classes(
        "p-3 rounded border border-[var(--amalgam-border-subtle)] "
        "bg-[var(--amalgam-surface-alt)] gap-1 min-w-[140px] flex-1"
    ):
        ui.label(label).classes("text-xs text-[var(--amalgam-text-muted)]")
        ui.label(value).classes("text-sm font-semibold break-words")


def _render_preview_metadata(preview: IngestPreview) -> None:
    """Відображає метадані книги та лічильники після парсингу."""
    author_text = preview.author.strip() or "Не вказано"
    with ui.row().classes("w-full gap-3 flex-wrap"):
        _render_stat_tile("Назва книги", preview.title or preview.source_name)
        _render_stat_tile("Автор", author_text)
        _render_stat_tile("Розпізнано глав", str(len(preview.chapters)))
        _render_stat_tile("Витягнуто медіа", str(len(preview.media_items)))


def _render_commit_banner(project_id: int, result: IngestCommitResult) -> None:
    """Відображає результат імпорту глав і посилання на читалку."""
    with ui.row().classes(
        "w-full items-center justify-between gap-4 flex-wrap p-4 rounded-lg "
        "border border-[var(--amalgam-border-subtle)] bg-[var(--amalgam-success-bg)] "
        "text-[var(--amalgam-success-text)]"
    ):
        with ui.row().classes("items-center gap-3"):
            ui.icon("check_circle", size="24px")
            ui.label(
                f"Імпортовано {result.imported_chapters} глав "
                f"(дублікатів пропущено: {result.skipped_duplicates}, "
                f"медіа: {result.saved_media})."
            ).classes("font-medium")
        ui.button(
            "Відкрити читалку та редактор",
            icon="menu_book",
            on_click=lambda: ui.navigate.to(f"/project/{project_id}/reader"),
        ).classes("min-h-[38px]")


def _render_export_stats_card(summary: BookExportSummaryDTO) -> None:
    """Відображає статистику згенерованого файлу експорту."""
    with ui.card().classes("amalgam-card w-full p-4 gap-3"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("check_circle", size="22px").classes("text-[var(--amalgam-success-text)]")
            ui.label(f"Файл сформовано: {summary.file_path.name}").classes("font-semibold")
        with ui.row().classes("w-full gap-3 flex-wrap"):
            _render_stat_tile("Формат", summary.format_code.upper())
            _render_stat_tile("Експортовано глав", str(summary.chapter_count))
            _render_stat_tile("Зображень", str(summary.image_count))
            _render_stat_tile("Виносок", str(summary.footnote_count))


async def _read_upload_bytes_bounded(
    upload_file: Any,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> bytes:
    """Перевіряє розмір завантаження до повного читання в ОЗП і читає обмеженими чанками."""
    size_attr = getattr(upload_file, "size", None)
    if callable(size_attr):
        declared_size = size_attr()
        if isinstance(declared_size, int) and declared_size > max_bytes:
            raise AmalgamError("Розмір файлу перевищує максимально допустимі 50 МБ.")
    elif isinstance(size_attr, int) and size_attr > max_bytes:
        raise AmalgamError("Розмір файлу перевищує максимально допустимі 50 МБ.")

    content_stream = getattr(upload_file, "content", None)
    if (
        content_stream is not None
        and hasattr(content_stream, "seek")
        and hasattr(content_stream, "tell")
    ):
        current_pos = content_stream.tell()
        content_stream.seek(0, os.SEEK_END)
        stream_size = content_stream.tell()
        content_stream.seek(current_pos)
        if stream_size > max_bytes:
            raise AmalgamError("Розмір файлу перевищує максимально допустимі 50 МБ.")

    iterate_fn = getattr(upload_file, "iterate", None)
    if callable(iterate_fn):
        buffer = bytearray()
        async for chunk in iterate_fn(chunk_size=1024 * 1024):
            buffer.extend(chunk)
            if len(buffer) > max_bytes:
                raise AmalgamError("Розмір файлу перевищує максимально допустимі 50 МБ.")
        return bytes(buffer)

    payload = await upload_file.read()
    if len(payload) > max_bytes:
        raise AmalgamError("Розмір файлу перевищує максимально допустимі 50 МБ.")
    return bytes(payload)


async def _handle_upload_event(
    event: events.UploadEventArguments,
    state: _ImportExportPageState,
    status_label: ui.label,
    refresh_preview: Callable[[], Any],
) -> None:
    """Зчитує та валідує завантажений файл у пам'ять сторінки."""
    try:
        safe_name = _sanitize_upload_filename(event.file.name)
        payload = await _read_upload_bytes_bounded(event.file, MAX_UPLOAD_BYTES)
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return

    state.uploaded_name = safe_name
    state.uploaded_bytes = payload
    state.preview = None
    state.commit_result = None
    size_kb = max(1, len(payload) // 1024)
    status_label.set_text(f"Завантажено: {safe_name} ({size_kb} КБ)")
    refresh_preview()
    ui.notify(f"Файл «{safe_name}» готовий до аналізу.", type="info")


async def _handle_preview_click(
    service: WorkspaceService,
    state: _ImportExportPageState,
    regex_input: ui.input,
    preview_btn: ui.button,
    refresh_preview: Callable[[], Any],
) -> None:
    """Запускає парсинг завантаженого файлу у фоновому потоці та оновлює прев'ю."""
    if state.uploaded_bytes is None or state.uploaded_name is None:
        ui.notify("Спочатку оберіть файл книги для аналізу.", type="warning")
        return

    pattern = str(regex_input.value or "").strip() or None
    preview_btn.disable()
    try:
        preview = await asyncio.to_thread(
            _preview_uploaded_bytes,
            service,
            state.uploaded_name,
            state.uploaded_bytes,
            pattern,
        )
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return
    finally:
        preview_btn.enable()

    state.preview = preview
    state.commit_result = None
    refresh_preview()


async def _handle_commit_click(
    service: WorkspaceService,
    project_id: int,
    state: _ImportExportPageState,
    preview: IngestPreview,
    commit_btn: ui.button,
    refresh_preview: Callable[[], Any],
) -> None:
    """Фіксує розпізнані глави та медіа у БД через фоновий потік."""
    commit_btn.disable()
    try:
        result = await asyncio.to_thread(service.commit_import_preview, project_id, preview)
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return
    finally:
        commit_btn.enable()

    state.commit_result = result
    ui.notify(
        f"Імпортовано {result.imported_chapters} глав "
        f"(дублікатів пропущено: {result.skipped_duplicates}, медіа: {result.saved_media})",
        type="positive",
    )
    refresh_preview()


async def _handle_export_click(
    service: WorkspaceService,
    project_id: int,
    state: _ImportExportPageState,
    format_select: ui.select,
    export_btn: ui.button,
    refresh_summary: Callable[[], Any],
) -> None:
    """Генерує файл книги у вибраному форматі та ініціює завантаження."""
    selected_fmt = str(format_select.value or "epub")
    export_btn.disable()
    try:
        summary = await asyncio.to_thread(
            service.export_project_book,
            project_id,
            fmt=selected_fmt,
        )
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return
    finally:
        export_btn.enable()

    state.export_summary = summary
    refresh_summary()
    ui.download(summary.file_path)
    ui.notify(f"Книгу експортовано у {summary.format_code.upper()}.", type="positive")


def _render_preview_content(
    *,
    service: WorkspaceService,
    project_id: int,
    state: _ImportExportPageState,
    refresh_callback: Callable[[], Any],
) -> None:
    """Рендерить або порожній стан прев'ю, або таблицю глав з кнопкою фіксації."""
    preview = state.preview
    if preview is None:
        render_empty_state(
            icon="upload_file",
            title="Дані ще не проаналізовано",
            subtitle=(
                "Завантажте книгу або скористайтеся веб-парсером, "
                "щоб перевірити нарізку глав перед імпортом."
            ),
        )
        return

    _render_preview_metadata(preview)
    ui.table(
        columns=_chapter_table_columns(),
        rows=_build_chapter_rows(preview),
        row_key="chapter_number",
        pagination=15,
    ).classes("w-full")

    commit_btn = ui.button("Імпортувати глави", icon="library_add").classes("min-h-[40px]")
    commit_btn.on_click(
        lambda: _handle_commit_click(
            service, project_id, state, preview, commit_btn, refresh_callback
        )
    )

    if state.commit_result is not None:
        _render_commit_banner(project_id, state.commit_result)


async def _handle_scrape_preview_click(
    service: WorkspaceService,
    state: _ImportExportPageState,
    book_title_input: ui.input,
    urls_textarea: ui.textarea,
    content_selector_input: ui.input,
    title_selector_input: ui.input,
    scrape_btn: ui.button,
    refresh_preview: Callable[[], Any],
) -> None:
    """Запускає парсинг веб-сторінок за URL та CSS-селектором у фоновому потоці."""
    urls = [line.strip() for line in str(urls_textarea.value or "").splitlines() if line.strip()]
    if not urls:
        ui.notify("Вкажіть хоча б один URL для веб-парсингу.", type="warning")
        return

    content_selector = str(content_selector_input.value or "").strip()
    if not content_selector:
        ui.notify("Вкажіть CSS-селектор контенту глави.", type="warning")
        return

    title_selector = str(title_selector_input.value or "").strip() or None
    book_title = str(book_title_input.value or "").strip() or "Веб-імпорт"

    scrape_btn.disable()
    try:
        preview = await asyncio.to_thread(
            service.preview_scrape_urls,
            urls,
            content_selector=content_selector,
            title_selector=title_selector,
            book_title=book_title,
        )
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return
    finally:
        scrape_btn.enable()

    state.preview = preview
    state.commit_result = None
    refresh_preview()
    ui.notify(f"Отримано прев'ю глав з вебу: {len(preview.chapters)}.", type="positive")


def _render_import_section(
    service: WorkspaceService,
    state: _ImportExportPageState,
    refresh_preview: Callable[[], Any],
) -> None:
    """Рендерить секцію завантаження файлу та запуску попереднього перегляду."""
    with ui.card().classes("amalgam-card w-full p-5 gap-4"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("upload_file", size="24px")
            ui.html("Імпорт книги (.txt, .md, .fb2, .epub)", tag="h2").classes(
                "text-lg font-semibold m-0"
            )

        file_status_label = ui.label("Файл не обрано.").classes(
            "text-sm text-[var(--amalgam-text-muted)]"
        )
        regex_input = ui.input(
            label="Кастомний RegExp для заголовків глав (необов'язково)",
            placeholder=r"^Глава\s+\d+.*$",
        ).classes("w-full")

        ui.upload(
            label="Оберіть файл книги (до 50 МБ)",
            auto_upload=True,
            max_file_size=MAX_UPLOAD_BYTES,
            on_upload=lambda e: _handle_upload_event(
                e, state, file_status_label, refresh_preview
            ),
            on_rejected=lambda: ui.notify(
                "Файл відхилено. Перевірте формат (.txt, .md, .fb2, .epub) та ліміт 50 МБ.",
                type="negative",
            ),
        ).props('accept=".txt,.md,.fb2,.epub"').classes("w-full")

        preview_btn = ui.button("Попередній перегляд", icon="preview").classes("min-h-[40px]")
        preview_btn.on_click(
            lambda: _handle_preview_click(
                service, state, regex_input, preview_btn, refresh_preview
            )
        )


def _render_web_scraper_section(
    service: WorkspaceService,
    state: _ImportExportPageState,
    refresh_preview: Callable[[], Any],
) -> None:
    """Рендерить секцію веб-парсера для імпорту глав за URL та CSS-селектором."""
    with ui.card().classes("amalgam-card w-full p-5 gap-4"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("travel_explore", size="24px")
            ui.html("Веб-парсер (за URL та CSS-селектором)", tag="h2").classes(
                "text-lg font-semibold m-0"
            )

        book_title_input = ui.input(
            label="Назва книги (необов'язково)",
            value="Веб-імпорт",
            placeholder="Веб-імпорт",
        ).classes("w-full max-w-md")

        urls_textarea = ui.textarea(
            label="URL-адреси глав (по 1 URL на рядок)",
            placeholder="https://example.com/ch1\nhttps://example.com/ch2",
        ).props("rows=4").classes("w-full")

        with ui.row().classes("w-full gap-4 flex-wrap"):
            content_selector_input = ui.input(
                label="CSS-селектор контенту",
                placeholder="div.chapter-content або article",
            ).classes("flex-1 min-w-[240px]")
            title_selector_input = ui.input(
                label="CSS-селектор заголовка (необов'язково)",
                placeholder="h1.chapter-title",
            ).classes("flex-1 min-w-[240px]")

        scrape_btn = ui.button(
            "Отримати прев'ю з вебу",
            icon="travel_explore",
        ).classes("min-h-[40px]")
        scrape_btn.on_click(
            lambda: _handle_scrape_preview_click(
                service,
                state,
                book_title_input,
                urls_textarea,
                content_selector_input,
                title_selector_input,
                scrape_btn,
                refresh_preview,
            )
        )


def _render_export_section(
    service: WorkspaceService,
    project_id: int,
    state: _ImportExportPageState,
) -> None:
    """Рендерить секцію вибору формату та експорту перекладеної книги."""
    with ui.card().classes("amalgam-card w-full p-5 gap-4"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("download", size="24px")
            ui.html("Експорт книги (.epub, .fb2, .md, .txt)", tag="h2").classes(
                "text-lg font-semibold m-0"
            )

        format_select = ui.select(
            options=EXPORT_FORMAT_OPTIONS,
            value="epub",
            label="Формат експорту",
        ).classes("w-full max-w-md")

        @ui.refreshable
        def render_export_summary() -> None:
            if state.export_summary is not None:
                _render_export_stats_card(state.export_summary)

        export_btn = ui.button("Експортувати книгу", icon="download").classes("min-h-[40px]")
        export_btn.on_click(
            lambda: _handle_export_click(
                service, project_id, state, format_select, export_btn, render_export_summary.refresh
            )
        )

        render_export_summary()


async def _render_io_page(service: WorkspaceService, project_id: int) -> None:
    """Будує сторінку імпорту та експорту для конкретного проєкту."""
    try:
        project = await asyncio.to_thread(service.get_project_card, project_id)
    except AmalgamError as exc:
        _render_missing_project(project_id, str(exc))
        return

    build_page_shell(
        page_title=f"Імпорт та експорт: {project.title}",
        active_nav="import",
        project_id=project_id,
        project_title=project.title,
    )

    state = _ImportExportPageState()

    @ui.refreshable
    def preview_area() -> None:
        _render_preview_content(
            service=service,
            project_id=project_id,
            state=state,
            refresh_callback=preview_area.refresh,
        )

    with ui.column().classes("w-full max-w-6xl gap-6"):
        _render_import_section(service, state, preview_area.refresh)
        _render_web_scraper_section(service, state, preview_area.refresh)
        with ui.card().classes("amalgam-card w-full p-5 gap-4"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("preview", size="24px")
                ui.html("Попередній перегляд та імпорт глав", tag="h2").classes(
                    "text-lg font-semibold m-0"
                )
            preview_area()
        _render_export_section(service, project_id, state)


def register_import_export_page(service: WorkspaceService) -> None:
    """Реєструє маршрути сторінки імпорту та експорту в NiceGUI."""

    @ui.page("/project/{project_id}/import")
    async def _project_import_page(project_id: int) -> None:
        await _render_io_page(service, project_id)

    @ui.page("/project/{project_id}/io")
    async def _project_io_page(project_id: int) -> None:
        await _render_io_page(service, project_id)
