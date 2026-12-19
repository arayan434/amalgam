"""Кнопки файлів етапів та вбудований переглядач файлів глави."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any, cast

from nicegui import ui
from nicegui.events import ValueChangeEventArguments

from app.core.exceptions import AmalgamError
from app.db.models import RevisionStage
from app.services.workspace_service import ChapterStageFileDTO, WorkspaceService
from app.ui.reader_helpers import (
    _STAGE_FILE_META,
    ReaderStageKey,
    _ChapterToolsState,
    _create_auto_cleaned_dialog,
    _dialog_header,
    _format_stage_file_stats,
)
from app.ui.reader_tools_dialogs import _open_manual_edit_dialog


def _render_stage_file_button(
    *,
    label: str,
    icon: str,
    hint: str,
    available: bool,
    on_click: Callable[[], Any],
) -> None:
    """Рендерить компактну кнопку відкриття файла етапу або прочерк, якщо файл відсутній."""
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
