"""Константи, моделі стану та чисті допоміжні функції екрана «Читалка»."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from nicegui import ui

from app.db.models import ChapterStatus, RevisionReason, RevisionStage
from app.services.pipeline import FlagItem
from app.services.workspace_service import (
    ChapterStageFileDTO,
    ChapterSummaryDTO,
    ChapterWorkspaceDTO,
    RevisionDTO,
)
from app.ui.theme import DEFAULT_PAGE_SIZE, paginate_items

PipelineMode = Literal["full", "stage1", "stage2", "stage3"]
ReaderStageKey = Literal["raw", "draft", "final"]

PAGE_SIZE: int = DEFAULT_PAGE_SIZE
SEARCH_DEBOUNCE_SECONDS: float = 0.25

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

_CHAPTER_TABLE_GRID_STYLE: str = (
    "display: grid; "
    "grid-template-columns: minmax(180px, 2.2fr) minmax(125px, 1.1fr) "
    "repeat(3, minmax(92px, 0.9fr)) minmax(185px, 1.6fr);"
)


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
    current_page: int = 1
    search_timer: ui.timer | None = None


@dataclass(slots=True)
class _ChapterToolsState:
    """Локальний стан діалогу інструментів для окремої глави."""

    ws: ChapterWorkspaceDTO
    selected_paragraph: int | None = None
    inline_diff_old_html: str = ""
    inline_diff_new_html: str = ""


_paginate_items = paginate_items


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
