"""Незмінні DTO-контракти робочого простору Amalgam та чисті мапери ORM -> DTO."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from app.db.models import (
    Chapter,
    ChapterRevision,
    ChapterStatus,
    GlossaryStatus,
    GlossaryTerm,
    LanguagePreset,
    RevisionReason,
    RevisionStage,
)
from app.services.glossary import parse_aliases_json
from app.services.pipeline import FlagItem, FootnoteItem

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ProjectCardDTO:
    """Зведена картка проєкту для дашборду без витоку ORM-об'єктів у UI."""

    id: int
    title: str
    author: str
    description: str
    language_preset_id: int | None
    preset_name: str
    autopilot_mode: bool
    stage1_model: str
    stage2_model: str
    stage3_model: str
    supervisor_model: str
    circuit_breaker_tripped: bool
    total_chapters: int
    edited_chapters: int
    translated_chapters: int
    error_chapters: int
    progress_ratio: float
    active_batches: int
    total_cost_usd: float
    total_input_tokens: int
    total_cached_tokens: int
    total_output_tokens: int
    unresolved_critical_events: int


@dataclass(frozen=True, slots=True)
class ChapterSummaryDTO:
    """Стислі відомості про главу для списку навігації та впливу глосарію."""

    id: int
    project_id: int
    chapter_number: int
    title: str
    status: ChapterStatus
    is_manually_edited: bool
    has_draft: bool
    has_final: bool
    char_count: int
    updated_at: datetime
    draft_char_count: int = 0
    final_char_count: int = 0


@dataclass(frozen=True, slots=True)
class ChapterStageFileDTO:
    """Метадані та вміст окремого текстового файла етапу глави."""

    chapter_id: int
    project_id: int
    chapter_number: int
    chapter_title: str
    stage: Literal["raw", "draft", "final"]
    stage_label: str
    text: str
    file_path: Path | None
    char_count: int
    word_count: int


@dataclass(frozen=True, slots=True)
class LogFileStatusDTO:
    """Стан централізованого файлу логів і останні замасковані рядки."""

    log_path: Path
    logs_dir: Path
    exists: bool
    size_bytes: int
    rotated_count: int
    recent_lines: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AlignedParagraphRow:
    """Абзацно синхронізований рядок 3-колонкового редактора з безпечним HTML."""

    index: int
    raw_text: str
    draft_text: str
    final_text: str
    draft_html: str
    final_html: str
    draft_flags: tuple[FlagItem, ...]
    final_flags: tuple[FlagItem, ...]


@dataclass(frozen=True, slots=True)
class RevisionDTO:
    """Незмінний запис історії версій чорновика або фінального тексту глави."""

    id: int
    chapter_id: int
    stage: RevisionStage
    version_num: int
    text_content: str
    footnotes_json: str
    flags_json: str
    model_name: str
    change_reason: RevisionReason
    created_at: datetime


@dataclass(frozen=True, slots=True)
class GlossaryTermDTO:
    """DTO терміна глосарію для UI без прив'язки до SQLModel-сесії."""

    id: int
    project_id: int
    original_term: str
    translated_term: str
    aliases: tuple[str, ...]
    category: str
    gender_or_notes: str
    first_chapter_num: int
    status: GlossaryStatus


@dataclass(frozen=True, slots=True)
class ChapterWorkspaceDTO:
    """Повний зріз даних для 3-колонкової читалки, прапорців, версій та хронології."""

    project_id: int
    project_title: str
    circuit_breaker_tripped: bool
    chapter: ChapterSummaryDTO
    raw_text: str
    draft_text: str
    final_text: str
    chapter_summary: str
    footnotes: list[FootnoteItem]
    aligned_rows: list[AlignedParagraphRow]
    revisions: list[RevisionDTO]
    arc_summaries: list[tuple[int, int, str]]
    recent_chronology: list[tuple[int, str, str]]
    draft_flags: list[FlagItem]
    final_flags: list[FlagItem]


@dataclass(frozen=True, slots=True)
class UsageSummaryDTO:
    """Агрегована статистика токенів, кешування та вартості LLM."""

    total_input_tokens: int
    total_cached_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    cache_hit_ratio: float
    by_stage: dict[str, dict[str, float | int]]


@dataclass(frozen=True, slots=True)
class ApiKeyStatusDTO:
    """Статус наявності API-ключа провайдера без розкриття секретного значення."""

    provider: str
    env_var: str
    is_configured: bool


@dataclass(frozen=True, slots=True)
class BookExportSummaryDTO:
    """Підсумок експорту книги для UI без жорсткої залежності від модуля експорту."""

    file_path: Path
    format_code: str
    chapter_count: int
    image_count: int
    footnote_count: int


@dataclass(frozen=True, slots=True)
class PresetDTO:
    """Мовний профіль (пресет) для вибору та редагування в UI."""

    id: int
    code: str
    name: str
    source_lang: str
    target_lang: str
    stage1_prompt: str
    stage2_prompt: str
    stage3_prompt: str
    transliteration_rules: str
    is_custom: bool


def _parse_footnotes_json(raw_json: str) -> list[FootnoteItem]:
    """Безпечно розбирає JSON-масив виносок глави."""
    try:
        parsed: Any = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning("Пошкоджений JSON виносок глави: %s", exc)
        return []
    if not isinstance(parsed, list):
        return []

    items: list[FootnoteItem] = []
    for entry in parsed:
        try:
            items.append(FootnoteItem.model_validate(entry))
        except ValidationError as exc:
            logger.warning("Пропущено некоректну виноску: %s", exc)
    return items


def _parse_flags_json(raw_json: str) -> list[FlagItem]:
    """Безпечно розбирає JSON-масив прапорців ревізії."""
    try:
        parsed: Any = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning("Пошкоджений JSON прапорців ревізії: %s", exc)
        return []
    if not isinstance(parsed, list):
        return []

    items: list[FlagItem] = []
    for entry in parsed:
        try:
            items.append(FlagItem.model_validate(entry))
        except ValidationError as exc:
            logger.warning("Пропущено некоректний прапорець: %s", exc)
    return items


def _chapter_to_summary_dto(chapter: Chapter) -> ChapterSummaryDTO:
    """Перетворює ORM-главу у стислий ChapterSummaryDTO."""
    assert chapter.id is not None
    return ChapterSummaryDTO(
        id=chapter.id,
        project_id=chapter.project_id,
        chapter_number=chapter.chapter_number,
        title=chapter.title,
        status=chapter.status,
        is_manually_edited=chapter.is_manually_edited,
        has_draft=bool(chapter.draft_text and chapter.draft_text.strip()),
        has_final=bool(chapter.final_text and chapter.final_text.strip()),
        char_count=len(chapter.raw_text),
        updated_at=chapter.updated_at,
        draft_char_count=len(chapter.draft_text or ""),
        final_char_count=len(chapter.final_text or ""),
    )


def _revision_to_dto(rev: ChapterRevision) -> RevisionDTO:
    """Перетворює ORM-ревізію глави у незмінний RevisionDTO."""
    assert rev.id is not None
    return RevisionDTO(
        id=rev.id,
        chapter_id=rev.chapter_id,
        stage=rev.stage,
        version_num=rev.version_num,
        text_content=rev.text_content,
        footnotes_json=rev.footnotes_json,
        flags_json=rev.flags_json,
        model_name=rev.model_name,
        change_reason=rev.change_reason,
        created_at=rev.created_at,
    )


def _glossary_to_dto(term: GlossaryTerm) -> GlossaryTermDTO:
    """Перетворює ORM-термін глосарію у GlossaryTermDTO."""
    assert term.id is not None
    return GlossaryTermDTO(
        id=term.id,
        project_id=term.project_id,
        original_term=term.original_term,
        translated_term=term.translated_term,
        aliases=tuple(parse_aliases_json(term.aliases_json)),
        category=term.category,
        gender_or_notes=term.gender_or_notes,
        first_chapter_num=term.first_chapter_num,
        status=term.status,
    )


def _preset_to_dto(preset: LanguagePreset) -> PresetDTO:
    """Перетворює ORM-пресет мови у PresetDTO."""
    assert preset.id is not None
    return PresetDTO(
        id=preset.id,
        code=preset.code,
        name=preset.name,
        source_lang=preset.source_lang,
        target_lang=preset.target_lang,
        stage1_prompt=preset.stage1_prompt,
        stage2_prompt=preset.stage2_prompt,
        stage3_prompt=preset.stage3_prompt,
        transliteration_rules=preset.transliteration_rules,
        is_custom=preset.is_custom,
    )


__all__ = [
    "AlignedParagraphRow",
    "ApiKeyStatusDTO",
    "BookExportSummaryDTO",
    "ChapterStageFileDTO",
    "ChapterSummaryDTO",
    "ChapterWorkspaceDTO",
    "GlossaryTermDTO",
    "LogFileStatusDTO",
    "PresetDTO",
    "ProjectCardDTO",
    "RevisionDTO",
    "UsageSummaryDTO",
    "_chapter_to_summary_dto",
    "_glossary_to_dto",
    "_parse_flags_json",
    "_parse_footnotes_json",
    "_preset_to_dto",
    "_revision_to_dto",
]
