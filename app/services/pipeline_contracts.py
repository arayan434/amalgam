"""Контракти даних, константи та Pydantic-схеми триетапного конвеєра перекладу."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.schema_utils import build_strict_json_schema
from app.db.models import ChapterStatus

DEFAULT_CHUNK_MAX_CHARS: int = 11_000
DEFAULT_CHUNK_OVERLAP_PARAGRAPHS: int = 2
MAX_SUMMARY_UPDATE_CHARS: int = 600


class ExtractedTermPayload(BaseModel):
    """Pydantic-схема терміна глосарію з відповіді Етапу 1."""

    original_term: str
    translated_term: str
    aliases: list[str] = Field(default_factory=list)
    category: str = "other"
    gender_or_notes: str = ""


class LLMFlagPayload(BaseModel):
    """LLM-орієнтована схема прапорця без внутрішніх backend-полів."""

    paragraph_index: int = Field(ge=0)
    quote: str
    level: Literal["warning", "critical"]
    explanation: str


class LLMStage1Output(BaseModel):
    """Суворий JSON-контракт Етапу 1 для передачі у response_format LLM."""

    terms: list[ExtractedTermPayload] = Field(default_factory=list)
    chapter_summary: str
    flags: list[LLMFlagPayload] = Field(default_factory=list)


class FlagItem(BaseModel):
    """Позначка сумніву або помилки перекладу, прив'язана до абзацу."""

    paragraph_index: int = Field(ge=0)
    quote: str
    level: Literal["warning", "critical"]
    explanation: str
    matched_paragraph_index: int | None = None


class FootnoteItem(BaseModel):
    """Літературна виноска (примітка перекладача) з Етапу 3."""

    marker: str
    text: str


class Stage1Output(BaseModel):
    """Суворий JSON-контракт Етапу 1 (NER + подієве саммарі)."""

    terms: list[ExtractedTermPayload] = Field(default_factory=list)
    chapter_summary: str
    flags: list[FlagItem] = Field(default_factory=list)


def build_stage1_response_format() -> dict[str, Any]:
    """Формує суворий response_format JSON Schema для Етапу 1 (OpenAI/Gemini strict)."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "stage1_output",
            "strict": True,
            "schema": build_strict_json_schema(LLMStage1Output),
        },
    }


class Stage2Output(BaseModel):
    """Структурований результат Етапу 2 (Перекладач)."""

    translation: str
    flags: list[FlagItem] = Field(default_factory=list)


class Stage3Output(BaseModel):
    """Структурований результат Етапу 3 (Літературний редактор)."""

    edited_text: str
    footnotes: list[FootnoteItem] = Field(default_factory=list)
    summary_update: str | None = None
    flags: list[FlagItem] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TextChunk:
    """Абзацно-узгоджений фрагмент тексту з перекриттям попереднього контексту."""

    index: int
    text: str
    overlap_context: str
    start_paragraph_index: int


@dataclass(frozen=True, slots=True)
class PipelineRunResult:
    """Підсумок проходження глави через конвеєр перекладу."""

    chapter_id: int
    final_status: ChapterStatus
    paused_for_review: bool
    flags: list[FlagItem]
