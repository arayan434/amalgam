"""Триетапний конвеєр перекладу: чанкінг, парсинг контрактів, оркестрація та ревізії."""

from __future__ import annotations

import difflib
import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar, cast
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml import ElementTree as DefusedET
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import Engine, func
from sqlmodel import col, select

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AnchorIntegrityError,
    LLMOutputParseError,
    ManualEditProtectionError,
    PipelineError,
)
from app.db.models import (
    Chapter,
    ChapterRevision,
    ChapterStatus,
    EventLevel,
    LanguagePreset,
    Project,
    RevisionReason,
    RevisionStage,
    SystemEvent,
    utc_now,
)
from app.db.session import get_engine, get_session
from app.services.glossary import (
    ChronologyService,
    ExtractedTermInput,
    GlossaryService,
    PresetService,
)
from app.services.ingestor import IMG_ANCHOR_RE
from app.services.llm_gateway import LLMGateway

DEFAULT_CHUNK_MAX_CHARS: int = 11_000
DEFAULT_CHUNK_OVERLAP_PARAGRAPHS: int = 2
FUZZY_MATCH_THRESHOLD: float = 0.55

_FENCE_RE: re.Pattern[str] = re.compile(
    r"^\s*```(?:[a-zA-Z0-9_-]+)?\s*\n?(.*?)\n?\s*```\s*$",
    flags=re.DOTALL,
)
_BARE_AMP_RE: re.Pattern[str] = re.compile(
    r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)"
)
_XML_COMMENT_RE: re.Pattern[str] = re.compile(r"<!--.*?-->", flags=re.DOTALL)
_FLAG_BLOCK_RE: re.Pattern[str] = re.compile(
    r"<flag\b([^>]*?)(?:/>|>(.*?)</flag>)",
    flags=re.DOTALL | re.IGNORECASE,
)
_ATTR_RE: re.Pattern[str] = re.compile(
    r"""(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)')""",
    flags=re.DOTALL,
)


class ExtractedTermPayload(BaseModel):
    """Pydantic-схема терміна глосарію з відповіді Етапу 1."""

    original_term: str
    translated_term: str
    aliases: list[str] = Field(default_factory=list)
    category: str = "other"
    gender_or_notes: str = ""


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


def _split_paragraphs(text: str) -> list[str]:
    return [para.strip() for para in text.split("\n\n") if para.strip()]


def _format_overlap(paragraphs: Sequence[str], overlap_paragraphs: int) -> str:
    if not paragraphs or overlap_paragraphs <= 0:
        return ""
    return "\n\n".join(paragraphs[-overlap_paragraphs:])


def split_into_chunks(
    text: str,
    *,
    max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
    overlap_paragraphs: int = DEFAULT_CHUNK_OVERLAP_PARAGRAPHS,
) -> list[TextChunk]:
    """Ділить текст по межах абзаців (\\n\\n) із перекриттям останніх N абзаців."""
    if max_chars <= 0:
        raise ValueError("max_chars має бути додатним числом.")

    overlap_count = max(0, overlap_paragraphs)
    if len(text) <= max_chars:
        return [
            TextChunk(
                index=0,
                text=text,
                overlap_context="",
                start_paragraph_index=0,
            )
        ]

    paragraphs = _split_paragraphs(text)
    if not paragraphs:
        return [TextChunk(index=0, text=text, overlap_context="", start_paragraph_index=0)]

    chunks: list[TextChunk] = []
    current_paras: list[str] = []
    current_len = 0
    start_idx = 0
    prev_paras: list[str] = []

    for idx, para in enumerate(paragraphs):
        sep_len = 2 if current_paras else 0
        if current_paras and current_len + sep_len + len(para) > max_chars:
            chunks.append(
                TextChunk(
                    index=len(chunks),
                    text="\n\n".join(current_paras),
                    overlap_context=_format_overlap(prev_paras, overlap_count),
                    start_paragraph_index=start_idx,
                )
            )
            prev_paras = current_paras
            current_paras = [para]
            current_len = len(para)
            start_idx = idx
        else:
            current_paras.append(para)
            current_len += sep_len + len(para)

    if current_paras:
        chunks.append(
            TextChunk(
                index=len(chunks),
                text="\n\n".join(current_paras),
                overlap_context=_format_overlap(prev_paras, overlap_count),
                start_paragraph_index=start_idx,
            )
        )
    return chunks


def _pair_chunks_for_stage3(
    raw_text: str,
    draft_text: str,
    *,
    max_chars: int,
    overlap_paragraphs: int,
) -> list[tuple[TextChunk, TextChunk]]:
    """Формує узгоджені пари чанків (raw, draft) для Етапу 3."""
    if len(raw_text) <= max_chars and len(draft_text) <= max_chars:
        return [
            (
                TextChunk(index=0, text=raw_text, overlap_context="", start_paragraph_index=0),
                TextChunk(index=0, text=draft_text, overlap_context="", start_paragraph_index=0),
            )
        ]

    raw_paras = _split_paragraphs(raw_text)
    draft_paras = _split_paragraphs(draft_text)
    if raw_paras and len(raw_paras) == len(draft_paras):
        return _lockstep_chunk_pairs(raw_paras, draft_paras, max_chars, overlap_paragraphs)

    raw_chunks = split_into_chunks(
        raw_text, max_chars=max_chars, overlap_paragraphs=overlap_paragraphs
    )
    if len(raw_chunks) <= 1 or len(draft_paras) < len(raw_chunks):
        return [
            (
                TextChunk(index=0, text=raw_text, overlap_context="", start_paragraph_index=0),
                TextChunk(index=0, text=draft_text, overlap_context="", start_paragraph_index=0),
            )
        ]

    pairs: list[tuple[TextChunk, TextChunk]] = []
    total_draft = len(draft_paras)
    prev_slice: list[str] = []
    for idx, raw_chunk in enumerate(raw_chunks):
        start_d = (idx * total_draft) // len(raw_chunks)
        end_d = ((idx + 1) * total_draft) // len(raw_chunks)
        seg = draft_paras[start_d:end_d]
        draft_chunk = TextChunk(
            index=idx,
            text="\n\n".join(seg),
            overlap_context=_format_overlap(prev_slice, overlap_paragraphs),
            start_paragraph_index=start_d,
        )
        pairs.append((raw_chunk, draft_chunk))
        prev_slice = seg
    return pairs


def _lockstep_chunk_pairs(
    raw_paras: list[str],
    draft_paras: list[str],
    max_chars: int,
    overlap_paragraphs: int,
) -> list[tuple[TextChunk, TextChunk]]:
    pairs: list[tuple[TextChunk, TextChunk]] = []
    cur_raw: list[str] = []
    cur_draft: list[str] = []
    raw_len = 0
    draft_len = 0
    start_idx = 0
    prev_raw: list[str] = []
    prev_draft: list[str] = []

    for idx, (rp, dp) in enumerate(zip(raw_paras, draft_paras, strict=True)):
        sep = 2 if cur_raw else 0
        exceeds = (raw_len + sep + len(rp) > max_chars) or (
            draft_len + sep + len(dp) > max_chars
        )
        if cur_raw and exceeds:
            pairs.append(
                (
                    TextChunk(
                        index=len(pairs),
                        text="\n\n".join(cur_raw),
                        overlap_context=_format_overlap(prev_raw, overlap_paragraphs),
                        start_paragraph_index=start_idx,
                    ),
                    TextChunk(
                        index=len(pairs),
                        text="\n\n".join(cur_draft),
                        overlap_context=_format_overlap(prev_draft, overlap_paragraphs),
                        start_paragraph_index=start_idx,
                    ),
                )
            )
            prev_raw, prev_draft = cur_raw, cur_draft
            cur_raw, cur_draft = [rp], [dp]
            raw_len, draft_len = len(rp), len(dp)
            start_idx = idx
        else:
            cur_raw.append(rp)
            cur_draft.append(dp)
            raw_len += sep + len(rp)
            draft_len += sep + len(dp)

    if cur_raw:
        pairs.append(
            (
                TextChunk(
                    index=len(pairs),
                    text="\n\n".join(cur_raw),
                    overlap_context=_format_overlap(prev_raw, overlap_paragraphs),
                    start_paragraph_index=start_idx,
                ),
                TextChunk(
                    index=len(pairs),
                    text="\n\n".join(cur_draft),
                    overlap_context=_format_overlap(prev_draft, overlap_paragraphs),
                    start_paragraph_index=start_idx,
                ),
            )
        )
    return pairs


def _strip_markdown_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    match = _FENCE_RE.match(stripped)
    if match is not None:
        return match.group(1).strip()
    return stripped


def _extract_tag_content(raw_text: str, tag: str) -> str | None:
    pattern = re.compile(rf"<{tag}\b[^>]*>(.*?)</{tag}>", flags=re.DOTALL | re.IGNORECASE)
    match = pattern.search(raw_text)
    return match.group(1) if match is not None else None


def _escape_bare_ampersands(xml_fragment: str) -> str:
    return _BARE_AMP_RE.sub("&amp;", xml_fragment)


def _parse_xml_root_safe(xml_fragment: str) -> Element:
    escaped = _escape_bare_ampersands(xml_fragment)
    return cast(Element, DefusedET.fromstring(f"<root>{escaped}</root>"))


def _child_text(elem: Element, child_name: str) -> str | None:
    for child in elem:
        if child.tag.lower() == child_name.lower():
            return (child.text or "").strip()
    return None


def _flag_from_element(elem: Element) -> FlagItem:
    para_raw = elem.attrib.get("paragraph_index") or _child_text(elem, "paragraph_index")
    level_raw = elem.attrib.get("level") or _child_text(elem, "level") or "warning"
    quote_raw = elem.attrib.get("quote")
    if quote_raw is None:
        quote_raw = _child_text(elem, "quote") or ""
    expl_raw = elem.attrib.get("explanation")
    if expl_raw is None:
        expl_raw = _child_text(elem, "explanation") or (elem.text or "").strip()

    if para_raw is None:
        raise LLMOutputParseError("У тезі <flag> відсутній paragraph_index.")
    try:
        return FlagItem.model_validate(
            {
                "paragraph_index": int(para_raw),
                "level": level_raw.strip().lower(),
                "quote": quote_raw,
                "explanation": expl_raw,
            }
        )
    except (ValueError, ValidationError) as exc:
        raise LLMOutputParseError(f"Некоректні дані <flag>: {exc}") from exc


def _parse_flags_regex_fallback(body: str) -> list[FlagItem]:
    matches = list(_FLAG_BLOCK_RE.finditer(body))
    if not matches:
        raise LLMOutputParseError("Не вдалося розпізнати жодного <flag> у блоці <flags>.")

    items: list[FlagItem] = []
    for match in matches:
        attr_str, inner = match.group(1), match.group(2) or ""
        attrs: dict[str, str] = {}
        for am in _ATTR_RE.finditer(attr_str):
            attrs[am.group(1).lower()] = am.group(2) if am.group(2) is not None else am.group(3)

        quote_val = attrs.get("quote")
        if quote_val is None:
            quote_val = (_extract_tag_content(inner, "quote") or "").strip()
        expl_val = attrs.get("explanation")
        if expl_val is None:
            expl_val = (_extract_tag_content(inner, "explanation") or "").strip()
        para_raw = attrs.get("paragraph_index") or (
            _extract_tag_content(inner, "paragraph_index") or ""
        ).strip()
        level_raw = attrs.get("level") or (
            _extract_tag_content(inner, "level") or "warning"
        ).strip()

        if not para_raw:
            raise LLMOutputParseError("У тезі <flag> відсутній paragraph_index.")
        try:
            items.append(
                FlagItem.model_validate(
                    {
                        "paragraph_index": int(para_raw),
                        "level": level_raw.lower(),
                        "quote": quote_val,
                        "explanation": expl_val,
                    }
                )
            )
        except (ValueError, ValidationError) as exc:
            raise LLMOutputParseError(f"Некоректні дані <flag>: {exc}") from exc
    return items


def _parse_flags_block(raw_block: str | None) -> list[FlagItem]:
    if raw_block is None:
        return []
    body = _strip_markdown_fences(raw_block)
    cleaned_no_comments = _XML_COMMENT_RE.sub("", body).strip()
    if not cleaned_no_comments:
        return []

    if cleaned_no_comments.startswith("["):
        try:
            data = json.loads(cleaned_no_comments)
            if not isinstance(data, list):
                raise LLMOutputParseError("JSON у <flags> має бути масивом.")
            return [FlagItem.model_validate(item) for item in data]
        except (json.JSONDecodeError, ValidationError) as exc:
            raise LLMOutputParseError(f"Помилка парсингу JSON у <flags>: {exc}") from exc

    try:
        root = _parse_xml_root_safe(cleaned_no_comments)
    except DefusedXmlException as exc:
        raise LLMOutputParseError(f"Небезпечний XML у <flags>: {exc}") from exc
    except ParseError:
        return _parse_flags_regex_fallback(cleaned_no_comments)

    if root.text and root.text.strip():
        raise LLMOutputParseError("Нерозпізнаний текст у блоці <flags>.")
    flags: list[FlagItem] = []
    for child in root:
        if child.tag.lower() != "flag" or (child.tail and child.tail.strip()):
            raise LLMOutputParseError(f"Неочікуваний елемент у <flags>: <{child.tag}>.")
        flags.append(_flag_from_element(child))
    return flags


def _parse_footnotes_block(raw_block: str | None) -> list[FootnoteItem]:
    if raw_block is None:
        return []
    body = _strip_markdown_fences(raw_block)
    cleaned_no_comments = _XML_COMMENT_RE.sub("", body).strip()
    if not cleaned_no_comments:
        return []

    if cleaned_no_comments.startswith("["):
        try:
            data = json.loads(cleaned_no_comments)
            if not isinstance(data, list):
                raise LLMOutputParseError("JSON у <footnotes> має бути масивом.")
            return [FootnoteItem.model_validate(item) for item in data]
        except (json.JSONDecodeError, ValidationError) as exc:
            raise LLMOutputParseError(f"Помилка парсингу JSON у <footnotes>: {exc}") from exc

    try:
        root = _parse_xml_root_safe(cleaned_no_comments)
    except (DefusedXmlException, ParseError) as exc:
        raise LLMOutputParseError(f"Некоректний XML у <footnotes>: {exc}") from exc

    if root.text and root.text.strip():
        raise LLMOutputParseError("Нерозпізнаний текст у блоці <footnotes>.")

    items: list[FootnoteItem] = []
    for child in root:
        if child.tag.lower() != "footnote" or (child.tail and child.tail.strip()):
            raise LLMOutputParseError(f"Неочікуваний елемент у <footnotes>: <{child.tag}>.")
        marker = (child.attrib.get("marker") or _child_text(child, "marker") or "").strip()
        text = (child.attrib.get("text") or _child_text(child, "text") or child.text or "").strip()
        if not marker or not text:
            raise LLMOutputParseError("Тег <footnote> повинен містити marker і текст.")
        items.append(FootnoteItem(marker=marker, text=text))
    return items


def parse_stage1_json(raw_text: str) -> Stage1Output:
    """Парсить і валідує JSON-відповідь Етапу 1 (з урахуванням markdown-блоків)."""
    cleaned = _strip_markdown_fences(raw_text)
    if not cleaned:
        raise LLMOutputParseError("Порожня відповідь LLM на Етапі 1.")
    try:
        return Stage1Output.model_validate_json(cleaned)
    except ValidationError as exc:
        raise LLMOutputParseError(f"Некоректний JSON Етапу 1: {exc}") from exc


def parse_stage2_xml(raw_text: str) -> Stage2Output:
    """Безпечно витягує <translation> та <flags> із відповіді Етапу 2."""
    raw_translation = _extract_tag_content(raw_text, "translation")
    if raw_translation is None or not raw_translation.strip():
        raise LLMOutputParseError("Відповідь Етапу 2 не містить непорожній тег <translation>.")

    flags = _parse_flags_block(_extract_tag_content(raw_text, "flags"))
    return Stage2Output(translation=raw_translation.strip(), flags=flags)


def parse_stage3_xml(raw_text: str) -> Stage3Output:
    """Безпечно витягує <edited_text>, <footnotes>, <summary_update> і <flags> Етапу 3."""
    raw_edited = _extract_tag_content(raw_text, "edited_text")
    if raw_edited is None or not raw_edited.strip():
        raise LLMOutputParseError("Відповідь Етапу 3 не містить непорожній тег <edited_text>.")

    footnotes = _parse_footnotes_block(_extract_tag_content(raw_text, "footnotes"))
    flags = _parse_flags_block(_extract_tag_content(raw_text, "flags"))
    raw_summary = _extract_tag_content(raw_text, "summary_update")
    summary_update = raw_summary.strip() if raw_summary and raw_summary.strip() else None

    return Stage3Output(
        edited_text=raw_edited.strip(),
        footnotes=footnotes,
        summary_update=summary_update,
        flags=flags,
    )


def validate_media_anchors(source_text: str, output_text: str) -> None:
    """Перевіряє 100% збереження всіх якорів [[IMG:xxx]] між джерелом та результатом."""
    source_counts = Counter(IMG_ANCHOR_RE.findall(source_text))
    if not source_counts:
        return

    output_counts = Counter(IMG_ANCHOR_RE.findall(output_text))
    missing = [
        anchor for anchor, expected in source_counts.items() if output_counts[anchor] < expected
    ]
    if missing:
        raise AnchorIntegrityError(
            f"Втрачено або пошкоджено якорі ілюстрацій: {', '.join(missing)}",
            missing_anchors=tuple(missing),
        )


def _fuzzy_paragraph_ratio(quote_lower: str, para_lower: str) -> float:
    sm = difflib.SequenceMatcher(None, quote_lower, para_lower)
    ratio = sm.ratio()
    if len(para_lower) > len(quote_lower) >= 10:
        longest = sm.find_longest_match(0, len(quote_lower), 0, len(para_lower))
        if longest.size >= 4:
            start = max(0, longest.b - longest.a)
            window = para_lower[start : start + len(quote_lower) + 4]
            window_ratio = difflib.SequenceMatcher(None, quote_lower, window).ratio()
            ratio = max(ratio, window_ratio)
    return ratio


def align_flags_to_paragraphs(text: str, flags: Sequence[FlagItem]) -> list[FlagItem]:
    """Прив'язує цитати сумнівів до реальних індексів абзаців (exact + difflib fallback)."""
    if not flags:
        return []

    paragraphs = _split_paragraphs(text)
    aligned: list[FlagItem] = []

    for flag in flags:
        quote = flag.quote.strip()
        matched_idx: int | None = None

        if paragraphs and quote:
            if 0 <= flag.paragraph_index < len(paragraphs) and quote in paragraphs[
                flag.paragraph_index
            ]:
                matched_idx = flag.paragraph_index
            else:
                for idx, para in enumerate(paragraphs):
                    if quote in para:
                        matched_idx = idx
                        break

            if matched_idx is None:
                quote_lower = quote.lower()
                best_ratio = 0.0
                best_idx: int | None = None
                for idx, para in enumerate(paragraphs):
                    score = _fuzzy_paragraph_ratio(quote_lower, para.lower())
                    if score > best_ratio:
                        best_ratio = score
                        best_idx = idx
                if best_idx is not None and best_ratio >= FUZZY_MATCH_THRESHOLD:
                    matched_idx = best_idx

        aligned.append(flag.model_copy(update={"matched_paragraph_index": matched_idx}))

    return aligned


def _wrap_xml_section(tag: str, content: str, *, empty_placeholder: str = "") -> str:
    stripped = content.strip()
    if stripped.lower().startswith(f"<{tag}"):
        return stripped
    body = stripped if stripped else empty_placeholder
    return f"<{tag}>\n{body}\n</{tag}>" if body else f"<{tag}></{tag}>"


_ParsedT = TypeVar("_ParsedT")


def _offset_flags(flags: Sequence[FlagItem], offset: int) -> list[FlagItem]:
    return [
        flag.model_copy(update={"paragraph_index": flag.paragraph_index + offset})
        for flag in flags
    ]


class PipelineOrchestrator:
    """Оркестратор триетапного конвеєра перекладу (Prompt Caching, чанкінг, ревізії)."""

    def __init__(
        self,
        *,
        gateway: LLMGateway,
        engine: Engine | None = None,
        settings: Settings | None = None,
        glossary_service: GlossaryService | None = None,
        chronology_service: ChronologyService | None = None,
        preset_service: PresetService | None = None,
        chunk_max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
        chunk_overlap_paragraphs: int = DEFAULT_CHUNK_OVERLAP_PARAGRAPHS,
    ) -> None:
        self._gateway = gateway
        self._settings = settings or get_settings()
        self._engine = engine or get_engine(self._settings)
        self._glossary_service = glossary_service or GlossaryService(
            engine=self._engine, settings=self._settings
        )
        self._chronology_service = chronology_service or ChronologyService(
            engine=self._engine, settings=self._settings
        )
        self._preset_service = preset_service or PresetService(
            engine=self._engine, settings=self._settings
        )
        self._chunk_max_chars = chunk_max_chars
        self._chunk_overlap_paragraphs = chunk_overlap_paragraphs

    def run_stage1(self, chapter_id: int, *, force_overwrite: bool = False) -> Stage1Output:
        """Етап 1: витягує терміни, саммарі (2-3 речення) та прапорці у JSON Schema."""
        chapter, project = self._load_chapter_and_project(chapter_id)
        self._ensure_can_overwrite(chapter, force_overwrite=force_overwrite)
        project_id = project.id
        assert project_id is not None

        preset, model = self._resolve_preset_and_model(project, stage="stage1")
        static_prefix = self._build_static_prefix(
            project_id, preset, stage="stage1", before_chapter=chapter.chapter_number
        )
        dynamic_context = self._build_dynamic_context(
            project_id, chapter.chapter_number, chapter.raw_text
        )
        source_xml = _wrap_xml_section("source_text", chapter.raw_text)
        messages = [
            {"role": "system", "content": static_prefix},
            {"role": "user", "content": f"{dynamic_context}\n\n{source_xml}"},
        ]
        parsed = self._complete_and_parse(
            project_id=project_id,
            chapter_id=chapter_id,
            stage="stage1",
            model=model,
            messages=messages,
            parser_fn=parse_stage1_json,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "stage1_output",
                    "strict": True,
                    "schema": Stage1Output.model_json_schema(),
                },
            },
        )

        aligned_flags = align_flags_to_paragraphs(chapter.raw_text, parsed.flags)
        term_inputs = [
            ExtractedTermInput(
                original_term=t.original_term,
                translated_term=t.translated_term,
                aliases=tuple(t.aliases),
                category=t.category,
                gender_or_notes=t.gender_or_notes,
            )
            for t in parsed.terms
        ]
        self._glossary_service.upsert_extracted_terms(
            project_id, chapter.chapter_number, term_inputs
        )
        summary = parsed.chapter_summary.strip()
        self._persist_stage1_result(project_id, chapter_id, summary, aligned_flags)
        return Stage1Output(terms=parsed.terms, chapter_summary=summary, flags=aligned_flags)

    def run_stage2(
        self,
        chapter_id: int,
        *,
        change_reason: RevisionReason = RevisionReason.INITIAL,
        force_overwrite: bool = False,
    ) -> Stage2Output:
        """Етап 2: літературний переклад глави (із чанкінгом та перевіркою якорів)."""
        chapter, project = self._load_chapter_and_project(chapter_id)
        self._ensure_can_overwrite(chapter, force_overwrite=force_overwrite)
        project_id = project.id
        assert project_id is not None

        preset, model = self._resolve_preset_and_model(project, stage="stage2")
        static_prefix = self._build_static_prefix(
            project_id, preset, stage="stage2", before_chapter=chapter.chapter_number
        )
        chronology_xml = self._build_recent_chronology_xml(project_id, chapter.chapter_number)

        chunks = split_into_chunks(
            chapter.raw_text,
            max_chars=self._chunk_max_chars,
            overlap_paragraphs=self._chunk_overlap_paragraphs,
        )
        translated_parts: list[str] = []
        raw_flags: list[FlagItem] = []

        for chunk in chunks:
            messages = self._build_chunk_messages(
                project_id=project_id,
                static_prefix=static_prefix,
                chronology_xml=chronology_xml,
                raw_chunk=chunk,
            )
            parsed = self._complete_and_parse(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model=model,
                messages=messages,
                parser_fn=parse_stage2_xml,
            )
            translated_parts.append(parsed.translation)
            raw_flags.extend(_offset_flags(parsed.flags, chunk.start_paragraph_index))

        merged_translation = "\n\n".join(part for part in translated_parts if part)
        return self._persist_stage2_result(
            chapter_id=chapter_id,
            project_id=project_id,
            raw_text=chapter.raw_text,
            translation=merged_translation,
            raw_flags=raw_flags,
            model=model,
            change_reason=change_reason,
        )

    def run_stage3(
        self,
        chapter_id: int,
        *,
        change_reason: RevisionReason = RevisionReason.INITIAL,
        force_overwrite: bool = False,
    ) -> Stage3Output:
        """Етап 3: літературне редагування, виноски та фіналізація ревізії."""
        chapter, project = self._load_chapter_and_project(chapter_id)
        self._ensure_can_overwrite(chapter, force_overwrite=force_overwrite)
        if not chapter.draft_text or not chapter.draft_text.strip():
            raise PipelineError(
                f"Неможливо виконати Етап 3 для глави id={chapter_id}: відсутній чорновик."
            )

        project_id = project.id
        assert project_id is not None

        preset, model = self._resolve_preset_and_model(project, stage="stage3")
        static_prefix = self._build_static_prefix(
            project_id, preset, stage="stage3", before_chapter=chapter.chapter_number
        )
        chronology_xml = self._build_recent_chronology_xml(project_id, chapter.chapter_number)
        chunk_pairs = _pair_chunks_for_stage3(
            chapter.raw_text,
            chapter.draft_text,
            max_chars=self._chunk_max_chars,
            overlap_paragraphs=self._chunk_overlap_paragraphs,
        )

        edited_parts: list[str] = []
        all_footnotes: list[FootnoteItem] = []
        summary_parts: list[str] = []
        raw_flags: list[FlagItem] = []

        for raw_chunk, draft_chunk in chunk_pairs:
            messages = self._build_chunk_messages(
                project_id=project_id,
                static_prefix=static_prefix,
                chronology_xml=chronology_xml,
                raw_chunk=raw_chunk,
                draft_chunk=draft_chunk,
            )
            parsed = self._complete_and_parse(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage3",
                model=model,
                messages=messages,
                parser_fn=parse_stage3_xml,
            )
            edited_parts.append(parsed.edited_text)
            all_footnotes.extend(parsed.footnotes)
            if parsed.summary_update:
                summary_parts.append(parsed.summary_update)
            raw_flags.extend(_offset_flags(parsed.flags, draft_chunk.start_paragraph_index))

        merged_edited = "\n\n".join(part for part in edited_parts if part)
        merged_summary = " ".join(summary_parts).strip() or None
        return self._persist_stage3_result(
            chapter_id=chapter_id,
            project_id=project_id,
            raw_text=chapter.raw_text,
            edited_text=merged_edited,
            footnotes=all_footnotes,
            summary_update=merged_summary,
            raw_flags=raw_flags,
            model=model,
            change_reason=change_reason,
        )

    def run_chapter(
        self,
        chapter_id: int,
        *,
        force_overwrite: bool = False,
        resume_after_review: bool = False,
    ) -> PipelineRunResult:
        """Запускає главу в режимі Автопілоту або Напівавтомату (пауза після Етапу 1)."""
        chapter, project = self._load_chapter_and_project(chapter_id)
        self._ensure_can_overwrite(chapter, force_overwrite=force_overwrite)

        if project.autopilot_mode:
            self.run_stage1(chapter_id, force_overwrite=force_overwrite)
            self.run_stage2(chapter_id, force_overwrite=force_overwrite)
            s3 = self.run_stage3(chapter_id, force_overwrite=force_overwrite)
            return PipelineRunResult(
                chapter_id=chapter_id,
                final_status=ChapterStatus.EDITED,
                paused_for_review=False,
                flags=s3.flags,
            )

        if chapter.status == ChapterStatus.EXTRACTED:
            if not resume_after_review:
                return PipelineRunResult(
                    chapter_id=chapter_id,
                    final_status=ChapterStatus.EXTRACTED,
                    paused_for_review=True,
                    flags=[],
                )
            self.run_stage2(chapter_id, force_overwrite=force_overwrite)
            s3 = self.run_stage3(chapter_id, force_overwrite=force_overwrite)
            return PipelineRunResult(
                chapter_id=chapter_id,
                final_status=ChapterStatus.EDITED,
                paused_for_review=False,
                flags=s3.flags,
            )

        if resume_after_review and chapter.status == ChapterStatus.TRANSLATED:
            s3 = self.run_stage3(chapter_id, force_overwrite=force_overwrite)
            return PipelineRunResult(
                chapter_id=chapter_id,
                final_status=ChapterStatus.EDITED,
                paused_for_review=False,
                flags=s3.flags,
            )

        s1 = self.run_stage1(chapter_id, force_overwrite=force_overwrite)
        return PipelineRunResult(
            chapter_id=chapter_id,
            final_status=ChapterStatus.EXTRACTED,
            paused_for_review=True,
            flags=s1.flags,
        )

    def run_chapters(
        self,
        chapter_ids: Sequence[int],
        *,
        skip_manually_edited: bool = True,
        force_overwrite: bool = False,
    ) -> list[PipelineRunResult]:
        """Пакетно запускає переклад переліку глав із захистом ручних правок."""
        results: list[PipelineRunResult] = []
        for chapter_id in chapter_ids:
            chapter, _ = self._load_chapter_and_project(chapter_id)
            if chapter.is_manually_edited and skip_manually_edited and not force_overwrite:
                continue
            results.append(self.run_chapter(chapter_id, force_overwrite=force_overwrite))
        return results

    def targeted_reedit_chapter(
        self,
        chapter_id: int,
        *,
        directive: str,
        term_old: str = "",
        term_new: str = "",
        force_overwrite: bool = False,
    ) -> Stage3Output:
        """Точкова перередактура глави за директивою (збереження граматичного узгодження)."""
        chapter, project = self._load_chapter_and_project(chapter_id)
        self._ensure_can_overwrite(chapter, force_overwrite=force_overwrite)
        base_text = chapter.final_text or chapter.draft_text
        if not base_text or not base_text.strip():
            raise PipelineError(
                f"Немає тексту (draft/final) для перередактури глави id={chapter_id}."
            )

        project_id = project.id
        assert project_id is not None

        preset, model = self._resolve_preset_and_model(project, stage="stage3")
        static_prefix = self._build_static_prefix(
            project_id, preset, stage="stage3", before_chapter=chapter.chapter_number
        )
        dynamic_context = self._build_dynamic_context(
            project_id, chapter.chapter_number, chapter.raw_text
        )

        directive_lines = [directive.strip()]
        if term_old or term_new:
            directive_lines.append(
                f"Заміна терміна: '{term_old}' -> '{term_new}' "
                "(з урахуванням українських відмінків і граматичного узгодження, "
                "без переписування решти тексту)."
            )
        reedit_xml = _wrap_xml_section("reedit_directive", "\n".join(directive_lines))
        user_content = "\n\n".join(
            [
                dynamic_context,
                reedit_xml,
                _wrap_xml_section("source_text", chapter.raw_text),
                _wrap_xml_section("draft_text", base_text),
            ]
        )
        messages = [
            {"role": "system", "content": static_prefix},
            {"role": "user", "content": user_content},
        ]

        parsed = self._complete_and_parse(
            project_id=project_id,
            chapter_id=chapter_id,
            stage="stage3",
            model=model,
            messages=messages,
            parser_fn=parse_stage3_xml,
        )

        return self._persist_stage3_result(
            chapter_id=chapter_id,
            project_id=project_id,
            raw_text=chapter.raw_text,
            edited_text=parsed.edited_text,
            footnotes=parsed.footnotes,
            summary_update=parsed.summary_update,
            raw_flags=parsed.flags,
            model=model,
            change_reason=RevisionReason.TARGETED_REEDIT,
        )

    def save_manual_edit(
        self,
        chapter_id: int,
        *,
        stage: RevisionStage,
        new_text: str,
        footnotes_json: str | None = None,
    ) -> ChapterRevision:
        """Зберігає ручну правку користувача, фіксує захист і створює нову ревізію."""
        with get_session(self._engine) as session:
            chapter = session.get(Chapter, chapter_id)
            if chapter is None:
                raise PipelineError(f"Главу id={chapter_id} не знайдено.")

            chapter.is_manually_edited = True
            chapter.updated_at = utc_now()
            if stage == RevisionStage.DRAFT:
                chapter.draft_text = new_text
                resolved_footnotes = footnotes_json if footnotes_json is not None else "[]"
            else:
                chapter.final_text = new_text
                if footnotes_json is not None:
                    chapter.footnotes_json = footnotes_json
                resolved_footnotes = chapter.footnotes_json
            session.add(chapter)

            next_ver = self._next_revision_version(session, chapter_id, stage)
            revision = ChapterRevision(
                chapter_id=chapter_id,
                stage=stage,
                version_num=next_ver,
                text_content=new_text,
                footnotes_json=resolved_footnotes,
                flags_json="[]",
                model_name="manual",
                change_reason=RevisionReason.MANUAL_EDIT,
            )
            session.add(revision)
            session.flush()
            session.refresh(revision)
            return revision

    def get_chapter_revisions(
        self,
        chapter_id: int,
        *,
        stage: RevisionStage | None = None,
    ) -> list[ChapterRevision]:
        """Повертає незмінну історію версій глави впорядковану за номером версії."""
        with get_session(self._engine) as session:
            stmt = select(ChapterRevision).where(ChapterRevision.chapter_id == chapter_id)
            if stage is not None:
                stmt = stmt.where(ChapterRevision.stage == stage)
            stmt = stmt.order_by(col(ChapterRevision.version_num), col(ChapterRevision.id))
            return list(session.exec(stmt).all())

    def rollback_to_revision(self, chapter_id: int, revision_id: int) -> ChapterRevision:
        """Відкочує текст глави до вибраної ревізії, створюючи нову версію в історії."""
        with get_session(self._engine) as session:
            chapter = session.get(Chapter, chapter_id)
            if chapter is None:
                raise PipelineError(f"Главу id={chapter_id} не знайдено.")

            target = session.get(ChapterRevision, revision_id)
            if target is None or target.chapter_id != chapter_id:
                raise PipelineError(
                    f"Ревізія id={revision_id} не належить главі id={chapter_id}."
                )

            if target.stage == RevisionStage.DRAFT:
                chapter.draft_text = target.text_content
                if chapter.status == ChapterStatus.NEW:
                    chapter.status = ChapterStatus.TRANSLATED
            else:
                chapter.final_text = target.text_content
                chapter.footnotes_json = target.footnotes_json
                chapter.status = ChapterStatus.EDITED
            chapter.updated_at = utc_now()
            session.add(chapter)

            next_ver = self._next_revision_version(session, chapter_id, target.stage)
            new_revision = ChapterRevision(
                chapter_id=chapter_id,
                stage=target.stage,
                version_num=next_ver,
                text_content=target.text_content,
                footnotes_json=target.footnotes_json,
                flags_json=target.flags_json,
                model_name=target.model_name,
                change_reason=RevisionReason.MANUAL_EDIT,
            )
            session.add(new_revision)
            session.flush()
            session.refresh(new_revision)
            return new_revision

    def _complete_and_parse(
        self,
        *,
        project_id: int,
        chapter_id: int,
        stage: str,
        model: str,
        messages: list[dict[str, Any]],
        parser_fn: Callable[[str], _ParsedT],
        response_format: dict[str, Any] | None = None,
    ) -> _ParsedT:
        response = self._gateway.complete(
            project_id=project_id,
            chapter_id=chapter_id,
            stage=stage,
            model=model,
            messages=messages,
            response_format=response_format,
        )
        try:
            return parser_fn(response.content)
        except LLMOutputParseError as exc:
            self._gateway.record_parsing_failure(
                project_id, chapter_id=chapter_id, detail=str(exc)
            )
            raise

    def _build_chunk_messages(
        self,
        *,
        project_id: int,
        static_prefix: str,
        chronology_xml: str,
        raw_chunk: TextChunk,
        draft_chunk: TextChunk | None = None,
    ) -> list[dict[str, Any]]:
        glossary_xml = self._build_glossary_xml(project_id, raw_chunk.text)
        sections = [glossary_xml, chronology_xml]
        context_source = draft_chunk if draft_chunk is not None else raw_chunk
        if context_source.overlap_context:
            sections.append(
                _wrap_xml_section("previous_context", context_source.overlap_context)
            )
        sections.append(_wrap_xml_section("source_text", raw_chunk.text))
        if draft_chunk is not None:
            sections.append(_wrap_xml_section("draft_text", draft_chunk.text))
        return [
            {"role": "system", "content": static_prefix},
            {"role": "user", "content": "\n\n".join(sections)},
        ]

    def _persist_stage1_result(
        self,
        project_id: int,
        chapter_id: int,
        summary: str,
        aligned_flags: list[FlagItem],
    ) -> None:
        with get_session(self._engine) as session:
            db_chapter = session.get(Chapter, chapter_id)
            if db_chapter is None:
                raise PipelineError(f"Главу id={chapter_id} не знайдено.")
            db_chapter.chapter_summary = summary
            db_chapter.status = ChapterStatus.EXTRACTED
            db_chapter.updated_at = utc_now()
            session.add(db_chapter)
            self._log_critical_flags(session, project_id, chapter_id, "stage1", aligned_flags)

    def _persist_stage2_result(
        self,
        *,
        chapter_id: int,
        project_id: int,
        raw_text: str,
        translation: str,
        raw_flags: list[FlagItem],
        model: str,
        change_reason: RevisionReason,
    ) -> Stage2Output:
        self._validate_anchors_or_record(project_id, chapter_id, raw_text, translation)
        aligned_flags = align_flags_to_paragraphs(translation, raw_flags)
        flags_json = json.dumps([f.model_dump() for f in aligned_flags], ensure_ascii=False)

        with get_session(self._engine) as session:
            db_chapter = session.get(Chapter, chapter_id)
            if db_chapter is None:
                raise PipelineError(f"Главу id={chapter_id} не знайдено.")
            db_chapter.draft_text = translation
            db_chapter.status = ChapterStatus.TRANSLATED
            db_chapter.updated_at = utc_now()
            session.add(db_chapter)

            next_ver = self._next_revision_version(session, chapter_id, RevisionStage.DRAFT)
            session.add(
                ChapterRevision(
                    chapter_id=chapter_id,
                    stage=RevisionStage.DRAFT,
                    version_num=next_ver,
                    text_content=translation,
                    flags_json=flags_json,
                    model_name=model,
                    change_reason=change_reason,
                )
            )
            self._log_critical_flags(session, project_id, chapter_id, "stage2", aligned_flags)

        return Stage2Output(translation=translation, flags=aligned_flags)

    def _persist_stage3_result(
        self,
        *,
        chapter_id: int,
        project_id: int,
        raw_text: str,
        edited_text: str,
        footnotes: list[FootnoteItem],
        summary_update: str | None,
        raw_flags: list[FlagItem],
        model: str,
        change_reason: RevisionReason,
    ) -> Stage3Output:
        self._validate_anchors_or_record(project_id, chapter_id, raw_text, edited_text)
        aligned_flags = align_flags_to_paragraphs(edited_text, raw_flags)
        footnotes_json = json.dumps([fn.model_dump() for fn in footnotes], ensure_ascii=False)
        flags_json = json.dumps([fl.model_dump() for fl in aligned_flags], ensure_ascii=False)

        with get_session(self._engine) as session:
            db_chapter = session.get(Chapter, chapter_id)
            if db_chapter is None:
                raise PipelineError(f"Главу id={chapter_id} не знайдено.")
            db_chapter.final_text = edited_text
            db_chapter.footnotes_json = footnotes_json
            if summary_update:
                db_chapter.chapter_summary = summary_update
            db_chapter.status = ChapterStatus.EDITED
            db_chapter.updated_at = utc_now()
            session.add(db_chapter)

            next_ver = self._next_revision_version(session, chapter_id, RevisionStage.FINAL)
            session.add(
                ChapterRevision(
                    chapter_id=chapter_id,
                    stage=RevisionStage.FINAL,
                    version_num=next_ver,
                    text_content=edited_text,
                    footnotes_json=footnotes_json,
                    flags_json=flags_json,
                    model_name=model,
                    change_reason=change_reason,
                )
            )
            self._log_critical_flags(session, project_id, chapter_id, "stage3", aligned_flags)

        return Stage3Output(
            edited_text=edited_text,
            footnotes=footnotes,
            summary_update=summary_update,
            flags=aligned_flags,
        )

    def _validate_anchors_or_record(
        self,
        project_id: int,
        chapter_id: int,
        source_text: str,
        output_text: str,
    ) -> None:
        try:
            validate_media_anchors(source_text, output_text)
        except AnchorIntegrityError as exc:
            self._gateway.record_parsing_failure(
                project_id, chapter_id=chapter_id, detail=str(exc)
            )
            raise

    def _load_chapter_and_project(self, chapter_id: int) -> tuple[Chapter, Project]:
        with get_session(self._engine) as session:
            chapter = session.get(Chapter, chapter_id)
            if chapter is None:
                raise PipelineError(f"Главу id={chapter_id} не знайдено.")
            project = session.get(Project, chapter.project_id)
            if project is None:
                raise PipelineError(f"Проєкт id={chapter.project_id} не знайдено.")
            return chapter, project

    def _ensure_can_overwrite(self, chapter: Chapter, *, force_overwrite: bool) -> None:
        if chapter.is_manually_edited and not force_overwrite:
            raise ManualEditProtectionError(
                f"Глава id={chapter.id} має ручні правки (is_manually_edited=True). "
                "Передайте force_overwrite=True для перезапису."
            )

    def _resolve_preset_and_model(
        self,
        project: Project,
        *,
        stage: Literal["stage1", "stage2", "stage3"],
    ) -> tuple[LanguagePreset, str]:
        preset = (
            self._preset_service.get_preset(project.language_preset_id)
            if project.language_preset_id is not None
            else self._preset_service.get_preset_by_code("kr_ua")
        )
        model = str(getattr(project, f"{stage}_model", "") or "").strip()
        if not model:
            raise PipelineError(
                f"Для проєкту id={project.id} не налаштовано модель для '{stage}'."
            )
        return preset, model

    def _build_static_prefix(
        self,
        project_id: int,
        preset: LanguagePreset,
        *,
        stage: Literal["stage1", "stage2", "stage3"],
        before_chapter: int,
    ) -> str:
        arcs = self._chronology_service.get_arc_summaries(
            project_id, before_chapter=before_chapter
        )
        arc_block = self._chronology_service.format_arc_summaries_block(arcs)
        return self._preset_service.build_static_system_prefix(
            preset, stage=stage, arc_summaries_block=arc_block
        )

    def _build_glossary_xml(self, project_id: int, text: str) -> str:
        terms = self._glossary_service.filter_for_text(project_id, text)
        block = self._glossary_service.format_glossary_prompt_block(terms)
        return _wrap_xml_section("glossary", block, empty_placeholder="(порожній)")

    def _build_recent_chronology_xml(self, project_id: int, before_chapter: int) -> str:
        recent = self._chronology_service.get_recent_chapter_summaries(
            project_id, before_chapter=before_chapter, window_size=15
        )
        block = self._chronology_service.format_recent_chronology_block(recent)
        return _wrap_xml_section(
            "recent_chronology", block, empty_placeholder="(попередніх глав немає)"
        )

    def _build_dynamic_context(self, project_id: int, chapter_number: int, text: str) -> str:
        glossary_xml = self._build_glossary_xml(project_id, text)
        chronology_xml = self._build_recent_chronology_xml(project_id, chapter_number)
        return f"{glossary_xml}\n\n{chronology_xml}"

    def _next_revision_version(
        self,
        session: Any,
        chapter_id: int,
        stage: RevisionStage,
    ) -> int:
        stmt = select(func.coalesce(func.max(ChapterRevision.version_num), 0)).where(
            ChapterRevision.chapter_id == chapter_id,
            ChapterRevision.stage == stage,
        )
        current_max = session.exec(stmt).one()
        return int(current_max or 0) + 1

    def _log_critical_flags(
        self,
        session: Any,
        project_id: int,
        chapter_id: int,
        stage: str,
        flags: Sequence[FlagItem],
    ) -> None:
        for flag in flags:
            if flag.level != "critical":
                continue
            session.add(
                SystemEvent(
                    project_id=project_id,
                    chapter_id=chapter_id,
                    level=EventLevel.CRITICAL,
                    category="pipeline_flag",
                    message=(
                        f"[{stage}] Абзац {flag.paragraph_index}: "
                        f"{flag.explanation} (цитата: '{flag.quote}')"
                    ),
                    is_resolved=False,
                )
            )
