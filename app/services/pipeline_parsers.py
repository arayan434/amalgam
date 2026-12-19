"""Парсери JSON/XML контрактів LLM, валідатор якорів, вирівнювання прапорців та XML-хелпери."""

from __future__ import annotations

import difflib
import html
import json
import re
from collections import Counter
from collections.abc import Sequence
from typing import cast
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml import ElementTree as DefusedET
from pydantic import ValidationError

from app.core.exceptions import AnchorIntegrityError, LLMOutputParseError
from app.services.ingestor import IMG_ANCHOR_RE
from app.services.pipeline_chunking import _split_paragraphs
from app.services.pipeline_contracts import (
    MAX_SUMMARY_UPDATE_CHARS,
    ExtractedTermPayload,
    FlagItem,
    FootnoteItem,
    LLMStage1Output,
    Stage1Output,
    Stage2Output,
    Stage3Output,
)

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
    r"""<flag\b((?:"[^"]*"|'[^']*'|[^>"'/]|/(?!>))*)(?:/>|>(.*?)</flag>)""",
    flags=re.DOTALL | re.IGNORECASE,
)
_FOOTNOTE_BLOCK_RE: re.Pattern[str] = re.compile(
    r"""<footnote\b((?:"[^"]*"|'[^']*'|[^>"'/]|/(?!>))*)(?:/>|>(.*?)</footnote>)""",
    flags=re.DOTALL | re.IGNORECASE,
)
_FLAG_SUBTAGS_RE: re.Pattern[str] = re.compile(
    r"<(?:paragraph_index|level|quote|explanation)\b[^>]*>"
    r".*?</(?:paragraph_index|level|quote|explanation)>",
    flags=re.DOTALL | re.IGNORECASE,
)
_FOOTNOTE_MARKER_TAG_RE: re.Pattern[str] = re.compile(
    r"<marker\b[^>]*>.*?</marker>",
    flags=re.DOTALL | re.IGNORECASE,
)
_ATTR_RE: re.Pattern[str] = re.compile(
    r"""(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)')""",
    flags=re.DOTALL,
)
_PROMPT_CLOSING_TAGS_RE: re.Pattern[str] = re.compile(
    r"</\s*("
    r"source_text|draft_text|previous_context|overlap_context|reedit_directive|"
    r"translation|edited_text|summary_update|flags|flag|footnotes|footnote"
    r")\s*>",
    flags=re.IGNORECASE,
)
_EMPTY_INTENT_TOKENS: frozenset[str] = frozenset(
    {
        "none",
        "null",
        "nil",
        "n/a",
        "na",
        "no flags",
        "no issues",
        "no footnotes",
        "empty",
        "немає",
        "нема",
        "відсутні",
        "відсутній",
        "без зауважень",
        "без приміток",
        "без виносок",
        "порожньо",
        "-",
        "—",
        "–",
        "[]",
    }
)


def _is_empty_intent_text(text: str) -> bool:
    """Повертає True для нешкідливих порожніх маркерів ('none', 'немає', '-', '[]' тощо)."""
    normalized = text.strip().lower().rstrip(".!").strip()
    return not normalized or normalized in _EMPTY_INTENT_TOKENS


def _sanitize_xml_delimiter_content(text: str) -> str:
    """Нейтралізує літеральні закриваючі теги промпту в недовіреному тексті (OWASP LLM01)."""
    return _PROMPT_CLOSING_TAGS_RE.sub(r"&lt;/\1&gt;", text)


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
            return "".join(child.itertext()).strip()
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


def _parse_attrs_map(attr_str: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for am in _ATTR_RE.finditer(attr_str):
        raw_val = am.group(2) if am.group(2) is not None else am.group(3)
        attrs[am.group(1).lower()] = html.unescape(raw_val)
    return attrs


def _parse_flags_regex_fallback(body: str) -> list[FlagItem]:
    matches = list(_FLAG_BLOCK_RE.finditer(body))
    if not matches:
        raise LLMOutputParseError("Не вдалося розпізнати жодного <flag> у блоці <flags>.")

    items: list[FlagItem] = []
    for match in matches:
        attr_str, inner = match.group(1), match.group(2) or ""
        attrs = _parse_attrs_map(attr_str)

        quote_val = attrs.get("quote")
        if quote_val is None:
            quote_val = html.unescape((_extract_tag_content(inner, "quote") or "").strip())
        expl_val = attrs.get("explanation")
        if expl_val is None:
            expl_tag = _extract_tag_content(inner, "explanation")
            if expl_tag is not None:
                expl_val = html.unescape(expl_tag.strip())
            else:
                expl_val = html.unescape(_FLAG_SUBTAGS_RE.sub("", inner).strip())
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


def _parse_footnotes_regex_fallback(body: str) -> list[FootnoteItem]:
    matches = list(_FOOTNOTE_BLOCK_RE.finditer(body))
    if not matches:
        raise LLMOutputParseError("Не вдалося розпізнати жодного <footnote> у блоці <footnotes>.")

    items: list[FootnoteItem] = []
    for match in matches:
        attr_str, inner = match.group(1), match.group(2) or ""
        attrs = _parse_attrs_map(attr_str)

        marker = (attrs.get("marker") or (_extract_tag_content(inner, "marker") or "")).strip()
        text_val = attrs.get("text")
        if text_val is None:
            text_tag = _extract_tag_content(inner, "text")
            if text_tag is not None:
                text_val = html.unescape(text_tag.strip())
            else:
                text_val = html.unescape(_FOOTNOTE_MARKER_TAG_RE.sub("", inner).strip())
        text = text_val.strip()
        if not marker or not text:
            raise LLMOutputParseError("Тег <footnote> повинен містити marker і текст.")
        items.append(FootnoteItem(marker=marker, text=text))
    return items


def _parse_flags_block(raw_block: str | None) -> list[FlagItem]:
    if raw_block is None:
        return []
    body = _strip_markdown_fences(raw_block)
    cleaned_no_comments = _XML_COMMENT_RE.sub("", body).strip()
    if _is_empty_intent_text(cleaned_no_comments):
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


def _extract_footnote_text(child: Element) -> str:
    attr_text = child.attrib.get("text")
    if attr_text is not None:
        return attr_text.strip()
    child_text = _child_text(child, "text")
    if child_text is not None:
        return child_text
    if child.attrib.get("marker") is None and _child_text(child, "marker") is not None:
        parts = [child.text or ""]
        for sub in child:
            if sub.tag.lower() != "marker":
                parts.append("".join(sub.itertext()))
            if sub.tail:
                parts.append(sub.tail)
        return "".join(parts).strip()
    return "".join(child.itertext()).strip()


def _parse_footnotes_block(raw_block: str | None) -> list[FootnoteItem]:
    if raw_block is None:
        return []
    body = _strip_markdown_fences(raw_block)
    cleaned_no_comments = _XML_COMMENT_RE.sub("", body).strip()
    if _is_empty_intent_text(cleaned_no_comments):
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
    except DefusedXmlException as exc:
        raise LLMOutputParseError(f"Небезпечний XML у <footnotes>: {exc}") from exc
    except ParseError:
        return _parse_footnotes_regex_fallback(cleaned_no_comments)

    if root.text and root.text.strip():
        raise LLMOutputParseError("Нерозпізнаний текст у блоці <footnotes>.")

    items: list[FootnoteItem] = []
    for child in root:
        if child.tag.lower() != "footnote" or (child.tail and child.tail.strip()):
            raise LLMOutputParseError(f"Неочікуваний елемент у <footnotes>: <{child.tag}>.")
        marker = (child.attrib.get("marker") or _child_text(child, "marker") or "").strip()
        text = _extract_footnote_text(child)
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
        llm_output = LLMStage1Output.model_validate_json(cleaned)
    except ValidationError as exc:
        raise LLMOutputParseError(f"Некоректний JSON Етапу 1: {exc}") from exc
    return Stage1Output(
        terms=llm_output.terms,
        chapter_summary=llm_output.chapter_summary,
        flags=[
            FlagItem(
                paragraph_index=flag.paragraph_index,
                quote=flag.quote,
                level=flag.level,
                explanation=flag.explanation,
            )
            for flag in llm_output.flags
        ],
    )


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
    summary_update = (
        raw_summary.strip()
        if raw_summary is not None and not _is_empty_intent_text(raw_summary)
        else None
    )

    return Stage3Output(
        edited_text=raw_edited.strip(),
        footnotes=footnotes,
        summary_update=summary_update,
        flags=flags,
    )


def validate_media_anchors(source_text: str, output_text: str) -> None:
    """Перевіряє сувору рівність мультимножин якорів [[IMG:xxx]] (без втрат і дублювань)."""
    source_counts = Counter(IMG_ANCHOR_RE.findall(source_text))
    output_counts = Counter(IMG_ANCHOR_RE.findall(output_text))
    if output_counts == source_counts:
        return

    missing = [
        anchor for anchor, expected in source_counts.items() if output_counts[anchor] < expected
    ]
    extra = [
        anchor
        for anchor, actual in output_counts.items()
        if actual > source_counts.get(anchor, 0)
    ]
    details: list[str] = []
    if missing:
        details.append(f"втрачено: {', '.join(missing)}")
    if extra:
        details.append(f"зайві/дубльовані: {', '.join(extra)}")

    raise AnchorIntegrityError(
        f"Порушено цілісність якорів ілюстрацій ({'; '.join(details)}).",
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
    """Прив'язує цитати сумнівів до найближчого реального абзацу (exact + difflib fallback)."""
    if not flags:
        return []

    paragraphs = _split_paragraphs(text)
    aligned: list[FlagItem] = []

    for flag in flags:
        quote = flag.quote.strip()
        matched_idx: int | None = None

        if paragraphs and quote:
            exact_matches = [idx for idx, para in enumerate(paragraphs) if quote in para]
            if exact_matches:
                matched_idx = min(
                    exact_matches,
                    key=lambda idx: (abs(idx - flag.paragraph_index), idx),
                )
            else:
                quote_lower = quote.lower()
                fuzzy_candidates = [
                    (idx, score)
                    for idx, para in enumerate(paragraphs)
                    if (score := _fuzzy_paragraph_ratio(quote_lower, para.lower()))
                    >= FUZZY_MATCH_THRESHOLD
                ]
                if fuzzy_candidates:
                    max_score = max(score for _, score in fuzzy_candidates)
                    near_best = [
                        (idx, score)
                        for idx, score in fuzzy_candidates
                        if score >= max_score - 0.05
                    ]
                    matched_idx = min(
                        near_best,
                        key=lambda item: (abs(item[0] - flag.paragraph_index), -item[1], item[0]),
                    )[0]

        aligned.append(flag.model_copy(update={"matched_paragraph_index": matched_idx}))

    return aligned


def _wrap_xml_section(
    tag: str,
    content: str,
    *,
    empty_placeholder: str = "",
    allow_prewrapped: bool = False,
) -> str:
    stripped = _sanitize_xml_delimiter_content(content.strip())
    if allow_prewrapped and stripped.lower().startswith(f"<{tag}"):
        return stripped
    body = stripped if stripped else empty_placeholder
    return f"<{tag}>\n{body}\n</{tag}>" if body else f"<{tag}></{tag}>"


def wrap_preformatted_xml_section(
    tag_name: str,
    xml_content: str,
    *,
    empty_placeholder: str = "",
) -> str:
    """Нейтралізує вбудовані теги <tag>/</tag> і делімітери промпту та обгортає блок."""
    stripped = xml_content.strip()
    open_tag = f"<{tag_name}>"
    close_tag = f"</{tag_name}>"
    if (
        stripped.lower().startswith(open_tag.lower())
        and stripped.lower().endswith(close_tag.lower())
        and len(stripped) >= len(open_tag) + len(close_tag)
    ):
        inner = stripped[len(open_tag) : -len(close_tag)].strip()
    else:
        inner = stripped

    if inner:
        inner = re.sub(
            rf"<\s*/\s*{re.escape(tag_name)}\s*>",
            f"&lt;/{tag_name}&gt;",
            inner,
            flags=re.IGNORECASE,
        )
        inner = re.sub(
            rf"<\s*{re.escape(tag_name)}\b([^>]*)>",
            lambda m: f"&lt;{tag_name}{m.group(1)}&gt;",
            inner,
            flags=re.IGNORECASE,
        )
    return _wrap_xml_section(tag_name, inner, empty_placeholder=empty_placeholder)


def _normalize_term_key(term: str) -> str:
    return " ".join(term.strip().casefold().split())


def _merge_extracted_term(
    existing: ExtractedTermPayload,
    incoming: ExtractedTermPayload,
) -> ExtractedTermPayload:
    """Об'єднує дубль терміна з іншого чанку, зберігаючи перше входження."""
    merged_aliases: list[str] = []
    seen_aliases: set[str] = set()
    for alias in (*existing.aliases, *incoming.aliases):
        cleaned = alias.strip()
        if not cleaned:
            continue
        norm = _normalize_term_key(cleaned)
        if norm not in seen_aliases:
            seen_aliases.add(norm)
            merged_aliases.append(cleaned)

    translated = (
        existing.translated_term
        if existing.translated_term.strip()
        else incoming.translated_term
    )
    category = (
        existing.category
        if existing.category and existing.category != "other"
        else (incoming.category or existing.category)
    )
    notes = existing.gender_or_notes.strip() or incoming.gender_or_notes.strip()
    return ExtractedTermPayload(
        original_term=existing.original_term,
        translated_term=translated,
        aliases=merged_aliases,
        category=category,
        gender_or_notes=notes,
    )


def merge_stage1_chunk_outputs(outputs: Sequence[Stage1Output]) -> Stage1Output:
    """Об'єднує та дедуплікує результати чанків Етапу 1 (терміни, саммарі, прапорці)."""
    merged_terms_by_key: dict[str, ExtractedTermPayload] = {}
    summary_parts: list[str] = []
    merged_flags: list[FlagItem] = []

    for output in outputs:
        for term in output.terms:
            key = _normalize_term_key(term.original_term)
            if not key:
                continue
            existing = merged_terms_by_key.get(key)
            if existing is None:
                merged_terms_by_key[key] = term
            else:
                merged_terms_by_key[key] = _merge_extracted_term(existing, term)

        chunk_summary = output.chapter_summary.strip()
        if chunk_summary and chunk_summary not in summary_parts:
            summary_parts.append(chunk_summary)

        merged_flags.extend(output.flags)

    summary = _merge_stage3_summaries(summary_parts) or ""
    return Stage1Output(
        terms=list(merged_terms_by_key.values()),
        chapter_summary=summary,
        flags=merged_flags,
    )


def _load_existing_footnotes(footnotes_json: str) -> list[FootnoteItem]:
    """Безпечно десеріалізує існуючі виноски глави з JSON."""
    try:
        raw = json.loads(footnotes_json or "[]")
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(raw, list):
        return []
    items: list[FootnoteItem] = []
    for entry in raw:
        try:
            items.append(FootnoteItem.model_validate(entry))
        except ValidationError:
            continue
    return items


def _format_footnotes_prompt_xml(footnotes: Sequence[FootnoteItem]) -> str:
    """Форматує існуючі виноски глави в XML-блок <footnotes> для промпту перередактури."""
    if not footnotes:
        return ""
    lines = ["<footnotes>"]
    for fn in footnotes:
        safe_marker = _sanitize_xml_delimiter_content(fn.marker).replace('"', "&quot;")
        safe_text = _sanitize_xml_delimiter_content(fn.text)
        lines.append(f'<footnote marker="{safe_marker}">{safe_text}</footnote>')
    lines.append("</footnotes>")
    return "\n".join(lines)


def _merge_stage3_summaries(
    summary_parts: Sequence[str],
    *,
    max_chars: int = MAX_SUMMARY_UPDATE_CHARS,
) -> str | None:
    """Об'єднує оновлення саммарі з чанків Етапу 3 у стислий підсумок (<= max_chars)."""
    cleaned = [part.strip() for part in summary_parts if part and part.strip()]
    if not cleaned:
        return None
    if len(cleaned) == 1:
        single = cleaned[0]
        return single if len(single) <= max_chars else single[: max_chars - 1].rstrip() + "…"

    joined = " ".join(cleaned)
    if len(joined) <= max_chars:
        return joined

    selected: list[str] = []
    total_len = 0
    for part in reversed(cleaned):
        sep_len = 1 if selected else 0
        if selected and total_len + sep_len + len(part) > max_chars:
            break
        if not selected and len(part) > max_chars:
            return part[: max_chars - 1].rstrip() + "…"
        selected.append(part)
        total_len += sep_len + len(part)
    selected.reverse()
    return " ".join(selected)
