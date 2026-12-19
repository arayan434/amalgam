"""Абзацний чанкінг тексту та узгоджене спаровування фрагментів для Етапу 3."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

from app.services.ingestor import IMG_ANCHOR_RE
from app.services.pipeline_contracts import (
    DEFAULT_CHUNK_MAX_CHARS,
    DEFAULT_CHUNK_OVERLAP_PARAGRAPHS,
    TextChunk,
)

_PARAGRAPH_SPLIT_RE: re.Pattern[str] = re.compile(r"\n\s*\n")
_SENTENCE_END_RE: re.Pattern[str] = re.compile(
    r"""(?:[.!?…]+[\"'”»’)\]}]*\s+|[。！？]+[\"'”»’」』）】》)\]]*\s*)"""
)


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _split_paragraphs(text: str) -> list[str]:
    normalized = _normalize_newlines(text)
    return [para.strip() for para in _PARAGRAPH_SPLIT_RE.split(normalized) if para.strip()]


def _format_overlap(
    paragraphs: Sequence[str],
    overlap_paragraphs: int,
    *,
    sep: str = "\n\n",
) -> str:
    if not paragraphs or overlap_paragraphs <= 0:
        return ""
    return sep.join(paragraphs[-overlap_paragraphs:])


def _split_on_sentences(text: str) -> list[str]:
    """Ділить наддовгий рядок по межах речень (латиниця/кирилиця та CJK)."""
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(text):
        end = match.end()
        piece = text[start:end].strip()
        if piece:
            sentences.append(piece)
        start = end
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences or [text]


def _pack_sentences(sentences: Sequence[str], max_chars: int) -> list[str]:
    """Пакує речення у сегменти не довші за max_chars без безкінечних циклів."""
    packed: list[str] = []
    current: list[str] = []
    current_len = 0
    for sentence in sentences:
        sep_len = 1 if current else 0
        if current and current_len + sep_len + len(sentence) > max_chars:
            packed.append(" ".join(current))
            current = [sentence]
            current_len = len(sentence)
        else:
            current.append(sentence)
            current_len += sep_len + len(sentence)
    if current:
        packed.append(" ".join(current))
    return packed


def _expand_oversized_unit(unit: str, max_chars: int) -> list[str]:
    """Розбиває наддовгий абзац по одиночних \\n або межах речень."""
    if len(unit) <= max_chars:
        return [unit]
    lines = [ln.strip() for ln in unit.split("\n") if ln.strip()]
    if len(lines) > 1:
        expanded: list[str] = []
        for ln in lines:
            if len(ln) > max_chars:
                expanded.extend(_pack_sentences(_split_on_sentences(ln), max_chars))
            else:
                expanded.append(ln)
        return expanded
    return _pack_sentences(_split_on_sentences(unit), max_chars)


def _split_units_for_chunking(text: str, max_chars: int) -> tuple[list[str], str]:
    """Витягує одиниці чанкінгу та роздільник (підтримка одиночного \\n і довгих рядків)."""
    paragraphs = _split_paragraphs(text)
    if not paragraphs:
        return [], "\n\n"

    if len(paragraphs) == 1 and len(paragraphs[0]) > max_chars:
        sep = "\n" if "\n" in paragraphs[0] else " "
        return _expand_oversized_unit(paragraphs[0], max_chars), sep

    units: list[str] = []
    for para in paragraphs:
        units.extend(_expand_oversized_unit(para, max_chars))
    return units, "\n\n"


def _group_units_into_slices(
    units: Sequence[str],
    max_chars: int,
    sep: str,
) -> list[tuple[int, list[str]]]:
    """Групує одиниці тексту у зрізи (start_idx, slice_units) у межах max_chars."""
    slices: list[tuple[int, list[str]]] = []
    current: list[str] = []
    current_len = 0
    start_idx = 0
    sep_size = len(sep)

    for idx, unit in enumerate(units):
        sep_len = sep_size if current else 0
        if current and current_len + sep_len + len(unit) > max_chars:
            slices.append((start_idx, current))
            current = [unit]
            current_len = len(unit)
            start_idx = idx
        else:
            current.append(unit)
            current_len += sep_len + len(unit)

    if current:
        slices.append((start_idx, current))
    return slices


def _slices_to_chunks(
    slices: Sequence[tuple[int, list[str]]],
    overlap_paragraphs: int,
    sep: str,
) -> list[TextChunk]:
    """Перетворює зрізи одиниць у список TextChunk із контекстом перекриття."""
    overlap_count = max(0, overlap_paragraphs)
    chunks: list[TextChunk] = []
    prev_units: list[str] = []
    for idx, (start_idx, slice_units) in enumerate(slices):
        chunks.append(
            TextChunk(
                index=idx,
                text=sep.join(slice_units),
                overlap_context=_format_overlap(prev_units, overlap_count, sep=sep),
                start_paragraph_index=start_idx,
            )
        )
        if slice_units:
            prev_units = slice_units
    return chunks


def split_into_chunks(
    text: str,
    *,
    max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
    overlap_paragraphs: int = DEFAULT_CHUNK_OVERLAP_PARAGRAPHS,
) -> list[TextChunk]:
    """Ділить текст по абзацах (з fallback на \\n та речення) із перекриттям контексту."""
    if max_chars <= 0:
        raise ValueError("max_chars має бути додатним числом.")

    if len(text) <= max_chars:
        return [
            TextChunk(
                index=0,
                text=text,
                overlap_context="",
                start_paragraph_index=0,
            )
        ]

    units, sep = _split_units_for_chunking(text, max_chars)
    if not units:
        return [TextChunk(index=0, text=text, overlap_context="", start_paragraph_index=0)]

    slices = _group_units_into_slices(units, max_chars, sep)
    return _slices_to_chunks(slices, overlap_paragraphs, sep)


def _cumulative_char_lengths(units: Sequence[str], sep_len: int) -> list[int]:
    cum = [0]
    for idx, unit in enumerate(units):
        extra = sep_len if idx > 0 else 0
        cum.append(cum[-1] + extra + len(unit))
    return cum


def _cumulative_anchor_counts(units: Sequence[str]) -> list[Counter[str]]:
    cum: list[Counter[str]] = [Counter()]
    for unit in units:
        next_counts = cum[-1].copy()
        next_counts.update(IMG_ANCHOR_RE.findall(unit))
        cum.append(next_counts)
    return cum


def _pairs_preserve_anchors(
    raw_text: str,
    draft_text: str,
    pairs: Sequence[tuple[TextChunk, TextChunk]],
) -> bool:
    raw_total = Counter(IMG_ANCHOR_RE.findall(raw_text))
    draft_total = Counter(IMG_ANCHOR_RE.findall(draft_text))
    if not raw_total or raw_total != draft_total:
        return True
    return all(
        Counter(IMG_ANCHOR_RE.findall(rc.text)) == Counter(IMG_ANCHOR_RE.findall(dc.text))
        for rc, dc in pairs
    )


def _align_driver_and_partner(
    *,
    driver_slices: Sequence[tuple[int, list[str]]],
    driver_sep: str,
    partner_units: Sequence[str],
    partner_sep: str,
    overlap_paragraphs: int,
    require_non_empty_partner: bool,
    enforce_anchors: bool,
) -> tuple[list[TextChunk], list[TextChunk]]:
    """Вирівнює одиниці партнера за пропорційним зміщенням символів і якорями [[IMG:xxx]]."""
    driver_texts = [driver_sep.join(units) for _, units in driver_slices]
    driver_cum_chars = _cumulative_char_lengths(driver_texts, len(driver_sep))
    partner_cum_chars = _cumulative_char_lengths(partner_units, len(partner_sep))
    total_driver = max(1, driver_cum_chars[-1])
    total_partner = max(1, partner_cum_chars[-1])

    driver_cum_anchors = _cumulative_anchor_counts(driver_texts)
    partner_cum_anchors = _cumulative_anchor_counts(partner_units)

    final_driver: list[tuple[int, list[str]]] = []
    final_partner: list[tuple[int, list[str]]] = []
    cur_start, cur_units = driver_slices[0][0], list(driver_slices[0][1])
    prev_j = 0
    total_partner_units = len(partner_units)
    num_chunks = len(driver_slices)

    for b in range(1, num_chunks):
        target_ratio = driver_cum_chars[b] / total_driver
        min_j = prev_j + 1 if require_non_empty_partner else prev_j
        max_j = total_partner_units - 1 if require_non_empty_partner else total_partner_units
        if min_j > max_j:
            cur_units.extend(driver_slices[b][1])
            continue

        candidates = list(range(min_j, max_j + 1))
        if enforce_anchors:
            target_anchors = driver_cum_anchors[b]
            candidates = [j for j in candidates if partner_cum_anchors[j] == target_anchors]
            if not candidates:
                cur_units.extend(driver_slices[b][1])
                continue

        if not require_non_empty_partner:
            remaining_after = num_chunks - 1 - b
            if (total_partner_units - prev_j) > remaining_after + 1:
                pref_min = prev_j + 1
                pref_max = total_partner_units - remaining_after - 1
                preferred = [j for j in candidates if pref_min <= j <= pref_max]
                if preferred:
                    candidates = preferred

        best_j = min(
            candidates,
            key=lambda j: (abs(partner_cum_chars[j] / total_partner - target_ratio), j),
        )
        final_driver.append((cur_start, cur_units))
        final_partner.append((prev_j, list(partner_units[prev_j:best_j])))
        cur_start = driver_slices[b][0]
        cur_units = list(driver_slices[b][1])
        prev_j = best_j

    final_driver.append((cur_start, cur_units))
    final_partner.append((prev_j, list(partner_units[prev_j:])))
    return (
        _slices_to_chunks(final_driver, overlap_paragraphs, driver_sep),
        _slices_to_chunks(final_partner, overlap_paragraphs, partner_sep),
    )


def _pair_chunks_for_stage3(
    raw_text: str,
    draft_text: str,
    *,
    max_chars: int,
    overlap_paragraphs: int,
) -> list[tuple[TextChunk, TextChunk]]:
    """Формує узгоджені пари чанків (raw, draft) при перевищенні max_chars будь-якої сторони."""
    if len(raw_text) <= max_chars and len(draft_text) <= max_chars:
        return [
            (
                TextChunk(index=0, text=raw_text, overlap_context="", start_paragraph_index=0),
                TextChunk(index=0, text=draft_text, overlap_context="", start_paragraph_index=0),
            )
        ]

    raw_units, raw_sep = _split_units_for_chunking(raw_text, max_chars)
    draft_units, draft_sep = _split_units_for_chunking(draft_text, max_chars)
    if raw_units and len(raw_units) == len(draft_units):
        lockstep = _lockstep_chunk_pairs(
            raw_units,
            draft_units,
            max_chars,
            overlap_paragraphs,
            raw_sep=raw_sep,
            draft_sep=draft_sep,
        )
        if _pairs_preserve_anchors(raw_text, draft_text, lockstep):
            return lockstep

    raw_slices = _group_units_into_slices(raw_units, max_chars, raw_sep)
    draft_slices = _group_units_into_slices(draft_units, max_chars, draft_sep)
    raw_anchors = Counter(IMG_ANCHOR_RE.findall(raw_text))
    draft_anchors = Counter(IMG_ANCHOR_RE.findall(draft_text))
    enforce_anchors = bool(raw_anchors) and raw_anchors == draft_anchors

    drive_by_draft = len(draft_slices) > len(raw_slices) or (
        len(draft_slices) == len(raw_slices) and len(draft_text) >= len(raw_text)
    )
    if drive_by_draft:
        if len(draft_slices) <= 1:
            return [
                (
                    TextChunk(index=0, text=raw_text, overlap_context="", start_paragraph_index=0),
                    TextChunk(
                        index=0, text=draft_text, overlap_context="", start_paragraph_index=0
                    ),
                )
            ]
        draft_chunks, raw_chunks = _align_driver_and_partner(
            driver_slices=draft_slices,
            driver_sep=draft_sep,
            partner_units=raw_units,
            partner_sep=raw_sep,
            overlap_paragraphs=overlap_paragraphs,
            require_non_empty_partner=False,
            enforce_anchors=enforce_anchors,
        )
        return list(zip(raw_chunks, draft_chunks, strict=True))

    if len(raw_slices) <= 1:
        return [
            (
                TextChunk(index=0, text=raw_text, overlap_context="", start_paragraph_index=0),
                TextChunk(index=0, text=draft_text, overlap_context="", start_paragraph_index=0),
            )
        ]
    raw_chunks, draft_chunks = _align_driver_and_partner(
        driver_slices=raw_slices,
        driver_sep=raw_sep,
        partner_units=draft_units,
        partner_sep=draft_sep,
        overlap_paragraphs=overlap_paragraphs,
        require_non_empty_partner=True,
        enforce_anchors=enforce_anchors,
    )
    return list(zip(raw_chunks, draft_chunks, strict=True))


def _lockstep_chunk_pairs(
    raw_paras: list[str],
    draft_paras: list[str],
    max_chars: int,
    overlap_paragraphs: int,
    *,
    raw_sep: str = "\n\n",
    draft_sep: str = "\n\n",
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
        r_sep = len(raw_sep) if cur_raw else 0
        d_sep = len(draft_sep) if cur_draft else 0
        exceeds = (raw_len + r_sep + len(rp) > max_chars) or (
            draft_len + d_sep + len(dp) > max_chars
        )
        if cur_raw and exceeds:
            pairs.append(
                (
                    TextChunk(
                        index=len(pairs),
                        text=raw_sep.join(cur_raw),
                        overlap_context=_format_overlap(
                            prev_raw, overlap_paragraphs, sep=raw_sep
                        ),
                        start_paragraph_index=start_idx,
                    ),
                    TextChunk(
                        index=len(pairs),
                        text=draft_sep.join(cur_draft),
                        overlap_context=_format_overlap(
                            prev_draft, overlap_paragraphs, sep=draft_sep
                        ),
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
            raw_len += r_sep + len(rp)
            draft_len += d_sep + len(dp)

    if cur_raw:
        pairs.append(
            (
                TextChunk(
                    index=len(pairs),
                    text=raw_sep.join(cur_raw),
                    overlap_context=_format_overlap(prev_raw, overlap_paragraphs, sep=raw_sep),
                    start_paragraph_index=start_idx,
                ),
                TextChunk(
                    index=len(pairs),
                    text=draft_sep.join(cur_draft),
                    overlap_context=_format_overlap(prev_draft, overlap_paragraphs, sep=draft_sep),
                    start_paragraph_index=start_idx,
                ),
            )
        )
    return pairs
