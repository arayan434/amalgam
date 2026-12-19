"""XSS-безпечний рендер абзаців, підсвічування прапорців та пословний HTML-diff."""

from __future__ import annotations

import difflib
import html
import re
from collections.abc import Sequence

from app.services.pipeline import FlagItem
from app.services.pipeline_chunking import _split_paragraphs
from app.services.workspace_dtos import AlignedParagraphRow

_TOKEN_RE: re.Pattern[str] = re.compile(r"\S+|\s+")
_NON_CJK_WORD_CLASS = (
    r"[^\W\u1100-\u11FF\u3040-\u30FF\u3130-\u318F\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]"
)
_NON_CJK_WORD_CHAR_RE: re.Pattern[str] = re.compile(_NON_CJK_WORD_CLASS)


def _escape_text_with_breaks(text: str) -> str:
    """Екранує HTML-символи та перетворює переноси рядків на <br/>."""
    return html.escape(text, quote=True).replace("\n", "<br/>")


def _flag_meta(level: str) -> tuple[str, str, str]:
    """Повертає нормалізовані (level, label_uk, short_tag) для тегу сумніву."""
    if level == "critical":
        return ("critical", "Критичне зауваження", "!")
    return ("warning", "Сумнів перекладу", "?")


def _build_unicode_boundary_pattern(quote: str) -> re.Pattern[str]:
    """Будує Unicode-коректний regex без хибних спрацьовувань \\b на кирилиці, CJK та пунктуації."""
    escaped = re.escape(quote)
    prefix = f"(?<!{_NON_CJK_WORD_CLASS})" if _NON_CJK_WORD_CHAR_RE.match(quote[0]) else ""
    suffix = f"(?!{_NON_CJK_WORD_CLASS})" if _NON_CJK_WORD_CHAR_RE.match(quote[-1]) else ""
    return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)


def _find_non_overlapping_span(
    text: str,
    quote: str,
    claimed: Sequence[tuple[int, int, FlagItem]],
) -> tuple[int, int] | None:
    """Шукає перше Unicode-коректне входження цитати, що не перетинається з уже підсвіченими."""
    pattern = _build_unicode_boundary_pattern(quote)
    for match in pattern.finditer(text):
        start, end = match.span()
        overlaps = any(not (end <= s or start >= e) for s, e, _ in claimed)
        if not overlaps:
            return (start, end)
    return None


def render_highlighted_paragraph_html(text: str, flags: Sequence[FlagItem]) -> str:
    """Рендерить XSS-безпечний HTML абзацу з inline-підсвічуванням сумнівів."""
    if not flags:
        return _escape_text_with_breaks(text)

    matched_spans: list[tuple[int, int, FlagItem]] = []
    unmatched_flags: list[FlagItem] = []

    for flag in flags:
        quote = flag.quote.strip()
        if not quote or not text:
            unmatched_flags.append(flag)
            continue

        span = _find_non_overlapping_span(text, quote, matched_spans)
        if span is None:
            unmatched_flags.append(flag)
            continue

        matched_spans.append((span[0], span[1], flag))

    matched_spans.sort(key=lambda item: item[0])

    parts: list[str] = []
    cursor = 0
    for start, end, flag in matched_spans:
        if start > cursor:
            parts.append(_escape_text_with_breaks(text[cursor:start]))

        safe_level, label_uk, short_tag = _flag_meta(flag.level)
        escaped_expl = html.escape(flag.explanation.replace("\n", " ").strip(), quote=True)
        escaped_quote = _escape_text_with_breaks(text[start:end])
        parts.append(
            f'<mark class="amalgam-flag amalgam-flag-{safe_level}" title="{escaped_expl}">'
            f'<span class="amalgam-flag-badge" aria-label="{label_uk}">{short_tag}</span>'
            f"{escaped_quote}</mark>"
        )
        cursor = end

    if cursor < len(text):
        parts.append(_escape_text_with_breaks(text[cursor:]))

    for flag in unmatched_flags:
        safe_level, label_uk, _ = _flag_meta(flag.level)
        escaped_expl = html.escape(flag.explanation.replace("\n", " ").strip(), quote=True)
        suffix = " " if parts else ""
        parts.append(
            f'{suffix}<span class="amalgam-flag amalgam-flag-{safe_level}" '
            f'title="{escaped_expl}">[{label_uk}]</span>'
        )

    return "".join(parts)


def compute_word_diff_html(old_text: str, new_text: str) -> tuple[str, str]:
    """Обчислює пословний XSS-безпечний HTML-diff двох версій тексту."""
    old_tokens = _TOKEN_RE.findall(old_text)
    new_tokens = _TOKEN_RE.findall(new_text)
    matcher = difflib.SequenceMatcher(None, old_tokens, new_tokens, autojunk=False)

    old_parts: list[str] = []
    new_parts: list[str] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        old_chunk = "".join(_escape_text_with_breaks(tok) for tok in old_tokens[i1:i2])
        new_chunk = "".join(_escape_text_with_breaks(tok) for tok in new_tokens[j1:j2])

        if tag == "equal":
            old_parts.append(old_chunk)
            new_parts.append(new_chunk)
        elif tag == "delete":
            old_parts.append(f'<del class="amalgam-diff-del">{old_chunk}</del>')
        elif tag == "insert":
            new_parts.append(f'<ins class="amalgam-diff-ins">{new_chunk}</ins>')
        elif tag == "replace":
            old_parts.append(f'<del class="amalgam-diff-del">{old_chunk}</del>')
            new_parts.append(f'<ins class="amalgam-diff-ins">{new_chunk}</ins>')

    return "".join(old_parts), "".join(new_parts)


def _split_non_empty_paragraphs(text: str) -> list[str]:
    """Розбиває текст на непорожні абзаци узгоджено з align_flags_to_paragraphs()."""
    return _split_paragraphs(text)


def _group_flags_by_paragraph(flags: Sequence[FlagItem]) -> dict[int, list[FlagItem]]:
    grouped: dict[int, list[FlagItem]] = {}
    for flag in flags:
        target_idx = (
            flag.matched_paragraph_index
            if flag.matched_paragraph_index is not None
            else flag.paragraph_index
        )
        grouped.setdefault(target_idx, []).append(flag)
    return grouped


def build_aligned_paragraphs(
    raw_text: str,
    draft_text: str,
    final_text: str,
    *,
    draft_flags: Sequence[FlagItem] = (),
    final_flags: Sequence[FlagItem] = (),
) -> list[AlignedParagraphRow]:
    """Синхронізує абзаци оригіналу, чорновика та фіналу з рендером підсвічування."""
    raw_paras = _split_non_empty_paragraphs(raw_text)
    draft_paras = _split_non_empty_paragraphs(draft_text)
    final_paras = _split_non_empty_paragraphs(final_text)

    row_count = max(len(raw_paras), len(draft_paras), len(final_paras))
    if row_count == 0:
        return []

    draft_by_idx = _group_flags_by_paragraph(draft_flags)
    final_by_idx = _group_flags_by_paragraph(final_flags)

    rows: list[AlignedParagraphRow] = []
    for idx in range(row_count):
        raw_p = raw_paras[idx] if idx < len(raw_paras) else ""
        draft_p = draft_paras[idx] if idx < len(draft_paras) else ""
        final_p = final_paras[idx] if idx < len(final_paras) else ""
        p_draft_flags = tuple(draft_by_idx.get(idx, ()))
        p_final_flags = tuple(final_by_idx.get(idx, ()))

        rows.append(
            AlignedParagraphRow(
                index=idx,
                raw_text=raw_p,
                draft_text=draft_p,
                final_text=final_p,
                draft_html=render_highlighted_paragraph_html(draft_p, p_draft_flags),
                final_html=render_highlighted_paragraph_html(final_p, p_final_flags),
                draft_flags=p_draft_flags,
                final_flags=p_final_flags,
            )
        )
    return rows


__all__ = [
    "_build_unicode_boundary_pattern",
    "_escape_text_with_breaks",
    "_find_non_overlapping_span",
    "_split_non_empty_paragraphs",
    "build_aligned_paragraphs",
    "compute_word_diff_html",
    "render_highlighted_paragraph_html",
]
