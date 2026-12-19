"""Побудова Batch-запитів, валідація частин та збирання відповідей Етапів 1–3."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from app.core.exceptions import BatchError
from app.db.models import Chapter, LanguagePreset
from app.services.batch_models import BatchItemResult, BatchRequestItem
from app.services.glossary import (
    ChronologyService,
    ExtractedTermInput,
    GlossaryService,
    PresetService,
)
from app.services.pipeline import (
    FlagItem,
    FootnoteItem,
    Stage1Output,
    _format_footnotes_prompt_xml,
    _load_existing_footnotes,
    _merge_stage3_summaries,
    _pair_chunks_for_stage3,
    _split_paragraphs,
    _wrap_xml_section,
    align_flags_to_paragraphs,
    build_stage1_response_format,
    parse_stage1_json,
    parse_stage2_xml,
    parse_stage3_xml,
    split_into_chunks,
    validate_media_anchors,
)
from app.services.pipeline_parsers import (
    merge_stage1_chunk_outputs,
    wrap_preformatted_xml_section,
)


def validate_and_order_chunks(
    entries: Sequence[tuple[int | None, int | None, BatchItemResult]],
) -> tuple[list[BatchItemResult], str | None]:
    """Перевіряє повноту, відсутність дублікатів та впорядковує частини глави."""
    if not entries:
        return [], "порожній перелік частин"
    if len(entries) == 1 and entries[0][0] is None and entries[0][1] is None:
        return [entries[0][2]], None

    if any(idx is None or total is None for idx, total, _ in entries):
        return [], "змішані або неповні метадані частин (chunk metadata)"

    totals = {total for _, total, _ in entries if total is not None}
    if len(totals) != 1:
        return [], f"суперечлива кількість частин: {sorted(totals)}"
    expected_total = next(iter(totals))
    if expected_total < 1:
        return [], f"некоректна очікувана кількість частин: {expected_total}"

    ordered = sorted(entries, key=lambda pair: pair[0] if pair[0] is not None else -1)
    indices = [idx for idx, _, _ in ordered if idx is not None]
    if len(set(indices)) != len(indices):
        return [], f"виявлено дублікати індексів частин: {indices}"
    if indices != list(range(expected_total)) and indices != list(range(1, expected_total + 1)):
        return [], f"отримано неповні частини ({len(indices)} з {expected_total}): {indices}"
    return [item for _, _, item in ordered], None


def build_chapter_batch_requests(
    *,
    project_id: int,
    preset: LanguagePreset,
    model: str,
    stage: Literal["stage1", "stage2", "stage3"],
    chapter: Chapter,
    max_tokens: int,
    chunk_max_chars: int,
    chunk_overlap_paragraphs: int,
    glossary_service: GlossaryService,
    chronology_service: ChronologyService,
    preset_service: PresetService,
) -> list[BatchRequestItem]:
    """Формує список BatchRequestItem (із chunking та безпечним XML) для однієї глави."""
    if chapter.id is None:
        raise BatchError("Глава без id не може бути додана до Batch-пакета.")

    arcs = chronology_service.get_arc_summaries(
        project_id, before_chapter=chapter.chapter_number
    )
    arc_block = chronology_service.format_arc_summaries_block(arcs)
    static_prefix = preset_service.build_static_system_prefix(
        preset, stage=stage, arc_summaries_block=arc_block
    )

    recent = chronology_service.get_recent_chapter_summaries(
        project_id, before_chapter=chapter.chapter_number, window_size=15
    )
    chronology_block = chronology_service.format_recent_chronology_block(recent)
    chronology_xml = wrap_preformatted_xml_section(
        "recent_chronology",
        chronology_block,
        empty_placeholder="(попередніх глав немає)",
    )

    response_format = build_stage1_response_format() if stage == "stage1" else None
    if stage == "stage3":
        pairs = _pair_chunks_for_stage3(
            chapter.raw_text,
            chapter.draft_text or "",
            max_chars=chunk_max_chars,
            overlap_paragraphs=chunk_overlap_paragraphs,
        )
        footnotes_xml = _format_footnotes_prompt_xml(
            _load_existing_footnotes(chapter.footnotes_json)
        )
        total = len(pairs)
        items: list[BatchRequestItem] = []
        for idx, (raw_chunk, draft_chunk) in enumerate(pairs):
            terms = glossary_service.filter_for_text(project_id, raw_chunk.text)
            glossary_block = glossary_service.format_glossary_prompt_block(terms)
            glossary_xml = wrap_preformatted_xml_section(
                "glossary",
                glossary_block,
                empty_placeholder="(порожній)",
            )

            sections = [glossary_xml, chronology_xml]
            if footnotes_xml:
                sections.append(footnotes_xml)
            context_text = (
                draft_chunk.overlap_context.strip() or raw_chunk.overlap_context.strip()
            )
            if context_text:
                sections.append(_wrap_xml_section("previous_context", context_text))
            sections.append(_wrap_xml_section("source_text", raw_chunk.text.strip()))
            sections.append(_wrap_xml_section("draft_text", draft_chunk.text.strip()))
            custom_id = (
                f"ch-{chapter.id}" if total == 1 else f"ch-{chapter.id}__p{idx}of{total}"
            )
            items.append(
                BatchRequestItem(
                    custom_id=custom_id,
                    chapter_id=chapter.id,
                    model=model,
                    messages=[
                        {"role": "system", "content": static_prefix},
                        {"role": "user", "content": "\n\n".join(sections)},
                    ],
                    max_tokens=max_tokens,
                    response_format=None,
                )
            )
        return items

    chunks = split_into_chunks(
        chapter.raw_text,
        max_chars=chunk_max_chars,
        overlap_paragraphs=chunk_overlap_paragraphs,
    )
    total = len(chunks)
    items = []
    for idx, chunk in enumerate(chunks):
        terms = glossary_service.filter_for_text(project_id, chunk.text)
        glossary_block = glossary_service.format_glossary_prompt_block(terms)
        glossary_xml = wrap_preformatted_xml_section(
            "glossary",
            glossary_block,
            empty_placeholder="(порожній)",
        )

        sections = [glossary_xml, chronology_xml]
        if chunk.overlap_context.strip():
            sections.append(
                _wrap_xml_section("previous_context", chunk.overlap_context.strip())
            )
        sections.append(_wrap_xml_section("source_text", chunk.text.strip()))
        custom_id = f"ch-{chapter.id}" if total == 1 else f"ch-{chapter.id}__p{idx}of{total}"
        items.append(
            BatchRequestItem(
                custom_id=custom_id,
                chapter_id=chapter.id,
                model=model,
                messages=[
                    {"role": "system", "content": static_prefix},
                    {"role": "user", "content": "\n\n".join(sections)},
                ],
                max_tokens=max_tokens,
                response_format=response_format,
            )
        )
    return items


def reassemble_stage1(
    *,
    raw_text: str,
    items: Sequence[BatchItemResult],
    chunk_max_chars: int,
    chunk_overlap_paragraphs: int,
) -> tuple[list[ExtractedTermInput], str, list[FlagItem]]:
    """Збирає та дедуплікує результати частин Етапу 1 (NER + саммарі + прапорці)."""
    chunks = split_into_chunks(
        raw_text,
        max_chars=chunk_max_chars,
        overlap_paragraphs=chunk_overlap_paragraphs,
    )
    chunk_outputs: list[Stage1Output] = []

    for idx, item in enumerate(items):
        s1 = parse_stage1_json(item.content)
        para_offset = (
            chunks[idx].start_paragraph_index
            if len(items) == len(chunks) and idx < len(chunks)
            else 0
        )
        shifted_flags = [
            flag.model_copy(update={"paragraph_index": flag.paragraph_index + para_offset})
            for flag in s1.flags
        ]
        chunk_outputs.append(
            Stage1Output(
                terms=s1.terms,
                chapter_summary=s1.chapter_summary,
                flags=shifted_flags,
            )
        )

    merged = merge_stage1_chunk_outputs(chunk_outputs)
    term_inputs = [
        ExtractedTermInput(
            original_term=t.original_term,
            translated_term=t.translated_term,
            aliases=tuple(t.aliases),
            category=t.category,
            gender_or_notes=t.gender_or_notes,
        )
        for t in merged.terms
    ]
    aligned_flags = align_flags_to_paragraphs(raw_text, merged.flags)
    return term_inputs, merged.chapter_summary, aligned_flags


def reassemble_stage2(
    *,
    raw_text: str,
    items: Sequence[BatchItemResult],
) -> tuple[str, list[FlagItem]]:
    """Збирає частини Етапу 2, перевіряє якорі [[IMG:xxx]] і вирівнює прапорці."""
    translation_parts: list[str] = []
    shifted_flags: list[FlagItem] = []
    para_offset = 0

    for item in items:
        s2 = parse_stage2_xml(item.content)
        part = s2.translation.strip()
        for flag in s2.flags:
            shifted_flags.append(
                flag.model_copy(update={"paragraph_index": flag.paragraph_index + para_offset})
            )
        if part:
            translation_parts.append(part)
            para_offset += len(_split_paragraphs(part))

    full_translation = "\n\n".join(translation_parts)
    validate_media_anchors(raw_text, full_translation)
    aligned_flags = align_flags_to_paragraphs(full_translation, shifted_flags)
    return full_translation, aligned_flags


def reassemble_stage3(
    *,
    raw_text: str,
    items: Sequence[BatchItemResult],
) -> tuple[str, list[FootnoteItem], str | None, list[FlagItem]]:
    """Збирає частини Етапу 3, виноски, оновлення саммарі та перевіряє якорі [[IMG:xxx]]."""
    edited_parts: list[str] = []
    shifted_flags: list[FlagItem] = []
    footnotes_by_key: dict[tuple[str, str], FootnoteItem] = {}
    summary_parts: list[str] = []
    para_offset = 0

    for item in items:
        s3 = parse_stage3_xml(item.content)
        part = s3.edited_text.strip()
        for flag in s3.flags:
            shifted_flags.append(
                flag.model_copy(update={"paragraph_index": flag.paragraph_index + para_offset})
            )
        if part:
            edited_parts.append(part)
            para_offset += len(_split_paragraphs(part))
        for fn in s3.footnotes:
            key = (fn.marker.strip(), fn.text.strip())
            if key not in footnotes_by_key:
                footnotes_by_key[key] = fn
        if s3.summary_update and s3.summary_update.strip():
            summary_parts.append(s3.summary_update.strip())

    full_edited_text = "\n\n".join(edited_parts)
    validate_media_anchors(raw_text, full_edited_text)
    aligned_flags = align_flags_to_paragraphs(full_edited_text, shifted_flags)
    merged_summary = _merge_stage3_summaries(summary_parts)
    return full_edited_text, list(footnotes_by_key.values()), merged_summary, aligned_flags
