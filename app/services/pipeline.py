"""Триетапний конвеєр перекладу: оркестрація, ревізії та публічні реекспорти контрактів."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeVar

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
from app.services.llm_gateway import LLMGateway
from app.services.pipeline_chunking import (
    _pair_chunks_for_stage3,
    _split_paragraphs,
    split_into_chunks,
)
from app.services.pipeline_contracts import (
    DEFAULT_CHUNK_MAX_CHARS,
    DEFAULT_CHUNK_OVERLAP_PARAGRAPHS,
    MAX_SUMMARY_UPDATE_CHARS,
    ExtractedTermPayload,
    FlagItem,
    FootnoteItem,
    LLMFlagPayload,
    LLMStage1Output,
    PipelineRunResult,
    Stage1Output,
    Stage2Output,
    Stage3Output,
    TextChunk,
    build_stage1_response_format,
)
from app.services.pipeline_parsers import (
    _format_footnotes_prompt_xml,
    _load_existing_footnotes,
    _merge_stage3_summaries,
    _wrap_xml_section,
    align_flags_to_paragraphs,
    merge_stage1_chunk_outputs,
    parse_stage1_json,
    parse_stage2_xml,
    parse_stage3_xml,
    validate_media_anchors,
    wrap_preformatted_xml_section,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_CHUNK_MAX_CHARS",
    "DEFAULT_CHUNK_OVERLAP_PARAGRAPHS",
    "MAX_SUMMARY_UPDATE_CHARS",
    "ExtractedTermPayload",
    "FlagItem",
    "FootnoteItem",
    "LLMFlagPayload",
    "LLMStage1Output",
    "PipelineOrchestrator",
    "PipelineRunResult",
    "Stage1Output",
    "Stage2Output",
    "Stage3Output",
    "TextChunk",
    "_estimate_source_tokens",
    "_format_footnotes_prompt_xml",
    "_load_existing_footnotes",
    "_merge_stage3_summaries",
    "_pair_chunks_for_stage3",
    "_split_paragraphs",
    "_wrap_xml_section",
    "align_flags_to_paragraphs",
    "build_stage1_response_format",
    "parse_stage1_json",
    "parse_stage2_xml",
    "parse_stage3_xml",
    "split_into_chunks",
    "validate_media_anchors",
]

_ParsedT = TypeVar("_ParsedT")


def _estimate_source_tokens(text: str) -> int:
    return max(1, len(text) // 3)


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
        on_critical_event: Callable[[SystemEvent], None] | None = None,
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
        self._on_critical_event = on_critical_event

    def set_critical_alert_callback(
        self,
        callback: Callable[[SystemEvent], None] | None,
    ) -> None:
        """Встановлює або знімає колбек для CRITICAL-подій конвеєра."""
        self._on_critical_event = callback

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
        chunks = split_into_chunks(
            chapter.raw_text,
            max_chars=self._chunk_max_chars,
            overlap_paragraphs=self._chunk_overlap_paragraphs,
        )
        response_format = build_stage1_response_format()

        if len(chunks) == 1:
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
                response_format=response_format,
                source_token_estimate=_estimate_source_tokens(chapter.raw_text),
            )
            merged_terms = parsed.terms
            summary = parsed.chapter_summary.strip()
            raw_flags = parsed.flags
        else:
            chronology_xml = self._build_recent_chronology_xml(project_id, chapter.chapter_number)
            chunk_outputs: list[Stage1Output] = []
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
                    stage="stage1",
                    model=model,
                    messages=messages,
                    parser_fn=parse_stage1_json,
                    response_format=response_format,
                    source_token_estimate=_estimate_source_tokens(chunk.text),
                )
                chunk_outputs.append(
                    Stage1Output(
                        terms=parsed.terms,
                        chapter_summary=parsed.chapter_summary,
                        flags=_offset_flags(parsed.flags, chunk.start_paragraph_index),
                    )
                )
            merged_stage1 = merge_stage1_chunk_outputs(chunk_outputs)
            merged_terms = merged_stage1.terms
            summary = merged_stage1.chapter_summary
            raw_flags = merged_stage1.flags

        aligned_flags = align_flags_to_paragraphs(chapter.raw_text, raw_flags)
        term_inputs = [
            ExtractedTermInput(
                original_term=t.original_term,
                translated_term=t.translated_term,
                aliases=tuple(t.aliases),
                category=t.category,
                gender_or_notes=t.gender_or_notes,
            )
            for t in merged_terms
        ]
        self._persist_stage1_result(
            project_id,
            chapter_id,
            summary,
            aligned_flags,
            force_overwrite=force_overwrite,
        )
        self._glossary_service.upsert_extracted_terms(
            project_id, chapter.chapter_number, term_inputs
        )
        return Stage1Output(terms=merged_terms, chapter_summary=summary, flags=aligned_flags)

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
        output_para_offset = 0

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
                source_token_estimate=_estimate_source_tokens(chunk.text),
            )
            self._validate_anchors_or_record(
                project_id, chapter_id, chunk.text, parsed.translation
            )
            translated_parts.append(parsed.translation)
            raw_flags.extend(_offset_flags(parsed.flags, output_para_offset))
            output_para_offset += len(_split_paragraphs(parsed.translation))

        merged_translation = "\n\n".join(part for part in translated_parts if part)
        return self._persist_stage2_result(
            chapter_id=chapter_id,
            project_id=project_id,
            raw_text=chapter.raw_text,
            translation=merged_translation,
            raw_flags=raw_flags,
            model=model,
            change_reason=change_reason,
            force_overwrite=force_overwrite,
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
        output_para_offset = 0

        for raw_chunk, draft_chunk in chunk_pairs:
            messages = self._build_chunk_messages(
                project_id=project_id,
                static_prefix=static_prefix,
                chronology_xml=chronology_xml,
                raw_chunk=raw_chunk,
                draft_chunk=draft_chunk,
            )
            estimate_text = (
                draft_chunk.text if len(draft_chunk.text) >= len(raw_chunk.text) else raw_chunk.text
            )
            parsed = self._complete_and_parse(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage3",
                model=model,
                messages=messages,
                parser_fn=parse_stage3_xml,
                source_token_estimate=_estimate_source_tokens(estimate_text),
            )
            self._validate_anchors_or_record(
                project_id, chapter_id, draft_chunk.text, parsed.edited_text
            )
            edited_parts.append(parsed.edited_text)
            all_footnotes.extend(parsed.footnotes)
            if parsed.summary_update:
                summary_parts.append(parsed.summary_update)
            raw_flags.extend(_offset_flags(parsed.flags, output_para_offset))
            output_para_offset += len(_split_paragraphs(parsed.edited_text))

        merged_edited = "\n\n".join(part for part in edited_parts if part)
        merged_summary = _merge_stage3_summaries(summary_parts)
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
            force_overwrite=force_overwrite,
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
        chronology_xml = self._build_recent_chronology_xml(project_id, chapter.chapter_number)

        directive_lines = [directive.strip()]
        if term_old or term_new:
            directive_lines.append(
                f"Заміна терміна: '{term_old}' -> '{term_new}' "
                "(з урахуванням українських відмінків і граматичного узгодження, "
                "без переписування решти тексту)."
            )
        reedit_xml = _wrap_xml_section("reedit_directive", "\n".join(directive_lines))
        existing_footnotes = _load_existing_footnotes(chapter.footnotes_json)
        existing_footnotes_xml = _format_footnotes_prompt_xml(existing_footnotes)

        chunk_pairs = _pair_chunks_for_stage3(
            chapter.raw_text,
            base_text,
            max_chars=self._chunk_max_chars,
            overlap_paragraphs=self._chunk_overlap_paragraphs,
        )
        edited_parts: list[str] = []
        all_footnotes: list[FootnoteItem] = []
        summary_parts: list[str] = []
        raw_flags: list[FlagItem] = []
        output_para_offset = 0

        for raw_chunk, draft_chunk in chunk_pairs:
            extra_sections = [reedit_xml]
            if existing_footnotes_xml:
                extra_sections.append(existing_footnotes_xml)
            messages = self._build_chunk_messages(
                project_id=project_id,
                static_prefix=static_prefix,
                chronology_xml=chronology_xml,
                raw_chunk=raw_chunk,
                draft_chunk=draft_chunk,
                extra_sections=extra_sections,
            )
            estimate_text = (
                draft_chunk.text if len(draft_chunk.text) >= len(raw_chunk.text) else raw_chunk.text
            )
            parsed = self._complete_and_parse(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage3",
                model=model,
                messages=messages,
                parser_fn=parse_stage3_xml,
                source_token_estimate=_estimate_source_tokens(estimate_text),
            )
            self._validate_anchors_or_record(
                project_id, chapter_id, draft_chunk.text, parsed.edited_text
            )
            edited_parts.append(parsed.edited_text)
            all_footnotes.extend(parsed.footnotes)
            if parsed.summary_update:
                summary_parts.append(parsed.summary_update)
            raw_flags.extend(_offset_flags(parsed.flags, output_para_offset))
            output_para_offset += len(_split_paragraphs(parsed.edited_text))

        merged_edited = "\n\n".join(part for part in edited_parts if part)
        merged_summary = _merge_stage3_summaries(summary_parts)
        resolved_footnotes = all_footnotes if all_footnotes else existing_footnotes

        return self._persist_stage3_result(
            chapter_id=chapter_id,
            project_id=project_id,
            raw_text=chapter.raw_text,
            edited_text=merged_edited,
            footnotes=resolved_footnotes,
            summary_update=merged_summary,
            raw_flags=raw_flags,
            model=model,
            change_reason=RevisionReason.TARGETED_REEDIT,
            force_overwrite=force_overwrite,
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
            chapter.is_manually_edited = True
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
        source_token_estimate: int | None = None,
    ) -> _ParsedT:
        response = self._gateway.complete(
            project_id=project_id,
            chapter_id=chapter_id,
            stage=stage,
            model=model,
            messages=messages,
            response_format=response_format,
            source_token_estimate=source_token_estimate,
        )
        if response.finish_reason.strip().lower() == "length":
            logger.warning(
                "Конвеєр (%s): відповідь для chapter_id=%d (project_id=%d, model=%s) "
                "обрізано через ліміт токенів (finish_reason=length, output_tokens=%d).",
                stage,
                chapter_id,
                project_id,
                model,
                response.output_tokens,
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
        extra_sections: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        glossary_source = raw_chunk.text or (draft_chunk.text if draft_chunk is not None else "")
        glossary_xml = self._build_glossary_xml(project_id, glossary_source)
        sections = [glossary_xml, chronology_xml, *extra_sections]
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
        *,
        force_overwrite: bool = False,
    ) -> None:
        with get_session(self._engine) as session:
            db_chapter = session.get(Chapter, chapter_id)
            if db_chapter is None:
                raise PipelineError(f"Главу id={chapter_id} не знайдено.")
            self._ensure_can_overwrite(db_chapter, force_overwrite=force_overwrite)
            db_chapter.chapter_summary = summary
            db_chapter.status = ChapterStatus.EXTRACTED
            db_chapter.updated_at = utc_now()
            session.add(db_chapter)
            critical_events = self._log_critical_flags(
                session, project_id, chapter_id, "stage1", aligned_flags
            )
        self._notify_critical_events(critical_events)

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
        force_overwrite: bool = False,
    ) -> Stage2Output:
        self._validate_anchors_or_record(project_id, chapter_id, raw_text, translation)
        aligned_flags = align_flags_to_paragraphs(translation, raw_flags)
        flags_json = json.dumps([f.model_dump() for f in aligned_flags], ensure_ascii=False)

        with get_session(self._engine) as session:
            db_chapter = session.get(Chapter, chapter_id)
            if db_chapter is None:
                raise PipelineError(f"Главу id={chapter_id} не знайдено.")
            self._ensure_can_overwrite(db_chapter, force_overwrite=force_overwrite)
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
            critical_events = self._log_critical_flags(
                session, project_id, chapter_id, "stage2", aligned_flags
            )

        self._notify_critical_events(critical_events)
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
        force_overwrite: bool = False,
    ) -> Stage3Output:
        self._validate_anchors_or_record(project_id, chapter_id, raw_text, edited_text)
        aligned_flags = align_flags_to_paragraphs(edited_text, raw_flags)
        footnotes_json = json.dumps([fn.model_dump() for fn in footnotes], ensure_ascii=False)
        flags_json = json.dumps([fl.model_dump() for fl in aligned_flags], ensure_ascii=False)

        with get_session(self._engine) as session:
            db_chapter = session.get(Chapter, chapter_id)
            if db_chapter is None:
                raise PipelineError(f"Главу id={chapter_id} не знайдено.")
            self._ensure_can_overwrite(db_chapter, force_overwrite=force_overwrite)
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
            critical_events = self._log_critical_flags(
                session, project_id, chapter_id, "stage3", aligned_flags
            )

        self._notify_critical_events(critical_events)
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
        return wrap_preformatted_xml_section(
            "glossary",
            block,
            empty_placeholder="(порожній)",
        )

    def _build_recent_chronology_xml(self, project_id: int, before_chapter: int) -> str:
        recent = self._chronology_service.get_recent_chapter_summaries(
            project_id, before_chapter=before_chapter, window_size=15
        )
        block = self._chronology_service.format_recent_chronology_block(recent)
        return wrap_preformatted_xml_section(
            "recent_chronology",
            block,
            empty_placeholder="(попередніх глав немає)",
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
    ) -> list[SystemEvent]:
        events: list[SystemEvent] = []
        for flag in flags:
            if flag.level != "critical":
                continue
            event = SystemEvent(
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
            session.add(event)
            events.append(event)
        if events:
            session.flush()
            for event in events:
                session.refresh(event)
        return events

    def _notify_critical_events(self, events: Sequence[SystemEvent]) -> None:
        callback = self._on_critical_event
        if callback is None or not events:
            return
        for event in events:
            try:
                callback(event)
            except Exception as exc:
                logger.warning(
                    "Помилка під час виклику on_critical_event для події id=%s: %s",
                    event.id,
                    exc,
                )
