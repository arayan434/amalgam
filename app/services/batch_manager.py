"""Асинхронний Batch API Manager (OpenAI, Anthropic, Gemini) та фоновий планувальник."""

from __future__ import annotations

import importlib
import json
import logging
from collections.abc import Callable, Sequence
from typing import Any, Literal

from sqlalchemy import Engine, func
from sqlmodel import Session, col, select

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AnchorIntegrityError,
    BatchError,
    CircuitBreakerError,
    LLMOutputParseError,
)
from app.db.models import (
    ApiUsageLog,
    BatchJob,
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
from app.services.batch_http_adapter import HttpBatchAdapter
from app.services.batch_models import (
    ACTIVE_BATCH_STATUSES,
    SUPPORTED_BATCH_PROVIDERS,
    VALID_STAGES,
    BatchItemResult,
    BatchJobDTO,
    BatchPollResult,
    BatchProviderAdapter,
    BatchRequestItem,
    BatchStatus,
    _extract_chapter_and_chunk,
    _normalize_gemini_model,
    _redact_error_text,
)
from app.services.batch_reassembler import (
    build_chapter_batch_requests,
    reassemble_stage1,
    reassemble_stage2,
    reassemble_stage3,
    validate_and_order_chunks,
)
from app.services.batch_scheduler import AmalgamScheduler
from app.services.glossary import (
    ChronologyService,
    GlossaryService,
    PresetService,
)
from app.services.llm_gateway import SAFETY_FINISH_REASONS, LLMGateway
from app.services.pipeline import (
    DEFAULT_CHUNK_MAX_CHARS,
    DEFAULT_CHUNK_OVERLAP_PARAGRAPHS,
    FlagItem,
    _estimate_source_tokens,
    _pair_chunks_for_stage3,
    split_into_chunks,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AmalgamScheduler",
    "BatchItemResult",
    "BatchJobDTO",
    "BatchManager",
    "BatchPollResult",
    "BatchProviderAdapter",
    "BatchRequestItem",
    "BatchStatus",
    "HttpBatchAdapter",
    "SUPPORTED_BATCH_PROVIDERS",
    "_extract_chapter_and_chunk",
    "_normalize_gemini_model",
]


class BatchManager:
    """Менеджер асинхронних Batch-завдань із відновленням після перезапуску."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        settings: Settings | None = None,
        adapter: BatchProviderAdapter | None = None,
        gateway: LLMGateway | None = None,
        on_batch_completed: Callable[[int, int, tuple[int, ...]], None] | None = None,
        chunk_max_chars: int | None = None,
        chunk_overlap_paragraphs: int | None = None,
        supervisor_service: Any | None = None,
    ) -> None:
        if chunk_max_chars is not None and chunk_max_chars < 1:
            raise ValueError("chunk_max_chars має бути >= 1.")
        if chunk_overlap_paragraphs is not None and chunk_overlap_paragraphs < 0:
            raise ValueError("chunk_overlap_paragraphs має бути >= 0.")

        self._settings = settings or get_settings()
        self._engine = engine or get_engine(self._settings)
        self._adapter = adapter or HttpBatchAdapter(settings=self._settings)
        self._on_batch_completed = on_batch_completed
        self._chunk_max_chars = (
            DEFAULT_CHUNK_MAX_CHARS if chunk_max_chars is None else chunk_max_chars
        )
        self._chunk_overlap_paragraphs = (
            DEFAULT_CHUNK_OVERLAP_PARAGRAPHS
            if chunk_overlap_paragraphs is None
            else chunk_overlap_paragraphs
        )
        self._supervisor_service = supervisor_service
        self._llm_gateway = gateway or LLMGateway(engine=self._engine, settings=self._settings)
        self._glossary_service = GlossaryService(engine=self._engine, settings=self._settings)
        self._chronology_service = ChronologyService(engine=self._engine, settings=self._settings)
        self._preset_service = PresetService(engine=self._engine, settings=self._settings)

    def submit_batch(
        self,
        project_id: int,
        *,
        provider: str,
        stage: Literal["stage1", "stage2", "stage3"],
        chapter_ids: Sequence[int],
    ) -> BatchJobDTO:
        """Формує пакет запитів для обраного етапу та реєструє BatchJob у SQLite."""
        if stage not in VALID_STAGES:
            raise BatchError(f"Невідомий етап для Batch API: '{stage}'.")
        normalized_provider = provider.strip().lower()
        if not normalized_provider:
            raise BatchError("Провайдер Batch API не може бути порожнім.")
        if not chapter_ids:
            raise BatchError("Перелік глав для Batch-завдання порожній.")

        project, preset, model = self._load_project_context(project_id, stage=stage)
        chapters = self._load_eligible_chapters(project_id, stage=stage, chapter_ids=chapter_ids)
        resolved_project_id = project.id if project.id is not None else project_id
        requests: list[BatchRequestItem] = []
        for chapter in chapters:
            requests.extend(
                build_chapter_batch_requests(
                    project_id=resolved_project_id,
                    preset=preset,
                    model=model,
                    stage=stage,
                    chapter=chapter,
                    max_tokens=self._settings.llm_default_max_tokens,
                    chunk_max_chars=self._chunk_max_chars,
                    chunk_overlap_paragraphs=self._chunk_overlap_paragraphs,
                    glossary_service=self._glossary_service,
                    chronology_service=self._chronology_service,
                    preset_service=self._preset_service,
                )
            )

        try:
            external_batch_id = self._adapter.submit(
                provider=normalized_provider, requests=requests
            )
        except BatchError as exc:
            tripped = self._record_gateway_failure(
                project_id=project_id,
                chapter_id=None,
                detail=f"Помилка надсилання Batch ({normalized_provider}, {stage}): {exc}",
            )
            if tripped:
                raise CircuitBreakerError(
                    "Конвеєр заблоковано Circuit Breaker після збою надсилання Batch.",
                    reason="consecutive_failures",
                    project_id=project_id,
                ) from exc
            raise
        if not external_batch_id or not external_batch_id.strip():
            raise BatchError("Адаптер Batch API повернув порожній external_batch_id.")

        eligible_ids = [ch.id for ch in chapters if ch.id is not None]
        with get_session(self._engine) as session:
            job = BatchJob(
                project_id=project_id,
                provider=normalized_provider,
                external_batch_id=external_batch_id.strip(),
                stage=stage,
                chapter_ids_json=json.dumps(eligible_ids),
                status=BatchStatus.SUBMITTED.value,
            )
            session.add(job)
            session.flush()
            session.refresh(job)
            return self._to_dto(job)

    def poll_active_batches(self) -> list[BatchJobDTO]:
        """Опитує всі активні Batch-завдання (submitted/in_progress) та застосовує результати."""
        with get_session(self._engine) as session:
            active_jobs = list(
                session.exec(
                    select(BatchJob)
                    .where(col(BatchJob.status).in_(ACTIVE_BATCH_STATUSES))
                    .order_by(col(BatchJob.id).asc())
                ).all()
            )

        updated_dtos: list[BatchJobDTO] = []
        for job in active_jobs:
            job_id = job.id
            if job_id is None:
                continue

            try:
                self._llm_gateway.check_circuit_breaker_and_budget(job.project_id)
            except CircuitBreakerError as exc:
                logger.warning(
                    "Пропущено опитування batch_job_id=%d (project_id=%d): %s",
                    job_id,
                    job.project_id,
                    exc,
                )
                updated_dtos.append(self._to_dto(job))
                continue

            try:
                poll_result = self._adapter.poll(
                    provider=job.provider,
                    external_batch_id=job.external_batch_id,
                )
            except BatchError as exc:
                logger.warning(
                    "Не вдалося опитати batch_job_id=%d (%s): %s",
                    job_id,
                    job.provider,
                    exc,
                )
                self._record_gateway_failure(
                    project_id=job.project_id,
                    chapter_id=None,
                    detail=f"Помилка опитування Batch ({job.provider}): {exc}",
                )
                updated_dtos.append(self._to_dto(job))
                continue

            dto, completed_chapters = self._apply_poll_result(job_id, poll_result)
            if dto is None:
                continue
            updated_dtos.append(dto)
            if dto.status == BatchStatus.COMPLETED.value:
                self._dispatch_batch_completed(dto.project_id, dto.id, completed_chapters)

        return updated_dtos

    def list_batch_jobs(self, project_id: int | None = None) -> list[BatchJobDTO]:
        """Повертає перелік Batch-завдань (опційно відфільтрований за проєктом)."""
        with get_session(self._engine) as session:
            stmt = select(BatchJob)
            if project_id is not None:
                stmt = stmt.where(BatchJob.project_id == project_id)
            stmt = stmt.order_by(col(BatchJob.id).desc())
            jobs = list(session.exec(stmt).all())
        return [self._to_dto(job) for job in jobs]

    def cancel_batch(self, batch_job_id: int) -> BatchJobDTO:
        """Скасовує активне Batch-завдання у провайдера та фіксує статус у БД."""
        with get_session(self._engine) as session:
            job = session.get(BatchJob, batch_job_id)
            if job is None:
                raise BatchError(f"Batch-завдання з id={batch_job_id} не знайдено.")
            if job.status not in ACTIVE_BATCH_STATUSES:
                raise BatchError(
                    f"Batch-завдання id={batch_job_id} уже в термінальному статусі '{job.status}'."
                )
            provider = job.provider
            external_batch_id = job.external_batch_id

        self._adapter.cancel(provider=provider, external_batch_id=external_batch_id)

        with get_session(self._engine) as session:
            job = session.get(BatchJob, batch_job_id)
            if job is None:
                raise BatchError(f"Batch-завдання з id={batch_job_id} не знайдено.")
            job.status = BatchStatus.CANCELLED.value
            session.add(job)
            session.add(
                SystemEvent(
                    project_id=job.project_id,
                    level=EventLevel.INFO,
                    category="batch_job",
                    message=(
                        f"Batch-завдання #{batch_job_id} ({job.provider}, {job.stage}) "
                        "скасовано користувачем."
                    ),
                )
            )
            session.flush()
            session.refresh(job)
            return self._to_dto(job)

    def _is_circuit_breaker_tripped(self, project_id: int) -> bool:
        with get_session(self._engine) as session:
            project = session.get(Project, project_id)
            return bool(project is not None and project.circuit_breaker_tripped)

    def _load_project_context(
        self,
        project_id: int,
        *,
        stage: Literal["stage1", "stage2", "stage3"],
    ) -> tuple[Project, LanguagePreset, str]:
        with get_session(self._engine) as session:
            project = session.get(Project, project_id)
        if project is None:
            raise BatchError(f"Проєкт id={project_id} не знайдено.")

        self._llm_gateway.check_circuit_breaker_and_budget(project_id)

        model = str(getattr(project, f"{stage}_model", "") or "").strip()
        if not model:
            raise BatchError(
                f"Для проєкту id={project_id} не налаштовано модель для '{stage}'."
            )

        preset = (
            self._preset_service.get_preset(project.language_preset_id)
            if project.language_preset_id is not None
            else self._preset_service.get_preset_by_code("kr_ua")
        )
        return project, preset, model

    def _load_eligible_chapters(
        self,
        project_id: int,
        *,
        stage: Literal["stage1", "stage2", "stage3"],
        chapter_ids: Sequence[int],
    ) -> list[Chapter]:
        ordered_ids = list(dict.fromkeys(chapter_ids))
        rows: list[Chapter] = []
        chunk_size = 500
        with get_session(self._engine) as session:
            for offset in range(0, len(ordered_ids), chunk_size):
                batch_ids = ordered_ids[offset : offset + chunk_size]
                rows.extend(
                    session.exec(
                        select(Chapter)
                        .where(Chapter.project_id == project_id)
                        .where(col(Chapter.id).in_(batch_ids))
                    ).all()
                )
        by_id = {ch.id: ch for ch in rows if ch.id is not None}

        eligible: list[Chapter] = []
        for cid in ordered_ids:
            chapter = by_id.get(cid)
            if chapter is None or chapter.is_manually_edited:
                continue
            if stage == "stage3" and (not chapter.draft_text or not chapter.draft_text.strip()):
                continue
            eligible.append(chapter)

        if not eligible:
            raise BatchError(
                f"У проєкті id={project_id} немає жодної придатної глави для '{stage}'."
            )
        return eligible

    def _apply_poll_result(
        self,
        job_id: int,
        poll_result: BatchPollResult,
    ) -> tuple[BatchJobDTO | None, tuple[int, ...]]:
        if poll_result.status in {BatchStatus.SUBMITTED, BatchStatus.IN_PROGRESS}:
            with get_session(self._engine) as session:
                job = session.get(BatchJob, job_id)
                if job is None:
                    logger.warning("BatchJob id=%d зник із БД під час оновлення статусу.", job_id)
                    return None, ()
                if job.status != poll_result.status.value:
                    job.status = poll_result.status.value
                    session.add(job)
                session.flush()
                session.refresh(job)
                return self._to_dto(job), ()

        if poll_result.status in {BatchStatus.FAILED, BatchStatus.CANCELLED}:
            detail = _redact_error_text(poll_result.error_message) or "без додаткових деталей"
            with get_session(self._engine) as session:
                job = session.get(BatchJob, job_id)
                if job is None:
                    logger.warning("BatchJob id=%d зник із БД перед фіксацією помилки.", job_id)
                    return None, ()
                failed_project_id = job.project_id
                failed_provider = job.provider
                failed_stage = job.stage
                job.status = poll_result.status.value
                session.add(job)
                session.add(
                    SystemEvent(
                        project_id=job.project_id,
                        level=EventLevel.WARNING,
                        category="batch_job",
                        message=(
                            f"Batch-завдання #{job_id} ({job.provider}, {job.stage}) "
                            f"завершилося зі статусом '{poll_result.status.value}': {detail}."
                        ),
                    )
                )
                session.flush()
                session.refresh(job)
                dto = self._to_dto(job)
            if poll_result.status == BatchStatus.FAILED:
                self._record_gateway_failure(
                    project_id=failed_project_id,
                    chapter_id=None,
                    detail=(
                        f"Batch-завдання #{job_id} ({failed_provider}, {failed_stage}) "
                        f"завершилося зі статусом 'failed': {detail}."
                    ),
                )
            return dto, ()

        processed_ids, halted_by_cb, has_failures = self._process_completed_items(
            job_id, poll_result.items
        )
        if halted_by_cb:
            final_status = BatchStatus.PAUSED_CB
        elif has_failures:
            final_status = BatchStatus.PARTIAL_FAILURE
        else:
            final_status = BatchStatus.COMPLETED
        with get_session(self._engine) as session:
            job = session.get(BatchJob, job_id)
            if job is None:
                logger.warning("BatchJob id=%d зник із БД після обробки елементів.", job_id)
                return None, ()
            job.status = final_status.value
            session.add(job)
            session.flush()
            session.refresh(job)
            dto = self._to_dto(job)

        if halted_by_cb:
            return dto, ()
        resolved_ids = tuple(dict.fromkeys(processed_ids)) or dto.chapter_ids
        return dto, resolved_ids

    def _process_completed_items(
        self,
        job_id: int,
        items: Sequence[BatchItemResult],
    ) -> tuple[list[int], bool, bool]:
        with get_session(self._engine) as session:
            job = session.get(BatchJob, job_id)
            if job is None:
                logger.warning(
                    "BatchJob id=%d не знайдено у БД під час обробки результатів.",
                    job_id,
                )
                return [], False, False
            project = session.get(Project, job.project_id)
            if project is not None and project.circuit_breaker_tripped:
                logger.warning(
                    "Зупинено обробку результатів batch_job_id=%d (project_id=%d): "
                    "Circuit Breaker уже активовано.",
                    job_id,
                    job.project_id,
                )
                return [], True, False
            stage_model = (
                str(getattr(project, f"{job.stage}_model", "") or "").strip()
                if project is not None
                else ""
            )
            job_stage = job.stage
            project_id = job.project_id
            expected_chapter_ids = self._parse_chapter_ids_json(job.chapter_ids_json)

        grouped: dict[int, list[tuple[int | None, int | None, BatchItemResult]]] = {}
        unknown_items: list[BatchItemResult] = []
        for item in items:
            parsed_ch_id, chunk_idx, chunk_total = _extract_chapter_and_chunk(item.custom_id)
            chapter_id = item.chapter_id or parsed_ch_id
            if chapter_id <= 0:
                unknown_items.append(item)
                continue
            grouped.setdefault(chapter_id, []).append((chunk_idx, chunk_total, item))

        if unknown_items:
            with get_session(self._engine) as session:
                for unknown in unknown_items:
                    self._record_item_usage(
                        session=session,
                        project_id=project_id,
                        chapter_id=None,
                        stage=job_stage,
                        model_name=stage_model,
                        item=unknown,
                    )
                    session.add(
                        SystemEvent(
                            project_id=project_id,
                            level=EventLevel.WARNING,
                            category="batch_item_error",
                            message=(
                                "Отримано результат Batch для невідомої глави "
                                f"'{unknown.custom_id}'."
                            ),
                        )
                    )

        has_failures = False
        missing_chapters = [cid for cid in expected_chapter_ids if cid not in grouped]
        actual_missing_cids: list[int] = []
        if missing_chapters:
            with get_session(self._engine) as session:
                for missing_cid in missing_chapters:
                    chapter = session.get(Chapter, missing_cid)
                    if (
                        chapter is not None
                        and chapter.project_id == project_id
                        and not chapter.is_manually_edited
                    ):
                        chapter.status = ChapterStatus.ERROR
                        chapter.updated_at = utc_now()
                        session.add(chapter)
                        session.add(
                            SystemEvent(
                                project_id=project_id,
                                chapter_id=missing_cid,
                                level=EventLevel.WARNING,
                                category="batch_item_error",
                                message=(
                                    f"Не отримано жодної частини результату Batch ({job_stage}) "
                                    f"для глави #{chapter.chapter_number}."
                                ),
                            )
                        )
                        actual_missing_cids.append(missing_cid)

        if actual_missing_cids:
            has_failures = True
            for missing_cid in actual_missing_cids:
                if self._record_gateway_failure(
                    project_id=project_id,
                    chapter_id=missing_cid,
                    detail=(
                        f"Не отримано жодної частини результату Batch ({job_stage}) "
                        f"для глави id={missing_cid}."
                    ),
                ):
                    return [], True, True

        processed_ids: list[int] = []
        for chapter_id, chunk_entries in grouped.items():
            if self._is_circuit_breaker_tripped(project_id):
                logger.warning(
                    "Перервано обробку batch_job_id=%d перед chapter_id=%d: "
                    "Circuit Breaker активовано.",
                    job_id,
                    chapter_id,
                )
                return processed_ids, True, has_failures
            processed_ids.append(chapter_id)
            breaker_tripped, chapter_failed = self._process_chapter_items(
                project_id=project_id,
                chapter_id=chapter_id,
                stage=job_stage,
                stage_model=stage_model,
                chunk_entries=chunk_entries,
            )
            if chapter_failed:
                has_failures = True
            if breaker_tripped:
                return processed_ids, True, True
        return processed_ids, False, has_failures

    def _record_gateway_failure(
        self,
        *,
        project_id: int,
        chapter_id: int | None,
        detail: str,
    ) -> bool:
        """Фіксує збій у лічильнику Circuit Breaker; повертає True при спрацюванні CB."""
        try:
            self._llm_gateway.record_failure(
                project_id=project_id,
                chapter_id=chapter_id,
                detail=detail,
            )
        except CircuitBreakerError as exc:
            logger.warning(
                "Circuit Breaker спрацював після збою Batch для project_id=%d "
                "chapter_id=%d: %s",
                project_id,
                chapter_id,
                exc,
            )
            return True
        return False

    def _estimate_item_source_tokens(
        self,
        *,
        stage: str,
        raw_text: str,
        draft_text: str,
        ordered_items: Sequence[BatchItemResult],
    ) -> list[int]:
        """Обчислює точну оцінку токенів оригіналу для кожної частини глави."""
        full_estimate = _estimate_source_tokens(raw_text)
        if len(ordered_items) <= 1:
            return [full_estimate for _ in ordered_items]

        if stage == "stage3" and draft_text.strip():
            pairs = _pair_chunks_for_stage3(
                raw_text,
                draft_text,
                max_chars=self._chunk_max_chars,
                overlap_paragraphs=self._chunk_overlap_paragraphs,
            )
            if len(pairs) == len(ordered_items):
                return [_estimate_source_tokens(raw_chunk.text) for raw_chunk, _ in pairs]
            return [full_estimate for _ in ordered_items]

        chunks = split_into_chunks(
            raw_text,
            max_chars=self._chunk_max_chars,
            overlap_paragraphs=self._chunk_overlap_paragraphs,
        )
        if len(chunks) == len(ordered_items):
            return [_estimate_source_tokens(chunk.text) for chunk in chunks]
        return [full_estimate for _ in ordered_items]

    def _process_chapter_items(
        self,
        *,
        project_id: int,
        chapter_id: int,
        stage: str,
        stage_model: str,
        chunk_entries: Sequence[tuple[int | None, int | None, BatchItemResult]],
    ) -> tuple[bool, bool]:
        safety_item: BatchItemResult | None = None
        item_error_detail: str | None = None
        validation_error_detail: str | None = None
        chapter_number = 0
        raw_text = ""
        draft_text = ""
        ordered_items: list[BatchItemResult] = []

        with get_session(self._engine) as session:
            chapter = session.get(Chapter, chapter_id) if chapter_id > 0 else None
            valid_chapter_id = (
                chapter.id
                if chapter is not None and chapter.project_id == project_id
                else None
            )
            for _, _, item in chunk_entries:
                self._record_item_usage(
                    session=session,
                    project_id=project_id,
                    chapter_id=valid_chapter_id,
                    stage=stage,
                    model_name=stage_model,
                    item=item,
                )

            if chapter is None or valid_chapter_id is None:
                first_cid = chunk_entries[0][2].custom_id
                session.add(
                    SystemEvent(
                        project_id=project_id,
                        level=EventLevel.WARNING,
                        category="batch_item_error",
                        message=f"Отримано результат Batch для невідомої глави '{first_cid}'.",
                    )
                )
                return False, False

            chapter_number = chapter.chapter_number
            raw_text = chapter.raw_text
            draft_text = chapter.draft_text or ""

            for _, _, item in chunk_entries:
                if item.finish_reason.strip().lower() in SAFETY_FINISH_REASONS:
                    safety_item = item
                    break

            if safety_item is not None:
                chapter.status = ChapterStatus.ERROR
                chapter.updated_at = utc_now()
                session.add(chapter)
            else:
                error_item = next((item for _, _, item in chunk_entries if item.error), None)
                if error_item is not None:
                    item_error_detail = _redact_error_text(error_item.error or "")
                    chapter.status = ChapterStatus.ERROR
                    chapter.updated_at = utc_now()
                    session.add(chapter)
                    session.add(
                        SystemEvent(
                            project_id=project_id,
                            chapter_id=valid_chapter_id,
                            level=EventLevel.WARNING,
                            category="batch_item_error",
                            message=(
                                f"Помилка елемента Batch ({stage}) для глави "
                                f"#{chapter.chapter_number}: {item_error_detail}"
                            ),
                        )
                    )
                elif chapter.is_manually_edited:
                    session.add(
                        SystemEvent(
                            project_id=project_id,
                            chapter_id=valid_chapter_id,
                            level=EventLevel.WARNING,
                            category="manual_edit_protection",
                            message=(
                                f"Результат Batch ({stage}) для глави #{chapter.chapter_number} "
                                "пропущено через ручні правки (is_manually_edited=True)."
                            ),
                        )
                    )
                    return False, False
                else:
                    ordered_items, validation_error_detail = validate_and_order_chunks(
                        chunk_entries
                    )
                    if validation_error_detail is not None:
                        chapter.status = ChapterStatus.ERROR
                        chapter.updated_at = utc_now()
                        session.add(chapter)
                        session.add(
                            SystemEvent(
                                project_id=project_id,
                                chapter_id=valid_chapter_id,
                                level=EventLevel.WARNING,
                                category="batch_item_error",
                                message=(
                                    f"Неповний набір частин Batch ({stage}) для глави "
                                    f"#{chapter.chapter_number}: {validation_error_detail}."
                                ),
                            )
                        )

        if safety_item is not None:
            self._emit_event(
                project_id=project_id,
                chapter_id=valid_chapter_id,
                level=EventLevel.CRITICAL,
                category="safety_refusal",
                message=(
                    f"Відмова фільтра безпеки у Batch API ({stage}) "
                    f"для глави #{chapter_number} "
                    f"(finish_reason='{safety_item.finish_reason}')."
                ),
            )
            return False, True

        if item_error_detail is not None:
            tripped = self._record_gateway_failure(
                project_id=project_id,
                chapter_id=valid_chapter_id,
                detail=f"Помилка елемента Batch ({stage}): {item_error_detail}",
            )
            return tripped, True

        if validation_error_detail is not None:
            tripped = self._record_gateway_failure(
                project_id=project_id,
                chapter_id=valid_chapter_id,
                detail=f"Неповний набір частин Batch ({stage}): {validation_error_detail}",
            )
            return tripped, True

        for ordered_item in ordered_items:
            if ordered_item.finish_reason.strip().lower() == "length":
                trunc_msg = (
                    f"Відповідь Batch ({stage}) для глави #{chapter_number} "
                    f"('{ordered_item.custom_id}') обрізано через ліміт токенів "
                    "(finish_reason=length)."
                )
                logger.warning(trunc_msg)
                self._emit_event(
                    project_id=project_id,
                    chapter_id=valid_chapter_id,
                    level=EventLevel.WARNING,
                    category="output_truncated",
                    message=trunc_msg,
                )

        source_estimates = self._estimate_item_source_tokens(
            stage=stage,
            raw_text=raw_text,
            draft_text=draft_text,
            ordered_items=ordered_items,
        )
        try:
            for ordered_item, source_estimate in zip(
                ordered_items, source_estimates, strict=True
            ):
                self._llm_gateway.check_output_watchdog(
                    project_id=project_id,
                    chapter_id=valid_chapter_id,
                    content=ordered_item.content,
                    input_tokens=max(0, ordered_item.input_tokens),
                    output_tokens=max(0, ordered_item.output_tokens),
                    source_token_estimate=source_estimate,
                    stage=stage,
                )
        except CircuitBreakerError as exc:
            # LLMGateway._trip_circuit_breaker() уже зафіксував CRITICAL SystemEvent у БД.
            with get_session(self._engine) as session:
                ch_err = session.get(Chapter, valid_chapter_id)
                if ch_err is not None:
                    ch_err.status = ChapterStatus.ERROR
                    ch_err.updated_at = utc_now()
                    session.add(ch_err)
            logger.warning(
                "Watchdog зупинив Batch (%s) для project_id=%d chapter_id=%d: %s",
                stage,
                project_id,
                valid_chapter_id,
                exc,
            )
            return True, True

        return self._parse_and_persist_chapter_chunks_with_status(
            project_id=project_id,
            chapter_id=valid_chapter_id,
            chapter_number=chapter_number,
            raw_text=raw_text,
            stage=stage,
            stage_model=stage_model,
            items=ordered_items,
        )

    def _skip_if_manually_edited(
        self,
        *,
        session: Session,
        chapter: Chapter,
        project_id: int,
        chapter_id: int,
        chapter_number: int,
        stage: str,
        force_overwrite: bool,
    ) -> bool:
        if force_overwrite or not chapter.is_manually_edited:
            return False
        logger.warning(
            "Пропущено збереження результату Batch (%s) для глави id=%d (#%d): "
            "глава була відредагована вручну.",
            stage,
            chapter_id,
            chapter_number,
        )
        session.add(
            SystemEvent(
                project_id=project_id,
                chapter_id=chapter_id,
                level=EventLevel.WARNING,
                category="manual_edit_protection",
                message=(
                    f"Результат Batch ({stage}) для глави #{chapter_number} "
                    "пропущено через ручні правки (is_manually_edited=True)."
                ),
            )
        )
        return True

    def _parse_and_persist_chapter_chunks(
        self,
        *,
        project_id: int,
        chapter_id: int,
        chapter_number: int,
        raw_text: str,
        stage: str,
        stage_model: str,
        items: Sequence[BatchItemResult],
        force_overwrite: bool = False,
    ) -> bool:
        breaker_tripped, _ = self._parse_and_persist_chapter_chunks_with_status(
            project_id=project_id,
            chapter_id=chapter_id,
            chapter_number=chapter_number,
            raw_text=raw_text,
            stage=stage,
            stage_model=stage_model,
            items=items,
            force_overwrite=force_overwrite,
        )
        return breaker_tripped

    def _parse_and_persist_chapter_chunks_with_status(
        self,
        *,
        project_id: int,
        chapter_id: int,
        chapter_number: int,
        raw_text: str,
        stage: str,
        stage_model: str,
        items: Sequence[BatchItemResult],
        force_overwrite: bool = False,
    ) -> tuple[bool, bool]:
        critical_flags: list[FlagItem] = []
        persisted = False
        try:
            if stage == "stage1":
                merged_terms, merged_summary, aligned_flags = reassemble_stage1(
                    raw_text=raw_text,
                    items=items,
                    chunk_max_chars=self._chunk_max_chars,
                    chunk_overlap_paragraphs=self._chunk_overlap_paragraphs,
                )
                with get_session(self._engine) as session:
                    chapter = session.get(Chapter, chapter_id)
                    if chapter is None:
                        self._handle_missing_chapter_on_persist(
                            session=session,
                            project_id=project_id,
                            chapter_id=chapter_id,
                            stage=stage,
                        )
                        return False, True
                    if self._skip_if_manually_edited(
                        session=session,
                        chapter=chapter,
                        project_id=project_id,
                        chapter_id=chapter_id,
                        chapter_number=chapter_number,
                        stage=stage,
                        force_overwrite=force_overwrite,
                    ):
                        return False, False
                    chapter.chapter_summary = merged_summary
                    chapter.status = ChapterStatus.EXTRACTED
                    chapter.updated_at = utc_now()
                    session.add(chapter)
                    persisted = True
                self._glossary_service.upsert_extracted_terms(
                    project_id, chapter_number, merged_terms
                )
                critical_flags = [f for f in aligned_flags if f.level == "critical"]
            elif stage == "stage2":
                full_translation, aligned_flags = reassemble_stage2(
                    raw_text=raw_text,
                    items=items,
                )
                flags_json = json.dumps(
                    [f.model_dump() for f in aligned_flags], ensure_ascii=False
                )
                with get_session(self._engine) as session:
                    chapter = session.get(Chapter, chapter_id)
                    if chapter is None:
                        self._handle_missing_chapter_on_persist(
                            session=session,
                            project_id=project_id,
                            chapter_id=chapter_id,
                            stage=stage,
                        )
                        return False, True
                    if self._skip_if_manually_edited(
                        session=session,
                        chapter=chapter,
                        project_id=project_id,
                        chapter_id=chapter_id,
                        chapter_number=chapter_number,
                        stage=stage,
                        force_overwrite=force_overwrite,
                    ):
                        return False, False
                    chapter.draft_text = full_translation
                    chapter.status = ChapterStatus.TRANSLATED
                    chapter.updated_at = utc_now()
                    session.add(chapter)
                    next_ver = self._next_revision_version(
                        session, chapter_id, RevisionStage.DRAFT
                    )
                    session.add(
                        ChapterRevision(
                            chapter_id=chapter_id,
                            stage=RevisionStage.DRAFT,
                            version_num=next_ver,
                            text_content=full_translation,
                            flags_json=flags_json,
                            model_name=stage_model,
                            change_reason=RevisionReason.INITIAL,
                        )
                    )
                    persisted = True
                critical_flags = [f for f in aligned_flags if f.level == "critical"]
            else:
                full_edited_text, footnotes, summary_update, aligned_flags = reassemble_stage3(
                    raw_text=raw_text,
                    items=items,
                )
                footnotes_json = json.dumps(
                    [fn.model_dump() for fn in footnotes], ensure_ascii=False
                )
                flags_json = json.dumps(
                    [fl.model_dump() for fl in aligned_flags], ensure_ascii=False
                )
                with get_session(self._engine) as session:
                    chapter = session.get(Chapter, chapter_id)
                    if chapter is None:
                        self._handle_missing_chapter_on_persist(
                            session=session,
                            project_id=project_id,
                            chapter_id=chapter_id,
                            stage=stage,
                        )
                        return False, True
                    if self._skip_if_manually_edited(
                        session=session,
                        chapter=chapter,
                        project_id=project_id,
                        chapter_id=chapter_id,
                        chapter_number=chapter_number,
                        stage=stage,
                        force_overwrite=force_overwrite,
                    ):
                        return False, False
                    chapter.final_text = full_edited_text
                    chapter.footnotes_json = footnotes_json
                    if summary_update:
                        chapter.chapter_summary = summary_update
                    chapter.status = ChapterStatus.EDITED
                    chapter.updated_at = utc_now()
                    session.add(chapter)
                    next_ver = self._next_revision_version(
                        session, chapter_id, RevisionStage.FINAL
                    )
                    session.add(
                        ChapterRevision(
                            chapter_id=chapter_id,
                            stage=RevisionStage.FINAL,
                            version_num=next_ver,
                            text_content=full_edited_text,
                            footnotes_json=footnotes_json,
                            flags_json=flags_json,
                            model_name=stage_model,
                            change_reason=RevisionReason.INITIAL,
                        )
                    )
                    persisted = True
                critical_flags = [f for f in aligned_flags if f.level == "critical"]
        except (LLMOutputParseError, AnchorIntegrityError) as exc:
            with get_session(self._engine) as session:
                chapter = session.get(Chapter, chapter_id)
                if chapter is not None:
                    chapter.status = ChapterStatus.ERROR
                    chapter.updated_at = utc_now()
                    session.add(chapter)
                session.add(
                    SystemEvent(
                        project_id=project_id,
                        chapter_id=chapter_id,
                        level=EventLevel.WARNING,
                        category="batch_item_error",
                        message=(
                            f"Помилка валідації відповіді Batch ({stage}) для глави "
                            f"#{chapter_number}: {exc}"
                        ),
                    )
                )
            tripped = self._record_gateway_failure(
                project_id=project_id,
                chapter_id=chapter_id,
                detail=f"Помилка валідації відповіді Batch ({stage}): {exc}",
            )
            return tripped, True

        if persisted:
            self._llm_gateway.reset_failure_counter(project_id)

        for flag in critical_flags:
            self._emit_event(
                project_id=project_id,
                chapter_id=chapter_id,
                level=EventLevel.CRITICAL,
                category="pipeline_flag",
                message=(
                    f"[{stage}] Абзац {flag.paragraph_index}: "
                    f"{flag.explanation} (цитата: '{flag.quote}')"
                ),
            )
        return False, False

    @staticmethod
    def _handle_missing_chapter_on_persist(
        *,
        session: Session,
        project_id: int,
        chapter_id: int,
        stage: str,
    ) -> None:
        logger.warning(
            "Глава id=%d (project_id=%d) зникла з БД перед збереженням результату Batch (%s).",
            chapter_id,
            project_id,
            stage,
        )
        session.add(
            SystemEvent(
                project_id=project_id,
                chapter_id=None,
                level=EventLevel.WARNING,
                category="batch_item_error",
                message=(
                    f"Не вдалося зберегти результат Batch ({stage}): "
                    f"главу id={chapter_id} не знайдено у БД."
                ),
            )
        )

    def _emit_event(
        self,
        *,
        project_id: int,
        chapter_id: int | None,
        level: EventLevel,
        category: str,
        message: str,
    ) -> None:
        if self._supervisor_service is not None and callable(
            getattr(self._supervisor_service, "record_event", None)
        ):
            self._supervisor_service.record_event(
                project_id=project_id,
                chapter_id=chapter_id,
                level=level,
                category=category,
                message=message,
            )
            return
        with get_session(self._engine) as session:
            session.add(
                SystemEvent(
                    project_id=project_id,
                    chapter_id=chapter_id,
                    level=level,
                    category=category,
                    message=message,
                )
            )

    @staticmethod
    def _record_item_usage(
        *,
        session: Session,
        project_id: int,
        chapter_id: int | None,
        stage: str,
        model_name: str,
        item: BatchItemResult,
    ) -> None:
        input_tokens = max(0, item.input_tokens)
        cached_tokens = max(0, item.cached_tokens)
        output_tokens = max(0, item.output_tokens)
        cost_usd = max(0.0, float(item.cost_usd))
        if (
            input_tokens <= 0
            and cached_tokens <= 0
            and output_tokens <= 0
            and cost_usd <= 0.0
        ):
            return

        if cost_usd <= 0.0 and model_name and (
            input_tokens > 0 or cached_tokens > 0 or output_tokens > 0
        ):
            cost_usd = max(
                0.0,
                LLMGateway.estimate_cost_usd(
                    model_name,
                    input_tokens,
                    cached_tokens,
                    output_tokens,
                    is_batch=True,
                ),
            )

        session.add(
            ApiUsageLog(
                project_id=project_id,
                chapter_id=chapter_id,
                stage=stage,
                model_name=model_name,
                input_tokens=input_tokens,
                cached_tokens=cached_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd,
            )
        )

    @staticmethod
    def _next_revision_version(
        session: Session,
        chapter_id: int,
        stage: RevisionStage,
    ) -> int:
        stmt = select(func.coalesce(func.max(ChapterRevision.version_num), 0)).where(
            ChapterRevision.chapter_id == chapter_id,
            ChapterRevision.stage == stage,
        )
        current_max = session.exec(stmt).one()
        return int(current_max or 0) + 1

    def _dispatch_batch_completed(
        self,
        project_id: int,
        batch_job_id: int,
        chapter_ids: tuple[int, ...],
    ) -> None:
        if self._on_batch_completed is not None:
            self._on_batch_completed(project_id, batch_job_id, chapter_ids)
            return

        if self._supervisor_service is not None:
            report_fn = getattr(self._supervisor_service, "generate_batch_mini_report", None)
            if callable(report_fn):
                try:
                    report_fn(
                        project_id=project_id,
                        batch_job_id=batch_job_id,
                        chapter_ids=chapter_ids,
                    )
                except Exception as exc:
                    logger.warning(
                        "Не вдалося сформувати міні-звіт AI-Супервізора для batch_job_id=%d: %s",
                        batch_job_id,
                        exc,
                    )
            return

        try:
            supervisor_mod = importlib.import_module("app.services.supervisor")
        except ModuleNotFoundError:
            return

        supervisor_cls = getattr(supervisor_mod, "AISupervisorService", None)
        if supervisor_cls is None:
            return
        try:
            supervisor = supervisor_cls(engine=self._engine, settings=self._settings)
            report_fn = getattr(supervisor, "generate_batch_mini_report", None)
            if callable(report_fn):
                report_fn(
                    project_id=project_id,
                    batch_job_id=batch_job_id,
                    chapter_ids=chapter_ids,
                )
        except Exception as exc:
            logger.warning(
                "Не вдалося сформувати міні-звіт AI-Супервізора для batch_job_id=%d: %s",
                batch_job_id,
                exc,
            )

    @staticmethod
    def _parse_chapter_ids_json(chapter_ids_json: str) -> tuple[int, ...]:
        try:
            raw_ids: Any = json.loads(chapter_ids_json)
        except (json.JSONDecodeError, TypeError):
            raw_ids = []
        return (
            tuple(
                int(item)
                for item in raw_ids
                if isinstance(item, int) and not isinstance(item, bool)
            )
            if isinstance(raw_ids, list)
            else ()
        )

    @classmethod
    def _to_dto(cls, job: BatchJob) -> BatchJobDTO:
        if job.id is None:
            raise BatchError("BatchJob не має первинного ключа id.")
        return BatchJobDTO(
            id=job.id,
            project_id=job.project_id,
            provider=job.provider,
            external_batch_id=job.external_batch_id,
            stage=job.stage,
            chapter_ids=cls._parse_chapter_ids_json(job.chapter_ids_json),
            status=job.status,
            created_at=job.created_at,
        )
