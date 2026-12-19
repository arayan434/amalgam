"""Фасад робочого простору Amalgam між NiceGUI-екранами та сервісами БД/конвеєра."""

from __future__ import annotations

import importlib
import json
import logging
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import Engine, case, func
from sqlalchemy import select as sa_select
from sqlalchemy.exc import IntegrityError
from sqlmodel import col, select

from app.core.config import Settings, get_settings, safe_resolve_path
from app.core.exceptions import (
    AmalgamError,
    BackupError,
    CircuitBreakerError,
    ExportError,
    GlossaryError,
    ManualEditProtectionError,
    PipelineError,
    PresetNotFoundError,
    SafetyRefusalError,
)
from app.db.models import (
    ApiUsageLog,
    BatchJob,
    Chapter,
    ChapterRevision,
    ChapterStatus,
    EventLevel,
    GlossaryStatus,
    GlossaryTerm,
    LanguagePreset,
    Project,
    RevisionStage,
    SystemEvent,
    utc_now,
)
from app.db.session import dispose_engine, get_engine, get_session, init_db
from app.services.backup import BackupInfo, BackupService
from app.services.batch_manager import AmalgamScheduler, BatchJobDTO, BatchManager
from app.services.glossary import ChronologyService, GlossaryService, PresetService
from app.services.ingestor import IngestCommitResult, IngestPreview, SmartIngestor
from app.services.llm_gateway import LLMGateway
from app.services.model_catalog import (
    AvailableModelDTO,
    ModelCatalogResultDTO,
    ModelCatalogService,
    ProviderModelStatusDTO,
    build_model_select_options,
    format_model_catalog_summary,
)
from app.services.pipeline import FootnoteItem, PipelineOrchestrator, PipelineRunResult
from app.services.scraper import WebScraper
from app.services.supervisor import (
    AISupervisorService,
    BatchMiniReport,
    SupervisorAuditReport,
    SupervisorFinding,
    SystemEventDTO,
)
from app.services.workspace_dtos import (
    AlignedParagraphRow,
    ApiKeyStatusDTO,
    BookExportSummaryDTO,
    ChapterStageFileDTO,
    ChapterSummaryDTO,
    ChapterWorkspaceDTO,
    GlossaryTermDTO,
    LogFileStatusDTO,
    PresetDTO,
    ProjectCardDTO,
    RevisionDTO,
    UsageSummaryDTO,
    _chapter_to_summary_dto,
    _glossary_to_dto,
    _parse_flags_json,
    _parse_footnotes_json,
    _preset_to_dto,
    _revision_to_dto,
)
from app.services.workspace_files import (
    get_log_file_status,
    materialize_chapter_stage_file,
    open_chapter_stage_in_system_editor,
    open_log_file_in_system_editor,
    safe_sync_chapter_stage_files,
    sync_chapter_stage_files,
)
from app.services.workspace_html import (
    _build_unicode_boundary_pattern,
    _escape_text_with_breaks,
    _find_non_overlapping_span,
    _split_non_empty_paragraphs,
    build_aligned_paragraphs,
    compute_word_diff_html,
    render_highlighted_paragraph_html,
)

logger = logging.getLogger(__name__)

_ACTIVE_BATCH_STATUSES: frozenset[str] = frozenset(
    {"submitted", "in_progress", "validating", "finalizing", "queued", "running"}
)
_UNSET: Any = object()


class WorkspaceService:
    """Єдиний фасад застосунку між NiceGUI-екранами та сервісами БД/конвеєра."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        settings: Settings | None = None,
        model_catalog: ModelCatalogService | None = None,
        on_critical_alert: Callable[[SystemEventDTO], None] | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._engine = engine or get_engine(self._settings)
        self._model_catalog = model_catalog or ModelCatalogService(settings=self._settings)
        self._glossary_service = GlossaryService(engine=self._engine, settings=self._settings)
        self._chronology_service = ChronologyService(engine=self._engine, settings=self._settings)
        self._preset_service = PresetService(engine=self._engine, settings=self._settings)
        self._ingestor = SmartIngestor(engine=self._engine, settings=self._settings)
        self._backup_service = BackupService(settings=self._settings)
        self._scraper = WebScraper(settings=self._settings)
        self._gateway = LLMGateway(engine=self._engine, settings=self._settings)
        self._supervisor = AISupervisorService(
            engine=self._engine,
            settings=self._settings,
            gateway=self._gateway,
            on_critical_alert=on_critical_alert,
        )
        self._orchestrator = PipelineOrchestrator(
            gateway=self._gateway,
            engine=self._engine,
            settings=self._settings,
            glossary_service=self._glossary_service,
            chronology_service=self._chronology_service,
            preset_service=self._preset_service,
        )
        self._gateway.set_critical_alert_callback(self._supervisor.notify_event_if_critical)
        self._orchestrator.set_critical_alert_callback(self._supervisor.notify_event_if_critical)
        self._batch_manager = BatchManager(
            engine=self._engine,
            settings=self._settings,
            gateway=self._gateway,
            supervisor_service=self._supervisor,
        )
        self._exporter: Any | None = None
        self._scheduler: AmalgamScheduler | None = None
        self._restore_lock = threading.Lock()
        self.last_bulk_skipped_manual_count: int = 0

    def set_critical_alert_callback(
        self,
        callback: Callable[[SystemEventDTO], None] | None,
    ) -> None:
        """Встановлює або знімає колбек для системних CRITICAL-сповіщень."""
        self._supervisor.set_critical_alert_callback(callback)

    def attach_scheduler(self, scheduler: AmalgamScheduler | None) -> None:
        """Прив'язує фоновий планувальник для безпечної паузи під час відновлення БД."""
        self._scheduler = scheduler

    def _build_gateway(self) -> LLMGateway:
        return self._gateway

    def _build_orchestrator(self) -> PipelineOrchestrator:
        return self._orchestrator

    def _build_supervisor(self) -> AISupervisorService:
        return self._supervisor

    def _build_batch_manager(self) -> BatchManager:
        return self._batch_manager

    def _build_exporter(self) -> Any:
        if self._exporter is None:
            exporter_mod = importlib.import_module("app.services.exporter")
            self._exporter = exporter_mod.BookExporter(
                engine=self._engine,
                settings=self._settings,
            )
        return self._exporter

    def list_project_cards(self) -> list[ProjectCardDTO]:
        """Повертає зведені картки всіх проєктів для дашборду."""
        with get_session(self._engine) as session:
            projects = list(
                session.exec(
                    select(Project).order_by(col(Project.created_at).desc(), col(Project.id).desc())
                ).all()
            )
            if not projects:
                return []

            presets_by_id = {
                int(pid): str(pname)
                for pid, pname in session.execute(
                    sa_select(col(LanguagePreset.id), col(LanguagePreset.name))
                ).all()
                if pid is not None
            }

            chapter_rows = session.execute(
                sa_select(
                    col(Chapter.project_id),
                    func.count(col(Chapter.id)),
                    func.coalesce(
                        func.sum(case((col(Chapter.status) == ChapterStatus.EDITED, 1), else_=0)),
                        0,
                    ),
                    func.coalesce(
                        func.sum(
                            case((col(Chapter.status) == ChapterStatus.TRANSLATED, 1), else_=0)
                        ),
                        0,
                    ),
                    func.coalesce(
                        func.sum(case((col(Chapter.status) == ChapterStatus.ERROR, 1), else_=0)),
                        0,
                    ),
                ).group_by(col(Chapter.project_id))
            ).all()
            chapter_stats_by_project: dict[int, tuple[int, int, int, int]] = {
                int(pid): (int(total), int(edited), int(translated), int(errors))
                for pid, total, edited, translated, errors in chapter_rows
            }

            batch_rows = session.execute(
                sa_select(col(BatchJob.project_id), func.count(col(BatchJob.id)))
                .where(func.lower(col(BatchJob.status)).in_(_ACTIVE_BATCH_STATUSES))
                .group_by(col(BatchJob.project_id))
            ).all()
            active_batches_by_project: dict[int, int] = {
                int(pid): int(cnt) for pid, cnt in batch_rows
            }

            usage_rows = session.execute(
                sa_select(
                    col(ApiUsageLog.project_id),
                    func.coalesce(func.sum(col(ApiUsageLog.cost_usd)), 0.0),
                    func.coalesce(func.sum(col(ApiUsageLog.input_tokens)), 0),
                    func.coalesce(func.sum(col(ApiUsageLog.cached_tokens)), 0),
                    func.coalesce(func.sum(col(ApiUsageLog.output_tokens)), 0),
                ).group_by(col(ApiUsageLog.project_id))
            ).all()
            usage_by_project: dict[int, tuple[float, int, int, int]] = {
                int(pid): (float(cost), int(inp), int(cached), int(out))
                for pid, cost, inp, cached, out in usage_rows
            }

            event_rows = session.execute(
                sa_select(col(SystemEvent.project_id), func.count(col(SystemEvent.id)))
                .where(col(SystemEvent.level) == EventLevel.CRITICAL)
                .where(col(SystemEvent.is_resolved).is_(False))
                .where(col(SystemEvent.project_id).is_not(None))
                .group_by(col(SystemEvent.project_id))
            ).all()
            critical_by_project: dict[int, int] = {
                int(pid): int(cnt) for pid, cnt in event_rows if pid is not None
            }

        cards: list[ProjectCardDTO] = []
        for project in projects:
            assert project.id is not None
            pid = project.id
            preset_name = (
                presets_by_id.get(project.language_preset_id, "Не вказано")
                if project.language_preset_id is not None
                else "Не вказано"
            )
            total, edited, translated, errors = chapter_stats_by_project.get(pid, (0, 0, 0, 0))
            cost_usd, inp_tok, cached_tok, out_tok = usage_by_project.get(pid, (0.0, 0, 0, 0))
            cards.append(
                self._build_project_card_dto(
                    project=project,
                    preset_name=preset_name,
                    total_chapters=total,
                    edited_chapters=edited,
                    translated_chapters=translated,
                    error_chapters=errors,
                    active_batches=active_batches_by_project.get(pid, 0),
                    total_cost_usd=cost_usd,
                    total_input_tokens=inp_tok,
                    total_cached_tokens=cached_tok,
                    total_output_tokens=out_tok,
                    unresolved_critical_events=critical_by_project.get(pid, 0),
                )
            )
        return cards

    def get_project_card(self, project_id: int) -> ProjectCardDTO:
        """Повертає зведену картку одного проєкту або кидає PipelineError."""
        with get_session(self._engine) as session:
            project = session.get(Project, project_id)
            if project is None:
                raise PipelineError(f"Проєкт id={project_id} не знайдено.")

            preset_name = "Не вказано"
            if project.language_preset_id is not None:
                fetched_name = session.exec(
                    select(col(LanguagePreset.name)).where(
                        col(LanguagePreset.id) == project.language_preset_id
                    )
                ).first()
                if fetched_name is not None:
                    preset_name = str(fetched_name)

            total, edited, translated, errors = session.exec(
                select(
                    func.count(col(Chapter.id)),
                    func.coalesce(
                        func.sum(case((col(Chapter.status) == ChapterStatus.EDITED, 1), else_=0)),
                        0,
                    ),
                    func.coalesce(
                        func.sum(
                            case((col(Chapter.status) == ChapterStatus.TRANSLATED, 1), else_=0)
                        ),
                        0,
                    ),
                    func.coalesce(
                        func.sum(case((col(Chapter.status) == ChapterStatus.ERROR, 1), else_=0)),
                        0,
                    ),
                ).where(col(Chapter.project_id) == project_id)
            ).one()

            active_batches = int(
                session.exec(
                    select(func.count(col(BatchJob.id)))
                    .where(col(BatchJob.project_id) == project_id)
                    .where(func.lower(col(BatchJob.status)).in_(_ACTIVE_BATCH_STATUSES))
                ).one()
            )

            cost_usd, inp_tok, cached_tok, out_tok = session.exec(
                select(
                    func.coalesce(func.sum(col(ApiUsageLog.cost_usd)), 0.0),
                    func.coalesce(func.sum(col(ApiUsageLog.input_tokens)), 0),
                    func.coalesce(func.sum(col(ApiUsageLog.cached_tokens)), 0),
                    func.coalesce(func.sum(col(ApiUsageLog.output_tokens)), 0),
                ).where(col(ApiUsageLog.project_id) == project_id)
            ).one()

            unresolved_critical = int(
                session.exec(
                    select(func.count(col(SystemEvent.id)))
                    .where(col(SystemEvent.project_id) == project_id)
                    .where(col(SystemEvent.level) == EventLevel.CRITICAL)
                    .where(col(SystemEvent.is_resolved).is_(False))
                ).one()
            )

        return self._build_project_card_dto(
            project=project,
            preset_name=preset_name,
            total_chapters=int(total),
            edited_chapters=int(edited),
            translated_chapters=int(translated),
            error_chapters=int(errors),
            active_batches=active_batches,
            total_cost_usd=float(cost_usd),
            total_input_tokens=int(inp_tok),
            total_cached_tokens=int(cached_tok),
            total_output_tokens=int(out_tok),
            unresolved_critical_events=unresolved_critical,
        )

    @staticmethod
    def _build_project_card_dto(
        *,
        project: Project,
        preset_name: str,
        total_chapters: int,
        edited_chapters: int,
        translated_chapters: int,
        error_chapters: int,
        active_batches: int,
        total_cost_usd: float,
        total_input_tokens: int,
        total_cached_tokens: int,
        total_output_tokens: int,
        unresolved_critical_events: int,
    ) -> ProjectCardDTO:
        assert project.id is not None
        progress = (edited_chapters / total_chapters) if total_chapters > 0 else 0.0
        return ProjectCardDTO(
            id=project.id,
            title=project.title,
            author=project.author,
            description=project.description,
            language_preset_id=project.language_preset_id,
            preset_name=preset_name,
            autopilot_mode=project.autopilot_mode,
            stage1_model=project.stage1_model,
            stage2_model=project.stage2_model,
            stage3_model=project.stage3_model,
            supervisor_model=project.supervisor_model,
            circuit_breaker_tripped=project.circuit_breaker_tripped,
            total_chapters=total_chapters,
            edited_chapters=edited_chapters,
            translated_chapters=translated_chapters,
            error_chapters=error_chapters,
            progress_ratio=progress,
            active_batches=active_batches,
            total_cost_usd=total_cost_usd,
            total_input_tokens=total_input_tokens,
            total_cached_tokens=total_cached_tokens,
            total_output_tokens=total_output_tokens,
            unresolved_critical_events=unresolved_critical_events,
        )

    def create_project(
        self,
        *,
        title: str,
        author: str = "",
        description: str = "",
        language_preset_id: int | None = None,
        autopilot_mode: bool = True,
        stage1_model: str = "",
        stage2_model: str = "",
        stage3_model: str = "",
        supervisor_model: str = "",
    ) -> ProjectCardDTO:
        """Створює новий проєкт перекладу та повертає його зведену картку."""
        cleaned_title = title.strip()
        if not cleaned_title:
            raise AmalgamError("Назва проєкту не може бути порожньою.")

        with get_session(self._engine) as session:
            if (
                language_preset_id is not None
                and session.get(LanguagePreset, language_preset_id) is None
            ):
                raise PresetNotFoundError(f"Мовний профіль з id={language_preset_id} не знайдено.")

            project = Project(
                title=cleaned_title,
                author=author.strip(),
                description=description.strip(),
                language_preset_id=language_preset_id,
                autopilot_mode=autopilot_mode,
                stage1_model=stage1_model.strip(),
                stage2_model=stage2_model.strip(),
                stage3_model=stage3_model.strip(),
                supervisor_model=supervisor_model.strip(),
            )
            session.add(project)
            session.flush()
            assert project.id is not None
            project_id = project.id

        return self.get_project_card(project_id)

    def update_project_settings(
        self,
        project_id: int,
        *,
        title: str | None | Any = _UNSET,
        author: str | None | Any = _UNSET,
        description: str | None | Any = _UNSET,
        language_preset_id: int | None | Any = _UNSET,
        autopilot_mode: bool | None | Any = _UNSET,
        stage1_model: str | None | Any = _UNSET,
        stage2_model: str | None | Any = _UNSET,
        stage3_model: str | None | Any = _UNSET,
        supervisor_model: str | None | Any = _UNSET,
    ) -> ProjectCardDTO:
        """Оновлює метадані та моделі LLM для наявного проєкту."""
        with get_session(self._engine) as session:
            project = session.get(Project, project_id)
            if project is None:
                raise PipelineError(f"Проєкт id={project_id} не знайдено.")

            if title is not _UNSET and title is not None:
                cleaned_title = str(title).strip()
                if not cleaned_title:
                    raise AmalgamError("Назва проєкту не може бути порожньою.")
                project.title = cleaned_title
            if author is not _UNSET and author is not None:
                project.author = str(author).strip()
            if description is not _UNSET and description is not None:
                project.description = str(description).strip()
            if language_preset_id is not _UNSET:
                if (
                    language_preset_id is not None
                    and session.get(LanguagePreset, language_preset_id) is None
                ):
                    raise PresetNotFoundError(
                        f"Мовний профіль з id={language_preset_id} не знайдено."
                    )
                project.language_preset_id = language_preset_id
            if autopilot_mode is not _UNSET and autopilot_mode is not None:
                project.autopilot_mode = bool(autopilot_mode)
            if stage1_model is not _UNSET and stage1_model is not None:
                project.stage1_model = str(stage1_model).strip()
            if stage2_model is not _UNSET and stage2_model is not None:
                project.stage2_model = str(stage2_model).strip()
            if stage3_model is not _UNSET and stage3_model is not None:
                project.stage3_model = str(stage3_model).strip()
            if supervisor_model is not _UNSET and supervisor_model is not None:
                project.supervisor_model = str(supervisor_model).strip()
            session.add(project)

        return self.get_project_card(project_id)

    def unlock_circuit_breaker(self, project_id: int) -> None:
        """Ручне розблокування конвеєра після спрацювання Watchdog / Circuit Breaker."""
        self._build_gateway().unlock_circuit_breaker(project_id)

    def list_chapters(self, project_id: int) -> list[ChapterSummaryDTO]:
        """Повертає список глав проєкту, впорядкований за номером глави."""
        with get_session(self._engine) as session:
            rows = session.execute(
                sa_select(
                    col(Chapter.id),
                    col(Chapter.project_id),
                    col(Chapter.chapter_number),
                    col(Chapter.title),
                    col(Chapter.status),
                    col(Chapter.is_manually_edited),
                    (
                        func.length(
                            func.trim(func.coalesce(col(Chapter.draft_text), ""), " \t\r\n")
                        )
                        > 0
                    ),
                    (
                        func.length(
                            func.trim(func.coalesce(col(Chapter.final_text), ""), " \t\r\n")
                        )
                        > 0
                    ),
                    func.length(func.coalesce(col(Chapter.raw_text), "")),
                    col(Chapter.updated_at),
                    func.length(func.coalesce(col(Chapter.draft_text), "")),
                    func.length(func.coalesce(col(Chapter.final_text), "")),
                )
                .where(col(Chapter.project_id) == project_id)
                .order_by(col(Chapter.chapter_number).asc(), col(Chapter.id).asc())
            ).all()

        return [
            ChapterSummaryDTO(
                id=int(cid),
                project_id=int(pid),
                chapter_number=int(cnum),
                title=title,
                status=ChapterStatus(status),
                is_manually_edited=bool(is_manual),
                has_draft=bool(has_draft),
                has_final=bool(has_final),
                char_count=int(char_count),
                updated_at=updated_at,
                draft_char_count=int(draft_chars),
                final_char_count=int(final_chars),
            )
            for (
                cid,
                pid,
                cnum,
                title,
                status,
                is_manual,
                has_draft,
                has_final,
                char_count,
                updated_at,
                draft_chars,
                final_chars,
            ) in rows
            if cid is not None
        ]

    def get_chapter_workspace(self, chapter_id: int) -> ChapterWorkspaceDTO:
        """Збирає повний робочий стан глави для 3-колонкової читалки та редактора."""
        with get_session(self._engine) as session:
            chapter = session.get(Chapter, chapter_id)
            if chapter is None:
                raise PipelineError(f"Главу id={chapter_id} не знайдено.")

            project = session.get(Project, chapter.project_id)
            if project is None:
                raise PipelineError(f"Проєкт id={chapter.project_id} не знайдено.")

            revisions = list(
                session.exec(
                    select(ChapterRevision)
                    .where(ChapterRevision.chapter_id == chapter_id)
                    .order_by(col(ChapterRevision.version_num).asc(), col(ChapterRevision.id).asc())
                ).all()
            )

        assert project.id is not None
        draft_text = chapter.draft_text or ""
        final_text = chapter.final_text or ""

        latest_draft_rev = next(
            (r for r in reversed(revisions) if r.stage == RevisionStage.DRAFT), None
        )
        latest_final_rev = next(
            (r for r in reversed(revisions) if r.stage == RevisionStage.FINAL), None
        )
        draft_flags = _parse_flags_json(latest_draft_rev.flags_json) if latest_draft_rev else []
        final_flags = _parse_flags_json(latest_final_rev.flags_json) if latest_final_rev else []

        aligned_rows = build_aligned_paragraphs(
            chapter.raw_text,
            draft_text,
            final_text,
            draft_flags=draft_flags,
            final_flags=final_flags,
        )

        arcs = self._chronology_service.get_arc_summaries(
            project.id, before_chapter=chapter.chapter_number
        )
        recent = self._chronology_service.get_recent_chapter_summaries(
            project.id, before_chapter=chapter.chapter_number, window_size=15
        )

        return ChapterWorkspaceDTO(
            project_id=project.id,
            project_title=project.title,
            circuit_breaker_tripped=project.circuit_breaker_tripped,
            chapter=_chapter_to_summary_dto(chapter),
            raw_text=chapter.raw_text,
            draft_text=draft_text,
            final_text=final_text,
            chapter_summary=chapter.chapter_summary or "",
            footnotes=_parse_footnotes_json(chapter.footnotes_json),
            aligned_rows=aligned_rows,
            revisions=[_revision_to_dto(r) for r in revisions],
            arc_summaries=[(a.start_chapter, a.end_chapter, a.summary_text) for a in arcs],
            recent_chronology=[
                (c.chapter_number, c.title, c.chapter_summary or "") for c in recent
            ],
            draft_flags=draft_flags,
            final_flags=final_flags,
        )

    def save_manual_edit(
        self,
        chapter_id: int,
        *,
        stage: RevisionStage,
        new_text: str,
        footnotes: Sequence[FootnoteItem] | None = None,
    ) -> RevisionDTO:
        """Зберігає ручну правку глави з фіксацією захисту та створенням нової ревізії."""
        footnotes_json: str | None = None
        if footnotes is not None:
            footnotes_json = json.dumps([fn.model_dump() for fn in footnotes], ensure_ascii=False)
        revision = self._build_orchestrator().save_manual_edit(
            chapter_id,
            stage=stage,
            new_text=new_text,
            footnotes_json=footnotes_json,
        )
        self._safe_sync_chapter_stage_files(chapter_id)
        return _revision_to_dto(revision)

    def rollback_to_revision(self, chapter_id: int, revision_id: int) -> RevisionDTO:
        """Відкочує текст глави до вибраної ревізії без видалення історії."""
        revision = self._build_orchestrator().rollback_to_revision(chapter_id, revision_id)
        self._safe_sync_chapter_stage_files(chapter_id)
        return _revision_to_dto(revision)

    def save_chapter_summary(self, chapter_id: int, summary_text: str) -> None:
        """Оновлює подієве саммарі глави вручну."""
        with get_session(self._engine) as session:
            chapter = session.get(Chapter, chapter_id)
            if chapter is None:
                raise PipelineError(f"Главу id={chapter_id} не знайдено.")
            chapter.chapter_summary = summary_text.strip()
            chapter.updated_at = utc_now()
            session.add(chapter)

    def list_glossary_terms(
        self,
        project_id: int,
        *,
        search: str = "",
        status: GlossaryStatus | None = None,
    ) -> list[GlossaryTermDTO]:
        """Повертає терміни глосарію з фільтрацією за статусом та пошуком по псевдонімах."""
        with get_session(self._engine) as session:
            stmt = select(GlossaryTerm).where(GlossaryTerm.project_id == project_id)
            if status is not None:
                stmt = stmt.where(GlossaryTerm.status == status)
            stmt = stmt.order_by(
                col(GlossaryTerm.first_chapter_num).asc(),
                col(GlossaryTerm.id).asc(),
            )
            terms = list(session.exec(stmt).all())

        dtos = [_glossary_to_dto(t) for t in terms]
        query = search.strip().lower()
        if not query:
            return dtos

        return [
            dto
            for dto in dtos
            if query in dto.original_term.lower()
            or query in dto.translated_term.lower()
            or any(query in alias.lower() for alias in dto.aliases)
        ]

    def create_glossary_term(
        self,
        project_id: int,
        *,
        original_term: str,
        translated_term: str,
        aliases: Sequence[str] = (),
        category: str = "other",
        gender_or_notes: str = "",
        status: GlossaryStatus = GlossaryStatus.CONFIRMED,
    ) -> GlossaryTermDTO:
        """Додає новий термін до глосарію проєкту."""
        cleaned_orig = original_term.strip()
        cleaned_trans = translated_term.strip()
        if not cleaned_orig:
            raise GlossaryError("Оригінальний термін не може бути порожнім.")
        if not cleaned_trans:
            raise GlossaryError("Переклад терміна не може бути порожнім.")

        cleaned_aliases: list[str] = []
        seen_lower: set[str] = set()
        for raw_alias in aliases:
            alias = raw_alias.strip()
            if alias and alias.lower() not in seen_lower:
                seen_lower.add(alias.lower())
                cleaned_aliases.append(alias)

        with get_session(self._engine) as session:
            if session.get(Project, project_id) is None:
                raise PipelineError(f"Проєкт id={project_id} не знайдено.")

            term = GlossaryTerm(
                project_id=project_id,
                original_term=cleaned_orig,
                translated_term=cleaned_trans,
                aliases_json=json.dumps(cleaned_aliases, ensure_ascii=False),
                category=category.strip() or "other",
                gender_or_notes=gender_or_notes.strip(),
                first_chapter_num=1,
                status=status,
            )
            session.add(term)
            try:
                session.flush()
            except IntegrityError as exc:
                raise GlossaryError(
                    f"Термін '{cleaned_orig}' уже існує у глосарії проєкту."
                ) from exc
            session.refresh(term)
        return _glossary_to_dto(term)

    def update_glossary_term(
        self,
        term_id: int,
        *,
        translated_term: str | None = None,
        aliases: Sequence[str] | None = None,
        category: str | None = None,
        gender_or_notes: str | None = None,
        status: GlossaryStatus | None = None,
    ) -> GlossaryTermDTO:
        """Оновлює наявний термін глосарію."""
        term = self._glossary_service.update_term(
            term_id,
            translated_term=translated_term,
            aliases=aliases,
            category=category,
            gender_or_notes=gender_or_notes,
            status=status,
        )
        return _glossary_to_dto(term)

    def confirm_glossary_term(
        self,
        term_id: int,
        *,
        translated_term: str | None = None,
    ) -> GlossaryTermDTO:
        """Затверджує термін у глосарії та опціонально уточнює його переклад."""
        term = self._glossary_service.confirm_term(term_id, translated_term=translated_term)
        return _glossary_to_dto(term)

    def bulk_confirm_terms(self, term_ids: Sequence[int]) -> int:
        """Масово затверджує вибрані терміни глосарію, повертає кількість оновлених."""
        unique_ids = list(dict.fromkeys(term_ids))
        if not unique_ids:
            return 0

        confirmed_count = 0
        chunk_size = 500
        with get_session(self._engine) as session:
            for offset in range(0, len(unique_ids), chunk_size):
                batch_ids = unique_ids[offset : offset + chunk_size]
                terms = list(
                    session.exec(
                        select(GlossaryTerm).where(col(GlossaryTerm.id).in_(batch_ids))
                    ).all()
                )
                for term in terms:
                    if term.status != GlossaryStatus.CONFIRMED:
                        term.status = GlossaryStatus.CONFIRMED
                        session.add(term)
                        confirmed_count += 1
        return confirmed_count

    def find_affected_chapters(
        self,
        project_id: int,
        term_id: int,
        *,
        previous_translation: str | None = None,
    ) -> list[ChapterSummaryDTO]:
        """Повертає перекладені глави, де зустрічається змінений термін або попередній варіант."""
        chapters = self._glossary_service.find_affected_chapters(
            project_id, term_id, previous_translation=previous_translation
        )
        return [_chapter_to_summary_dto(c) for c in chapters]

    def export_glossary_json(self, project_id: int) -> str:
        """Експортує глосарій проєкту в JSON."""
        return self._glossary_service.export_json(project_id)

    def import_glossary_json(self, project_id: int, payload: str) -> int:
        """Імпортує терміни глосарію з JSON-рядка."""
        return self._glossary_service.import_json(project_id, payload)

    def list_presets(self) -> list[PresetDTO]:
        """Повертає всі доступні мовні профілі як DTO."""
        return [_preset_to_dto(p) for p in self._preset_service.list_presets()]

    def save_custom_preset(
        self,
        *,
        code: str,
        name: str,
        source_lang: str,
        target_lang: str,
        stage1_prompt: str,
        stage2_prompt: str,
        stage3_prompt: str,
        transliteration_rules: str = "",
    ) -> PresetDTO:
        """Створює або оновлює користувацький мовний профіль."""
        preset = self._preset_service.save_custom_preset(
            code=code,
            name=name,
            source_lang=source_lang,
            target_lang=target_lang,
            stage1_prompt=stage1_prompt,
            stage2_prompt=stage2_prompt,
            stage3_prompt=stage3_prompt,
            transliteration_rules=transliteration_rules,
        )
        return _preset_to_dto(preset)

    def get_api_key_statuses(self) -> list[ApiKeyStatusDTO]:
        """Повертає безпечний перелік налаштованих провайдерів без самих ключів."""
        secret_specs = (
            ("Google Gemini", "GEMINI_API_KEY", self._settings.gemini_api_key),
            ("Anthropic Claude", "ANTHROPIC_API_KEY", self._settings.anthropic_api_key),
            ("OpenAI", "OPENAI_API_KEY", self._settings.openai_api_key),
            ("OpenRouter", "OPENROUTER_API_KEY", self._settings.openrouter_api_key),
            ("NVIDIA NIM", "NVIDIA_NIM_API_KEY", self._settings.nvidia_nim_api_key),
        )
        return [
            ApiKeyStatusDTO(
                provider=provider,
                env_var=env_var,
                is_configured=bool(secret is not None and secret.get_secret_value().strip()),
            )
            for provider, env_var, secret in secret_specs
        ]

    def get_usage_summary(self, project_id: int | None = None) -> UsageSummaryDTO:
        """Агрегує витрати токенів, cache hit ratio та вартість у розрізі етапів."""
        with get_session(self._engine) as session:
            stmt = sa_select(
                col(ApiUsageLog.stage),
                func.coalesce(func.sum(col(ApiUsageLog.input_tokens)), 0),
                func.coalesce(func.sum(col(ApiUsageLog.cached_tokens)), 0),
                func.coalesce(func.sum(col(ApiUsageLog.output_tokens)), 0),
                func.coalesce(func.sum(col(ApiUsageLog.cost_usd)), 0.0),
                func.count(col(ApiUsageLog.id)),
            )
            if project_id is not None:
                stmt = stmt.where(col(ApiUsageLog.project_id) == project_id)
            stmt = stmt.group_by(col(ApiUsageLog.stage))
            rows = list(session.execute(stmt).all())

        total_input = 0
        total_cached = 0
        total_output = 0
        total_cost = 0.0
        by_stage: dict[str, dict[str, float | int]] = {}

        for stage, inp_tok, cached_tok, out_tok, cost_usd, calls in rows:
            inp_i = int(inp_tok)
            cached_i = int(cached_tok)
            out_i = int(out_tok)
            cost_f = float(cost_usd)
            calls_i = int(calls)

            total_input += inp_i
            total_cached += cached_i
            total_output += out_i
            total_cost += cost_f

            by_stage[str(stage)] = {
                "input_tokens": inp_i,
                "cached_tokens": cached_i,
                "output_tokens": out_i,
                "cost_usd": cost_f,
                "calls": calls_i,
            }

        cache_hit_ratio = (total_cached / total_input) if total_input > 0 else 0.0
        return UsageSummaryDTO(
            total_input_tokens=total_input,
            total_cached_tokens=total_cached,
            total_output_tokens=total_output,
            total_cost_usd=total_cost,
            cache_hit_ratio=cache_hit_ratio,
            by_stage=by_stage,
        )

    def preview_import_file(
        self,
        file_path: Path,
        *,
        custom_pattern: str | None = None,
    ) -> IngestPreview:
        """Парсить книгу (.txt, .md, .fb2, .epub) для попереднього перегляду в UI."""
        return self._ingestor.parse(file_path, custom_pattern=custom_pattern)

    def commit_import_preview(
        self,
        project_id: int,
        preview: IngestPreview,
    ) -> IngestCommitResult:
        """Фіксує імпортовані глави та медіа у БД для вибраного проєкту."""
        with get_session(self._engine) as session:
            if session.get(Project, project_id) is None:
                raise PipelineError(f"Проєкт id={project_id} не знайдено.")
        return self._ingestor.commit_preview(project_id, preview)

    def export_project_book(
        self,
        project_id: int,
        *,
        fmt: str,
        output_dir: Path | None = None,
        filename: str | None = None,
    ) -> BookExportSummaryDTO:
        """Експортує перекладену книгу через динамічно підвантажений BookExporter."""
        exporter_mod = importlib.import_module("app.services.exporter")
        export_format_cls = exporter_mod.ExportFormat

        try:
            parsed_fmt = export_format_cls(fmt.strip().lower())
        except ValueError as exc:
            raise ExportError(f"Непідтримуваний формат експорту: '{fmt}'.") from exc

        exporter = self._build_exporter()
        result = exporter.export_book(
            project_id,
            fmt=parsed_fmt,
            output_dir=output_dir,
            filename=filename,
        )
        return BookExportSummaryDTO(
            file_path=result.file_path,
            format_code=str(result.format),
            chapter_count=int(result.chapter_count),
            image_count=int(result.image_count),
            footnote_count=int(result.footnote_count),
        )

    def request_targeted_reedit(
        self,
        chapter_id: int,
        *,
        directive: str,
        term_old: str = "",
        term_new: str = "",
        force_overwrite: bool = False,
    ) -> str:
        """Запускає точкову перередактуру глави з урахуванням директиви та повертає текст."""
        result = self._build_orchestrator().targeted_reedit_chapter(
            chapter_id,
            directive=directive,
            term_old=term_old,
            term_new=term_new,
            force_overwrite=force_overwrite,
        )
        self._safe_sync_chapter_stage_files(chapter_id)
        return result.edited_text

    def list_system_events(
        self,
        project_id: int | None = None,
        *,
        level: EventLevel | None = None,
        unresolved_only: bool = False,
        limit: int = 100,
    ) -> list[SystemEventDTO]:
        """Повертає системні події для Центру уваги (Супервізора)."""
        return self._build_supervisor().list_events(
            project_id,
            level=level,
            unresolved_only=unresolved_only,
            limit=limit,
        )

    def get_unresolved_critical_events(
        self,
        project_id: int | None = None,
    ) -> list[SystemEventDTO]:
        """Повертає невирішені CRITICAL-сповіщення для банерів та трею."""
        return self._build_supervisor().get_unresolved_critical_events(project_id)

    def get_unresolved_alert_counts(self) -> tuple[int, int]:
        """Повертає (кількість_попереджень, кількість_помилок) серед невирішених подій."""
        with get_session(self._engine) as session:
            rows = session.execute(
                sa_select(
                    col(SystemEvent.level),
                    func.count(col(SystemEvent.id)),
                )
                .where(col(SystemEvent.is_resolved).is_(False))
                .where(col(SystemEvent.level).in_((EventLevel.WARNING, EventLevel.CRITICAL)))
                .group_by(col(SystemEvent.level))
            ).all()
        counts = {level: int(total) for level, total in rows}
        return (
            counts.get(EventLevel.WARNING, 0),
            counts.get(EventLevel.CRITICAL, 0),
        )

    def resolve_system_event(self, event_id: int) -> SystemEventDTO:
        """Позначає системну подію як вирішену."""
        return self._build_supervisor().resolve_event(event_id)

    def run_deep_audit(
        self,
        project_id: int,
        *,
        use_llm: bool = True,
    ) -> SupervisorAuditReport:
        """Виконує глибокий аудит проєкту (через LLM або детерміновано)."""
        return self._build_supervisor().run_deep_audit(project_id, use_llm=use_llm)

    def generate_batch_mini_report(
        self,
        project_id: int,
        *,
        batch_job_id: int | None = None,
        chapter_ids: Sequence[int] = (),
    ) -> BatchMiniReport:
        """Формує короткий дайджест пакетної обробки."""
        return self._build_supervisor().generate_batch_mini_report(
            project_id,
            batch_job_id=batch_job_id,
            chapter_ids=chapter_ids,
        )

    def create_backup(self, label: str = "") -> BackupInfo:
        """Створює гарячу резервну копію БД SQLite у WAL-режимі."""
        return self._backup_service.create_backup(label=label)

    def export_database_copy(
        self,
        target_dir: Path | None = None,
        *,
        filename: str | None = None,
    ) -> BackupInfo:
        """Експортує узгоджену копію активної WAL БД у вибрану директорію."""
        resolved_dir = (
            target_dir
            if target_dir is not None
            else safe_resolve_path(self._settings.resolved_data_dir, "exports")
        )
        return self._backup_service.export_database_copy(resolved_dir, filename=filename)

    def list_backups(self) -> list[BackupInfo]:
        """Повертає список наявних резервних копій БД."""
        return self._backup_service.list_backups()

    def restore_backup(self, filename: str) -> Path:
        """Безпечно відновлює БД із резервної копії з паузою планувальника та міграцією."""
        with self._restore_lock:
            scheduler = self._scheduler
            was_active = bool(
                scheduler is not None and scheduler.is_running and not scheduler.is_paused
            )
            paused_by_us = False

            def _before_restore() -> None:
                nonlocal paused_by_us
                if was_active and scheduler is not None:
                    drained = scheduler.pause_and_wait(timeout_seconds=10.0)
                    paused_by_us = True
                    if not drained:
                        scheduler.resume()
                        paused_by_us = False
                        raise BackupError(
                            "Не вдалося дочекатися завершення активних фонових завдань "
                            "перед відновленням БД."
                        )
                try:
                    dispose_engine(self._engine)
                except Exception:
                    if paused_by_us and scheduler is not None:
                        scheduler.resume()
                        paused_by_us = False
                    raise

            def _after_restore() -> None:
                try:
                    init_db(engine=self._engine, settings=self._settings)
                finally:
                    if paused_by_us and scheduler is not None:
                        scheduler.resume()

            return self._backup_service.restore_backup(
                filename,
                before_restore=_before_restore,
                after_restore=_after_restore,
            )

    def run_chapter_pipeline(
        self,
        chapter_id: int,
        *,
        mode: Literal["full", "stage1", "stage2", "stage3"] = "full",
        force_overwrite: bool = False,
    ) -> PipelineRunResult:
        """Запускає повний конвеєр або окремий етап перекладу/редактури для глави."""
        orchestrator = self._build_orchestrator()
        if mode == "full":
            result = orchestrator.run_chapter(chapter_id, force_overwrite=force_overwrite)
            self._safe_sync_chapter_stage_files(chapter_id)
            return result
        if mode == "stage1":
            s1_result = orchestrator.run_stage1(chapter_id, force_overwrite=force_overwrite)
            self._safe_sync_chapter_stage_files(chapter_id)
            return PipelineRunResult(
                chapter_id=chapter_id,
                final_status=ChapterStatus.EXTRACTED,
                paused_for_review=False,
                flags=list(s1_result.flags),
            )
        if mode == "stage2":
            s2_result = orchestrator.run_stage2(chapter_id, force_overwrite=force_overwrite)
            self._safe_sync_chapter_stage_files(chapter_id)
            return PipelineRunResult(
                chapter_id=chapter_id,
                final_status=ChapterStatus.TRANSLATED,
                paused_for_review=False,
                flags=list(s2_result.flags),
            )
        if mode == "stage3":
            s3_result = orchestrator.run_stage3(chapter_id, force_overwrite=force_overwrite)
            self._safe_sync_chapter_stage_files(chapter_id)
            return PipelineRunResult(
                chapter_id=chapter_id,
                final_status=ChapterStatus.EDITED,
                paused_for_review=False,
                flags=list(s3_result.flags),
            )
        raise PipelineError(f"Невідомий режим запуску конвеєра: '{mode}'.")

    def materialize_chapter_stage_file(
        self,
        chapter_id: int,
        stage: Literal["raw", "draft", "final"],
    ) -> ChapterStageFileDTO:
        """Матеріалізує текст етапу глави у .txt-файл під data/chapters/ і повертає DTO."""
        return materialize_chapter_stage_file(self._engine, self._settings, chapter_id, stage)

    def sync_chapter_stage_files(self, chapter_id: int) -> dict[str, Path]:
        """Оновлює .txt-файли для всіх непорожніх етапів глави на диску."""
        return sync_chapter_stage_files(self._engine, self._settings, chapter_id)

    def _safe_sync_chapter_stage_files(self, chapter_id: int) -> None:
        safe_sync_chapter_stage_files(self._engine, self._settings, chapter_id)

    def open_chapter_stage_in_system_editor(self, file_path: Path | str) -> Path:
        """Безпечно відкриває збережений файл етапу глави у системному редакторі ОС."""
        return open_chapter_stage_in_system_editor(self._settings, file_path)

    def get_log_file_status(self, *, max_lines: int = 120) -> LogFileStatusDTO:
        """Повертає метадані централізованого файлу логів і його останні рядки."""
        return get_log_file_status(self._settings, max_lines=max_lines)

    def open_log_file_in_system_editor(self) -> Path:
        """Відкриває централізований файл логів у системному текстовому редакторі ОС."""
        return open_log_file_in_system_editor(self._settings)

    def run_chapters_pipeline(
        self,
        project_id: int,
        chapter_ids: Sequence[int],
        *,
        mode: Literal["full", "stage1", "stage2", "stage3"] = "full",
        force_overwrite: bool = False,
    ) -> list[PipelineRunResult]:
        """Послідовно запускає конвеєр для вибраних глав, пропускаючи ручні без прапорця."""
        self.last_bulk_skipped_manual_count = 0
        if mode not in ("full", "stage1", "stage2", "stage3"):
            raise PipelineError(f"Невідомий режим запуску конвеєра: '{mode}'.")

        ordered_ids = list(dict.fromkeys(chapter_ids))
        manual_by_chapter: dict[int, bool] = {}
        with get_session(self._engine) as session:
            if session.get(Project, project_id) is None:
                raise PipelineError(f"Проєкт id={project_id} не знайдено.")

            if ordered_ids:
                project_by_chapter: dict[int, int] = {}
                chunk_size = 500
                for offset in range(0, len(ordered_ids), chunk_size):
                    batch_ids = ordered_ids[offset : offset + chunk_size]
                    rows = session.exec(
                        select(
                            col(Chapter.id),
                            col(Chapter.project_id),
                            col(Chapter.is_manually_edited),
                        ).where(col(Chapter.id).in_(batch_ids))
                    ).all()
                    for cid, pid, is_manual in rows:
                        if cid is not None:
                            cid_i = int(cid)
                            project_by_chapter[cid_i] = int(pid)
                            manual_by_chapter[cid_i] = bool(is_manual)

                missing_ids = [cid for cid in ordered_ids if cid not in project_by_chapter]
                if missing_ids:
                    raise PipelineError(f"Глави не знайдено: {missing_ids}.")
                foreign_ids = [
                    cid for cid in ordered_ids if project_by_chapter[cid] != project_id
                ]
                if foreign_ids:
                    raise PipelineError(
                        f"Глави {foreign_ids} не належать проєкту id={project_id}."
                    )

        if not ordered_ids:
            return []

        results: list[PipelineRunResult] = []
        for chapter_id in ordered_ids:
            if not force_overwrite and manual_by_chapter.get(chapter_id, False):
                logger.info(
                    "Масовий запуск: пропущено главу id=%d (захист ручного редагування).",
                    chapter_id,
                )
                self.last_bulk_skipped_manual_count += 1
                continue
            try:
                results.append(
                    self.run_chapter_pipeline(
                        chapter_id,
                        mode=mode,
                        force_overwrite=force_overwrite,
                    )
                )
            except ManualEditProtectionError:
                if force_overwrite:
                    raise
                logger.info(
                    "Масовий запуск: пропущено главу id=%d (ManualEditProtectionError).",
                    chapter_id,
                )
                self.last_bulk_skipped_manual_count += 1
            except (CircuitBreakerError, SafetyRefusalError):
                raise
        return results

    def submit_batch_job(
        self,
        project_id: int,
        *,
        provider: str,
        stage: Literal["stage1", "stage2", "stage3"],
        chapter_ids: Sequence[int],
    ) -> BatchJobDTO:
        """Надсилає пакетне завдання перекладу/редактури через спільний BatchManager."""
        return self._build_batch_manager().submit_batch(
            project_id,
            provider=provider,
            stage=stage,
            chapter_ids=chapter_ids,
        )

    def list_batch_jobs(self, project_id: int | None = None) -> list[BatchJobDTO]:
        """Повертає список фонових Batch-завдань."""
        return self._build_batch_manager().list_batch_jobs(project_id)

    def poll_active_batches(self) -> list[BatchJobDTO]:
        """Опитує активні Batch-завдання та застосовує готові результати."""
        return self._build_batch_manager().poll_active_batches()

    def cancel_batch_job(self, batch_job_id: int) -> BatchJobDTO:
        """Скасовує активне Batch-завдання."""
        return self._build_batch_manager().cancel_batch(batch_job_id)

    def preview_scrape_urls(
        self,
        urls: Sequence[str],
        *,
        content_selector: str,
        title_selector: str | None = None,
        book_title: str = "Веб-імпорт",
    ) -> IngestPreview:
        """Завантажує веб-сторінки за CSS-селектором та формує прев'ю глав."""
        return self._scraper.scrape_urls(
            urls,
            content_selector=content_selector,
            title_selector=title_selector,
            book_title=book_title,
        )

    def list_available_models(self, *, force_refresh: bool = False) -> ModelCatalogResultDTO:
        """Повертає каталог доступних моделей LLM із підключених API провайдерів."""
        return self._model_catalog.list_available_models(force_refresh=force_refresh)


__all__ = [
    "AlignedParagraphRow",
    "ApiKeyStatusDTO",
    "AvailableModelDTO",
    "BackupInfo",
    "BatchJobDTO",
    "BatchMiniReport",
    "BookExportSummaryDTO",
    "ChapterStageFileDTO",
    "ChapterSummaryDTO",
    "ChapterWorkspaceDTO",
    "GlossaryTermDTO",
    "LogFileStatusDTO",
    "ModelCatalogResultDTO",
    "PipelineRunResult",
    "PresetDTO",
    "ProjectCardDTO",
    "ProviderModelStatusDTO",
    "RevisionDTO",
    "SupervisorAuditReport",
    "SupervisorFinding",
    "SystemEventDTO",
    "UsageSummaryDTO",
    "WorkspaceService",
    "_build_unicode_boundary_pattern",
    "_escape_text_with_breaks",
    "_find_non_overlapping_span",
    "_split_non_empty_paragraphs",
    "build_aligned_paragraphs",
    "build_model_select_options",
    "compute_word_diff_html",
    "format_model_catalog_summary",
    "render_highlighted_paragraph_html",
]
