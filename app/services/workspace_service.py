"""Фасад робочого простору Amalgam, DTO та XSS-безпечне форматування тексту для UI."""

from __future__ import annotations

import difflib
import html
import importlib
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sqlalchemy import Engine
from sqlalchemy.exc import IntegrityError
from sqlmodel import col, select

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AmalgamError,
    ExportError,
    GlossaryError,
    PipelineError,
    PresetNotFoundError,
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
    RevisionReason,
    RevisionStage,
    SystemEvent,
    utc_now,
)
from app.db.session import get_engine, get_session
from app.services.backup import BackupInfo, BackupService
from app.services.batch_manager import BatchJobDTO, BatchManager
from app.services.glossary import (
    ChronologyService,
    GlossaryService,
    PresetService,
    parse_aliases_json,
)
from app.services.ingestor import IngestCommitResult, IngestPreview, SmartIngestor
from app.services.llm_gateway import LLMGateway
from app.services.pipeline import FlagItem, FootnoteItem, PipelineOrchestrator
from app.services.scraper import WebScraper
from app.services.supervisor import (
    AISupervisorService,
    BatchMiniReport,
    SupervisorAuditReport,
    SupervisorFinding,
    SystemEventDTO,
)

logger = logging.getLogger(__name__)

_ACTIVE_BATCH_STATUSES: frozenset[str] = frozenset(
    {"submitted", "in_progress", "validating", "finalizing", "queued", "running"}
)
_TOKEN_RE: re.Pattern[str] = re.compile(r"\S+|\s+")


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


def _escape_text_with_breaks(text: str) -> str:
    """Екранує HTML-символи та перетворює переноси рядків на <br/>."""
    return html.escape(text, quote=True).replace("\n", "<br/>")


def _flag_meta(level: str) -> tuple[str, str, str]:
    """Повертає нормалізовані (level, label_uk, short_tag) для тегу сумніву."""
    if level == "critical":
        return ("critical", "Критичне зауваження", "!")
    return ("warning", "Сумнів перекладу", "?")


def render_highlighted_paragraph_html(text: str, flags: Sequence[FlagItem]) -> str:
    """Рендерить XSS-безпечний HTML абзацу з inline-підсвічуванням сумнівів."""
    if not flags:
        return _escape_text_with_breaks(text)

    lowered_text = text.lower()
    matched_spans: list[tuple[int, int, FlagItem]] = []
    unmatched_flags: list[FlagItem] = []

    for flag in flags:
        quote = flag.quote.strip()
        if not quote or not text:
            unmatched_flags.append(flag)
            continue

        start = _find_non_overlapping_span(lowered_text, quote.lower(), matched_spans)
        if start is None:
            unmatched_flags.append(flag)
            continue

        matched_spans.append((start, start + len(quote), flag))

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


def _find_non_overlapping_span(
    lowered_text: str,
    lowered_quote: str,
    claimed: Sequence[tuple[int, int, FlagItem]],
) -> int | None:
    """Шукає перше входження цитати, що не перетинається з уже підсвіченими фрагментами."""
    search_from = 0
    quote_len = len(lowered_quote)
    while search_from <= len(lowered_text) - quote_len:
        idx = lowered_text.find(lowered_quote, search_from)
        if idx == -1:
            return None
        end = idx + quote_len
        overlaps = any(not (end <= s or idx >= e) for s, e, _ in claimed)
        if not overlaps:
            return idx
        search_from = idx + 1
    return None


def compute_word_diff_html(old_text: str, new_text: str) -> tuple[str, str]:
    """Обчислює пословний XSS-безпечний HTML-diff двох версій тексту."""
    old_tokens = _TOKEN_RE.findall(old_text)
    new_tokens = _TOKEN_RE.findall(new_text)
    matcher = difflib.SequenceMatcher(None, old_tokens, new_tokens)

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
    return [para.strip() for para in text.split("\n\n") if para.strip()]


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


def _parse_footnotes_json(raw_json: str) -> list[FootnoteItem]:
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
    )


def _revision_to_dto(rev: ChapterRevision) -> RevisionDTO:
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


class WorkspaceService:
    """Єдиний фасад застосунку між NiceGUI-екранами та сервісами БД/конвеєра."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._engine = engine or get_engine(self._settings)
        self._glossary_service = GlossaryService(engine=self._engine, settings=self._settings)
        self._chronology_service = ChronologyService(engine=self._engine, settings=self._settings)
        self._preset_service = PresetService(engine=self._engine, settings=self._settings)
        self._ingestor = SmartIngestor(engine=self._engine, settings=self._settings)
        self._backup_service = BackupService(settings=self._settings)
        self._scraper = WebScraper(settings=self._settings)

    def _build_orchestrator(self) -> PipelineOrchestrator:
        gateway = LLMGateway(engine=self._engine, settings=self._settings)
        return PipelineOrchestrator(
            gateway=gateway,
            engine=self._engine,
            settings=self._settings,
            glossary_service=self._glossary_service,
            chronology_service=self._chronology_service,
            preset_service=self._preset_service,
        )

    def _build_supervisor(self) -> AISupervisorService:
        gateway = LLMGateway(engine=self._engine, settings=self._settings)
        return AISupervisorService(
            engine=self._engine,
            settings=self._settings,
            gateway=gateway,
        )

    def _build_batch_manager(self) -> BatchManager:
        return BatchManager(engine=self._engine, settings=self._settings)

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
                p.id: p.name
                for p in session.exec(select(LanguagePreset)).all()
                if p.id is not None
            }
            chapters = list(session.exec(select(Chapter)).all())
            batches = list(session.exec(select(BatchJob)).all())
            usage_logs = list(session.exec(select(ApiUsageLog)).all())
            critical_events = list(
                session.exec(
                    select(SystemEvent)
                    .where(SystemEvent.level == EventLevel.CRITICAL)
                    .where(col(SystemEvent.is_resolved).is_(False))
                ).all()
            )

        return [
            self._assemble_project_card(
                project=project,
                preset_name=(
                    presets_by_id.get(project.language_preset_id, "Не вказано")
                    if project.language_preset_id is not None
                    else "Не вказано"
                ),
                chapters=[c for c in chapters if c.project_id == project.id],
                batches=[b for b in batches if b.project_id == project.id],
                usage_logs=[u for u in usage_logs if u.project_id == project.id],
                critical_events=[e for e in critical_events if e.project_id == project.id],
            )
            for project in projects
        ]

    def get_project_card(self, project_id: int) -> ProjectCardDTO:
        """Повертає зведену картку одного проєкту або кидає PipelineError."""
        with get_session(self._engine) as session:
            project = session.get(Project, project_id)
            if project is None:
                raise PipelineError(f"Проєкт id={project_id} не знайдено.")

            preset_name = "Не вказано"
            if project.language_preset_id is not None:
                preset = session.get(LanguagePreset, project.language_preset_id)
                if preset is not None:
                    preset_name = preset.name

            chapters = list(
                session.exec(select(Chapter).where(Chapter.project_id == project_id)).all()
            )
            batches = list(
                session.exec(select(BatchJob).where(BatchJob.project_id == project_id)).all()
            )
            usage_logs = list(
                session.exec(select(ApiUsageLog).where(ApiUsageLog.project_id == project_id)).all()
            )
            critical_events = list(
                session.exec(
                    select(SystemEvent)
                    .where(SystemEvent.project_id == project_id)
                    .where(SystemEvent.level == EventLevel.CRITICAL)
                    .where(col(SystemEvent.is_resolved).is_(False))
                ).all()
            )

        return self._assemble_project_card(
            project=project,
            preset_name=preset_name,
            chapters=chapters,
            batches=batches,
            usage_logs=usage_logs,
            critical_events=critical_events,
        )

    @staticmethod
    def _assemble_project_card(
        *,
        project: Project,
        preset_name: str,
        chapters: Sequence[Chapter],
        batches: Sequence[BatchJob],
        usage_logs: Sequence[ApiUsageLog],
        critical_events: Sequence[SystemEvent],
    ) -> ProjectCardDTO:
        assert project.id is not None
        total = len(chapters)
        edited = sum(1 for c in chapters if c.status == ChapterStatus.EDITED)
        translated = sum(1 for c in chapters if c.status == ChapterStatus.TRANSLATED)
        errors = sum(1 for c in chapters if c.status == ChapterStatus.ERROR)
        progress = (edited / total) if total > 0 else 0.0
        active_batches = sum(1 for b in batches if b.status.lower() in _ACTIVE_BATCH_STATUSES)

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
            total_chapters=total,
            edited_chapters=edited,
            translated_chapters=translated,
            error_chapters=errors,
            progress_ratio=progress,
            active_batches=active_batches,
            total_cost_usd=sum(u.cost_usd for u in usage_logs),
            total_input_tokens=sum(u.input_tokens for u in usage_logs),
            total_cached_tokens=sum(u.cached_tokens for u in usage_logs),
            total_output_tokens=sum(u.output_tokens for u in usage_logs),
            unresolved_critical_events=len(critical_events),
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
        title: str | None = None,
        author: str | None = None,
        description: str | None = None,
        language_preset_id: int | None = None,
        autopilot_mode: bool | None = None,
        stage1_model: str | None = None,
        stage2_model: str | None = None,
        stage3_model: str | None = None,
        supervisor_model: str | None = None,
    ) -> ProjectCardDTO:
        """Оновлює метадані та моделі LLM для наявного проєкту."""
        with get_session(self._engine) as session:
            project = session.get(Project, project_id)
            if project is None:
                raise PipelineError(f"Проєкт id={project_id} не знайдено.")

            if title is not None:
                cleaned_title = title.strip()
                if not cleaned_title:
                    raise AmalgamError("Назва проєкту не може бути порожньою.")
                project.title = cleaned_title
            if author is not None:
                project.author = author.strip()
            if description is not None:
                project.description = description.strip()
            if language_preset_id is not None:
                if session.get(LanguagePreset, language_preset_id) is None:
                    raise PresetNotFoundError(
                        f"Мовний профіль з id={language_preset_id} не знайдено."
                    )
                project.language_preset_id = language_preset_id
            if autopilot_mode is not None:
                project.autopilot_mode = autopilot_mode
            if stage1_model is not None:
                project.stage1_model = stage1_model.strip()
            if stage2_model is not None:
                project.stage2_model = stage2_model.strip()
            if stage3_model is not None:
                project.stage3_model = stage3_model.strip()
            if supervisor_model is not None:
                project.supervisor_model = supervisor_model.strip()
            session.add(project)

        return self.get_project_card(project_id)

    def unlock_circuit_breaker(self, project_id: int) -> None:
        """Ручне розблокування конвеєра після спрацювання Watchdog / Circuit Breaker."""
        with get_session(self._engine) as session:
            project = session.get(Project, project_id)
            if project is None:
                raise PipelineError(f"Проєкт id={project_id} не знайдено.")

            project.circuit_breaker_tripped = False
            session.add(project)

            events = list(
                session.exec(
                    select(SystemEvent)
                    .where(SystemEvent.project_id == project_id)
                    .where(SystemEvent.category == "circuit_breaker")
                    .where(col(SystemEvent.is_resolved).is_(False))
                ).all()
            )
            for evt in events:
                evt.is_resolved = True
                session.add(evt)

    def list_chapters(self, project_id: int) -> list[ChapterSummaryDTO]:
        """Повертає список глав проєкту, впорядкований за номером глави."""
        with get_session(self._engine) as session:
            chapters = list(
                session.exec(
                    select(Chapter)
                    .where(Chapter.project_id == project_id)
                    .order_by(col(Chapter.chapter_number).asc(), col(Chapter.id).asc())
                ).all()
            )
        return [_chapter_to_summary_dto(c) for c in chapters]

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
        return _revision_to_dto(revision)

    def rollback_to_revision(self, chapter_id: int, revision_id: int) -> RevisionDTO:
        """Відкочує текст глави до вибраної ревізії без видалення історії."""
        revision = self._build_orchestrator().rollback_to_revision(chapter_id, revision_id)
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
        with get_session(self._engine) as session:
            terms = list(
                session.exec(
                    select(GlossaryTerm).where(col(GlossaryTerm.id).in_(unique_ids))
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
        )
        statuses = [
            ApiKeyStatusDTO(
                provider=provider,
                env_var=env_var,
                is_configured=bool(secret is not None and secret.get_secret_value().strip()),
            )
            for provider, env_var, secret in secret_specs
        ]
        statuses.append(
            ApiKeyStatusDTO(
                provider="Ollama (локальний)",
                env_var="OLLAMA_BASE_URL",
                is_configured=bool(self._settings.ollama_base_url.strip()),
            )
        )
        return statuses

    def get_usage_summary(self, project_id: int | None = None) -> UsageSummaryDTO:
        """Агрегує витрати токенів, cache hit ratio та вартість у розрізі етапів."""
        with get_session(self._engine) as session:
            stmt = select(ApiUsageLog)
            if project_id is not None:
                stmt = stmt.where(ApiUsageLog.project_id == project_id)
            logs = list(session.exec(stmt).all())

        total_input = 0
        total_cached = 0
        total_output = 0
        total_cost = 0.0
        by_stage: dict[str, dict[str, float | int]] = {}

        for log in logs:
            total_input += log.input_tokens
            total_cached += log.cached_tokens
            total_output += log.output_tokens
            total_cost += log.cost_usd

            bucket = by_stage.setdefault(
                log.stage,
                {
                    "input_tokens": 0,
                    "cached_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": 0.0,
                    "calls": 0,
                },
            )
            bucket["input_tokens"] = int(bucket["input_tokens"]) + log.input_tokens
            bucket["cached_tokens"] = int(bucket["cached_tokens"]) + log.cached_tokens
            bucket["output_tokens"] = int(bucket["output_tokens"]) + log.output_tokens
            bucket["cost_usd"] = float(bucket["cost_usd"]) + log.cost_usd
            bucket["calls"] = int(bucket["calls"]) + 1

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
        book_exporter_cls = exporter_mod.BookExporter

        try:
            parsed_fmt = export_format_cls(fmt.strip().lower())
        except ValueError as exc:
            raise ExportError(f"Непідтримуваний формат експорту: '{fmt}'.") from exc

        exporter = book_exporter_cls(engine=self._engine, settings=self._settings)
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

    def list_backups(self) -> list[BackupInfo]:
        """Повертає список наявних резервних копій БД."""
        return self._backup_service.list_backups()

    def restore_backup(self, filename: str) -> Path:
        """Відновлює БД із зазначеної резервної копії."""
        return self._backup_service.restore_backup(filename)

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


__all__ = [
    "AlignedParagraphRow",
    "ApiKeyStatusDTO",
    "BackupInfo",
    "BatchJobDTO",
    "BatchMiniReport",
    "BookExportSummaryDTO",
    "ChapterSummaryDTO",
    "ChapterWorkspaceDTO",
    "GlossaryTermDTO",
    "PresetDTO",
    "ProjectCardDTO",
    "RevisionDTO",
    "SupervisorAuditReport",
    "SupervisorFinding",
    "SystemEventDTO",
    "UsageSummaryDTO",
    "WorkspaceService",
    "build_aligned_paragraphs",
    "compute_word_diff_html",
    "render_highlighted_paragraph_html",
]
