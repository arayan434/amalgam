"""ORM-моделі бази даних SQLite (10 таблиць SQLModel згідно з ТЗ v3.0)."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from sqlalchemy import Index, UniqueConstraint
from sqlmodel import Field, SQLModel


def utc_now() -> datetime:
    """Повертає поточний час в UTC."""
    return datetime.now(UTC)


class ChapterStatus(StrEnum):
    """Статуси проходження глави по триетапному конвеєру."""

    NEW = "new"
    EXTRACTED = "extracted"
    TRANSLATED = "translated"
    EDITED = "edited"
    ERROR = "error"


class RevisionStage(StrEnum):
    """Етап тексту, збережений у ревізії глави."""

    DRAFT = "draft"
    FINAL = "final"


class RevisionReason(StrEnum):
    """Причина створення нової ревізії глави."""

    INITIAL = "initial"
    MODEL_CHANGE = "model_change"
    TARGETED_REEDIT = "targeted_reedit"
    MANUAL_EDIT = "manual_edit"


class GlossaryStatus(StrEnum):
    """Статус підтвердження терміна у глосарії."""

    CONFIRMED = "confirmed"
    PENDING_REVIEW = "pending_review"


class EventLevel(StrEnum):
    """Рівень критичності системної події для AI-Супервізора."""

    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class LanguagePreset(SQLModel, table=True):
    """1. Мовний профіль (промпти Етапів 1–3 та правила транслітерації)."""

    __tablename__ = "language_presets"

    id: int | None = Field(default=None, primary_key=True)
    code: str = Field(unique=True, index=True)
    name: str
    source_lang: str
    target_lang: str
    stage1_prompt: str = Field(default="")
    stage2_prompt: str = Field(default="")
    stage3_prompt: str = Field(default="")
    transliteration_rules: str = Field(default="")
    is_custom: bool = Field(default=False)


class Project(SQLModel, table=True):
    """2. Проєкт перекладу художнього твору."""

    __tablename__ = "projects"

    id: int | None = Field(default=None, primary_key=True)
    title: str
    author: str = Field(default="")
    description: str = Field(default="")
    cover_path: str | None = Field(default=None)
    language_preset_id: int | None = Field(
        default=None,
        foreign_key="language_presets.id",
        index=True,
    )
    autopilot_mode: bool = Field(default=True)
    stage1_model: str = Field(default="")
    stage2_model: str = Field(default="")
    stage3_model: str = Field(default="")
    supervisor_model: str = Field(default="")
    circuit_breaker_tripped: bool = Field(default=False)
    consecutive_failures: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=utc_now)


class Chapter(SQLModel, table=True):
    """3. Глава твору з текстом усіх трьох етапів та метаданими."""

    __tablename__ = "chapters"
    __table_args__ = (
        UniqueConstraint("project_id", "chapter_number", name="uq_chapters_project_number"),
        Index("ix_chapters_project_number", "project_id", "chapter_number"),
        Index("ix_chapters_project_hash", "project_id", "content_hash"),
    )

    id: int | None = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id", index=True)
    chapter_number: int
    title: str = Field(default="")
    status: ChapterStatus = Field(default=ChapterStatus.NEW, index=True)
    raw_text: str = Field(default="")
    draft_text: str | None = Field(default=None)
    final_text: str | None = Field(default=None)
    footnotes_json: str = Field(default="[]")
    chapter_summary: str | None = Field(default=None)
    is_manually_edited: bool = Field(default=False)
    content_hash: str = Field(index=True)
    updated_at: datetime = Field(default_factory=utc_now)


class ChapterRevision(SQLModel, table=True):
    """4. Історія версій чорновика та фінального тексту глави."""

    __tablename__ = "chapter_revisions"
    __table_args__ = (
        Index("ix_revisions_chapter_stage_ver", "chapter_id", "stage", "version_num"),
    )

    id: int | None = Field(default=None, primary_key=True)
    chapter_id: int = Field(foreign_key="chapters.id", index=True)
    stage: RevisionStage
    version_num: int = Field(ge=1)
    text_content: str
    footnotes_json: str = Field(default="[]")
    flags_json: str = Field(default="[]")
    model_name: str = Field(default="")
    change_reason: RevisionReason = Field(default=RevisionReason.INITIAL)
    created_at: datetime = Field(default_factory=utc_now)


class MediaAsset(SQLModel, table=True):
    """5. Витягнуті ілюстрації та обкладинки з прив'язкою до якорів [[IMG:xxx]]."""

    __tablename__ = "media_assets"
    __table_args__ = (
        UniqueConstraint("project_id", "anchor_code", name="uq_media_assets_project_anchor"),
        Index("ix_media_project_anchor", "project_id", "anchor_code"),
    )

    id: int | None = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id", index=True)
    chapter_id: int | None = Field(default=None, foreign_key="chapters.id", index=True)
    anchor_code: str
    file_path: str
    mime_type: str


class ArcSummary(SQLModel, table=True):
    """6. Глобальний підсумок сюжетної арки для Prompt Caching."""

    __tablename__ = "arc_summaries"

    id: int | None = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id", index=True)
    start_chapter: int
    end_chapter: int
    summary_text: str


class GlossaryTerm(SQLModel, table=True):
    """7. Локальний глосарій термінів із підтримкою прізвиськ та унікальністю."""

    __tablename__ = "glossary"
    __table_args__ = (
        UniqueConstraint("project_id", "original_term", name="uq_glossary_project_term"),
    )

    id: int | None = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id", index=True)
    original_term: str
    translated_term: str
    aliases_json: str = Field(default="[]")
    category: str = Field(default="other")
    gender_or_notes: str = Field(default="")
    first_chapter_num: int = Field(default=1)
    status: GlossaryStatus = Field(default=GlossaryStatus.PENDING_REVIEW, index=True)


class BatchJob(SQLModel, table=True):
    """8. Фонове завдання асинхронного Batch API."""

    __tablename__ = "batch_jobs"

    id: int | None = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id", index=True)
    provider: str
    external_batch_id: str = Field(index=True)
    stage: str
    chapter_ids_json: str = Field(default="[]")
    status: str = Field(default="submitted", index=True)
    created_at: datetime = Field(default_factory=utc_now)


class ApiUsageLog(SQLModel, table=True):
    """9. Журнал витрат токенів (із кешуванням) та вартості викликів LLM."""

    __tablename__ = "api_usage_logs"

    id: int | None = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id", index=True)
    chapter_id: int | None = Field(default=None, foreign_key="chapters.id", index=True)
    stage: str
    model_name: str
    input_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    timestamp: datetime = Field(default_factory=utc_now, index=True)


class SystemEvent(SQLModel, table=True):
    """10. Системні події та алерти для AI-Супервізора."""

    __tablename__ = "system_events"

    id: int | None = Field(default=None, primary_key=True)
    project_id: int | None = Field(default=None, foreign_key="projects.id", index=True)
    level: EventLevel = Field(default=EventLevel.INFO, index=True)
    category: str
    message: str
    chapter_id: int | None = Field(default=None, foreign_key="chapters.id", index=True)
    term_id: int | None = Field(default=None, foreign_key="glossary.id", index=True)
    is_resolved: bool = Field(default=False, index=True)
    created_at: datetime = Field(default_factory=utc_now, index=True)
