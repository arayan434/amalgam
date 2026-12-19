"""Робота з локальними файлами етапів глав та централізованим журналом логів."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

from sqlalchemy import Engine

from app.core.config import Settings, safe_resolve_path
from app.core.exceptions import PipelineError
from app.core.logging_config import (
    collect_configured_secrets,
    count_rotated_log_files,
    read_log_tail,
)
from app.db.models import Chapter
from app.db.session import get_session
from app.services.workspace_dtos import ChapterStageFileDTO, LogFileStatusDTO

logger = logging.getLogger(__name__)

_STAGE_FILE_LABELS: dict[Literal["raw", "draft", "final"], str] = {
    "raw": "Оригінал",
    "draft": "Чорновик",
    "final": "Редактура (Фінал)",
}


def _open_path_in_os(resolved: Path) -> Path:
    """Відкриває перевірений локальний файл у системній програмі ОС."""
    if os.name == "nt" and hasattr(os, "startfile"):
        os.startfile(str(resolved))  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(resolved)])  # noqa: S603, S607
    else:
        subprocess.Popen(["xdg-open", str(resolved)])  # noqa: S603, S607
    return resolved


def materialize_chapter_stage_file(
    engine: Engine,
    settings: Settings,
    chapter_id: int,
    stage: Literal["raw", "draft", "final"],
) -> ChapterStageFileDTO:
    """Матеріалізує текст етапу глави у .txt-файл під data/chapters/ і повертає DTO."""
    if stage not in _STAGE_FILE_LABELS:
        raise PipelineError(f"Невідомий етап файлу глави: '{stage}'.")

    with get_session(engine) as session:
        chapter = session.get(Chapter, chapter_id)
        if chapter is None:
            raise PipelineError(f"Главу id={chapter_id} не знайдено.")
        project_id = chapter.project_id
        chapter_number = chapter.chapter_number
        chapter_title = chapter.title
        if stage == "raw":
            text = chapter.raw_text or ""
        elif stage == "draft":
            text = chapter.draft_text or ""
        else:
            text = chapter.final_text or ""

    stage_label = _STAGE_FILE_LABELS[stage]
    if not text.strip():
        return ChapterStageFileDTO(
            chapter_id=chapter_id,
            project_id=project_id,
            chapter_number=chapter_number,
            chapter_title=chapter_title,
            stage=stage,
            stage_label=stage_label,
            text="",
            file_path=None,
            char_count=0,
            word_count=0,
        )

    target_path = safe_resolve_path(
        settings.chapters_dir,
        Path(f"project_{project_id}") / f"chapter_{chapter_number:04d}_{stage}.txt",
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return ChapterStageFileDTO(
        chapter_id=chapter_id,
        project_id=project_id,
        chapter_number=chapter_number,
        chapter_title=chapter_title,
        stage=stage,
        stage_label=stage_label,
        text=text,
        file_path=target_path,
        char_count=len(text),
        word_count=len(text.split()),
    )


def sync_chapter_stage_files(
    engine: Engine,
    settings: Settings,
    chapter_id: int,
) -> dict[str, Path]:
    """Оновлює .txt-файли для всіх непорожніх етапів глави на диску."""
    synced: dict[str, Path] = {}
    stage_keys: tuple[Literal["raw", "draft", "final"], ...] = ("raw", "draft", "final")
    for stage in stage_keys:
        dto = materialize_chapter_stage_file(engine, settings, chapter_id, stage)
        if dto.file_path is not None:
            synced[stage] = dto.file_path
    return synced


def safe_sync_chapter_stage_files(
    engine: Engine,
    settings: Settings,
    chapter_id: int,
) -> None:
    """Безпечно синхронізує файли етапів, ігноруючи помилки блокування ОС."""
    try:
        sync_chapter_stage_files(engine, settings, chapter_id)
    except OSError as exc:
        logger.warning(
            "Не вдалося оновити файли етапів глави id=%d (можливо, файл відкрито): %s",
            chapter_id,
            exc,
        )


def open_chapter_stage_in_system_editor(
    settings: Settings,
    file_path: Path | str,
) -> Path:
    """Безпечно відкриває збережений файл етапу глави у системному редакторі ОС."""
    resolved = safe_resolve_path(settings.chapters_dir, file_path)
    if not resolved.is_file():
        raise PipelineError(f"Файл етапу не знайдено: {resolved.name}")
    return _open_path_in_os(resolved)


def get_log_file_status(settings: Settings, *, max_lines: int = 120) -> LogFileStatusDTO:
    """Повертає метадані централізованого файлу логів і його останні рядки."""
    log_path = settings.log_file_path
    logs_dir = settings.logs_dir
    exists = log_path.is_file()
    size_bytes = log_path.stat().st_size if exists else 0
    rotated_count = count_rotated_log_files(log_path)
    secrets = collect_configured_secrets(settings)
    recent = tuple(read_log_tail(log_path, max_lines=max_lines, extra_secrets=secrets))
    return LogFileStatusDTO(
        log_path=log_path,
        logs_dir=logs_dir,
        exists=exists,
        size_bytes=size_bytes,
        rotated_count=rotated_count,
        recent_lines=recent,
    )


def open_log_file_in_system_editor(settings: Settings) -> Path:
    """Відкриває централізований файл логів у системному текстовому редакторі ОС."""
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    resolved = safe_resolve_path(settings.logs_dir, settings.log_file_path)
    if not resolved.is_file():
        logger.info("Створено файл централізованого журналу: %s", resolved)
        if not resolved.is_file():
            resolved.write_text("", encoding="utf-8")
    return _open_path_in_os(resolved)


__all__ = [
    "_open_path_in_os",
    "get_log_file_status",
    "materialize_chapter_stage_file",
    "open_chapter_stage_in_system_editor",
    "open_log_file_in_system_editor",
    "safe_sync_chapter_stage_files",
    "sync_chapter_stage_files",
]
