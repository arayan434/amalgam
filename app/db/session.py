"""Управління підключеннями SQLite у WAL-режимі, сесіями та сидингом пресетів."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import Engine, event
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, create_engine, select

from app.core.config import Settings, get_settings
from app.core.exceptions import DatabaseError
from app.db.migrations import migrate_database
from app.db.models import LanguagePreset

logger = logging.getLogger(__name__)

_engine_lock = threading.Lock()
_default_engine: Engine | None = None
_default_db_path: Path | None = None


def _configure_sqlite_pragmas(dbapi_connection: Any, busy_timeout_ms: int) -> None:
    """Застосовує обов'язкові PRAGMA для кожного підключення SQLite."""
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.execute("PRAGMA synchronous=NORMAL;")
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)};")
        cursor.execute("PRAGMA temp_store=MEMORY;")
    finally:
        cursor.close()


def create_db_engine(db_path: Path, *, busy_timeout_ms: int = 15_000) -> Engine:
    """Створює SQLAlchemy Engine для SQLite із WAL-режимом та перевіркою FK."""
    resolved_path = db_path.resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(
        f"sqlite:///{resolved_path.as_posix()}",
        connect_args={
            "check_same_thread": False,
            "timeout": max(1.0, busy_timeout_ms / 1000.0),
        },
    )

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_connection: Any, _connection_record: Any) -> None:
        _configure_sqlite_pragmas(dbapi_connection, busy_timeout_ms)

    return engine


def get_engine(settings: Settings | None = None) -> Engine:
    """Повертає глобальний Engine застосунку (створює ліниво при першому виклику)."""
    global _default_engine, _default_db_path
    old_engine: Engine | None = None

    with _engine_lock:
        if _default_engine is not None:
            if settings is None:
                return _default_engine
            requested_path = settings.db_path.resolve()
            if _default_db_path == requested_path:
                return _default_engine
            old_engine = _default_engine
            _default_engine = None
            _default_db_path = None

        cfg = settings or get_settings()
        cfg.ensure_directories()
        resolved_db_path = cfg.db_path.resolve()
        new_engine = create_db_engine(
            resolved_db_path,
            busy_timeout_ms=cfg.sqlite_busy_timeout_ms,
        )
        _default_engine = new_engine
        _default_db_path = resolved_db_path

    if old_engine is not None:
        old_engine.dispose()

    return new_engine


def dispose_engine(engine: Engine) -> None:
    """Закриває пул з'єднань SQLAlchemy Engine, зберігаючи глобальний реєстр."""
    engine.dispose()


def reset_default_engine() -> None:
    """Закриває та скидає глобальний Engine (корисно для тестів і коректного завершення)."""
    global _default_engine, _default_db_path
    with _engine_lock:
        old_engine = _default_engine
        _default_engine = None
        _default_db_path = None

    if old_engine is not None:
        old_engine.dispose()


@contextmanager
def get_session(engine: Engine | None = None) -> Iterator[Session]:
    """Контекстний менеджер транзакційної сесії SQLModel із гарантованим rollback/close."""
    target_engine = engine or get_engine()
    session = Session(target_engine, expire_on_commit=False)
    try:
        yield session
        session.commit()
    except SQLAlchemyError as exc:
        session.rollback()
        logger.exception("Помилка транзакції SQLite")
        raise DatabaseError(f"Помилка транзакції бази даних: {exc}") from exc
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def seed_language_presets(
    engine: Engine,
    presets_dir: Path,
) -> int:
    """Завантажує базові YAML-пресети з директорії presets/ без перезапису існуючих."""
    if not presets_dir.exists() or not presets_dir.is_dir():
        return 0

    inserted = 0
    yaml_files = sorted(presets_dir.glob("*.yaml")) + sorted(presets_dir.glob("*.yml"))
    with get_session(engine) as session:
        for yaml_file in yaml_files:
            try:
                raw_text = yaml_file.read_text(encoding="utf-8")
                raw_data = yaml.safe_load(raw_text)
            except (yaml.YAMLError, OSError, UnicodeDecodeError) as exc:
                logger.warning(
                    "Не вдалося прочитати або розібрати YAML-пресет '%s': %s",
                    yaml_file.name,
                    exc,
                )
                continue

            if not isinstance(raw_data, dict):
                logger.warning("Пропущено некоректний YAML-пресет: %s", yaml_file.name)
                continue

            code = str(raw_data.get("code", "")).strip()
            if not code:
                logger.warning("Пресет без поля 'code' пропущено: %s", yaml_file.name)
                continue

            existing = session.exec(
                select(LanguagePreset).where(LanguagePreset.code == code)
            ).first()
            if existing is not None:
                continue

            preset = LanguagePreset(
                code=code,
                name=str(raw_data.get("name", code)),
                source_lang=str(raw_data.get("source_lang", "")),
                target_lang=str(raw_data.get("target_lang", "")),
                stage1_prompt=str(raw_data.get("stage1_prompt", "")),
                stage2_prompt=str(raw_data.get("stage2_prompt", "")),
                stage3_prompt=str(raw_data.get("stage3_prompt", "")),
                transliteration_rules=str(raw_data.get("transliteration_rules", "")),
                is_custom=False,
            )
            session.add(preset)
            inserted += 1

    return inserted


def init_db(
    engine: Engine | None = None,
    *,
    presets_dir: Path | None = None,
    settings: Settings | None = None,
) -> Engine:
    """Ініціалізує схему БД (усі 10 таблиць) та завантажує стартові мовні профілі."""
    cfg = settings or get_settings()
    target_engine = engine or get_engine(cfg)
    migrate_database(
        target_engine,
        backups_dir=cfg.backups_dir,
        busy_timeout_ms=cfg.sqlite_busy_timeout_ms,
    )

    resolved_presets = presets_dir if presets_dir is not None else cfg.resolved_presets_dir
    seed_language_presets(target_engine, resolved_presets)
    return target_engine
