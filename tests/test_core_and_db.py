"""Тести шарів app/core та app/db (конфігурація, WAL PRAGMA, 10 таблиць, обмеження)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr
from sqlalchemy import inspect, text
from sqlmodel import select

from app.core.config import Settings, safe_resolve_path
from app.core.exceptions import DatabaseError, PathSecurityError
from app.db.models import Chapter, GlossaryTerm, LanguagePreset, Project
from app.db.session import create_db_engine, get_session, init_db, seed_language_presets

EXPECTED_TABLES: set[str] = {
    "language_presets",
    "projects",
    "chapters",
    "chapter_revisions",
    "media_assets",
    "arc_summaries",
    "glossary",
    "batch_jobs",
    "api_usage_logs",
    "system_events",
}


def test_safe_resolve_path_blocks_traversal(tmp_path: Path) -> None:
    allowed = safe_resolve_path(tmp_path, "media/img_001.png")
    assert allowed.is_relative_to(tmp_path.resolve())

    with pytest.raises(PathSecurityError):
        safe_resolve_path(tmp_path, "../outside.txt")


def test_settings_masks_api_keys_in_repr(tmp_data_dir: Path) -> None:
    settings = Settings(
        data_dir=tmp_data_dir,
        gemini_api_key=SecretStr("super-secret-key-12345"),
    )
    assert "super-secret-key-12345" not in repr(settings)
    assert settings.db_path.parent == tmp_data_dir.resolve()


def test_init_db_creates_all_ten_tables_and_wal_pragmas(tmp_data_dir: Path) -> None:
    db_path = tmp_data_dir / "test_amalgam.db"
    engine = create_db_engine(db_path, busy_timeout_ms=15_000)
    try:
        init_db(engine, presets_dir=Path("presets"))

        inspector = inspect(engine)
        assert EXPECTED_TABLES.issubset(set(inspector.get_table_names()))

        with engine.connect() as conn:
            journal_mode = conn.execute(text("PRAGMA journal_mode;")).scalar_one()
            foreign_keys = conn.execute(text("PRAGMA foreign_keys;")).scalar_one()
            synchronous = conn.execute(text("PRAGMA synchronous;")).scalar_one()
            busy_timeout = conn.execute(text("PRAGMA busy_timeout;")).scalar_one()

        assert str(journal_mode).lower() == "wal"
        assert int(foreign_keys) == 1
        assert int(synchronous) == 1  # NORMAL
        assert int(busy_timeout) == 15_000
    finally:
        engine.dispose()


def test_seed_language_presets_is_idempotent(tmp_data_dir: Path) -> None:
    engine = create_db_engine(tmp_data_dir / "presets_test.db")
    try:
        presets_dir = Path(__file__).resolve().parents[1] / "presets"
        init_db(engine, presets_dir=presets_dir)
        second_run_inserted = seed_language_presets(engine, presets_dir)
        assert second_run_inserted == 0

        with get_session(engine) as session:
            presets = session.exec(select(LanguagePreset)).all()
            codes = [p.code for p in presets]
        assert "kr_ua" in codes
        assert len(codes) == len(set(codes))
    finally:
        engine.dispose()


def test_glossary_unique_constraint_and_foreign_keys(tmp_data_dir: Path) -> None:
    engine = create_db_engine(tmp_data_dir / "constraints.db")
    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")

        with get_session(engine) as session:
            project = Project(title="Test Novel")
            session.add(project)
            session.flush()
            project_id = project.id
            assert project_id is not None

            session.add(
                GlossaryTerm(
                    project_id=project_id,
                    original_term="김독자",
                    translated_term="Кім Докча",
                )
            )

        with pytest.raises(DatabaseError), get_session(engine) as session:
            session.add(
                GlossaryTerm(
                    project_id=project_id,
                    original_term="김독자",
                    translated_term="Дублікат",
                )
            )

        with pytest.raises(DatabaseError), get_session(engine) as session:
            session.add(
                Chapter(
                    project_id=999_999,
                    chapter_number=1,
                    title="Orphan",
                    raw_text="text",
                    content_hash="abc",
                )
            )
    finally:
        engine.dispose()
