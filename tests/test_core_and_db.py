"""Тести шарів app/core та app/db (конфігурація, WAL PRAGMA, 10 таблиць, обмеження)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import SecretStr
from sqlalchemy import Engine, inspect, text
from sqlmodel import select

from app.core.config import Settings, safe_resolve_path
from app.core.exceptions import DatabaseError, PathSecurityError
from app.db.models import Chapter, GlossaryTerm, LanguagePreset, MediaAsset, Project
from app.db.session import (
    create_db_engine,
    get_engine,
    get_session,
    init_db,
    reset_default_engine,
    seed_language_presets,
)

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
            temp_store = conn.execute(text("PRAGMA temp_store;")).scalar_one()

        assert str(journal_mode).lower() == "wal"
        assert int(foreign_keys) == 1
        assert int(synchronous) == 1  # NORMAL
        assert int(busy_timeout) == 15_000
        assert int(temp_store) == 2  # MEMORY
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


def test_chapter_and_media_unique_constraints(tmp_data_dir: Path) -> None:
    engine = create_db_engine(tmp_data_dir / "unique_constraints.db")
    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")

        with get_session(engine) as session:
            p1 = Project(title="Novel 1")
            p2 = Project(title="Novel 2")
            session.add(p1)
            session.add(p2)
            session.flush()
            assert p1.id is not None and p2.id is not None
            p1_id, p2_id = p1.id, p2.id

            session.add(
                Chapter(
                    project_id=p1_id,
                    chapter_number=1,
                    title="Ch 1",
                    raw_text="text 1",
                    content_hash="hash1",
                )
            )
            session.add(
                Chapter(
                    project_id=p2_id,
                    chapter_number=1,
                    title="Ch 1 P2",
                    raw_text="text 1 p2",
                    content_hash="hash1_p2",
                )
            )
            session.add(
                MediaAsset(
                    project_id=p1_id,
                    anchor_code="[[IMG:001]]",
                    file_path="media/001.png",
                    mime_type="image/png",
                )
            )

        with pytest.raises(DatabaseError), get_session(engine) as session:
            session.add(
                Chapter(
                    project_id=p1_id,
                    chapter_number=1,
                    title="Duplicate Ch 1",
                    raw_text="text dup",
                    content_hash="hash_dup",
                )
            )

        with pytest.raises(DatabaseError), get_session(engine) as session:
            session.add(
                MediaAsset(
                    project_id=p1_id,
                    anchor_code="[[IMG:001]]",
                    file_path="media/001_dup.png",
                    mime_type="image/png",
                )
            )
    finally:
        engine.dispose()


def test_default_engine_thread_safe_creation_and_reset(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.db.session as session_mod

    reset_default_engine()
    settings_a = Settings(data_dir=tmp_data_dir / "a", db_filename="a.db")
    settings_b = Settings(data_dir=tmp_data_dir / "b", db_filename="b.db")

    disposed_engines: list[object] = []
    orig_create = session_mod.create_db_engine

    def tracked_create(db_path: Path, *, busy_timeout_ms: int = 15_000) -> Engine:
        eng = orig_create(db_path, busy_timeout_ms=busy_timeout_ms)
        orig_dispose = eng.dispose

        def wrapped_dispose() -> None:
            disposed_engines.append(eng)
            orig_dispose()

        monkeypatch.setattr(eng, "dispose", wrapped_dispose)
        return eng

    monkeypatch.setattr(session_mod, "create_db_engine", tracked_create)

    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            engines = list(pool.map(lambda _: get_engine(settings_a), range(12)))

        assert len({id(eng) for eng in engines}) == 1
        first_engine = engines[0]

        second_engine = get_engine(settings_b)
        assert second_engine is not first_engine
        assert first_engine in disposed_engines

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: reset_default_engine(), range(8)))

        assert second_engine in disposed_engines
        assert session_mod._default_engine is None
        assert session_mod._default_db_path is None
    finally:
        reset_default_engine()
