"""Модульні тести сервісу резервного копіювання SQLite WAL (BackupService)."""

from __future__ import annotations

import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlmodel import select

from app.core.config import Settings
from app.core.exceptions import BackupError, PathSecurityError
from app.db.models import Project
from app.db.session import create_db_engine, get_session, init_db
from app.services.backup import BackupInfo, BackupService


def test_create_backup_while_wal_engine_is_open(tmp_data_dir: Path) -> None:
    db_path = tmp_data_dir / "active_wal.db"
    backups_dir = tmp_data_dir / "backups"
    settings = Settings(data_dir=tmp_data_dir, db_filename="active_wal.db")
    engine = create_db_engine(db_path)

    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets", settings=settings)

        with get_session(engine) as session:
            project = Project(title="Omniscient Reader", author="singNsong")
            session.add(project)

        # Тримаємо активне з'єднання відкритим у WAL-режимі під час гарячого бекапу
        with engine.connect() as open_conn:
            journal_mode = open_conn.execute(text("PRAGMA journal_mode;")).scalar_one()
            assert str(journal_mode).lower() == "wal"

            service = BackupService(settings=settings)
            info = service.create_backup(label="pre_edit!@#")

        assert isinstance(info, BackupInfo)
        assert info.file_path.exists()
        assert info.file_path.parent == backups_dir.resolve()
        assert info.size_bytes > 0
        assert re.match(
            r"^amalgam_backup_\d{8}_\d{6}_\d{6}\.pre_edit\.db$",
            info.filename,
        )

        # Перевіряємо, що рядок Project реально присутній у файлі резервної копії
        with closing(sqlite3.connect(str(info.file_path))) as backup_conn:
            rows = backup_conn.execute("SELECT title, author FROM projects;").fetchall()
        assert rows == [("Omniscient Reader", "singNsong")]
    finally:
        engine.dispose()


def test_backup_rotation_keeps_only_retention_count(tmp_data_dir: Path) -> None:
    db_path = tmp_data_dir / "rotation.db"
    backups_dir = tmp_data_dir / "backups"
    engine = create_db_engine(db_path)

    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")
        service = BackupService(
            db_path=db_path,
            backups_dir=backups_dir,
            retention_count=5,
        )

        created: list[BackupInfo] = []
        for idx in range(7):
            info = service.create_backup(label=f"step_{idx}")
            # Явно встановлюємо монотонно зростаючий mtime для детермінованого сортування
            os.utime(info.file_path, (1_700_000_000 + idx, 1_700_000_000 + idx))
            created.append(info)

        listed = service.list_backups()
        assert len(listed) == 5
        remaining_files = sorted(p.name for p in backups_dir.glob("amalgam_backup_*.db"))
        assert len(remaining_files) == 5

        expected_kept = {item.filename for item in created[2:]}
        assert {item.filename for item in listed} == expected_kept
        assert listed[0].filename == created[-1].filename
        assert listed[-1].filename == created[2].filename
    finally:
        engine.dispose()


def test_prune_old_backups_returns_deleted_count(tmp_data_dir: Path) -> None:
    db_path = tmp_data_dir / "prune.db"
    backups_dir = tmp_data_dir / "backups"
    engine = create_db_engine(db_path)

    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")
        creator = BackupService(db_path=db_path, backups_dir=backups_dir, retention_count=10)
        for idx in range(5):
            info = creator.create_backup(label=f"v{idx}")
            os.utime(info.file_path, (1_700_000_100 + idx, 1_700_000_100 + idx))

        pruner = BackupService(db_path=db_path, backups_dir=backups_dir, retention_count=3)
        deleted = pruner.prune_old_backups()
        assert deleted == 2
        assert len(pruner.list_backups()) == 3
    finally:
        engine.dispose()


def test_restore_backup_recovers_deleted_data(tmp_data_dir: Path) -> None:
    db_path = tmp_data_dir / "restore.db"
    backups_dir = tmp_data_dir / "backups"
    engine = create_db_engine(db_path)

    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")
        with get_session(engine) as session:
            session.add(Project(title="Original Novel", author="Author A"))

        service = BackupService(db_path=db_path, backups_dir=backups_dir)
        backup = service.create_backup(label="before_delete")

        with get_session(engine) as session:
            for proj in session.exec(select(Project)).all():
                session.delete(proj)

        with get_session(engine) as session:
            assert session.exec(select(Project)).all() == []
    finally:
        engine.dispose()

    restored_path = service.restore_backup(backup.filename)
    assert restored_path == db_path.resolve()

    verify_engine = create_db_engine(db_path)
    try:
        with get_session(verify_engine) as session:
            projects = session.exec(select(Project)).all()
            assert len(projects) == 1
            assert projects[0].title == "Original Novel"
            assert projects[0].author == "Author A"
    finally:
        verify_engine.dispose()


def test_backup_security_and_error_cases(tmp_data_dir: Path) -> None:
    missing_db = tmp_data_dir / "missing.db"
    backups_dir = tmp_data_dir / "backups"
    service = BackupService(db_path=missing_db, backups_dir=backups_dir)

    assert service.list_backups() == []

    with pytest.raises(BackupError):
        service.create_backup()

    backups_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(PathSecurityError):
        service.restore_backup("../evil.db")

    with pytest.raises(BackupError):
        service.restore_backup("nonexistent_backup.db")

    with pytest.raises(BackupError):
        BackupService(db_path=missing_db, backups_dir=backups_dir, retention_count=0)

    corrupt_backup = backups_dir / "amalgam_backup_20260101_000000_000000.db"
    corrupt_backup.write_text("not a valid sqlite database", encoding="utf-8")
    with pytest.raises(BackupError):
        service.restore_backup(corrupt_backup.name)


def test_backup_module_never_uses_shutil_copy() -> None:
    backup_source = Path(__file__).resolve().parents[1] / "app" / "services" / "backup.py"
    source_text = backup_source.read_text(encoding="utf-8")
    assert "shutil.copy" not in source_text
    assert "import shutil" not in source_text
