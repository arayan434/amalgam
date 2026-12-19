"""Модульні тести сервісу резервного копіювання SQLite WAL (BackupService)."""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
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

        service = BackupService(
            db_path=db_path,
            backups_dir=backups_dir,
            weekly_retention_count=0,
        )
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


def test_backup_module_never_uses_shutil_copy_on_active_db() -> None:
    backup_source = Path(__file__).resolve().parents[1] / "app" / "services" / "backup.py"
    source_text = backup_source.read_text(encoding="utf-8")
    assert "shutil.copy(" not in source_text
    # shutil.copy2 дозволений виключно у функції копіювання вже перевіреного знімка
    lines_with_copy2 = [
        line.strip() for line in source_text.splitlines() if "shutil.copy2" in line
    ]
    assert lines_with_copy2 == ["shutil.copy2(src_path, tmp_path)"]
    assert "_db_path" not in source_text.split("def _copy_verified_snapshot_atomically")[1].split(
        "def _list_backups_in_dir"
    )[0]


def test_create_backup_is_atomic_and_rejects_corrupt_output(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.services.backup as backup_mod

    db_path = tmp_data_dir / "atomic.db"
    backups_dir = tmp_data_dir / "backups"
    engine = create_db_engine(db_path)

    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")
        with get_session(engine) as session:
            session.add(Project(title="Atomic Test"))

        service = BackupService(
            db_path=db_path,
            backups_dir=backups_dir,
            weekly_retention_count=0,
        )

        replace_calls: list[tuple[Path, Path]] = []
        orig_replace = os.replace

        def spy_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
            src_p = Path(src)
            dst_p = Path(dst)
            assert src_p.parent == backups_dir.resolve()
            assert src_p.name.endswith(".tmp")
            assert src_p.exists()
            replace_calls.append((src_p, dst_p))
            orig_replace(src, dst)

        monkeypatch.setattr(backup_mod.os, "replace", spy_replace)
        info = service.create_backup(label="atomic_ok")
        assert len(replace_calls) == 1
        assert info.file_path.exists()
        assert list(backups_dir.glob("*.tmp")) == []

        # Якщо PRAGMA quick_check виявляє пошкодження, temp-файл видаляється, а .db не з'являється
        def fake_corrupt_backup(
            _src: Path,
            dst: Path,
            *,
            timeout_seconds: float,
        ) -> None:
            dst.write_text("corrupted sqlite payload", encoding="utf-8")

        monkeypatch.setattr(backup_mod, "_run_sqlite_backup", fake_corrupt_backup)
        with pytest.raises(BackupError):
            service.create_backup(label="atomic_fail")

        assert list(backups_dir.glob("*.tmp")) == []
        assert len(service.list_backups()) == 1
    finally:
        engine.dispose()


def test_restore_backup_pre_restore_snapshot_and_corrupt_guard(tmp_data_dir: Path) -> None:
    db_path = tmp_data_dir / "guard_restore.db"
    backups_dir = tmp_data_dir / "backups"
    engine = create_db_engine(db_path)

    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")
        with get_session(engine) as session:
            session.add(Project(title="V1 State"))

        service = BackupService(db_path=db_path, backups_dir=backups_dir, retention_count=5)
        v1_backup = service.create_backup(label="v1")

        with get_session(engine) as session:
            proj = session.exec(select(Project)).one()
            proj.title = "V2 State"
            session.add(proj)
    finally:
        engine.dispose()

    # Пошкоджений бекап має бути відхилений ДО зміни активної БД і без pre_restore бекапу
    corrupt_file = backups_dir / "amalgam_backup_20260101_000000_000000.corrupt.db"
    corrupt_file.write_text("not a sqlite file", encoding="utf-8")
    with pytest.raises(BackupError):
        service.restore_backup(corrupt_file.name)

    assert not any(".pre_restore." in item.filename for item in service.list_backups())

    verify_before = create_db_engine(db_path)
    try:
        with get_session(verify_before) as session:
            assert session.exec(select(Project)).one().title == "V2 State"
    finally:
        verify_before.dispose()

    corrupt_file.unlink()

    # Валідне відновлення створює pre_restore знімок стану V2 та відновлює V1
    service.restore_backup(v1_backup.filename)

    pre_restore_backups = [
        item for item in service.list_backups() if ".pre_restore." in item.filename
    ]
    assert len(pre_restore_backups) == 1

    with closing(sqlite3.connect(str(pre_restore_backups[0].file_path))) as pre_conn:
        pre_titles = pre_conn.execute("SELECT title FROM projects;").fetchall()
    assert pre_titles == [("V2 State",)]

    verify_after = create_db_engine(db_path)
    try:
        with get_session(verify_after) as session:
            assert session.exec(select(Project)).one().title == "V1 State"
    finally:
        verify_after.dispose()


def test_restore_backup_works_even_at_retention_limit_one(tmp_data_dir: Path) -> None:
    db_path = tmp_data_dir / "retention_one.db"
    backups_dir = tmp_data_dir / "backups"
    engine = create_db_engine(db_path)

    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")
        with get_session(engine) as session:
            session.add(Project(title="Saved State"))

        service = BackupService(db_path=db_path, backups_dir=backups_dir, retention_count=1)
        backup = service.create_backup(label="only")

        with get_session(engine) as session:
            proj = session.exec(select(Project)).one()
            proj.title = "Dirty State"
            session.add(proj)
    finally:
        engine.dispose()

    service.restore_backup(backup.filename)

    verify_engine = create_db_engine(db_path)
    try:
        with get_session(verify_engine) as session:
            assert session.exec(select(Project)).one().title == "Saved State"
    finally:
        verify_engine.dispose()


def test_secondary_backup_mirroring_and_pruning(tmp_data_dir: Path) -> None:
    db_path = tmp_data_dir / "secondary.db"
    backups_dir = tmp_data_dir / "backups"
    secondary_dir = tmp_data_dir / "secondary_backups"
    engine = create_db_engine(db_path)
    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")
        with get_session(engine) as session:
            session.add(Project(title="Mirrored Novel"))

        service = BackupService(
            db_path=db_path,
            backups_dir=backups_dir,
            retention_count=2,
            secondary_backup_dir=secondary_dir,
            weekly_retention_count=0,
        )
        created: list[BackupInfo] = []
        for idx in range(4):
            info = service.create_backup(label=f"m{idx}")
            assert info.secondary_copy_error is None
            assert info.secondary_path is not None
            assert info.secondary_path.exists()
            assert info.secondary_path.parent == secondary_dir.resolve()
            os.utime(info.file_path, (1_700_001_000 + idx, 1_700_001_000 + idx))
            os.utime(info.secondary_path, (1_700_001_000 + idx, 1_700_001_000 + idx))
            created.append(info)

        secondary_files = sorted(p.name for p in secondary_dir.glob("amalgam_backup_*.db"))
        assert len(secondary_files) == 2
        assert set(secondary_files) == {created[-1].filename, created[-2].filename}

        with closing(sqlite3.connect(str(secondary_dir / created[-1].filename))) as conn:
            assert conn.execute("SELECT title FROM projects;").fetchall() == [("Mirrored Novel",)]
    finally:
        engine.dispose()


def test_secondary_backup_failure_sets_error_without_failing_primary(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_data_dir / "secondary_fail.db"
    backups_dir = tmp_data_dir / "backups"
    secondary_dir = tmp_data_dir / "secondary_fail_dir"
    engine = create_db_engine(db_path)
    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")
        with get_session(engine) as session:
            session.add(Project(title="Resilient Novel"))

        def fail_copy(_src: Path, _dst: Path) -> Path:
            raise OSError("disk full on secondary drive")

        monkeypatch.setattr(shutil, "copy2", fail_copy)
        service = BackupService(
            db_path=db_path,
            backups_dir=backups_dir,
            secondary_backup_dir=secondary_dir,
            weekly_retention_count=0,
        )
        info = service.create_backup(label="resilient")
        assert info.file_path.exists()
        assert info.secondary_path is None
        assert info.secondary_copy_error is not None
        assert "disk full" in info.secondary_copy_error
    finally:
        engine.dispose()


def test_weekly_backup_creation_exclusion_from_list_and_pruning(tmp_data_dir: Path) -> None:
    db_path = tmp_data_dir / "weekly.db"
    backups_dir = tmp_data_dir / "backups"
    weekly_dir = backups_dir / "weekly"
    weekly_dir.mkdir(parents=True, exist_ok=True)
    engine = create_db_engine(db_path)
    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")
        with get_session(engine) as session:
            session.add(Project(title="Weekly Novel"))

        # Створюємо 3 попередні тижневі файли
        for idx, name in enumerate(
            [
                "amalgam_weekly_2025_W01.db",
                "amalgam_weekly_2025_W02.db",
                "amalgam_weekly_2025_W03.db",
            ]
        ):
            old_file = weekly_dir / name
            old_file.write_bytes(b"placeholder")
            os.utime(old_file, (1_700_000_000 + idx, 1_700_000_000 + idx))

        service = BackupService(
            db_path=db_path,
            backups_dir=backups_dir,
            weekly_retention_count=2,
        )
        info = service.create_backup(label="week_run")

        iso_year, iso_week, _ = datetime.now(UTC).isocalendar()
        expected_weekly_name = f"amalgam_weekly_{iso_year}_W{iso_week:02d}.db"

        # list_backups() має повертати лише верхній рівень backups_dir
        assert [b.filename for b in service.list_backups()] == [info.filename]

        weekly_list = service.list_weekly_backups()
        assert len(weekly_list) == 2
        assert weekly_list[0].filename == expected_weekly_name
        assert weekly_list[1].filename == "amalgam_weekly_2025_W03.db"
        assert (weekly_dir / expected_weekly_name).exists()

        # Другий бекап того ж тижня не перезаписує наявний тижневий знімок
        first_mtime_ns = (weekly_dir / expected_weekly_name).stat().st_mtime_ns
        service.create_backup(label="week_run_2")
        assert (weekly_dir / expected_weekly_name).stat().st_mtime_ns == first_mtime_ns
        assert len(service.list_weekly_backups()) == 2
    finally:
        engine.dispose()


def test_export_database_copy_atomic_and_safe(tmp_data_dir: Path) -> None:
    db_path = tmp_data_dir / "export_src.db"
    backups_dir = tmp_data_dir / "backups"
    export_dir = tmp_data_dir / "user_export"
    engine = create_db_engine(db_path)
    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")
        with get_session(engine) as session:
            session.add(Project(title="Exported Novel", author="Exporter"))

        service = BackupService(db_path=db_path, backups_dir=backups_dir)

        auto_export = service.export_database_copy(export_dir)
        assert auto_export.file_path.exists()
        assert auto_export.file_path.parent == export_dir.resolve()
        assert auto_export.filename.startswith("amalgam_export_")

        named_export = service.export_database_copy(export_dir, filename="my_snapshot.db")
        assert named_export.filename == "my_snapshot.db"
        assert list(export_dir.glob("*.tmp")) == []

        with closing(sqlite3.connect(str(named_export.file_path))) as conn:
            assert conn.execute("PRAGMA quick_check;").fetchall() == [("ok",)]
            assert conn.execute("SELECT title FROM projects;").fetchall() == [("Exported Novel",)]

        with pytest.raises(PathSecurityError):
            service.export_database_copy(export_dir, filename="../escape.db")
    finally:
        engine.dispose()


def test_restore_backup_hooks_order_and_finally_on_error(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.services.backup as backup_mod

    db_path = tmp_data_dir / "hooks.db"
    backups_dir = tmp_data_dir / "backups"
    engine = create_db_engine(db_path)
    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")
        with get_session(engine) as session:
            session.add(Project(title="Hook State"))

        service = BackupService(
            db_path=db_path,
            backups_dir=backups_dir,
            weekly_retention_count=0,
        )
        backup = service.create_backup(label="hook_ok")
    finally:
        engine.dispose()

    events: list[str] = []
    orig_run_backup = backup_mod._run_sqlite_backup

    def tracked_restore(src: Path, dst: Path, *, timeout_seconds: float) -> None:
        if dst == db_path.resolve():
            events.append("overwrite")
        orig_run_backup(src, dst, timeout_seconds=timeout_seconds)

    monkeypatch.setattr(backup_mod, "_run_sqlite_backup", tracked_restore)
    service.restore_backup(
        backup.filename,
        before_restore=lambda: events.append("before"),
        after_restore=lambda: events.append("after"),
    )
    assert events == ["before", "overwrite", "after"]

    # Збій посеред відновлення: after_restore все одно викликається у finally
    fail_events: list[str] = []

    def failing_restore(src: Path, dst: Path, *, timeout_seconds: float) -> None:
        if dst == db_path.resolve():
            fail_events.append("overwrite_fail")
            raise BackupError("simulated mid-restore failure")
        orig_run_backup(src, dst, timeout_seconds=timeout_seconds)

    monkeypatch.setattr(backup_mod, "_run_sqlite_backup", failing_restore)
    with pytest.raises(BackupError, match="simulated mid-restore failure"):
        service.restore_backup(
            backup.filename,
            before_restore=lambda: fail_events.append("before"),
            after_restore=lambda: fail_events.append("after"),
        )
    assert fail_events == ["before", "overwrite_fail", "after"]

    # Відсутній/пошкоджений бекап: хуки не викликаються взагалі
    guard_events: list[str] = []
    with pytest.raises(BackupError):
        service.restore_backup(
            "does_not_exist.db",
            before_restore=lambda: guard_events.append("before"),
            after_restore=lambda: guard_events.append("after"),
        )
    assert guard_events == []


def test_restore_rejects_hidden_temp_and_newer_schema_before_hooks(
    tmp_data_dir: Path,
) -> None:
    from app.db.migrations import CURRENT_SCHEMA_VERSION

    db_path = tmp_data_dir / "schema_guard.db"
    backups_dir = tmp_data_dir / "backups"
    engine = create_db_engine(db_path)
    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")
        with get_session(engine) as session:
            session.add(Project(title="Live V2"))

        service = BackupService(
            db_path=db_path,
            backups_dir=backups_dir,
            weekly_retention_count=0,
        )
        valid_backup = service.create_backup(label="future")

        # Прихований та не-.db файл мають відхилятися одразу
        hidden = backups_dir / ".amalgam_backup_hidden.db"
        hidden.write_bytes(valid_backup.file_path.read_bytes())
        tmp_file = backups_dir / "amalgam_backup_temp.tmp"
        tmp_file.write_bytes(valid_backup.file_path.read_bytes())

        hook_calls: list[str] = []
        with pytest.raises(BackupError):
            service.restore_backup(
                hidden.name,
                before_restore=lambda: hook_calls.append("before"),
                after_restore=lambda: hook_calls.append("after"),
            )
        with pytest.raises(BackupError):
            service.restore_backup(
                tmp_file.name,
                before_restore=lambda: hook_calls.append("before"),
                after_restore=lambda: hook_calls.append("after"),
            )

        # Бекап із новішою схемою (CURRENT_SCHEMA_VERSION + 1) блокується ДО pre_restore та хуків
        with closing(sqlite3.connect(str(valid_backup.file_path))) as conn:
            conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION + 1};")
            conn.commit()

        with pytest.raises(BackupError, match="новіша"):
            service.restore_backup(
                valid_backup.filename,
                before_restore=lambda: hook_calls.append("before"),
                after_restore=lambda: hook_calls.append("after"),
            )

        assert hook_calls == []
        assert not any(".pre_restore." in item.filename for item in service.list_backups())
        with get_session(engine) as session:
            assert session.exec(select(Project)).one().title == "Live V2"
    finally:
        engine.dispose()


def test_backup_concurrent_operations_serialize_without_deadlock(tmp_data_dir: Path) -> None:
    import threading

    db_path = tmp_data_dir / "concurrent.db"
    backups_dir = tmp_data_dir / "backups"
    export_dir = tmp_data_dir / "exports"
    engine = create_db_engine(db_path)
    errors: list[Exception] = []

    try:
        init_db(engine, presets_dir=tmp_data_dir / "empty_presets")
        with get_session(engine) as session:
            session.add(Project(title="Concurrent Novel"))

        service = BackupService(
            db_path=db_path,
            backups_dir=backups_dir,
            retention_count=3,
            weekly_retention_count=0,
        )

        def worker(idx: int) -> None:
            try:
                service.create_backup(label=f"w{idx}")
                service.prune_old_backups()
                service.export_database_copy(export_dir, filename=f"exp_{idx}.db")
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            assert not t.is_alive()

        assert errors == []
        assert len(service.list_backups()) <= 3
    finally:
        engine.dispose()
