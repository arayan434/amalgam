"""Послідовні версіоновані міграції схеми SQLite (PRAGMA user_version)."""

from __future__ import annotations

import logging
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import SQLModel

import app.db.models  # noqa: F401
from app.core.config import safe_resolve_path
from app.core.exceptions import DatabaseError

logger = logging.getLogger(__name__)

CURRENT_SCHEMA_VERSION: int = 2
_MAX_BACKUP_FILENAME_ATTEMPTS: int = 1000


def _read_schema_version(conn: Connection) -> int:
    """Читає поточний PRAGMA user_version на активному з'єднанні."""
    value = conn.execute(text("PRAGMA user_version;")).scalar_one()
    return int(value or 0)


def _list_user_tables(conn: Connection) -> set[str]:
    """Повертає множину користувацьких таблиць БД (без службових sqlite_*)."""
    rows = conn.execute(
        text("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
    ).fetchall()
    return {str(row[0]) for row in rows if row and row[0]}


def _get_sqlite_file_path(engine: Engine) -> Path | None:
    """Повертає абсолютний шлях до файлу SQLite або None для in-memory БД."""
    database = engine.url.database
    if not database or database == ":memory:":
        return None
    return Path(database).resolve()


def _allocate_pre_migration_backup_path(
    backups_dir: Path,
    current_version: int,
    target_version: int,
) -> Path:
    """Формує унікальний безпечний шлях для pre-migration резервної копії."""
    base_ts = datetime.now(UTC)
    label = f"pre_migration_v{current_version}_to_v{target_version}"
    for attempt in range(_MAX_BACKUP_FILENAME_ATTEMPTS):
        candidate_ts = base_ts + timedelta(microseconds=attempt)
        stamp = candidate_ts.strftime("%Y%m%d_%H%M%S_%f")
        filename = f"amalgam_backup_{stamp}.{label}.db"
        candidate_path = safe_resolve_path(backups_dir, filename)
        if not candidate_path.exists():
            return candidate_path
    raise DatabaseError("Не вдалося згенерувати унікальне ім'я pre-migration резервної копії.")


def _create_pre_migration_backup(
    db_path: Path,
    backups_dir: Path,
    current_version: int,
    target_version: int,
    *,
    busy_timeout_ms: int,
) -> Path:
    """Створює атомарний pre-migration WAL-бекап через sqlite3.Connection.backup()."""
    timeout_seconds = max(1.0, busy_timeout_ms / 1000.0)
    resolved_backups_dir = backups_dir.resolve()
    resolved_backups_dir.mkdir(parents=True, exist_ok=True)
    target_path = _allocate_pre_migration_backup_path(
        resolved_backups_dir,
        current_version,
        target_version,
    )
    tmp_path = safe_resolve_path(
        resolved_backups_dir,
        f".{target_path.name}.{uuid4().hex[:8]}.tmp",
    )

    try:
        with (
            closing(sqlite3.connect(str(db_path), timeout=timeout_seconds)) as src_conn,
            closing(sqlite3.connect(str(tmp_path), timeout=timeout_seconds)) as dst_conn,
        ):
            src_conn.backup(dst_conn)

        with closing(sqlite3.connect(str(tmp_path), timeout=timeout_seconds)) as check_conn:
            rows = check_conn.execute("PRAGMA quick_check;").fetchall()
        results = [str(row[0]).strip().lower() for row in rows if row]
        if results != ["ok"]:
            details = "; ".join(str(row[0]) for row in rows if row) or "невідома помилка"
            raise DatabaseError(
                f"Перевірка PRAGMA quick_check pre-migration бекапу не пройдена: {details}"
            )

        os.replace(tmp_path, target_path)
    except DatabaseError:
        tmp_path.unlink(missing_ok=True)
        raise
    except (sqlite3.Error, OSError) as exc:
        tmp_path.unlink(missing_ok=True)
        raise DatabaseError(f"Не вдалося створити pre-migration резервну копію: {exc}") from exc

    logger.info(
        "Створено pre-migration резервну копію (v%s -> v%s): %s",
        current_version,
        target_version,
        target_path,
    )
    return target_path


def _migrate_v0_to_v1(engine: Engine) -> None:
    """Міграція v0 -> v1: створення базової схеми SQLModel і фіксація user_version=1."""
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text("PRAGMA user_version = 1;"))


def _migrate_v1_to_v2(engine: Engine) -> None:
    """Міграція v1 -> v2: додавання колонки projects.consecutive_failures."""
    with engine.begin() as conn:
        tables = _list_user_tables(conn)
        if "projects" in tables:
            rows = conn.execute(text("PRAGMA table_info(projects);")).fetchall()
            columns = {str(row[1]) for row in rows if len(row) > 1}
            if "consecutive_failures" not in columns:
                conn.execute(
                    text(
                        "ALTER TABLE projects "
                        "ADD COLUMN consecutive_failures INTEGER NOT NULL DEFAULT 0;"
                    )
                )
        conn.execute(text("PRAGMA user_version = 2;"))


_MIGRATIONS: tuple[tuple[int, Callable[[Engine], None]], ...] = (
    (1, _migrate_v0_to_v1),
    (2, _migrate_v1_to_v2),
)


def get_schema_version(engine: Engine) -> int:
    """Повертає поточну версію схеми БД (PRAGMA user_version)."""
    try:
        with engine.connect() as conn:
            return _read_schema_version(conn)
    except SQLAlchemyError as exc:
        raise DatabaseError(f"Не вдалося прочитати версію схеми БД: {exc}") from exc


def get_sqlite_file_schema_version(
    db_path: Path,
    *,
    timeout_seconds: float = 15.0,
) -> int:
    """Читає PRAGMA user_version із файлу SQLite у режимі read-only (URI mode=ro)."""
    if not db_path.exists() or not db_path.is_file():
        raise DatabaseError(f"Файл бази даних не знайдено: '{db_path}'.")

    uri = f"file:{quote(db_path.resolve().as_posix(), safe='/:')}?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=timeout_seconds)) as conn:
            row = conn.execute("PRAGMA user_version;").fetchone()
    except (sqlite3.Error, OSError) as exc:
        raise DatabaseError(
            f"Не вдалося прочитати версію схеми файлу '{db_path.name}': {exc}"
        ) from exc

    return int(row[0] or 0) if row else 0


def migrate_database(
    engine: Engine,
    *,
    backups_dir: Path | None = None,
    busy_timeout_ms: int = 15_000,
) -> int:
    """Виконує послідовну міграцію схеми SQLite до CURRENT_SCHEMA_VERSION."""
    try:
        with engine.connect() as conn:
            current_version = _read_schema_version(conn)
            user_tables = _list_user_tables(conn)
    except SQLAlchemyError as exc:
        raise DatabaseError(f"Не вдалося перевірити стан схеми БД: {exc}") from exc

    if current_version > CURRENT_SCHEMA_VERSION:
        raise DatabaseError(
            f"Версія схеми БД ({current_version}) новіша за підтримувану "
            f"({CURRENT_SCHEMA_VERSION}). Оновлення заблоковано (fail-closed)."
        )

    if current_version == CURRENT_SCHEMA_VERSION:
        return current_version

    if current_version == 0 and not user_tables:
        try:
            SQLModel.metadata.create_all(engine)
            with engine.begin() as conn:
                conn.execute(text(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION};"))
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Не вдалося ініціалізувати нову схему БД: {exc}") from exc
        logger.info("Ініціалізовано нову схему БД (версія %s).", CURRENT_SCHEMA_VERSION)
        return CURRENT_SCHEMA_VERSION

    db_path = _get_sqlite_file_path(engine)
    if db_path is not None and db_path.exists() and db_path.is_file() and backups_dir is not None:
        _create_pre_migration_backup(
            db_path,
            backups_dir,
            current_version,
            CURRENT_SCHEMA_VERSION,
            busy_timeout_ms=busy_timeout_ms,
        )

    version = current_version
    for target_version, step in _MIGRATIONS:
        if version >= target_version:
            continue
        try:
            step(engine)
        except SQLAlchemyError as exc:
            raise DatabaseError(
                f"Помилка міграції схеми БД з v{version} до v{target_version}: {exc}"
            ) from exc
        logger.info("Застосовано міграцію схеми БД: v%s -> v%s.", version, target_version)
        version = target_version

    return version
