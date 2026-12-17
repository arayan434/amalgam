"""Сервіс гарячого резервного копіювання та відновлення SQLite WAL."""

from __future__ import annotations

import logging
import os
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from app.core.config import Settings, get_settings, safe_resolve_path
from app.core.exceptions import BackupError

logger = logging.getLogger(__name__)

BACKUP_PREFIX: str = "amalgam_backup_"
BACKUP_GLOB: str = f"{BACKUP_PREFIX}*.db"
_LABEL_SANITIZE_RE: re.Pattern[str] = re.compile(r"[^A-Za-z0-9_-]+")
_MAX_LABEL_LENGTH: int = 40
_MAX_FILENAME_ATTEMPTS: int = 1000


@dataclass(frozen=True, slots=True)
class BackupInfo:
    """Метадані файлу резервної копії БД."""

    file_path: Path
    filename: str
    size_bytes: int
    created_at: datetime


def _sanitize_label(label: str) -> str:
    """Нормалізує опціональну мітку файлу резервної копії."""
    cleaned = _LABEL_SANITIZE_RE.sub("_", label.strip()).strip("._-")
    if not cleaned:
        return ""
    return cleaned[:_MAX_LABEL_LENGTH].rstrip("._-")


def _build_backup_filename(timestamp: datetime, sanitized_label: str) -> str:
    """Формує ім'я файлу бекапу за шаблоном amalgam_backup_YYYYMMDD_HHMMSS_ffffff[.label].db."""
    stamp = timestamp.strftime("%Y%m%d_%H%M%S_%f")
    if sanitized_label:
        return f"{BACKUP_PREFIX}{stamp}.{sanitized_label}.db"
    return f"{BACKUP_PREFIX}{stamp}.db"


def _verify_sqlite_quick_check(db_path: Path, *, timeout_seconds: float) -> None:
    """Перевіряє цілісність файлу SQLite через PRAGMA quick_check."""
    if not db_path.exists() or not db_path.is_file():
        raise BackupError(f"Файл бази даних для перевірки не знайдено: '{db_path}'.")

    try:
        with closing(sqlite3.connect(str(db_path), timeout=timeout_seconds)) as conn:
            rows = conn.execute("PRAGMA quick_check;").fetchall()
    except sqlite3.Error as exc:
        raise BackupError(
            f"Файл бази даних '{db_path.name}' пошкоджений або не є валідною SQLite БД: {exc}"
        ) from exc

    results = [str(row[0]).strip().lower() for row in rows if row]
    if results != ["ok"]:
        details = "; ".join(str(row[0]) for row in rows if row) or "невідома помилка"
        raise BackupError(
            f"Перевірка PRAGMA quick_check не пройдена для '{db_path.name}': {details}"
        )


def _run_sqlite_backup(
    src_path: Path,
    dst_path: Path,
    *,
    timeout_seconds: float,
) -> None:
    """Виконує копіювання SQLite виключно через онлайн-API sqlite3.Connection.backup()."""
    try:
        with (
            closing(sqlite3.connect(str(src_path), timeout=timeout_seconds)) as src_conn,
            closing(sqlite3.connect(str(dst_path), timeout=timeout_seconds)) as dst_conn,
        ):
            src_conn.backup(dst_conn)
    except sqlite3.Error as exc:
        logger.exception("Помилка SQLite Online Backup API (%s -> %s)", src_path, dst_path)
        raise BackupError(f"Помилка резервного копіювання SQLite: {exc}") from exc


class BackupService:
    """Керує створенням, переглядом, ротацією та відновленням WAL-бекапів SQLite."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        db_path: Path | None = None,
        backups_dir: Path | None = None,
        retention_count: int | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self._settings = cfg
        self._db_path: Path = (db_path if db_path is not None else cfg.db_path).resolve()
        self._backups_dir: Path = (
            backups_dir if backups_dir is not None else cfg.backups_dir
        ).resolve()
        resolved_retention = (
            retention_count if retention_count is not None else cfg.backup_retention_count
        )
        if resolved_retention < 1:
            raise BackupError("Кількість збережених резервних копій має бути не менше 1.")
        self._retention_count: int = resolved_retention
        self._timeout_seconds: float = max(1.0, cfg.sqlite_busy_timeout_ms / 1000.0)

    def _allocate_backup_path(self, label: str) -> Path:
        """Підбирає унікальний шлях у backups_dir з перевіркою safe_resolve_path."""
        sanitized_label = _sanitize_label(label)
        base_ts = datetime.now(UTC)
        for attempt in range(_MAX_FILENAME_ATTEMPTS):
            candidate_ts = base_ts + timedelta(microseconds=attempt)
            stamp = candidate_ts.strftime("%Y%m%d_%H%M%S_%f")
            if next(self._backups_dir.glob(f"{BACKUP_PREFIX}{stamp}*.db"), None) is not None:
                continue
            filename = _build_backup_filename(candidate_ts, sanitized_label)
            candidate_path = safe_resolve_path(self._backups_dir, filename)
            if not candidate_path.exists():
                return candidate_path
        raise BackupError("Не вдалося згенерувати унікальне ім'я файлу резервної копії.")

    def _create_backup_internal(self, *, label: str = "", prune: bool = True) -> BackupInfo:
        """Атомарно створює гарячу резервну копію активної WAL БД через тимчасовий файл."""
        if not self._db_path.exists() or not self._db_path.is_file():
            raise BackupError(f"Файл бази даних не знайдено: '{self._db_path}'.")

        self._backups_dir.mkdir(parents=True, exist_ok=True)
        target_path = self._allocate_backup_path(label)
        tmp_path = safe_resolve_path(
            self._backups_dir,
            f".{target_path.name}.{uuid4().hex[:8]}.tmp",
        )

        try:
            _run_sqlite_backup(
                self._db_path,
                tmp_path,
                timeout_seconds=self._timeout_seconds,
            )
            _verify_sqlite_quick_check(tmp_path, timeout_seconds=self._timeout_seconds)
            os.replace(tmp_path, target_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        stat = target_path.stat()
        info = BackupInfo(
            file_path=target_path,
            filename=target_path.name,
            size_bytes=stat.st_size,
            created_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
        )
        if prune:
            self.prune_old_backups()
        return info

    def create_backup(self, *, label: str = "") -> BackupInfo:
        """Створює гарячу резервну копію активної WAL БД та запускає ротацію."""
        return self._create_backup_internal(label=label, prune=True)

    def list_backups(self) -> list[BackupInfo]:
        """Повертає список доступних бекапів, відсортований від найновішого до найстарішого."""
        if not self._backups_dir.exists() or not self._backups_dir.is_dir():
            return []

        entries: list[tuple[int, str, BackupInfo]] = []
        for path in self._backups_dir.glob(BACKUP_GLOB):
            if not path.is_file():
                continue
            try:
                stat = path.stat()
            except OSError as exc:
                raise BackupError(
                    f"Не вдалося прочитати метадані резервної копії '{path}': {exc}"
                ) from exc
            info = BackupInfo(
                file_path=path.resolve(),
                filename=path.name,
                size_bytes=stat.st_size,
                created_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
            )
            entries.append((stat.st_mtime_ns, path.name, info))

        entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in entries]

    def prune_old_backups(self) -> int:
        """Видаляє найстаріші резервні копії понад retention_count."""
        backups = self.list_backups()
        stale_backups = backups[self._retention_count :]
        deleted = 0
        for info in stale_backups:
            try:
                info.file_path.unlink()
            except OSError as exc:
                raise BackupError(
                    f"Не вдалося видалити застарілу резервну копію '{info.filename}': {exc}"
                ) from exc
            deleted += 1
        return deleted

    def restore_backup(self, backup_filename: str) -> Path:
        """Відновлює базу даних із зазначеної резервної копії через sqlite3.Connection.backup()."""
        target_backup = safe_resolve_path(self._backups_dir, backup_filename)
        if not target_backup.exists() or not target_backup.is_file():
            raise BackupError(f"Файл резервної копії не знайдено: '{backup_filename}'.")

        _verify_sqlite_quick_check(target_backup, timeout_seconds=self._timeout_seconds)

        if self._db_path.exists() and self._db_path.is_file():
            self._create_backup_internal(label="pre_restore", prune=False)

        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        _run_sqlite_backup(
            target_backup,
            self._db_path,
            timeout_seconds=self._timeout_seconds,
        )
        try:
            with closing(
                sqlite3.connect(str(self._db_path), timeout=self._timeout_seconds)
            ) as conn:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        except sqlite3.Error as exc:
            logger.warning("Не вдалося виконати WAL checkpoint після відновлення: %s", exc)

        self.prune_old_backups()
        return self._db_path
