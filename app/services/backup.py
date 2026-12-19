"""Сервіс гарячого резервного копіювання та відновлення SQLite WAL."""

from __future__ import annotations

import logging
import os
import re
import shutil
import sqlite3
import threading
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

from app.core.config import Settings, get_settings, safe_resolve_path
from app.core.exceptions import BackupError, DatabaseError, PathSecurityError
from app.db.migrations import CURRENT_SCHEMA_VERSION, get_sqlite_file_schema_version

logger = logging.getLogger(__name__)

BACKUP_PREFIX: str = "amalgam_backup_"
BACKUP_GLOB: str = f"{BACKUP_PREFIX}*.db"
WEEKLY_DIR_NAME: str = "weekly"
WEEKLY_PREFIX: str = "amalgam_weekly_"
WEEKLY_GLOB: str = f"{WEEKLY_PREFIX}*.db"
EXPORT_PREFIX: str = "amalgam_export_"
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
    secondary_path: Path | None = None
    secondary_copy_error: str | None = None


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

    uri = f"file:{quote(db_path.resolve().as_posix(), safe='/:')}?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=timeout_seconds)) as conn:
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


def _copy_verified_snapshot_atomically(
    src_path: Path,
    dst_dir: Path,
    dst_filename: str,
) -> Path:
    """Атомарно копіює вже перевірений знімок БД (НЕ активний WAL-файл) у цільову директорію."""
    resolved_dst_dir = dst_dir.resolve()
    resolved_dst_dir.mkdir(parents=True, exist_ok=True)
    target_path = safe_resolve_path(resolved_dst_dir, dst_filename)
    tmp_path = safe_resolve_path(
        resolved_dst_dir,
        f".{target_path.name}.{uuid4().hex[:8]}.tmp",
    )
    try:
        shutil.copy2(src_path, tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def _list_backups_in_dir(directory: Path, pattern: str) -> list[BackupInfo]:
    """Повертає файли бекапів лише на верхньому рівні директорії (новіші першими)."""
    if not directory.exists() or not directory.is_dir():
        return []

    entries: list[tuple[int, str, BackupInfo]] = []
    for path in directory.glob(pattern):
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


class BackupService:
    """Керує створенням, переглядом, ротацією та відновленням WAL-бекапів SQLite."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        db_path: Path | None = None,
        backups_dir: Path | None = None,
        retention_count: int | None = None,
        secondary_backup_dir: Path | None = None,
        weekly_retention_count: int | None = None,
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

        if secondary_backup_dir is not None:
            self._secondary_backup_dir: Path | None = secondary_backup_dir.resolve()
        elif settings is not None or backups_dir is None:
            self._secondary_backup_dir = cfg.resolved_secondary_backup_dir
        else:
            self._secondary_backup_dir = None

        resolved_weekly = (
            weekly_retention_count
            if weekly_retention_count is not None
            else cfg.weekly_backup_retention_count
        )
        if resolved_weekly < 0:
            raise BackupError("Кількість тижневих резервних копій не може бути від'ємною.")
        self._weekly_retention_count: int = resolved_weekly
        self._timeout_seconds: float = max(1.0, cfg.sqlite_busy_timeout_ms / 1000.0)
        self._op_lock = threading.Lock()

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

    @staticmethod
    def _prune_directory(directory: Path, pattern: str, keep_count: int) -> int:
        """Видаляє найстаріші файли бекапів понад keep_count у вказаній директорії."""
        backups = _list_backups_in_dir(directory, pattern)
        stale_backups = backups[keep_count:]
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

    def _mirror_to_secondary(self, verified_backup_path: Path) -> tuple[Path | None, str | None]:
        """Атомарно дзеркалить перевірений знімок у вторинну директорію без збою основного."""
        if self._secondary_backup_dir is None:
            return None, None
        if self._secondary_backup_dir == self._backups_dir:
            return verified_backup_path, None

        try:
            secondary_path = _copy_verified_snapshot_atomically(
                verified_backup_path,
                self._secondary_backup_dir,
                verified_backup_path.name,
            )
            self._prune_directory(
                self._secondary_backup_dir,
                BACKUP_GLOB,
                self._retention_count,
            )
            return secondary_path, None
        except (OSError, BackupError, PathSecurityError) as exc:
            logger.warning(
                "Не вдалося скопіювати резервну копію до вторинної директорії '%s': %s",
                self._secondary_backup_dir,
                exc,
            )
            return None, str(exc)

    def _maintain_weekly_backup(self, verified_backup_path: Path) -> None:
        """Зберігає один перевірений знімок на тиждень ISO та виконує ротацію тижневих копій."""
        weekly_dir = self._backups_dir / WEEKLY_DIR_NAME
        iso_year, iso_week, _ = datetime.now(UTC).isocalendar()
        weekly_filename = f"{WEEKLY_PREFIX}{iso_year}_W{iso_week:02d}.db"
        weekly_dir.mkdir(parents=True, exist_ok=True)
        weekly_path = safe_resolve_path(weekly_dir, weekly_filename)
        if not weekly_path.exists():
            try:
                _copy_verified_snapshot_atomically(
                    verified_backup_path,
                    weekly_dir,
                    weekly_filename,
                )
            except OSError as exc:
                raise BackupError(
                    f"Не вдалося створити тижневу резервну копію '{weekly_filename}': {exc}"
                ) from exc
        self._prune_directory(weekly_dir, WEEKLY_GLOB, self._weekly_retention_count)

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

        secondary_path: Path | None = None
        secondary_copy_error: str | None = None
        if self._secondary_backup_dir is not None:
            secondary_path, secondary_copy_error = self._mirror_to_secondary(target_path)

        if self._weekly_retention_count > 0 and prune:
            self._maintain_weekly_backup(target_path)

        stat = target_path.stat()
        info = BackupInfo(
            file_path=target_path,
            filename=target_path.name,
            size_bytes=stat.st_size,
            created_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
            secondary_path=secondary_path,
            secondary_copy_error=secondary_copy_error,
        )
        if prune:
            self._prune_old_backups_unlocked()
        return info

    def create_backup(self, *, label: str = "") -> BackupInfo:
        """Створює гарячу резервну копію активної WAL БД та запускає ротацію."""
        with self._op_lock:
            return self._create_backup_internal(label=label, prune=True)

    def export_database_copy(
        self,
        target_dir: Path,
        *,
        filename: str | None = None,
    ) -> BackupInfo:
        """Експортує узгоджену копію активної WAL БД у вибрану користувачем директорію."""
        with self._op_lock:
            if not self._db_path.exists() or not self._db_path.is_file():
                raise BackupError(f"Файл бази даних не знайдено: '{self._db_path}'.")

            resolved_target_dir = target_dir.resolve()
            resolved_target_dir.mkdir(parents=True, exist_ok=True)
            if filename is None:
                stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
                resolved_name = f"{EXPORT_PREFIX}{stamp}.db"
            else:
                resolved_name = filename

            target_path = safe_resolve_path(resolved_target_dir, resolved_name)
            tmp_path = safe_resolve_path(
                resolved_target_dir,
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
            return BackupInfo(
                file_path=target_path,
                filename=target_path.name,
                size_bytes=stat.st_size,
                created_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
            )

    def list_backups(self) -> list[BackupInfo]:
        """Повертає список доступних бекапів, відсортований від найновішого до найстарішого."""
        return _list_backups_in_dir(self._backups_dir, BACKUP_GLOB)

    def list_weekly_backups(self) -> list[BackupInfo]:
        """Повертає список тижневих резервних копій з піддиректорії weekly/."""
        return _list_backups_in_dir(self._backups_dir / WEEKLY_DIR_NAME, WEEKLY_GLOB)

    def _prune_old_backups_unlocked(self) -> int:
        """Видаляє найстаріші резервні копії понад retention_count (вимагає _op_lock)."""
        return self._prune_directory(self._backups_dir, BACKUP_GLOB, self._retention_count)

    def prune_old_backups(self) -> int:
        """Видаляє найстаріші резервні копії понад retention_count."""
        with self._op_lock:
            return self._prune_old_backups_unlocked()

    def restore_backup(
        self,
        backup_filename: str,
        *,
        before_restore: Callable[[], None] | None = None,
        after_restore: Callable[[], None] | None = None,
    ) -> Path:
        """Відновлює базу даних із зазначеної резервної копії через sqlite3.Connection.backup()."""
        with self._op_lock:
            target_backup = safe_resolve_path(self._backups_dir, backup_filename)
            if target_backup.name.startswith(".") or target_backup.suffix.lower() != ".db":
                raise BackupError(
                    f"Неприпустимий файл резервної копії: '{backup_filename}'. "
                    "Очікується неприхований файл із розширенням .db."
                )
            if not target_backup.exists() or not target_backup.is_file():
                raise BackupError(f"Файл резервної копії не знайдено: '{backup_filename}'.")

            _verify_sqlite_quick_check(target_backup, timeout_seconds=self._timeout_seconds)

            try:
                backup_schema_version = get_sqlite_file_schema_version(
                    target_backup,
                    timeout_seconds=self._timeout_seconds,
                )
            except DatabaseError as exc:
                raise BackupError(
                    f"Не вдалося перевірити версію схеми резервної копії "
                    f"'{backup_filename}': {exc}"
                ) from exc
            if backup_schema_version > CURRENT_SCHEMA_VERSION:
                raise BackupError(
                    f"Версія схеми резервної копії ({backup_schema_version}) новіша за "
                    f"підтримувану ({CURRENT_SCHEMA_VERSION}). Відновлення заблоковано."
                )

            if self._db_path.exists() and self._db_path.is_file():
                self._create_backup_internal(label="pre_restore", prune=False)

            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            if before_restore is not None:
                before_restore()
            try:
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
                    logger.warning(
                        "Не вдалося виконати WAL checkpoint після відновлення: %s", exc
                    )
            finally:
                if after_restore is not None:
                    after_restore()

            self._prune_old_backups_unlocked()
            return self._db_path
