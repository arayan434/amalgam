"""Фоновий планувальник опитування Batch API та щоденного резервного копіювання WAL."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any, cast

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.schedulers.base import STATE_PAUSED
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

logger = logging.getLogger(__name__)


class AmalgamScheduler:
    """Фоновий планувальник опитування Batch API та щоденного резервного копіювання WAL."""

    def __init__(
        self,
        *,
        poll_batches_fn: Callable[[], Any],
        backup_db_fn: Callable[[], Any],
        poll_interval_seconds: int = 60,
        backup_hour: int = 3,
        backup_minute: int = 0,
    ) -> None:
        if poll_interval_seconds < 1:
            raise ValueError("poll_interval_seconds має бути >= 1.")
        if not (0 <= backup_hour <= 23):
            raise ValueError("backup_hour має бути в діапазоні 0..23.")
        if not (0 <= backup_minute <= 59):
            raise ValueError("backup_minute має бути в діапазоні 0..59.")

        self._poll_batches_fn = poll_batches_fn
        self._backup_db_fn = backup_db_fn
        self._lock = threading.Lock()
        self._active_jobs: int = 0
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._shutdown_thread: threading.Thread | None = None

        self._scheduler = BackgroundScheduler()
        self._scheduler.add_job(
            self._run_poll_batches,
            trigger=IntervalTrigger(seconds=poll_interval_seconds),
            id="poll_active_batches",
            max_instances=1,
            coalesce=True,
            replace_existing=True,
        )
        self._scheduler.add_job(
            self._run_daily_backup,
            trigger=CronTrigger(hour=backup_hour, minute=backup_minute),
            id="daily_wal_backup",
            max_instances=1,
            coalesce=True,
            replace_existing=True,
        )

    def _run_tracked(self, fn: Callable[[], Any]) -> Any:
        with self._lock:
            self._active_jobs += 1
            self._idle_event.clear()
        try:
            return fn()
        finally:
            with self._lock:
                self._active_jobs = max(0, self._active_jobs - 1)
                if self._active_jobs == 0:
                    self._idle_event.set()

    def _run_poll_batches(self) -> Any:
        return self._run_tracked(self._poll_batches_fn)

    def _run_daily_backup(self) -> Any:
        return self._run_tracked(self._backup_db_fn)

    def start(self) -> None:
        """Запускає фоновий планувальник (ідемпотентно, якщо вже активний)."""
        if not self.is_running:
            self._scheduler.start()

    def pause(self) -> None:
        """Призупиняє виконання запланованих фонових завдань."""
        if self.is_running:
            self._scheduler.pause()

    def pause_and_wait(self, timeout_seconds: float = 10.0) -> bool:
        """Призупиняє тригери планувальника та чекає завершення активних фонових завдань."""
        self.pause()
        return self._idle_event.wait(timeout=max(0.0, timeout_seconds))

    def resume(self) -> None:
        """Відновлює виконання призупинених фонових завдань."""
        if self.is_running:
            self._scheduler.resume()

    def _run_shutdown_wait(self) -> None:
        try:
            self._scheduler.shutdown(wait=True)
        finally:
            with self._lock:
                self._shutdown_thread = None

    def shutdown(self, wait: bool = True, timeout_seconds: float = 10.0) -> None:
        """Зупиняє планувальник з обмеженим очікуванням активних завдань."""
        if not wait:
            with self._lock:
                if not self.is_running:
                    return
                self._scheduler.shutdown(wait=False)
            return

        with self._lock:
            existing = self._shutdown_thread
            if existing is not None:
                helper = existing
            elif not self.is_running:
                return
            else:
                helper = threading.Thread(
                    target=self._run_shutdown_wait,
                    name="amalgam-scheduler-shutdown",
                    daemon=True,
                )
                self._shutdown_thread = helper
                helper.start()

        helper.join(timeout=max(0.0, timeout_seconds))
        if helper.is_alive():
            logger.warning(
                "Зупинка AmalgamScheduler перевищила ліміт очікування %.2f с; "
                "продовжуємо завершення застосунку.",
                timeout_seconds,
            )

    @property
    def is_running(self) -> bool:
        """Повертає True, якщо планувальник зараз активний (включно з паузою)."""
        return bool(cast(bool, self._scheduler.running))

    @property
    def is_paused(self) -> bool:
        """Повертає True, якщо планувальник перебуває у стані паузи."""
        return bool(self._scheduler.state == STATE_PAUSED)

    def list_job_ids(self) -> list[str]:
        """Повертає ідентифікатори зареєстрованих фонових завдань."""
        return [str(job.id) for job in self._scheduler.get_jobs()]
