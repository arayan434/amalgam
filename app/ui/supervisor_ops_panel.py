"""Панель фонових операцій Супервізора: Batch API завдання та WAL-бекапи/експорт БД."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from typing import Any

from nicegui import ui

from app.core.exceptions import AmalgamError
from app.services.workspace_service import BackupInfo, BatchJobDTO, WorkspaceService
from app.ui.supervisor_audit_panel import _bind_dialog_cleanup, _close_dialog, _render_badge
from app.ui.theme import render_empty_state, render_partial_error_card, safe_notify

_BATCH_STATUS_META: dict[str, tuple[str, str, str]] = {
    "submitted": ("Надіслано", "sync", "amalgam-badge-extracted"),
    "in_progress": ("Виконується", "sync", "amalgam-badge-translated"),
    "completed": ("Завершено", "check_circle", "amalgam-badge-edited"),
    "failed": ("Помилка", "error", "amalgam-badge-error"),
    "cancelled": ("Скасовано", "cancel", "amalgam-badge-new"),
}

_ACTIVE_BATCH_STATES: frozenset[str] = frozenset({"submitted", "in_progress"})


async def _handle_poll_batches(
    service: WorkspaceService,
    poll_btn: ui.button,
    refresh_batches_and_events: Callable[[], Any],
) -> None:
    """Опитує активні Batch API завдання у фоновому потоці."""
    poll_btn.disable()
    poll_btn.props(add="loading")
    try:
        polled = await asyncio.to_thread(service.poll_active_batches)
    except AmalgamError as exc:
        safe_notify(poll_btn, str(exc), type="negative")
        return
    finally:
        with contextlib.suppress(RuntimeError):
            poll_btn.props(remove="loading")
            poll_btn.enable()

    refresh_batches_and_events()
    safe_notify(
        poll_btn,
        f"Опитування завершено. Перевірено завдань: {len(polled)}.",
        type="positive",
    )


async def _handle_cancel_batch(
    service: WorkspaceService,
    batch_job_id: int,
    cancel_btn: ui.button,
    refresh_batches_and_events: Callable[[], Any],
) -> None:
    """Скасовує активне Batch-завдання у фоновому потоці."""
    cancel_btn.disable()
    cancel_btn.props(add="loading")
    try:
        await asyncio.to_thread(service.cancel_batch_job, batch_job_id)
    except AmalgamError as exc:
        safe_notify(cancel_btn, str(exc), type="negative")
        return
    finally:
        with contextlib.suppress(RuntimeError):
            cancel_btn.props(remove="loading")
            cancel_btn.enable()

    refresh_batches_and_events()
    safe_notify(cancel_btn, f"Batch-завдання #{batch_job_id} скасовано.", type="info")


def _render_batch_job_card(
    service: WorkspaceService,
    job: BatchJobDTO,
    refresh_batches_and_events: Callable[[], Any],
) -> None:
    """Рендерить картку окремого Batch API завдання."""
    status_label, status_icon, status_cls = _BATCH_STATUS_META.get(
        job.status,
        (job.status, "info", "amalgam-badge-new"),
    )
    timestamp = job.created_at.strftime("%Y-%m-%d %H:%M")

    with ui.row().classes(
        "w-full items-center justify-between gap-4 flex-wrap p-3 rounded-lg "
        "border border-[var(--amalgam-border-subtle)] bg-[var(--amalgam-surface-alt)]"
    ):
        with ui.column().classes("gap-1 flex-1 min-w-[240px]"):
            with ui.row().classes("items-center gap-2 flex-wrap"):
                _render_badge(icon=status_icon, text=status_label, badge_cls=status_cls)
                ui.label(f"{job.provider} · {job.stage}").classes("text-sm font-semibold")
                ui.label(timestamp).classes("text-xs text-[var(--amalgam-text-muted)]")
            ui.label(
                f"ID: {job.external_batch_id} · Глав у пакеті: {len(job.chapter_ids)}"
            ).classes("text-xs text-[var(--amalgam-text-muted)] break-all")

        if job.status in _ACTIVE_BATCH_STATES:
            cancel_btn = ui.button("Скасувати", icon="cancel", color="negative").props(
                "outline dense"
            ).classes("min-h-[34px]")
            cancel_btn.on_click(
                lambda jid=job.id, b=cancel_btn: _handle_cancel_batch(
                    service, jid, b, refresh_batches_and_events
                )
            )


async def _render_batch_jobs_list(
    service: WorkspaceService,
    project_id: int | None,
    refresh_batches_and_events: Callable[[], Any],
) -> None:
    """Рендерить список фонових Batch-завдань."""
    try:
        jobs = await asyncio.to_thread(service.list_batch_jobs, project_id)
    except AmalgamError as exc:
        render_partial_error_card(
            title="Не вдалося завантажити Batch-завдання",
            message=str(exc),
            on_retry=refresh_batches_and_events,
        )
        return

    if not jobs:
        render_empty_state(
            icon="sync",
            title="Batch-завдання відсутні",
            subtitle="Активних або завершених пакетних завдань Batch API ще немає.",
        )
        return

    with ui.column().classes("w-full gap-2"):
        for job in jobs:
            _render_batch_job_card(service, job, refresh_batches_and_events)


async def _handle_create_backup(
    service: WorkspaceService,
    backup_btn: ui.button,
    refresh_backups: Callable[[], Any],
) -> None:
    """Створює гарячий WAL-бекап у фоновому потоці."""
    backup_btn.disable()
    backup_btn.props(add="loading")
    try:
        info = await asyncio.to_thread(service.create_backup)
    except AmalgamError as exc:
        safe_notify(backup_btn, str(exc), type="negative")
        return
    finally:
        with contextlib.suppress(RuntimeError):
            backup_btn.props(remove="loading")
            backup_btn.enable()

    refresh_backups()
    safe_notify(backup_btn, f"Резервну копію створено: {info.filename}", type="positive")


async def _handle_export_database(
    service: WorkspaceService,
    export_btn: ui.button,
) -> None:
    """Експортує консистентну копію бази даних та пропонує її завантажити."""
    export_btn.disable()
    export_btn.props(add="loading")
    try:
        info = await asyncio.to_thread(service.export_database_copy)
    except AmalgamError as exc:
        safe_notify(export_btn, str(exc), type="negative")
        return
    finally:
        with contextlib.suppress(RuntimeError):
            export_btn.props(remove="loading")
            export_btn.enable()

    safe_notify(export_btn, f"Базу даних експортовано: {info.filename}", type="positive")
    if info.file_path.exists():
        ui.download(info.file_path, filename=info.filename)


def _open_restore_backup_dialog(
    service: WorkspaceService,
    backup: BackupInfo,
    refresh_after_restore: Callable[[], Any],
) -> None:
    """Відкриває діалог підтвердження відновлення бази даних із бекапу."""
    with ui.dialog() as dialog, ui.card().classes("w-full max-w-md p-5 gap-3"):
        _bind_dialog_cleanup(dialog)
        with ui.row().classes("items-center gap-2"):
            ui.icon("warning", size="24px")
            ui.label("Підтвердження відновлення БД").classes("text-lg font-bold")
        ui.label(
            f"Відновити базу даних із файлу «{backup.filename}»? "
            "Поточний стан БД буде перезаписано даними цієї копії."
        ).classes("text-sm text-[var(--amalgam-text-muted)]")
        with ui.row().classes(
            "w-full items-start gap-2.5 p-3 rounded-lg border "
            "border-[var(--amalgam-warning-border)] bg-[var(--amalgam-warning-bg)] "
            "text-[var(--amalgam-warning-text)]"
        ):
            ui.icon("warning_amber", size="20px")
            ui.label(
                "Під час відновлення фонові завдання планувальника буде призупинено, "
                "схему БД за потреби мігровано до актуальної версії, "
                "а після завершення слід перезавантажити інтерфейс."
            ).classes("text-xs leading-relaxed")

        async def _confirm_restore() -> None:
            confirm_btn.disable()
            confirm_btn.props(add="loading")
            try:
                await asyncio.to_thread(service.restore_backup, backup.filename)
            except AmalgamError as exc:
                ui.notify(str(exc), type="negative")
                return
            finally:
                with contextlib.suppress(RuntimeError):
                    confirm_btn.props(remove="loading")
                    confirm_btn.enable()
            _close_dialog(dialog)
            refresh_after_restore()
            ui.notify(
                f"Базу даних відновлено з «{backup.filename}». Перезавантажте інтерфейс.",
                type="positive",
            )

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Скасувати", on_click=lambda: _close_dialog(dialog)).props("flat")
            confirm_btn = ui.button(
                "Відновити",
                icon="restore",
                color="negative",
            ).classes("min-h-[38px]")
        confirm_btn.on_click(_confirm_restore)
    dialog.open()


def _render_backup_row(
    service: WorkspaceService,
    backup: BackupInfo,
    refresh_after_restore: Callable[[], Any],
) -> None:
    """Рендерить картку окремої резервної копії SQLite WAL."""
    size_kb = max(1, backup.size_bytes // 1024)
    timestamp = backup.created_at.strftime("%Y-%m-%d %H:%M:%S")
    with ui.row().classes(
        "w-full items-center justify-between gap-4 flex-wrap p-3 rounded-lg "
        "border border-[var(--amalgam-border-subtle)] bg-[var(--amalgam-surface-alt)]"
    ):
        with ui.column().classes("gap-1 flex-1 min-w-[220px]"):
            ui.label(backup.filename).classes("text-sm font-semibold break-all")
            ui.label(f"Розмір: {size_kb} КБ · Створено: {timestamp}").classes(
                "text-xs text-[var(--amalgam-text-muted)]"
            )
        ui.button(
            "Відновити",
            icon="restore",
            on_click=lambda b=backup: _open_restore_backup_dialog(
                service, b, refresh_after_restore
            ),
        ).props("outline dense").classes("min-h-[34px]")


async def _render_backups_list(
    service: WorkspaceService,
    refresh_after_restore: Callable[[], Any],
) -> None:
    """Рендерить список резервних копій БД SQLite WAL."""
    try:
        backups = await asyncio.to_thread(service.list_backups)
    except AmalgamError as exc:
        render_partial_error_card(
            title="Не вдалося завантажити список бекапів",
            message=str(exc),
            on_retry=refresh_after_restore,
        )
        return

    if not backups:
        render_empty_state(
            icon="backup",
            title="Резервні копії відсутні",
            subtitle="Натисніть «Створити бекап зараз», щоб виконати гарячу копію бази даних.",
        )
        return

    with ui.column().classes("w-full gap-2"):
        for backup in backups:
            _render_backup_row(service, backup, refresh_after_restore)


async def _render_batches_card(
    service: WorkspaceService,
    get_project_id: Callable[[], int | None],
    refresh_all: Callable[[], Any],
) -> Callable[[], Any]:
    """Рендерить картку фонових завдань Batch API та повертає колбек оновлення списку."""
    with ui.card().classes("amalgam-card flex-1 min-w-[320px] p-5 gap-4"):
        with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("sync", size="24px")
                ui.html("Batch API завдання", tag="h2").classes("text-lg font-semibold m-0")

            @ui.refreshable
            async def batches_area() -> None:
                await _render_batch_jobs_list(
                    service,
                    get_project_id(),
                    lambda: (batches_area.refresh(), refresh_all()),
                )

            poll_btn = ui.button("Опитати батчі зараз", icon="sync").classes("min-h-[38px]")
            poll_btn.on_click(
                lambda: _handle_poll_batches(
                    service,
                    poll_btn,
                    lambda: (batches_area.refresh(), refresh_all()),
                )
            )

        await batches_area()
    return batches_area.refresh


async def _render_backups_card(
    service: WorkspaceService,
    refresh_all: Callable[[], Any],
) -> None:
    """Рендерить картку створення, експорту та відновлення WAL-бекапів БД."""
    with ui.card().classes("amalgam-card flex-1 min-w-[320px] p-5 gap-4"):
        with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("backup", size="24px")
                ui.html("WAL-бекапи БД", tag="h2").classes("text-lg font-semibold m-0")

            @ui.refreshable
            async def backups_area() -> None:
                await _render_backups_list(
                    service,
                    lambda: (backups_area.refresh(), refresh_all()),
                )

            with ui.row().classes("items-center gap-2 flex-wrap"):
                export_btn = ui.button(
                    "Експортувати БД",
                    icon="download",
                ).props("outline").classes("min-h-[38px]")
                export_btn.on_click(lambda: _handle_export_database(service, export_btn))
                backup_btn = ui.button(
                    "Створити бекап зараз",
                    icon="backup",
                ).classes("min-h-[38px]")
                backup_btn.on_click(
                    lambda: _handle_create_backup(service, backup_btn, backups_area.refresh)
                )

        await backups_area()


async def _render_background_operations_section(
    service: WorkspaceService,
    get_project_id: Callable[[], int | None],
    refresh_all: Callable[[], Any],
) -> Callable[[], Any]:
    """Рендерить секцію фонових операцій: Batch API та WAL-бекапи."""
    with ui.row().classes("w-full gap-6 items-start flex-wrap"):
        batches_refresh = await _render_batches_card(service, get_project_id, refresh_all)
        await _render_backups_card(service, refresh_all)
    return batches_refresh
