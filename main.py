"""Точка входу застосунку Amalgam (окреме вікно, Web UI, фоновий планувальник та трей)."""

from __future__ import annotations

import argparse
import multiprocessing
from collections.abc import Callable, Sequence

from app.core.config import Settings, get_settings
from app.db.session import init_db
from app.services.backup import BackupService
from app.services.batch_manager import AmalgamScheduler, BatchManager
from app.services.supervisor import AISupervisorService, SystemEventDTO
from app.ui.router import DEFAULT_WINDOW_SIZE, run_web_ui
from app.ui.tray import AmalgamTrayApp, run_desktop_runtime


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Amalgam — локальне ПЗ для багатоетапного AI-перекладу.",
    )
    parser.add_argument(
        "--init-only",
        action="store_true",
        help="Лише ініціалізувати БД та пресети без запуску графічного інтерфейсу.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Запустити локальний Web UI у режимі браузера із фоновим планувальником.",
    )
    parser.add_argument(
        "--tray",
        action="store_true",
        help="Запустити застосунок у системному треї (pystray + NiceGUI у фоновому потоці).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Автоматично відкрити браузер при запуску Web UI (--serve).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_WINDOW_SIZE[0],
        help="Ширина окремого вікна програми в пікселях (за замовчуванням: 1280).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_WINDOW_SIZE[1],
        help="Висота окремого вікна програми в пікселях (за замовчуванням: 860).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def _build_scheduler(
    settings: Settings,
    *,
    on_critical_alert: Callable[[SystemEventDTO], None] | None = None,
) -> tuple[AmalgamScheduler, BackupService]:
    """Створює фоновий планувальник опитування батчів та щоденних WAL-бекапів."""
    backup_service = BackupService(settings=settings)
    supervisor = AISupervisorService(
        settings=settings,
        on_critical_alert=on_critical_alert,
    )

    def _on_batch_completed(
        project_id: int,
        batch_job_id: int,
        chapter_ids: tuple[int, ...],
    ) -> None:
        supervisor.generate_batch_mini_report(
            project_id,
            batch_job_id=batch_job_id,
            chapter_ids=chapter_ids,
        )

    batch_manager = BatchManager(
        settings=settings,
        on_batch_completed=_on_batch_completed,
    )
    scheduler = AmalgamScheduler(
        poll_batches_fn=batch_manager.poll_active_batches,
        backup_db_fn=backup_service.create_backup,
    )
    return scheduler, backup_service


def _run_native_mode(settings: Settings, *, window_size: tuple[int, int]) -> None:
    scheduler, _backup_service = _build_scheduler(settings)
    scheduler.start()
    try:
        run_web_ui(
            host=settings.app_host,
            port=settings.app_port,
            native=True,
            window_size=window_size,
        )
    finally:
        scheduler.shutdown(wait=False)


def _run_serve_mode(settings: Settings, *, show: bool) -> None:
    scheduler, _backup_service = _build_scheduler(settings)
    scheduler.start()
    try:
        run_web_ui(
            host=settings.app_host,
            port=settings.app_port,
            show=show,
            native=False,
        )
    finally:
        scheduler.shutdown(wait=False)


def _run_tray_mode(settings: Settings) -> None:
    app_url = f"http://{settings.app_host}:{settings.app_port}"
    tray_holder: dict[str, AmalgamTrayApp] = {}

    def _on_critical_alert(event: SystemEventDTO) -> None:
        tray = tray_holder.get("app")
        if tray is not None:
            tray.notify_critical("Amalgam: Критичне сповіщення", event.message)

    scheduler, backup_service = _build_scheduler(
        settings,
        on_critical_alert=_on_critical_alert,
    )
    tray_app = AmalgamTrayApp(
        app_url=app_url,
        on_backup_now=lambda: backup_service.create_backup(label="tray"),
    )
    tray_holder["app"] = tray_app

    run_desktop_runtime(
        start_server_fn=lambda: run_web_ui(
            host=settings.app_host,
            port=settings.app_port,
            show=False,
            native=False,
        ),
        start_scheduler_fn=scheduler.start,
        stop_scheduler_fn=lambda: scheduler.shutdown(wait=False),
        tray_app=tray_app,
        detached_tray=False,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Ініціалізує БД та запускає Amalgam (за замовчуванням — окреме вікно без браузера)."""
    multiprocessing.freeze_support()
    args = _parse_args(argv)
    settings = get_settings()
    init_db(settings=settings)

    if args.init_only:
        print(
            f"Amalgam: БД ініціалізовано ({settings.db_path}). "
            "Запуск вікна: python main.py | Браузер: python main.py --serve | "
            "Трей: python main.py --tray"
        )
        return

    if args.tray:
        _run_tray_mode(settings)
        return

    if args.serve:
        _run_serve_mode(settings, show=bool(args.show))
        return

    window_size = (max(960, int(args.width)), max(640, int(args.height)))
    _run_native_mode(settings, window_size=window_size)


if __name__ == "__main__":
    main()
