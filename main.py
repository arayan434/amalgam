"""Точка входу застосунку Amalgam (окреме вікно, Web UI, фоновий планувальник та трей)."""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from nicegui import app as nicegui_app

from app.core.config import Settings, get_settings
from app.core.logging_config import configure_logging
from app.db.session import init_db, reset_default_engine
from app.services.batch_manager import AmalgamScheduler
from app.services.supervisor import SystemEventDTO
from app.services.workspace_service import WorkspaceService
from app.ui.router import DEFAULT_WINDOW_SIZE, run_web_ui

if TYPE_CHECKING:
    from app.ui.tray import AmalgamTrayApp

logger = logging.getLogger(__name__)


def _configure_logging(settings: Settings | None = None) -> None:
    """Ідемпотентно налаштовує консольне та централізоване файлове логування без секретів."""
    configure_logging(settings, basic_config_fn=logging.basicConfig)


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
    workspace_service: WorkspaceService | None = None,
    on_critical_alert: Callable[[SystemEventDTO], None] | None = None,
) -> tuple[AmalgamScheduler, WorkspaceService]:
    """Створює фоновий планувальник опитування батчів та щоденних WAL-бекапів."""
    if workspace_service is None:
        service = WorkspaceService(
            settings=settings,
            on_critical_alert=on_critical_alert,
        )
    else:
        service = workspace_service
        if on_critical_alert is not None:
            service.set_critical_alert_callback(on_critical_alert)
    scheduler = AmalgamScheduler(
        poll_batches_fn=service.poll_active_batches,
        backup_db_fn=service.create_backup,
    )
    service.attach_scheduler(scheduler)
    return scheduler, service


def _make_shutdown_handler(
    scheduler: AmalgamScheduler,
    *,
    tray_app: AmalgamTrayApp | None = None,
) -> Callable[[], None]:
    """Повертає ідемпотентний обробник завершення планувальника, трею та БД."""
    lock = threading.Lock()
    closed = False

    def _on_shutdown() -> None:
        nonlocal closed
        with lock:
            if closed:
                return
            closed = True
        try:
            scheduler.shutdown(wait=True, timeout_seconds=10.0)
        finally:
            if tray_app is not None:
                tray_app.stop()
            reset_default_engine()

    return _on_shutdown


def _run_native_mode(settings: Settings, *, window_size: tuple[int, int]) -> None:
    scheduler, workspace_service = _build_scheduler(settings)
    on_shutdown = _make_shutdown_handler(scheduler)
    scheduler.start()
    try:
        run_web_ui(
            host=settings.app_host,
            port=None,
            native=True,
            window_size=window_size,
            service=workspace_service,
            storage_path=settings.resolved_data_dir / ".nicegui",
            on_shutdown=on_shutdown,
        )
    finally:
        on_shutdown()


def _run_serve_mode(settings: Settings, *, show: bool) -> None:
    scheduler, workspace_service = _build_scheduler(settings)
    on_shutdown = _make_shutdown_handler(scheduler)
    scheduler.start()
    try:
        run_web_ui(
            host=settings.app_host,
            port=settings.app_port,
            show=show,
            native=False,
            service=workspace_service,
            storage_path=settings.resolved_data_dir / ".nicegui",
            on_shutdown=on_shutdown,
        )
    finally:
        on_shutdown()


def _run_tray_mode(settings: Settings) -> None:
    from app.ui.tray import AmalgamTrayApp, run_desktop_runtime

    app_url = f"http://{settings.app_host}:{settings.app_port}"
    tray_holder: dict[str, AmalgamTrayApp] = {}

    def _on_critical_alert(event: SystemEventDTO) -> None:
        tray = tray_holder.get("app")
        if tray is not None:
            tray.notify_critical("Amalgam: Критичне сповіщення", event.message)

    scheduler, workspace_service = _build_scheduler(
        settings,
        on_critical_alert=_on_critical_alert,
    )
    tray_app = AmalgamTrayApp(
        app_url=app_url,
        on_backup_now=lambda: workspace_service.create_backup(label="tray"),
        on_exit=nicegui_app.shutdown,
    )
    tray_holder["app"] = tray_app
    on_shutdown = _make_shutdown_handler(scheduler, tray_app=tray_app)

    try:
        server_thread = run_desktop_runtime(
            start_server_fn=lambda: run_web_ui(
                host=settings.app_host,
                port=settings.app_port,
                show=False,
                native=False,
                service=workspace_service,
                storage_path=settings.resolved_data_dir / ".nicegui",
                on_shutdown=on_shutdown,
            ),
            start_scheduler_fn=scheduler.start,
            stop_scheduler_fn=lambda: scheduler.shutdown(wait=True, timeout_seconds=10.0),
            tray_app=tray_app,
            detached_tray=False,
        )
        server_thread.join(timeout=10.0)
    finally:
        on_shutdown()


def main(argv: Sequence[str] | None = None) -> None:
    """Ініціалізує БД та запускає Amalgam (за замовчуванням — окреме вікно без браузера)."""
    multiprocessing.freeze_support()
    args = _parse_args(argv)
    settings = get_settings()
    _configure_logging(settings)
    mode_name = (
        "init-only"
        if args.init_only
        else "tray"
        if args.tray
        else "serve"
        if args.serve
        else "native"
    )
    logger.info("Старт Amalgam (режим=%s, файл_логів=%s)", mode_name, settings.log_file_path)
    init_db(settings=settings)

    if args.init_only:
        try:
            print(
                f"Amalgam: БД ініціалізовано ({settings.db_path}). "
                "Запуск вікна: python main.py | Браузер: python main.py --serve | "
                "Трей: python main.py --tray"
            )
        finally:
            reset_default_engine()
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
