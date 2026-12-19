"""Системний трей (pystray) та координатор десктопного runtime Amalgam."""

from __future__ import annotations

import logging
import threading
import webbrowser
from collections.abc import Callable
from typing import Any

from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


def _import_pystray() -> Any:
    """Ліниво імпортує pystray лише під час фактичного запуску системного трею."""
    import pystray

    return pystray


def create_tray_icon_image(size: int = 64) -> Image.Image:
    """Створює висококонтрастну RGBA-іконку розгорнутої книги для системного трею."""
    if size <= 0:
        raise ValueError("Розмір іконки трею має бути додатним числом.")

    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    pad = max(1, round(size * 0.06))
    radius = max(3, round(size * 0.2))
    line_width = max(1, size // 32)
    draw.rounded_rectangle(
        [(pad, pad), (size - 1 - pad, size - 1 - pad)],
        radius=radius,
        fill=(29, 78, 216, 255),
        outline=(15, 23, 42, 255),
        width=line_width,
    )

    top, bottom = round(size * 0.25), round(size * 0.75)
    left_outer, left_inner = round(size * 0.19), round(size * 0.48)
    right_inner, right_outer = round(size * 0.52), round(size * 0.81)

    draw.rectangle([(left_outer, top), (left_inner, bottom)], fill=(255, 255, 255, 255))
    draw.rectangle([(right_inner, top), (right_outer, bottom)], fill=(255, 255, 255, 255))
    draw.rectangle([(left_inner, top), (right_inner, bottom)], fill=(147, 197, 253, 255))
    draw.line([(size // 2, top), (size // 2, bottom)], fill=(30, 58, 138, 255), width=line_width)

    inset = max(2, size // 16)
    for ratio in (0.37, 0.50, 0.63):
        y = round(size * ratio)
        draw.line(
            [(left_outer + inset, y), (left_inner - inset, y)],
            fill=(148, 163, 184, 255),
            width=line_width,
        )
        draw.line(
            [(right_inner + inset, y), (right_outer - inset, y)],
            fill=(148, 163, 184, 255),
            width=line_width,
        )

    return image


class AmalgamTrayApp:
    """Керує іконкою Amalgam у системному треї, контекстним меню та сповіщеннями."""

    def __init__(
        self,
        *,
        app_url: str,
        on_open_browser: Callable[[str], Any] | None = None,
        on_backup_now: Callable[[], Any] | None = None,
        on_exit: Callable[[], Any] | None = None,
        icon_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._app_url = app_url
        self._on_open_browser: Callable[[str], Any] = on_open_browser or webbrowser.open
        self._on_backup_now = on_backup_now
        self._on_exit = on_exit
        self._icon_factory: Callable[..., Any] | None = icon_factory
        self._icon: Any | None = None
        self._lock = threading.Lock()
        self._stopped = False

    def _build_menu(self) -> Any:
        pystray = _import_pystray()
        return pystray.Menu(
            pystray.MenuItem(
                "Відкрити Amalgam у браузері",
                self._handle_open_browser,
                default=True,
            ),
            pystray.MenuItem(
                "Створити бекап БД зараз",
                self._handle_backup_now,
                enabled=self._on_backup_now is not None,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Вихід", self._handle_exit),
        )

    def _ensure_icon(self) -> Any:
        if self._icon is None:
            icon_factory = self._icon_factory or _import_pystray().Icon
            menu = self._build_menu()
            self._icon = icon_factory(
                "Amalgam",
                create_tray_icon_image(),
                "Amalgam — AI-переклад",
                menu,
            )
        return self._icon

    def _handle_open_browser(self, icon: Any = None, item: Any = None) -> None:
        del icon, item
        try:
            self._on_open_browser(self._app_url)
        except Exception:
            logger.exception("Помилка під час відкриття Amalgam у браузері")

    def _handle_backup_now(self, icon: Any = None, item: Any = None) -> None:
        del icon, item
        if self._on_backup_now is None:
            return
        try:
            self._on_backup_now()
        except Exception:
            logger.exception("Помилка під час створення ручного бекапу БД")

    def _handle_exit(self, icon: Any = None, item: Any = None) -> None:
        del icon, item
        try:
            if self._on_exit is not None:
                self._on_exit()
        except Exception:
            logger.exception("Помилка під час виконання обробника виходу")
        finally:
            self.stop()

    def notify_critical(self, title: str, message: str) -> None:
        """Надсилає критичне системне сповіщення через іконку трею, якщо це підтримується."""
        if self._icon is None or not getattr(self._icon, "HAS_NOTIFICATION", True):
            return
        try:
            self._icon.notify(message, title=title)
        except Exception:
            logger.warning("Не вдалося показати сповіщення системного трею", exc_info=True)

    def run(self, *, detached: bool = False) -> None:
        """Запускає цикл подій іконки системного трею."""
        with self._lock:
            self._stopped = False
        icon = self._ensure_icon()
        if detached:
            icon.run_detached()
        else:
            icon.run()

    def stop(self) -> None:
        """Безпечно зупиняє іконку системного трею, якщо її вже створено."""
        with self._lock:
            icon = self._icon
            if icon is None or self._stopped:
                return
            self._stopped = True
        try:
            icon.stop()
        except Exception:
            logger.warning("Не вдалося коректно зупинити іконку системного трею", exc_info=True)


def run_desktop_runtime(
    *,
    start_server_fn: Callable[[], None],
    start_scheduler_fn: Callable[[], None],
    stop_scheduler_fn: Callable[[], None],
    tray_app: AmalgamTrayApp,
    detached_tray: bool = False,
) -> threading.Thread:
    """Запускає планувальник, фоновий потік веб-інтерфейсу та цикл системного трею."""
    start_scheduler_fn()

    def _run_server() -> None:
        try:
            start_server_fn()
        except Exception:
            logger.exception("Помилка під час роботи веб-сервера Amalgam у фоновому потоці")
            raise

    server_thread = threading.Thread(
        target=_run_server,
        name="amalgam-web-ui",
        daemon=True,
    )
    server_thread.start()

    if detached_tray:
        tray_app.run(detached=True)
        return server_thread

    try:
        tray_app.run(detached=False)
    finally:
        stop_scheduler_fn()
    return server_thread
