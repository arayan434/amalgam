"""Модульні тести системного трею (pystray) та координатора десктопного runtime."""

from __future__ import annotations

import threading
from typing import Any

import pystray
import pytest
from PIL import Image

from app.ui.tray import AmalgamTrayApp, create_tray_icon_image, run_desktop_runtime


class FakeTrayIcon:
    """Тестова заглушка pystray.Icon без взаємодії з графічною підсистемою ОС."""

    HAS_NOTIFICATION: bool = True

    def __init__(
        self,
        name: str,
        icon: Image.Image,
        title: str,
        menu: pystray.Menu,
    ) -> None:
        self.name = name
        self.icon = icon
        self.title = title
        self.menu = menu
        self.run_called = False
        self.run_detached_called = False
        self.stop_called = False
        self.notifications: list[tuple[str, str | None]] = []
        self.notify_error: Exception | None = None

    def run(self) -> None:
        self.run_called = True

    def run_detached(self) -> None:
        self.run_detached_called = True

    def stop(self) -> None:
        self.stop_called = True

    def notify(self, message: str, title: str | None = None) -> None:
        if self.notify_error is not None:
            raise self.notify_error
        self.notifications.append((message, title))


def test_create_tray_icon_image_returns_rgba_book_emblem() -> None:
    image = create_tray_icon_image()

    assert isinstance(image, Image.Image)
    assert image.size == (64, 64)
    assert image.mode == "RGBA"

    # Перевіряємо наявність як темного фону, так і білих сторінок книги
    pixels = set(image.get_flattened_data())
    assert (29, 78, 216, 255) in pixels
    assert (255, 255, 255, 255) in pixels

    custom_image = create_tray_icon_image(size=32)
    assert custom_image.size == (32, 32)
    assert custom_image.mode == "RGBA"

    with pytest.raises(ValueError):
        create_tray_icon_image(size=0)


def test_tray_app_menu_items_and_handlers() -> None:
    opened_urls: list[str] = []
    backup_calls: list[str] = []
    exit_calls: list[str] = []
    created_icons: list[FakeTrayIcon] = []

    def fake_factory(
        name: str,
        icon: Image.Image,
        title: str,
        menu: pystray.Menu,
    ) -> FakeTrayIcon:
        fake = FakeTrayIcon(name, icon, title, menu)
        created_icons.append(fake)
        return fake

    tray_app = AmalgamTrayApp(
        app_url="http://127.0.0.1:8080",
        on_open_browser=opened_urls.append,
        on_backup_now=lambda: backup_calls.append("backup"),
        on_exit=lambda: exit_calls.append("exit"),
        icon_factory=fake_factory,
    )
    tray_app.run()

    assert len(created_icons) == 1
    fake_icon = created_icons[0]
    assert fake_icon.run_called is True
    assert fake_icon.run_detached_called is False
    assert fake_icon.name == "Amalgam"
    assert fake_icon.title == "Amalgam — AI-переклад"

    items = fake_icon.menu.items
    assert len(items) == 4
    assert items[0].text == "Відкрити Amalgam у браузері"
    assert items[0].default is True
    assert items[1].text == "Створити бекап БД зараз"
    assert items[1].enabled is True
    assert items[2] is pystray.Menu.SEPARATOR
    assert items[3].text == "Вихід"

    items[0](fake_icon)
    items[1](fake_icon)
    items[3](fake_icon)

    assert opened_urls == ["http://127.0.0.1:8080"]
    assert backup_calls == ["backup"]
    assert exit_calls == ["exit"]
    assert fake_icon.stop_called is True


def test_tray_app_backup_disabled_when_callback_missing_and_detached_run() -> None:
    created_icons: list[FakeTrayIcon] = []

    def fake_factory(
        name: str,
        icon: Image.Image,
        title: str,
        menu: pystray.Menu,
    ) -> FakeTrayIcon:
        fake = FakeTrayIcon(name, icon, title, menu)
        created_icons.append(fake)
        return fake

    tray_app = AmalgamTrayApp(
        app_url="http://127.0.0.1:8080",
        on_open_browser=lambda _url: None,
        on_backup_now=None,
        on_exit=None,
        icon_factory=fake_factory,
    )
    tray_app.run(detached=True)

    fake_icon = created_icons[0]
    assert fake_icon.run_detached_called is True
    assert fake_icon.run_called is False
    assert fake_icon.menu.items[1].enabled is False

    # Прямий виклик disabled-пункту не має падати
    fake_icon.menu.items[1](fake_icon)
    fake_icon.menu.items[3](fake_icon)
    assert fake_icon.stop_called is True


def test_tray_app_notify_critical_and_resilience() -> None:
    created_icons: list[FakeTrayIcon] = []

    def fake_factory(
        name: str,
        icon: Image.Image,
        title: str,
        menu: pystray.Menu,
    ) -> FakeTrayIcon:
        fake = FakeTrayIcon(name, icon, title, menu)
        created_icons.append(fake)
        return fake

    tray_app = AmalgamTrayApp(
        app_url="http://127.0.0.1:8080",
        on_open_browser=lambda _url: (_ for _ in ()).throw(RuntimeError("browser fail")),
        on_backup_now=lambda: (_ for _ in ()).throw(RuntimeError("backup fail")),
        on_exit=lambda: (_ for _ in ()).throw(RuntimeError("exit fail")),
        icon_factory=fake_factory,
    )

    # До запуску трею сповіщення безпечно ігнорується
    tray_app.notify_critical("Критична зупинка", "Перевищено ліміт")

    tray_app.run()
    fake_icon = created_icons[0]

    tray_app.notify_critical("Аварія конвеєра", "Спрацював Circuit Breaker")
    assert fake_icon.notifications == [("Спрацював Circuit Breaker", "Аварія конвеєра")]

    fake_icon.notify_error = RuntimeError("notification subsystem unavailable")
    tray_app.notify_critical("Аварія конвеєра", "Повторне сповіщення")

    fake_icon.HAS_NOTIFICATION = False
    fake_icon.notify_error = None
    tray_app.notify_critical("Аварія конвеєра", "Не має викликатися")
    assert len(fake_icon.notifications) == 1

    # Помилки у callback-обробниках не повинні ламати вихід і зупинку трею
    fake_icon.menu.items[0](fake_icon)
    fake_icon.menu.items[1](fake_icon)
    fake_icon.menu.items[3](fake_icon)
    assert fake_icon.stop_called is True


def test_run_desktop_runtime_threading_and_lifecycle() -> None:
    lifecycle_events: list[str] = []
    server_started = threading.Event()
    server_thread_holder: dict[str, Any] = {}

    def start_scheduler_fn() -> None:
        lifecycle_events.append("scheduler_start")

    def stop_scheduler_fn() -> None:
        lifecycle_events.append("scheduler_stop")

    def start_server_fn() -> None:
        server_thread_holder["thread"] = threading.current_thread()
        lifecycle_events.append("server_start")
        server_started.set()

    class BlockingTrayApp(AmalgamTrayApp):
        def run(self, *, detached: bool = False) -> None:
            lifecycle_events.append(f"tray_run:{detached}")
            assert server_started.wait(timeout=2.0)

    tray_app = BlockingTrayApp(
        app_url="http://127.0.0.1:8080",
        icon_factory=FakeTrayIcon,
    )

    returned_thread = run_desktop_runtime(
        start_server_fn=start_server_fn,
        start_scheduler_fn=start_scheduler_fn,
        stop_scheduler_fn=stop_scheduler_fn,
        tray_app=tray_app,
        detached_tray=False,
    )
    returned_thread.join(timeout=2.0)

    captured_thread = server_thread_holder["thread"]
    assert captured_thread is returned_thread
    assert captured_thread is not threading.main_thread()
    assert returned_thread.daemon is True
    assert returned_thread.name == "amalgam-web-ui"
    assert lifecycle_events[0] == "scheduler_start"
    assert "tray_run:False" in lifecycle_events
    assert lifecycle_events[-1] == "scheduler_stop"


def test_run_desktop_runtime_stops_scheduler_when_tray_raises() -> None:
    stopped = False

    def stop_scheduler_fn() -> None:
        nonlocal stopped
        stopped = True

    class FailingTrayApp(AmalgamTrayApp):
        def run(self, *, detached: bool = False) -> None:
            del detached
            raise RuntimeError("tray failure")

    tray_app = FailingTrayApp(
        app_url="http://127.0.0.1:8080",
        icon_factory=FakeTrayIcon,
    )

    with pytest.raises(RuntimeError, match="tray failure"):
        run_desktop_runtime(
            start_server_fn=lambda: None,
            start_scheduler_fn=lambda: None,
            stop_scheduler_fn=stop_scheduler_fn,
            tray_app=tray_app,
            detached_tray=False,
        )

    assert stopped is True
