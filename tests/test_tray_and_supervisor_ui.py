"""Модульні тести системного трею (pystray) та координатора десктопного runtime."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import pystray
import pytest
from nicegui import app as nicegui_app
from nicegui import ui
from PIL import Image

import main as main_module
from app.core.config import Settings
from app.db.session import create_db_engine, init_db
from app.db.session import reset_default_engine as real_reset_default_engine
from app.services.workspace_service import WorkspaceService
from app.ui import router as router_module
from app.ui import theme as theme_module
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


def test_tray_app_stop_idempotent_and_exit_safe_without_running_server() -> None:
    stop_calls: list[str] = []

    class CountingFakeIcon(FakeTrayIcon):
        def stop(self) -> None:
            stop_calls.append("stop")
            super().stop()

    tray_app = AmalgamTrayApp(
        app_url="http://127.0.0.1:8080",
        on_exit=nicegui_app.shutdown,
        icon_factory=CountingFakeIcon,
    )
    # Виклик stop() до run() безпечний
    tray_app.stop()
    assert stop_calls == []

    tray_app.run()
    # Виклик Вихід, коли Server.instance is None, не падає і зупиняє іконку лише раз
    tray_app._handle_exit()
    tray_app.stop()
    assert stop_calls == ["stop"]


def test_theme_css_tokens_and_controller_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ".amalgam-badge-info" in theme_module.AMALGAM_THEME_CSS
    assert "text-decoration: underline;" in theme_module.AMALGAM_THEME_CSS

    fake_general_storage: dict[str, Any] = {}

    class _FakeStorage:
        general = fake_general_storage

    monkeypatch.setattr(theme_module.app, "storage", _FakeStorage())

    class _FakeDarkMode:
        def __init__(self, value: bool | None = False) -> None:
            self.value = value

        def set_value(self, value: bool | None) -> None:
            self.value = value

    fake_dark: Any = _FakeDarkMode(value=False)
    controller = theme_module.ThemeController(fake_dark)
    setattr(fake_dark, theme_module._THEME_CONTROLLER_ATTR, controller)

    assert theme_module.get_theme_controller(None) is None
    assert theme_module.get_theme_controller(fake_dark) is controller

    seen_a: list[theme_module.ThemeMode] = []
    seen_b: list[theme_module.ThemeMode] = []

    def _failing_subscriber(_mode: theme_module.ThemeMode) -> None:
        raise RuntimeError("boom")

    theme_module.subscribe_theme_change(fake_dark, seen_a.append)
    theme_module.subscribe_theme_change(fake_dark, _failing_subscriber)
    theme_module.subscribe_theme_change(fake_dark, seen_b.append)

    theme_module.apply_theme_mode("dark", dark_mode=fake_dark)
    assert fake_dark.value is True
    assert theme_module.get_saved_theme_mode() == "dark"
    assert seen_a == ["dark"]
    assert seen_b == ["dark"]

    toggled = controller.toggle()
    assert toggled == "light"
    assert fake_dark.value is False
    assert seen_a == ["dark", "light"]
    assert seen_b == ["dark", "light"]


def test_run_web_ui_sets_storage_path_optional_port_and_deduplicates_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_runs: list[dict[str, Any]] = []

    monkeypatch.setattr(ui, "run", lambda **kwargs: captured_runs.append(kwargs))
    monkeypatch.setattr(router_module, "register_all_pages", lambda service=None: service)
    monkeypatch.delenv("NICEGUI_STORAGE_PATH", raising=False)
    monkeypatch.setattr(router_module.Storage, "path", router_module.Storage.path)

    original_handlers = list(getattr(nicegui_app, "_shutdown_handlers", []))
    monkeypatch.setattr(nicegui_app, "_shutdown_handlers", list(original_handlers))
    monkeypatch.setattr(router_module, "_REGISTERED_SHUTDOWN_HANDLER", None)

    def _shutdown_one() -> None:
        return None

    def _shutdown_two() -> None:
        return None

    storage_dir = tmp_path / "nicegui_data"
    router_module.run_web_ui(
        host="127.0.0.1",
        port=None,
        native=True,
        storage_path=storage_dir,
        on_shutdown=_shutdown_one,
    )
    assert os.environ["NICEGUI_STORAGE_PATH"] == str(storage_dir.resolve())
    assert storage_dir.is_dir()
    assert captured_runs[-1]["port"] is None
    assert captured_runs[-1]["native"] is True
    assert nicegui_app._shutdown_handlers.count(_shutdown_one) == 1

    router_module.run_web_ui(
        host="127.0.0.1",
        port=8088,
        native=False,
        storage_path=storage_dir,
        on_shutdown=_shutdown_two,
    )
    assert _shutdown_one not in nicegui_app._shutdown_handlers
    assert nicegui_app._shutdown_handlers.count(_shutdown_two) == 1
    assert captured_runs[-1]["port"] == 8088
    assert captured_runs[-1]["native"] is False


def test_main_modes_share_workspace_service_and_shutdown_cleanly(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(data_dir=tmp_data_dir, app_host="127.0.0.1", app_port=8123)
    engine = create_db_engine(settings.db_path)
    init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)
    engine.dispose()

    reset_calls: list[str] = []
    run_web_ui_calls: list[dict[str, Any]] = []
    logging_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(main_module, "get_settings", lambda: settings)
    monkeypatch.setattr(main_module, "init_db", lambda settings=None: None)
    monkeypatch.setattr(main_module, "reset_default_engine", lambda: reset_calls.append("reset"))
    monkeypatch.setattr(
        main_module.logging,
        "basicConfig",
        lambda **kwargs: logging_calls.append(kwargs),
    )

    class _FakeScheduler:
        def __init__(self, *, poll_batches_fn: Any, backup_db_fn: Any) -> None:
            self.poll_batches_fn = poll_batches_fn
            self.backup_db_fn = backup_db_fn
            self.started = False
            self.shutdown_calls = 0

        def start(self) -> None:
            self.started = True

        def shutdown(self, *, wait: bool = False) -> None:
            del wait
            self.shutdown_calls += 1

    created_schedulers: list[_FakeScheduler] = []

    def _fake_scheduler_cls(**kwargs: Any) -> _FakeScheduler:
        sched = _FakeScheduler(**kwargs)
        created_schedulers.append(sched)
        return sched

    monkeypatch.setattr(main_module, "AmalgamScheduler", _fake_scheduler_cls)
    monkeypatch.setattr(
        main_module,
        "run_web_ui",
        lambda **kwargs: run_web_ui_calls.append(kwargs),
    )

    try:
        # 1. --init-only налаштовує логування та скидає engine
        main_module.main(["--init-only"])
        assert len(logging_calls) == 1
        assert reset_calls == ["reset"]

        # 2. Native режим передає port=None і спільний WorkspaceService
        main_module._run_native_mode(settings, window_size=(1280, 860))
        native_call = run_web_ui_calls[-1]
        assert native_call["port"] is None
        assert native_call["native"] is True
        assert isinstance(native_call["service"], WorkspaceService)
        assert created_schedulers[-1].poll_batches_fn.__self__ is native_call["service"]
        assert created_schedulers[-1].backup_db_fn.__self__ is native_call["service"]
        assert created_schedulers[-1].shutdown_calls >= 1

        # 3. Tray режим передає on_exit=nicegui_app.shutdown і спільний WorkspaceService
        captured_tray_kwargs: list[dict[str, Any]] = []

        class _CapturingTrayApp(AmalgamTrayApp):
            def __init__(self, **kwargs: Any) -> None:
                captured_tray_kwargs.append(kwargs)
                super().__init__(icon_factory=FakeTrayIcon, **kwargs)

            def run(self, *, detached: bool = False) -> None:
                del detached
                return None

        monkeypatch.setattr(main_module, "AmalgamTrayApp", _CapturingTrayApp)
        main_module._run_tray_mode(settings)

        tray_call = run_web_ui_calls[-1]
        assert tray_call["port"] == 8123
        assert tray_call["native"] is False
        assert isinstance(tray_call["service"], WorkspaceService)
        assert captured_tray_kwargs[-1]["on_exit"] == nicegui_app.shutdown
        assert created_schedulers[-1].poll_batches_fn.__self__ is tray_call["service"]
        assert created_schedulers[-1].backup_db_fn.__self__ is tray_call["service"]
        assert created_schedulers[-1].shutdown_calls >= 1
        assert len(reset_calls) >= 3
    finally:
        for call in run_web_ui_calls:
            svc = call.get("service")
            if isinstance(svc, WorkspaceService):
                svc._engine.dispose()
        real_reset_default_engine()
