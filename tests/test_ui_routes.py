"""Архітектурний AST-захист шару app/ui та перевірка реєстрації маршрутів NiceGUI."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
from nicegui import app as nicegui_app
from nicegui import ui

import main as main_module
from app.core.config import Settings
from app.db.session import create_db_engine, init_db
from app.services.workspace_service import WorkspaceService
from app.ui.router import (
    DEFAULT_WINDOW_SIZE,
    MIN_WINDOW_SIZE,
    configure_native_window,
    register_all_pages,
    run_web_ui,
)

UI_DIR: Path = Path(__file__).resolve().parents[1] / "app" / "ui"

FORBIDDEN_UI_IMPORTS: frozenset[str] = frozenset(
    {
        "sqlmodel",
        "sqlalchemy",
        "sqlite3",
        "litellm",
        "defusedxml",
        "app.db.session",
    }
)


def _is_emoji_codepoint(ch: str) -> bool:
    code = ord(ch)
    return (
        0x1F300 <= code <= 0x1FAFF
        or 0x2600 <= code <= 0x27BF
        or code in {0xFE0F, 0x200D}
    )


def test_ui_layer_obeys_architecture_and_zero_emoji_rules() -> None:
    ui_files = sorted(UI_DIR.glob("*.py"))
    assert ui_files, "Очікувалися модулі в app/ui/."

    for file_path in ui_files:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert alias.name not in FORBIDDEN_UI_IMPORTS, (
                        f"Заборонений імпорт '{alias.name}' у {file_path.name}"
                    )
                    assert root_mod not in FORBIDDEN_UI_IMPORTS, (
                        f"Заборонений імпорт '{root_mod}' у {file_path.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                assert node.module not in FORBIDDEN_UI_IMPORTS, (
                    f"Заборонений імпорт '{node.module}' у {file_path.name}"
                )
                assert root_mod not in FORBIDDEN_UI_IMPORTS, (
                    f"Заборонений імпорт '{root_mod}' у {file_path.name}"
                )
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                forbidden_chars = [ch for ch in node.value if _is_emoji_codepoint(ch)]
                assert not forbidden_chars, (
                    f"Знайдено емодзі {forbidden_chars!r} у {file_path.name}"
                )


def test_register_all_pages_registers_expected_routes(tmp_data_dir: Path) -> None:
    settings = Settings(data_dir=tmp_data_dir)
    engine = create_db_engine(settings.db_path)
    try:
        init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)
        service = WorkspaceService(engine=engine, settings=settings)
        register_all_pages(service)

        registered_paths = {
            getattr(route, "path", "")
            for route in nicegui_app.routes
        }
        expected_paths = {
            "/",
            "/project/{project_id}",
            "/settings",
            "/project/{project_id}/settings",
            "/project/{project_id}/reader",
            "/project/{project_id}/reader/{chapter_id}",
            "/project/{project_id}/glossary",
            "/project/{project_id}/import",
            "/project/{project_id}/io",
            "/supervisor",
            "/project/{project_id}/supervisor",
        }
        assert expected_paths.issubset(registered_paths)
    finally:
        engine.dispose()


def test_native_window_configuration_and_run_web_ui(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _fake_ui_run(**kwargs: Any) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(ui, "run", _fake_ui_run)

    settings = Settings(data_dir=tmp_data_dir)
    engine = create_db_engine(settings.db_path)
    try:
        init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)
        service = WorkspaceService(engine=engine, settings=settings)

        configure_native_window()
        assert nicegui_app.native.window_args["resizable"] is True
        assert nicegui_app.native.window_args["min_size"] == MIN_WINDOW_SIZE
        assert nicegui_app.native.settings["ALLOW_DOWNLOADS"] is True

        run_web_ui(
            host="127.0.0.1",
            port=8080,
            native=True,
            window_size=DEFAULT_WINDOW_SIZE,
            service=service,
        )
        assert captured["native"] is True
        assert captured["show"] is False
        assert captured["window_size"] == DEFAULT_WINDOW_SIZE
        assert captured["language"] == "uk"
        assert captured["title"] == "Amalgam"
    finally:
        engine.dispose()


def test_main_cli_defaults_to_native_window_and_supports_init_only() -> None:
    default_args = main_module._parse_args([])
    assert default_args.init_only is False
    assert default_args.serve is False
    assert default_args.tray is False
    assert (default_args.width, default_args.height) == DEFAULT_WINDOW_SIZE

    init_args = main_module._parse_args(["--init-only"])
    assert init_args.init_only is True
