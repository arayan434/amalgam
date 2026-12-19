"""Архітектурний AST-захист шару app/ui та перевірка реєстрації маршрутів NiceGUI."""

from __future__ import annotations

import ast
import asyncio
import inspect
import io
from collections.abc import AsyncIterator, Coroutine
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from nicegui import app as nicegui_app
from nicegui import ui

import main as main_module
from app.core.config import Settings
from app.core.exceptions import AmalgamError
from app.db.models import ChapterStatus, GlossaryStatus
from app.db.session import create_db_engine, init_db
from app.services.workspace_service import (
    ChapterStageFileDTO,
    ChapterSummaryDTO,
    ProjectCardDTO,
    SupervisorFinding,
    WorkspaceService,
)
from app.ui import dashboard as dashboard_module
from app.ui import glossary_page as glossary_page_module
from app.ui import import_export as import_export_module
from app.ui import reader as reader_module
from app.ui import supervisor_page as supervisor_page_module
from app.ui import theme as theme_module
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

        glossary_routes = [
            route
            for route in nicegui_app.routes
            if getattr(route, "path", "") == "/project/{project_id}/glossary"
        ]
        assert glossary_routes
        glossary_endpoint = getattr(glossary_routes[-1], "endpoint", None)
        assert callable(glossary_endpoint)
        glossary_sig = inspect.signature(glossary_endpoint)
        assert "term_id" in glossary_sig.parameters
        assert glossary_sig.parameters["term_id"].default is None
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


def _drive_coro(coro: Coroutine[Any, Any, Any]) -> Any:
    """Кроково виконує корутину без створення системного event loop."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


def test_import_export_pre_read_upload_size_check_and_bounded_stream() -> None:
    class _OversizedFile:
        name = "too_big.txt"

        def size(self) -> int:
            return import_export_module.MAX_UPLOAD_BYTES + 1

        async def read(self) -> bytes:
            raise AssertionError("read() не повинен викликатися для занадто великого файлу")

        def iterate(self, *, chunk_size: int = 1024) -> AsyncIterator[bytes]:
            raise AssertionError("iterate() не повинен викликатися для занадто великого файлу")

    with pytest.raises(AmalgamError, match="50 МБ"):
        _drive_coro(import_export_module._read_upload_bytes_bounded(_OversizedFile()))

    class _OversizedStreamFile:
        name = "stream.txt"
        content = io.BytesIO(b"x" * 64)

        async def read(self) -> bytes:
            raise AssertionError("read() не повинен викликатися при перевищенні stream size")

    with pytest.raises(AmalgamError, match="50 МБ"):
        _drive_coro(
            import_export_module._read_upload_bytes_bounded(
                _OversizedStreamFile(),
                max_bytes=32,
            )
        )

    class _SpoofedSizeStreamFile:
        name = "spoofed.txt"

        def size(self) -> int:
            return 4

        def iterate(self, *, chunk_size: int = 1024) -> AsyncIterator[bytes]:
            async def _gen() -> AsyncIterator[bytes]:
                yield b"1234567890"
                yield b"1234567890"

            return _gen()

    with pytest.raises(AmalgamError, match="50 МБ"):
        _drive_coro(
            import_export_module._read_upload_bytes_bounded(
                _SpoofedSizeStreamFile(),
                max_bytes=16,
            )
        )

    class _ValidStreamFile:
        name = "book.txt"

        def size(self) -> int:
            return 10

        def iterate(self, *, chunk_size: int = 1024) -> AsyncIterator[bytes]:
            async def _gen() -> AsyncIterator[bytes]:
                yield b"hello "
                yield b"book"

            return _gen()

    payload = _drive_coro(
        import_export_module._read_upload_bytes_bounded(
            _ValidStreamFile(),
            max_bytes=64,
        )
    )
    assert payload == b"hello book"


def test_import_export_sanitize_upload_filename() -> None:
    assert import_export_module._sanitize_upload_filename("dir/novel.epub") == "novel.epub"
    with pytest.raises(AmalgamError):
        import_export_module._sanitize_upload_filename("malware.exe")
    with pytest.raises(AmalgamError):
        import_export_module._sanitize_upload_filename("..")


def test_supervisor_finding_deep_link_building() -> None:
    explicit = SupervisorFinding(
        category="test",
        severity="warning",
        title="Explicit",
        summary="Details",
        deep_link="/project/3/reader/7?paragraph=4",
    )
    assert supervisor_page_module._build_finding_deep_link(3, explicit) == (
        "/project/3/reader/7?paragraph=4"
    )

    term_finding = SupervisorFinding(
        category="glossary",
        severity="warning",
        title="Pending term",
        summary="Confirm term",
        suggested_action="confirm_term",
        term_id=19,
    )
    assert supervisor_page_module._build_finding_deep_link(3, term_finding) == (
        "/project/3/glossary?term_id=19"
    )

    reedit_finding = SupervisorFinding(
        category="translation",
        severity="critical",
        title="Bad paragraph",
        summary="Fix style",
        suggested_action="targeted_reedit",
        chapter_id=12,
        paragraph_index=5,
    )
    assert supervisor_page_module._build_finding_deep_link(3, reedit_finding) == (
        "/project/3/reader/12?paragraph=5"
    )


def test_glossary_helpers_and_async_offload_contracts() -> None:
    assert glossary_page_module._parse_aliases_csv(" Сатору , , Сенсей ") == [
        "Сатору",
        "Сенсей",
    ]
    assert glossary_page_module._parse_status_filter("all") is None
    assert glossary_page_module._parse_status_filter("confirmed") == GlossaryStatus.CONFIRMED
    assert (
        glossary_page_module._parse_status_filter("pending_review")
        == GlossaryStatus.PENDING_REVIEW
    )

    assert asyncio.iscoroutinefunction(glossary_page_module._handle_bulk_confirm)
    assert asyncio.iscoroutinefunction(glossary_page_module._handle_export_json)
    assert asyncio.iscoroutinefunction(glossary_page_module._open_affected_chapters_dialog)
    assert asyncio.iscoroutinefunction(import_export_module._handle_upload_event)
    assert asyncio.iscoroutinefunction(import_export_module._handle_preview_click)
    assert asyncio.iscoroutinefunction(import_export_module._handle_commit_click)
    assert asyncio.iscoroutinefunction(import_export_module._handle_export_click)
    assert asyncio.iscoroutinefunction(import_export_module._handle_scrape_preview_click)
    assert asyncio.iscoroutinefunction(supervisor_page_module._resolve_event_and_refresh)
    assert asyncio.iscoroutinefunction(supervisor_page_module._handle_deep_audit_click)
    assert asyncio.iscoroutinefunction(supervisor_page_module._handle_unlock_breaker)


def test_reader_stage_matrix_filtering_and_file_stat_helpers() -> None:
    now = datetime.now(UTC)
    c1 = ChapterSummaryDTO(
        id=1,
        project_id=2,
        chapter_number=1,
        title="Пролог",
        status=ChapterStatus.EDITED,
        is_manually_edited=False,
        has_draft=True,
        has_final=True,
        char_count=37,
        updated_at=now,
        draft_char_count=75,
        final_char_count=75,
    )
    c3 = ChapterSummaryDTO(
        id=3,
        project_id=2,
        chapter_number=3,
        title="Підземелля тіней",
        status=ChapterStatus.TRANSLATED,
        is_manually_edited=True,
        has_draft=True,
        has_final=False,
        char_count=8200,
        updated_at=now,
        draft_char_count=16400,
        final_char_count=0,
    )

    assert [c.id for c in reader_module._filter_chapters([c1, c3], search_query="3")] == [3]
    assert [
        c.id
        for c in reader_module._filter_chapters(
            [c1, c3],
            status_filter=ChapterStatus.EDITED.value,
        )
    ] == [1]
    assert reader_module._format_char_hint(0) == "0 симв."
    assert reader_module._format_char_hint(16400) == "16 400 симв."

    stage_dto = ChapterStageFileDTO(
        chapter_id=3,
        project_id=2,
        chapter_number=3,
        chapter_title="Підземелля тіней",
        stage="draft",
        stage_label="Чорновик",
        text="Привіт світе",
        file_path=Path("chapter_0003_draft.txt"),
        char_count=12,
        word_count=2,
    )
    assert reader_module._format_stage_file_stats(stage_dto) == "12 симв. · 2 слів"


def test_pinned_project_persistence_helpers() -> None:
    previous = theme_module.get_pinned_project()
    try:
        theme_module.clear_pinned_project()
        assert theme_module.get_pinned_project() is None

        pinned = theme_module.set_pinned_project(7, "  Тестова книга  ")
        assert pinned == (7, "Тестова книга")
        assert theme_module.get_pinned_project() == (7, "Тестова книга")

        theme_module.clear_pinned_project_if_matches(99)
        assert theme_module.get_pinned_project() == (7, "Тестова книга")

        theme_module.clear_pinned_project_if_matches(7)
        assert theme_module.get_pinned_project() is None

        # Некоректні значення у сховищі безпечно ігноруються
        storage = nicegui_app.storage.general
        pin_key = theme_module.PINNED_PROJECT_STORAGE_KEY
        storage[pin_key] = "corrupted"
        assert theme_module.get_pinned_project() is None

        storage[pin_key] = {"id": True, "title": "X"}
        assert theme_module.get_pinned_project() is None

        storage[pin_key] = {"id": 0, "title": "X"}
        assert theme_module.get_pinned_project() is None

        storage[pin_key] = {"id": 4, "title": ""}
        assert theme_module.get_pinned_project() == (4, "Проєкт #4")
    finally:
        if previous is None:
            theme_module.clear_pinned_project()
        else:
            theme_module.set_pinned_project(previous[0], previous[1])


def test_dashboard_summarize_chapters_caption() -> None:
    now = datetime.now(UTC)
    chapters = [
        ChapterSummaryDTO(
            id=1,
            project_id=1,
            chapter_number=1,
            title="Глава 1",
            status=ChapterStatus.EDITED,
            is_manually_edited=False,
            has_draft=True,
            has_final=True,
            char_count=100,
            updated_at=now,
        ),
        ChapterSummaryDTO(
            id=2,
            project_id=1,
            chapter_number=2,
            title="Глава 2",
            status=ChapterStatus.TRANSLATED,
            is_manually_edited=False,
            has_draft=True,
            has_final=False,
            char_count=100,
            updated_at=now,
        ),
        ChapterSummaryDTO(
            id=3,
            project_id=1,
            chapter_number=3,
            title="Глава 3",
            status=ChapterStatus.ERROR,
            is_manually_edited=False,
            has_draft=False,
            has_final=False,
            char_count=100,
            updated_at=now,
        ),
        ChapterSummaryDTO(
            id=4,
            project_id=1,
            chapter_number=4,
            title="Глава 4",
            status=ChapterStatus.NEW,
            is_manually_edited=False,
            has_draft=False,
            has_final=False,
            char_count=100,
            updated_at=now,
        ),
    ]
    assert (
        dashboard_module._summarize_chapters_caption(chapters)
        == "Редаговано: 1 · Чорновиків: 1 · Помилок: 1"
    )


def _make_project_card(project_id: int, title: str) -> ProjectCardDTO:
    return ProjectCardDTO(
        id=project_id,
        title=title,
        author="",
        description="",
        language_preset_id=None,
        preset_name="Базовий",
        autopilot_mode=False,
        stage1_model="gemini/gemini-3.5-flash-lite",
        stage2_model="gemini/gemini-3.5-flash-lite",
        stage3_model="gemini/gemini-3.5-flash-lite",
        supervisor_model="gemini/gemini-3.5-flash-lite",
        circuit_breaker_tripped=False,
        total_chapters=0,
        edited_chapters=0,
        translated_chapters=0,
        error_chapters=0,
        progress_ratio=0.0,
        active_batches=0,
        total_cost_usd=0.0,
        total_input_tokens=0,
        total_cached_tokens=0,
        total_output_tokens=0,
        unresolved_critical_events=0,
    )


def test_supervisor_resolve_initial_audit_project_id() -> None:
    cards = [_make_project_card(10, "Книга A"), _make_project_card(20, "Книга B")]
    assert supervisor_page_module._resolve_initial_audit_project_id(20, cards, 10) == 20
    assert supervisor_page_module._resolve_initial_audit_project_id(None, cards, 20) == 20
    assert supervisor_page_module._resolve_initial_audit_project_id(None, cards, 999) == 10
    assert supervisor_page_module._resolve_initial_audit_project_id(None, [], 20) is None
    assert supervisor_page_module._normalize_event_level_filter("WARNING") == "WARNING"
    assert supervisor_page_module._normalize_event_level_filter("warning") == "WARNING"
    assert supervisor_page_module._normalize_event_level_filter("critical") == "CRITICAL"
    assert supervisor_page_module._normalize_event_level_filter("invalid") == "all"


def test_safe_notify_and_header_alerts_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []

    def _fake_notify(message: str, **kwargs: Any) -> None:
        if message == "raise_runtime":
            raise RuntimeError("The parent element this slot belongs to has been deleted.")
        calls.append((message, str(kwargs.get("type", ""))))

    monkeypatch.setattr(theme_module.ui, "notify", _fake_notify)

    class _Anchor:
        def __init__(self, *, is_deleted: bool) -> None:
            self.is_deleted = is_deleted

    theme_module.safe_notify(_Anchor(is_deleted=True), "ignored", type="negative")
    assert calls == []

    theme_module.safe_notify(None, "raise_runtime", type="negative")
    assert calls == []

    theme_module.safe_notify(_Anchor(is_deleted=False), "ok", type="positive")
    assert calls == [("ok", "positive")]

    previous = theme_module.get_header_alerts_provider()
    try:
        def _provider() -> tuple[int, int]:
            return (3, 1)

        theme_module.set_header_alerts_provider(_provider)
        assert theme_module.get_header_alerts_provider() is _provider
    finally:
        theme_module.set_header_alerts_provider(previous)


def test_theme_tokens_and_paginate_items_helper() -> None:
    css = theme_module.AMALGAM_THEME_CSS
    assert "--amalgam-accent: #1d4ed8;" in css
    assert "body.body--dark" in css
    dark_section = css.split("body.body--dark", maxsplit=1)[1]
    assert "--amalgam-accent:" in dark_section
    assert ".amalgam-code {" in css
    assert "var(--amalgam-surface-alt)" in css
    assert "var(--amalgam-border-subtle)" in css

    assert theme_module.paginate_items([], 1, 50) == ([], 1, 1)
    assert theme_module.paginate_items([1, 2, 3], 1, 50) == ([1, 2, 3], 1, 1)

    sample = list(range(1, 121))
    page1, cur1, total1 = theme_module.paginate_items(sample, 1, 50)
    assert (cur1, total1, len(page1), page1[0], page1[-1]) == (1, 3, 50, 1, 50)

    page3, cur3, total3 = theme_module.paginate_items(sample, 99, 50)
    assert (cur3, total3, len(page3), page3[0], page3[-1]) == (3, 3, 20, 101, 120)

    page_low, cur_low, _ = theme_module.paginate_items(sample, -5, 0)
    assert (cur_low, len(page_low), page_low[0]) == (1, 1, 1)


def test_reader_and_supervisor_reexports_after_split() -> None:
    for symbol in (
        "register_reader_page",
        "_filter_chapters",
        "_format_char_hint",
        "_format_stage_file_stats",
        "_paginate_items",
    ):
        assert callable(getattr(reader_module, symbol))

    for symbol in (
        "register_supervisor_page",
        "_build_finding_deep_link",
        "_resolve_event_and_refresh",
        "_handle_deep_audit_click",
        "_handle_unlock_breaker",
        "_resolve_initial_audit_project_id",
        "_normalize_event_level_filter",
    ):
        assert callable(getattr(supervisor_page_module, symbol))


def test_dark_mode_contrast_uses_accent_token_instead_of_primary() -> None:
    settings_src = (UI_DIR / "settings_page.py").read_text(encoding="utf-8")
    assert "text-[var(--amalgam-accent)]" in settings_src
    assert "text-[var(--amalgam-primary)]" not in settings_src

    dialogs_src = (UI_DIR / "reader_tools_dialogs.py").read_text(encoding="utf-8")
    assert "ring-[var(--amalgam-accent)]" in dialogs_src
    assert "border-[var(--amalgam-accent)]" in dialogs_src
    assert "ring-[var(--amalgam-primary)]" not in dialogs_src
    assert "border-[var(--amalgam-primary)]" not in dialogs_src
