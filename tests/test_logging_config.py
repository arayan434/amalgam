"""Тести централізованого логування, ротації, маскування секретів та доступу до журналу."""

from __future__ import annotations

import logging
import os
import subprocess
import warnings
from pathlib import Path

import pytest
from pydantic import SecretStr

from app.core import logging_config
from app.core.config import Settings
from app.core.exceptions import PathSecurityError
from app.db.session import create_db_engine, init_db
from app.services.workspace_service import WorkspaceService


def test_settings_log_paths_and_traversal_guard(tmp_data_dir: Path) -> None:
    settings = Settings(data_dir=tmp_data_dir)
    assert settings.logs_dir == (tmp_data_dir / "logs").resolve()
    assert settings.log_file_path == (tmp_data_dir / "logs" / "amalgam.log").resolve()

    settings.ensure_directories()
    assert settings.logs_dir.is_dir()

    evil = Settings(data_dir=tmp_data_dir, log_filename="../escape.log")
    with pytest.raises(PathSecurityError):
        _ = evil.log_file_path


def test_redact_secrets_and_formatter_mask_messages_and_tracebacks() -> None:
    fake_gemini = "AIzaSyFakeKeyValueForUnitTests12345"
    fake_openai = "sk-proj-UnitTestSecretKey987654321"
    raw = (
        f"GET https://generativelanguage.googleapis.com/v1/models?key={fake_gemini} "
        f"Authorization: Bearer {fake_openai} api_key=my_secret_value"
    )
    masked = logging_config.redact_secrets(raw, extra_secrets=[fake_gemini, fake_openai])
    assert fake_gemini not in masked
    assert fake_openai not in masked
    assert "my_secret_value" not in masked
    assert "[REDACTED]" in masked

    formatter = logging_config.RedactingFormatter(extra_secrets=[fake_gemini])
    try:
        raise RuntimeError(f"Connection failed with key {fake_gemini}")
    except RuntimeError as exc:
        record = logging.LogRecord(
            name="test.redaction",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="Error token=%s",
            args=("super_secret_token",),
            exc_info=(type(exc), exc, exc.__traceback__),
        )
    formatted = formatter.format(record)
    assert fake_gemini not in formatted
    assert "super_secret_token" not in formatted
    assert "[REDACTED]" in formatted


def test_configure_logging_writes_rotates_and_captures_third_party_and_warnings(
    tmp_data_dir: Path,
) -> None:
    root_logger = logging.getLogger()
    saved_handlers = list(root_logger.handlers)
    saved_level = root_logger.level
    fake_key = "AIzaSyTestSecretKeyForLogFile12345"
    settings = Settings(
        data_dir=tmp_data_dir,
        gemini_api_key=SecretStr(fake_key),
        log_max_bytes=512,
        log_backup_count=10,
    )

    try:
        log_path = logging_config.configure_logging(
            settings,
            install_hooks=False,
        )
        assert log_path == settings.log_file_path

        app_logger = logging.getLogger("app.test_central")
        app_logger.info("Тестовий запис із секретом %s", fake_key)

        ext_logger = logging.getLogger("nicegui")
        assert ext_logger.propagate is True
        ext_logger.warning("Попередження NiceGUI для централізованого файлу")

        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.warn("Тестове попередження Python", UserWarning, stacklevel=2)

        for idx in range(15):
            app_logger.info("Рядок для перевірки ротації журналу #%02d %s", idx, "x" * 60)

        logging_config._close_active_file_handler()

        assert log_path.is_file()
        assert logging_config.count_rotated_log_files(log_path) >= 2

        all_text = "\n".join(
            p.read_text(encoding="utf-8")
            for p in settings.logs_dir.iterdir()
            if p.is_file()
        )
        assert "Попередження NiceGUI для централізованого файлу" in all_text
        assert "Тестове попередження Python" in all_text
        assert fake_key not in all_text
        assert "[REDACTED]" in all_text
    finally:
        logging_config._close_active_file_handler()
        root_logger.handlers.clear()
        root_logger.handlers.extend(saved_handlers)
        root_logger.setLevel(saved_level)
        logging.captureWarnings(False)


def test_read_log_tail_handles_bounds_and_redaction(tmp_data_dir: Path) -> None:
    log_path = tmp_data_dir / "logs" / "amalgam.log"
    assert logging_config.read_log_tail(log_path) == []

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")
    assert logging_config.read_log_tail(log_path) == []

    lines = [f"line-{i:03d} payload={'a' * 20}" for i in range(40)]
    lines.append("line-040 api_key=AIzaSyTailLeak987654321")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tail = logging_config.read_log_tail(log_path, max_lines=5, max_bytes=300)
    assert len(tail) == 5
    assert tail[-1].startswith("line-040")
    assert "AIzaSyTailLeak987654321" not in tail[-1]
    assert "[REDACTED]" in tail[-1]


def test_workspace_service_log_status_and_system_open(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(data_dir=tmp_data_dir)
    engine = create_db_engine(settings.db_path)
    try:
        init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)
        service = WorkspaceService(engine=engine, settings=settings)

        initial = service.get_log_file_status()
        assert initial.log_path == settings.log_file_path
        assert initial.exists is False
        assert initial.size_bytes == 0
        assert initial.recent_lines == ()

        opened_paths: list[str] = []
        if hasattr(os, "startfile"):
            monkeypatch.setattr(os, "startfile", lambda p: opened_paths.append(p))
        else:
            monkeypatch.setattr(
                subprocess,
                "Popen",
                lambda args: opened_paths.append(str(args[-1])),
            )

        opened = service.open_log_file_in_system_editor()
        assert opened == settings.log_file_path
        assert opened.is_file()
        assert opened_paths == [str(settings.log_file_path)]

        settings.log_file_path.write_text("line1\nline2\n", encoding="utf-8")
        after = service.get_log_file_status(max_lines=10)
        assert after.exists is True
        assert after.size_bytes > 0
        assert after.rotated_count == 1
        assert after.recent_lines == ("line1", "line2")
    finally:
        engine.dispose()
