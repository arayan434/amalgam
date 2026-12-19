"""Спільні фікстури pytest для модульних тестів Amalgam."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# Вимикаємо мережеве завантаження карти цін LiteLLM під час тестів.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
# Використовуємо dummy-бекенд pystray під час тестів у headless-середовищі.
os.environ.setdefault("PYSTRAY_BACKEND", "dummy")


@pytest.fixture()
def tmp_data_dir(tmp_path: Path) -> Path:
    """Повертає ізольовану тимчасову директорію для тестової БД та медіа."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir
