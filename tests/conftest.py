"""Спільні фікстури pytest для модульних тестів Amalgam."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture()
def tmp_data_dir(tmp_path: Path) -> Path:
    """Повертає ізольовану тимчасову директорію для тестової БД та медіа."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir
