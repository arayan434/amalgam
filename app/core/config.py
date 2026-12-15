"""Централізована конфігурація застосунку Amalgam на базі pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.exceptions import PathSecurityError

DEFAULT_BASE_DIR: Path = Path(__file__).resolve().parents[2]
MAX_UPLOAD_SIZE_BYTES: int = 50 * 1024 * 1024  # 50 МБ


def safe_resolve_path(base_dir: Path, target_path: Path | str) -> Path:
    """Канонізує шлях і гарантує, що він знаходиться всередині base_dir (CWE-22)."""
    resolved_base = base_dir.resolve()
    candidate = Path(target_path)
    resolved_target = (
        candidate.resolve()
        if candidate.is_absolute()
        else (resolved_base / candidate).resolve()
    )
    if not resolved_target.is_relative_to(resolved_base):
        raise PathSecurityError(
            f"Шлях '{target_path}' виходить за межі дозволеної директорії '{resolved_base}'."
        )
    return resolved_target


class Settings(BaseSettings):
    """Налаштування застосунку Amalgam (12-Factor App)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Мережеві налаштування локального Web UI
    app_host: str = Field(default="127.0.0.1")
    app_port: int = Field(default=8080, ge=1, le=65535)

    # Директорії проєкту
    base_dir: Path = Field(default=DEFAULT_BASE_DIR)
    data_dir: Path | None = Field(default=None)
    presets_dir: Path | None = Field(default=None)
    db_filename: str = Field(default="amalgam.db")

    # API-ключі LLM-провайдерів (SecretStr маскує значення у логах/repr)
    gemini_api_key: SecretStr | None = Field(default=None)
    anthropic_api_key: SecretStr | None = Field(default=None)
    openai_api_key: SecretStr | None = Field(default=None)
    openrouter_api_key: SecretStr | None = Field(default=None)
    ollama_base_url: str = Field(default="http://localhost:11434")

    # Обмеження безпеки, БД та ресурсів
    max_upload_size_bytes: int = Field(default=MAX_UPLOAD_SIZE_BYTES, gt=0)
    sqlite_busy_timeout_ms: int = Field(default=15_000, ge=1000)
    backup_retention_count: int = Field(default=5, ge=1)

    # Параметри LLMGateway та Watchdog / Circuit Breaker
    llm_timeout_seconds: float = Field(default=120.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    llm_default_max_tokens: int = Field(default=8192, ge=1)
    circuit_breaker_max_consecutive_failures: int = Field(default=3, ge=1)
    circuit_breaker_output_ratio_limit: float = Field(default=2.5, gt=1.0)
    circuit_breaker_max_ngram_repeats: int = Field(default=6, ge=2)
    circuit_breaker_token_budget_limit: int = Field(default=5_000_000, ge=1)

    @property
    def resolved_data_dir(self) -> Path:
        """Повертає абсолютний шлях до директорії даних."""
        if self.data_dir is not None:
            return self.data_dir.resolve()
        return (self.base_dir / "data").resolve()

    @property
    def resolved_presets_dir(self) -> Path:
        """Повертає абсолютний шлях до директорії YAML-пресетів."""
        if self.presets_dir is not None:
            return self.presets_dir.resolve()
        return (self.base_dir / "presets").resolve()

    @property
    def db_path(self) -> Path:
        """Повертає абсолютний шлях до файлу SQLite БД."""
        return safe_resolve_path(self.resolved_data_dir, self.db_filename)

    @property
    def backups_dir(self) -> Path:
        """Директорія резервних копій БД."""
        return self.resolved_data_dir / "backups"

    @property
    def covers_dir(self) -> Path:
        """Директорія обкладинок книг."""
        return self.resolved_data_dir / "covers"

    @property
    def media_dir(self) -> Path:
        """Директорія витягнутих ілюстрацій."""
        return self.resolved_data_dir / "media"

    def ensure_directories(self) -> None:
        """Створює робочі директорії даних, якщо вони ще не існують."""
        for directory in (
            self.resolved_data_dir,
            self.backups_dir,
            self.covers_dir,
            self.media_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Повертає кешований екземпляр налаштувань застосунку."""
    return Settings()
