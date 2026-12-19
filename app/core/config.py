"""Централізована конфігурація застосунку Amalgam на базі pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.exceptions import PathSecurityError

DEFAULT_BASE_DIR: Path = Path(__file__).resolve().parents[2]
MAX_UPLOAD_SIZE_BYTES: int = 50 * 1024 * 1024  # 50 МБ
DEFAULT_NVIDIA_NIM_API_BASE: str = "https://integrate.api.nvidia.com/v1"


def safe_resolve_path(
    base_dir: Path,
    target_path: Path | str,
    *,
    allow_base: bool = False,
) -> Path:
    """Канонізує шлях і гарантує, що він знаходиться всередині base_dir (CWE-22)."""
    raw_text = str(target_path)
    if "\x00" in raw_text or (not allow_base and not raw_text.strip()):
        raise PathSecurityError(f"Некоректний або порожній шлях: '{target_path}'.")

    try:
        resolved_base = base_dir.resolve()
        candidate = Path(target_path)
        resolved_target = (
            candidate.resolve()
            if candidate.is_absolute()
            else (resolved_base / candidate).resolve()
        )
    except (ValueError, OSError) as exc:
        raise PathSecurityError(f"Неможливо безпечно розв'язати шлях '{target_path}'.") from exc

    if not resolved_target.is_relative_to(resolved_base):
        raise PathSecurityError(
            f"Шлях '{target_path}' виходить за межі дозволеної директорії '{resolved_base}'."
        )
    if not allow_base and resolved_target == resolved_base:
        raise PathSecurityError(
            f"Шлях '{target_path}' не може вказувати безпосередньо на базову директорію."
        )
    return resolved_target


def _read_secret(secret: SecretStr | None) -> str | None:
    if secret is None:
        return None
    val = secret.get_secret_value().strip()
    return val or None


def _detect_provider_from_model(model: str) -> str:
    lowered = model.strip().lower()
    if "/" in lowered:
        prefix = lowered.split("/", 1)[0]
        if prefix in {"gemini", "google", "vertex_ai"}:
            return "gemini"
        if prefix in {"anthropic", "claude"}:
            return "anthropic"
        if prefix in {"openai", "azure"}:
            return "openai"
        if prefix == "openrouter":
            return "openrouter"
        if prefix in {"nvidia_nim", "nvidia"}:
            return "nvidia_nim"

    if lowered.startswith(("gemini", "models/gemini")):
        return "gemini"
    if lowered.startswith("claude"):
        return "anthropic"
    if lowered.startswith(("gpt-", "o1", "o3", "o4", "chatgpt")):
        return "openai"
    return "unknown"


def normalize_litellm_model_name(model: str) -> str:
    """Нормалізує назву моделі до формату провайдера LiteLLM (напр. nvidia/* -> nvidia_nim/*)."""
    cleaned = model.strip()
    if cleaned.lower().startswith("nvidia/"):
        return f"nvidia_nim/{cleaned}"
    return cleaned


class Settings(BaseSettings):
    """Налаштування застосунку Amalgam (12-Factor App)."""

    model_config = SettingsConfigDict(
        env_file=(DEFAULT_BASE_DIR / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Мережеві налаштування локального Web UI
    app_host: str = Field(default="127.0.0.1")
    app_port: int = Field(default=8080, ge=1, le=65535)

    # Директорії проєкту та журналювання
    base_dir: Path = Field(default=DEFAULT_BASE_DIR)
    data_dir: Path | None = Field(default=None)
    presets_dir: Path | None = Field(default=None)
    db_filename: str = Field(default="amalgam.db")
    log_filename: str = Field(default="amalgam.log")
    log_max_bytes: int = Field(default=5 * 1024 * 1024, gt=0)
    log_backup_count: int = Field(default=5, ge=1, le=20)

    # API-ключі LLM-провайдерів (SecretStr маскує значення у логах/repr)
    gemini_api_key: SecretStr | None = Field(default=None)
    anthropic_api_key: SecretStr | None = Field(default=None)
    openai_api_key: SecretStr | None = Field(default=None)
    openrouter_api_key: SecretStr | None = Field(default=None)
    nvidia_nim_api_key: SecretStr | None = Field(default=None)
    nvidia_nim_api_base: str = Field(default=DEFAULT_NVIDIA_NIM_API_BASE)

    # Обмеження безпеки, БД та ресурсів
    max_upload_size_bytes: int = Field(default=MAX_UPLOAD_SIZE_BYTES, gt=0)
    sqlite_busy_timeout_ms: int = Field(default=15_000, ge=1000)
    backup_retention_count: int = Field(default=5, ge=1)
    secondary_backup_dir: Path | None = Field(default=None)
    weekly_backup_retention_count: int = Field(default=4, ge=0)
    app_auth_token: SecretStr | None = Field(default=None)
    batch_http_timeout_seconds: float = Field(default=60.0, gt=0)

    # Параметри LLMGateway та Watchdog / Circuit Breaker
    llm_timeout_seconds: float = Field(default=120.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    llm_default_max_tokens: int = Field(default=8192, ge=1)
    nvidia_nim_min_request_interval_seconds: float = Field(default=3.0, ge=0.0, le=60.0)
    circuit_breaker_max_consecutive_failures: int = Field(default=3, ge=1)
    circuit_breaker_output_ratio_limit: float = Field(default=2.5, gt=1.0)
    circuit_breaker_max_ngram_repeats: int = Field(default=6, ge=2)
    circuit_breaker_token_budget_limit: int = Field(default=5_000_000, ge=1)

    @property
    def resolved_data_dir(self) -> Path:
        """Повертає абсолютний шлях до директорії даних (відносно base_dir для відносних шляхів)."""
        if self.data_dir is not None:
            candidate = self.data_dir
            return (candidate if candidate.is_absolute() else self.base_dir / candidate).resolve()
        return (self.base_dir / "data").resolve()

    @property
    def resolved_presets_dir(self) -> Path:
        """Повертає абсолютний шлях до директорії YAML-пресетів."""
        if self.presets_dir is not None:
            candidate = self.presets_dir
            return (candidate if candidate.is_absolute() else self.base_dir / candidate).resolve()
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
    def resolved_secondary_backup_dir(self) -> Path | None:
        """Повертає абсолютний шлях до вторинної директорії резервних копій або None."""
        if self.secondary_backup_dir is None:
            return None
        candidate = self.secondary_backup_dir
        return (candidate if candidate.is_absolute() else self.base_dir / candidate).resolve()

    @property
    def covers_dir(self) -> Path:
        """Директорія обкладинок книг."""
        return self.resolved_data_dir / "covers"

    @property
    def media_dir(self) -> Path:
        """Директорія витягнутих ілюстрацій."""
        return self.resolved_data_dir / "media"

    @property
    def chapters_dir(self) -> Path:
        """Директорія текстових файлів етапів глав (Оригінал / Чорновик / Фінал)."""
        return self.resolved_data_dir / "chapters"

    @property
    def logs_dir(self) -> Path:
        """Директорія централізованих файлів журналу роботи."""
        return self.resolved_data_dir / "logs"

    @property
    def log_file_path(self) -> Path:
        """Повертає безпечний абсолютний шлях до основного файлу логів."""
        return safe_resolve_path(self.logs_dir, self.log_filename)

    def resolve_provider_credentials(self, model: str) -> tuple[str | None, str | None]:
        """Повертає (api_key, api_base) для вказаної моделі з налаштувань .env."""
        provider = _detect_provider_from_model(model)
        if provider == "gemini":
            return _read_secret(self.gemini_api_key), None
        if provider == "anthropic":
            return _read_secret(self.anthropic_api_key), None
        if provider == "openai":
            return _read_secret(self.openai_api_key), None
        if provider == "openrouter":
            return _read_secret(self.openrouter_api_key), None
        if provider == "nvidia_nim":
            api_base = self.nvidia_nim_api_base.strip() or DEFAULT_NVIDIA_NIM_API_BASE
            return _read_secret(self.nvidia_nim_api_key), api_base
        return None, None

    def resolve_provider_min_interval_seconds(self, model: str) -> float:
        """Повертає мінімальний інтервал (throttling) між запитами для провайдера моделі."""
        if _detect_provider_from_model(model) == "nvidia_nim":
            return max(0.0, float(self.nvidia_nim_min_request_interval_seconds))
        return 0.0

    def ensure_directories(self) -> None:
        """Створює робочі директорії даних, якщо вони ще не існують."""
        for directory in (
            self.resolved_data_dir,
            self.backups_dir,
            self.covers_dir,
            self.media_dir,
            self.chapters_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Повертає кешований екземпляр налаштувань застосунку."""
    return Settings()
