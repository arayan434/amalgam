"""Ієрархія типізованих доменних винятків проєкту Amalgam."""

from __future__ import annotations


class AmalgamError(Exception):
    """Базовий доменний виняток застосунку Amalgam."""


class ConfigurationError(AmalgamError):
    """Помилка конфігурації або змінних середовища."""


class PathSecurityError(AmalgamError):
    """Спроба виходу за межі дозволеної директорії (CWE-22)."""


class DatabaseError(AmalgamError):
    """Помилка роботи з локальною базою даних SQLite."""


class LLMError(AmalgamError):
    """Базовий виняток шлюзу LLMGateway."""


class LLMProviderError(LLMError):
    """Помилка зв'язку, таймауту або некоректної відповіді провайдера LLM."""


class SafetyRefusalError(LLMError):
    """Зупинка через фільтр безпеки провайдера (Safety Refusal Halt)."""

    def __init__(
        self,
        message: str,
        *,
        finish_reason: str,
        model_name: str,
    ) -> None:
        super().__init__(message)
        self.finish_reason = finish_reason
        self.model_name = model_name


class CircuitBreakerError(LLMError):
    """Спрацювання сторожового механізму (Watchdog / Circuit Breaker)."""

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        project_id: int | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.project_id = project_id


class IngestionError(AmalgamError):
    """Базова помилка модуля імпорту Smart Ingestor."""


class FileSizeLimitError(IngestionError):
    """Перевищено максимально дозволений розмір файлу (50 МБ)."""


class UnsupportedFormatError(IngestionError):
    """Формат вхідного файлу не підтримується."""


class EncodingError(IngestionError):
    """Неможливо декодувати вхідний файл у UTF-8 / Windows-1251."""


class InvalidRegexError(IngestionError):
    """Некоректний регулярний вираз користувача для нарізки глав."""


class PipelineError(AmalgamError):
    """Базова помилка триетапного конвеєра перекладу."""


class LLMOutputParseError(PipelineError):
    """Некоректний JSON або XML у відповіді LLM."""


class AnchorIntegrityError(PipelineError):
    """Втрачено або пошкоджено якір ілюстрації [[IMG:xxx]] після генерації."""

    def __init__(self, message: str, *, missing_anchors: tuple[str, ...]) -> None:
        super().__init__(message)
        self.missing_anchors = missing_anchors


class ManualEditProtectionError(PipelineError):
    """Спроба перезаписати главу з is_manually_edited=True без підтвердження."""


class GlossaryError(AmalgamError):
    """Помилка операцій із глосарієм (імпорт/експорт/дублікати)."""


class PresetNotFoundError(AmalgamError):
    """Запитаний мовний профіль не знайдено у базі даних."""


class ExportError(AmalgamError):
    """Помилка експорту книги (.epub, .fb2, .md, .txt)."""


class BackupError(AmalgamError):
    """Помилка створення або відновлення резервної копії SQLite WAL."""


class BatchError(AmalgamError):
    """Помилка відправлення, опитування або обробки Batch API."""


class SupervisorError(AmalgamError):
    """Помилка аудиту або формування звіту AI-Супервізора."""


class ScraperError(IngestionError):
    """Помилка валідації URL, SSRF-захисту, HTTP або CSS-селектора веб-парсера."""
