"""Моделі даних, переліки станів, абстрактний адаптер і спільні хелпери Batch API."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any

from app.core.exceptions import BatchError

SUPPORTED_BATCH_PROVIDERS: frozenset[str] = frozenset({"openai", "anthropic", "gemini"})
ACTIVE_BATCH_STATUSES: tuple[str, ...] = ("submitted", "in_progress")
VALID_STAGES: frozenset[str] = frozenset({"stage1", "stage2", "stage3"})

_TRAILING_INT_RE: re.Pattern[str] = re.compile(r"(\d+)$")
_CHUNK_CUSTOM_ID_RE: re.Pattern[str] = re.compile(r"(?:^|-)ch-(\d+)(?:__p(\d+)of(\d+))?$")
_SECRET_REDACT_RE: re.Pattern[str] = re.compile(
    r"(?:"
    r"sk-[A-Za-z0-9_-]{8,}"
    r"|AIza[A-Za-z0-9_-]{8,}"
    r"|nvapi-[A-Za-z0-9_-]{8,}"
    r"|Bearer\s+\S+"
    r"|authorization\s*:\s*(?:Bearer\s+|Basic\s+)?\S+"
    r"|(?:x-api-key|x-goog-api-key)\s*[:=]\s*\S+"
    r"|(?:api[_-]?key|token)\s*=\s*\S+"
    r")",
    re.IGNORECASE,
)

_ANTHROPIC_STOP_REASON_MAP: dict[str, str] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "refusal": "refusal",
}
_GEMINI_FINISH_REASON_MAP: dict[str, str] = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "safety",
    "RECITATION": "safety",
    "PROHIBITED_CONTENT": "safety",
    "BLOCKLIST": "safety",
    "SPII": "safety",
}
_GEMINI_STATE_MAP: dict[str, str] = {
    "BATCH_STATE_PENDING": "submitted",
    "BATCH_STATE_QUEUED": "submitted",
    "BATCH_STATE_RUNNING": "in_progress",
    "BATCH_STATE_SUCCEEDED": "completed",
    "BATCH_STATE_PARTIALLY_SUCCEEDED": "completed",
    "BATCH_STATE_FAILED": "failed",
    "BATCH_STATE_EXPIRED": "failed",
    "BATCH_STATE_CANCELLED": "cancelled",
    "JOB_STATE_PENDING": "submitted",
    "JOB_STATE_QUEUED": "submitted",
    "JOB_STATE_RUNNING": "in_progress",
    "JOB_STATE_SUCCEEDED": "completed",
    "JOB_STATE_PARTIALLY_SUCCEEDED": "completed",
    "JOB_STATE_FAILED": "failed",
    "JOB_STATE_EXPIRED": "failed",
    "JOB_STATE_CANCELLED": "cancelled",
}


class BatchStatus(StrEnum):
    """Життєвий цикл завдання асинхронного Batch API."""

    SUBMITTED = "submitted"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    PARTIAL_FAILURE = "partial_failure"
    PAUSED_CB = "paused_cb"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class BatchRequestItem:
    """Один запит у пакеті Batch API для конкретної глави."""

    custom_id: str
    chapter_id: int
    model: str
    messages: list[dict[str, Any]]
    max_tokens: int
    response_format: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class BatchItemResult:
    """Результат обробки одного елемента Batch API."""

    custom_id: str
    chapter_id: int
    content: str
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    finish_reason: str = "stop"
    error: str | None = None


@dataclass(frozen=True, slots=True)
class BatchPollResult:
    """Агрегований статус і результати опитування пакетного завдання."""

    external_batch_id: str
    status: BatchStatus
    items: tuple[BatchItemResult, ...] = ()
    error_message: str = ""


@dataclass(frozen=True, slots=True)
class BatchJobDTO:
    """Незмінне представлення запису BatchJob для сервісів і UI."""

    id: int
    project_id: int
    provider: str
    external_batch_id: str
    stage: str
    chapter_ids: tuple[int, ...]
    status: str
    created_at: datetime


class BatchProviderAdapter(ABC):
    """Абстрактний транспортний адаптер для провайдерів Batch API."""

    @abstractmethod
    def submit(self, *, provider: str, requests: Sequence[BatchRequestItem]) -> str:
        """Надсилає пакет запитів та повертає зовнішній ідентифікатор batch."""

    @abstractmethod
    def poll(self, *, provider: str, external_batch_id: str) -> BatchPollResult:
        """Перевіряє статус пакетного завдання та завантажує результати за готовністю."""

    @abstractmethod
    def cancel(self, *, provider: str, external_batch_id: str) -> None:
        """Скасовує активне пакетне завдання на боці провайдера."""


def _as_dict(value: Any) -> dict[str, Any]:
    """Повертає value, якщо це dict, інакше порожній словник."""
    return value if isinstance(value, dict) else {}


def _redact_error_text(text: str, *, max_len: int = 500) -> str:
    """Маскує потенційні API-ключі/токени та обрізає повідомлення про помилку."""
    cleaned = _SECRET_REDACT_RE.sub("[REDACTED]", text.strip())
    if len(cleaned) > max_len:
        return f"{cleaned[: max_len - 3]}..."
    return cleaned


def _extract_chapter_and_chunk(custom_id: str) -> tuple[int, int | None, int | None]:
    """Витягує (chapter_id, chunk_index, total_chunks) із custom_id запиту."""
    cleaned = custom_id.strip()
    chunk_match = _CHUNK_CUSTOM_ID_RE.search(cleaned)
    if chunk_match is not None:
        chapter_id = int(chunk_match.group(1))
        if chunk_match.group(2) is not None and chunk_match.group(3) is not None:
            return chapter_id, int(chunk_match.group(2)), int(chunk_match.group(3))
        return chapter_id, None, None

    trailing_match = _TRAILING_INT_RE.search(cleaned)
    if trailing_match is not None:
        return int(trailing_match.group(1)), None, None
    return 0, None, None


def _extract_chapter_id(custom_id: str) -> int:
    """Витягує лише ідентифікатор глави з custom_id."""
    chapter_id, _, _ = _extract_chapter_and_chunk(custom_id)
    return chapter_id


def _normalize_gemini_model(model: str) -> str:
    """Нормалізує назву моделі Gemini до короткого ідентифікатора без префіксів."""
    cleaned = model.strip()
    lowered = cleaned.lower()
    for prefix in ("gemini/", "google/", "vertex_ai/"):
        if lowered.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
            lowered = cleaned.lower()
            break
    if lowered.startswith("models/"):
        cleaned = cleaned[len("models/") :].strip()
    return cleaned


def _strip_provider_prefix(model: str, provider: str) -> str:
    """Прибирає префікс '<provider>/' із назви моделі."""
    cleaned = model.strip()
    prefix = f"{provider}/"
    if cleaned.lower().startswith(prefix):
        return cleaned[len(prefix) :]
    return cleaned


def _split_system_and_chat_messages(
    messages: Sequence[dict[str, Any]],
) -> tuple[str, list[dict[str, str]]]:
    """Відокремлює системний промпт від діалогових повідомлень user/assistant."""
    system_parts: list[str] = []
    chat_messages: list[dict[str, str]] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", ""))
        if role == "system":
            if content:
                system_parts.append(content)
            continue
        chat_messages.append({"role": role, "content": content})
    return "\n\n".join(system_parts), chat_messages


def _parse_jsonl(raw_text: str) -> list[dict[str, Any]]:
    """Безпечно розбирає JSONL-рядок у список словників."""
    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BatchError(
                f"Некоректний JSONL у рядку {line_no}: {exc}"
            ) from exc
        if isinstance(parsed, dict):
            records.append(parsed)
    return records
