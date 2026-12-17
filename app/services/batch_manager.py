"""Асинхронний Batch API Manager (OpenAI, Anthropic, Gemini) та фоновий планувальник."""

from __future__ import annotations

import importlib
import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal, cast

import httpx
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from sqlalchemy import Engine, func
from sqlmodel import Session, col, select

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AnchorIntegrityError,
    BatchError,
    CircuitBreakerError,
    LLMOutputParseError,
)
from app.db.models import (
    ApiUsageLog,
    BatchJob,
    Chapter,
    ChapterRevision,
    ChapterStatus,
    EventLevel,
    LanguagePreset,
    Project,
    RevisionReason,
    RevisionStage,
    SystemEvent,
    utc_now,
)
from app.db.session import get_engine, get_session
from app.services.glossary import (
    ChronologyService,
    ExtractedTermInput,
    GlossaryService,
    PresetService,
)
from app.services.llm_gateway import SAFETY_FINISH_REASONS, LLMGateway
from app.services.pipeline import (
    DEFAULT_CHUNK_MAX_CHARS,
    DEFAULT_CHUNK_OVERLAP_PARAGRAPHS,
    FlagItem,
    FootnoteItem,
    _format_footnotes_prompt_xml,
    _load_existing_footnotes,
    _merge_stage3_summaries,
    _pair_chunks_for_stage3,
    _split_paragraphs,
    _wrap_xml_section,
    align_flags_to_paragraphs,
    build_stage1_response_format,
    parse_stage1_json,
    parse_stage2_xml,
    parse_stage3_xml,
    split_into_chunks,
    validate_media_anchors,
)

logger = logging.getLogger(__name__)

SUPPORTED_BATCH_PROVIDERS: frozenset[str] = frozenset({"openai", "anthropic", "gemini"})
_ACTIVE_BATCH_STATUSES: tuple[str, ...] = ("submitted", "in_progress")
_VALID_STAGES: frozenset[str] = frozenset({"stage1", "stage2", "stage3"})
_TRAILING_INT_RE: re.Pattern[str] = re.compile(r"(\d+)$")
_CHUNK_CUSTOM_ID_RE: re.Pattern[str] = re.compile(r"(?:^|-)ch-(\d+)(?:__p(\d+)of(\d+))?$")
_SECRET_REDACT_RE: re.Pattern[str] = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{8,}|Bearer\s+\S+)",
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
    return value if isinstance(value, dict) else {}


def _redact_error_text(text: str, *, max_len: int = 500) -> str:
    cleaned = _SECRET_REDACT_RE.sub("[REDACTED]", text.strip())
    if len(cleaned) > max_len:
        return f"{cleaned[: max_len - 3]}..."
    return cleaned


def _extract_chapter_and_chunk(custom_id: str) -> tuple[int, int | None, int | None]:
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
    chapter_id, _, _ = _extract_chapter_and_chunk(custom_id)
    return chapter_id


def _normalize_gemini_model(model: str) -> str:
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
    cleaned = model.strip()
    prefix = f"{provider}/"
    if cleaned.lower().startswith(prefix):
        return cleaned[len(prefix) :]
    return cleaned


def _split_system_and_chat_messages(
    messages: Sequence[dict[str, Any]],
) -> tuple[str, list[dict[str, str]]]:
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
    records: list[dict[str, Any]] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parsed = json.loads(line)
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


class HttpBatchAdapter(BatchProviderAdapter):
    """HTTP-адаптер Batch API на базі httpx для OpenAI, Anthropic та Gemini."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        timeout_seconds: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._timeout_seconds = timeout_seconds
        self._transport = transport

    def submit(self, *, provider: str, requests: Sequence[BatchRequestItem]) -> str:
        normalized = self._normalize_provider(provider)
        if not requests:
            raise BatchError("Список запитів Batch API не може бути порожнім.")
        api_key = self._resolve_api_key(normalized)

        with self._build_client() as client:
            if normalized == "openai":
                return self._submit_openai(client, api_key, requests)
            if normalized == "anthropic":
                return self._submit_anthropic(client, api_key, requests)
            return self._submit_gemini(client, api_key, requests)

    def poll(self, *, provider: str, external_batch_id: str) -> BatchPollResult:
        normalized = self._normalize_provider(provider)
        batch_id = external_batch_id.strip()
        if not batch_id:
            raise BatchError("Порожній external_batch_id для опитування Batch API.")
        api_key = self._resolve_api_key(normalized)

        with self._build_client() as client:
            if normalized == "openai":
                return self._poll_openai(client, api_key, batch_id)
            if normalized == "anthropic":
                return self._poll_anthropic(client, api_key, batch_id)
            return self._poll_gemini(client, api_key, batch_id)

    def cancel(self, *, provider: str, external_batch_id: str) -> None:
        normalized = self._normalize_provider(provider)
        batch_id = external_batch_id.strip()
        if not batch_id:
            raise BatchError("Порожній external_batch_id для скасування Batch API.")
        api_key = self._resolve_api_key(normalized)

        with self._build_client() as client:
            if normalized == "openai":
                self._request_json(
                    client,
                    "POST",
                    f"https://api.openai.com/v1/batches/{batch_id}/cancel",
                    provider=normalized,
                    headers=self._openai_headers(api_key),
                )
                return
            if normalized == "anthropic":
                self._request_json(
                    client,
                    "POST",
                    f"https://api.anthropic.com/v1/messages/batches/{batch_id}/cancel",
                    provider=normalized,
                    headers=self._anthropic_headers(api_key),
                )
                return
            gemini_path = batch_id if batch_id.startswith("batches/") else f"batches/{batch_id}"
            self._request_json(
                client,
                "POST",
                f"https://generativelanguage.googleapis.com/v1beta/{gemini_path}:cancel",
                provider=normalized,
                headers=self._gemini_headers(api_key),
            )

    def _build_client(self) -> httpx.Client:
        return httpx.Client(
            timeout=self._timeout_seconds,
            transport=self._transport,
            follow_redirects=True,
        )

    def _create_client(self) -> httpx.Client:
        return self._build_client()

    def _normalize_provider(self, provider: str) -> str:
        normalized = provider.strip().lower()
        if normalized not in SUPPORTED_BATCH_PROVIDERS:
            raise BatchError(
                f"Провайдер '{provider}' не підтримується для Batch API. "
                f"Доступні: {', '.join(sorted(SUPPORTED_BATCH_PROVIDERS))}."
            )
        return normalized

    def _resolve_api_key(self, provider: str) -> str:
        secret = getattr(self._settings, f"{provider}_api_key", None)
        value = secret.get_secret_value().strip() if secret is not None else ""
        if not value and self._transport is None:
            raise BatchError(
                f"Не налаштовано API-ключ для Batch-провайдера '{provider}'."
            )
        return value

    def _request(
        self,
        client: httpx.Client,
        method: str,
        url: str,
        *,
        provider: str,
        **kwargs: Any,
    ) -> httpx.Response:
        try:
            response = client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise BatchError(
                f"Мережевий збій під час звернення до Batch API '{provider}': {type(exc).__name__}."
            ) from exc

        if response.status_code < 200 or response.status_code >= 300:
            raise BatchError(
                f"Помилка Batch API провайдера '{provider}' (HTTP {response.status_code})."
            )
        return response

    def _request_json(
        self,
        client: httpx.Client,
        method: str,
        url: str,
        *,
        provider: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        response = self._request(client, method, url, provider=provider, **kwargs)
        try:
            payload = response.json()
        except ValueError as exc:
            raise BatchError(
                f"Некоректний JSON у відповіді Batch API '{provider}'."
            ) from exc
        if not isinstance(payload, dict):
            raise BatchError(f"Очікувався JSON-об'єкт у відповіді Batch API '{provider}'.")
        return payload

    @staticmethod
    def _openai_headers(api_key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {api_key}"}

    @staticmethod
    def _anthropic_headers(api_key: str) -> dict[str, str]:
        return {"x-api-key": api_key, "anthropic-version": "2023-06-01"}

    @staticmethod
    def _gemini_headers(api_key: str) -> dict[str, str]:
        return {"x-goog-api-key": api_key}

    def _submit_openai(
        self,
        client: httpx.Client,
        api_key: str,
        requests: Sequence[BatchRequestItem],
    ) -> str:
        lines: list[str] = []
        for item in requests:
            body: dict[str, Any] = {
                "model": _strip_provider_prefix(item.model, "openai"),
                "messages": item.messages,
                "max_tokens": item.max_tokens,
            }
            if item.response_format is not None:
                body["response_format"] = item.response_format
            lines.append(
                json.dumps(
                    {
                        "custom_id": item.custom_id,
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": body,
                    },
                    ensure_ascii=False,
                )
            )

        jsonl_bytes = "\n".join(lines).encode("utf-8")
        file_data = self._request_json(
            client,
            "POST",
            "https://api.openai.com/v1/files",
            provider="openai",
            headers=self._openai_headers(api_key),
            data={"purpose": "batch"},
            files={"file": ("batch_requests.jsonl", jsonl_bytes, "application/jsonl")},
        )
        input_file_id = str(file_data.get("id") or "").strip()
        if not input_file_id:
            raise BatchError("OpenAI Batch API не повернув 'id' завантаженого файлу.")

        batch_data = self._request_json(
            client,
            "POST",
            "https://api.openai.com/v1/batches",
            provider="openai",
            headers=self._openai_headers(api_key),
            json={
                "input_file_id": input_file_id,
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
            },
        )
        batch_id = str(batch_data.get("id") or "").strip()
        if not batch_id:
            raise BatchError("OpenAI Batch API не повернув ідентифікатор batch.")
        return batch_id

    def _poll_openai(
        self,
        client: httpx.Client,
        api_key: str,
        external_batch_id: str,
    ) -> BatchPollResult:
        headers = self._openai_headers(api_key)
        data = self._request_json(
            client,
            "GET",
            f"https://api.openai.com/v1/batches/{external_batch_id}",
            provider="openai",
            headers=headers,
        )
        raw_status = str(data.get("status") or "").strip().lower()
        status_map = {
            "validating": BatchStatus.SUBMITTED,
            "in_progress": BatchStatus.IN_PROGRESS,
            "finalizing": BatchStatus.IN_PROGRESS,
            "cancelling": BatchStatus.IN_PROGRESS,
            "completed": BatchStatus.COMPLETED,
            "failed": BatchStatus.FAILED,
            "expired": BatchStatus.FAILED,
            "cancelled": BatchStatus.CANCELLED,
        }
        status = status_map.get(raw_status, BatchStatus.IN_PROGRESS)
        if status != BatchStatus.COMPLETED:
            return BatchPollResult(
                external_batch_id=external_batch_id,
                status=status,
                error_message=self._extract_openai_error(data),
            )

        items: list[BatchItemResult] = []
        output_file_id = str(data.get("output_file_id") or "").strip()
        if output_file_id:
            file_resp = self._request(
                client,
                "GET",
                f"https://api.openai.com/v1/files/{output_file_id}/content",
                provider="openai",
                headers=headers,
            )
            items.extend(self._parse_openai_jsonl(file_resp.text))

        error_file_id = str(data.get("error_file_id") or "").strip()
        if error_file_id and error_file_id != output_file_id:
            err_resp = self._request(
                client,
                "GET",
                f"https://api.openai.com/v1/files/{error_file_id}/content",
                provider="openai",
                headers=headers,
            )
            items.extend(self._parse_openai_jsonl(err_resp.text, force_error=True))

        return BatchPollResult(
            external_batch_id=external_batch_id,
            status=BatchStatus.COMPLETED,
            items=tuple(items),
        )

    @staticmethod
    def _extract_openai_error(data: dict[str, Any]) -> str:
        errors = data.get("errors")
        if not isinstance(errors, dict):
            return ""
        items = errors.get("data")
        if isinstance(items, list) and items and isinstance(items[0], dict):
            return _redact_error_text(str(items[0].get("message") or ""))
        return ""

    @staticmethod
    def _parse_openai_jsonl(
        raw_text: str,
        *,
        force_error: bool = False,
    ) -> list[BatchItemResult]:
        results: list[BatchItemResult] = []
        for entry in _parse_jsonl(raw_text):
            custom_id = str(entry.get("custom_id") or "")
            chapter_id = _extract_chapter_id(custom_id)
            err = entry.get("error")
            resp = entry.get("response")
            resp_dict = resp if isinstance(resp, dict) else {}
            status_code = int(resp_dict.get("status_code") or 200) if resp_dict else 500
            if err is not None or status_code < 200 or status_code >= 300 or force_error:
                body_obj = resp_dict.get("body")
                body_err = (
                    body_obj.get("error")
                    if isinstance(body_obj, dict)
                    else None
                )
                err_msg = ""
                if err is not None:
                    err_msg = str(err)
                elif isinstance(body_err, dict) and body_err.get("message"):
                    err_msg = f"HTTP {status_code}: {body_err.get('message')}"
                elif body_err is not None:
                    err_msg = f"HTTP {status_code}: {body_err}"
                elif status_code < 200 or status_code >= 300:
                    err_msg = f"HTTP {status_code}"
                else:
                    err_msg = "openai_batch_error"
                results.append(
                    BatchItemResult(
                        custom_id=custom_id,
                        chapter_id=chapter_id,
                        content="",
                        error=_redact_error_text(err_msg),
                    )
                )
                continue

            body = _as_dict(resp_dict.get("body"))
            choices = body.get("choices") or []
            first = _as_dict(choices[0]) if choices else {}
            message = _as_dict(first.get("message"))
            usage = _as_dict(body.get("usage"))
            details = _as_dict(usage.get("prompt_tokens_details"))
            results.append(
                BatchItemResult(
                    custom_id=custom_id,
                    chapter_id=chapter_id,
                    content=str(message.get("content") or ""),
                    input_tokens=int(usage.get("prompt_tokens") or 0),
                    cached_tokens=int(details.get("cached_tokens") or 0),
                    output_tokens=int(usage.get("completion_tokens") or 0),
                    finish_reason=str(first.get("finish_reason") or "stop"),
                )
            )
        return results

    def _submit_anthropic(
        self,
        client: httpx.Client,
        api_key: str,
        requests: Sequence[BatchRequestItem],
    ) -> str:
        payload_requests: list[dict[str, Any]] = []
        for item in requests:
            system_text, chat_messages = _split_system_and_chat_messages(item.messages)
            params: dict[str, Any] = {
                "model": _strip_provider_prefix(item.model, "anthropic"),
                "max_tokens": item.max_tokens,
                "messages": chat_messages,
            }
            if system_text:
                params["system"] = system_text
            payload_requests.append({"custom_id": item.custom_id, "params": params})

        data = self._request_json(
            client,
            "POST",
            "https://api.anthropic.com/v1/messages/batches",
            provider="anthropic",
            headers=self._anthropic_headers(api_key),
            json={"requests": payload_requests},
        )
        batch_id = str(data.get("id") or "").strip()
        if not batch_id:
            raise BatchError("Anthropic Batch API не повернув ідентифікатор batch.")
        return batch_id

    def _poll_anthropic(
        self,
        client: httpx.Client,
        api_key: str,
        external_batch_id: str,
    ) -> BatchPollResult:
        headers = self._anthropic_headers(api_key)
        data = self._request_json(
            client,
            "GET",
            f"https://api.anthropic.com/v1/messages/batches/{external_batch_id}",
            provider="anthropic",
            headers=headers,
        )
        proc_status = str(data.get("processing_status") or "").strip().lower()
        if proc_status in {"in_progress", "canceling"}:
            return BatchPollResult(
                external_batch_id=external_batch_id,
                status=BatchStatus.IN_PROGRESS,
            )
        if proc_status == "canceled":
            return BatchPollResult(
                external_batch_id=external_batch_id,
                status=BatchStatus.CANCELLED,
            )
        if proc_status != "ended":
            return BatchPollResult(
                external_batch_id=external_batch_id,
                status=BatchStatus.IN_PROGRESS,
            )

        counts = data.get("request_counts") or {}
        if (
            data.get("cancel_initiated_at")
            and int(counts.get("succeeded") or 0) == 0
            and int(counts.get("canceled") or 0) > 0
        ):
            return BatchPollResult(
                external_batch_id=external_batch_id,
                status=BatchStatus.CANCELLED,
            )

        items: list[BatchItemResult] = []
        results_url = str(data.get("results_url") or "").strip()
        if results_url:
            res_resp = self._request(
                client,
                "GET",
                results_url,
                provider="anthropic",
                headers=headers,
            )
            items = self._parse_anthropic_jsonl(res_resp.text)

        return BatchPollResult(
            external_batch_id=external_batch_id,
            status=BatchStatus.COMPLETED,
            items=tuple(items),
        )

    @staticmethod
    def _parse_anthropic_jsonl(raw_text: str) -> list[BatchItemResult]:
        results: list[BatchItemResult] = []
        for entry in _parse_jsonl(raw_text):
            custom_id = str(entry.get("custom_id") or "")
            chapter_id = _extract_chapter_id(custom_id)
            result = entry.get("result") or {}
            rtype = str(result.get("type") or "").strip().lower()
            if rtype != "succeeded":
                err_obj = result.get("error")
                results.append(
                    BatchItemResult(
                        custom_id=custom_id,
                        chapter_id=chapter_id,
                        content="",
                        error=_redact_error_text(
                            str(err_obj or rtype or "anthropic_batch_error")
                        ),
                    )
                )
                continue

            msg = result.get("message") or {}
            blocks = msg.get("content") or []
            text_parts = [
                str(block.get("text") or "")
                for block in blocks
                if isinstance(block, dict) and block.get("type", "text") == "text"
            ]
            stop_reason = str(msg.get("stop_reason") or "end_turn").strip().lower()
            finish_reason = _ANTHROPIC_STOP_REASON_MAP.get(stop_reason, stop_reason)
            usage = _as_dict(msg.get("usage"))
            raw_input = max(0, int(usage.get("input_tokens") or 0))
            cache_creation = max(0, int(usage.get("cache_creation_input_tokens") or 0))
            cache_read = max(0, int(usage.get("cache_read_input_tokens") or 0))
            results.append(
                BatchItemResult(
                    custom_id=custom_id,
                    chapter_id=chapter_id,
                    content="".join(text_parts),
                    input_tokens=raw_input + cache_creation + cache_read,
                    cached_tokens=cache_read,
                    output_tokens=max(0, int(usage.get("output_tokens") or 0)),
                    finish_reason=finish_reason,
                )
            )
        return results

    def _submit_gemini(
        self,
        client: httpx.Client,
        api_key: str,
        requests: Sequence[BatchRequestItem],
    ) -> str:
        model_name = _normalize_gemini_model(requests[0].model)
        inlined_requests: list[dict[str, Any]] = []
        for item in requests:
            system_text, chat_messages = _split_system_and_chat_messages(item.messages)
            contents = [
                {
                    "role": "model" if m["role"] == "assistant" else "user",
                    "parts": [{"text": m["content"]}],
                }
                for m in chat_messages
            ]
            gen_cfg: dict[str, Any] = {"maxOutputTokens": item.max_tokens}
            if item.response_format is not None:
                gen_cfg["responseMimeType"] = "application/json"
                schema = self._extract_response_json_schema(item.response_format)
                if schema is not None:
                    gen_cfg["responseJsonSchema"] = schema

            inner_req: dict[str, Any] = {
                "contents": contents,
                "generationConfig": gen_cfg,
            }
            if system_text:
                inner_req["system_instruction"] = {"parts": [{"text": system_text}]}
            inlined_requests.append(
                {
                    "request": inner_req,
                    "metadata": {"key": item.custom_id},
                }
            )

        data = self._request_json(
            client,
            "POST",
            f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:batchGenerateContent",
            provider="gemini",
            headers=self._gemini_headers(api_key),
            json={
                "batch": {
                    "display_name": f"amalgam-{requests[0].custom_id}",
                    "input_config": {"requests": {"requests": inlined_requests}},
                }
            },
        )
        batch_name = str(data.get("name") or "").strip()
        if not batch_name:
            raise BatchError("Gemini Batch API не повернув поле 'name'.")
        return batch_name

    @staticmethod
    def _extract_response_json_schema(response_format: dict[str, Any]) -> dict[str, Any] | None:
        json_schema_block = response_format.get("json_schema")
        if isinstance(json_schema_block, dict):
            nested_schema = json_schema_block.get("schema")
            if isinstance(nested_schema, dict):
                return nested_schema
        direct_schema = response_format.get("schema")
        if isinstance(direct_schema, dict):
            return direct_schema
        return None

    def _poll_gemini(
        self,
        client: httpx.Client,
        api_key: str,
        external_batch_id: str,
    ) -> BatchPollResult:
        path = (
            external_batch_id
            if external_batch_id.startswith("batches/")
            else f"batches/{external_batch_id}"
        )
        data = self._request_json(
            client,
            "GET",
            f"https://generativelanguage.googleapis.com/v1beta/{path}",
            provider="gemini",
            headers=self._gemini_headers(api_key),
        )
        metadata = _as_dict(data.get("metadata"))
        raw_state = str(metadata.get("state") or data.get("state") or "").strip().upper()
        if not raw_state and data.get("done") is True:
            raw_state = "BATCH_STATE_FAILED" if data.get("error") else "BATCH_STATE_SUCCEEDED"

        mapped = _GEMINI_STATE_MAP.get(raw_state, "in_progress")
        status = BatchStatus(mapped)
        if status != BatchStatus.COMPLETED:
            err_obj = data.get("error")
            err_msg = str(err_obj.get("message") if isinstance(err_obj, dict) else err_obj or "")
            return BatchPollResult(
                external_batch_id=external_batch_id,
                status=status,
                error_message=_redact_error_text(err_msg) if err_msg else "",
            )

        items = self._parse_gemini_inlined_responses(data)
        responses_file, errors_file = self._extract_gemini_output_files(data)
        if responses_file:
            resp_text = self._download_gemini_file(client, api_key, responses_file)
            items.extend(self._parse_gemini_jsonl(resp_text, is_error_file=False))
        if errors_file:
            err_text = self._download_gemini_file(client, api_key, errors_file)
            items.extend(self._parse_gemini_jsonl(err_text, is_error_file=True))

        return BatchPollResult(
            external_batch_id=external_batch_id,
            status=BatchStatus.COMPLETED,
            items=tuple(items),
        )

    def _download_gemini_file(
        self,
        client: httpx.Client,
        api_key: str,
        file_ref: str,
    ) -> str:
        cleaned = file_ref.strip().lstrip("/")
        if cleaned.startswith(("http://", "https://")):
            url = cleaned
        else:
            file_path = cleaned if cleaned.startswith("files/") else f"files/{cleaned}"
            url = (
                f"https://generativelanguage.googleapis.com/download/v1beta/"
                f"{file_path}:download?alt=media"
            )
        resp = self._request(
            client,
            "GET",
            url,
            provider="gemini",
            headers=self._gemini_headers(api_key),
        )
        return resp.text

    @staticmethod
    def _extract_gemini_output_files(data: dict[str, Any]) -> tuple[str, str]:
        metadata = _as_dict(data.get("metadata"))
        containers = [
            data.get("response"),
            data.get("dest"),
            data.get("output"),
            metadata.get("output"),
            data,
        ]
        responses_file = ""
        errors_file = ""
        for container in containers:
            if not isinstance(container, dict):
                continue
            if not responses_file:
                responses_file = str(
                    container.get("responsesFile") or container.get("responses_file") or ""
                ).strip()
            if not errors_file:
                errors_file = str(
                    container.get("errorsFile") or container.get("errors_file") or ""
                ).strip()
        return responses_file, errors_file

    @classmethod
    def _parse_gemini_jsonl(
        cls,
        raw_text: str,
        *,
        is_error_file: bool = False,
    ) -> list[BatchItemResult]:
        results: list[BatchItemResult] = []
        for entry in _parse_jsonl(raw_text):
            parsed = cls._parse_gemini_response_entry(entry, is_error_file=is_error_file)
            if parsed is not None:
                results.append(parsed)
        return results

    @classmethod
    def _parse_gemini_inlined_responses(cls, data: dict[str, Any]) -> list[BatchItemResult]:
        metadata = _as_dict(data.get("metadata"))
        response = _as_dict(data.get("response"))
        dest = _as_dict(data.get("dest"))
        data_output = _as_dict(data.get("output"))
        meta_output = _as_dict(metadata.get("output"))

        raw_list: list[Any] | None = None
        for candidate in (
            response.get("inlinedResponses"),
            dest.get("inlinedResponses"),
            data_output.get("inlinedResponses"),
            meta_output.get("inlinedResponses"),
            data.get("output"),
            metadata.get("output"),
        ):
            extracted: list[Any] | None = None
            if isinstance(candidate, dict):
                nested = candidate.get("inlinedResponses")
                if isinstance(nested, list):
                    extracted = nested
            elif isinstance(candidate, list):
                extracted = candidate
            if extracted is not None:
                if raw_list is None:
                    raw_list = extracted
                if extracted:
                    raw_list = extracted
                    break

        if not isinstance(raw_list, list):
            return []

        results: list[BatchItemResult] = []
        for entry in raw_list:
            if not isinstance(entry, dict):
                continue
            parsed = cls._parse_gemini_response_entry(entry, is_error_file=False)
            if parsed is not None:
                results.append(parsed)
        return results

    @staticmethod
    def _parse_gemini_response_entry(
        entry: dict[str, Any],
        *,
        is_error_file: bool = False,
    ) -> BatchItemResult | None:
        meta = _as_dict(entry.get("metadata"))
        custom_id = str(meta.get("key") or entry.get("key") or entry.get("custom_id") or "")
        chapter_id = _extract_chapter_id(custom_id)

        err_obj = entry.get("error")
        if err_obj is not None or (is_error_file and entry.get("response") is None):
            detail = err_obj or entry.get("status") or entry
            return BatchItemResult(
                custom_id=custom_id,
                chapter_id=chapter_id,
                content="",
                error=_redact_error_text(str(detail)),
            )

        resp_body = _as_dict(entry.get("response"))
        candidates = resp_body.get("candidates") or []
        if not candidates:
            prompt_feedback = resp_body.get("promptFeedback")
            block_reason = ""
            if isinstance(prompt_feedback, dict):
                block_reason = str(
                    prompt_feedback.get("blockReason")
                    or prompt_feedback.get("blockReasonMessage")
                    or ""
                ).strip()
            raw_finish = "SAFETY" if block_reason else "STOP"
            text = ""
        else:
            first = _as_dict(candidates[0])
            content_obj = _as_dict(first.get("content"))
            parts = content_obj.get("parts") or []
            text = "".join(
                str(part.get("text") or "")
                for part in parts
                if isinstance(part, dict)
            )
            raw_finish = str(first.get("finishReason") or "STOP").strip().upper()

        finish_reason = _GEMINI_FINISH_REASON_MAP.get(raw_finish, raw_finish.lower())
        usage = _as_dict(resp_body.get("usageMetadata"))
        return BatchItemResult(
            custom_id=custom_id,
            chapter_id=chapter_id,
            content=text,
            input_tokens=int(usage.get("promptTokenCount") or 0),
            cached_tokens=int(usage.get("cachedContentTokenCount") or 0),
            output_tokens=int(usage.get("candidatesTokenCount") or 0),
            finish_reason=finish_reason,
        )


class BatchManager:
    """Менеджер асинхронних Batch-завдань із відновленням після перезапуску."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        settings: Settings | None = None,
        adapter: BatchProviderAdapter | None = None,
        on_batch_completed: Callable[[int, int, tuple[int, ...]], None] | None = None,
        chunk_max_chars: int | None = None,
        chunk_overlap_paragraphs: int | None = None,
        supervisor_service: Any | None = None,
    ) -> None:
        if chunk_max_chars is not None and chunk_max_chars < 1:
            raise ValueError("chunk_max_chars має бути >= 1.")
        if chunk_overlap_paragraphs is not None and chunk_overlap_paragraphs < 0:
            raise ValueError("chunk_overlap_paragraphs має бути >= 0.")

        self._settings = settings or get_settings()
        self._engine = engine or get_engine(self._settings)
        self._adapter = adapter or HttpBatchAdapter(settings=self._settings)
        self._on_batch_completed = on_batch_completed
        self._chunk_max_chars = (
            DEFAULT_CHUNK_MAX_CHARS if chunk_max_chars is None else chunk_max_chars
        )
        self._chunk_overlap_paragraphs = (
            DEFAULT_CHUNK_OVERLAP_PARAGRAPHS
            if chunk_overlap_paragraphs is None
            else chunk_overlap_paragraphs
        )
        self._supervisor_service = supervisor_service
        self._llm_gateway = LLMGateway(engine=self._engine, settings=self._settings)
        self._glossary_service = GlossaryService(engine=self._engine, settings=self._settings)
        self._chronology_service = ChronologyService(engine=self._engine, settings=self._settings)
        self._preset_service = PresetService(engine=self._engine, settings=self._settings)

    def submit_batch(
        self,
        project_id: int,
        *,
        provider: str,
        stage: Literal["stage1", "stage2", "stage3"],
        chapter_ids: Sequence[int],
    ) -> BatchJobDTO:
        """Формує пакет запитів для обраного етапу та реєструє BatchJob у SQLite."""
        if stage not in _VALID_STAGES:
            raise BatchError(f"Невідомий етап для Batch API: '{stage}'.")
        normalized_provider = provider.strip().lower()
        if not normalized_provider:
            raise BatchError("Провайдер Batch API не може бути порожнім.")
        if not chapter_ids:
            raise BatchError("Перелік глав для Batch-завдання порожній.")

        project, preset, model = self._load_project_context(project_id, stage=stage)
        chapters = self._load_eligible_chapters(project_id, stage=stage, chapter_ids=chapter_ids)
        resolved_project_id = project.id if project.id is not None else project_id
        requests: list[BatchRequestItem] = []
        for chapter in chapters:
            requests.extend(
                self._build_chapter_requests(
                    project_id=resolved_project_id,
                    preset=preset,
                    model=model,
                    stage=stage,
                    chapter=chapter,
                )
            )

        external_batch_id = self._adapter.submit(provider=normalized_provider, requests=requests)
        if not external_batch_id or not external_batch_id.strip():
            raise BatchError("Адаптер Batch API повернув порожній external_batch_id.")

        eligible_ids = [ch.id for ch in chapters if ch.id is not None]
        with get_session(self._engine) as session:
            job = BatchJob(
                project_id=project_id,
                provider=normalized_provider,
                external_batch_id=external_batch_id.strip(),
                stage=stage,
                chapter_ids_json=json.dumps(eligible_ids),
                status=BatchStatus.SUBMITTED.value,
            )
            session.add(job)
            session.flush()
            session.refresh(job)
            return self._to_dto(job)

    def poll_active_batches(self) -> list[BatchJobDTO]:
        """Опитує всі активні Batch-завдання (submitted/in_progress) та застосовує результати."""
        with get_session(self._engine) as session:
            active_jobs = list(
                session.exec(
                    select(BatchJob)
                    .where(col(BatchJob.status).in_(_ACTIVE_BATCH_STATUSES))
                    .order_by(col(BatchJob.id).asc())
                ).all()
            )

        updated_dtos: list[BatchJobDTO] = []
        for job in active_jobs:
            job_id = job.id
            if job_id is None:
                continue
            try:
                poll_result = self._adapter.poll(
                    provider=job.provider,
                    external_batch_id=job.external_batch_id,
                )
            except BatchError as exc:
                logger.warning(
                    "Не вдалося опитати batch_job_id=%d (%s): %s",
                    job_id,
                    job.provider,
                    exc,
                )
                updated_dtos.append(self._to_dto(job))
                continue

            dto, completed_chapters = self._apply_poll_result(job_id, poll_result)
            if dto is None:
                continue
            updated_dtos.append(dto)
            if poll_result.status == BatchStatus.COMPLETED:
                self._dispatch_batch_completed(dto.project_id, dto.id, completed_chapters)

        return updated_dtos

    def list_batch_jobs(self, project_id: int | None = None) -> list[BatchJobDTO]:
        """Повертає перелік Batch-завдань (опційно відфільтрований за проєктом)."""
        with get_session(self._engine) as session:
            stmt = select(BatchJob)
            if project_id is not None:
                stmt = stmt.where(BatchJob.project_id == project_id)
            stmt = stmt.order_by(col(BatchJob.id).desc())
            jobs = list(session.exec(stmt).all())
        return [self._to_dto(job) for job in jobs]

    def cancel_batch(self, batch_job_id: int) -> BatchJobDTO:
        """Скасовує активне Batch-завдання у провайдера та фіксує статус у БД."""
        with get_session(self._engine) as session:
            job = session.get(BatchJob, batch_job_id)
            if job is None:
                raise BatchError(f"Batch-завдання з id={batch_job_id} не знайдено.")
            if job.status not in _ACTIVE_BATCH_STATUSES:
                raise BatchError(
                    f"Batch-завдання id={batch_job_id} уже в термінальному статусі '{job.status}'."
                )
            provider = job.provider
            external_batch_id = job.external_batch_id

        self._adapter.cancel(provider=provider, external_batch_id=external_batch_id)

        with get_session(self._engine) as session:
            job = session.get(BatchJob, batch_job_id)
            if job is None:
                raise BatchError(f"Batch-завдання з id={batch_job_id} не знайдено.")
            job.status = BatchStatus.CANCELLED.value
            session.add(job)
            session.add(
                SystemEvent(
                    project_id=job.project_id,
                    level=EventLevel.INFO,
                    category="batch_job",
                    message=(
                        f"Batch-завдання #{batch_job_id} ({job.provider}, {job.stage}) "
                        "скасовано користувачем."
                    ),
                )
            )
            session.flush()
            session.refresh(job)
            return self._to_dto(job)

    def _load_project_context(
        self,
        project_id: int,
        *,
        stage: Literal["stage1", "stage2", "stage3"],
    ) -> tuple[Project, LanguagePreset, str]:
        with get_session(self._engine) as session:
            project = session.get(Project, project_id)
        if project is None:
            raise BatchError(f"Проєкт id={project_id} не знайдено.")
        if project.circuit_breaker_tripped:
            raise CircuitBreakerError(
                "Конвеєр заблоковано сторожовим механізмом (Circuit Breaker).",
                reason="already_tripped",
                project_id=project_id,
            )

        model = str(getattr(project, f"{stage}_model", "") or "").strip()
        if not model:
            raise BatchError(
                f"Для проєкту id={project_id} не налаштовано модель для '{stage}'."
            )

        preset = (
            self._preset_service.get_preset(project.language_preset_id)
            if project.language_preset_id is not None
            else self._preset_service.get_preset_by_code("kr_ua")
        )
        return project, preset, model

    def _load_eligible_chapters(
        self,
        project_id: int,
        *,
        stage: Literal["stage1", "stage2", "stage3"],
        chapter_ids: Sequence[int],
    ) -> list[Chapter]:
        ordered_ids = list(dict.fromkeys(chapter_ids))
        with get_session(self._engine) as session:
            rows = list(
                session.exec(
                    select(Chapter)
                    .where(Chapter.project_id == project_id)
                    .where(col(Chapter.id).in_(ordered_ids))
                ).all()
            )
        by_id = {ch.id: ch for ch in rows if ch.id is not None}

        eligible: list[Chapter] = []
        for cid in ordered_ids:
            chapter = by_id.get(cid)
            if chapter is None or chapter.is_manually_edited:
                continue
            if stage == "stage3" and (not chapter.draft_text or not chapter.draft_text.strip()):
                continue
            eligible.append(chapter)

        if not eligible:
            raise BatchError(
                f"У проєкті id={project_id} немає жодної придатної глави для '{stage}'."
            )
        return eligible

    def _build_chapter_requests(
        self,
        *,
        project_id: int,
        preset: LanguagePreset,
        model: str,
        stage: Literal["stage1", "stage2", "stage3"],
        chapter: Chapter,
    ) -> list[BatchRequestItem]:
        if chapter.id is None:
            raise BatchError("Глава без id не може бути додана до Batch-пакета.")

        arcs = self._chronology_service.get_arc_summaries(
            project_id, before_chapter=chapter.chapter_number
        )
        arc_block = self._chronology_service.format_arc_summaries_block(arcs)
        static_prefix = self._preset_service.build_static_system_prefix(
            preset, stage=stage, arc_summaries_block=arc_block
        )

        recent = self._chronology_service.get_recent_chapter_summaries(
            project_id, before_chapter=chapter.chapter_number, window_size=15
        )
        chronology_block = self._chronology_service.format_recent_chronology_block(recent)
        chronology_xml = (
            chronology_block or "<recent_chronology>\n(попередніх глав немає)\n</recent_chronology>"
        )

        response_format = build_stage1_response_format() if stage == "stage1" else None
        if stage == "stage3":
            pairs = _pair_chunks_for_stage3(
                chapter.raw_text,
                chapter.draft_text or "",
                max_chars=self._chunk_max_chars,
                overlap_paragraphs=self._chunk_overlap_paragraphs,
            )
            footnotes_xml = _format_footnotes_prompt_xml(
                _load_existing_footnotes(chapter.footnotes_json)
            )
            total = len(pairs)
            items: list[BatchRequestItem] = []
            for idx, (raw_chunk, draft_chunk) in enumerate(pairs):
                glossary_query = (
                    f"{raw_chunk.overlap_context}\n{raw_chunk.text}"
                    if raw_chunk.overlap_context.strip()
                    else raw_chunk.text
                )
                terms = self._glossary_service.filter_for_text(project_id, glossary_query)
                glossary_block = self._glossary_service.format_glossary_prompt_block(terms)
                glossary_xml = glossary_block or "<glossary>\n(порожній)\n</glossary>"

                sections = [glossary_xml, chronology_xml]
                if footnotes_xml:
                    sections.append(footnotes_xml)
                if raw_chunk.overlap_context.strip():
                    sections.append(
                        _wrap_xml_section("overlap_context", raw_chunk.overlap_context.strip())
                    )
                sections.append(_wrap_xml_section("source_text", raw_chunk.text.strip()))
                if draft_chunk.overlap_context.strip():
                    sections.append(
                        _wrap_xml_section(
                            "draft_overlap_context", draft_chunk.overlap_context.strip()
                        )
                    )
                sections.append(_wrap_xml_section("draft_text", draft_chunk.text.strip()))
                custom_id = (
                    f"ch-{chapter.id}" if total == 1 else f"ch-{chapter.id}__p{idx}of{total}"
                )
                items.append(
                    BatchRequestItem(
                        custom_id=custom_id,
                        chapter_id=chapter.id,
                        model=model,
                        messages=[
                            {"role": "system", "content": static_prefix},
                            {"role": "user", "content": "\n\n".join(sections)},
                        ],
                        max_tokens=self._settings.llm_default_max_tokens,
                        response_format=None,
                    )
                )
            return items

        chunks = split_into_chunks(
            chapter.raw_text,
            max_chars=self._chunk_max_chars,
            overlap_paragraphs=self._chunk_overlap_paragraphs,
        )
        total = len(chunks)
        items = []
        for idx, chunk in enumerate(chunks):
            glossary_query = (
                f"{chunk.overlap_context}\n{chunk.text}"
                if chunk.overlap_context.strip()
                else chunk.text
            )
            terms = self._glossary_service.filter_for_text(project_id, glossary_query)
            glossary_block = self._glossary_service.format_glossary_prompt_block(terms)
            glossary_xml = glossary_block or "<glossary>\n(порожній)\n</glossary>"

            sections = [glossary_xml, chronology_xml]
            if chunk.overlap_context.strip():
                sections.append(
                    _wrap_xml_section("overlap_context", chunk.overlap_context.strip())
                )
            sections.append(_wrap_xml_section("source_text", chunk.text.strip()))
            custom_id = f"ch-{chapter.id}" if total == 1 else f"ch-{chapter.id}__p{idx}of{total}"
            items.append(
                BatchRequestItem(
                    custom_id=custom_id,
                    chapter_id=chapter.id,
                    model=model,
                    messages=[
                        {"role": "system", "content": static_prefix},
                        {"role": "user", "content": "\n\n".join(sections)},
                    ],
                    max_tokens=self._settings.llm_default_max_tokens,
                    response_format=response_format,
                )
            )
        return items

    def _apply_poll_result(
        self,
        job_id: int,
        poll_result: BatchPollResult,
    ) -> tuple[BatchJobDTO | None, tuple[int, ...]]:
        if poll_result.status in {BatchStatus.SUBMITTED, BatchStatus.IN_PROGRESS}:
            with get_session(self._engine) as session:
                job = session.get(BatchJob, job_id)
                if job is None:
                    logger.warning("BatchJob id=%d зник із БД під час оновлення статусу.", job_id)
                    return None, ()
                if job.status != poll_result.status.value:
                    job.status = poll_result.status.value
                    session.add(job)
                session.flush()
                session.refresh(job)
                return self._to_dto(job), ()

        if poll_result.status in {BatchStatus.FAILED, BatchStatus.CANCELLED}:
            with get_session(self._engine) as session:
                job = session.get(BatchJob, job_id)
                if job is None:
                    logger.warning("BatchJob id=%d зник із БД перед фіксацією помилки.", job_id)
                    return None, ()
                job.status = poll_result.status.value
                session.add(job)
                detail = _redact_error_text(poll_result.error_message) or "без додаткових деталей"
                session.add(
                    SystemEvent(
                        project_id=job.project_id,
                        level=EventLevel.WARNING,
                        category="batch_job",
                        message=(
                            f"Batch-завдання #{job_id} ({job.provider}, {job.stage}) "
                            f"завершилося зі статусом '{poll_result.status.value}': {detail}."
                        ),
                    )
                )
                session.flush()
                session.refresh(job)
                return self._to_dto(job), ()

        processed_ids = self._process_completed_items(job_id, poll_result.items)
        with get_session(self._engine) as session:
            job = session.get(BatchJob, job_id)
            if job is None:
                logger.warning("BatchJob id=%d зник із БД після обробки елементів.", job_id)
                return None, ()
            job.status = BatchStatus.COMPLETED.value
            session.add(job)
            session.flush()
            session.refresh(job)
            dto = self._to_dto(job)

        resolved_ids = tuple(dict.fromkeys(processed_ids)) or dto.chapter_ids
        return dto, resolved_ids

    def _process_completed_items(
        self,
        job_id: int,
        items: Sequence[BatchItemResult],
    ) -> list[int]:
        with get_session(self._engine) as session:
            job = session.get(BatchJob, job_id)
            if job is None:
                logger.warning(
                    "BatchJob id=%d не знайдено у БД під час обробки результатів.",
                    job_id,
                )
                return []
            project = session.get(Project, job.project_id)
            stage_model = (
                str(getattr(project, f"{job.stage}_model", "") or "").strip()
                if project is not None
                else ""
            )
            job_stage = job.stage
            project_id = job.project_id
            expected_chapter_ids = self._parse_chapter_ids_json(job.chapter_ids_json)

        grouped: dict[int, list[tuple[int | None, int | None, BatchItemResult]]] = {}
        unknown_items: list[BatchItemResult] = []
        for item in items:
            parsed_ch_id, chunk_idx, chunk_total = _extract_chapter_and_chunk(item.custom_id)
            chapter_id = item.chapter_id or parsed_ch_id
            if chapter_id <= 0:
                unknown_items.append(item)
                continue
            grouped.setdefault(chapter_id, []).append((chunk_idx, chunk_total, item))

        if unknown_items:
            with get_session(self._engine) as session:
                for unknown in unknown_items:
                    self._record_item_usage(
                        session=session,
                        project_id=project_id,
                        chapter_id=None,
                        stage=job_stage,
                        model_name=stage_model,
                        item=unknown,
                    )
                    session.add(
                        SystemEvent(
                            project_id=project_id,
                            level=EventLevel.WARNING,
                            category="batch_item_error",
                            message=(
                                "Отримано результат Batch для невідомої глави "
                                f"'{unknown.custom_id}'."
                            ),
                        )
                    )

        missing_chapters = [cid for cid in expected_chapter_ids if cid not in grouped]
        if missing_chapters:
            with get_session(self._engine) as session:
                for missing_cid in missing_chapters:
                    chapter = session.get(Chapter, missing_cid)
                    if (
                        chapter is not None
                        and chapter.project_id == project_id
                        and not chapter.is_manually_edited
                    ):
                        chapter.status = ChapterStatus.ERROR
                        chapter.updated_at = utc_now()
                        session.add(chapter)
                        session.add(
                            SystemEvent(
                                project_id=project_id,
                                chapter_id=missing_cid,
                                level=EventLevel.WARNING,
                                category="batch_item_error",
                                message=(
                                    f"Не отримано жодної частини результату Batch ({job_stage}) "
                                    f"для глави #{chapter.chapter_number}."
                                ),
                            )
                        )

        processed_ids: list[int] = []
        for chapter_id, chunk_entries in grouped.items():
            processed_ids.append(chapter_id)
            breaker_tripped = self._process_chapter_items(
                project_id=project_id,
                chapter_id=chapter_id,
                stage=job_stage,
                stage_model=stage_model,
                chunk_entries=chunk_entries,
            )
            if breaker_tripped:
                break
        return processed_ids

    @staticmethod
    def _validate_and_order_chunks(
        entries: Sequence[tuple[int | None, int | None, BatchItemResult]],
    ) -> tuple[list[BatchItemResult], str | None]:
        if not entries:
            return [], "порожній перелік частин"
        if len(entries) == 1 and entries[0][0] is None and entries[0][1] is None:
            return [entries[0][2]], None

        if any(idx is None or total is None for idx, total, _ in entries):
            return [], "змішані або неповні метадані частин (chunk metadata)"

        totals = {total for _, total, _ in entries if total is not None}
        if len(totals) != 1:
            return [], f"суперечлива кількість частин: {sorted(totals)}"
        expected_total = next(iter(totals))
        if expected_total < 1:
            return [], f"некоректна очікувана кількість частин: {expected_total}"

        ordered = sorted(entries, key=lambda pair: pair[0] if pair[0] is not None else -1)
        indices = [idx for idx, _, _ in ordered if idx is not None]
        if len(set(indices)) != len(indices):
            return [], f"виявлено дублікати індексів частин: {indices}"
        if indices != list(range(expected_total)) and indices != list(range(1, expected_total + 1)):
            return [], f"отримано неповні частини ({len(indices)} з {expected_total}): {indices}"
        return [item for _, _, item in ordered], None

    def _process_chapter_items(
        self,
        *,
        project_id: int,
        chapter_id: int,
        stage: str,
        stage_model: str,
        chunk_entries: Sequence[tuple[int | None, int | None, BatchItemResult]],
    ) -> bool:
        safety_item: BatchItemResult | None = None
        chapter_number = 0
        raw_text = ""

        with get_session(self._engine) as session:
            chapter = session.get(Chapter, chapter_id) if chapter_id > 0 else None
            valid_chapter_id = (
                chapter.id
                if chapter is not None and chapter.project_id == project_id
                else None
            )
            for _, _, item in chunk_entries:
                self._record_item_usage(
                    session=session,
                    project_id=project_id,
                    chapter_id=valid_chapter_id,
                    stage=stage,
                    model_name=stage_model,
                    item=item,
                )

            if chapter is None or valid_chapter_id is None:
                first_cid = chunk_entries[0][2].custom_id
                session.add(
                    SystemEvent(
                        project_id=project_id,
                        level=EventLevel.WARNING,
                        category="batch_item_error",
                        message=f"Отримано результат Batch для невідомої глави '{first_cid}'.",
                    )
                )
                return False

            chapter_number = chapter.chapter_number
            raw_text = chapter.raw_text

            for _, _, item in chunk_entries:
                if item.finish_reason.strip().lower() in SAFETY_FINISH_REASONS:
                    safety_item = item
                    break

            if safety_item is not None:
                chapter.status = ChapterStatus.ERROR
                chapter.updated_at = utc_now()
                session.add(chapter)
            else:
                error_item = next((item for _, _, item in chunk_entries if item.error), None)
                if error_item is not None:
                    chapter.status = ChapterStatus.ERROR
                    chapter.updated_at = utc_now()
                    session.add(chapter)
                    session.add(
                        SystemEvent(
                            project_id=project_id,
                            chapter_id=valid_chapter_id,
                            level=EventLevel.WARNING,
                            category="batch_item_error",
                            message=(
                                f"Помилка елемента Batch ({stage}) для глави "
                                f"#{chapter.chapter_number}: "
                                f"{_redact_error_text(error_item.error or '')}"
                            ),
                        )
                    )
                    return False

                if chapter.is_manually_edited:
                    session.add(
                        SystemEvent(
                            project_id=project_id,
                            chapter_id=valid_chapter_id,
                            level=EventLevel.WARNING,
                            category="manual_edit_protection",
                            message=(
                                f"Результат Batch ({stage}) для глави #{chapter.chapter_number} "
                                "пропущено через ручні правки (is_manually_edited=True)."
                            ),
                        )
                    )
                    return False

                ordered_items, validation_error = self._validate_and_order_chunks(chunk_entries)
                if validation_error is not None:
                    chapter.status = ChapterStatus.ERROR
                    chapter.updated_at = utc_now()
                    session.add(chapter)
                    session.add(
                        SystemEvent(
                            project_id=project_id,
                            chapter_id=valid_chapter_id,
                            level=EventLevel.WARNING,
                            category="batch_item_error",
                            message=(
                                f"Неповний набір частин Batch ({stage}) для глави "
                                f"#{chapter.chapter_number}: {validation_error}."
                            ),
                        )
                    )
                    return False

        if safety_item is not None:
            self._emit_event(
                project_id=project_id,
                chapter_id=valid_chapter_id,
                level=EventLevel.CRITICAL,
                category="safety_refusal",
                message=(
                    f"Відмова фільтра безпеки у Batch API ({stage}) "
                    f"для глави #{chapter_number} "
                    f"(finish_reason='{safety_item.finish_reason}')."
                ),
            )
            return False

        try:
            for ordered_item in ordered_items:
                self._llm_gateway.check_output_watchdog(
                    project_id=project_id,
                    chapter_id=valid_chapter_id,
                    content=ordered_item.content,
                    input_tokens=max(0, ordered_item.input_tokens),
                    output_tokens=max(0, ordered_item.output_tokens),
                    source_token_estimate=None,
                    stage=stage,
                )
        except CircuitBreakerError as exc:
            with get_session(self._engine) as session:
                ch_err = session.get(Chapter, valid_chapter_id)
                if ch_err is not None:
                    ch_err.status = ChapterStatus.ERROR
                    ch_err.updated_at = utc_now()
                    session.add(ch_err)
            if self._supervisor_service is not None:
                self._emit_event(
                    project_id=project_id,
                    chapter_id=valid_chapter_id,
                    level=EventLevel.CRITICAL,
                    category="circuit_breaker",
                    message=(
                        f"Сторожовий механізм зупинив Batch ({stage}) "
                        f"для глави #{chapter_number}: {exc}"
                    ),
                )
            logger.warning(
                "Watchdog зупинив Batch (%s) для project_id=%d chapter_id=%d: %s",
                stage,
                project_id,
                valid_chapter_id,
                exc,
            )
            return True

        self._parse_and_persist_chapter_chunks(
            project_id=project_id,
            chapter_id=valid_chapter_id,
            chapter_number=chapter_number,
            raw_text=raw_text,
            stage=stage,
            stage_model=stage_model,
            items=ordered_items,
        )
        return False

    def _parse_and_persist_chapter_chunks(
        self,
        *,
        project_id: int,
        chapter_id: int,
        chapter_number: int,
        raw_text: str,
        stage: str,
        stage_model: str,
        items: Sequence[BatchItemResult],
    ) -> None:
        critical_flags: list[FlagItem] = []
        try:
            if stage == "stage1":
                merged_terms, merged_summary, aligned_flags = self._reassemble_stage1(
                    raw_text=raw_text,
                    items=items,
                )
                self._glossary_service.upsert_extracted_terms(
                    project_id, chapter_number, merged_terms
                )
                with get_session(self._engine) as session:
                    chapter = session.get(Chapter, chapter_id)
                    if chapter is None:
                        self._handle_missing_chapter_on_persist(
                            session=session,
                            project_id=project_id,
                            chapter_id=chapter_id,
                            stage=stage,
                        )
                        return
                    chapter.chapter_summary = merged_summary
                    chapter.status = ChapterStatus.EXTRACTED
                    chapter.updated_at = utc_now()
                    session.add(chapter)
                critical_flags = [f for f in aligned_flags if f.level == "critical"]
            elif stage == "stage2":
                full_translation, aligned_flags = self._reassemble_stage2(
                    raw_text=raw_text,
                    items=items,
                )
                flags_json = json.dumps(
                    [f.model_dump() for f in aligned_flags], ensure_ascii=False
                )
                with get_session(self._engine) as session:
                    chapter = session.get(Chapter, chapter_id)
                    if chapter is None:
                        self._handle_missing_chapter_on_persist(
                            session=session,
                            project_id=project_id,
                            chapter_id=chapter_id,
                            stage=stage,
                        )
                        return
                    chapter.draft_text = full_translation
                    chapter.status = ChapterStatus.TRANSLATED
                    chapter.updated_at = utc_now()
                    session.add(chapter)
                    next_ver = self._next_revision_version(
                        session, chapter_id, RevisionStage.DRAFT
                    )
                    session.add(
                        ChapterRevision(
                            chapter_id=chapter_id,
                            stage=RevisionStage.DRAFT,
                            version_num=next_ver,
                            text_content=full_translation,
                            flags_json=flags_json,
                            model_name=stage_model,
                            change_reason=RevisionReason.INITIAL,
                        )
                    )
                critical_flags = [f for f in aligned_flags if f.level == "critical"]
            else:
                full_edited_text, footnotes, summary_update, aligned_flags = (
                    self._reassemble_stage3(raw_text=raw_text, items=items)
                )
                footnotes_json = json.dumps(
                    [fn.model_dump() for fn in footnotes], ensure_ascii=False
                )
                flags_json = json.dumps(
                    [fl.model_dump() for fl in aligned_flags], ensure_ascii=False
                )
                with get_session(self._engine) as session:
                    chapter = session.get(Chapter, chapter_id)
                    if chapter is None:
                        self._handle_missing_chapter_on_persist(
                            session=session,
                            project_id=project_id,
                            chapter_id=chapter_id,
                            stage=stage,
                        )
                        return
                    chapter.final_text = full_edited_text
                    chapter.footnotes_json = footnotes_json
                    if summary_update:
                        chapter.chapter_summary = summary_update
                    chapter.status = ChapterStatus.EDITED
                    chapter.updated_at = utc_now()
                    session.add(chapter)
                    next_ver = self._next_revision_version(
                        session, chapter_id, RevisionStage.FINAL
                    )
                    session.add(
                        ChapterRevision(
                            chapter_id=chapter_id,
                            stage=RevisionStage.FINAL,
                            version_num=next_ver,
                            text_content=full_edited_text,
                            footnotes_json=footnotes_json,
                            flags_json=flags_json,
                            model_name=stage_model,
                            change_reason=RevisionReason.INITIAL,
                        )
                    )
                critical_flags = [f for f in aligned_flags if f.level == "critical"]
        except (LLMOutputParseError, AnchorIntegrityError) as exc:
            with get_session(self._engine) as session:
                chapter = session.get(Chapter, chapter_id)
                if chapter is not None:
                    chapter.status = ChapterStatus.ERROR
                    chapter.updated_at = utc_now()
                    session.add(chapter)
                session.add(
                    SystemEvent(
                        project_id=project_id,
                        chapter_id=chapter_id,
                        level=EventLevel.WARNING,
                        category="batch_item_error",
                        message=(
                            f"Помилка валідації відповіді Batch ({stage}) для глави "
                            f"#{chapter_number}: {exc}"
                        ),
                    )
                )
            return

        for flag in critical_flags:
            self._emit_event(
                project_id=project_id,
                chapter_id=chapter_id,
                level=EventLevel.CRITICAL,
                category="pipeline_flag",
                message=(
                    f"[{stage}] Абзац {flag.paragraph_index}: "
                    f"{flag.explanation} (цитата: '{flag.quote}')"
                ),
            )

    def _reassemble_stage1(
        self,
        *,
        raw_text: str,
        items: Sequence[BatchItemResult],
    ) -> tuple[list[ExtractedTermInput], str, list[FlagItem]]:
        chunks = split_into_chunks(
            raw_text,
            max_chars=self._chunk_max_chars,
            overlap_paragraphs=self._chunk_overlap_paragraphs,
        )
        terms_by_key: dict[tuple[str, str], ExtractedTermInput] = {}
        summaries: list[str] = []
        shifted_flags: list[FlagItem] = []

        for idx, item in enumerate(items):
            s1 = parse_stage1_json(item.content)
            para_offset = (
                chunks[idx].start_paragraph_index
                if len(items) == len(chunks) and idx < len(chunks)
                else 0
            )
            for t in s1.terms:
                key = (t.original_term.strip().lower(), t.translated_term.strip().lower())
                existing = terms_by_key.get(key)
                if existing is None:
                    terms_by_key[key] = ExtractedTermInput(
                        original_term=t.original_term,
                        translated_term=t.translated_term,
                        aliases=tuple(t.aliases),
                        category=t.category,
                        gender_or_notes=t.gender_or_notes,
                    )
                else:
                    merged_aliases = tuple(
                        dict.fromkeys([*existing.aliases, *t.aliases])
                    )
                    terms_by_key[key] = ExtractedTermInput(
                        original_term=existing.original_term,
                        translated_term=existing.translated_term,
                        aliases=merged_aliases,
                        category=existing.category or t.category,
                        gender_or_notes=existing.gender_or_notes or t.gender_or_notes,
                    )
            if s1.chapter_summary.strip():
                summaries.append(s1.chapter_summary.strip())
            for flag in s1.flags:
                shifted_flags.append(
                    flag.model_copy(update={"paragraph_index": flag.paragraph_index + para_offset})
                )

        if len(summaries) == 1:
            merged_summary = summaries[0]
        else:
            merged_summary = _merge_stage3_summaries(summaries) or ""
        aligned_flags = align_flags_to_paragraphs(raw_text, shifted_flags)
        return list(terms_by_key.values()), merged_summary, aligned_flags

    def _reassemble_stage2(
        self,
        *,
        raw_text: str,
        items: Sequence[BatchItemResult],
    ) -> tuple[str, list[FlagItem]]:
        translation_parts: list[str] = []
        shifted_flags: list[FlagItem] = []
        para_offset = 0

        for item in items:
            s2 = parse_stage2_xml(item.content)
            part = s2.translation.strip()
            for flag in s2.flags:
                shifted_flags.append(
                    flag.model_copy(update={"paragraph_index": flag.paragraph_index + para_offset})
                )
            if part:
                translation_parts.append(part)
                para_offset += len(_split_paragraphs(part))

        full_translation = "\n\n".join(translation_parts)
        validate_media_anchors(raw_text, full_translation)
        aligned_flags = align_flags_to_paragraphs(full_translation, shifted_flags)
        return full_translation, aligned_flags

    def _reassemble_stage3(
        self,
        *,
        raw_text: str,
        items: Sequence[BatchItemResult],
    ) -> tuple[str, list[FootnoteItem], str | None, list[FlagItem]]:
        edited_parts: list[str] = []
        shifted_flags: list[FlagItem] = []
        footnotes_by_key: dict[tuple[str, str], FootnoteItem] = {}
        summary_parts: list[str] = []
        para_offset = 0

        for item in items:
            s3 = parse_stage3_xml(item.content)
            part = s3.edited_text.strip()
            for flag in s3.flags:
                shifted_flags.append(
                    flag.model_copy(update={"paragraph_index": flag.paragraph_index + para_offset})
                )
            if part:
                edited_parts.append(part)
                para_offset += len(_split_paragraphs(part))
            for fn in s3.footnotes:
                key = (fn.marker.strip(), fn.text.strip())
                if key not in footnotes_by_key:
                    footnotes_by_key[key] = fn
            if s3.summary_update and s3.summary_update.strip():
                summary_parts.append(s3.summary_update.strip())

        full_edited_text = "\n\n".join(edited_parts)
        validate_media_anchors(raw_text, full_edited_text)
        aligned_flags = align_flags_to_paragraphs(full_edited_text, shifted_flags)
        merged_summary = _merge_stage3_summaries(summary_parts)
        return full_edited_text, list(footnotes_by_key.values()), merged_summary, aligned_flags

    @staticmethod
    def _handle_missing_chapter_on_persist(
        *,
        session: Session,
        project_id: int,
        chapter_id: int,
        stage: str,
    ) -> None:
        logger.warning(
            "Глава id=%d (project_id=%d) зникла з БД перед збереженням результату Batch (%s).",
            chapter_id,
            project_id,
            stage,
        )
        session.add(
            SystemEvent(
                project_id=project_id,
                chapter_id=None,
                level=EventLevel.WARNING,
                category="batch_item_error",
                message=(
                    f"Не вдалося зберегти результат Batch ({stage}): "
                    f"главу id={chapter_id} не знайдено у БД."
                ),
            )
        )

    def _emit_event(
        self,
        *,
        project_id: int,
        chapter_id: int | None,
        level: EventLevel,
        category: str,
        message: str,
    ) -> None:
        if self._supervisor_service is not None and callable(
            getattr(self._supervisor_service, "record_event", None)
        ):
            self._supervisor_service.record_event(
                project_id=project_id,
                chapter_id=chapter_id,
                level=level,
                category=category,
                message=message,
            )
            return
        with get_session(self._engine) as session:
            session.add(
                SystemEvent(
                    project_id=project_id,
                    chapter_id=chapter_id,
                    level=level,
                    category=category,
                    message=message,
                )
            )

    @staticmethod
    def _record_item_usage(
        *,
        session: Session,
        project_id: int,
        chapter_id: int | None,
        stage: str,
        model_name: str,
        item: BatchItemResult,
    ) -> None:
        input_tokens = max(0, item.input_tokens)
        cached_tokens = max(0, item.cached_tokens)
        output_tokens = max(0, item.output_tokens)
        cost_usd = max(0.0, float(item.cost_usd))
        if (
            input_tokens <= 0
            and cached_tokens <= 0
            and output_tokens <= 0
            and cost_usd <= 0.0
        ):
            return

        if cost_usd <= 0.0 and model_name and (
            input_tokens > 0 or cached_tokens > 0 or output_tokens > 0
        ):
            cost_usd = max(
                0.0,
                LLMGateway.estimate_cost_usd(
                    model_name,
                    input_tokens,
                    cached_tokens,
                    output_tokens,
                    is_batch=True,
                ),
            )

        session.add(
            ApiUsageLog(
                project_id=project_id,
                chapter_id=chapter_id,
                stage=stage,
                model_name=model_name,
                input_tokens=input_tokens,
                cached_tokens=cached_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd,
            )
        )

    @staticmethod
    def _next_revision_version(
        session: Session,
        chapter_id: int,
        stage: RevisionStage,
    ) -> int:
        stmt = select(func.coalesce(func.max(ChapterRevision.version_num), 0)).where(
            ChapterRevision.chapter_id == chapter_id,
            ChapterRevision.stage == stage,
        )
        current_max = session.exec(stmt).one()
        return int(current_max or 0) + 1

    def _dispatch_batch_completed(
        self,
        project_id: int,
        batch_job_id: int,
        chapter_ids: tuple[int, ...],
    ) -> None:
        if self._on_batch_completed is not None:
            self._on_batch_completed(project_id, batch_job_id, chapter_ids)
            return

        if self._supervisor_service is not None:
            report_fn = getattr(self._supervisor_service, "generate_batch_mini_report", None)
            if callable(report_fn):
                try:
                    report_fn(
                        project_id=project_id,
                        batch_job_id=batch_job_id,
                        chapter_ids=chapter_ids,
                    )
                except Exception as exc:
                    logger.warning(
                        "Не вдалося сформувати міні-звіт AI-Супервізора для batch_job_id=%d: %s",
                        batch_job_id,
                        exc,
                    )
            return

        try:
            supervisor_mod = importlib.import_module("app.services.supervisor")
        except ModuleNotFoundError:
            return

        supervisor_cls = getattr(supervisor_mod, "AISupervisorService", None)
        if supervisor_cls is None:
            return
        try:
            supervisor = supervisor_cls(engine=self._engine, settings=self._settings)
            report_fn = getattr(supervisor, "generate_batch_mini_report", None)
            if callable(report_fn):
                report_fn(
                    project_id=project_id,
                    batch_job_id=batch_job_id,
                    chapter_ids=chapter_ids,
                )
        except Exception as exc:
            logger.warning(
                "Не вдалося сформувати міні-звіт AI-Супервізора для batch_job_id=%d: %s",
                batch_job_id,
                exc,
            )

    @staticmethod
    def _parse_chapter_ids_json(chapter_ids_json: str) -> tuple[int, ...]:
        try:
            raw_ids: Any = json.loads(chapter_ids_json)
        except (json.JSONDecodeError, TypeError):
            raw_ids = []
        return (
            tuple(
                int(item)
                for item in raw_ids
                if isinstance(item, int) and not isinstance(item, bool)
            )
            if isinstance(raw_ids, list)
            else ()
        )

    @classmethod
    def _to_dto(cls, job: BatchJob) -> BatchJobDTO:
        if job.id is None:
            raise BatchError("BatchJob не має первинного ключа id.")
        return BatchJobDTO(
            id=job.id,
            project_id=job.project_id,
            provider=job.provider,
            external_batch_id=job.external_batch_id,
            stage=job.stage,
            chapter_ids=cls._parse_chapter_ids_json(job.chapter_ids_json),
            status=job.status,
            created_at=job.created_at,
        )


class AmalgamScheduler:
    """Фоновий планувальник опитування Batch API та щоденного резервного копіювання WAL."""

    def __init__(
        self,
        *,
        poll_batches_fn: Callable[[], Any],
        backup_db_fn: Callable[[], Any],
        poll_interval_seconds: int = 60,
        backup_hour: int = 3,
        backup_minute: int = 0,
    ) -> None:
        if poll_interval_seconds < 1:
            raise ValueError("poll_interval_seconds має бути >= 1.")
        if not (0 <= backup_hour <= 23):
            raise ValueError("backup_hour має бути в діапазоні 0..23.")
        if not (0 <= backup_minute <= 59):
            raise ValueError("backup_minute має бути в діапазоні 0..59.")

        self._scheduler = BackgroundScheduler()
        self._scheduler.add_job(
            poll_batches_fn,
            trigger=IntervalTrigger(seconds=poll_interval_seconds),
            id="poll_active_batches",
            max_instances=1,
            coalesce=True,
            replace_existing=True,
        )
        self._scheduler.add_job(
            backup_db_fn,
            trigger=CronTrigger(hour=backup_hour, minute=backup_minute),
            id="daily_wal_backup",
            max_instances=1,
            coalesce=True,
            replace_existing=True,
        )

    def start(self) -> None:
        """Запускає фоновий планувальник (ідемпотентно, якщо вже активний)."""
        if not self.is_running:
            self._scheduler.start()

    def shutdown(self, *, wait: bool = False) -> None:
        """Зупиняє планувальник, якщо він запущений."""
        if self.is_running:
            self._scheduler.shutdown(wait=wait)

    @property
    def is_running(self) -> bool:
        """Повертає True, якщо планувальник зараз активний."""
        return bool(cast(bool, self._scheduler.running))

    def list_job_ids(self) -> list[str]:
        """Повертає ідентифікатори зареєстрованих фонових завдань."""
        return [str(job.id) for job in self._scheduler.get_jobs()]
