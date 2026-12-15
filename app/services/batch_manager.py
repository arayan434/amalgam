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
from app.services.llm_gateway import SAFETY_FINISH_REASONS
from app.services.pipeline import (
    FlagItem,
    Stage1Output,
    align_flags_to_paragraphs,
    parse_stage1_json,
    parse_stage2_xml,
    parse_stage3_xml,
    validate_media_anchors,
)

logger = logging.getLogger(__name__)

SUPPORTED_BATCH_PROVIDERS: frozenset[str] = frozenset({"openai", "anthropic", "gemini"})
_ACTIVE_BATCH_STATUSES: tuple[str, ...] = ("submitted", "in_progress")
_VALID_STAGES: frozenset[str] = frozenset({"stage1", "stage2", "stage3"})
_TRAILING_INT_RE: re.Pattern[str] = re.compile(r"(\d+)$")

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
    "BATCH_STATE_RUNNING": "in_progress",
    "BATCH_STATE_SUCCEEDED": "completed",
    "BATCH_STATE_FAILED": "failed",
    "BATCH_STATE_EXPIRED": "failed",
    "BATCH_STATE_CANCELLED": "cancelled",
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


def _extract_chapter_id(custom_id: str) -> int:
    match = _TRAILING_INT_RE.search(custom_id.strip())
    return int(match.group(1)) if match is not None else 0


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

        with self._create_client() as client:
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

        with self._create_client() as client:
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

        with self._create_client() as client:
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

    def _create_client(self) -> httpx.Client:
        return httpx.Client(timeout=self._timeout_seconds, transport=self._transport)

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

        if response.status_code >= 400:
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
            items = self._parse_openai_jsonl(file_resp.text)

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
            return str(items[0].get("message") or "")
        return ""

    @staticmethod
    def _parse_openai_jsonl(raw_text: str) -> list[BatchItemResult]:
        results: list[BatchItemResult] = []
        for entry in _parse_jsonl(raw_text):
            custom_id = str(entry.get("custom_id") or "")
            chapter_id = _extract_chapter_id(custom_id)
            err = entry.get("error")
            resp = entry.get("response") or {}
            status_code = int(resp.get("status_code") or 200) if isinstance(resp, dict) else 500
            if err is not None or status_code >= 400:
                results.append(
                    BatchItemResult(
                        custom_id=custom_id,
                        chapter_id=chapter_id,
                        content="",
                        error=str(err or f"HTTP {status_code}"),
                    )
                )
                continue

            body = resp.get("body") or {}
            choices = body.get("choices") or []
            first = choices[0] if choices else {}
            message = first.get("message") or {}
            usage = body.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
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
                        error=str(err_obj or rtype or "anthropic_batch_error"),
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
            usage = msg.get("usage") or {}
            results.append(
                BatchItemResult(
                    custom_id=custom_id,
                    chapter_id=chapter_id,
                    content="".join(text_parts),
                    input_tokens=int(usage.get("input_tokens") or 0),
                    cached_tokens=int(usage.get("cache_read_input_tokens") or 0),
                    output_tokens=int(usage.get("output_tokens") or 0),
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
        model_name = _strip_provider_prefix(requests[0].model, "gemini")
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
        metadata = data.get("metadata") or {}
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
                error_message=err_msg,
            )

        items = self._parse_gemini_inlined_responses(data)
        return BatchPollResult(
            external_batch_id=external_batch_id,
            status=BatchStatus.COMPLETED,
            items=tuple(items),
        )

    @staticmethod
    def _parse_gemini_inlined_responses(data: dict[str, Any]) -> list[BatchItemResult]:
        response = data.get("response") or {}
        dest = data.get("dest") or {}
        container = response.get("inlinedResponses") or dest.get("inlinedResponses") or {}
        raw_list = (
            container.get("inlinedResponses")
            if isinstance(container, dict)
            else container
        )
        if not isinstance(raw_list, list):
            return []

        results: list[BatchItemResult] = []
        for entry in raw_list:
            if not isinstance(entry, dict):
                continue
            meta = entry.get("metadata") or {}
            custom_id = str(meta.get("key") or entry.get("custom_id") or "")
            chapter_id = _extract_chapter_id(custom_id)
            if entry.get("error") is not None:
                results.append(
                    BatchItemResult(
                        custom_id=custom_id,
                        chapter_id=chapter_id,
                        content="",
                        error=str(entry.get("error")),
                    )
                )
                continue

            resp_body = entry.get("response") or {}
            candidates = resp_body.get("candidates") or []
            first = candidates[0] if candidates else {}
            content_obj = first.get("content") or {}
            parts = content_obj.get("parts") or []
            text = "".join(
                str(part.get("text") or "")
                for part in parts
                if isinstance(part, dict)
            )
            raw_finish = str(first.get("finishReason") or "STOP").strip().upper()
            finish_reason = _GEMINI_FINISH_REASON_MAP.get(raw_finish, raw_finish.lower())
            usage = resp_body.get("usageMetadata") or {}
            results.append(
                BatchItemResult(
                    custom_id=custom_id,
                    chapter_id=chapter_id,
                    content=text,
                    input_tokens=int(usage.get("promptTokenCount") or 0),
                    cached_tokens=int(usage.get("cachedContentTokenCount") or 0),
                    output_tokens=int(usage.get("candidatesTokenCount") or 0),
                    finish_reason=finish_reason,
                )
            )
        return results


class BatchManager:
    """Менеджер асинхронних Batch-завдань із відновленням після перезапуску."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        settings: Settings | None = None,
        adapter: BatchProviderAdapter | None = None,
        on_batch_completed: Callable[[int, int, tuple[int, ...]], None] | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._engine = engine or get_engine(self._settings)
        self._adapter = adapter or HttpBatchAdapter(settings=self._settings)
        self._on_batch_completed = on_batch_completed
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
        requests = [
            self._build_request_item(
                project_id=project.id if project.id is not None else project_id,
                preset=preset,
                model=model,
                stage=stage,
                chapter=chapter,
            )
            for chapter in chapters
        ]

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

    def _build_request_item(
        self,
        *,
        project_id: int,
        preset: LanguagePreset,
        model: str,
        stage: Literal["stage1", "stage2", "stage3"],
        chapter: Chapter,
    ) -> BatchRequestItem:
        assert chapter.id is not None
        arcs = self._chronology_service.get_arc_summaries(
            project_id, before_chapter=chapter.chapter_number
        )
        arc_block = self._chronology_service.format_arc_summaries_block(arcs)
        static_prefix = self._preset_service.build_static_system_prefix(
            preset, stage=stage, arc_summaries_block=arc_block
        )

        terms = self._glossary_service.filter_for_text(project_id, chapter.raw_text)
        glossary_block = self._glossary_service.format_glossary_prompt_block(terms)
        glossary_xml = glossary_block or "<glossary>\n(порожній)\n</glossary>"

        recent = self._chronology_service.get_recent_chapter_summaries(
            project_id, before_chapter=chapter.chapter_number, window_size=15
        )
        chronology_block = self._chronology_service.format_recent_chronology_block(recent)
        chronology_xml = (
            chronology_block or "<recent_chronology>\n(попередніх глав немає)\n</recent_chronology>"
        )

        sections = [
            glossary_xml,
            chronology_xml,
            f"<source_text>\n{chapter.raw_text.strip()}\n</source_text>",
        ]
        if stage == "stage3":
            draft_body = (chapter.draft_text or "").strip()
            sections.append(f"<draft_text>\n{draft_body}\n</draft_text>")

        response_format: dict[str, Any] | None = None
        if stage == "stage1":
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "stage1_output",
                    "strict": True,
                    "schema": Stage1Output.model_json_schema(),
                },
            }

        return BatchRequestItem(
            custom_id=f"{stage}-chapter-{chapter.id}",
            chapter_id=chapter.id,
            model=model,
            messages=[
                {"role": "system", "content": static_prefix},
                {"role": "user", "content": "\n\n".join(sections)},
            ],
            max_tokens=self._settings.llm_default_max_tokens,
            response_format=response_format,
        )

    def _apply_poll_result(
        self,
        job_id: int,
        poll_result: BatchPollResult,
    ) -> tuple[BatchJobDTO, tuple[int, ...]]:
        if poll_result.status in {BatchStatus.SUBMITTED, BatchStatus.IN_PROGRESS}:
            with get_session(self._engine) as session:
                job = session.get(BatchJob, job_id)
                assert job is not None
                if job.status != poll_result.status.value:
                    job.status = poll_result.status.value
                    session.add(job)
                session.flush()
                session.refresh(job)
                return self._to_dto(job), ()

        if poll_result.status in {BatchStatus.FAILED, BatchStatus.CANCELLED}:
            with get_session(self._engine) as session:
                job = session.get(BatchJob, job_id)
                assert job is not None
                job.status = poll_result.status.value
                session.add(job)
                detail = poll_result.error_message.strip() or "без додаткових деталей"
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
            assert job is not None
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
            assert job is not None
            project = session.get(Project, job.project_id)
            stage_model = (
                str(getattr(project, f"{job.stage}_model", "") or "").strip()
                if project is not None
                else ""
            )
            job_stage = job.stage
            project_id = job.project_id

        processed_ids: list[int] = []
        for item in items:
            chapter_id = item.chapter_id or _extract_chapter_id(item.custom_id)
            if chapter_id > 0:
                processed_ids.append(chapter_id)
            self._process_single_item(
                project_id=project_id,
                chapter_id=chapter_id,
                stage=job_stage,
                stage_model=stage_model,
                item=item,
            )
        return processed_ids

    def _process_single_item(
        self,
        *,
        project_id: int,
        chapter_id: int,
        stage: str,
        stage_model: str,
        item: BatchItemResult,
    ) -> None:
        with get_session(self._engine) as session:
            chapter = session.get(Chapter, chapter_id) if chapter_id > 0 else None
            valid_chapter_id = (
                chapter.id
                if chapter is not None and chapter.project_id == project_id
                else None
            )
            self._record_item_usage(
                session=session,
                project_id=project_id,
                chapter_id=valid_chapter_id,
                stage=stage,
                model_name=stage_model,
                item=item,
            )
            if chapter is None or valid_chapter_id is None:
                session.add(
                    SystemEvent(
                        project_id=project_id,
                        level=EventLevel.WARNING,
                        category="batch_item_error",
                        message=f"Отримано результат Batch для невідомої глави '{item.custom_id}'.",
                    )
                )
                return

            if item.finish_reason.strip().lower() in SAFETY_FINISH_REASONS:
                chapter.status = ChapterStatus.ERROR
                chapter.updated_at = utc_now()
                session.add(chapter)
                session.add(
                    SystemEvent(
                        project_id=project_id,
                        chapter_id=valid_chapter_id,
                        level=EventLevel.CRITICAL,
                        category="safety_refusal",
                        message=(
                            f"Відмова фільтра безпеки у Batch API ({stage}) "
                            f"для глави #{chapter.chapter_number} "
                            f"(finish_reason='{item.finish_reason}')."
                        ),
                    )
                )
                return

            if item.error:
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
                            f"#{chapter.chapter_number}: {item.error}"
                        ),
                    )
                )
                return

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
                return

            chapter_number = chapter.chapter_number
            raw_text = chapter.raw_text

        self._parse_and_persist_chapter_output(
            project_id=project_id,
            chapter_id=valid_chapter_id,
            chapter_number=chapter_number,
            raw_text=raw_text,
            stage=stage,
            stage_model=stage_model,
            content=item.content,
        )

    def _parse_and_persist_chapter_output(
        self,
        *,
        project_id: int,
        chapter_id: int,
        chapter_number: int,
        raw_text: str,
        stage: str,
        stage_model: str,
        content: str,
    ) -> None:
        try:
            if stage == "stage1":
                s1 = parse_stage1_json(content)
                aligned_flags = align_flags_to_paragraphs(raw_text, s1.flags)
                term_inputs = [
                    ExtractedTermInput(
                        original_term=t.original_term,
                        translated_term=t.translated_term,
                        aliases=tuple(t.aliases),
                        category=t.category,
                        gender_or_notes=t.gender_or_notes,
                    )
                    for t in s1.terms
                ]
                self._glossary_service.upsert_extracted_terms(
                    project_id, chapter_number, term_inputs
                )
                with get_session(self._engine) as session:
                    chapter = session.get(Chapter, chapter_id)
                    assert chapter is not None
                    chapter.chapter_summary = s1.chapter_summary.strip()
                    chapter.status = ChapterStatus.EXTRACTED
                    chapter.updated_at = utc_now()
                    session.add(chapter)
                    self._log_critical_flags(session, project_id, chapter_id, stage, aligned_flags)
                return

            if stage == "stage2":
                s2 = parse_stage2_xml(content)
                validate_media_anchors(raw_text, s2.translation)
                aligned_flags = align_flags_to_paragraphs(s2.translation, s2.flags)
                flags_json = json.dumps([f.model_dump() for f in aligned_flags], ensure_ascii=False)
                with get_session(self._engine) as session:
                    chapter = session.get(Chapter, chapter_id)
                    assert chapter is not None
                    chapter.draft_text = s2.translation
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
                            text_content=s2.translation,
                            flags_json=flags_json,
                            model_name=stage_model,
                            change_reason=RevisionReason.INITIAL,
                        )
                    )
                    self._log_critical_flags(session, project_id, chapter_id, stage, aligned_flags)
                return

            s3 = parse_stage3_xml(content)
            validate_media_anchors(raw_text, s3.edited_text)
            aligned_flags = align_flags_to_paragraphs(s3.edited_text, s3.flags)
            footnotes_json = json.dumps(
                [fn.model_dump() for fn in s3.footnotes], ensure_ascii=False
            )
            flags_json = json.dumps([fl.model_dump() for fl in aligned_flags], ensure_ascii=False)
            with get_session(self._engine) as session:
                chapter = session.get(Chapter, chapter_id)
                assert chapter is not None
                chapter.final_text = s3.edited_text
                chapter.footnotes_json = footnotes_json
                if s3.summary_update:
                    chapter.chapter_summary = s3.summary_update
                chapter.status = ChapterStatus.EDITED
                chapter.updated_at = utc_now()
                session.add(chapter)
                next_ver = self._next_revision_version(session, chapter_id, RevisionStage.FINAL)
                session.add(
                    ChapterRevision(
                        chapter_id=chapter_id,
                        stage=RevisionStage.FINAL,
                        version_num=next_ver,
                        text_content=s3.edited_text,
                        footnotes_json=footnotes_json,
                        flags_json=flags_json,
                        model_name=stage_model,
                        change_reason=RevisionReason.INITIAL,
                    )
                )
                self._log_critical_flags(session, project_id, chapter_id, stage, aligned_flags)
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
        if (
            item.input_tokens <= 0
            and item.cached_tokens <= 0
            and item.output_tokens <= 0
            and item.cost_usd <= 0.0
        ):
            return
        session.add(
            ApiUsageLog(
                project_id=project_id,
                chapter_id=chapter_id,
                stage=stage,
                model_name=model_name,
                input_tokens=max(0, item.input_tokens),
                cached_tokens=max(0, item.cached_tokens),
                output_tokens=max(0, item.output_tokens),
                cost_usd=max(0.0, item.cost_usd),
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

    @staticmethod
    def _log_critical_flags(
        session: Session,
        project_id: int,
        chapter_id: int,
        stage: str,
        flags: Sequence[FlagItem],
    ) -> None:
        for flag in flags:
            if flag.level != "critical":
                continue
            session.add(
                SystemEvent(
                    project_id=project_id,
                    chapter_id=chapter_id,
                    level=EventLevel.CRITICAL,
                    category="pipeline_flag",
                    message=(
                        f"[{stage}] Абзац {flag.paragraph_index}: "
                        f"{flag.explanation} (цитата: '{flag.quote}')"
                    ),
                )
            )

    def _dispatch_batch_completed(
        self,
        project_id: int,
        batch_job_id: int,
        chapter_ids: tuple[int, ...],
    ) -> None:
        if self._on_batch_completed is not None:
            self._on_batch_completed(project_id, batch_job_id, chapter_ids)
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
    def _to_dto(job: BatchJob) -> BatchJobDTO:
        assert job.id is not None
        try:
            raw_ids: Any = json.loads(job.chapter_ids_json)
        except (json.JSONDecodeError, TypeError):
            raw_ids = []
        chapter_ids = (
            tuple(
                int(item)
                for item in raw_ids
                if isinstance(item, int) and not isinstance(item, bool)
            )
            if isinstance(raw_ids, list)
            else ()
        )
        return BatchJobDTO(
            id=job.id,
            project_id=job.project_id,
            provider=job.provider,
            external_batch_id=job.external_batch_id,
            stage=job.stage,
            chapter_ids=chapter_ids,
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
