"""Захищений HTTP-адаптер Batch API для OpenAI, Anthropic та Gemini."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from app.core.config import Settings, get_settings
from app.core.exceptions import BatchError
from app.services.batch_models import (
    _ANTHROPIC_STOP_REASON_MAP,
    _GEMINI_FINISH_REASON_MAP,
    _GEMINI_STATE_MAP,
    SUPPORTED_BATCH_PROVIDERS,
    BatchItemResult,
    BatchPollResult,
    BatchProviderAdapter,
    BatchRequestItem,
    BatchStatus,
    _as_dict,
    _extract_chapter_id,
    _normalize_gemini_model,
    _parse_jsonl,
    _redact_error_text,
    _split_system_and_chat_messages,
    _strip_provider_prefix,
)
from app.services.llm_gateway import SAFETY_FINISH_REASONS

ALLOWED_ANTHROPIC_HOSTS: frozenset[str] = frozenset({"api.anthropic.com"})
ALLOWED_GEMINI_HOSTS: frozenset[str] = frozenset({"generativelanguage.googleapis.com"})
_FORBIDDEN_ID_CHARS: frozenset[str] = frozenset({"/", "\\", "?", "#"})


def _validate_and_quote_id(value: str, field_name: str) -> str:
    """Валідує сегмент URL-ідентифікатора та виконує безпечне percent-кодування."""
    cleaned = value.strip()
    if not cleaned:
        raise BatchError(f"Порожнє значення поля '{field_name}' для URL Batch API.")
    if ".." in cleaned or cleaned == ".":
        raise BatchError(f"Небезпечне значення поля '{field_name}': заборонено '..' або '.'.")
    for ch in cleaned:
        if ch in _FORBIDDEN_ID_CHARS or ch.isspace() or ord(ch) < 32 or ord(ch) == 127:
            raise BatchError(
                f"Некоректний символ у полі '{field_name}' для URL Batch API."
            )
    return quote(cleaned, safe="")


def _validate_and_format_gemini_resource(
    raw_value: str,
    *,
    prefix: str,
    field_name: str,
) -> str:
    """Перевіряє префікс Gemini-ресурсу ('batches/' або 'files/') і кодує лише leaf ID."""
    cleaned = raw_value.strip()
    if not cleaned:
        raise BatchError(f"Порожнє значення поля '{field_name}' для Gemini Batch API.")
    expected_prefix = f"{prefix}/"
    if "/" in cleaned:
        if not cleaned.startswith(expected_prefix):
            raise BatchError(
                f"Некоректний префікс у полі '{field_name}' для Gemini Batch API "
                f"(очікувалося '{expected_prefix}<id>')."
            )
        leaf = cleaned[len(expected_prefix) :]
    else:
        leaf = cleaned
    quoted_leaf = _validate_and_quote_id(leaf, field_name)
    return f"{prefix}/{quoted_leaf}"


def _validate_provider_download_url(
    url: str,
    *,
    allowed_hosts: frozenset[str],
    provider: str,
) -> str:
    """Перевіряє HTTPS-URL завантаження перед надсиланням заголовків з API-ключем (SSRF)."""
    cleaned = url.strip()
    if not cleaned:
        raise BatchError(f"Порожній URL завантаження для провайдера '{provider}'.")
    if "\\" in cleaned or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise BatchError(f"Небезпечні символи у URL завантаження для провайдера '{provider}'.")

    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() != "https":
        raise BatchError(
            f"Відхилено незахищений URL для провайдера '{provider}': потрібен HTTPS."
        )
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise BatchError(
            f"Відхилено URL з userinfo для провайдера '{provider}'."
        )
    hostname = (parsed.hostname or "").lower()
    if not hostname or hostname not in allowed_hosts:
        raise BatchError(
            f"Відхилено недовірений хост '{hostname}' у URL провайдера '{provider}'."
        )
    if parsed.port not in (None, 443):
        raise BatchError(
            f"Відхилено нестандартний порт '{parsed.port}' у URL провайдера '{provider}'."
        )
    return cleaned


class HttpBatchAdapter(BatchProviderAdapter):
    """HTTP-адаптер Batch API на базі httpx для OpenAI, Anthropic та Gemini."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        timeout_seconds: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._timeout_seconds = (
            self._settings.batch_http_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        self._transport = transport

    def submit(self, *, provider: str, requests: Sequence[BatchRequestItem]) -> str:
        """Надсилає пакет запитів до обраного провайдера."""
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
        """Опитує статус завдання та завантажує результати за готовністю."""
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
        """Скасовує активне завдання у провайдера."""
        normalized = self._normalize_provider(provider)
        batch_id = external_batch_id.strip()
        if not batch_id:
            raise BatchError("Порожній external_batch_id для скасування Batch API.")
        api_key = self._resolve_api_key(normalized)

        with self._build_client() as client:
            if normalized == "openai":
                safe_batch_id = _validate_and_quote_id(batch_id, "batch_id")
                self._request_json(
                    client,
                    "POST",
                    f"https://api.openai.com/v1/batches/{safe_batch_id}/cancel",
                    provider=normalized,
                    headers=self._openai_headers(api_key),
                )
                return
            if normalized == "anthropic":
                safe_batch_id = _validate_and_quote_id(batch_id, "batch_id")
                self._request_json(
                    client,
                    "POST",
                    f"https://api.anthropic.com/v1/messages/batches/{safe_batch_id}/cancel",
                    provider=normalized,
                    headers=self._anthropic_headers(api_key),
                )
                return
            gemini_path = _validate_and_format_gemini_resource(
                batch_id, prefix="batches", field_name="batch_id"
            )
            self._request_json(
                client,
                "POST",
                f"https://generativelanguage.googleapis.com/v1beta/{gemini_path}:cancel",
                provider=normalized,
                headers=self._gemini_headers(api_key),
            )

    def _build_client(self) -> httpx.Client:
        """Створює httpx.Client із вимкненими редіректами та без проксі-змінних середовища."""
        return httpx.Client(
            timeout=self._timeout_seconds,
            transport=self._transport,
            follow_redirects=False,
            trust_env=False,
        )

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

    def _download_text_bounded(
        self,
        client: httpx.Client,
        url: str,
        *,
        provider: str,
        headers: dict[str, str],
        max_bytes: int | None = None,
    ) -> str:
        """Потоково завантажує текстовий файл Batch API із жорстким лімітом розміру."""
        limit = self._settings.max_upload_size_bytes if max_bytes is None else max_bytes
        try:
            with client.stream("GET", url, headers=headers) as response:
                if response.status_code < 200 or response.status_code >= 300:
                    raise BatchError(
                        f"Помилка Batch API провайдера '{provider}' (HTTP {response.status_code})."
                    )
                content_length_raw = response.headers.get("content-length")
                if content_length_raw is not None:
                    try:
                        declared_size = int(content_length_raw.strip())
                    except ValueError:
                        declared_size = -1
                    if declared_size > limit:
                        raise BatchError(
                            f"Розмір файлу результатів Batch API '{provider}' "
                            f"({declared_size} байт) перевищує ліміт {limit} байт."
                        )

                chunks: list[bytes] = []
                total_bytes = 0
                for chunk in response.iter_bytes():
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > limit:
                        raise BatchError(
                            f"Розмір файлу результатів Batch API '{provider}' "
                            f"перевищує ліміт {limit} байт."
                        )
                    chunks.append(chunk)
                encoding = response.encoding or "utf-8"
        except httpx.HTTPError as exc:
            raise BatchError(
                f"Мережевий збій під час завантаження результатів Batch API '{provider}': "
                f"{type(exc).__name__}."
            ) from exc

        return b"".join(chunks).decode(encoding, errors="replace")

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
        safe_batch_id = _validate_and_quote_id(external_batch_id, "batch_id")
        data = self._request_json(
            client,
            "GET",
            f"https://api.openai.com/v1/batches/{safe_batch_id}",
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
            safe_output_id = _validate_and_quote_id(output_file_id, "output_file_id")
            file_text = self._download_text_bounded(
                client,
                f"https://api.openai.com/v1/files/{safe_output_id}/content",
                provider="openai",
                headers=headers,
            )
            items.extend(self._parse_openai_jsonl(file_text))

        error_file_id = str(data.get("error_file_id") or "").strip()
        if error_file_id and error_file_id != output_file_id:
            safe_error_id = _validate_and_quote_id(error_file_id, "error_file_id")
            err_text = self._download_text_bounded(
                client,
                f"https://api.openai.com/v1/files/{safe_error_id}/content",
                provider="openai",
                headers=headers,
            )
            items.extend(self._parse_openai_jsonl(err_text, force_error=True))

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
            finish_reason = str(first.get("finish_reason") or "stop")
            refusal = message.get("refusal")
            if (
                isinstance(refusal, str)
                and refusal.strip()
                and finish_reason.strip().lower() not in SAFETY_FINISH_REASONS
            ):
                finish_reason = "refusal"

            results.append(
                BatchItemResult(
                    custom_id=custom_id,
                    chapter_id=chapter_id,
                    content=str(message.get("content") or ""),
                    input_tokens=int(usage.get("prompt_tokens") or 0),
                    cached_tokens=int(details.get("cached_tokens") or 0),
                    output_tokens=int(usage.get("completion_tokens") or 0),
                    finish_reason=finish_reason,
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
                params["system"] = [
                    {
                        "type": "text",
                        "text": system_text,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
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
        safe_batch_id = _validate_and_quote_id(external_batch_id, "batch_id")
        data = self._request_json(
            client,
            "GET",
            f"https://api.anthropic.com/v1/messages/batches/{safe_batch_id}",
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
            validated_url = _validate_provider_download_url(
                results_url,
                allowed_hosts=ALLOWED_ANTHROPIC_HOSTS,
                provider="anthropic",
            )
            res_text = self._download_text_bounded(
                client,
                validated_url,
                provider="anthropic",
                headers=headers,
            )
            items = self._parse_anthropic_jsonl(res_text)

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
        model_name = _validate_and_quote_id(
            _normalize_gemini_model(requests[0].model),
            "model_name",
        )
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
        path = _validate_and_format_gemini_resource(
            external_batch_id, prefix="batches", field_name="batch_id"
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
        cleaned = file_ref.strip()
        if "://" in cleaned or cleaned.startswith("//"):
            url = _validate_provider_download_url(
                cleaned,
                allowed_hosts=ALLOWED_GEMINI_HOSTS,
                provider="gemini",
            )
        else:
            file_path = _validate_and_format_gemini_resource(
                cleaned, prefix="files", field_name="file_id"
            )
            url = (
                f"https://generativelanguage.googleapis.com/download/v1beta/"
                f"{file_path}:download?alt=media"
            )
        return self._download_text_bounded(
            client,
            url,
            provider="gemini",
            headers=self._gemini_headers(api_key),
        )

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
