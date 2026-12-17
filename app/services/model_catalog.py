"""Динамічний каталог доступних моделей LLM із підтягуванням через API провайдерів."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import SecretStr

from app.core.config import DEFAULT_NVIDIA_NIM_API_BASE, Settings, get_settings

logger = logging.getLogger(__name__)

_NON_CHAT_OPENAI_KEYWORDS: tuple[str, ...] = (
    "whisper",
    "tts",
    "dall-e",
    "embedding",
    "moderation",
    "babbage",
    "davinci",
    "realtime",
    "transcribe",
    "image",
)
_NON_TEXT_GEMINI_KEYWORDS: tuple[str, ...] = (
    "-tts",
    "-image",
    "transcribe",
    "lyria",
    "nano-banana",
    "computer-use",
    "deep-research",
    "robotics",
    "embedding",
    "-live",
)
_NON_CHAT_NVIDIA_KEYWORDS: tuple[str, ...] = (
    "embed",
    "rerank",
    "whisper",
    "tts",
    "stable-diffusion",
    "flux",
    "sdxl",
    "diffusion",
    "parakeet",
    "canary",
    "riva",
    "bionemo",
    "cosmos",
    "nvclip",
    "deplot",
    "paligemma",
)
_PINNED_NVIDIA_NIM_MODELS: tuple[tuple[str, str], ...] = (
    ("nvidia/nemotron-3-ultra-550b-a55b", "NVIDIA Nemotron 3 Ultra 550B"),
)
_PROVIDER_LABELS: dict[str, str] = {
    "gemini": "Gemini",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "openrouter": "OpenRouter",
    "nvidia_nim": "NVIDIA NIM",
}
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_-]{10,}"),
    re.compile(r"sk-[0-9A-Za-z_-]{10,}"),
    re.compile(r"nvapi-[0-9A-Za-z_-]{10,}"),
    re.compile(r"(?i)(api[_-]?key|x-goog-api-key|authorization)\s*[=:]\s*\S+"),
)
_MAX_GEMINI_PAGES: int = 5


@dataclass(frozen=True, slots=True)
class AvailableModelDTO:
    """Модель LLM, доступна для вибору з API-ключа провайдера."""

    id: str
    display_name: str
    provider: str


@dataclass(frozen=True, slots=True)
class ProviderModelStatusDTO:
    """Статус опитування конкретного провайдера моделей."""

    provider: str
    configured: bool
    ok: bool
    model_count: int
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ModelCatalogResultDTO:
    """Агрегований результат каталогу моделей по всіх провайдерах."""

    models: list[AvailableModelDTO]
    statuses: list[ProviderModelStatusDTO]
    from_cache: bool


def _read_secret_value(secret: SecretStr | str | None) -> str | None:
    if secret is None:
        return None
    raw = secret.get_secret_value() if isinstance(secret, SecretStr) else str(secret)
    cleaned = raw.strip()
    return cleaned or None


def _redact_error(text: str, *secrets: str | None) -> str:
    sanitized = text
    for secret in secrets:
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized[:240]


def _extract_http_error_detail(response: httpx.Response, *secrets: str | None) -> str:
    detail = f"HTTP {response.status_code}"
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict) and err.get("message"):
            detail = f"{detail}: {err['message']}"
        elif isinstance(err, str) and err:
            detail = f"{detail}: {err}"
    elif response.text.strip():
        detail = f"{detail}: {response.text.strip()}"
    return _redact_error(detail, *secrets)


def build_model_select_options(
    models: Sequence[AvailableModelDTO],
    *current_values: str | None,
) -> dict[str, str]:
    """Формує словник {model_id: мітка} для NiceGUI ui.select зі збереженням поточних значень."""
    options: dict[str, str] = {}
    for model in models:
        provider_label = _PROVIDER_LABELS.get(model.provider, model.provider.title())
        options[model.id] = f"[{provider_label}] {model.display_name} ({model.id})"

    for current in current_values:
        cleaned = (current or "").strip()
        if cleaned and cleaned not in options:
            options[cleaned] = f"{cleaned} (поточна)"
    return options


def format_model_catalog_summary(catalog: ModelCatalogResultDTO) -> str:
    """Формує стислий український підсумок статусу підключених провайдерів моделей."""
    configured = [st for st in catalog.statuses if st.configured]
    if not configured:
        return "API-ключі не налаштовані: введіть ідентифікатор моделі вручну."

    ok_parts: list[str] = []
    err_parts: list[str] = []
    for st in configured:
        label = _PROVIDER_LABELS.get(st.provider, st.provider.title())
        if st.ok:
            ok_parts.append(f"{label}: {st.model_count}")
        else:
            err_parts.append(f"{label} (помилка: {st.error or 'недоступний'})")

    fragments: list[str] = []
    if ok_parts:
        fragments.append(f"Доступно моделей ({len(catalog.models)}): " + ", ".join(ok_parts))
    if err_parts:
        fragments.append("Помилки: " + "; ".join(err_parts))
    if catalog.from_cache:
        fragments.append("з кешу")
    return " | ".join(fragments)


class ModelCatalogService:
    """Запитує та кешує списки доступних моделей з підключених провайдерів LLM."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        transport: httpx.BaseTransport | None = None,
        cache_ttl_seconds: float = 300.0,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._settings = settings or get_settings()
        self._transport = transport
        self._cache_ttl_seconds = max(0.0, float(cache_ttl_seconds))
        self._timeout_seconds = max(1.0, float(timeout_seconds))
        self._lock = threading.Lock()
        self._cached_result: ModelCatalogResultDTO | None = None
        self._cached_at: float = 0.0

    def list_available_models(self, *, force_refresh: bool = False) -> ModelCatalogResultDTO:
        """Повертає каталог доступних моделей із TTL-кешем або примусовим оновленням з API."""
        with self._lock:
            now = time.monotonic()
            if (
                not force_refresh
                and self._cached_result is not None
                and (now - self._cached_at) < self._cache_ttl_seconds
            ):
                return ModelCatalogResultDTO(
                    models=list(self._cached_result.models),
                    statuses=list(self._cached_result.statuses),
                    from_cache=True,
                )

        fetched = self._fetch_all_providers()
        with self._lock:
            self._cached_result = fetched
            self._cached_at = time.monotonic()
        return fetched

    def _build_client(self, *, timeout_seconds: float | None = None) -> httpx.Client:
        effective_timeout = (
            timeout_seconds if timeout_seconds is not None else self._timeout_seconds
        )
        kwargs: dict[str, Any] = {"timeout": effective_timeout}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.Client(**kwargs)

    def _fetch_all_providers(self) -> ModelCatalogResultDTO:
        collected: dict[str, AvailableModelDTO] = {}
        statuses: list[ProviderModelStatusDTO] = []

        provider_jobs: list[tuple[str, str | None, Any]] = [
            ("gemini", _read_secret_value(self._settings.gemini_api_key), self._fetch_gemini),
            ("openai", _read_secret_value(self._settings.openai_api_key), self._fetch_openai),
            (
                "anthropic",
                _read_secret_value(self._settings.anthropic_api_key),
                self._fetch_anthropic,
            ),
            (
                "openrouter",
                _read_secret_value(self._settings.openrouter_api_key),
                self._fetch_openrouter,
            ),
            (
                "nvidia_nim",
                _read_secret_value(self._settings.nvidia_nim_api_key),
                self._fetch_nvidia_nim,
            ),
        ]

        for provider, credential, fetcher in provider_jobs:
            if not credential:
                statuses.append(
                    ProviderModelStatusDTO(
                        provider=provider,
                        configured=False,
                        ok=False,
                        model_count=0,
                    )
                )
                continue

            try:
                provider_models = fetcher(credential)
            except (httpx.HTTPError, ValueError) as exc:
                safe_error = _redact_error(str(exc) or type(exc).__name__, credential)
                logger.warning(
                    "Не вдалося завантажити моделі провайдера %s: %s",
                    provider,
                    safe_error,
                )
                statuses.append(
                    ProviderModelStatusDTO(
                        provider=provider,
                        configured=True,
                        ok=False,
                        model_count=0,
                        error=safe_error,
                    )
                )
                continue

            for item in provider_models:
                collected.setdefault(item.id, item)
            statuses.append(
                ProviderModelStatusDTO(
                    provider=provider,
                    configured=True,
                    ok=True,
                    model_count=len(provider_models),
                )
            )

        sorted_models = sorted(collected.values(), key=lambda m: (m.provider, m.id))
        return ModelCatalogResultDTO(
            models=sorted_models,
            statuses=statuses,
            from_cache=False,
        )

    def _fetch_gemini(self, api_key: str) -> list[AvailableModelDTO]:
        models: list[AvailableModelDTO] = []
        page_token: str | None = None
        with self._build_client() as client:
            for _ in range(_MAX_GEMINI_PAGES):
                params: dict[str, Any] = {"pageSize": 200}
                if page_token:
                    params["pageToken"] = page_token
                response = client.get(
                    "https://generativelanguage.googleapis.com/v1beta/models",
                    headers={"x-goog-api-key": api_key},
                    params=params,
                )
                if not response.is_success:
                    raise ValueError(_extract_http_error_detail(response, api_key))
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ValueError("Некоректний формат відповіді Gemini Models API.")

                for raw_item in payload.get("models") or []:
                    if not isinstance(raw_item, dict):
                        continue
                    methods = raw_item.get("supportedGenerationMethods") or []
                    if not isinstance(methods, list) or "generateContent" not in methods:
                        continue
                    raw_name = str(raw_item.get("name") or "").strip()
                    short_name = raw_name.removeprefix("models/").strip()
                    if not short_name:
                        continue
                    lowered_name = short_name.lower()
                    if any(keyword in lowered_name for keyword in _NON_TEXT_GEMINI_KEYWORDS):
                        continue
                    display_name = str(raw_item.get("displayName") or short_name).strip()
                    models.append(
                        AvailableModelDTO(
                            id=f"gemini/{short_name}",
                            display_name=display_name or short_name,
                            provider="gemini",
                        )
                    )

                next_token = payload.get("nextPageToken")
                if not isinstance(next_token, str) or not next_token.strip():
                    break
                page_token = next_token.strip()
        return models

    def _fetch_openai(self, api_key: str) -> list[AvailableModelDTO]:
        with self._build_client() as client:
            response = client.get(
                "https://api.openai.com/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
        if not response.is_success:
            raise ValueError(_extract_http_error_detail(response, api_key))
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Некоректний формат відповіді OpenAI Models API.")

        models: list[AvailableModelDTO] = []
        for raw_item in payload.get("data") or []:
            if not isinstance(raw_item, dict):
                continue
            raw_id = str(raw_item.get("id") or "").strip()
            if not raw_id:
                continue
            lowered = raw_id.lower()
            if any(keyword in lowered for keyword in _NON_CHAT_OPENAI_KEYWORDS):
                continue
            models.append(
                AvailableModelDTO(
                    id=f"openai/{raw_id}",
                    display_name=raw_id,
                    provider="openai",
                )
            )
        return models

    def _fetch_anthropic(self, api_key: str) -> list[AvailableModelDTO]:
        with self._build_client() as client:
            response = client.get(
                "https://api.anthropic.com/v1/models",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
                params={"limit": 100},
            )
        if not response.is_success:
            raise ValueError(_extract_http_error_detail(response, api_key))
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Некоректний формат відповіді Anthropic Models API.")

        models: list[AvailableModelDTO] = []
        for raw_item in payload.get("data") or []:
            if not isinstance(raw_item, dict):
                continue
            raw_id = str(raw_item.get("id") or "").strip()
            if not raw_id:
                continue
            display_name = str(raw_item.get("display_name") or raw_id).strip()
            models.append(
                AvailableModelDTO(
                    id=f"anthropic/{raw_id}",
                    display_name=display_name or raw_id,
                    provider="anthropic",
                )
            )
        return models

    def _fetch_openrouter(self, api_key: str) -> list[AvailableModelDTO]:
        with self._build_client() as client:
            response = client.get(
                "https://openrouter.ai/api/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
        if not response.is_success:
            raise ValueError(_extract_http_error_detail(response, api_key))
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Некоректний формат відповіді OpenRouter Models API.")

        models: list[AvailableModelDTO] = []
        for raw_item in payload.get("data") or []:
            if not isinstance(raw_item, dict):
                continue
            raw_id = str(raw_item.get("id") or "").strip()
            if not raw_id:
                continue
            display_name = str(raw_item.get("name") or raw_id).strip()
            models.append(
                AvailableModelDTO(
                    id=f"openrouter/{raw_id}",
                    display_name=display_name or raw_id,
                    provider="openrouter",
                )
            )
        return models

    def _fetch_nvidia_nim(self, api_key: str) -> list[AvailableModelDTO]:
        base_url = (self._settings.nvidia_nim_api_base or DEFAULT_NVIDIA_NIM_API_BASE).rstrip("/")
        with self._build_client() as client:
            response = client.get(
                f"{base_url}/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
        if not response.is_success:
            raise ValueError(_extract_http_error_detail(response, api_key))
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Некоректний формат відповіді NVIDIA NIM Models API.")

        models_by_id: dict[str, AvailableModelDTO] = {}
        for raw_item in payload.get("data") or []:
            if not isinstance(raw_item, dict):
                continue
            raw_id = str(raw_item.get("id") or "").strip()
            if not raw_id:
                continue
            lowered = raw_id.lower()
            if any(keyword in lowered for keyword in _NON_CHAT_NVIDIA_KEYWORDS):
                continue
            full_id = f"nvidia_nim/{raw_id}"
            models_by_id[full_id] = AvailableModelDTO(
                id=full_id,
                display_name=raw_id,
                provider="nvidia_nim",
            )

        for pinned_raw_id, pinned_label in _PINNED_NVIDIA_NIM_MODELS:
            pinned_id = f"nvidia_nim/{pinned_raw_id}"
            models_by_id.setdefault(
                pinned_id,
                AvailableModelDTO(
                    id=pinned_id,
                    display_name=pinned_label,
                    provider="nvidia_nim",
                ),
            )
        return list(models_by_id.values())
