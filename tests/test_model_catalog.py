"""Тести ModelCatalogService: вибірка моделей через API, кеш, фільтрація і маскування ключів."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from pydantic import SecretStr

from app.core.config import Settings
from app.services.model_catalog import (
    AvailableModelDTO,
    ModelCatalogService,
    build_model_select_options,
    format_model_catalog_summary,
)


def _json_response(payload: Any, *, status_code: int = 200) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        headers={"content-type": "application/json"},
        content=json.dumps(payload).encode("utf-8"),
    )


def test_gemini_pagination_header_auth_and_filtering(tmp_data_dir: Path) -> None:
    captured_requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        if request.url.host == "generativelanguage.googleapis.com":
            assert request.headers.get("x-goog-api-key") == "AIzaMockGeminiSecret12345"
            assert "AIzaMockGeminiSecret12345" not in str(request.url)
            page_token = request.url.params.get("pageToken")
            if not page_token:
                return _json_response(
                    {
                        "models": [
                            {
                                "name": "models/gemini-2.5-flash",
                                "displayName": "Gemini 2.5 Flash",
                                "supportedGenerationMethods": ["generateContent", "countTokens"],
                            },
                            {
                                "name": "models/text-embedding-004",
                                "displayName": "Embedding 004",
                                "supportedGenerationMethods": ["embedContent"],
                            },
                            {
                                "name": "models/gemini-2.5-flash-preview-tts",
                                "displayName": "Gemini 2.5 Flash TTS",
                                "supportedGenerationMethods": ["generateContent"],
                            },
                            {
                                "name": "models/lyria-3.5",
                                "displayName": "Lyria 3.5",
                                "supportedGenerationMethods": ["generateContent"],
                            },
                        ],
                        "nextPageToken": "page-2",
                    }
                )
            return _json_response(
                {
                    "models": [
                        {
                            "name": "models/gemini-2.5-pro",
                            "displayName": "Gemini 2.5 Pro",
                            "supportedGenerationMethods": ["generateContent"],
                        }
                    ]
                }
            )
        raise AssertionError(f"Неочікуваний запит: {request.url}")

    settings = Settings(
        data_dir=tmp_data_dir,
        gemini_api_key=SecretStr("AIzaMockGeminiSecret12345"),
        openai_api_key=None,
        anthropic_api_key=None,
        openrouter_api_key=None,
        nvidia_nim_api_key=None,
    )
    service = ModelCatalogService(
        settings=settings,
        transport=httpx.MockTransport(_handler),
        cache_ttl_seconds=300.0,
    )

    first = service.list_available_models()
    assert first.from_cache is False
    assert [m.id for m in first.models] == ["gemini/gemini-2.5-flash", "gemini/gemini-2.5-pro"]
    assert first.models[0].display_name == "Gemini 2.5 Flash"
    assert len(captured_requests) == 2

    # Повторний запит бере дані з TTL-кешу
    second = service.list_available_models()
    assert second.from_cache is True
    assert [m.id for m in second.models] == ["gemini/gemini-2.5-flash", "gemini/gemini-2.5-pro"]
    assert len(captured_requests) == 2

    # force_refresh=True обходить кеш
    refreshed = service.list_available_models(force_refresh=True)
    assert refreshed.from_cache is False
    assert len(captured_requests) == 4


def test_openai_anthropic_openrouter_and_partial_failure_redaction(
    tmp_data_dir: Path,
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "api.openai.com":
            assert request.headers.get("authorization") == "Bearer sk-openai-test-9999999"
            return _json_response(
                {
                    "data": [
                        {"id": "gpt-4o-mini"},
                        {"id": "gpt-4.1"},
                        {"id": "whisper-1"},
                        {"id": "text-embedding-3-large"},
                        {"id": "dall-e-3"},
                    ]
                }
            )
        if host == "api.anthropic.com":
            assert request.headers.get("x-api-key") == "sk-ant-secret-key-12345"
            return _json_response(
                {
                    "error": {
                        "message": "Invalid API key sk-ant-secret-key-12345 supplied",
                    }
                },
                status_code=401,
            )
        if host == "openrouter.ai":
            return _json_response(
                {
                    "data": [
                        {"id": "google/gemini-2.5-flash", "name": "OR Gemini Flash"},
                    ]
                }
            )
        raise AssertionError(f"Неочікуваний хост: {host}")

    settings = Settings(
        data_dir=tmp_data_dir,
        gemini_api_key=None,
        openai_api_key=SecretStr("sk-openai-test-9999999"),
        anthropic_api_key=SecretStr("sk-ant-secret-key-12345"),
        openrouter_api_key=SecretStr("sk-or-test-12345"),
        nvidia_nim_api_key=None,
    )
    service = ModelCatalogService(
        settings=settings,
        transport=httpx.MockTransport(_handler),
    )

    result = service.list_available_models()
    model_ids = [m.id for m in result.models]
    assert model_ids == [
        "openai/gpt-4.1",
        "openai/gpt-4o-mini",
        "openrouter/google/gemini-2.5-flash",
    ]

    status_by_provider = {s.provider: s for s in result.statuses}
    assert status_by_provider["openai"].ok is True
    assert status_by_provider["openai"].model_count == 2
    assert status_by_provider["anthropic"].configured is True
    assert status_by_provider["anthropic"].ok is False
    err_text = status_by_provider["anthropic"].error or ""
    assert "401" in err_text
    assert "sk-ant-secret-key-12345" not in err_text
    assert "[REDACTED]" in err_text

    summary = format_model_catalog_summary(result)
    assert "Доступно моделей (3)" in summary
    assert "Anthropic" in summary
    assert "sk-ant-secret-key-12345" not in summary


def test_build_model_select_options_preserves_custom_and_current_values() -> None:
    models = [
        AvailableModelDTO(
            id="gemini/gemini-2.5-flash",
            display_name="Gemini 2.5 Flash",
            provider="gemini",
        )
    ]
    options = build_model_select_options(
        models,
        "gemini/gemini-2.5-flash",
        "custom/my-local-model",
        None,
        "",
    )
    assert options["gemini/gemini-2.5-flash"] == (
        "[Gemini] Gemini 2.5 Flash (gemini/gemini-2.5-flash)"
    )
    assert options["custom/my-local-model"] == "custom/my-local-model (поточна)"
    assert len(options) == 2


def test_nvidia_nim_catalog_fetches_filters_and_pins_nemotron(tmp_data_dir: Path) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "integrate.api.nvidia.com"
        assert request.url.path == "/v1/models"
        assert request.headers.get("authorization") == "Bearer nvapi-mock-secret-token-12345"
        return _json_response(
            {
                "data": [
                    {"id": "meta/llama-3.3-70b-instruct"},
                    {"id": "nvidia/nv-embedqa-e5-v5"},
                    {"id": "nvidia/llama-3.2-nv-rerankqa-1b-v2"},
                ]
            }
        )

    settings = Settings(
        data_dir=tmp_data_dir,
        gemini_api_key=None,
        openai_api_key=None,
        anthropic_api_key=None,
        openrouter_api_key=None,
        nvidia_nim_api_key=SecretStr("nvapi-mock-secret-token-12345"),
    )
    service = ModelCatalogService(
        settings=settings,
        transport=httpx.MockTransport(_handler),
    )

    result = service.list_available_models()
    model_ids = [m.id for m in result.models]
    assert model_ids == [
        "nvidia_nim/meta/llama-3.3-70b-instruct",
        "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b",
    ]
    status_by_provider = {s.provider: s for s in result.statuses}
    assert status_by_provider["nvidia_nim"].configured is True
    assert status_by_provider["nvidia_nim"].ok is True
    assert status_by_provider["nvidia_nim"].model_count == 2
