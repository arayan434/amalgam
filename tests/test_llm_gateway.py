"""Тести LLMGateway: трекінг токенів/кешу, Safety Refusal Halt та Circuit Breaker."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from sqlmodel import select

from app.core.config import Settings
from app.core.exceptions import CircuitBreakerError, LLMProviderError, SafetyRefusalError
from app.db.models import (
    ApiUsageLog,
    Chapter,
    ChapterStatus,
    EventLevel,
    Project,
    SystemEvent,
)
from app.db.session import create_db_engine, get_session, init_db
from app.services.llm_gateway import LLMGateway, has_ngram_repetition_loop


def _make_mock_response(
    *,
    content: str = "<translation>Привіт, світе!</translation>",
    finish_reason: str = "stop",
    prompt_tokens: int = 100,
    cached_tokens: int = 40,
    completion_tokens: int = 80,
) -> dict[str, Any]:
    return {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"content": content},
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
    }


def _setup_project_and_chapter(tmp_data_dir: Path) -> tuple[Any, Settings, int, int]:
    settings = Settings(
        data_dir=tmp_data_dir,
        llm_max_retries=1,
        circuit_breaker_max_consecutive_failures=3,
        circuit_breaker_output_ratio_limit=2.5,
        circuit_breaker_max_ngram_repeats=4,
    )
    engine = create_db_engine(settings.db_path)
    init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)

    with get_session(engine) as session:
        project = Project(title="Demo Novel")
        session.add(project)
        session.flush()
        assert project.id is not None

        chapter = Chapter(
            project_id=project.id,
            chapter_number=1,
            title="Глава 1",
            raw_text="Оригінальний текст",
            content_hash="hash-1",
        )
        session.add(chapter)
        session.flush()
        assert chapter.id is not None
        return engine, settings, project.id, chapter.id


def test_llm_gateway_tracks_tokens_and_cached_tokens(tmp_data_dir: Path) -> None:
    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    try:
        gateway = LLMGateway(
            engine=engine,
            settings=settings,
            completion_fn=lambda **_kwargs: _make_mock_response(
                prompt_tokens=500,
                cached_tokens=350,
                completion_tokens=220,
            ),
            sleep_fn=lambda _s: None,
        )

        result = gateway.complete(
            project_id=project_id,
            chapter_id=chapter_id,
            stage="stage2",
            model="gemini/gemini-2.5-flash",
            messages=[{"role": "user", "content": "<source_text>Test</source_text>"}],
        )

        assert result.input_tokens == 500
        assert result.cached_tokens == 350
        assert result.output_tokens == 220

        with get_session(engine) as session:
            logs = session.exec(select(ApiUsageLog)).all()
            assert len(logs) == 1
            assert logs[0].cached_tokens == 350
            assert logs[0].stage == "stage2"
    finally:
        engine.dispose()


def test_safety_refusal_halts_without_retries(tmp_data_dir: Path) -> None:
    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    call_count = 0

    def _refusal_completion(**_kwargs: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        return _make_mock_response(content="", finish_reason="SAFETY")

    try:
        gateway = LLMGateway(
            engine=engine,
            settings=settings,
            completion_fn=_refusal_completion,
            sleep_fn=lambda _s: None,
        )

        with pytest.raises(SafetyRefusalError) as exc_info:
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="gemini/gemini-2.5-pro",
                messages=[{"role": "user", "content": "test"}],
            )

        assert exc_info.value.finish_reason == "SAFETY"
        assert call_count == 1  # жодних порожніх ретраїв

        with get_session(engine) as session:
            chapter = session.get(Chapter, chapter_id)
            events = session.exec(select(SystemEvent)).all()
            assert chapter is not None
            assert chapter.status == ChapterStatus.ERROR
            assert len(events) == 1
            assert events[0].level == EventLevel.CRITICAL
            assert events[0].category == "safety_refusal"
    finally:
        engine.dispose()


def test_circuit_breaker_trips_on_output_ratio_and_blocks_until_unlock(
    tmp_data_dir: Path,
) -> None:
    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    call_count = 0

    def _bloated_completion(**_kwargs: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        return _make_mock_response(
            content="нормальний унікальний текст без повторів",
            prompt_tokens=100,
            completion_tokens=300,  # > 2.5x та >= 200
        )

    try:
        gateway = LLMGateway(
            engine=engine,
            settings=settings,
            completion_fn=_bloated_completion,
            sleep_fn=lambda _s: None,
        )

        with pytest.raises(CircuitBreakerError) as exc_info:
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert exc_info.value.reason == "output_ratio_exceeded"

        # Повторний виклик має одразу блокуватися без звернення до провайдера
        with pytest.raises(CircuitBreakerError) as blocked_exc:
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert blocked_exc.value.reason == "already_tripped"
        assert call_count == 1

        # Після ручного розблокування конвеєр знову приймає запити
        gateway.unlock_circuit_breaker(project_id)
        gateway._completion_fn = lambda **_kwargs: _make_mock_response(
            prompt_tokens=100,
            completion_tokens=90,
        )
        ok_resp = gateway.complete(
            project_id=project_id,
            chapter_id=chapter_id,
            stage="stage2",
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert ok_resp.finish_reason == "stop"
    finally:
        engine.dispose()


def test_circuit_breaker_trips_on_ngram_repetition_loop(tmp_data_dir: Path) -> None:
    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    loop_phrase = "він знову відкрив старі двері і зайшов у темну кімнату "
    repeated_text = loop_phrase * 6

    try:
        gateway = LLMGateway(
            engine=engine,
            settings=settings,
            completion_fn=lambda **_kwargs: _make_mock_response(
                content=repeated_text,
                prompt_tokens=200,
                completion_tokens=120,
            ),
            sleep_fn=lambda _s: None,
        )

        with pytest.raises(CircuitBreakerError) as exc_info:
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage3",
                model="test-model",
                messages=[{"role": "user", "content": "edit"}],
            )
        assert exc_info.value.reason == "repetition_loop"
    finally:
        engine.dispose()


def test_circuit_breaker_trips_after_more_than_three_consecutive_failures(
    tmp_data_dir: Path,
) -> None:
    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    settings_no_retry = settings.model_copy(update={"llm_max_retries": 0})

    def _failing_completion(**_kwargs: Any) -> Any:
        raise TimeoutError("API timeout")

    try:
        gateway = LLMGateway(
            engine=engine,
            settings=settings_no_retry,
            completion_fn=_failing_completion,
            sleep_fn=lambda _s: None,
        )

        for _ in range(3):
            with pytest.raises(LLMProviderError):
                gateway.complete(
                    project_id=project_id,
                    chapter_id=chapter_id,
                    stage="stage1",
                    model="test-model",
                    messages=[{"role": "user", "content": "extract"}],
                )

        # 4-й послідовний збій активує Circuit Breaker
        with pytest.raises(CircuitBreakerError) as exc_info:
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage1",
                model="test-model",
                messages=[{"role": "user", "content": "extract"}],
            )
        assert exc_info.value.reason == "consecutive_failures"
    finally:
        engine.dispose()


def test_llm_gateway_forwards_credentials_and_api_base(tmp_data_dir: Path) -> None:
    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    configured = settings.model_copy(
        update={
            "gemini_api_key": SecretStr("AIzaSecretTestKey123456"),
            "openrouter_api_key": SecretStr("sk-or-secret-test-999"),
            "nvidia_nim_api_key": SecretStr("nvapi-secret-test-1234567890"),
        }
    )
    captured_calls: list[dict[str, Any]] = []

    def _recording_completion(**kwargs: Any) -> dict[str, Any]:
        captured_calls.append(kwargs)
        return _make_mock_response()

    try:
        gateway = LLMGateway(
            engine=engine,
            settings=configured,
            completion_fn=_recording_completion,
            sleep_fn=lambda _s: None,
        )
        gateway.complete(
            project_id=project_id,
            chapter_id=chapter_id,
            stage="stage2",
            model="gemini/gemini-2.5-flash",
            messages=[{"role": "user", "content": "test"}],
        )
        gateway.complete(
            project_id=project_id,
            chapter_id=chapter_id,
            stage="stage2",
            model="openrouter/google/gemini-2.5-flash",
            messages=[{"role": "user", "content": "test"}],
        )
        gateway.complete(
            project_id=project_id,
            chapter_id=chapter_id,
            stage="stage2",
            model="nvidia/nemotron-3-ultra-550b-a55b",
            messages=[{"role": "user", "content": "test"}],
        )
        gateway.complete(
            project_id=project_id,
            chapter_id=chapter_id,
            stage="stage2",
            model="nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b",
            messages=[{"role": "user", "content": "test"}],
        )

        assert captured_calls[0]["api_key"] == "AIzaSecretTestKey123456"
        assert "api_base" not in captured_calls[0]
        assert captured_calls[1]["api_key"] == "sk-or-secret-test-999"
        assert "api_base" not in captured_calls[1]
        assert captured_calls[2]["model"] == "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b"
        assert captured_calls[2]["api_key"] == "nvapi-secret-test-1234567890"
        assert captured_calls[2]["api_base"] == "https://integrate.api.nvidia.com/v1"
        assert captured_calls[3]["model"] == "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b"
        assert captured_calls[3]["api_key"] == "nvapi-secret-test-1234567890"
        assert captured_calls[3]["api_base"] == "https://integrate.api.nvidia.com/v1"
        assert captured_calls[3]["num_retries"] == 0
        assert captured_calls[3]["max_retries"] == 0
    finally:
        engine.dispose()


def test_rate_limit_429_uses_extended_backoff_and_respects_retry_after(
    tmp_data_dir: Path,
) -> None:
    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    configured = settings.model_copy(
        update={
            "llm_max_retries": 3,
            "nvidia_nim_min_request_interval_seconds": 0.0,
        }
    )

    class RateLimitError(Exception):
        def __init__(self, headers: dict[str, str] | None = None) -> None:
            super().__init__("Error code: 429")
            self.status_code = 429
            self.response = (
                type("_Resp", (), {"headers": headers})() if headers is not None else None
            )

    attempts = 0
    sleeps: list[float] = []

    def _flaky_429(**_kwargs: Any) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RateLimitError({"Retry-After": "12"})
        if attempts == 2:
            raise RateLimitError({"X-RateLimit-Reset": "15"})
        if attempts == 3:
            raise RateLimitError()
        return _make_mock_response()

    try:
        gateway = LLMGateway(
            engine=engine,
            settings=configured,
            completion_fn=_flaky_429,
            sleep_fn=sleeps.append,
        )
        result = gateway.complete(
            project_id=project_id,
            chapter_id=chapter_id,
            stage="stage2",
            model="nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b",
            messages=[{"role": "user", "content": "test"}],
        )
        assert result.content == "<translation>Привіт, світе!</translation>"
        assert attempts == 4
        assert len(sleeps) == 3
        assert 12.0 <= sleeps[0] <= 13.0
        assert 15.0 <= sleeps[1] <= 16.0
        assert 16.0 <= sleeps[2] <= 17.0
    finally:
        engine.dispose()


def test_nvidia_nim_proactive_pacing_waits_between_consecutive_requests(
    tmp_data_dir: Path,
) -> None:
    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    configured = settings.model_copy(
        update={"nvidia_nim_min_request_interval_seconds": 3.0}
    )
    sleeps: list[float] = []
    try:
        gateway = LLMGateway(
            engine=engine,
            settings=configured,
            completion_fn=lambda **_kwargs: _make_mock_response(),
            sleep_fn=sleeps.append,
        )
        gateway.complete(
            project_id=project_id,
            chapter_id=chapter_id,
            stage="stage2",
            model="nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b",
            messages=[{"role": "user", "content": "first"}],
        )
        gateway.complete(
            project_id=project_id,
            chapter_id=chapter_id,
            stage="stage2",
            model="nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b",
            messages=[{"role": "user", "content": "second"}],
        )
        assert len(sleeps) == 1
        assert 2.5 <= sleeps[0] <= 3.1
    finally:
        engine.dispose()


def test_single_transient_outage_with_retries_does_not_trip_breaker(
    tmp_data_dir: Path,
) -> None:
    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    configured = settings.model_copy(
        update={
            "llm_max_retries": 3,
            "circuit_breaker_max_consecutive_failures": 3,
        }
    )

    try:
        gateway = LLMGateway(
            engine=engine,
            settings=configured,
            completion_fn=lambda **_kwargs: (_ for _ in ()).throw(TimeoutError("transient")),
            sleep_fn=lambda _s: None,
        )
        # Одна логічна помилка після 4 спроб (1 + 3 ретраї) не повинна одразу зривати Breaker
        with pytest.raises(LLMProviderError):
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="test-model",
                messages=[{"role": "user", "content": "test"}],
            )
    finally:
        engine.dispose()


def test_non_retryable_4xx_fails_fast_and_redacts_secret(tmp_data_dir: Path) -> None:
    class AuthenticationError(Exception):
        status_code = 401

    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    configured = settings.model_copy(
        update={
            "llm_max_retries": 3,
            "gemini_api_key": SecretStr("AIzaVerySecretTokenXYZ999"),
        }
    )
    calls = 0

    def _auth_fail(**_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        raise AuthenticationError("Invalid key AIzaVerySecretTokenXYZ999")

    try:
        gateway = LLMGateway(
            engine=engine,
            settings=configured,
            completion_fn=_auth_fail,
            sleep_fn=lambda _s: None,
        )
        with pytest.raises(LLMProviderError) as exc_info:
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="gemini/gemini-2.5-flash",
                messages=[{"role": "user", "content": "test"}],
            )
        assert calls == 1
        assert "AIzaVerySecretTokenXYZ999" not in str(exc_info.value)
        assert "[REDACTED]" in str(exc_info.value)
    finally:
        engine.dispose()


def test_safety_exception_and_structured_refusal_halt_without_retries(
    tmp_data_dir: Path,
) -> None:
    class ContentPolicyViolationError(Exception):
        status_code = 400

    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    try:
        gateway = LLMGateway(
            engine=engine,
            settings=settings,
            completion_fn=lambda **_kwargs: (_ for _ in ()).throw(
                ContentPolicyViolationError("blocked by policy")
            ),
            sleep_fn=lambda _s: None,
        )
        with pytest.raises(SafetyRefusalError):
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "test"}],
            )

        # Також перевіряємо message.refusal + фіксацію витрат до SafetyRefusalError
        gateway._completion_fn = lambda **_kwargs: {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": "", "refusal": "Cannot comply"},
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10},
        }
        with pytest.raises(SafetyRefusalError) as refusal_exc:
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "test"}],
            )
        assert refusal_exc.value.finish_reason == "refusal"

        with get_session(engine) as session:
            logs = session.exec(select(ApiUsageLog)).all()
            assert len(logs) == 1
            assert logs[0].input_tokens == 50
    finally:
        engine.dispose()


def test_token_budget_precheck_and_unlock_reset(tmp_data_dir: Path) -> None:
    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    configured = settings.model_copy(update={"circuit_breaker_token_budget_limit": 200})

    try:
        gateway = LLMGateway(
            engine=engine,
            settings=configured,
            completion_fn=lambda **_kwargs: _make_mock_response(
                prompt_tokens=150,
                completion_tokens=100,
            ),
            sleep_fn=lambda _s: None,
        )
        with pytest.raises(CircuitBreakerError) as exc_info:
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="test-model",
                messages=[{"role": "user", "content": "test"}],
            )
        assert exc_info.value.reason == "token_budget_exceeded"

        gateway.unlock_circuit_breaker(project_id)
        gateway._completion_fn = lambda **_kwargs: _make_mock_response(
            prompt_tokens=80,
            completion_tokens=40,
        )
        ok = gateway.complete(
            project_id=project_id,
            chapter_id=chapter_id,
            stage="stage2",
            model="test-model",
            messages=[{"role": "user", "content": "test"}],
        )
        assert ok.output_tokens == 40
    finally:
        engine.dispose()


def test_cjk_repetition_loop_and_source_token_estimate_ratio(tmp_data_dir: Path) -> None:
    cjk_phrase = "彼はその暗い部屋に入った。"
    assert has_ngram_repetition_loop(cjk_phrase * 6, max_repeats=6) is True

    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    try:
        gateway = LLMGateway(
            engine=engine,
            settings=settings,
            completion_fn=lambda **_kwargs: _make_mock_response(
                content="унікальний переклад без жодного повторення речень",
                prompt_tokens=5000,  # великий системний кеш/глосарій
                completion_tokens=300,  # > 2.5x відносно 80 source_token_estimate
            ),
            sleep_fn=lambda _s: None,
        )
        with pytest.raises(CircuitBreakerError) as exc_info:
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="test-model",
                messages=[{"role": "user", "content": "test"}],
                source_token_estimate=80,
            )
        assert exc_info.value.reason == "output_ratio_exceeded"
    finally:
        engine.dispose()


def test_estimate_cost_usd_uses_local_cost_map_without_importing_litellm() -> None:
    was_loaded = "litellm" in sys.modules
    batch_cost = LLMGateway.estimate_cost_usd(
        "openai/gpt-4o-mini",
        1000,
        0,
        500,
        is_batch=True,
    )
    realtime_cost = LLMGateway.estimate_cost_usd(
        "openai/gpt-4o-mini",
        1000,
        0,
        500,
        is_batch=False,
    )
    assert batch_cost > 0.0
    assert pytest.approx(batch_cost * 2.0) == realtime_cost
    if not was_loaded:
        assert "litellm" not in sys.modules


def test_load_litellm_enables_drop_params_and_fails_fast_on_unsupported(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib
    from types import SimpleNamespace

    from app.services.llm_gateway import _load_litellm

    fake_litellm = SimpleNamespace(drop_params=False)
    monkeypatch.setattr(importlib, "import_module", lambda name: fake_litellm)
    loaded = _load_litellm()
    assert loaded is fake_litellm
    assert loaded.drop_params is True

    class UnsupportedParamsError(Exception):
        pass

    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    configured = settings.model_copy(update={"llm_max_retries": 3})
    calls = 0

    def _fail_unsupported(**_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        raise UnsupportedParamsError("temperature unsupported")

    try:
        gateway = LLMGateway(
            engine=engine,
            settings=configured,
            completion_fn=_fail_unsupported,
            sleep_fn=lambda _s: None,
        )
        with pytest.raises(LLMProviderError):
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="gemini/gemini-3.5-flash-lite",
                messages=[{"role": "user", "content": "test"}],
            )
        assert calls == 1
    finally:
        engine.dispose()


def test_watchdog_allows_stage1_and_short_chapter_reasoning_overhead(
    tmp_data_dir: Path,
) -> None:
    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    try:
        gateway = LLMGateway(
            engine=engine,
            settings=settings,
            completion_fn=lambda **_kwargs: _make_mock_response(
                content='{"entities": [], "chapter_summary": "Пролог.", "flags": []}',
                prompt_tokens=1500,
                completion_tokens=662,
            ),
            sleep_fn=lambda _s: None,
        )

        # На Етапі 1 навіть при 12 токенах оригіналу 662 токени JSON/reasoning не триплять breaker
        s1_resp = gateway.complete(
            project_id=project_id,
            chapter_id=chapter_id,
            stage="stage1",
            model="openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
            messages=[{"role": "user", "content": "Title"}],
            source_token_estimate=12,
        )
        assert s1_resp.output_tokens == 662

        # Для дуже коротких глав (<40 токенів) 662 токени на Stage 2 не триплять breaker
        s2_short = gateway.complete(
            project_id=project_id,
            chapter_id=chapter_id,
            stage="stage2",
            model="test-model",
            messages=[{"role": "user", "content": "Title"}],
            source_token_estimate=12,
        )
        assert s2_short.output_tokens == 662

        # Але аномальне роздування (>= 1000 токенів) навіть для короткої глави усе одно блокується
        gateway._completion_fn = lambda **_kwargs: _make_mock_response(
            content="унікальний текст перекладу",
            prompt_tokens=100,
            completion_tokens=1200,
        )
        with pytest.raises(CircuitBreakerError) as exc_info:
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="test-model",
                messages=[{"role": "user", "content": "Title"}],
                source_token_estimate=12,
            )
        assert exc_info.value.reason == "output_ratio_exceeded"
    finally:
        engine.dispose()


def test_consecutive_failures_persist_across_gateway_instances_and_reset_on_unlock(
    tmp_data_dir: Path,
) -> None:
    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    try:
        gw1 = LLMGateway(engine=engine, settings=settings, sleep_fn=lambda _s: None)
        gw1.record_failure(project_id=project_id, chapter_id=chapter_id, detail="fail-1")
        gw1.record_failure(project_id=project_id, chapter_id=chapter_id, detail="fail-2")

        with get_session(engine) as session:
            project = session.get(Project, project_id)
            assert project is not None
            assert project.consecutive_failures == 2
            assert project.circuit_breaker_tripped is False

        # Симулюємо рестарт процесу новим екземпляром LLMGateway
        gw2 = LLMGateway(engine=engine, settings=settings, sleep_fn=lambda _s: None)
        gw2.record_failure(project_id=project_id, chapter_id=chapter_id, detail="fail-3")

        with get_session(engine) as session:
            project = session.get(Project, project_id)
            assert project is not None
            assert project.consecutive_failures == 3
            assert project.circuit_breaker_tripped is False

        # 4-й послідовний збій (> 3) зриває Circuit Breaker
        with pytest.raises(CircuitBreakerError) as exc_info:
            gw2.record_failure(project_id=project_id, chapter_id=chapter_id, detail="fail-4")
        assert exc_info.value.reason == "consecutive_failures"

        gw2.unlock_circuit_breaker(project_id)
        with get_session(engine) as session:
            project = session.get(Project, project_id)
            assert project is not None
            assert project.circuit_breaker_tripped is False
            assert project.consecutive_failures == 0

        # Перевіряємо reset_failure_counter окремо
        gw2.record_failure(project_id=project_id, chapter_id=chapter_id, detail="fail-after-unlock")
        gw2.reset_failure_counter(project_id)
        with get_session(engine) as session:
            project = session.get(Project, project_id)
            assert project is not None
            assert project.consecutive_failures == 0
    finally:
        engine.dispose()


def test_check_circuit_breaker_and_budget_blocks_tripped_and_over_budget(
    tmp_data_dir: Path,
) -> None:
    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    configured = settings.model_copy(update={"circuit_breaker_token_budget_limit": 100})
    try:
        gateway = LLMGateway(engine=engine, settings=configured, sleep_fn=lambda _s: None)
        # Поки ліміт не перевищено і breaker відкритий — перевірка проходить
        gateway.check_circuit_breaker_and_budget(project_id, chapter_id=chapter_id)

        with get_session(engine) as session:
            session.add(
                ApiUsageLog(
                    project_id=project_id,
                    chapter_id=chapter_id,
                    stage="stage2",
                    model_name="test-model",
                    input_tokens=80,
                    cached_tokens=0,
                    output_tokens=50,
                    cost_usd=0.01,
                )
            )

        with pytest.raises(CircuitBreakerError) as budget_exc:
            gateway.check_circuit_breaker_and_budget(project_id, chapter_id=chapter_id)
        assert budget_exc.value.reason == "token_budget_exceeded"

        with pytest.raises(CircuitBreakerError) as tripped_exc:
            gateway.check_circuit_breaker_and_budget(project_id, chapter_id=chapter_id)
        assert tripped_exc.value.reason == "already_tripped"
    finally:
        engine.dispose()


def test_on_critical_event_invoked_on_safety_refusal_and_cb_trip(
    tmp_data_dir: Path,
) -> None:
    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    received: list[SystemEvent] = []

    def _collect(ev: SystemEvent) -> None:
        received.append(ev)

    try:
        gateway = LLMGateway(
            engine=engine,
            settings=settings,
            completion_fn=lambda **_kwargs: _make_mock_response(content="", finish_reason="SAFETY"),
            sleep_fn=lambda _s: None,
            on_critical_event=_collect,
        )
        with pytest.raises(SafetyRefusalError):
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert len(received) == 1
        assert received[0].category == "safety_refusal"
        assert received[0].level == EventLevel.CRITICAL
        assert received[0].id is not None

        # Зміна колбеку через set_critical_alert_callback + спрацювання CB
        received_cb: list[SystemEvent] = []
        gateway.set_critical_alert_callback(received_cb.append)
        gateway._completion_fn = lambda **_kwargs: _make_mock_response(
            content="унікальний текст без повторів",
            prompt_tokens=100,
            completion_tokens=400,
        )
        with pytest.raises(CircuitBreakerError):
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert len(received_cb) == 1
        assert received_cb[0].category == "circuit_breaker"
        assert received_cb[0].level == EventLevel.CRITICAL
        assert received_cb[0].id is not None

        # Помилка всередині колбеку не приховує SafetyRefusalError / CircuitBreakerError
        def _broken_cb(_ev: SystemEvent) -> None:
            raise RuntimeError("Notification failed")

        gateway.unlock_circuit_breaker(project_id)
        gateway.set_critical_alert_callback(_broken_cb)
        gateway._completion_fn = lambda **_kwargs: _make_mock_response(
            content="", finish_reason="SAFETY"
        )
        with pytest.raises(SafetyRefusalError):
            gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
            )
    finally:
        engine.dispose()


def test_trip_deduplicates_events_unlock_atomic_and_length_warning(
    tmp_data_dir: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from app.core.exceptions import PipelineError
    from app.db.models import BatchJob

    engine, settings, project_id, chapter_id = _setup_project_and_chapter(tmp_data_dir)
    try:
        gateway = LLMGateway(
            engine=engine,
            settings=settings,
            completion_fn=lambda **_kwargs: _make_mock_response(
                content="<translation>Обрізано</translation>",
                finish_reason="length",
            ),
            sleep_fn=lambda _s: None,
        )

        # 1. finish_reason=length пише попередження
        with caplog.at_level(logging.WARNING):
            resp = gateway.complete(
                project_id=project_id,
                chapter_id=chapter_id,
                stage="stage2",
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert resp.finish_reason == "length"
        assert any("finish_reason=length" in rec.message for rec in caplog.records)

        # 2. Подвійне спрацювання CB не дублює CRITICAL SystemEvent
        with pytest.raises(CircuitBreakerError):
            gateway._trip_circuit_breaker(
                project_id=project_id,
                chapter_id=chapter_id,
                reason="test_trip",
                message="First trip",
            )
        with pytest.raises(CircuitBreakerError):
            gateway._trip_circuit_breaker(
                project_id=project_id,
                chapter_id=chapter_id,
                reason="test_trip",
                message="Duplicate trip",
            )

        with get_session(engine) as session:
            cb_events = list(
                session.exec(
                    select(SystemEvent)
                    .where(SystemEvent.project_id == project_id)
                    .where(SystemEvent.category == "circuit_breaker")
                    .where(SystemEvent.level == EventLevel.CRITICAL)
                ).all()
            )
            assert len(cb_events) == 1

            # Створюємо paused_cb пакет для перевірки атомарного відновлення
            paused_job = BatchJob(
                project_id=project_id,
                provider="openai",
                external_batch_id="b-paused-cb",
                stage="stage2",
                status="paused_cb",
            )
            session.add(paused_job)
            session.flush()
            assert paused_job.id is not None
            paused_job_id = paused_job.id

        # 3. Неіснуючий проєкт -> PipelineError
        with pytest.raises(PipelineError):
            gateway.unlock_circuit_breaker(999999)

        # 4. Атомарне розблокування: CB=False, failures=0, подія resolved, paused_cb -> in_progress
        gateway.unlock_circuit_breaker(project_id)
        with get_session(engine) as session:
            proj = session.get(Project, project_id)
            assert proj is not None
            assert proj.circuit_breaker_tripped is False
            assert proj.consecutive_failures == 0

            unresolved = list(
                session.exec(
                    select(SystemEvent)
                    .where(SystemEvent.project_id == project_id)
                    .where(SystemEvent.category == "circuit_breaker")
                    .where(SystemEvent.level == EventLevel.CRITICAL)
                ).all()
            )
            assert all(ev.is_resolved for ev in unresolved)

            job_after = session.get(BatchJob, paused_job_id)
            assert job_after is not None
            assert job_after.status == "in_progress"
    finally:
        engine.dispose()
