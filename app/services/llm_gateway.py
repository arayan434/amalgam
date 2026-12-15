"""Універсальний шлюз до LLM поверх LiteLLM із трекінгом витрат і Circuit Breaker."""

from __future__ import annotations

import logging
import random
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import litellm
from sqlalchemy import Engine, func
from sqlmodel import select

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    CircuitBreakerError,
    LLMProviderError,
    SafetyRefusalError,
)
from app.db.models import (
    ApiUsageLog,
    Chapter,
    ChapterStatus,
    EventLevel,
    Project,
    SystemEvent,
)
from app.db.session import get_engine, get_session

logger = logging.getLogger(__name__)

SAFETY_FINISH_REASONS: frozenset[str] = frozenset({"content_filter", "safety", "refusal"})
MIN_OUTPUT_TOKENS_FOR_RATIO_CHECK: int = 200
NGRAM_SIZE: int = 8

CompletionCallable = Callable[..., Any]


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Структурований результат виклику LLM із метриками токенів та вартості."""

    content: str
    model_name: str
    finish_reason: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_usd: float


def has_ngram_repetition_loop(
    text: str,
    *,
    ngram_size: int = NGRAM_SIZE,
    max_repeats: int = 6,
) -> bool:
    """Перевіряє текст на петлю генерації (аномальні повтори n-грам)."""
    tokens = re.findall(r"\S+", text.lower())
    if len(tokens) < ngram_size * max_repeats:
        return False

    counts: Counter[tuple[str, ...]] = Counter()
    for idx in range(len(tokens) - ngram_size + 1):
        gram = tuple(tokens[idx : idx + ngram_size])
        counts[gram] += 1
        if counts[gram] >= max_repeats:
            return True
    return False


def _read_attr(obj: Any, key: str, default: Any = None) -> Any:
    """Безпечно зчитує поле з dict або об'єкта відповіді LiteLLM."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_usage_metrics(response: Any) -> tuple[int, int, int]:
    """Витягує (input_tokens, cached_tokens, output_tokens) із відповіді LiteLLM."""
    usage = _read_attr(response, "usage")
    input_tokens = int(_read_attr(usage, "prompt_tokens", 0) or 0)
    output_tokens = int(_read_attr(usage, "completion_tokens", 0) or 0)

    prompt_details = _read_attr(usage, "prompt_tokens_details")
    cached_tokens = int(_read_attr(prompt_details, "cached_tokens", 0) or 0)
    if cached_tokens == 0:
        cached_tokens = int(_read_attr(usage, "cache_read_input_tokens", 0) or 0)

    return max(0, input_tokens), max(0, cached_tokens), max(0, output_tokens)


def _extract_choice_content_and_reason(response: Any) -> tuple[str, str]:
    """Витягує текст відповіді та finish_reason із першого choice."""
    choices = _read_attr(response, "choices")
    if not choices:
        raise LLMProviderError("Провайдер LLM повернув порожній список choices.")

    first_choice = choices[0]
    finish_reason = str(_read_attr(first_choice, "finish_reason", "stop") or "stop")
    message = _read_attr(first_choice, "message")
    raw_content = _read_attr(message, "content", "")
    content = raw_content if isinstance(raw_content, str) else ""
    return content, finish_reason


def _compute_cost_usd(response: Any) -> float:
    """Обчислює вартість запиту через LiteLLM; для невідомих/локальних моделей повертає 0.0."""
    try:
        cost = litellm.completion_cost(completion_response=response)
        return max(0.0, float(cost))
    except Exception:
        return 0.0


class LLMGateway:
    """Тонкий шлюз до LLM із контролем витрат, Safety Refusal Halt та Circuit Breaker."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        settings: Settings | None = None,
        completion_fn: CompletionCallable | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings or get_settings()
        self._engine = engine or get_engine(self._settings)
        self._completion_fn = completion_fn or litellm.completion
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()
        self._consecutive_failures: dict[int, int] = {}

    def complete(
        self,
        *,
        project_id: int,
        stage: str,
        model: str,
        messages: list[dict[str, Any]],
        chapter_id: int | None = None,
        temperature: float = 0.3,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Виконує запит до LLM із перевірками безпеки, ретраями та логуванням витрат."""
        self._ensure_circuit_breaker_open(project_id)

        resolved_max_tokens = max_tokens or self._settings.llm_default_max_tokens
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": resolved_max_tokens,
            "timeout": self._settings.llm_timeout_seconds,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        raw_response = self._invoke_with_retries(
            project_id=project_id,
            chapter_id=chapter_id,
            kwargs=kwargs,
        )
        content, finish_reason = _extract_choice_content_and_reason(raw_response)

        if finish_reason.strip().lower() in SAFETY_FINISH_REASONS:
            self._handle_safety_refusal(
                project_id=project_id,
                chapter_id=chapter_id,
                model_name=model,
                finish_reason=finish_reason,
            )

        input_tokens, cached_tokens, output_tokens = _extract_usage_metrics(raw_response)
        cost_usd = _compute_cost_usd(raw_response)

        self._record_usage(
            project_id=project_id,
            chapter_id=chapter_id,
            stage=stage,
            model_name=model,
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
        )
        self._check_watchdog_after_response(
            project_id=project_id,
            chapter_id=chapter_id,
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        self._reset_failure_counter(project_id)

        return LLMResponse(
            content=content,
            model_name=model,
            finish_reason=finish_reason,
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
        )

    def record_parsing_failure(
        self,
        project_id: int,
        *,
        chapter_id: int | None = None,
        detail: str = "Помилка парсингу відповіді LLM",
    ) -> None:
        """Реєструє збій парсингу (JSON/XML) у лічильнику Circuit Breaker."""
        self._register_failure(
            project_id=project_id,
            chapter_id=chapter_id,
            detail=detail,
        )

    def unlock_circuit_breaker(self, project_id: int) -> None:
        """Ручне розблокування конвеєра користувачем після спрацювання Circuit Breaker."""
        with self._lock:
            self._consecutive_failures[project_id] = 0

        with get_session(self._engine) as session:
            project = session.get(Project, project_id)
            if project is not None:
                project.circuit_breaker_tripped = False
                session.add(project)
            session.add(
                SystemEvent(
                    project_id=project_id,
                    level=EventLevel.INFO,
                    category="circuit_breaker",
                    message="Конвеєр розблоковано вручну користувачем.",
                    is_resolved=True,
                )
            )

    def _ensure_circuit_breaker_open(self, project_id: int) -> None:
        """Блокує виклик (Fail-Closed), якщо для проєкту вже активовано Circuit Breaker."""
        with get_session(self._engine) as session:
            project = session.get(Project, project_id)
            if project is not None and project.circuit_breaker_tripped:
                raise CircuitBreakerError(
                    "Конвеєр заблоковано сторожовим механізмом (Circuit Breaker). "
                    "Потрібне ручне розблокування.",
                    reason="already_tripped",
                    project_id=project_id,
                )

    def _invoke_with_retries(
        self,
        *,
        project_id: int,
        chapter_id: int | None,
        kwargs: dict[str, Any],
    ) -> Any:
        """Виконує виклик LLM з обмеженими ретраями та експоненційною затримкою."""
        max_attempts = self._settings.llm_max_retries + 1
        last_error: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                return self._completion_fn(**kwargs)
            except (SafetyRefusalError, CircuitBreakerError):
                raise
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Збій виклику LLM (спроба %d/%d, project_id=%d): %s",
                    attempt,
                    max_attempts,
                    project_id,
                    type(exc).__name__,
                )
                self._register_failure(
                    project_id=project_id,
                    chapter_id=chapter_id,
                    detail=f"Помилка LLM API ({type(exc).__name__})",
                )
                if attempt < max_attempts:
                    backoff = (2.0 ** (attempt - 1)) + random.uniform(0.0, 0.5)  # noqa: S311
                    self._sleep_fn(backoff)

        raise LLMProviderError(
            f"Не вдалося отримати відповідь LLM після {max_attempts} спроб: {last_error}"
        ) from last_error

    def _handle_safety_refusal(
        self,
        *,
        project_id: int,
        chapter_id: int | None,
        model_name: str,
        finish_reason: str,
    ) -> None:
        """Safety Refusal Halt: без ретраїв переводить главу в error і пише CRITICAL."""
        message = (
            f"Відмова фільтра безпеки моделі '{model_name}' "
            f"(finish_reason='{finish_reason}'). Чергу зупинено."
        )
        with get_session(self._engine) as session:
            if chapter_id is not None:
                chapter = session.get(Chapter, chapter_id)
                if chapter is not None:
                    chapter.status = ChapterStatus.ERROR
                    session.add(chapter)
            session.add(
                SystemEvent(
                    project_id=project_id,
                    chapter_id=chapter_id,
                    level=EventLevel.CRITICAL,
                    category="safety_refusal",
                    message=message,
                    is_resolved=False,
                )
            )

        raise SafetyRefusalError(
            message,
            finish_reason=finish_reason,
            model_name=model_name,
        )

    def _check_watchdog_after_response(
        self,
        *,
        project_id: int,
        chapter_id: int | None,
        content: str,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        """Перевіряє відповідь на петлі генерації та перевищення бюджету токенів."""
        ratio_limit = self._settings.circuit_breaker_output_ratio_limit
        if (
            input_tokens > 0
            and output_tokens >= MIN_OUTPUT_TOKENS_FOR_RATIO_CHECK
            and output_tokens > input_tokens * ratio_limit
        ):
            self._trip_circuit_breaker(
                project_id=project_id,
                chapter_id=chapter_id,
                reason="output_ratio_exceeded",
                message=(
                    f"Аномальне роздування відповіді: output_tokens={output_tokens} "
                    f"> {ratio_limit}x від input_tokens={input_tokens}."
                ),
            )

        if has_ngram_repetition_loop(
            content,
            max_repeats=self._settings.circuit_breaker_max_ngram_repeats,
        ):
            self._trip_circuit_breaker(
                project_id=project_id,
                chapter_id=chapter_id,
                reason="repetition_loop",
                message="Виявлено петлю генерації (повторювані n-грами у відповіді моделі).",
            )

        total_tokens = self._get_project_total_tokens(project_id)
        if total_tokens > self._settings.circuit_breaker_token_budget_limit:
            self._trip_circuit_breaker(
                project_id=project_id,
                chapter_id=chapter_id,
                reason="token_budget_exceeded",
                message=(
                    f"Перевищено ліміт бюджету токенів проєкту: {total_tokens} "
                    f"> {self._settings.circuit_breaker_token_budget_limit}."
                ),
            )

    def _register_failure(
        self,
        *,
        project_id: int,
        chapter_id: int | None,
        detail: str,
    ) -> None:
        """Збільшує лічильник послідовних збоїв і активує Circuit Breaker при > N збоях."""
        with self._lock:
            count = self._consecutive_failures.get(project_id, 0) + 1
            self._consecutive_failures[project_id] = count

        if count > self._settings.circuit_breaker_max_consecutive_failures:
            self._trip_circuit_breaker(
                project_id=project_id,
                chapter_id=chapter_id,
                reason="consecutive_failures",
                message=(
                    f"Зафіксовано {count} послідовних збоїв API/парсингу "
                    f"(ліміт: {self._settings.circuit_breaker_max_consecutive_failures}). "
                    f"Остання причина: {detail}."
                ),
            )

    def _reset_failure_counter(self, project_id: int) -> None:
        with self._lock:
            self._consecutive_failures[project_id] = 0

    def _trip_circuit_breaker(
        self,
        *,
        project_id: int,
        chapter_id: int | None,
        reason: str,
        message: str,
    ) -> None:
        """Блокує проєкт у БД, записує CRITICAL-подію та кидає CircuitBreakerError."""
        with get_session(self._engine) as session:
            project = session.get(Project, project_id)
            if project is not None:
                project.circuit_breaker_tripped = True
                session.add(project)
            if chapter_id is not None:
                chapter = session.get(Chapter, chapter_id)
                if chapter is not None:
                    chapter.status = ChapterStatus.ERROR
                    session.add(chapter)
            session.add(
                SystemEvent(
                    project_id=project_id,
                    chapter_id=chapter_id,
                    level=EventLevel.CRITICAL,
                    category="circuit_breaker",
                    message=message,
                    is_resolved=False,
                )
            )

        raise CircuitBreakerError(message, reason=reason, project_id=project_id)

    def _record_usage(
        self,
        *,
        project_id: int,
        chapter_id: int | None,
        stage: str,
        model_name: str,
        input_tokens: int,
        cached_tokens: int,
        output_tokens: int,
        cost_usd: float,
    ) -> None:
        with get_session(self._engine) as session:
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

    def _get_project_total_tokens(self, project_id: int) -> int:
        with get_session(self._engine) as session:
            stmt = select(
                func.coalesce(func.sum(ApiUsageLog.input_tokens + ApiUsageLog.output_tokens), 0)
            ).where(ApiUsageLog.project_id == project_id)
            total = session.exec(stmt).one()
            return int(total or 0)
