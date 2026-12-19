"""Універсальний шлюз до LLM поверх LiteLLM із трекінгом витрат і Circuit Breaker."""

from __future__ import annotations

import email.utils
import importlib
import importlib.util
import json
import logging
import os
import random
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, func, update
from sqlmodel import col, select

from app.core.config import Settings, get_settings, normalize_litellm_model_name
from app.core.exceptions import (
    CircuitBreakerError,
    LLMProviderError,
    PipelineError,
    SafetyRefusalError,
)
from app.db.models import (
    ApiUsageLog,
    BatchJob,
    Chapter,
    ChapterStatus,
    EventLevel,
    Project,
    SystemEvent,
)
from app.db.session import get_engine, get_session

logger = logging.getLogger(__name__)

SAFETY_FINISH_REASONS: frozenset[str] = frozenset(
    {"content_filter", "safety", "refusal", "content_policy_violation"}
)
MIN_OUTPUT_TOKENS_FOR_RATIO_CHECK: int = 200
MIN_SHORT_CHAPTER_OUTPUT_TOKENS: int = 1000
MIN_STAGE1_OUTPUT_TOKENS_FOR_RATIO_CHECK: int = 2000
SHORT_CHAPTER_BASELINE_TOKENS: int = 40
NGRAM_SIZE: int = 8
CJK_NGRAM_SIZE: int = 12
NON_RETRYABLE_ERROR_NAMES: frozenset[str] = frozenset(
    {
        "AuthenticationError",
        "PermissionDeniedError",
        "BadRequestError",
        "NotFoundError",
        "UnprocessableEntityError",
        "ContextWindowExceededError",
        "InvalidRequestError",
        "UnsupportedParamsError",
    }
)
RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({408, 409, 429})
_BUDGET_RESET_RE = re.compile(r"reset_after_log_id=(\d+)")
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_-]{10,}"),
    re.compile(r"sk-[0-9A-Za-z_-]{10,}"),
    re.compile(r"nvapi-[0-9A-Za-z_-]{10,}"),
    re.compile(r"(?i)(api[_-]?key|token|authorization)\s*[=:]\s*\S+"),
)

CompletionCallable = Callable[..., Any]


def _load_litellm() -> Any:
    """Ліниво завантажує litellm із вимкненим мережевим оновленням карти цін."""
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    module: Any = importlib.import_module("litellm")
    # Нові/thinking-моделі (Gemini 3.5+, OpenAI o-серії) можуть не приймати окремі параметри
    # на кшталт temperature; drop_params=True безпечно відфільтровує непідтримувані параметри.
    if getattr(module, "drop_params", None) is not True:
        module.drop_params = True
    return module


@lru_cache(maxsize=1)
def _load_local_model_cost_map() -> dict[str, dict[str, Any]]:
    """Зчитує вбудовану карту тарифів LiteLLM напряму з JSON без імпорту litellm."""
    try:
        spec = importlib.util.find_spec("litellm")
    except (ImportError, ValueError):
        return {}
    if spec is None or not spec.origin:
        return {}

    pkg_dir = Path(spec.origin).parent
    for filename in (
        "model_prices_and_context_window_backup.json",
        "model_prices_and_context_window.json",
    ):
        candidate = pkg_dir / filename
        if not candidate.is_file():
            continue
        try:
            raw = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(raw, dict):
            return {
                str(key): value
                for key, value in raw.items()
                if isinstance(value, dict)
            }
    return {}


def _lookup_model_pricing(
    cost_map: dict[str, dict[str, Any]],
    model: str,
) -> dict[str, Any] | None:
    """Шукає запис тарифу за точною назвою, без префікса провайдера та в lowercase."""
    candidates: list[str] = []
    stripped = model.strip()
    if stripped:
        candidates.append(stripped)
        if "/" in stripped:
            candidates.append(stripped.split("/", 1)[1])
    for candidate in list(candidates):
        lowered = candidate.lower()
        if lowered not in candidates:
            candidates.append(lowered)

    for key in candidates:
        entry = cost_map.get(key)
        if entry is not None:
            return entry
    return None


def _redact_sensitive_text(text: str, *secrets: str | None) -> str:
    """Приховує API-ключі та чутливі токени у повідомленнях про помилки."""
    sanitized = text
    for secret in secrets:
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized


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


def _has_repeated_chunks(sequence: str | list[str], window: int, max_repeats: int) -> bool:
    """Повертає True, якщо будь-яка підпослідовність довжини window трапляється >= max_repeats."""
    if len(sequence) < window * max_repeats:
        return False

    counts: Counter[Any] = Counter()
    for idx in range(len(sequence) - window + 1):
        gram = tuple(sequence[idx : idx + window]) if isinstance(sequence, list) else sequence[
            idx : idx + window
        ]
        counts[gram] += 1
        if counts[gram] >= max_repeats:
            return True
    return False


def has_ngram_repetition_loop(
    text: str,
    *,
    ngram_size: int = NGRAM_SIZE,
    max_repeats: int = 6,
) -> bool:
    """Перевіряє текст (слівний або безпробільний CJK) на петлю генерації."""
    if max_repeats <= 1 or not text:
        return False

    tokens = re.findall(r"\S+", text.lower())
    if _has_repeated_chunks(tokens, ngram_size, max_repeats):
        return True

    compact = re.sub(r"\s+", "", text)
    if not compact:
        return False

    cjk_count = len(_CJK_CHAR_RE.findall(compact))
    if cjk_count >= 24 or (cjk_count / len(compact)) >= 0.25:
        char_window = max(10, ngram_size + 4) if ngram_size != NGRAM_SIZE else CJK_NGRAM_SIZE
        return _has_repeated_chunks(compact, char_window, max_repeats)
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
    """Витягує текст відповіді та нормалізований finish_reason із першого choice."""
    choices = _read_attr(response, "choices")
    if not choices:
        raise LLMProviderError("Провайдер LLM повернув порожній список choices.")

    first_choice = choices[0]
    finish_reason = str(_read_attr(first_choice, "finish_reason", "stop") or "stop")
    message = _read_attr(first_choice, "message")
    raw_content = _read_attr(message, "content", "")
    refusal = _read_attr(message, "refusal")
    if (
        isinstance(refusal, str)
        and refusal.strip()
        and finish_reason.strip().lower() not in SAFETY_FINISH_REASONS
    ):
        finish_reason = "refusal"

    content = raw_content if isinstance(raw_content, str) else ""
    return content, finish_reason


def _compute_cost_usd(response: Any) -> float:
    """Обчислює вартість запиту через LiteLLM; для невідомих/тестових відповідей повертає 0.0."""
    if isinstance(response, dict) and "model" not in response:
        return 0.0
    try:
        litellm = _load_litellm()
        cost = litellm.completion_cost(completion_response=response)
        return max(0.0, float(cost))
    except Exception:
        return 0.0


def _is_safety_exception(exc: Exception) -> bool:
    """Визначає, чи є виняток провайдера відмовою фільтра безпеки."""
    name = type(exc).__name__.lower()
    if "contentpolicy" in name or "safety" in name:
        return True
    detail = str(exc).lower()
    return "content_policy" in detail or "safety_block" in detail


def _is_non_retryable_error(exc: Exception) -> bool:
    """Повертає True для фатальних клієнтських помилок 4xx, де ретраї шкідливі."""
    if type(exc).__name__ in NON_RETRYABLE_ERROR_NAMES:
        return True
    status_code = getattr(exc, "status_code", None)
    return (
        isinstance(status_code, int)
        and 400 <= status_code < 500
        and status_code not in RETRYABLE_HTTP_STATUS_CODES
    )


def _is_rate_limit_error(exc: Exception) -> bool:
    """Визначає помилку обмеження частоти запитів (HTTP 429 / RateLimitError)."""
    if getattr(exc, "status_code", None) == 429:
        return True
    return "ratelimit" in type(exc).__name__.lower()


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    """Зчитує затримку з Retry-After (секунди або HTTP-date) або X-RateLimit-Reset."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return None

    raw_retry_after = headers.get("retry-after") or headers.get("Retry-After")
    if raw_retry_after is not None:
        cleaned = str(raw_retry_after).strip()
        try:
            parsed = float(cleaned)
            if parsed > 0:
                return min(60.0, max(1.0, parsed))
        except ValueError:
            try:
                retry_dt = email.utils.parsedate_to_datetime(cleaned)
                if retry_dt.tzinfo is None:
                    retry_dt = retry_dt.replace(tzinfo=UTC)
                delta = (retry_dt - datetime.now(UTC)).total_seconds()
                if delta > 0:
                    return min(60.0, max(1.0, delta))
            except (TypeError, ValueError, OverflowError):
                pass

    raw_reset = headers.get("x-ratelimit-reset") or headers.get("X-RateLimit-Reset")
    if raw_reset is not None:
        try:
            reset_val = float(str(raw_reset).strip())
        except ValueError:
            return None
        now_ts = time.time()
        delta = (reset_val - now_ts) if reset_val > 1_000_000_000 else reset_val
        if delta > 0:
            return min(60.0, max(1.0, delta))
    return None


def _extract_rate_limit_headers_summary(exc: Exception) -> str:
    """Формує короткий рядок діагностичних rate-limit заголовків для логу."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return ""
    parts: list[str] = []
    for name in (
        "retry-after",
        "x-ratelimit-limit",
        "x-ratelimit-remaining",
        "x-ratelimit-reset",
    ):
        value = headers.get(name) or headers.get(name.title())
        if value is not None and str(value).strip():
            parts.append(f"{name}={str(value).strip()}")
    return ", ".join(parts)


def _compute_retry_backoff_seconds(exc: Exception, attempt: int) -> float:
    """Обчислює затримку перед повтором із урахуванням HTTP 429 та Retry-After."""
    if _is_rate_limit_error(exc):
        retry_after = _extract_retry_after_seconds(exc)
        if retry_after is not None:
            return retry_after + random.uniform(0.1, 0.8)  # noqa: S311
        return min(30.0, 4.0 * (2.0 ** (attempt - 1))) + random.uniform(0.0, 1.0)  # noqa: S311
    return (2.0 ** (attempt - 1)) + random.uniform(0.0, 0.5)  # noqa: S311


class LLMGateway:
    """Тонкий шлюз до LLM із контролем витрат, Safety Refusal Halt та Circuit Breaker."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        settings: Settings | None = None,
        completion_fn: CompletionCallable | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        on_critical_event: Callable[[SystemEvent], None] | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._engine = engine or get_engine(self._settings)
        self._completion_fn: CompletionCallable | None = completion_fn
        self._sleep_fn = sleep_fn
        self._on_critical_event = on_critical_event
        self._lock = threading.Lock()
        self._provider_last_request_at: dict[str, float] = {}

    def set_critical_alert_callback(
        self,
        callback: Callable[[SystemEvent], None] | None,
    ) -> None:
        """Встановлює або знімає колбек для CRITICAL-подій шлюзу LLM."""
        self._on_critical_event = callback

    @staticmethod
    def estimate_cost_usd(
        model: str,
        input_tokens: int,
        cached_tokens: int,
        output_tokens: int,
        *,
        is_batch: bool = False,
    ) -> float:
        """Оцінює вартість виклику або batch-операції за лічильниками токенів."""
        prompt_tokens = max(0, int(input_tokens))
        cached = max(0, min(prompt_tokens, int(cached_tokens)))
        completion_tokens = max(0, int(output_tokens))
        if prompt_tokens == 0 and completion_tokens == 0:
            return 0.0

        cost_map = _load_local_model_cost_map()
        if cost_map:
            entry = _lookup_model_pricing(cost_map, model)
            if entry is None:
                return 0.0
            try:
                input_rate = float(entry.get("input_cost_per_token") or 0.0)
                cached_raw = entry.get("cache_read_input_token_cost")
                cached_rate = float(cached_raw) if cached_raw is not None else input_rate
                output_rate = float(entry.get("output_cost_per_token") or 0.0)
            except (TypeError, ValueError):
                return 0.0
            uncached_tokens = max(0, prompt_tokens - cached)
            total = max(
                0.0,
                (uncached_tokens * input_rate)
                + (cached * cached_rate)
                + (completion_tokens * output_rate),
            )
            return total * 0.5 if is_batch else total

        try:
            litellm = _load_litellm()
            try:
                prompt_cost, completion_cost = litellm.cost_per_token(
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cache_read_input_tokens=cached,
                )
            except TypeError:
                prompt_cost, completion_cost = litellm.cost_per_token(
                    model=model,
                    prompt_tokens=max(0, prompt_tokens - cached),
                    completion_tokens=completion_tokens,
                )
            total = max(0.0, float(prompt_cost) + float(completion_cost))
            return total * 0.5 if is_batch else total
        except Exception:
            return 0.0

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
        source_token_estimate: int | None = None,
    ) -> LLMResponse:
        """Виконує запит до LLM із перевірками бюджету, безпеки, ретраями та трекінгом."""
        self._ensure_circuit_breaker_open(project_id, chapter_id=chapter_id)

        api_key, api_base = self._settings.resolve_provider_credentials(model)
        request_model = normalize_litellm_model_name(model)
        resolved_max_tokens = max_tokens or self._settings.llm_default_max_tokens
        kwargs: dict[str, Any] = {
            "model": request_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": resolved_max_tokens,
            "timeout": self._settings.llm_timeout_seconds,
            "num_retries": 0,
            "max_retries": 0,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        if api_key:
            kwargs["api_key"] = api_key
        if api_base:
            kwargs["api_base"] = api_base

        raw_response = self._invoke_with_retries(
            project_id=project_id,
            chapter_id=chapter_id,
            model=model,
            kwargs=kwargs,
            secret_value=api_key,
        )
        content, finish_reason = _extract_choice_content_and_reason(raw_response)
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

        if finish_reason.strip().lower() in SAFETY_FINISH_REASONS:
            self._handle_safety_refusal(
                project_id=project_id,
                chapter_id=chapter_id,
                model_name=model,
                finish_reason=finish_reason,
            )

        if finish_reason.strip().lower() == "length":
            logger.warning(
                "Відповідь LLM обрізано через ліміт токенів (finish_reason=length, "
                "project_id=%d, chapter_id=%s, stage=%s, model=%s, max_tokens=%d, "
                "output_tokens=%d).",
                project_id,
                chapter_id,
                stage,
                model,
                resolved_max_tokens,
                output_tokens,
            )

        self.check_output_watchdog(
            project_id=project_id,
            chapter_id=chapter_id,
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            source_token_estimate=source_token_estimate,
            stage=stage,
        )
        self.reset_failure_counter(project_id)

        return LLMResponse(
            content=content,
            model_name=model,
            finish_reason=finish_reason,
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
        )

    def check_output_watchdog(
        self,
        *,
        project_id: int,
        chapter_id: int | None,
        content: str,
        input_tokens: int,
        output_tokens: int,
        source_token_estimate: int | None = None,
        stage: str = "stage2",
    ) -> None:
        """Публічна перевірка результату (Realtime або Batch) на петлі, роздування та бюджет."""
        self._check_watchdog_after_response(
            project_id=project_id,
            chapter_id=chapter_id,
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            source_token_estimate=source_token_estimate,
            stage=stage,
        )

    def check_circuit_breaker_and_budget(
        self,
        project_id: int,
        *,
        chapter_id: int | None = None,
    ) -> None:
        """Публічна перевірка стану Circuit Breaker та бюджету токенів перед запуском."""
        self._ensure_circuit_breaker_open(project_id, chapter_id=chapter_id)

    def record_failure(
        self,
        *,
        project_id: int,
        chapter_id: int | None = None,
        detail: str,
    ) -> None:
        """Реєструє збій API/Batch/парсингу у персистентному лічильнику Circuit Breaker."""
        self._register_failure(
            project_id=project_id,
            chapter_id=chapter_id,
            detail=detail,
        )

    def reset_failure_counter(self, project_id: int) -> None:
        """Скидає лічильник послідовних збоїв проєкту в БД."""
        with self._lock, get_session(self._engine) as session:
            session.execute(
                update(Project)
                .where(col(Project.id) == project_id)
                .values(consecutive_failures=0)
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
        """Атомарно розблоковує конвеєр, скидає лічильник збоїв і відновлює paused_cb пакети."""
        with self._lock, get_session(self._engine) as session:
            project = session.get(Project, project_id)
            if project is None:
                raise PipelineError(f"Проєкт id={project_id} не знайдено.")

            project.circuit_breaker_tripped = False
            project.consecutive_failures = 0
            session.add(project)

            unresolved_cb_events = list(
                session.exec(
                    select(SystemEvent)
                    .where(SystemEvent.project_id == project_id)
                    .where(SystemEvent.category == "circuit_breaker")
                    .where(col(SystemEvent.is_resolved).is_(False))
                ).all()
            )
            for evt in unresolved_cb_events:
                evt.is_resolved = True
                session.add(evt)

            paused_jobs = list(
                session.exec(
                    select(BatchJob)
                    .where(BatchJob.project_id == project_id)
                    .where(BatchJob.status == "paused_cb")
                ).all()
            )
            for job in paused_jobs:
                job.status = "in_progress"
                session.add(job)

            max_log_id = int(
                session.exec(
                    select(func.coalesce(func.max(ApiUsageLog.id), 0)).where(
                        ApiUsageLog.project_id == project_id
                    )
                ).one()
                or 0
            )
            session.add(
                SystemEvent(
                    project_id=project_id,
                    level=EventLevel.INFO,
                    category="circuit_breaker",
                    message="Конвеєр розблоковано вручну користувачем.",
                    is_resolved=True,
                )
            )
            session.add(
                SystemEvent(
                    project_id=project_id,
                    level=EventLevel.INFO,
                    category="budget_reset",
                    message=(
                        "Точку обліку бюджету токенів оновлено після розблокування "
                        f"(reset_after_log_id={max_log_id})."
                    ),
                    is_resolved=True,
                )
            )

    def _ensure_circuit_breaker_open(
        self,
        project_id: int,
        *,
        chapter_id: int | None = None,
    ) -> None:
        """Блокує виклик (Fail-Closed), якщо активовано Circuit Breaker або ліміт бюджету."""
        with get_session(self._engine) as session:
            project = session.get(Project, project_id)
            if project is not None and project.circuit_breaker_tripped:
                raise CircuitBreakerError(
                    "Конвеєр заблоковано сторожовим механізмом (Circuit Breaker). "
                    "Потрібне ручне розблокування.",
                    reason="already_tripped",
                    project_id=project_id,
                )

        total_tokens = self._get_project_total_tokens(project_id)
        if total_tokens > self._settings.circuit_breaker_token_budget_limit:
            self._trip_circuit_breaker(
                project_id=project_id,
                chapter_id=chapter_id,
                reason="token_budget_exceeded",
                message=(
                    f"Вичерпано бюджет токенів проєкту перед запуском: {total_tokens} "
                    f"> {self._settings.circuit_breaker_token_budget_limit}."
                ),
            )

    def _pace_provider_request(self, model: str) -> None:
        """Забезпечує мінімальний інтервал між запитами до провайдерів із жорстким rate limit."""
        min_interval = self._settings.resolve_provider_min_interval_seconds(model)
        if min_interval <= 0.0:
            return
        provider_key = normalize_litellm_model_name(model).split("/", 1)[0].lower()
        wait_seconds = 0.0
        with self._lock:
            now = time.monotonic()
            last_at = self._provider_last_request_at.get(provider_key)
            if last_at is not None:
                elapsed = now - last_at
                if elapsed < min_interval:
                    wait_seconds = min_interval - elapsed
            self._provider_last_request_at[provider_key] = now + wait_seconds
        if wait_seconds > 0.0:
            self._sleep_fn(wait_seconds)

    def _invoke_with_retries(
        self,
        *,
        project_id: int,
        chapter_id: int | None,
        model: str,
        kwargs: dict[str, Any],
        secret_value: str | None,
    ) -> Any:
        """Виконує виклик LLM із розумними ретраями та одним обліком логічного збою."""
        completion_fn = self._completion_fn or _load_litellm().completion
        max_attempts = self._settings.llm_max_retries + 1
        last_error: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            self._pace_provider_request(model)
            try:
                return completion_fn(**kwargs)
            except (SafetyRefusalError, CircuitBreakerError):
                raise
            except Exception as exc:
                last_error = exc
                if _is_safety_exception(exc):
                    self._handle_safety_refusal(
                        project_id=project_id,
                        chapter_id=chapter_id,
                        model_name=model,
                        finish_reason="content_policy_violation",
                    )

                safe_exc = _redact_sensitive_text(str(exc), secret_value)[:400]
                rate_headers = (
                    _extract_rate_limit_headers_summary(exc) if _is_rate_limit_error(exc) else ""
                )
                header_suffix = f" [{rate_headers}]" if rate_headers else ""
                logger.warning(
                    "Збій виклику LLM (спроба %d/%d, project_id=%d): %s — %s%s",
                    attempt,
                    max_attempts,
                    project_id,
                    type(exc).__name__,
                    safe_exc,
                    header_suffix,
                )
                if _is_non_retryable_error(exc):
                    break
                if attempt < max_attempts:
                    backoff = _compute_retry_backoff_seconds(exc, attempt)
                    self._sleep_fn(backoff)

        assert last_error is not None
        self._register_failure(
            project_id=project_id,
            chapter_id=chapter_id,
            detail=f"Помилка LLM API ({type(last_error).__name__})",
        )
        safe_detail = _redact_sensitive_text(str(last_error), secret_value)
        raise LLMProviderError(
            f"Не вдалося отримати відповідь LLM ({type(last_error).__name__}): {safe_detail}"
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
            event = SystemEvent(
                project_id=project_id,
                chapter_id=chapter_id,
                level=EventLevel.CRITICAL,
                category="safety_refusal",
                message=message,
                is_resolved=False,
            )
            session.add(event)
            session.flush()
            session.refresh(event)

        self._notify_critical_event(event)
        raise SafetyRefusalError(
            message,
            finish_reason=finish_reason,
            model_name=model_name,
        )

    @staticmethod
    def _resolve_ratio_min_output_tokens(stage: str, baseline_tokens: int) -> int:
        """Повертає мінімальний поріг output_tokens перед перевіркою кратності роздування."""
        if stage in {"stage1", "supervisor_audit"}:
            return MIN_STAGE1_OUTPUT_TOKENS_FOR_RATIO_CHECK
        if baseline_tokens < SHORT_CHAPTER_BASELINE_TOKENS:
            return MIN_SHORT_CHAPTER_OUTPUT_TOKENS
        return MIN_OUTPUT_TOKENS_FOR_RATIO_CHECK

    def _check_watchdog_after_response(
        self,
        *,
        project_id: int,
        chapter_id: int | None,
        content: str,
        input_tokens: int,
        output_tokens: int,
        source_token_estimate: int | None = None,
        stage: str = "stage2",
    ) -> None:
        """Перевіряє відповідь на петлі генерації, роздування та перевищення бюджету."""
        ratio_limit = self._settings.circuit_breaker_output_ratio_limit
        baseline_tokens = (
            source_token_estimate
            if source_token_estimate is not None and source_token_estimate > 0
            else input_tokens
        )
        min_output_tokens = self._resolve_ratio_min_output_tokens(stage, baseline_tokens)
        if (
            baseline_tokens > 0
            and output_tokens >= min_output_tokens
            and output_tokens > baseline_tokens * ratio_limit
        ):
            self._trip_circuit_breaker(
                project_id=project_id,
                chapter_id=chapter_id,
                reason="output_ratio_exceeded",
                message=(
                    f"Аномальне роздування відповіді: output_tokens={output_tokens} "
                    f"> {ratio_limit}x від baseline_tokens={baseline_tokens}."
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
        """Збільшує лічильник послідовних збоїв у БД і активує Circuit Breaker при > N збоях."""
        with self._lock, get_session(self._engine) as session:
            session.execute(
                update(Project)
                .where(col(Project.id) == project_id)
                .values(consecutive_failures=col(Project.consecutive_failures) + 1)
            )
            raw_count = session.exec(
                select(Project.consecutive_failures).where(col(Project.id) == project_id)
            ).first()
            if raw_count is None:
                return
            count = int(raw_count)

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

    def _notify_critical_event(self, event: SystemEvent) -> None:
        callback = self._on_critical_event
        if callback is None:
            return
        try:
            callback(event)
        except Exception as exc:
            logger.warning(
                "Помилка під час виклику on_critical_event для події id=%s: %s",
                event.id,
                exc,
            )

    def _trip_circuit_breaker(
        self,
        *,
        project_id: int,
        chapter_id: int | None,
        reason: str,
        message: str,
    ) -> None:
        """Блокує проєкт у БД, записує CRITICAL-подію (без дублів) та кидає CircuitBreakerError."""
        event: SystemEvent | None = None
        with self._lock, get_session(self._engine) as session:
            project = session.get(Project, project_id)
            already_tripped = bool(project is not None and project.circuit_breaker_tripped)
            if project is not None and not already_tripped:
                project.circuit_breaker_tripped = True
                session.add(project)
            if chapter_id is not None:
                chapter = session.get(Chapter, chapter_id)
                if chapter is not None:
                    chapter.status = ChapterStatus.ERROR
                    session.add(chapter)
            if not already_tripped:
                event = SystemEvent(
                    project_id=project_id,
                    chapter_id=chapter_id,
                    level=EventLevel.CRITICAL,
                    category="circuit_breaker",
                    message=message,
                    is_resolved=False,
                )
                session.add(event)
                session.flush()
                session.refresh(event)

        if event is not None:
            self._notify_critical_event(event)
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
            reset_stmt = (
                select(SystemEvent.message)
                .where(
                    SystemEvent.project_id == project_id,
                    SystemEvent.category == "budget_reset",
                )
                .order_by(col(SystemEvent.id).desc())
                .limit(1)
            )
            reset_msg = session.exec(reset_stmt).first()
            after_log_id = 0
            if reset_msg:
                match = _BUDGET_RESET_RE.search(reset_msg)
                if match:
                    after_log_id = int(match.group(1))

            stmt = select(
                func.coalesce(func.sum(ApiUsageLog.input_tokens + ApiUsageLog.output_tokens), 0)
            ).where(
                ApiUsageLog.project_id == project_id,
                col(ApiUsageLog.id) > after_log_id,
            )
            total = session.exec(stmt).one()
            return int(total or 0)
