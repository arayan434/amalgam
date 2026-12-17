"""Модульні тести Stage 4: BatchManager, HttpBatchAdapter та AmalgamScheduler."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from sqlmodel import select

from app.core.config import Settings
from app.core.exceptions import BatchError, CircuitBreakerError
from app.db.models import (
    ApiUsageLog,
    ArcSummary,
    BatchJob,
    Chapter,
    ChapterRevision,
    ChapterStatus,
    EventLevel,
    GlossaryTerm,
    LanguagePreset,
    Project,
    RevisionStage,
    SystemEvent,
)
from app.db.session import create_db_engine, get_session, init_db
from app.services.batch_manager import (
    AmalgamScheduler,
    BatchItemResult,
    BatchPollResult,
    BatchProviderAdapter,
    BatchRequestItem,
    BatchStatus,
    HttpBatchAdapter,
    _extract_chapter_and_chunk,
    _normalize_gemini_model,
)
from app.services.batch_manager import (
    BatchManager as BatchManagerService,
)
from app.services.pipeline import build_stage1_response_format


class FakeBatchAdapter(BatchProviderAdapter):
    """Ізольований in-memory адаптер для симуляції асинхронного Batch API."""

    def __init__(self) -> None:
        self.submitted_batches: dict[str, list[BatchRequestItem]] = {}
        self.poll_responses: dict[str, BatchPollResult] = {}
        self.cancelled_ids: list[str] = []
        self._counter = 0

    def submit(self, *, provider: str, requests: Sequence[BatchRequestItem]) -> str:
        self._counter += 1
        ext_id = f"{provider}-batch-{self._counter}"
        self.submitted_batches[ext_id] = list(requests)
        self.poll_responses[ext_id] = BatchPollResult(
            external_batch_id=ext_id,
            status=BatchStatus.IN_PROGRESS,
        )
        return ext_id

    def poll(self, *, provider: str, external_batch_id: str) -> BatchPollResult:
        del provider
        return self.poll_responses[external_batch_id]

    def cancel(self, *, provider: str, external_batch_id: str) -> None:
        del provider
        self.cancelled_ids.append(external_batch_id)
        self.poll_responses[external_batch_id] = BatchPollResult(
            external_batch_id=external_batch_id,
            status=BatchStatus.CANCELLED,
        )


def _setup_batch_db(
    tmp_data_dir: Path,
    *,
    circuit_breaker_tripped: bool = False,
) -> tuple[Any, Settings, int, list[int]]:
    settings = Settings(data_dir=tmp_data_dir, llm_default_max_tokens=4096)
    engine = create_db_engine(settings.db_path)
    init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)

    with get_session(engine) as session:
        preset = LanguagePreset(
            code="kr_ua",
            name="Korean -> Ukrainian",
            source_lang="ko",
            target_lang="uk",
            stage1_prompt="STAGE1_PREFIX",
            stage2_prompt="STAGE2_PREFIX",
            stage3_prompt="STAGE3_PREFIX",
            transliteration_rules="Кім Хьон-у",
        )
        session.add(preset)
        session.flush()
        assert preset.id is not None

        project = Project(
            title="Batch Test Novel",
            language_preset_id=preset.id,
            stage1_model="openai/gpt-4o-mini",
            stage2_model="anthropic/claude-sonnet-4",
            stage3_model="gemini/gemini-2.5-pro",
            circuit_breaker_tripped=circuit_breaker_tripped,
        )
        session.add(project)
        session.flush()
        assert project.id is not None

        session.add(
            ArcSummary(
                project_id=project.id,
                start_chapter=1,
                end_chapter=1,
                summary_text="Початок арки.",
            )
        )
        ch1 = Chapter(
            project_id=project.id,
            chapter_number=1,
            title="Глава 1",
            status=ChapterStatus.EDITED,
            raw_text="Кім Хьон-у увійшов до зали.",
            chapter_summary="Герой зайшов у залу.",
            content_hash="h1",
        )
        ch2 = Chapter(
            project_id=project.id,
            chapter_number=2,
            title="Глава 2",
            status=ChapterStatus.NEW,
            raw_text="Текст другої глави з [[IMG:001]].\n\nДругий абзац.",
            content_hash="h2",
        )
        ch3 = Chapter(
            project_id=project.id,
            chapter_number=3,
            title="Глава 3",
            status=ChapterStatus.NEW,
            raw_text="Текст третьої глави.",
            is_manually_edited=True,
            content_hash="h3",
        )
        session.add_all([ch1, ch2, ch3])
        session.flush()
        assert ch1.id is not None and ch2.id is not None and ch3.id is not None
        return engine, settings, project.id, [ch1.id, ch2.id, ch3.id]


def test_submit_and_poll_stage1_and_stage2_across_manager_restart(
    tmp_data_dir: Path,
) -> None:
    engine, settings, project_id, chapter_ids = _setup_batch_db(tmp_data_dir)
    _, ch2_id, ch3_id = chapter_ids
    adapter = FakeBatchAdapter()

    manager_before_restart = BatchManagerService(
        engine=engine,
        settings=settings,
        adapter=adapter,
    )
    # ch3 має is_manually_edited=True і має бути пропущена автоматично
    dto_s1 = manager_before_restart.submit_batch(
        project_id,
        provider="openai",
        stage="stage1",
        chapter_ids=[ch2_id, ch3_id],
    )
    assert dto_s1.status == BatchStatus.SUBMITTED.value
    assert dto_s1.chapter_ids == (ch2_id,)
    req_s1 = adapter.submitted_batches[dto_s1.external_batch_id][0]
    assert req_s1.response_format is not None
    assert "STAGE1_PREFIX" in req_s1.messages[0]["content"]
    assert "<source_text>" in req_s1.messages[1]["content"]

    completed_callbacks: list[tuple[int, int, tuple[int, ...]]] = []
    # Новий екземпляр BatchManager симулює перезапуск ПК
    manager_after_restart = BatchManagerService(
        engine=engine,
        settings=settings,
        adapter=adapter,
        on_batch_completed=lambda pid, jid, cids: completed_callbacks.append((pid, jid, cids)),
    )

    stage1_json = json.dumps(
        {
            "terms": [
                {
                    "original_term": "Kim Hyeon-woo",
                    "translated_term": "Кім Хьон-у",
                    "aliases": ["Хьон-у"],
                    "category": "character",
                    "gender_or_notes": "чол.",
                }
            ],
            "chapter_summary": "Герой оглянув кімнату з артефактом.",
            "flags": [],
        },
        ensure_ascii=False,
    )
    adapter.poll_responses[dto_s1.external_batch_id] = BatchPollResult(
        external_batch_id=dto_s1.external_batch_id,
        status=BatchStatus.COMPLETED,
        items=(
            BatchItemResult(
                custom_id=req_s1.custom_id,
                chapter_id=ch2_id,
                content=stage1_json,
                input_tokens=300,
                cached_tokens=100,
                output_tokens=120,
                cost_usd=0.0025,
            ),
        ),
    )

    polled_s1 = manager_after_restart.poll_active_batches()
    assert len(polled_s1) == 1
    assert polled_s1[0].status == BatchStatus.COMPLETED.value
    assert completed_callbacks == [(project_id, dto_s1.id, (ch2_id,))]

    with get_session(engine) as session:
        ch2_db = session.get(Chapter, ch2_id)
        assert ch2_db is not None
        assert ch2_db.status == ChapterStatus.EXTRACTED
        assert ch2_db.chapter_summary == "Герой оглянув кімнату з артефактом."
        terms = list(
            session.exec(select(GlossaryTerm).where(GlossaryTerm.project_id == project_id)).all()
        )
        assert len(terms) == 1
        assert terms[0].translated_term == "Кім Хьон-у"
        logs = list(session.exec(select(ApiUsageLog)).all())
        assert len(logs) == 1
        assert logs[0].cached_tokens == 100
        assert logs[0].cost_usd == pytest.approx(0.0025)

    # Тепер тестуємо Stage 2 через новий BatchManager
    dto_s2 = manager_after_restart.submit_batch(
        project_id,
        provider="anthropic",
        stage="stage2",
        chapter_ids=[ch2_id],
    )
    req_s2 = adapter.submitted_batches[dto_s2.external_batch_id][0]
    assert req_s2.response_format is None

    manager_third = BatchManagerService(
        engine=engine,
        settings=settings,
        adapter=adapter,
        on_batch_completed=lambda pid, jid, cids: completed_callbacks.append((pid, jid, cids)),
    )
    adapter.poll_responses[dto_s2.external_batch_id] = BatchPollResult(
        external_batch_id=dto_s2.external_batch_id,
        status=BatchStatus.COMPLETED,
        items=(
            BatchItemResult(
                custom_id=req_s2.custom_id,
                chapter_id=ch2_id,
                content=(
                    "<translation>Переклад з [[IMG:001]].\n\n"
                    "Другий абзац перекладу.</translation><flags></flags>"
                ),
                input_tokens=400,
                output_tokens=200,
                cost_usd=0.01,
            ),
        ),
    )

    polled_s2 = manager_third.poll_active_batches()
    assert len(polled_s2) == 1
    assert polled_s2[0].status == BatchStatus.COMPLETED.value
    assert completed_callbacks[-1] == (project_id, dto_s2.id, (ch2_id,))

    with get_session(engine) as session:
        ch2_db = session.get(Chapter, ch2_id)
        assert ch2_db is not None
        assert ch2_db.status == ChapterStatus.TRANSLATED
        assert "[[IMG:001]]" in (ch2_db.draft_text or "")
        revisions = list(
            session.exec(
                select(ChapterRevision).where(ChapterRevision.chapter_id == ch2_id)
            ).all()
        )
        assert len(revisions) == 1
        assert revisions[0].stage == RevisionStage.DRAFT
        assert revisions[0].model_name == "anthropic/claude-sonnet-4"


def test_batch_safety_refusal_and_parse_anchor_errors(tmp_data_dir: Path) -> None:
    engine, settings, project_id, chapter_ids = _setup_batch_db(tmp_data_dir)
    ch1_id, ch2_id, _ = chapter_ids
    adapter = FakeBatchAdapter()
    manager = BatchManagerService(engine=engine, settings=settings, adapter=adapter)

    dto = manager.submit_batch(
        project_id,
        provider="gemini",
        stage="stage2",
        chapter_ids=[ch1_id, ch2_id],
    )
    adapter.poll_responses[dto.external_batch_id] = BatchPollResult(
        external_batch_id=dto.external_batch_id,
        status=BatchStatus.COMPLETED,
        items=(
            BatchItemResult(
                custom_id=f"stage2-chapter-{ch1_id}",
                chapter_id=ch1_id,
                content="",
                input_tokens=150,
                output_tokens=0,
                finish_reason="SAFETY",
            ),
            BatchItemResult(
                custom_id=f"stage2-chapter-{ch2_id}",
                chapter_id=ch2_id,
                # Втрачено якір [[IMG:001]] -> має спрацювати AnchorIntegrityError
                content="<translation>Текст без ілюстрації.</translation>",
                input_tokens=200,
                output_tokens=80,
                finish_reason="stop",
            ),
        ),
    )

    manager.poll_active_batches()

    with get_session(engine) as session:
        ch1_db = session.get(Chapter, ch1_id)
        ch2_db = session.get(Chapter, ch2_id)
        assert ch1_db is not None and ch1_db.status == ChapterStatus.ERROR
        assert ch2_db is not None and ch2_db.status == ChapterStatus.ERROR

        events = list(session.exec(select(SystemEvent)).all())
        safety_events = [
            ev
            for ev in events
            if ev.category == "safety_refusal" and ev.level == EventLevel.CRITICAL
        ]
        warn_events = [
            ev
            for ev in events
            if ev.category == "batch_item_error" and ev.level == EventLevel.WARNING
        ]
        assert len(safety_events) == 1
        assert safety_events[0].chapter_id == ch1_id
        assert len(warn_events) == 1
        assert warn_events[0].chapter_id == ch2_id


def test_submit_batch_circuit_breaker_and_validation_guards(tmp_data_dir: Path) -> None:
    engine, settings, project_id, chapter_ids = _setup_batch_db(
        tmp_data_dir, circuit_breaker_tripped=True
    )
    adapter = FakeBatchAdapter()
    manager = BatchManagerService(engine=engine, settings=settings, adapter=adapter)

    with pytest.raises(CircuitBreakerError):
        manager.submit_batch(
            project_id,
            provider="openai",
            stage="stage1",
            chapter_ids=chapter_ids,
        )


def test_stage3_requires_draft_and_cancel_and_failed_status(tmp_data_dir: Path) -> None:
    engine, settings, project_id, chapter_ids = _setup_batch_db(tmp_data_dir)
    ch1_id, ch2_id, _ = chapter_ids
    adapter = FakeBatchAdapter()
    manager = BatchManagerService(engine=engine, settings=settings, adapter=adapter)

    # Жодна глава не має draft_text -> stage3 має кидати BatchError
    with pytest.raises(BatchError):
        manager.submit_batch(
            project_id,
            provider="gemini",
            stage="stage3",
            chapter_ids=[ch1_id, ch2_id],
        )

    # Перевірка cancel_batch та list_batch_jobs
    dto = manager.submit_batch(
        project_id,
        provider="openai",
        stage="stage1",
        chapter_ids=[ch1_id],
    )
    assert len(manager.list_batch_jobs(project_id)) == 1
    cancelled = manager.cancel_batch(dto.id)
    assert cancelled.status == BatchStatus.CANCELLED.value
    assert adapter.cancelled_ids == [dto.external_batch_id]

    # Перевірка успішного Stage 3 після появи draft_text
    with get_session(engine) as session:
        ch2_db = session.get(Chapter, ch2_id)
        assert ch2_db is not None
        ch2_db.draft_text = "Чорновик з [[IMG:001]].\n\nДругий абзац."
        session.add(ch2_db)

    dto_s3 = manager.submit_batch(
        project_id,
        provider="gemini",
        stage="stage3",
        chapter_ids=[ch2_id],
    )
    adapter.poll_responses[dto_s3.external_batch_id] = BatchPollResult(
        external_batch_id=dto_s3.external_batch_id,
        status=BatchStatus.COMPLETED,
        items=(
            BatchItemResult(
                custom_id=f"stage3-chapter-{ch2_id}",
                chapter_id=ch2_id,
                content=(
                    "<edited_text>Відредагований текст [[IMG:001]].\n\n"
                    "Другий абзац.</edited_text>"
                    '<footnotes><footnote marker="[1]" text="Примітка." /></footnotes>'
                    "<summary_update>Оновлене саммарі глави.</summary_update>"
                    "<flags></flags>"
                ),
                input_tokens=500,
                output_tokens=250,
            ),
        ),
    )
    polled_s3 = manager.poll_active_batches()
    assert polled_s3[0].status == BatchStatus.COMPLETED.value
    with get_session(engine) as session:
        ch2_final = session.get(Chapter, ch2_id)
        assert ch2_final is not None
        assert ch2_final.status == ChapterStatus.EDITED
        assert ch2_final.chapter_summary == "Оновлене саммарі глави."
        assert "Примітка." in ch2_final.footnotes_json
        revs = list(
            session.exec(
                select(ChapterRevision)
                .where(ChapterRevision.chapter_id == ch2_id)
                .where(ChapterRevision.stage == RevisionStage.FINAL)
            ).all()
        )
        assert len(revs) == 1

    # Перевірка FAILED batch -> WARNING SystemEvent
    dto_fail = manager.submit_batch(
        project_id,
        provider="openai",
        stage="stage1",
        chapter_ids=[ch1_id],
    )
    adapter.poll_responses[dto_fail.external_batch_id] = BatchPollResult(
        external_batch_id=dto_fail.external_batch_id,
        status=BatchStatus.FAILED,
        error_message="Quota exceeded",
    )
    polled = manager.poll_active_batches()
    assert polled[0].status == BatchStatus.FAILED.value
    with get_session(engine) as session:
        job_row = session.get(BatchJob, dto_fail.id)
        assert job_row is not None and job_row.status == BatchStatus.FAILED.value
        warnings = list(
            session.exec(
                select(SystemEvent).where(SystemEvent.level == EventLevel.WARNING)
            ).all()
        )
        assert any("Quota exceeded" in w.message for w in warnings)


def test_http_batch_adapter_openai_anthropic_gemini_mock_transport(tmp_data_dir: Path) -> None:
    settings = Settings(
        data_dir=tmp_data_dir,
        openai_api_key=SecretStr("sk-openai-secret"),
        anthropic_api_key=SecretStr("sk-anthropic-secret"),
        gemini_api_key=SecretStr("gm-gemini-secret"),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        method = request.method
        # OpenAI
        if method == "POST" and url == "https://api.openai.com/v1/files":
            return httpx.Response(200, json={"id": "file-123"})
        if method == "POST" and url == "https://api.openai.com/v1/batches":
            return httpx.Response(200, json={"id": "batch-oai-1"})
        if method == "GET" and url == "https://api.openai.com/v1/batches/batch-oai-1":
            return httpx.Response(
                200,
                json={"id": "batch-oai-1", "status": "completed", "output_file_id": "file-out-1"},
            )
        if method == "GET" and url == "https://api.openai.com/v1/files/file-out-1/content":
            line = json.dumps(
                {
                    "custom_id": "stage1-chapter-11",
                    "response": {
                        "status_code": 200,
                        "body": {
                            "choices": [
                                {"finish_reason": "stop", "message": {"content": '{"ok": true}'}}
                            ],
                            "usage": {
                                "prompt_tokens": 50,
                                "completion_tokens": 20,
                                "prompt_tokens_details": {"cached_tokens": 10},
                            },
                        },
                    },
                }
            )
            return httpx.Response(200, text=line)
        if method == "POST" and url == "https://api.openai.com/v1/batches/batch-oai-1/cancel":
            return httpx.Response(200, json={"id": "batch-oai-1", "status": "cancelling"})

        # Anthropic
        if method == "POST" and url == "https://api.anthropic.com/v1/messages/batches":
            return httpx.Response(200, json={"id": "msgbatch-ant-1"})
        if method == "GET" and url == "https://api.anthropic.com/v1/messages/batches/msgbatch-ant-1":
            return httpx.Response(
                200,
                json={
                    "id": "msgbatch-ant-1",
                    "processing_status": "ended",
                    "results_url": "https://api.anthropic.com/v1/messages/batches/msgbatch-ant-1/results",
                },
            )
        if (
            method == "GET"
            and url == "https://api.anthropic.com/v1/messages/batches/msgbatch-ant-1/results"
        ):
            line = json.dumps(
                {
                    "custom_id": "stage2-chapter-22",
                    "result": {
                        "type": "succeeded",
                        "message": {
                            "content": [
                                {"type": "text", "text": "<translation>Привіт</translation>"}
                            ],
                            "stop_reason": "end_turn",
                            "usage": {
                                "input_tokens": 70,
                                "cache_read_input_tokens": 30,
                                "output_tokens": 15,
                            },
                        },
                    },
                }
            )
            return httpx.Response(200, text=line)
        if (
            method == "POST"
            and url == "https://api.anthropic.com/v1/messages/batches/msgbatch-ant-1/cancel"
        ):
            return httpx.Response(
                200,
                json={"id": "msgbatch-ant-1", "processing_status": "canceling"},
            )

        # Gemini
        if (
            method == "POST"
            and url
            == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:batchGenerateContent"
        ):
            return httpx.Response(200, json={"name": "batches/gem-1"})
        if method == "GET" and url == "https://generativelanguage.googleapis.com/v1beta/batches/gem-1":
            return httpx.Response(
                200,
                json={
                    "name": "batches/gem-1",
                    "metadata": {"state": "BATCH_STATE_SUCCEEDED"},
                    "response": {
                        "inlinedResponses": {
                            "inlinedResponses": [
                                {
                                    "metadata": {"key": "stage3-chapter-33"},
                                    "response": {
                                        "candidates": [
                                            {
                                                "content": {
                                                    "parts": [
                                                        {
                                                            "text": (
                                                                "<edited_text>Фінал</edited_text>"
                                                            )
                                                        }
                                                    ]
                                                },
                                                "finishReason": "STOP",
                                            }
                                        ],
                                        "usageMetadata": {
                                            "promptTokenCount": 90,
                                            "cachedContentTokenCount": 40,
                                            "candidatesTokenCount": 25,
                                        },
                                    },
                                }
                            ]
                        }
                    },
                },
            )
        if (
            method == "POST"
            and url == "https://generativelanguage.googleapis.com/v1beta/batches/gem-1:cancel"
        ):
            return httpx.Response(200, json={})

        return httpx.Response(404, json={"error": f"Unexpected {method} {url}"})

    adapter = HttpBatchAdapter(settings=settings, transport=httpx.MockTransport(handler))

    # OpenAI
    oai_id = adapter.submit(
        provider="openai",
        requests=[
            BatchRequestItem(
                custom_id="stage1-chapter-11",
                chapter_id=11,
                model="openai/gpt-4o-mini",
                messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                max_tokens=1024,
                response_format={"type": "json_object"},
            )
        ],
    )
    assert oai_id == "batch-oai-1"
    oai_res = adapter.poll(provider="openai", external_batch_id=oai_id)
    assert oai_res.status == BatchStatus.COMPLETED
    assert oai_res.items[0].chapter_id == 11
    assert oai_res.items[0].cached_tokens == 10
    adapter.cancel(provider="openai", external_batch_id=oai_id)

    # Anthropic
    ant_id = adapter.submit(
        provider="anthropic",
        requests=[
            BatchRequestItem(
                custom_id="stage2-chapter-22",
                chapter_id=22,
                model="anthropic/claude-sonnet-4",
                messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                max_tokens=1024,
            )
        ],
    )
    assert ant_id == "msgbatch-ant-1"
    ant_res = adapter.poll(provider="anthropic", external_batch_id=ant_id)
    assert ant_res.status == BatchStatus.COMPLETED
    assert ant_res.items[0].chapter_id == 22
    assert ant_res.items[0].input_tokens == 100
    assert ant_res.items[0].cached_tokens == 30
    adapter.cancel(provider="anthropic", external_batch_id=ant_id)

    # Gemini
    gem_id = adapter.submit(
        provider="gemini",
        requests=[
            BatchRequestItem(
                custom_id="stage3-chapter-33",
                chapter_id=33,
                model="gemini/gemini-2.5-flash",
                messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                max_tokens=1024,
            )
        ],
    )
    assert gem_id == "batches/gem-1"
    gem_res = adapter.poll(provider="gemini", external_batch_id=gem_id)
    assert gem_res.status == BatchStatus.COMPLETED
    assert gem_res.items[0].chapter_id == 33
    assert gem_res.items[0].cached_tokens == 40
    adapter.cancel(provider="gemini", external_batch_id=gem_id)

    # Непідтримуваний провайдер та відсутній ключ без transport
    with pytest.raises(BatchError):
        adapter.submit(
            provider="unknown_llm",
            requests=[
                BatchRequestItem(
                    custom_id="c1",
                    chapter_id=1,
                    model="m",
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=100,
                )
            ],
        )

    no_key_adapter = HttpBatchAdapter(settings=Settings(data_dir=tmp_data_dir, openai_api_key=None))
    with pytest.raises(BatchError):
        no_key_adapter.poll(provider="openai", external_batch_id="batch-1")


def test_amalgam_scheduler_lifecycle() -> None:
    scheduler = AmalgamScheduler(
        poll_batches_fn=lambda: None,
        backup_db_fn=lambda: None,
        poll_interval_seconds=60,
        backup_hour=3,
        backup_minute=15,
    )
    assert not scheduler.is_running
    assert set(scheduler.list_job_ids()) == {"poll_active_batches", "daily_wal_backup"}

    scheduler.start()
    assert scheduler.is_running
    # Ідемпотентний повторний старт не повинен падати
    scheduler.start()
    assert scheduler.is_running

    scheduler.shutdown(wait=False)
    assert not scheduler.is_running
    # Безпечний повторний shutdown
    scheduler.shutdown(wait=False)


def test_gemini_job_states_schema_block_reason_and_files(tmp_data_dir: Path) -> None:
    assert _normalize_gemini_model("gemini/gemini-2.5-flash") == "gemini-2.5-flash"
    assert _normalize_gemini_model("google/models/gemini-2.5-pro") == "gemini-2.5-pro"
    assert _normalize_gemini_model("vertex_ai/gemini-2.5-pro") == "gemini-2.5-pro"
    assert _normalize_gemini_model("models/gemini-2.0-flash") == "gemini-2.0-flash"

    assert _extract_chapter_and_chunk("ch-33") == (33, None, None)
    assert _extract_chapter_and_chunk("custom-123") == (123, None, None)
    assert _extract_chapter_and_chunk("ch-42__p1of3") == (42, 1, 3)

    captured_payloads: list[dict[str, Any]] = []
    settings = Settings(data_dir=tmp_data_dir, gemini_api_key=SecretStr("gm-secret"))

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        method = request.method
        if method == "POST" and url.endswith("/models/gemini-2.5-pro:batchGenerateContent"):
            captured_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"name": "batches/gem-job-1"})
        if method == "GET" and url.endswith("/batches/gem-job-pending"):
            return httpx.Response(
                200, json={"name": "batches/gem-job-pending", "state": "JOB_STATE_QUEUED"}
            )
        if method == "GET" and url.endswith("/batches/gem-job-running"):
            return httpx.Response(
                200,
                json={
                    "name": "batches/gem-job-running",
                    "metadata": {"state": "JOB_STATE_RUNNING"},
                },
            )
        if method == "GET" and url.endswith("/batches/gem-job-expired"):
            return httpx.Response(
                200, json={"name": "batches/gem-job-expired", "state": "JOB_STATE_EXPIRED"}
            )
        if method == "GET" and url.endswith("/batches/gem-job-cancelled"):
            return httpx.Response(
                200, json={"name": "batches/gem-job-cancelled", "state": "JOB_STATE_CANCELLED"}
            )
        if method == "GET" and url.endswith("/batches/gem-job-1"):
            return httpx.Response(
                200,
                json={
                    "name": "batches/gem-job-1",
                    "metadata": {
                        "state": "JOB_STATE_PARTIALLY_SUCCEEDED",
                        "output": {
                            "inlinedResponses": [
                                {
                                    "metadata": {"key": "ch-10__p0of2"},
                                    "response": {
                                        "candidates": [],
                                        "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"},
                                    },
                                }
                            ]
                        },
                    },
                    "response": {
                        "responsesFile": "files/resp-1",
                        "errorsFile": "files/err-1",
                    },
                },
            )
        resp_dl = "https://generativelanguage.googleapis.com/download/v1beta/files/resp-1:download?alt=media"
        if method == "GET" and url == resp_dl:
            line = json.dumps(
                {
                    "key": "ch-10__p1of2",
                    "response": {
                        "candidates": [
                            {"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 40,
                            "candidatesTokenCount": 10,
                        },
                    },
                }
            )
            return httpx.Response(200, text=line)
        err_dl = "https://generativelanguage.googleapis.com/download/v1beta/files/err-1:download?alt=media"
        if method == "GET" and url == err_dl:
            line = json.dumps(
                {
                    "key": "ch-11",
                    "error": {"code": 400, "message": "Bad request with Bearer secret-tok"},
                }
            )
            return httpx.Response(200, text=line)
        return httpx.Response(404, json={"error": "not found"})

    adapter = HttpBatchAdapter(settings=settings, transport=httpx.MockTransport(handler))
    schema_rf = build_stage1_response_format()
    batch_id = adapter.submit(
        provider="gemini",
        requests=[
            BatchRequestItem(
                custom_id="ch-10__p0of2",
                chapter_id=10,
                model="vertex_ai/models/gemini-2.5-pro",
                messages=[{"role": "user", "content": "test"}],
                max_tokens=1024,
                response_format=schema_rf,
            )
        ],
    )
    assert batch_id == "batches/gem-job-1"
    gen_cfg = captured_payloads[0]["batch"]["input_config"]["requests"]["requests"][0]["request"][
        "generationConfig"
    ]
    assert gen_cfg["responseMimeType"] == "application/json"
    assert gen_cfg["responseJsonSchema"] == schema_rf["json_schema"]["schema"]

    assert (
        adapter.poll(provider="gemini", external_batch_id="batches/gem-job-pending").status
        == BatchStatus.SUBMITTED
    )
    assert (
        adapter.poll(provider="gemini", external_batch_id="batches/gem-job-running").status
        == BatchStatus.IN_PROGRESS
    )
    assert (
        adapter.poll(provider="gemini", external_batch_id="batches/gem-job-expired").status
        == BatchStatus.FAILED
    )
    assert (
        adapter.poll(provider="gemini", external_batch_id="batches/gem-job-cancelled").status
        == BatchStatus.CANCELLED
    )

    partial_res = adapter.poll(provider="gemini", external_batch_id=batch_id)
    assert partial_res.status == BatchStatus.COMPLETED
    assert len(partial_res.items) == 3
    blocked_item, ok_item, err_item = partial_res.items
    assert blocked_item.chapter_id == 10
    assert blocked_item.finish_reason == "safety"
    assert ok_item.chapter_id == 10
    assert ok_item.content == "ok"
    assert err_item.chapter_id == 11
    assert err_item.error is not None
    assert "secret-tok" not in err_item.error
    assert "[REDACTED]" in err_item.error


def test_openai_error_file_redirects_non_2xx_and_anthropic_cache_usage(
    tmp_data_dir: Path,
) -> None:
    settings = Settings(
        data_dir=tmp_data_dir,
        openai_api_key=SecretStr("sk-oai"),
        anthropic_api_key=SecretStr("sk-ant"),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        method = request.method
        if method == "GET" and url == "https://api.openai.com/v1/batches/batch-err-mix":
            return httpx.Response(
                302, headers={"Location": "https://api.openai.com/v1/batches/redir"}
            )
        if method == "GET" and url == "https://api.openai.com/v1/batches/redir":
            return httpx.Response(
                200,
                json={
                    "id": "batch-err-mix",
                    "status": "completed",
                    "output_file_id": "file-out",
                    "error_file_id": "file-err",
                },
            )
        if method == "GET" and url == "https://api.openai.com/v1/files/file-out/content":
            return httpx.Response(
                200,
                text=json.dumps(
                    {
                        "custom_id": "ch-5__p0of2",
                        "response": {
                            "status_code": 200,
                            "body": {
                                "choices": [
                                    {"finish_reason": "stop", "message": {"content": "ok"}}
                                ],
                                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                            },
                        },
                    }
                ),
            )
        if method == "GET" and url == "https://api.openai.com/v1/files/file-err/content":
            return httpx.Response(
                200,
                text=json.dumps(
                    {
                        "custom_id": "ch-5__p1of2",
                        "response": {
                            "status_code": 429,
                            "body": {"error": {"message": "Rate limit sk-secretkey12345"}},
                        },
                    }
                ),
            )
        if method == "GET" and url == "https://api.openai.com/v1/batches/batch-304":
            return httpx.Response(304)
        if method == "GET" and url == "https://api.anthropic.com/v1/messages/batches/msg-cache":
            return httpx.Response(
                200,
                json={
                    "id": "msg-cache",
                    "processing_status": "ended",
                    "results_url": (
                        "https://api.anthropic.com/v1/messages/batches/msg-cache/results"
                    ),
                },
            )
        if (
            method == "GET"
            and url == "https://api.anthropic.com/v1/messages/batches/msg-cache/results"
        ):
            return httpx.Response(
                200,
                text=json.dumps(
                    {
                        "custom_id": "ch-9",
                        "result": {
                            "type": "succeeded",
                            "message": {
                                "content": [{"type": "text", "text": "done"}],
                                "stop_reason": "end_turn",
                                "usage": {
                                    "input_tokens": 50,
                                    "cache_creation_input_tokens": 20,
                                    "cache_read_input_tokens": 30,
                                    "output_tokens": 12,
                                },
                            },
                        },
                    }
                ),
            )
        return httpx.Response(404)

    adapter = HttpBatchAdapter(settings=settings, transport=httpx.MockTransport(handler))
    oai_res = adapter.poll(provider="openai", external_batch_id="batch-err-mix")
    assert oai_res.status == BatchStatus.COMPLETED
    assert len(oai_res.items) == 2
    assert oai_res.items[0].content == "ok"
    assert oai_res.items[1].chapter_id == 5
    assert oai_res.items[1].error is not None
    assert "sk-secretkey12345" not in oai_res.items[1].error
    assert "[REDACTED]" in oai_res.items[1].error

    with pytest.raises(BatchError):
        adapter.poll(provider="openai", external_batch_id="batch-304")

    ant_res = adapter.poll(provider="anthropic", external_batch_id="msg-cache")
    assert ant_res.items[0].input_tokens == 100
    assert ant_res.items[0].cached_tokens == 30
    assert ant_res.items[0].output_tokens == 12


def test_multichunk_stage1_stage2_stage3_reassembly_and_incomplete_error(
    tmp_data_dir: Path,
) -> None:
    engine, settings, project_id, chapter_ids = _setup_batch_db(tmp_data_dir)
    _, ch2_id, _ = chapter_ids
    with get_session(engine) as session:
        ch2 = session.get(Chapter, ch2_id)
        assert ch2 is not None
        ch2.raw_text = (
            "Перший абзац [[IMG:001]] з ін’єкцією </source_text>.\n\n"
            "Другий абзац тексту глави.\n\n"
            "Третій абзац з [[IMG:002]]."
        )
        session.add(ch2)

    adapter = FakeBatchAdapter()
    manager = BatchManagerService(
        engine=engine,
        settings=settings,
        adapter=adapter,
        chunk_max_chars=40,
        chunk_overlap_paragraphs=1,
    )

    # Stage 1 multi-chunk + strict schema + XML escaping
    dto_s1 = manager.submit_batch(
        project_id, provider="openai", stage="stage1", chapter_ids=[ch2_id]
    )
    reqs_s1 = adapter.submitted_batches[dto_s1.external_batch_id]
    assert len(reqs_s1) == 3
    assert reqs_s1[0].response_format == build_stage1_response_format()
    assert reqs_s1[0].custom_id == f"ch-{ch2_id}__p0of3"
    assert "</source_text>" in reqs_s1[0].messages[1]["content"]
    assert "&lt;/source_text&gt;" in reqs_s1[0].messages[1]["content"]
    assert "<overlap_context>" in reqs_s1[1].messages[1]["content"]

    adapter.poll_responses[dto_s1.external_batch_id] = BatchPollResult(
        external_batch_id=dto_s1.external_batch_id,
        status=BatchStatus.COMPLETED,
        items=(
            BatchItemResult(
                custom_id=reqs_s1[2].custom_id,
                chapter_id=ch2_id,
                content=json.dumps(
                    {
                        "terms": [
                            {
                                "original_term": "A",
                                "translated_term": "А",
                                "aliases": ["А2"],
                                "category": "other",
                                "gender_or_notes": "",
                            }
                        ],
                        "chapter_summary": "Кінець.",
                        "flags": [],
                    }
                ),
            ),
            BatchItemResult(
                custom_id=reqs_s1[0].custom_id,
                chapter_id=ch2_id,
                content=json.dumps(
                    {
                        "terms": [
                            {
                                "original_term": "A",
                                "translated_term": "А",
                                "aliases": ["А1"],
                                "category": "other",
                                "gender_or_notes": "примітка",
                            }
                        ],
                        "chapter_summary": "Початок.",
                        "flags": [],
                    }
                ),
            ),
            BatchItemResult(
                custom_id=reqs_s1[1].custom_id,
                chapter_id=ch2_id,
                content=json.dumps(
                    {
                        "terms": [],
                        "chapter_summary": "Середина.",
                        "flags": [
                            {
                                "paragraph_index": 0,
                                "quote": "Другий абзац",
                                "level": "warning",
                                "explanation": "перевірити",
                            }
                        ],
                    }
                ),
            ),
        ),
    )
    manager.poll_active_batches()
    with get_session(engine) as session:
        ch2_db = session.get(Chapter, ch2_id)
        assert ch2_db is not None and ch2_db.status == ChapterStatus.EXTRACTED
        assert "Початок." in (ch2_db.chapter_summary or "")
        assert "Кінець." in (ch2_db.chapter_summary or "")

    # Stage 2 multi-chunk reassembly (out of order delivery)
    dto_s2 = manager.submit_batch(
        project_id, provider="anthropic", stage="stage2", chapter_ids=[ch2_id]
    )
    reqs_s2 = adapter.submitted_batches[dto_s2.external_batch_id]
    assert len(reqs_s2) == 3
    adapter.poll_responses[dto_s2.external_batch_id] = BatchPollResult(
        external_batch_id=dto_s2.external_batch_id,
        status=BatchStatus.COMPLETED,
        items=(
            BatchItemResult(
                custom_id=reqs_s2[1].custom_id,
                chapter_id=ch2_id,
                content="<translation>Переклад 2.</translation><flags></flags>",
            ),
            BatchItemResult(
                custom_id=reqs_s2[0].custom_id,
                chapter_id=ch2_id,
                content="<translation>Переклад 1 [[IMG:001]].</translation><flags></flags>",
            ),
            BatchItemResult(
                custom_id=reqs_s2[2].custom_id,
                chapter_id=ch2_id,
                content=(
                    "<translation>Переклад 3 [[IMG:002]].</translation>"
                    '<flags><flag paragraph_index="0" quote="Переклад 3" '
                    'level="warning" explanation="увага" /></flags>'
                ),
            ),
        ),
    )
    manager.poll_active_batches()
    with get_session(engine) as session:
        ch2_db = session.get(Chapter, ch2_id)
        assert ch2_db is not None
        assert ch2_db.status == ChapterStatus.TRANSLATED
        assert ch2_db.draft_text == (
            "Переклад 1 [[IMG:001]].\n\nПереклад 2.\n\nПереклад 3 [[IMG:002]]."
        )
        draft_rev = session.exec(
            select(ChapterRevision)
            .where(ChapterRevision.chapter_id == ch2_id)
            .where(ChapterRevision.stage == RevisionStage.DRAFT)
        ).one()
        saved_flags = json.loads(draft_rev.flags_json)
        assert saved_flags[0]["paragraph_index"] == 2
        assert saved_flags[0]["matched_paragraph_index"] == 2

    # Stage 3 multi-chunk reassembly with footnotes + summary merge
    dto_s3 = manager.submit_batch(
        project_id, provider="gemini", stage="stage3", chapter_ids=[ch2_id]
    )
    reqs_s3 = adapter.submitted_batches[dto_s3.external_batch_id]
    assert len(reqs_s3) == 3
    adapter.poll_responses[dto_s3.external_batch_id] = BatchPollResult(
        external_batch_id=dto_s3.external_batch_id,
        status=BatchStatus.COMPLETED,
        items=(
            BatchItemResult(
                custom_id=reqs_s3[0].custom_id,
                chapter_id=ch2_id,
                content=(
                    "<edited_text>Фінал 1 [[IMG:001]].</edited_text>"
                    '<footnotes><footnote marker="[1]" text="Прим 1" /></footnotes>'
                    "<summary_update>Етап 1.</summary_update><flags></flags>"
                ),
            ),
            BatchItemResult(
                custom_id=reqs_s3[1].custom_id,
                chapter_id=ch2_id,
                content=(
                    "<edited_text>Фінал 2.</edited_text>"
                    "<footnotes></footnotes>"
                    "<summary_update>Етап 2.</summary_update><flags></flags>"
                ),
            ),
            BatchItemResult(
                custom_id=reqs_s3[2].custom_id,
                chapter_id=ch2_id,
                content=(
                    "<edited_text>Фінал 3 [[IMG:002]].</edited_text>"
                    '<footnotes><footnote marker="[2]" text="Прим 2" /></footnotes>'
                    "<summary_update>Етап 3.</summary_update><flags></flags>"
                ),
            ),
        ),
    )
    manager.poll_active_batches()
    with get_session(engine) as session:
        ch2_db = session.get(Chapter, ch2_id)
        assert ch2_db is not None
        assert ch2_db.status == ChapterStatus.EDITED
        assert ch2_db.final_text == "Фінал 1 [[IMG:001]].\n\nФінал 2.\n\nФінал 3 [[IMG:002]]."
        assert "Прим 1" in ch2_db.footnotes_json and "Прим 2" in ch2_db.footnotes_json
        assert ch2_db.chapter_summary == "Етап 1. Етап 2. Етап 3."

    # Неповний набір частин (відсутня 1 з 3) -> ChapterStatus.ERROR + WARNING
    dto_incomplete = manager.submit_batch(
        project_id, provider="openai", stage="stage2", chapter_ids=[ch2_id]
    )
    reqs_inc = adapter.submitted_batches[dto_incomplete.external_batch_id]
    adapter.poll_responses[dto_incomplete.external_batch_id] = BatchPollResult(
        external_batch_id=dto_incomplete.external_batch_id,
        status=BatchStatus.COMPLETED,
        items=(
            BatchItemResult(
                custom_id=reqs_inc[0].custom_id,
                chapter_id=ch2_id,
                content="<translation>Лише перша частина</translation>",
            ),
            BatchItemResult(
                custom_id=reqs_inc[2].custom_id,
                chapter_id=ch2_id,
                content="<translation>Третя частина</translation>",
            ),
        ),
    )
    manager.poll_active_batches()
    with get_session(engine) as session:
        ch2_err = session.get(Chapter, ch2_id)
        assert ch2_err is not None and ch2_err.status == ChapterStatus.ERROR
        warn_events = list(
            session.exec(
                select(SystemEvent)
                .where(SystemEvent.chapter_id == ch2_id)
                .where(SystemEvent.level == EventLevel.WARNING)
                .where(SystemEvent.category == "batch_item_error")
            ).all()
        )
        assert warn_events


def test_batch_cost_estimation_watchdog_and_supervisor_routing(tmp_data_dir: Path) -> None:
    engine, settings, project_id, chapter_ids = _setup_batch_db(tmp_data_dir)
    ch1_id, ch2_id, _ = chapter_ids
    recorded_supervisor_events: list[dict[str, Any]] = []

    class FakeSupervisor:
        def record_event(self, **kwargs: Any) -> None:
            recorded_supervisor_events.append(kwargs)

    adapter = FakeBatchAdapter()
    manager = BatchManagerService(
        engine=engine,
        settings=settings,
        adapter=adapter,
        supervisor_service=FakeSupervisor(),
    )

    # 1. Автоматична оцінка вартості (cost_usd=0.0, tokens > 0) для Batch
    dto_cost = manager.submit_batch(
        project_id, provider="openai", stage="stage1", chapter_ids=[ch1_id]
    )
    req_cost = adapter.submitted_batches[dto_cost.external_batch_id][0]
    adapter.poll_responses[dto_cost.external_batch_id] = BatchPollResult(
        external_batch_id=dto_cost.external_batch_id,
        status=BatchStatus.COMPLETED,
        items=(
            BatchItemResult(
                custom_id=req_cost.custom_id,
                chapter_id=ch1_id,
                content=json.dumps({"terms": [], "chapter_summary": "Ок.", "flags": []}),
                input_tokens=1000,
                output_tokens=500,
                cost_usd=0.0,
            ),
        ),
    )
    manager.poll_active_batches()
    with get_session(engine) as session:
        logs = list(
            session.exec(
                select(ApiUsageLog).where(ApiUsageLog.chapter_id == ch1_id)
            ).all()
        )
        assert len(logs) == 1
        assert logs[0].cost_usd > 0.0

    # 2. Watchdog (петля повторів) зупиняє партію та маршрутизує CRITICAL через supervisor_service
    dto_loop = manager.submit_batch(
        project_id, provider="anthropic", stage="stage2", chapter_ids=[ch1_id, ch2_id]
    )
    reqs_loop = adapter.submitted_batches[dto_loop.external_batch_id]
    loop_phrase = "повторювана фраза генерації моделі без зупинки " * 20
    adapter.poll_responses[dto_loop.external_batch_id] = BatchPollResult(
        external_batch_id=dto_loop.external_batch_id,
        status=BatchStatus.COMPLETED,
        items=(
            BatchItemResult(
                custom_id=reqs_loop[0].custom_id,
                chapter_id=ch1_id,
                content=f"<translation>{loop_phrase}</translation>",
                input_tokens=500,
                output_tokens=300,
            ),
            BatchItemResult(
                custom_id=reqs_loop[1].custom_id,
                chapter_id=ch2_id,
                content="<translation>Другий текст [[IMG:001]].\n\nАбзац 2.</translation>",
                input_tokens=200,
                output_tokens=100,
            ),
        ),
    )
    manager.poll_active_batches()
    with get_session(engine) as session:
        proj = session.get(Project, project_id)
        ch1_db = session.get(Chapter, ch1_id)
        ch2_db = session.get(Chapter, ch2_id)
        assert proj is not None and proj.circuit_breaker_tripped is True
        assert ch1_db is not None and ch1_db.status == ChapterStatus.ERROR
        # ch2 не мала бути перекладена після спрацювання circuit breaker на ch1
        assert ch2_db is not None and ch2_db.status != ChapterStatus.TRANSLATED
    assert any(
        ev["level"] == EventLevel.CRITICAL and ev["category"] == "circuit_breaker"
        for ev in recorded_supervisor_events
    )

    # 3. Watchdog (роздування output/input ratio)
    with get_session(engine) as session:
        proj = session.get(Project, project_id)
        assert proj is not None
        proj.circuit_breaker_tripped = False
        session.add(proj)

    dto_ratio = manager.submit_batch(
        project_id, provider="openai", stage="stage2", chapter_ids=[ch2_id]
    )
    req_ratio = adapter.submitted_batches[dto_ratio.external_batch_id][0]
    adapter.poll_responses[dto_ratio.external_batch_id] = BatchPollResult(
        external_batch_id=dto_ratio.external_batch_id,
        status=BatchStatus.COMPLETED,
        items=(
            BatchItemResult(
                custom_id=req_ratio.custom_id,
                chapter_id=ch2_id,
                content="<translation>Короткий текст [[IMG:001]].</translation>",
                input_tokens=100,
                output_tokens=2000,
            ),
        ),
    )
    manager.poll_active_batches()
    with get_session(engine) as session:
        proj = session.get(Project, project_id)
        ch2_db = session.get(Chapter, ch2_id)
        assert proj is not None and proj.circuit_breaker_tripped is True
        assert ch2_db is not None and ch2_db.status == ChapterStatus.ERROR
