"""Модульні тести Stage 4 AI-Супервізора: події, deep links, міні-звіти та аудит."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from app.core.config import Settings
from app.core.exceptions import SupervisorError
from app.db.models import (
    ApiUsageLog,
    Chapter,
    ChapterRevision,
    ChapterStatus,
    EventLevel,
    GlossaryStatus,
    GlossaryTerm,
    Project,
    RevisionStage,
    SystemEvent,
)
from app.db.session import create_db_engine, get_session, init_db
from app.services.llm_gateway import LLMGateway, LLMResponse
from app.services.supervisor import (
    AISupervisorService,
    SystemEventDTO,
    build_deep_link,
)


def _setup_db(
    tmp_data_dir: Path,
    *,
    supervisor_model: str = "openai/gpt-4o-mini",
    circuit_breaker_tripped: bool = False,
) -> tuple[Any, Settings, int]:
    settings = Settings(data_dir=tmp_data_dir)
    engine = create_db_engine(settings.db_path)
    init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)

    with get_session(engine) as session:
        project = Project(
            title="Test Chronicle",
            supervisor_model=supervisor_model,
            circuit_breaker_tripped=circuit_breaker_tripped,
        )
        session.add(project)
        session.flush()
        assert project.id is not None
        return engine, settings, project.id


def test_build_deep_link_variants() -> None:
    assert build_deep_link(None) == "/supervisor"
    assert build_deep_link(None, chapter_id=5, term_id=2) == "/supervisor"
    assert build_deep_link(7) == "/project/7/supervisor"
    assert build_deep_link(7, chapter_id=12) == "/project/7/reader/12"
    assert (
        build_deep_link(7, chapter_id=12, paragraph_index=0)
        == "/project/7/reader/12?paragraph=0"
    )
    assert (
        build_deep_link(7, chapter_id=12, paragraph_index=4)
        == "/project/7/reader/12?paragraph=4"
    )
    assert build_deep_link(7, term_id=99) == "/project/7/glossary?term_id=99"


def test_record_event_triggers_critical_callback_only_and_isolates_errors(
    tmp_data_dir: Path,
) -> None:
    engine, settings, project_id = _setup_db(tmp_data_dir)
    alerts: list[SystemEventDTO] = []

    def _on_alert(dto: SystemEventDTO) -> None:
        alerts.append(dto)

    try:
        service = AISupervisorService(
            engine=engine,
            settings=settings,
            on_critical_alert=_on_alert,
        )

        info_dto = service.record_event(
            project_id=project_id,
            level=EventLevel.INFO,
            category="sync",
            message="Інформаційне повідомлення",
        )
        warn_dto = service.record_event(
            project_id=project_id,
            level=EventLevel.WARNING,
            category="glossary",
            message="Попередження про термін",
            term_id=None,
        )
        assert alerts == []
        assert info_dto.deep_link == f"/project/{project_id}/supervisor"
        assert warn_dto.level == EventLevel.WARNING

        crit_dto = service.record_event(
            project_id=project_id,
            level=EventLevel.CRITICAL,
            category="safety_refusal",
            message="Спрацював фільтр безпеки",
        )
        assert len(alerts) == 1
        assert alerts[0].id == crit_dto.id

        def _broken_callback(_dto: SystemEventDTO) -> None:
            raise RuntimeError("Tray is unavailable")

        resilient_service = AISupervisorService(
            engine=engine,
            settings=settings,
            on_critical_alert=_broken_callback,
        )
        persisted_dto = resilient_service.record_event(
            project_id=project_id,
            level=EventLevel.CRITICAL,
            category="circuit_breaker",
            message="Критична помилка без відкату БД",
        )
        with get_session(engine) as session:
            saved = session.get(SystemEvent, persisted_dto.id)
            assert saved is not None
            assert saved.message == "Критична помилка без відкату БД"
    finally:
        engine.dispose()


def test_list_and_resolve_events_lifecycle(tmp_data_dir: Path) -> None:
    engine, settings, project_id = _setup_db(tmp_data_dir)
    try:
        with get_session(engine) as session:
            chapter = Chapter(
                project_id=project_id,
                chapter_number=1,
                title="Глава 1",
                raw_text="Текст",
                content_hash="h1",
            )
            session.add(chapter)
            session.flush()
            assert chapter.id is not None
            chapter_id = chapter.id

        service = AISupervisorService(engine=engine, settings=settings)
        e1 = service.record_event(
            project_id=project_id,
            level=EventLevel.CRITICAL,
            category="pipeline_flag",
            message="Критична проблема",
            chapter_id=chapter_id,
        )
        service.record_event(
            project_id=project_id,
            level=EventLevel.WARNING,
            category="batch_report",
            message="Попередження",
        )

        unresolved_crit = service.get_unresolved_critical_events(project_id)
        assert len(unresolved_crit) == 1
        assert unresolved_crit[0].id == e1.id
        assert unresolved_crit[0].deep_link == f"/project/{project_id}/reader/{chapter_id}"

        assert service.list_events(project_id, limit=0) == []

        resolved = service.resolve_event(e1.id)
        assert resolved.is_resolved is True
        assert service.get_unresolved_critical_events(project_id) == []
        assert len(service.list_events(project_id, unresolved_only=True)) == 1

        with pytest.raises(SupervisorError):
            service.resolve_event(999_999)
    finally:
        engine.dispose()


def test_generate_batch_mini_report_aggregates_and_records_digest(tmp_data_dir: Path) -> None:
    engine, settings, project_id = _setup_db(tmp_data_dir)
    try:
        with get_session(engine) as session:
            ch1 = Chapter(
                project_id=project_id,
                chapter_number=1,
                title="Глава 1",
                status=ChapterStatus.EDITED,
                raw_text="Raw 1",
                content_hash="h1",
            )
            ch2 = Chapter(
                project_id=project_id,
                chapter_number=2,
                title="Глава 2",
                status=ChapterStatus.TRANSLATED,
                raw_text="Raw 2",
                content_hash="h2",
            )
            ch3 = Chapter(
                project_id=project_id,
                chapter_number=3,
                title="Глава 3",
                status=ChapterStatus.NEW,
                raw_text="Raw 3",
                content_hash="h3",
            )
            session.add(ch1)
            session.add(ch2)
            session.add(ch3)
            session.flush()
            assert ch1.id is not None and ch2.id is not None and ch3.id is not None
            ch1_id, ch2_id, ch3_id = ch1.id, ch2.id, ch3.id

            # Старіша ревізія ch1 (має 2 критичні, але має ігноруватись на користь новішої)
            session.add(
                ChapterRevision(
                    chapter_id=ch1_id,
                    stage=RevisionStage.DRAFT,
                    version_num=1,
                    text_content="Draft 1",
                    flags_json=json.dumps(
                        [
                            {
                                "paragraph_index": 0,
                                "quote": "q",
                                "level": "critical",
                                "explanation": "old",
                            },
                            {
                                "paragraph_index": 1,
                                "quote": "q2",
                                "level": "critical",
                                "explanation": "old2",
                            },
                        ]
                    ),
                )
            )
            session.flush()
            # Новіша ревізія ch1: 1 warning + 1 critical
            session.add(
                ChapterRevision(
                    chapter_id=ch1_id,
                    stage=RevisionStage.FINAL,
                    version_num=1,
                    text_content="Final 1",
                    flags_json=json.dumps(
                        [
                            {
                                "paragraph_index": 0,
                                "quote": "a",
                                "level": "warning",
                                "explanation": "style",
                            },
                            {
                                "paragraph_index": 1,
                                "quote": "b",
                                "level": "critical",
                                "explanation": "missing",
                            },
                        ]
                    ),
                )
            )
            # Ревізія ch2: 1 warning
            session.add(
                ChapterRevision(
                    chapter_id=ch2_id,
                    stage=RevisionStage.DRAFT,
                    version_num=1,
                    text_content="Draft 2",
                    flags_json=json.dumps(
                        [
                            {
                                "paragraph_index": 0,
                                "quote": "c",
                                "level": "warning",
                                "explanation": "tone",
                            }
                        ]
                    ),
                )
            )

            session.add(
                ApiUsageLog(
                    project_id=project_id,
                    chapter_id=ch1_id,
                    stage="stage2",
                    model_name="m1",
                    input_tokens=1000,
                    cached_tokens=400,
                    output_tokens=500,
                    cost_usd=0.0125,
                )
            )
            session.add(
                ApiUsageLog(
                    project_id=project_id,
                    chapter_id=ch2_id,
                    stage="stage2",
                    model_name="m1",
                    input_tokens=800,
                    cached_tokens=250,
                    output_tokens=300,
                    cost_usd=0.0075,
                )
            )
            session.add(
                ApiUsageLog(
                    project_id=project_id,
                    chapter_id=ch3_id,
                    stage="stage1",
                    model_name="m1",
                    input_tokens=500,
                    cached_tokens=100,
                    output_tokens=100,
                    cost_usd=0.0500,
                )
            )

        service = AISupervisorService(engine=engine, settings=settings)

        # Звіт із явним списком chapter_ids (ігнорує ch3 у витратах і підрахунку глав)
        report = service.generate_batch_mini_report(
            project_id,
            batch_job_id=42,
            chapter_ids=[ch1_id, ch2_id],
        )
        assert report.chapters_processed == 2
        assert report.cached_tokens == 650
        assert report.total_cost_usd == pytest.approx(0.02)
        assert report.warnings_count == 2
        assert report.critical_count == 1
        assert "#42" in report.summary_text

        events = service.list_events(project_id)
        assert len(events) == 1
        assert events[0].category == "batch_report"
        assert events[0].level == EventLevel.WARNING

        # Звіт лише для ch3 без прапорців -> EventLevel.INFO та chapters_processed == 1
        clean_report = service.generate_batch_mini_report(project_id, chapter_ids=[ch3_id])
        assert clean_report.warnings_count == 0
        assert clean_report.critical_count == 0
        latest_events = service.list_events(project_id)
        assert latest_events[0].level == EventLevel.INFO

        # Без chapter_ids: рахує EDITED + TRANSLATED (ch1, ch2) та всі project-wide логи
        project_wide = service.generate_batch_mini_report(project_id)
        assert project_wide.chapters_processed == 2
        assert project_wide.cached_tokens == 750
        assert project_wide.total_cost_usd == pytest.approx(0.07)

        with pytest.raises(SupervisorError):
            service.generate_batch_mini_report(999_999)
    finally:
        engine.dispose()


def test_run_deep_audit_offline_groups_signals_deterministically(tmp_data_dir: Path) -> None:
    engine, settings, project_id = _setup_db(
        tmp_data_dir,
        supervisor_model="openai/gpt-4o-mini",
        circuit_breaker_tripped=True,
    )
    try:
        with get_session(engine) as session:
            ch = Chapter(
                project_id=project_id,
                chapter_number=3,
                title="Розділ 3",
                status=ChapterStatus.EDITED,
                raw_text="Text",
                content_hash="h3",
            )
            session.add(ch)
            session.flush()
            assert ch.id is not None
            ch_id = ch.id

            session.add(
                ChapterRevision(
                    chapter_id=ch_id,
                    stage=RevisionStage.FINAL,
                    version_num=1,
                    text_content="Фінал",
                    flags_json=json.dumps(
                        [
                            {
                                "paragraph_index": 2,
                                "matched_paragraph_index": 4,
                                "quote": "цитата",
                                "level": "warning",
                                "explanation": "Неоднозначна ідіома",
                            }
                        ]
                    ),
                )
            )
            term = GlossaryTerm(
                project_id=project_id,
                original_term="Sung Jin-Woo",
                translated_term="Сон Джін-У",
                category="character",
                first_chapter_num=1,
                status=GlossaryStatus.PENDING_REVIEW,
            )
            session.add(term)
            session.flush()
            assert term.id is not None
            term_id = term.id

        service = AISupervisorService(engine=engine, settings=settings, gateway=None)
        service.record_event(
            project_id=project_id,
            level=EventLevel.CRITICAL,
            category="safety_refusal",
            message="Заблоковано фільтром",
            chapter_id=ch_id,
        )

        report = service.run_deep_audit(project_id, use_llm=False)
        assert report.used_llm is False
        assert report.total_flags_analyzed == 1
        assert report.unresolved_events_analyzed == 1

        actions = {f.suggested_action for f in report.findings}
        assert {"unlock_breaker", "manual_review", "targeted_reedit", "confirm_term"} <= actions

        flag_finding = next(f for f in report.findings if f.category == "chapter_flags")
        assert flag_finding.deep_link == f"/project/{project_id}/reader/{ch_id}?paragraph=4"

        term_finding = next(f for f in report.findings if f.category == "glossary_pending")
        assert term_finding.deep_link == f"/project/{project_id}/glossary?term_id={term_id}"

        with pytest.raises(SupervisorError):
            service.run_deep_audit(999_999, use_llm=False)
    finally:
        engine.dispose()


def test_run_deep_audit_llm_json_schema_and_parsing_failure(tmp_data_dir: Path) -> None:
    engine, settings, project_id = _setup_db(
        tmp_data_dir,
        supervisor_model="openai/gpt-4o-mini",
    )
    try:
        with get_session(engine) as session:
            ch = Chapter(
                project_id=project_id,
                chapter_number=1,
                title="Вступ",
                status=ChapterStatus.EDITED,
                raw_text="Raw",
                content_hash="h1",
            )
            session.add(ch)
            session.flush()
            assert ch.id is not None
            ch_id = ch.id

        llm_payload = {
            "summary": "Виявлено 1 ризик стилістики у вступі.",
            "findings": [
                {
                    "category": "style_consistency",
                    "severity": "warning",
                    "title": "Різкий перехід тону",
                    "summary": "Абзац 1 потребує легкої редактури.",
                    "suggested_action": "targeted_reedit",
                    "chapter_id": ch_id,
                    "paragraph_index": 1,
                    "term_id": None,
                }
            ],
        }
        fenced_json = f"```json\n{json.dumps(llm_payload, ensure_ascii=False)}\n```"

        mock_gateway = MagicMock(spec=LLMGateway)
        mock_gateway.complete.return_value = LLMResponse(
            content=fenced_json,
            model_name="openai/gpt-4o-mini",
            finish_reason="stop",
            input_tokens=200,
            cached_tokens=0,
            output_tokens=120,
            cost_usd=0.002,
        )

        service = AISupervisorService(engine=engine, settings=settings, gateway=mock_gateway)
        report = service.run_deep_audit(project_id, use_llm=True)

        assert report.used_llm is True
        assert report.summary == "Виявлено 1 ризик стилістики у вступі."
        assert len(report.findings) == 1
        assert report.findings[0].deep_link == f"/project/{project_id}/reader/{ch_id}?paragraph=1"

        call_kwargs = mock_gateway.complete.call_args.kwargs
        assert call_kwargs["stage"] == "supervisor"
        assert call_kwargs["response_format"]["type"] == "json_schema"
        assert call_kwargs["response_format"]["json_schema"]["strict"] is True
        user_msg = call_kwargs["messages"][1]["content"]
        assert "<audit_data>" in user_msg and "</audit_data>" in user_msg

        # Невалідний JSON -> record_parsing_failure + SupervisorError
        mock_gateway.complete.return_value = LLMResponse(
            content="{broken json",
            model_name="openai/gpt-4o-mini",
            finish_reason="stop",
            input_tokens=100,
            cached_tokens=0,
            output_tokens=10,
            cost_usd=0.001,
        )
        with pytest.raises(SupervisorError):
            service.run_deep_audit(project_id, use_llm=True)

        mock_gateway.record_parsing_failure.assert_called_once()
        assert mock_gateway.record_parsing_failure.call_args.args[0] == project_id
    finally:
        engine.dispose()
