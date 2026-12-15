"""Модульні та інтеграційні тести триетапного конвеєра перекладу (PipelineOrchestrator)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sqlmodel import select

from app.core.config import Settings
from app.core.exceptions import (
    AnchorIntegrityError,
    LLMOutputParseError,
    ManualEditProtectionError,
    PipelineError,
)
from app.db.models import (
    ArcSummary,
    Chapter,
    ChapterStatus,
    EventLevel,
    GlossaryTerm,
    LanguagePreset,
    Project,
    RevisionReason,
    RevisionStage,
    SystemEvent,
)
from app.db.session import create_db_engine, get_session, init_db
from app.services.llm_gateway import LLMGateway
from app.services.pipeline import (
    FlagItem,
    PipelineOrchestrator,
    align_flags_to_paragraphs,
    parse_stage1_json,
    parse_stage2_xml,
    parse_stage3_xml,
    split_into_chunks,
    validate_media_anchors,
)


def _mock_llm_response(content: str) -> dict[str, Any]:
    return {
        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 90,
            "prompt_tokens_details": {"cached_tokens": 60},
        },
    }


def _setup_pipeline_env(
    tmp_data_dir: Path,
    *,
    autopilot_mode: bool = True,
    chunk_max_chars: int = 11_000,
    chunk_overlap_paragraphs: int = 2,
    raw_text: str = "Первый абзац з [[IMG:001]].\n\nКім Хьон-у вийшов у коридор.",
    completion_fn: Any = None,
) -> tuple[Any, Settings, LLMGateway, PipelineOrchestrator, int, int]:
    settings = Settings(
        data_dir=tmp_data_dir,
        llm_max_retries=0,
        circuit_breaker_max_consecutive_failures=2,
    )
    engine = create_db_engine(settings.db_path)
    init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)

    with get_session(engine) as session:
        preset = LanguagePreset(
            code="kr_ua",
            name="Korean -> Ukrainian",
            source_lang="ko",
            target_lang="uk",
            stage1_prompt="STAGE1_STATIC_PREFIX",
            stage2_prompt="STAGE2_STATIC_PREFIX",
            stage3_prompt="STAGE3_STATIC_PREFIX",
            transliteration_rules="Кім Хьон-у — через дефіс.",
        )
        session.add(preset)
        session.flush()
        assert preset.id is not None

        project = Project(
            title="Test Novel",
            language_preset_id=preset.id,
            autopilot_mode=autopilot_mode,
            stage1_model="gemini/gemini-2.5-flash",
            stage2_model="anthropic/claude-sonnet-4",
            stage3_model="anthropic/claude-opus-4",
        )
        session.add(project)
        session.flush()
        assert project.id is not None

        session.add(
            ArcSummary(
                project_id=project.id,
                start_chapter=1,
                end_chapter=1,
                summary_text="Початок першої арки.",
            )
        )
        session.add(
            Chapter(
                project_id=project.id,
                chapter_number=1,
                title="Вступ",
                status=ChapterStatus.EDITED,
                raw_text="Попередня глава.",
                chapter_summary="Герой прокинувся у підземеллі.",
                content_hash="prev-hash-1",
            )
        )
        target_chapter = Chapter(
            project_id=project.id,
            chapter_number=2,
            title="Глава 2",
            status=ChapterStatus.NEW,
            raw_text=raw_text,
            content_hash="target-hash-2",
        )
        session.add(target_chapter)
        session.flush()
        assert target_chapter.id is not None

        gateway = LLMGateway(
            engine=engine,
            settings=settings,
            completion_fn=completion_fn or (lambda **_kw: _mock_llm_response("")),
            sleep_fn=lambda _s: None,
        )
        orchestrator = PipelineOrchestrator(
            gateway=gateway,
            engine=engine,
            settings=settings,
            chunk_max_chars=chunk_max_chars,
            chunk_overlap_paragraphs=chunk_overlap_paragraphs,
        )
        return engine, settings, gateway, orchestrator, project.id, target_chapter.id


def test_full_autopilot_runs_three_stages_with_prompt_caching_and_revisions(
    tmp_data_dir: Path,
) -> None:
    captured_calls: list[dict[str, Any]] = []

    def _completion(**kwargs: Any) -> dict[str, Any]:
        captured_calls.append(kwargs)
        call_idx = len(captured_calls)
        if call_idx == 1:
            payload = {
                "terms": [
                    {
                        "original_term": "Кім Хьон-у",
                        "translated_term": "Кім Хьон-у",
                        "aliases": ["Хьон-у"],
                        "category": "character",
                        "gender_or_notes": "чол.",
                    }
                ],
                "chapter_summary": "Кім Хьон-у вийшов у коридор.",
                "flags": [],
            }
            return _mock_llm_response(json.dumps(payload, ensure_ascii=False))
        if call_idx == 2:
            return _mock_llm_response(
                "<translation>Перший абзац з [[IMG:001]].\n\n"
                "Кім Хьон-у повільно вийшов у коридор.</translation>\n"
                '<flags><flag paragraph_index="1" level="warning" '
                'quote="повільно вийшов" explanation="Перевірити темп" /></flags>'
            )
        return _mock_llm_response(
            "<edited_text>Перший абзац із [[IMG:001]].\n\n"
            "Кім Хьон-у ступив у темний коридор.</edited_text>\n"
            '<footnotes><footnote marker="1">Примітка редактора.</footnote></footnotes>\n'
            "<summary_update>Кім Хьон-у увійшов до темного коридору.</summary_update>\n"
            "<flags></flags>"
        )

    engine, _settings, _gw, orchestrator, project_id, chapter_id = _setup_pipeline_env(
        tmp_data_dir,
        autopilot_mode=True,
        completion_fn=_completion,
    )
    try:
        result = orchestrator.run_chapter(chapter_id)
        assert result.final_status == ChapterStatus.EDITED
        assert result.paused_for_review is False
        assert len(captured_calls) == 3

        # Етап 1 використовує json_schema
        assert captured_calls[0]["response_format"]["type"] == "json_schema"
        assert captured_calls[0]["response_format"]["json_schema"]["strict"] is True

        # Prompt Caching: статика (профіль + арки) в system; динаміка в user
        for call in captured_calls:
            sys_msg = call["messages"][0]["content"]
            usr_msg = call["messages"][1]["content"]
            assert "<arc_summaries>" in sys_msg
            assert "Початок першої арки." in sys_msg
            assert "<glossary>" not in sys_msg
            assert "<recent_chronology>" not in sys_msg

            assert "<glossary>" in usr_msg
            assert "<recent_chronology>" in usr_msg
            assert "Герой прокинувся у підземеллі." in usr_msg
            assert "<source_text>" in usr_msg

        # На Етапі 2 динамічний глосарій уже підтягнув термін, доданий на Етапі 1
        assert "Кім Хьон-у -> Кім Хьон-у" in captured_calls[1]["messages"][1]["content"]
        # На Етапі 3 є <draft_text>
        assert "<draft_text>" in captured_calls[2]["messages"][1]["content"]

        with get_session(engine) as session:
            chapter = session.get(Chapter, chapter_id)
            assert chapter is not None
            assert chapter.status == ChapterStatus.EDITED
            assert "[[IMG:001]]" in (chapter.final_text or "")
            assert chapter.chapter_summary == "Кім Хьон-у увійшов до темного коридору."
            footnotes = json.loads(chapter.footnotes_json)
            assert footnotes == [{"marker": "1", "text": "Примітка редактора."}]

            terms = session.exec(
                select(GlossaryTerm).where(GlossaryTerm.project_id == project_id)
            ).all()
            assert len(terms) == 1
            assert terms[0].original_term == "Кім Хьон-у"

            revisions = orchestrator.get_chapter_revisions(chapter_id)
            assert len(revisions) == 2
            assert revisions[0].stage == RevisionStage.DRAFT
            assert revisions[1].stage == RevisionStage.FINAL
    finally:
        engine.dispose()


def test_semi_automatic_mode_pauses_after_stage1_and_resumes(tmp_data_dir: Path) -> None:
    calls: list[str] = []

    def _completion(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs["model"])
        if len(calls) == 1:
            return _mock_llm_response(
                json.dumps(
                    {
                        "terms": [],
                        "chapter_summary": "Саммарі після Етапу 1.",
                        "flags": [],
                    },
                    ensure_ascii=False,
                )
            )
        if len(calls) == 2:
            return _mock_llm_response(
                "<translation>Чорновик [[IMG:001]].\n\nДругий абзац.</translation>"
            )
        return _mock_llm_response(
            "<edited_text>Фінал [[IMG:001]].\n\nДругий абзац.</edited_text>"
        )

    engine, _settings, _gw, orchestrator, _pid, chapter_id = _setup_pipeline_env(
        tmp_data_dir,
        autopilot_mode=False,
        completion_fn=_completion,
    )
    try:
        paused = orchestrator.run_chapter(chapter_id)
        assert paused.paused_for_review is True
        assert paused.final_status == ChapterStatus.EXTRACTED
        assert len(calls) == 1

        resumed = orchestrator.run_chapter(chapter_id, resume_after_review=True)
        assert resumed.paused_for_review is False
        assert resumed.final_status == ChapterStatus.EDITED
        assert len(calls) == 3
    finally:
        engine.dispose()


def test_split_into_chunks_and_stage2_chunked_reassembly(tmp_data_dir: Path) -> None:
    para1 = "А" * 40 + " [[IMG:001]]"
    para2 = "Б" * 40
    para3 = "В" * 40
    para4 = "Г" * 40 + " [[IMG:002]]"
    full_text = "\n\n".join([para1, para2, para3, para4])

    chunks = split_into_chunks(full_text, max_chars=100, overlap_paragraphs=1)
    assert len(chunks) >= 2
    assert chunks[0].overlap_context == ""
    assert chunks[0].start_paragraph_index == 0
    assert chunks[1].overlap_context != ""
    assert chunks[1].start_paragraph_index > 0

    # Одинокий наддовгий абзац не призводить до нескінченного циклу
    huge = ("Х" * 250) + "\n\n" + ("У" * 30)
    huge_chunks = split_into_chunks(huge, max_chars=100, overlap_paragraphs=1)
    assert len(huge_chunks) == 2
    assert len(huge_chunks[0].text) == 250

    seen_user_prompts: list[str] = []

    def _completion(**kwargs: Any) -> dict[str, Any]:
        usr = kwargs["messages"][1]["content"]
        seen_user_prompts.append(usr)
        idx = len(seen_user_prompts)
        if idx == 1:
            return _mock_llm_response(
                "<translation>Переклад 1 [[IMG:001]].\n\nПереклад 2.</translation>"
            )
        return _mock_llm_response(
            "<translation>Переклад 3.\n\nПереклад 4 [[IMG:002]].</translation>\n"
            '<flags><flag paragraph_index="1" level="critical" '
            'quote="Переклад 4" explanation="Критична перевірка" /></flags>'
        )

    engine, _settings, _gw, orchestrator, _pid, chapter_id = _setup_pipeline_env(
        tmp_data_dir,
        chunk_max_chars=110,
        chunk_overlap_paragraphs=1,
        raw_text=full_text,
        completion_fn=_completion,
    )
    try:
        s2 = orchestrator.run_stage2(chapter_id)
        assert len(seen_user_prompts) == 2
        assert "<previous_context>" not in seen_user_prompts[0]
        assert "<previous_context>" in seen_user_prompts[1]
        assert "[[IMG:001]]" in s2.translation
        assert "[[IMG:002]]" in s2.translation
        assert len(s2.flags) == 1
        assert s2.flags[0].matched_paragraph_index == 3

        with get_session(engine) as session:
            events = session.exec(
                select(SystemEvent).where(SystemEvent.level == EventLevel.CRITICAL)
            ).all()
            assert len(events) == 1
            assert events[0].category == "pipeline_flag"
    finally:
        engine.dispose()


def test_missing_media_anchor_raises_and_increments_gateway_failures(
    tmp_data_dir: Path,
) -> None:
    def _drop_anchor_completion(**_kwargs: Any) -> dict[str, Any]:
        return _mock_llm_response("<translation>Текст без якоря.</translation>")

    engine, _settings, gw, orchestrator, project_id, chapter_id = _setup_pipeline_env(
        tmp_data_dir,
        raw_text="Текст з [[IMG:001]].",
        completion_fn=_drop_anchor_completion,
    )
    try:
        assert gw._consecutive_failures.get(project_id, 0) == 0
        with pytest.raises(AnchorIntegrityError) as exc_info:
            orchestrator.run_stage2(chapter_id)
        assert exc_info.value.missing_anchors == ("[[IMG:001]]",)
        assert gw._consecutive_failures.get(project_id) == 1
    finally:
        engine.dispose()


def test_align_flags_exact_and_fuzzy_fallback() -> None:
    text = (
        "Перший абзац про спокійне ранкове небо над містом.\n\n"
        "Другий абзац: він повільно відчинив важкі дубові двері зали.\n\n"
        "Третій абзац із коротким діалогом."
    )
    flags = [
        FlagItem(
            paragraph_index=0,
            quote="ранкове небо",
            level="warning",
            explanation="Exact at index",
        ),
        FlagItem(
            paragraph_index=0,
            quote="коротким діалогом",
            level="warning",
            explanation="Exact in other paragraph",
        ),
        FlagItem(
            paragraph_index=0,
            quote="він повільно відкрив важкі дубові двері залу",
            level="critical",
            explanation="Fuzzy difflib match",
        ),
        FlagItem(
            paragraph_index=0,
            quote="зовсім неіснуючий фрагмент тексту",
            level="warning",
            explanation="No match",
        ),
    ]
    aligned = align_flags_to_paragraphs(text, flags)
    assert aligned[0].matched_paragraph_index == 0
    assert aligned[1].matched_paragraph_index == 2
    assert aligned[2].matched_paragraph_index == 1
    assert aligned[3].matched_paragraph_index is None


def test_manual_edit_protection_skip_and_force_overwrite(tmp_data_dir: Path) -> None:
    def _completion(**kwargs: Any) -> dict[str, Any]:
        sys_msg = kwargs["messages"][0]["content"]
        if "STAGE1_STATIC_PREFIX" in sys_msg:
            return _mock_llm_response(
                json.dumps({"terms": [], "chapter_summary": "Оновлене саммарі.", "flags": []})
            )
        if "STAGE2_STATIC_PREFIX" in sys_msg:
            return _mock_llm_response("<translation>Новий чорновик [[IMG:001]].</translation>")
        return _mock_llm_response("<edited_text>Новий фінал [[IMG:001]].</edited_text>")

    engine, _settings, _gw, orchestrator, _pid, chapter_id = _setup_pipeline_env(
        tmp_data_dir,
        completion_fn=_completion,
    )
    try:
        rev = orchestrator.save_manual_edit(
            chapter_id,
            stage=RevisionStage.FINAL,
            new_text="Ручний фінал [[IMG:001]].",
        )
        assert rev.version_num == 1
        assert rev.change_reason == RevisionReason.MANUAL_EDIT

        with pytest.raises(ManualEditProtectionError):
            orchestrator.run_chapter(chapter_id)

        skipped_results = orchestrator.run_chapters([chapter_id], skip_manually_edited=True)
        assert skipped_results == []

        forced = orchestrator.run_chapter(chapter_id, force_overwrite=True)
        assert forced.final_status == ChapterStatus.EDITED

        final_revisions = orchestrator.get_chapter_revisions(chapter_id, stage=RevisionStage.FINAL)
        assert [r.version_num for r in final_revisions] == [1, 2]
    finally:
        engine.dispose()


def test_targeted_reedit_and_rollback_to_revision(tmp_data_dir: Path) -> None:
    captured_user: list[str] = []

    def _completion(**kwargs: Any) -> dict[str, Any]:
        captured_user.append(kwargs["messages"][1]["content"])
        return _mock_llm_response(
            "<edited_text>Відредагований Меч Світанку [[IMG:001]].</edited_text>\n"
            '<footnotes>[{"marker": "*", "text": "Нова назва меча"}]</footnotes>'
        )

    engine, _settings, _gw, orchestrator, _pid, chapter_id = _setup_pipeline_env(
        tmp_data_dir,
        completion_fn=_completion,
    )
    try:
        rev1 = orchestrator.save_manual_edit(
            chapter_id,
            stage=RevisionStage.FINAL,
            new_text="Старий Меч Зорі [[IMG:001]].",
        )
        # Очищаємо прапорець або передаємо force_overwrite=True, щоб перевірити перередактуру
        out = orchestrator.targeted_reedit_chapter(
            chapter_id,
            directive="Замінити назву меча з узгодженням відмінків.",
            term_old="Меч Зорі",
            term_new="Меч Світанку",
            force_overwrite=True,
        )
        assert "Меч Світанку" in out.edited_text
        assert "<reedit_directive>" in captured_user[0]
        assert "Меч Зорі" in captured_user[0]
        assert "Меч Світанку" in captured_user[0]

        revisions = orchestrator.get_chapter_revisions(chapter_id, stage=RevisionStage.FINAL)
        assert len(revisions) == 2
        assert revisions[1].change_reason == RevisionReason.TARGETED_REEDIT

        assert rev1.id is not None
        rolled = orchestrator.rollback_to_revision(chapter_id, rev1.id)
        assert rolled.version_num == 3
        assert rolled.text_content == "Старий Меч Зорі [[IMG:001]]."

        with get_session(engine) as session:
            chapter = session.get(Chapter, chapter_id)
            assert chapter is not None
            assert chapter.final_text == "Старий Меч Зорі [[IMG:001]]."

        # Історія незмінна (3 версії)
        all_revs = orchestrator.get_chapter_revisions(chapter_id, stage=RevisionStage.FINAL)
        assert len(all_revs) == 3

        with pytest.raises(PipelineError):
            orchestrator.rollback_to_revision(chapter_id, 999999)
    finally:
        engine.dispose()


def test_parsers_handle_unescaped_xml_chars_and_raise_on_malformed(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Неекрановані <, >, &, лапки всередині художнього тексту не ламають Stage 2/3
    s2 = parse_stage2_xml(
        "<translation>[Системне вікно: Сила < 10 & 'Вдача' > 5]\n"
        'Він крикнув: "Уперед!"</translation>\n'
        '<flags><flag paragraph_index="0" level="warning" '
        'quote="Сила &lt; 10 & \'Вдача\'" explanation="Символи OK" /></flags>'
    )
    assert "Сила < 10 & 'Вдача' > 5" in s2.translation
    assert len(s2.flags) == 1

    s3 = parse_stage3_xml(
        "<edited_text>Фінал &amp; тест <перевірка>.</edited_text>\n"
        "<summary_update>Коротке оновлення.</summary_update>"
    )
    assert "Фінал &amp; тест <перевірка>." in s3.edited_text
    assert s3.summary_update == "Коротке оновлення."

    s1 = parse_stage1_json('```json\n{"terms": [], "chapter_summary": "Ок", "flags": []}\n```')
    assert s1.chapter_summary == "Ок"

    validate_media_anchors("A [[IMG:001]] [[IMG:001]]", "B [[IMG:001]] [[IMG:001]]")
    with pytest.raises(AnchorIntegrityError):
        validate_media_anchors("A [[IMG:001]] [[IMG:001]]", "B [[IMG:001]]")

    # Тест запису збоїв парсингу в LLMGateway при битому JSON / відсутньому <translation>
    responses = iter(["not valid json", "<flags></flags>"])

    engine, _settings, gw, orchestrator, project_id, chapter_id = _setup_pipeline_env(
        tmp_data_dir,
        completion_fn=lambda **_kw: _mock_llm_response(next(responses)),
    )
    recorded_details: list[str] = []
    orig_record = gw.record_parsing_failure

    def _spy_record(
        project_id: int,
        *,
        chapter_id: int | None = None,
        detail: str = "Помилка парсингу відповіді LLM",
    ) -> None:
        recorded_details.append(detail)
        orig_record(project_id, chapter_id=chapter_id, detail=detail)

    monkeypatch.setattr(gw, "record_parsing_failure", _spy_record)
    try:
        with pytest.raises(LLMOutputParseError):
            orchestrator.run_stage1(chapter_id)
        with pytest.raises(LLMOutputParseError):
            orchestrator.run_stage2(chapter_id)

        assert len(recorded_details) == 2
        assert gw._consecutive_failures.get(project_id) == 1

        with pytest.raises(LLMOutputParseError):
            parse_stage2_xml("<translation>Ок</translation><flags>невалідний блок</flags>")
    finally:
        engine.dispose()
