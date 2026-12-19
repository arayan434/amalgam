"""Модульні тести фасаду WorkspaceService, XSS-рендеру, diff та дизайн-системи."""

from __future__ import annotations

import ast
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.core.exceptions import (
    BackupError,
    CircuitBreakerError,
    ManualEditProtectionError,
    PathSecurityError,
    PipelineError,
    PresetNotFoundError,
    SafetyRefusalError,
)
from app.db.models import (
    ApiUsageLog,
    ArcSummary,
    BatchJob,
    Chapter,
    ChapterRevision,
    ChapterStatus,
    EventLevel,
    GlossaryStatus,
    LanguagePreset,
    RevisionReason,
    RevisionStage,
    SystemEvent,
)
from app.db.session import create_db_engine, get_session, init_db
from app.services.batch_manager import BatchJobDTO
from app.services.model_catalog import ModelCatalogService
from app.services.pipeline import (
    FlagItem,
    FootnoteItem,
    PipelineRunResult,
    Stage1Output,
    Stage2Output,
    Stage3Output,
)
from app.services.workspace_service import (
    WorkspaceService,
    build_aligned_paragraphs,
    compute_word_diff_html,
    render_highlighted_paragraph_html,
)
from app.ui import theme


def _setup_workspace(tmp_data_dir: Path, **settings_kwargs: object) -> tuple[WorkspaceService, int]:
    settings = Settings(data_dir=tmp_data_dir, **settings_kwargs)  # type: ignore[arg-type]
    engine = create_db_engine(settings.db_path)
    init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)

    with get_session(engine) as session:
        preset = LanguagePreset(
            code="kr_ua",
            name="Korean -> Ukrainian",
            source_lang="ko",
            target_lang="uk",
            stage1_prompt="S1",
            stage2_prompt="S2",
            stage3_prompt="S3",
        )
        session.add(preset)
        session.flush()
        assert preset.id is not None
        preset_id = preset.id

    return WorkspaceService(engine=engine, settings=settings), preset_id


def test_render_highlighted_paragraph_html_escapes_xss_and_handles_unmatched() -> None:
    text = 'Привіт <script>alert(1)</script> та "цитата" у тексті.\nНовий рядок.'
    flags = [
        FlagItem(
            paragraph_index=0,
            quote="<script>alert(1)</script>",
            level="critical",
            explanation='Небезпечний тег <img src=x onerror="alert(2)">',
        ),
        FlagItem(
            paragraph_index=0,
            quote="неіснуюча цитата",
            level="warning",
            explanation="Перевірте контекст",
        ),
    ]

    rendered = render_highlighted_paragraph_html(text, flags)

    assert "<script>" not in rendered
    assert "<img " not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert 'class="amalgam-flag amalgam-flag-critical"' in rendered
    assert "<mark " in rendered
    assert "неіснуюча цитата" not in rendered
    assert 'class="amalgam-flag amalgam-flag-warning"' in rendered
    assert "[Сумнів перекладу]" in rendered
    assert "<br/>" in rendered


def test_compute_word_diff_html_escapes_html_and_marks_changes() -> None:
    old_text = "Він відкрив старі двері <img onerror=alert(1)>\nКінець."
    new_text = "Він тихо відчинив нові двері <img onerror=alert(1)>\nКінець."

    old_html, new_html = compute_word_diff_html(old_text, new_text)

    assert "<img " not in old_html
    assert "<img " not in new_html
    assert "&lt;img onerror=alert(1)&gt;" in old_html
    assert "&lt;img onerror=alert(1)&gt;" in new_html
    assert '<del class="amalgam-diff-del">' in old_html
    assert '<ins class="amalgam-diff-ins">' in new_html
    assert "<br/>" in old_html


def test_build_aligned_paragraphs_handles_unequal_counts_and_flags() -> None:
    raw = "Перший абзац.\n\nДругий абзац.\n\nТретій абзац."
    draft = "Draft 1.\n\nDraft 2."
    final = "Final 1."
    draft_flags = [
        FlagItem(
            paragraph_index=0,
            matched_paragraph_index=1,
            quote="Draft 2",
            level="warning",
            explanation="Уточніть стиль",
        )
    ]
    final_flags = [
        FlagItem(
            paragraph_index=0,
            quote="Final 1",
            level="critical",
            explanation="Перевірте сенс",
        )
    ]

    rows = build_aligned_paragraphs(
        raw,
        draft,
        final,
        draft_flags=draft_flags,
        final_flags=final_flags,
    )

    assert len(rows) == 3
    assert rows[0].final_flags[0].quote == "Final 1"
    assert '<mark class="amalgam-flag amalgam-flag-critical"' in rows[0].final_html
    assert rows[1].draft_flags[0].quote == "Draft 2"
    assert '<mark class="amalgam-flag amalgam-flag-warning"' in rows[1].draft_html
    assert rows[2].raw_text == "Третій абзац."
    assert rows[2].draft_text == ""
    assert rows[2].final_text == ""


def test_workspace_project_lifecycle_and_circuit_breaker(tmp_data_dir: Path) -> None:
    service, preset_id = _setup_workspace(tmp_data_dir)
    card = service.create_project(
        title="Хроніки Вежі",
        author="Кім",
        description="Тестовий опис",
        language_preset_id=preset_id,
        autopilot_mode=False,
        stage1_model="gemini/gemini-2.5-flash",
        stage2_model="anthropic/claude-sonnet-4",
        stage3_model="anthropic/claude-opus-4",
    )
    assert card.title == "Хроніки Вежі"
    assert card.preset_name == "Korean -> Ukrainian"
    assert card.autopilot_mode is False

    updated = service.update_project_settings(card.id, title="Хроніки Вежі 2", autopilot_mode=True)
    assert updated.title == "Хроніки Вежі 2"
    assert updated.autopilot_mode is True

    with get_session(service._engine) as session:
        from app.db.models import Project

        proj = session.get(Project, card.id)
        assert proj is not None
        proj.circuit_breaker_tripped = True
        session.add(proj)
        session.add(
            Chapter(
                project_id=card.id,
                chapter_number=1,
                title="Глава 1",
                status=ChapterStatus.EDITED,
                raw_text="Raw",
                content_hash="h1",
            )
        )
        session.add(
            Chapter(
                project_id=card.id,
                chapter_number=2,
                title="Глава 2",
                status=ChapterStatus.ERROR,
                raw_text="Raw 2",
                content_hash="h2",
            )
        )
        session.add(
            BatchJob(
                project_id=card.id,
                provider="anthropic",
                external_batch_id="batch_1",
                stage="stage2",
                status="in_progress",
            )
        )
        session.add(
            SystemEvent(
                project_id=card.id,
                level=EventLevel.CRITICAL,
                category="circuit_breaker",
                message="Tripped",
                is_resolved=False,
            )
        )

    cards = service.list_project_cards()
    assert len(cards) == 1
    assert cards[0].circuit_breaker_tripped is True
    assert cards[0].total_chapters == 2
    assert cards[0].edited_chapters == 1
    assert cards[0].error_chapters == 1
    assert cards[0].progress_ratio == 0.5
    assert cards[0].active_batches == 1
    assert cards[0].unresolved_critical_events == 1

    service.unlock_circuit_breaker(card.id)
    unlocked = service.get_project_card(card.id)
    assert unlocked.circuit_breaker_tripped is False
    assert unlocked.unresolved_critical_events == 0


def test_workspace_chapter_revisions_flags_manual_edit_and_rollback(tmp_data_dir: Path) -> None:
    service, preset_id = _setup_workspace(tmp_data_dir)
    project = service.create_project(title="Роман", language_preset_id=preset_id)

    draft_flag = FlagItem(
        paragraph_index=0,
        quote="чорновий фрагмент",
        level="warning",
        explanation="Перевірте термін",
    )
    final_flag = FlagItem(
        paragraph_index=0,
        quote="фінальний фрагмент",
        level="critical",
        explanation="Неточність у діалозі",
    )

    with get_session(service._engine) as session:
        ch1 = Chapter(
            project_id=project.id,
            chapter_number=1,
            title="Пролог",
            status=ChapterStatus.EDITED,
            raw_text="원문 1",
            draft_text="Чорновий фрагмент.",
            final_text="Фінальний фрагмент.",
            chapter_summary="Герой прокинувся.",
            content_hash="hash1",
        )
        ch2 = Chapter(
            project_id=project.id,
            chapter_number=2,
            title="Глава 2",
            status=ChapterStatus.EDITED,
            raw_text="원문 2",
            draft_text="Чорновий фрагмент 2.",
            final_text="Фінальний фрагмент 2.",
            footnotes_json=json.dumps([{"marker": "1", "text": "Примітка"}], ensure_ascii=False),
            content_hash="hash2",
        )
        session.add(ch1)
        session.add(ch2)
        session.flush()
        assert ch1.id is not None
        assert ch2.id is not None
        ch2_id = ch2.id

        session.add(
            ArcSummary(
                project_id=project.id,
                start_chapter=1,
                end_chapter=1,
                summary_text="Початок історії",
            )
        )
        rev_draft = ChapterRevision(
            chapter_id=ch2_id,
            stage=RevisionStage.DRAFT,
            version_num=1,
            text_content="Чорновий фрагмент 2.",
            flags_json=json.dumps([draft_flag.model_dump()], ensure_ascii=False),
            model_name="sonnet",
            change_reason=RevisionReason.INITIAL,
        )
        rev_final = ChapterRevision(
            chapter_id=ch2_id,
            stage=RevisionStage.FINAL,
            version_num=1,
            text_content="Фінальний фрагмент 2.",
            footnotes_json=ch2.footnotes_json,
            flags_json=json.dumps([final_flag.model_dump()], ensure_ascii=False),
            model_name="opus",
            change_reason=RevisionReason.INITIAL,
        )
        session.add(rev_draft)
        session.add(rev_final)
        session.flush()
        assert rev_final.id is not None
        initial_final_rev_id = rev_final.id

    ws = service.get_chapter_workspace(ch2_id)
    assert len(ws.draft_flags) == 1
    assert len(ws.final_flags) == 1
    assert ws.footnotes == [FootnoteItem(marker="1", text="Примітка")]
    assert ws.arc_summaries == [(1, 1, "Початок історії")]
    assert ws.recent_chronology == [(1, "Пролог", "Герой прокинувся.")]
    assert '<mark class="amalgam-flag amalgam-flag-critical"' in ws.aligned_rows[0].final_html

    edited_rev = service.save_manual_edit(
        ch2_id,
        stage=RevisionStage.FINAL,
        new_text="Оновлений фінальний текст.",
        footnotes=[FootnoteItem(marker="1", text="Нова примітка")],
    )
    assert edited_rev.version_num == 2
    assert edited_rev.change_reason == RevisionReason.MANUAL_EDIT

    service.save_chapter_summary(ch2_id, "Короткий підсумок 2")
    ws_after_edit = service.get_chapter_workspace(ch2_id)
    assert ws_after_edit.final_text == "Оновлений фінальний текст."
    assert ws_after_edit.chapter.is_manually_edited is True
    assert ws_after_edit.chapter_summary == "Короткий підсумок 2"

    rolled_back = service.rollback_to_revision(ch2_id, initial_final_rev_id)
    assert rolled_back.version_num == 3
    assert rolled_back.text_content == "Фінальний фрагмент 2."
    assert service.get_chapter_workspace(ch2_id).final_text == "Фінальний фрагмент 2."


def test_workspace_glossary_aliases_search_and_bulk_confirm(tmp_data_dir: Path) -> None:
    service, preset_id = _setup_workspace(tmp_data_dir)
    project = service.create_project(title="Глосарій-тест", language_preset_id=preset_id)

    t1 = service.create_glossary_term(
        project.id,
        original_term="김현우",
        translated_term="Кім Хьон-у",
        aliases=["Хьон-у", "Темний Мечник"],
        category="character",
        status=GlossaryStatus.PENDING_REVIEW,
    )
    t2 = service.create_glossary_term(
        project.id,
        original_term="마탑",
        translated_term="Вежа Магії",
        aliases=["Чорна Вежа"],
        category="location",
        status=GlossaryStatus.PENDING_REVIEW,
    )

    by_alias = service.list_glossary_terms(project.id, search="мечник")
    assert [t.id for t in by_alias] == [t1.id]

    pending_only = service.list_glossary_terms(project.id, status=GlossaryStatus.PENDING_REVIEW)
    assert len(pending_only) == 2

    confirmed_count = service.bulk_confirm_terms([t1.id, t2.id])
    assert confirmed_count == 2
    assert service.list_glossary_terms(project.id, status=GlossaryStatus.PENDING_REVIEW) == []
    assert len(service.list_glossary_terms(project.id, status=GlossaryStatus.CONFIRMED)) == 2


def test_workspace_api_key_statuses_and_usage_summary(tmp_data_dir: Path) -> None:
    test_api_key = "sk-test-do-not-leak"
    service, preset_id = _setup_workspace(
        tmp_data_dir,
        gemini_api_key=SecretStr(test_api_key),
        anthropic_api_key=None,
        openai_api_key=SecretStr(""),
        nvidia_nim_api_key=SecretStr("nvapi-test-status-key-9999"),
    )
    project = service.create_project(title="Usage Test", language_preset_id=preset_id)

    statuses = service.get_api_key_statuses()
    status_map = {s.env_var: s for s in statuses}
    assert status_map["GEMINI_API_KEY"].is_configured is True
    assert status_map["ANTHROPIC_API_KEY"].is_configured is False
    assert status_map["OPENAI_API_KEY"].is_configured is False
    assert status_map["NVIDIA_NIM_API_KEY"].is_configured is True
    assert "OLLAMA_BASE_URL" not in status_map
    assert test_api_key not in repr(statuses)

    with get_session(service._engine) as session:
        session.add(
            ApiUsageLog(
                project_id=project.id,
                stage="stage2",
                model_name="sonnet",
                input_tokens=1000,
                cached_tokens=600,
                output_tokens=400,
                cost_usd=0.05,
            )
        )
        session.add(
            ApiUsageLog(
                project_id=project.id,
                stage="stage3",
                model_name="opus",
                input_tokens=1000,
                cached_tokens=400,
                output_tokens=500,
                cost_usd=0.15,
            )
        )

    usage = service.get_usage_summary(project.id)
    assert usage.total_input_tokens == 2000
    assert usage.total_cached_tokens == 1000
    assert usage.total_output_tokens == 900
    assert abs(usage.total_cost_usd - 0.20) < 1e-9
    assert abs(usage.cache_hit_ratio - 0.5) < 1e-9
    assert usage.by_stage["stage2"]["calls"] == 1
    assert usage.by_stage["stage3"]["output_tokens"] == 500


def test_theme_module_respects_boundaries_and_badge_contracts() -> None:
    theme_path = Path(__file__).resolve().parents[1] / "app" / "ui" / "theme.py"
    source = theme_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    forbidden_modules = {
        "sqlmodel",
        "sqlalchemy",
        "sqlite3",
        "litellm",
        "defusedxml",
        "app.db.session",
    }
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)

    for forbidden in forbidden_modules:
        assert not any(
            mod == forbidden or mod.startswith(f"{forbidden}.") for mod in imported_modules
        )

    for status in ChapterStatus:
        label, icon, css_cls = theme.status_badge_meta(status)
        assert label
        assert icon
        assert css_cls.startswith("amalgam-badge-")

    assert ".amalgam-reader-grid" in theme.AMALGAM_THEME_CSS
    assert "body.body--dark" in theme.AMALGAM_THEME_CSS
    assert ":focus-visible" in theme.AMALGAM_THEME_CSS


def test_theme_persistence_helpers() -> None:
    previous = theme.get_saved_theme_mode()
    try:
        assert theme.set_saved_theme_mode("dark") == "dark"
        assert theme.get_saved_theme_mode() == "dark"
        assert theme.theme_mode_to_dark_value("dark") is True
        assert theme.theme_mode_icon("dark") == "light_mode"

        assert theme.set_saved_theme_mode("auto") == "auto"
        assert theme.get_saved_theme_mode() == "auto"
        assert theme.theme_mode_to_dark_value("auto") is None
        assert theme.theme_mode_icon("auto") == "brightness_auto"

        assert theme.set_saved_theme_mode("unexpected_value") == "light"
        assert theme.get_saved_theme_mode() == "light"
        assert theme.theme_mode_to_dark_value("light") is False
        assert theme.theme_mode_icon("light") == "dark_mode"
    finally:
        theme.set_saved_theme_mode(previous)


def test_workspace_shared_subservices_and_gateway_breaker_state(tmp_data_dir: Path) -> None:
    service, preset_id = _setup_workspace(tmp_data_dir)
    project = service.create_project(title="Breaker Test", language_preset_id=preset_id)

    gateway = service._build_gateway()
    orchestrator = service._build_orchestrator()
    supervisor = service._build_supervisor()
    batch_manager = service._build_batch_manager()

    assert service._build_gateway() is gateway
    assert service._build_orchestrator() is orchestrator
    assert service._build_supervisor() is supervisor
    assert service._build_batch_manager() is batch_manager
    assert orchestrator._gateway is gateway
    assert supervisor._gateway is gateway
    assert any(v is supervisor for v in vars(batch_manager).values())

    gateway.unlock_circuit_breaker = MagicMock(wraps=gateway.unlock_circuit_breaker)  # type: ignore[method-assign]
    with get_session(service._engine) as session:
        from app.db.models import Project

        proj = session.get(Project, project.id)
        assert proj is not None
        proj.circuit_breaker_tripped = True
        session.add(proj)

    service.unlock_circuit_breaker(project.id)
    assert service.get_project_card(project.id).circuit_breaker_tripped is False
    gateway.unlock_circuit_breaker.assert_called_once_with(project.id)


def test_workspace_sql_dashboard_and_chapter_list_many_chapters(tmp_data_dir: Path) -> None:
    service, preset_id = _setup_workspace(tmp_data_dir)
    p1 = service.create_project(title="Великий роман", language_preset_id=preset_id)
    p2 = service.create_project(title="Порожній проєкт")

    with get_session(service._engine) as session:
        for idx in range(1, 26):
            status = ChapterStatus.NEW
            draft_text = ""
            final_text = ""
            if idx <= 10:
                status = ChapterStatus.EDITED
                draft_text = f"Чорновик {idx}"
                final_text = f"Фінал {idx}"
            elif idx <= 15:
                status = ChapterStatus.TRANSLATED
                draft_text = f"Переклад {idx}"
                final_text = "   \n\t  "
            elif idx == 16:
                status = ChapterStatus.ERROR
            session.add(
                Chapter(
                    project_id=p1.id,
                    chapter_number=idx,
                    title=f"Глава {idx}",
                    status=status,
                    raw_text=f"Текст {idx} " + ("x" * 100),
                    draft_text=draft_text,
                    final_text=final_text,
                    content_hash=f"hash_{idx}",
                )
            )
        session.add(
            BatchJob(
                project_id=p1.id,
                provider="anthropic",
                external_batch_id="b_active",
                stage="stage2",
                status="IN_PROGRESS",
            )
        )
        session.add(
            BatchJob(
                project_id=p1.id,
                provider="anthropic",
                external_batch_id="b_done",
                stage="stage2",
                status="completed",
            )
        )
        session.add(
            ApiUsageLog(
                project_id=p1.id,
                stage="stage2",
                model_name="sonnet",
                input_tokens=500,
                cached_tokens=200,
                output_tokens=150,
                cost_usd=0.25,
            )
        )
        session.add(
            SystemEvent(
                project_id=p1.id,
                level=EventLevel.CRITICAL,
                category="watchdog",
                message="Alert",
                is_resolved=False,
            )
        )

    cards = {c.id: c for c in service.list_project_cards()}
    assert cards[p1.id].total_chapters == 25
    assert cards[p1.id].edited_chapters == 10
    assert cards[p1.id].translated_chapters == 5
    assert cards[p1.id].error_chapters == 1
    assert abs(cards[p1.id].progress_ratio - 0.4) < 1e-9
    assert cards[p1.id].active_batches == 1
    assert abs(cards[p1.id].total_cost_usd - 0.25) < 1e-9
    assert cards[p1.id].unresolved_critical_events == 1

    assert cards[p2.id].total_chapters == 0
    assert cards[p2.id].preset_name == "Не вказано"

    summaries = service.list_chapters(p1.id)
    assert len(summaries) == 25
    assert [s.chapter_number for s in summaries] == list(range(1, 26))
    assert summaries[0].has_draft is True
    assert summaries[0].has_final is True
    assert summaries[10].has_draft is True
    assert summaries[10].has_final is False  # whitespace-only final_text
    assert summaries[20].has_draft is False
    assert summaries[0].char_count == len("Текст 1 " + ("x" * 100))


def test_update_project_settings_unset_preserves_and_none_clears_preset(tmp_data_dir: Path) -> None:
    service, preset_id = _setup_workspace(tmp_data_dir)
    card = service.create_project(title="Пресет-тест", language_preset_id=preset_id)
    assert card.language_preset_id == preset_id

    # Omitting language_preset_id preserves the existing preset
    updated_title = service.update_project_settings(card.id, title="Нова назва")
    assert updated_title.title == "Нова назва"
    assert updated_title.language_preset_id == preset_id
    assert updated_title.preset_name == "Korean -> Ukrainian"

    # Passing language_preset_id=None explicitly clears the preset
    cleared = service.update_project_settings(card.id, language_preset_id=None)
    assert cleared.language_preset_id is None
    assert cleared.preset_name == "Не вказано"

    with pytest.raises(PresetNotFoundError):
        service.update_project_settings(card.id, language_preset_id=999999)


def test_bulk_confirm_terms_counts_only_newly_confirmed_and_processes_all(
    tmp_data_dir: Path,
) -> None:
    service, preset_id = _setup_workspace(tmp_data_dir)
    project = service.create_project(title="Bulk Confirm", language_preset_id=preset_id)

    t_confirmed = service.create_glossary_term(
        project.id,
        original_term="검",
        translated_term="Меч",
        status=GlossaryStatus.CONFIRMED,
    )
    t_pending_1 = service.create_glossary_term(
        project.id,
        original_term="탑",
        translated_term="Вежа",
        status=GlossaryStatus.PENDING_REVIEW,
    )
    t_pending_2 = service.create_glossary_term(
        project.id,
        original_term="마법",
        translated_term="Магія",
        status=GlossaryStatus.PENDING_REVIEW,
    )

    updated = service.bulk_confirm_terms(
        [t_confirmed.id, t_pending_1.id, t_pending_2.id, t_pending_1.id]
    )
    assert updated == 2
    assert service.bulk_confirm_terms([t_confirmed.id, t_pending_1.id, t_pending_2.id]) == 0
    assert len(service.list_glossary_terms(project.id, status=GlossaryStatus.CONFIRMED)) == 3


def test_render_highlighted_paragraph_html_unicode_boundaries_cyrillic_latin_cjk() -> None:
    text = "Темна Вежа стояла поруч, а Вежанин мовчав. A cat in catalog. 김현우가 마탑에 갔다."
    flags = [
        FlagItem(paragraph_index=0, quote="Вежа", level="warning", explanation="Власна назва"),
        FlagItem(paragraph_index=0, quote="cat", level="warning", explanation="Латиниця"),
        FlagItem(paragraph_index=0, quote="김현우", level="critical", explanation="Хангиль"),
    ]

    rendered = render_highlighted_paragraph_html(text, flags)
    assert rendered.count("<mark ") == 3
    assert (
        '<mark class="amalgam-flag amalgam-flag-warning" title="Власна назва">'
        '<span class="amalgam-flag-badge" aria-label="Сумнів перекладу">?</span>Вежа</mark>'
    ) in rendered
    assert "Вежанин мовчав" in rendered
    assert (
        '<mark class="amalgam-flag amalgam-flag-warning" title="Латиниця">'
        '<span class="amalgam-flag-badge" aria-label="Сумнів перекладу">?</span>cat</mark>'
    ) in rendered
    assert "in catalog." in rendered
    assert (
        '<mark class="amalgam-flag amalgam-flag-critical" title="Хангиль">'
        '<span class="amalgam-flag-badge" aria-label="Критичне зауваження">!</span>김현우</mark>가'
    ) in rendered


def test_compute_word_diff_html_disables_autojunk_for_long_repetitive_chapters() -> None:
    # >200 tokens with repeated word (>1% frequency) where autojunk=True degrades matching
    repeated = " ".join(["слово"] * 120 + ["зміна"] + ["слово"] * 120)
    modified = " ".join(["слово"] * 120 + ["правка"] + ["слово"] * 120)

    old_html, new_html = compute_word_diff_html(repeated, modified)

    assert old_html.count("<del ") == 1
    assert new_html.count("<ins ") == 1
    assert '<del class="amalgam-diff-del">зміна</del>' in old_html
    assert '<ins class="amalgam-diff-ins">правка</ins>' in new_html


def test_workspace_run_facade_methods_and_batch_submission(tmp_data_dir: Path) -> None:
    service, preset_id = _setup_workspace(tmp_data_dir)
    project = service.create_project(title="Run Facade", language_preset_id=preset_id)
    other_project = service.create_project(title="Інший проєкт", language_preset_id=preset_id)

    with get_session(service._engine) as session:
        c1 = Chapter(
            project_id=project.id,
            chapter_number=1,
            title="Глава 1",
            raw_text="Raw 1",
            content_hash="r1",
        )
        c2 = Chapter(
            project_id=project.id,
            chapter_number=2,
            title="Глава 2",
            raw_text="Raw 2",
            content_hash="r2",
        )
        c_other = Chapter(
            project_id=other_project.id,
            chapter_number=1,
            title="Чужа глава",
            raw_text="Other",
            content_hash="r3",
        )
        session.add(c1)
        session.add(c2)
        session.add(c_other)
        session.flush()
        assert c1.id is not None and c2.id is not None and c_other.id is not None
        c1_id, c2_id, c_other_id = c1.id, c2.id, c_other.id

    orch = service._orchestrator
    orch.run_chapter = MagicMock(  # type: ignore[method-assign]
        return_value=PipelineRunResult(
            chapter_id=c1_id,
            final_status=ChapterStatus.EDITED,
            paused_for_review=False,
            flags=[],
        )
    )
    orch.run_stage1 = MagicMock(  # type: ignore[method-assign]
        return_value=Stage1Output(chapter_summary="Підсумок")
    )
    orch.run_stage2 = MagicMock(  # type: ignore[method-assign]
        return_value=Stage2Output(translation="Переклад")
    )
    orch.run_stage3 = MagicMock(  # type: ignore[method-assign]
        return_value=Stage3Output(edited_text="Редактура")
    )

    res_full = service.run_chapter_pipeline(c1_id, mode="full", force_overwrite=True)
    assert res_full.final_status == ChapterStatus.EDITED
    orch.run_chapter.assert_called_once_with(c1_id, force_overwrite=True)

    res_s1 = service.run_chapter_pipeline(c1_id, mode="stage1")
    assert res_s1 == PipelineRunResult(
        chapter_id=c1_id,
        final_status=ChapterStatus.EXTRACTED,
        paused_for_review=False,
        flags=[],
    )
    res_s2 = service.run_chapter_pipeline(c1_id, mode="stage2")
    assert res_s2.final_status == ChapterStatus.TRANSLATED
    res_s3 = service.run_chapter_pipeline(c1_id, mode="stage3", force_overwrite=True)
    assert res_s3.final_status == ChapterStatus.EDITED
    orch.run_stage3.assert_called_once_with(c1_id, force_overwrite=True)

    with pytest.raises(PipelineError):
        service.run_chapters_pipeline(project.id, [c1_id, c_other_id])

    # Sequential execution stops immediately on CircuitBreakerError or SafetyRefusalError
    orch.run_chapter = MagicMock(  # type: ignore[method-assign]
        side_effect=CircuitBreakerError(
            "Tripped", reason="consecutive_failures", project_id=project.id
        )
    )
    with pytest.raises(CircuitBreakerError):
        service.run_chapters_pipeline(project.id, [c1_id, c2_id], mode="full")
    assert orch.run_chapter.call_count == 1

    orch.run_stage2 = MagicMock(  # type: ignore[method-assign]
        side_effect=[
            Stage2Output(translation="OK"),
            SafetyRefusalError("Blocked", finish_reason="safety", model_name="sonnet"),
        ]
    )
    with pytest.raises(SafetyRefusalError):
        service.run_chapters_pipeline(project.id, [c1_id, c2_id], mode="stage2")
    assert orch.run_stage2.call_count == 2

    batch_dto = BatchJobDTO(
        id=1,
        project_id=project.id,
        provider="anthropic",
        external_batch_id="batch_xyz",
        stage="stage2",
        chapter_ids=(c1_id, c2_id),
        status="submitted",
        created_at=datetime.now(UTC),
    )
    service._batch_manager.submit_batch = MagicMock(return_value=batch_dto)  # type: ignore[method-assign]
    submitted = service.submit_batch_job(
        project.id,
        provider="anthropic",
        stage="stage2",
        chapter_ids=[c1_id, c2_id],
    )
    assert submitted == batch_dto
    service._batch_manager.submit_batch.assert_called_once_with(
        project.id,
        provider="anthropic",
        stage="stage2",
        chapter_ids=[c1_id, c2_id],
    )


def test_workspace_list_available_models_delegates_to_catalog(tmp_data_dir: Path) -> None:
    settings = Settings(
        data_dir=tmp_data_dir,
        gemini_api_key=SecretStr("AIzaFacadeTest12345"),
        openai_api_key=None,
        anthropic_api_key=None,
        openrouter_api_key=None,
        nvidia_nim_api_key=None,
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "generativelanguage.googleapis.com"
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "models/gemini-2.5-flash",
                        "displayName": "Gemini 2.5 Flash",
                        "supportedGenerationMethods": ["generateContent"],
                    }
                ]
            },
        )

    catalog = ModelCatalogService(settings=settings, transport=httpx.MockTransport(_handler))
    engine = create_db_engine(settings.db_path)
    init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)
    try:
        service = WorkspaceService(engine=engine, settings=settings, model_catalog=catalog)
        result = service.list_available_models(force_refresh=True)
        assert [m.id for m in result.models] == ["gemini/gemini-2.5-flash"]
        assert result.from_cache is False
        cached = service.list_available_models()
        assert cached.from_cache is True
    finally:
        engine.dispose()


def test_workspace_chapter_stage_files_materialization_and_system_open(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, preset_id = _setup_workspace(tmp_data_dir)
    project = service.create_project(title="Stage Files Novel", language_preset_id=preset_id)

    with get_session(service._engine) as session:
        ch = Chapter(
            project_id=project.id,
            chapter_number=3,
            title="Третя глава",
            status=ChapterStatus.TRANSLATED,
            raw_text="Оригінал третьої глави.",
            draft_text="Чорновий переклад третьої глави.",
            final_text=None,
            content_hash="hash-stage-ch3",
        )
        session.add(ch)
        session.flush()
        assert ch.id is not None
        ch_id = ch.id

    summaries = service.list_chapters(project.id)
    assert len(summaries) == 1
    assert summaries[0].char_count == len("Оригінал третьої глави.")
    assert summaries[0].draft_char_count == len("Чорновий переклад третьої глави.")
    assert summaries[0].final_char_count == 0

    raw_dto = service.materialize_chapter_stage_file(ch_id, "raw")
    draft_dto = service.materialize_chapter_stage_file(ch_id, "draft")
    final_dto = service.materialize_chapter_stage_file(ch_id, "final")

    assert raw_dto.file_path is not None
    assert raw_dto.file_path.name == "chapter_0003_raw.txt"
    assert raw_dto.file_path.read_text(encoding="utf-8") == "Оригінал третьої глави."
    assert raw_dto.word_count == 3

    assert draft_dto.file_path is not None
    assert draft_dto.file_path.name == "chapter_0003_draft.txt"
    assert draft_dto.file_path.read_text(encoding="utf-8") == "Чорновий переклад третьої глави."

    assert final_dto.file_path is None
    assert final_dto.char_count == 0

    # Збереження ручної правки фіналу синхронізує фінальний .txt файл
    service.save_manual_edit(ch_id, stage=RevisionStage.FINAL, new_text="Фінальна редактура.")
    synced_final = service.materialize_chapter_stage_file(ch_id, "final")
    assert synced_final.file_path is not None
    assert synced_final.file_path.read_text(encoding="utf-8") == "Фінальна редактура."

    # Захист CWE-22 та виклик системного відкривача файлів
    with pytest.raises(PathSecurityError):
        service.open_chapter_stage_in_system_editor(tmp_data_dir / "outside.txt")

    with pytest.raises(PipelineError):
        service.open_chapter_stage_in_system_editor(
            service._settings.chapters_dir / "nonexistent.txt"
        )

    opened_paths: list[str] = []
    if hasattr(os, "startfile"):
        monkeypatch.setattr(os, "startfile", lambda p: opened_paths.append(p))
    else:
        monkeypatch.setattr(
            subprocess,
            "Popen",
            lambda args: opened_paths.append(str(args[-1])),
        )

    opened = service.open_chapter_stage_in_system_editor(draft_dto.file_path)
    assert opened == draft_dto.file_path.resolve()
    assert opened_paths == [str(draft_dto.file_path.resolve())]


def test_workspace_unresolved_alert_counts(tmp_data_dir: Path) -> None:
    service, preset_id = _setup_workspace(tmp_data_dir)
    project = service.create_project(title="Alerts", language_preset_id=preset_id)
    assert service.get_unresolved_alert_counts() == (0, 0)

    with get_session(service._engine) as session:
        session.add(
            SystemEvent(
                project_id=project.id,
                level=EventLevel.WARNING,
                category="batch",
                message="W1",
                is_resolved=False,
            )
        )
        session.add(
            SystemEvent(
                project_id=project.id,
                level=EventLevel.WARNING,
                category="batch",
                message="W2",
                is_resolved=False,
            )
        )
        session.add(
            SystemEvent(
                project_id=project.id,
                level=EventLevel.CRITICAL,
                category="circuit_breaker",
                message="C1",
                is_resolved=False,
            )
        )
        session.add(
            SystemEvent(
                project_id=project.id,
                level=EventLevel.CRITICAL,
                category="circuit_breaker",
                message="Resolved C",
                is_resolved=True,
            )
        )
        session.add(
            SystemEvent(
                project_id=project.id,
                level=EventLevel.INFO,
                category="info",
                message="Info",
                is_resolved=False,
            )
        )

    assert service.get_unresolved_alert_counts() == (2, 1)


def test_workspace_safe_restore_backup_and_export_copy(tmp_data_dir: Path) -> None:
    import sqlite3

    service, preset_id = _setup_workspace(tmp_data_dir)
    service.create_project(title="Restore Test", language_preset_id=preset_id)

    # Перевірка export_database_copy у директорію за замовчуванням і явну
    exported_default = service.export_database_copy()
    assert exported_default.file_path.is_file()
    assert exported_default.file_path.parent == tmp_data_dir / "exports"

    custom_dir = tmp_data_dir / "custom_exports"
    exported_custom = service.export_database_copy(custom_dir, filename="snapshot.db")
    assert exported_custom.file_path == custom_dir / "snapshot.db"
    assert exported_custom.file_path.is_file()

    # Створюємо реальний v1-бекап (PRAGMA user_version=1 без projects.consecutive_failures)
    legacy_info = service.create_backup(label="legacy_v1")
    legacy_name = legacy_info.filename
    legacy_path = legacy_info.file_path
    conn = sqlite3.connect(str(legacy_path))
    try:
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.execute("ALTER TABLE projects DROP COLUMN consecutive_failures;")
        conn.execute("UPDATE projects SET title = 'Legacy Novel' WHERE id = 1;")
        conn.execute("PRAGMA user_version = 1;")
        conn.commit()
    finally:
        conn.close()

    # Використовуємо легку заглушку планувальника для перевірки паузи/відновлення
    events: list[str] = []

    class _FakeScheduler:
        is_running = True
        is_paused = False
        drain_result = True

        def pause(self) -> None:
            events.append("pause")
            self.is_paused = True

        def pause_and_wait(self, timeout_seconds: float = 10.0) -> bool:
            del timeout_seconds
            self.pause()
            return self.drain_result

        def resume(self) -> None:
            events.append("resume")
            self.is_paused = False

    fake_scheduler = _FakeScheduler()
    service.attach_scheduler(fake_scheduler)  # type: ignore[arg-type]

    original_dispose = service._engine.dispose
    dispose_count = 0

    def _tracking_dispose(*args: object, **kwargs: object) -> None:
        nonlocal dispose_count
        dispose_count += 1
        events.append("dispose")
        original_dispose(*args, **kwargs)

    service._engine.dispose = _tracking_dispose  # type: ignore[method-assign]

    restored_path = service.restore_backup(legacy_name)
    assert restored_path == service._settings.db_path
    assert events[:3] == ["pause", "dispose", "resume"]
    assert dispose_count == 1
    assert fake_scheduler.is_paused is False

    # Перевіряємо, що міграція додала відсутню колонку consecutive_failures (v1 -> v2)
    from app.db.migrations import CURRENT_SCHEMA_VERSION, get_schema_version

    assert get_schema_version(service._engine) == CURRENT_SCHEMA_VERSION
    cards = service.list_project_cards()
    assert len(cards) == 1
    assert cards[0].title == "Legacy Novel"

    # Навіть якщо сам backup_service.restore_backup впаде, планувальник відновлюється
    events.clear()

    def _failing_restore(
        _name: str,
        *,
        before_restore: object = None,
        after_restore: object = None,
    ) -> Path:
        if callable(before_restore):
            before_restore()
        try:
            raise BackupError("Simulated failure")
        finally:
            if callable(after_restore):
                after_restore()

    service._backup_service.restore_backup = _failing_restore  # type: ignore[method-assign]
    with pytest.raises(BackupError, match="Simulated failure"):
        service.restore_backup(legacy_name)
    assert events == ["pause", "dispose", "resume"]
    assert fake_scheduler.is_paused is False


def test_workspace_restore_aborts_when_scheduler_does_not_drain_and_unlock_missing_project(
    tmp_data_dir: Path,
) -> None:
    service, preset_id = _setup_workspace(tmp_data_dir)
    service.create_project(title="Drain Test", language_preset_id=preset_id)
    backup = service.create_backup(label="drain_ok")

    events: list[str] = []

    class _BusyScheduler:
        is_running = True
        is_paused = False

        def pause_and_wait(self, timeout_seconds: float = 10.0) -> bool:
            del timeout_seconds
            events.append("pause_and_wait")
            self.is_paused = True
            return False

        def resume(self) -> None:
            events.append("resume")
            self.is_paused = False

    busy_scheduler = _BusyScheduler()
    service.attach_scheduler(busy_scheduler)  # type: ignore[arg-type]

    dispose_called = False
    orig_dispose = service._engine.dispose

    def _spy_dispose(*args: object, **kwargs: object) -> None:
        nonlocal dispose_called
        dispose_called = True
        orig_dispose(*args, **kwargs)

    service._engine.dispose = _spy_dispose  # type: ignore[method-assign]

    with pytest.raises(BackupError, match="фонових завдань"):
        service.restore_backup(backup.filename)
    assert events == ["pause_and_wait", "resume"]
    assert busy_scheduler.is_paused is False
    assert dispose_called is False

    # Відсутній проєкт при розблокуванні Circuit Breaker -> PipelineError
    with pytest.raises(PipelineError):
        service.unlock_circuit_breaker(999999)


def test_workspace_restore_keeps_default_engine_registered(tmp_data_dir: Path) -> None:
    from app.db import session as db_session

    db_session.reset_default_engine()
    settings = Settings(data_dir=tmp_data_dir, db_filename="unity.db")
    engine = db_session.get_engine(settings)
    try:
        init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)
        service = WorkspaceService(engine=engine, settings=settings)
        service.create_project(title="Unity Novel")
        backup = service.create_backup(label="unity")

        service.restore_backup(backup.filename)
        assert db_session.get_engine(settings) is engine
        assert service.list_project_cards()[0].title == "Unity Novel"
    finally:
        db_session.reset_default_engine()


def test_workspace_stage1_stage2_force_overwrite_and_bulk_skip_manual(
    tmp_data_dir: Path,
) -> None:
    service, preset_id = _setup_workspace(tmp_data_dir)
    project = service.create_project(title="Bulk Skip", language_preset_id=preset_id)

    with get_session(service._engine) as session:
        ch_auto = Chapter(
            project_id=project.id,
            chapter_number=1,
            title="Auto",
            raw_text="Raw 1",
            is_manually_edited=False,
            content_hash="bs1",
        )
        ch_manual = Chapter(
            project_id=project.id,
            chapter_number=2,
            title="Manual",
            raw_text="Raw 2",
            is_manually_edited=True,
            content_hash="bs2",
        )
        ch_race = Chapter(
            project_id=project.id,
            chapter_number=3,
            title="Race",
            raw_text="Raw 3",
            is_manually_edited=False,
            content_hash="bs3",
        )
        session.add(ch_auto)
        session.add(ch_manual)
        session.add(ch_race)
        session.flush()
        assert ch_auto.id is not None and ch_manual.id is not None and ch_race.id is not None
        id_auto, id_manual, id_race = ch_auto.id, ch_manual.id, ch_race.id

    orch = service._orchestrator
    orch.run_stage1 = MagicMock(  # type: ignore[method-assign]
        return_value=Stage1Output(chapter_summary="S1")
    )
    orch.run_stage2 = MagicMock(  # type: ignore[method-assign]
        return_value=Stage2Output(translation="S2")
    )

    service.run_chapter_pipeline(id_auto, mode="stage1", force_overwrite=True)
    orch.run_stage1.assert_called_once_with(id_auto, force_overwrite=True)

    service.run_chapter_pipeline(id_auto, mode="stage2", force_overwrite=True)
    orch.run_stage2.assert_called_once_with(id_auto, force_overwrite=True)

    # Масовий запуск без force_overwrite пропускає ручні глави (і pre-check, і ManualEditProtection)
    orch.run_chapter = MagicMock(  # type: ignore[method-assign]
        side_effect=[
            PipelineRunResult(
                chapter_id=id_auto,
                final_status=ChapterStatus.EDITED,
                paused_for_review=False,
                flags=[],
            ),
            ManualEditProtectionError("Concurrent manual edit"),
        ]
    )
    results = service.run_chapters_pipeline(
        project.id,
        [id_auto, id_manual, id_race],
        mode="full",
        force_overwrite=False,
    )
    assert [r.chapter_id for r in results] == [id_auto]
    assert service.last_bulk_skipped_manual_count == 2

    # З force_overwrite=True обробляються всі глави, лічильник скидається в 0
    orch.run_chapter = MagicMock(  # type: ignore[method-assign]
        return_value=PipelineRunResult(
            chapter_id=id_auto,
            final_status=ChapterStatus.EDITED,
            paused_for_review=False,
            flags=[],
        )
    )
    results_forced = service.run_chapters_pipeline(
        project.id,
        [id_auto, id_manual],
        mode="full",
        force_overwrite=True,
    )
    assert len(results_forced) == 2
    assert service.last_bulk_skipped_manual_count == 0


def test_workspace_shared_gateway_and_realtime_critical_callback(tmp_data_dir: Path) -> None:
    from app.services.supervisor import SystemEventDTO

    received: list[SystemEventDTO] = []
    settings = Settings(data_dir=tmp_data_dir)
    engine = create_db_engine(settings.db_path)
    init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)

    try:
        service = WorkspaceService(
            engine=engine,
            settings=settings,
            on_critical_alert=received.append,
        )
        # Перевірка спільного LLMGateway у BatchManager
        assert service._batch_manager._llm_gateway is service._gateway

        # Імітація Realtime CRITICAL-події зі шлюзу та з оркестратора
        event_gw = SystemEvent(
            id=101,
            project_id=None,
            level=EventLevel.CRITICAL,
            category="safety_refusal",
            message="Gateway refusal",
            is_resolved=False,
        )
        event_orch = SystemEvent(
            id=102,
            project_id=None,
            level=EventLevel.CRITICAL,
            category="anchor_integrity",
            message="Orchestrator critical",
            is_resolved=False,
        )
        assert service._gateway._on_critical_event is not None
        assert service._orchestrator._on_critical_event is not None
        service._gateway._on_critical_event(event_gw)
        service._orchestrator._on_critical_event(event_orch)

        assert [e.message for e in received] == [
            "Gateway refusal",
            "Orchestrator critical",
        ]

        # Заміна колбека через публічний метод
        replacement: list[SystemEventDTO] = []
        service.set_critical_alert_callback(replacement.append)
        service._gateway._on_critical_event(event_gw)
        assert len(received) == 2
        assert len(replacement) == 1
    finally:
        engine.dispose()


def test_workspace_html_split_paragraphs_parity_with_crlf_and_whitespace() -> None:
    from app.services.pipeline_chunking import _split_paragraphs
    from app.services.workspace_html import _split_non_empty_paragraphs

    sample = "Абзац 1.\r\n   \r\nАбзац 2.\n\t\n\n  Абзац 3.  \r\n\r\nАбзац 4."
    assert _split_non_empty_paragraphs(sample) == _split_paragraphs(sample)

    rows = build_aligned_paragraphs(sample, "D1\r\n \r\nD2\n\t\nD3\n\nD4", "F1\r\n\r\nF2")
    assert len(rows) == 4
    assert rows[0].raw_text == "Абзац 1."
    assert rows[1].raw_text == "Абзац 2."
    assert rows[1].draft_text == "D2"
    assert rows[2].raw_text == "Абзац 3."
    assert rows[3].raw_text == "Абзац 4."

