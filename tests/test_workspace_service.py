"""Модульні тести фасаду WorkspaceService, XSS-рендеру, diff та дизайн-системи."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from pydantic import SecretStr

from app.core.config import Settings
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
from app.services.pipeline import FlagItem, FootnoteItem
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
    )
    project = service.create_project(title="Usage Test", language_preset_id=preset_id)

    statuses = service.get_api_key_statuses()
    status_map = {s.env_var: s for s in statuses}
    assert status_map["GEMINI_API_KEY"].is_configured is True
    assert status_map["ANTHROPIC_API_KEY"].is_configured is False
    assert status_map["OPENAI_API_KEY"].is_configured is False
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
