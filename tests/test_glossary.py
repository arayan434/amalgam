"""Тести сервісів глосарію, двошарової хронології та мовних профілів."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import ahocorasick
import pytest
from sqlalchemy import Engine

from app.core.exceptions import GlossaryError, PresetNotFoundError
from app.db.models import Chapter, ChapterStatus, GlossaryStatus, GlossaryTerm, Project
from app.db.session import create_db_engine, get_session, init_db
from app.services.glossary import (
    ChronologyService,
    ExtractedTermInput,
    GlossaryService,
    PresetService,
    parse_aliases_json,
)

PRESETS_DIR: Path = Path(__file__).resolve().parents[1] / "presets"


@pytest.fixture()
def seeded_engine(tmp_data_dir: Path) -> Iterator[Engine]:
    """Створює ізольовану SQLite БД із завантаженими стартовими YAML-пресетами."""
    engine = create_db_engine(tmp_data_dir / "glossary_test.db")
    init_db(engine, presets_dir=PRESETS_DIR)
    try:
        yield engine
    finally:
        engine.dispose()


def _create_project(engine: Engine, title: str = "Test Novel") -> int:
    with get_session(engine) as session:
        project = Project(title=title)
        session.add(project)
        session.flush()
        assert project.id is not None
        return project.id


def test_parse_aliases_json_handles_valid_and_invalid_inputs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert parse_aliases_json('["  Оповідач  ", "", "Король демонів", "   "]') == [
        "Оповідач",
        "Король демонів",
    ]

    with caplog.at_level(logging.WARNING):
        assert parse_aliases_json("{not-json") == []
        assert parse_aliases_json('{"a": 1}') == []
    assert len(caplog.records) >= 2


def test_filter_for_text_empty_glossary_and_empty_text_skip_make_automaton(
    seeded_engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id = _create_project(seeded_engine)
    service = GlossaryService(engine=seeded_engine)

    class _NoMakeAutomaton:
        def add_word(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("add_word() не повинен викликатися на порожніх даних")

        def make_automaton(self) -> None:
            raise AssertionError("make_automaton() не повинен викликатися на порожніх даних")

    monkeypatch.setattr(ahocorasick, "Automaton", _NoMakeAutomaton)

    assert service.filter_for_text(project_id, "Будь-який текст глави") == []

    service.upsert_extracted_terms(
        project_id,
        1,
        [ExtractedTermInput(original_term="김독자", translated_term="Кім Докча")],
    )
    assert service.filter_for_text(project_id, "") == []


def test_filter_for_text_matches_canonical_aliases_shared_and_confirmed(
    seeded_engine: Engine,
) -> None:
    project_id = _create_project(seeded_engine)
    service = GlossaryService(engine=seeded_engine)

    terms = service.upsert_extracted_terms(
        project_id,
        1,
        [
            ExtractedTermInput(
                original_term="김독자",
                translated_term="Кім Докча",
                aliases=("Докча", "Бос"),
                category="character",
                gender_or_notes="чол.",
            ),
            ExtractedTermInput(
                original_term="유중혁",
                translated_term="Ю Джунхьок",
                aliases=("Регресор", "Бос"),
                category="character",
            ),
        ],
    )
    assert len(terms) == 2
    assert terms[0].id is not None
    service.confirm_term(terms[0].id)

    matched_shared = service.filter_for_text(project_id, "Увійшов бос групи.")
    assert [t.original_term for t in matched_shared] == ["김독자", "유중혁"]

    matched_canonical = service.filter_for_text(project_id, "З'явився 김독자.")
    assert [t.original_term for t in matched_canonical] == ["김독자"]

    matched_confirmed = service.filter_for_text(
        project_id,
        "Регресор і Докча билися поруч.",
        only_confirmed=True,
    )
    assert [t.original_term for t in matched_confirmed] == ["김독자"]

    prompt_block = service.format_glossary_prompt_block(matched_shared)
    assert prompt_block.startswith("<glossary>")
    assert prompt_block.endswith("</glossary>")
    assert "김독자" in prompt_block
    assert "Кім Докча" in prompt_block
    assert "Докча" in prompt_block
    assert "character" in prompt_block
    assert "чол." in prompt_block
    assert service.format_glossary_prompt_block([]) == ""


def test_upsert_extracted_terms_dedup_merge_and_confirmed_protection(
    seeded_engine: Engine,
) -> None:
    project_id = _create_project(seeded_engine)
    service = GlossaryService(engine=seeded_engine)

    with get_session(seeded_engine) as session:
        confirmed = GlossaryTerm(
            project_id=project_id,
            original_term="김독자",
            translated_term="Кім Докча",
            aliases_json='["Докча"]',
            category="",
            gender_or_notes="",
            first_chapter_num=1,
            status=GlossaryStatus.CONFIRMED,
        )
        pending = GlossaryTerm(
            project_id=project_id,
            original_term="스타 스트림",
            translated_term="Зоряний потік",
            aliases_json='["Потік"]',
            category="system",
            gender_or_notes="термін системи",
            first_chapter_num=1,
            status=GlossaryStatus.PENDING_REVIEW,
        )
        session.add(confirmed)
        session.add(pending)

    result = service.upsert_extracted_terms(
        project_id,
        4,
        [
            ExtractedTermInput(original_term="   ", translated_term="Пустий"),
            ExtractedTermInput(
                original_term="  김독자  ",
                translated_term="Кім Читач",
                aliases=("докча", "Король демонів", "КОРОЛЬ ДЕМОНІВ"),
                category="character",
                gender_or_notes="чол.",
            ),
            ExtractedTermInput(
                original_term="스타 스트림",
                translated_term="Зоряний Стрім",
                aliases=("Стрім",),
                category="other",
                gender_or_notes="інша нотатка",
            ),
            ExtractedTermInput(
                original_term="비형",
                translated_term="Біхьон",
                aliases=("Токкебі",),
                category="character",
            ),
            ExtractedTermInput(
                original_term="비형",
                translated_term="Біхьон-дубль",
                aliases=("токкебі", "Стрімер"),
                category="character",
            ),
        ],
    )

    by_orig = {t.original_term: t for t in result}
    assert set(by_orig.keys()) == {"김독자", "스타 스트림", "비형"}

    # CONFIRMED переклад ніколи не перезаписується, порожні category/notes дозаповнюються
    assert by_orig["김독자"].translated_term == "Кім Докча"
    assert by_orig["김독자"].status == GlossaryStatus.CONFIRMED
    assert parse_aliases_json(by_orig["김독자"].aliases_json) == ["Докча", "Король демонів"]
    assert by_orig["김독자"].category == "character"
    assert by_orig["김독자"].gender_or_notes == "чол."

    # Існуючі category/gender_or_notes не перезаписуються
    assert by_orig["스타 스트림"].translated_term == "Зоряний Стрім"
    assert by_orig["스타 스트림"].category == "system"
    assert by_orig["스타 스트림"].gender_or_notes == "термін системи"
    assert parse_aliases_json(by_orig["스타 스트림"].aliases_json) == ["Потік", "Стрім"]

    # Новий термін отримує PENDING_REVIEW та first_chapter_num=4
    assert by_orig["비형"].status == GlossaryStatus.PENDING_REVIEW
    assert by_orig["비형"].first_chapter_num == 4
    assert by_orig["비형"].translated_term == "Біхьон"
    assert parse_aliases_json(by_orig["비형"].aliases_json) == ["Токкебі", "Стрімер"]


def test_confirm_update_and_find_affected_chapters(seeded_engine: Engine) -> None:
    project_id = _create_project(seeded_engine)
    service = GlossaryService(engine=seeded_engine)

    with pytest.raises(GlossaryError):
        service.confirm_term(999_999)
    with pytest.raises(GlossaryError):
        service.update_term(999_999, category="location")

    created = service.upsert_extracted_terms(
        project_id,
        1,
        [ExtractedTermInput(original_term="유상아", translated_term="Ю Сан А")],
    )[0]
    assert created.id is not None

    updated = service.update_term(
        created.id,
        translated_term="Ю Сана",
        aliases=("Сана", "сана"),
        category="character",
        gender_or_notes="жін.",
        status=GlossaryStatus.CONFIRMED,
    )
    assert updated.translated_term == "Ю Сана"
    assert updated.status == GlossaryStatus.CONFIRMED
    assert parse_aliases_json(updated.aliases_json) == ["Сана"]

    with get_session(seeded_engine) as session:
        session.add_all(
            [
                Chapter(
                    project_id=project_id,
                    chapter_number=1,
                    title="Ch 1",
                    raw_text="유상아 тут",
                    draft_text=None,
                    final_text=None,
                    content_hash="h1",
                ),
                Chapter(
                    project_id=project_id,
                    chapter_number=2,
                    title="Ch 2",
                    raw_text="text",
                    draft_text="Ю Сан А відповіла",
                    final_text=None,
                    content_hash="h2",
                ),
                Chapter(
                    project_id=project_id,
                    chapter_number=3,
                    title="Ch 3",
                    raw_text="text",
                    draft_text="хтось інший",
                    final_text="Сана посміхнулася",
                    content_hash="h3",
                ),
                Chapter(
                    project_id=project_id,
                    chapter_number=4,
                    title="Ch 4",
                    raw_text="інший текст",
                    draft_text="інший чорновик",
                    final_text="інший фінал",
                    content_hash="h4",
                ),
            ]
        )

    affected = service.find_affected_chapters(
        project_id,
        created.id,
        previous_translation="Ю Сан А",
    )
    assert [ch.chapter_number for ch in affected] == [2, 3]


def test_export_and_import_json_roundtrip_and_validation(seeded_engine: Engine) -> None:
    src_project = _create_project(seeded_engine, "Source")
    dst_project = _create_project(seeded_engine, "Target")
    service = GlossaryService(engine=seeded_engine)

    terms = service.upsert_extracted_terms(
        src_project,
        2,
        [
            ExtractedTermInput(
                original_term="정희원",
                translated_term="Чон Хівон",
                aliases=("Суддя",),
                category="character",
                gender_or_notes="жін.",
            )
        ],
    )
    assert terms[0].id is not None
    service.confirm_term(terms[0].id)

    exported = service.export_json(src_project)
    parsed = json.loads(exported)
    assert isinstance(parsed, list)
    assert parsed[0]["original_term"] == "정희원"
    assert parsed[0]["status"] == "confirmed"

    imported_count = service.import_json(dst_project, exported)
    assert imported_count == 1
    dst_terms = service.filter_for_text(dst_project, "З'явилася 정희원", only_confirmed=True)
    assert len(dst_terms) == 1
    assert dst_terms[0].translated_term == "Чон Хівон"

    for bad_payload in (
        "{bad json",
        '{"original_term": "a"}',
        '["not-a-dict"]',
        '[{"translated_term": "без оригіналу"}]',
        '[{"original_term": "без перекладу", "translated_term": "   "}]',
    ):
        with pytest.raises(GlossaryError):
            service.import_json(dst_project, bad_payload)


def test_chronology_service_two_tier_sliding_window(seeded_engine: Engine) -> None:
    project_id = _create_project(seeded_engine)
    chrono = ChronologyService(engine=seeded_engine)

    with pytest.raises(GlossaryError):
        chrono.save_arc_summary(project_id, start_chapter=0, end_chapter=5, summary_text="x")
    with pytest.raises(GlossaryError):
        chrono.save_arc_summary(project_id, start_chapter=10, end_chapter=5, summary_text="x")
    with pytest.raises(GlossaryError):
        chrono.save_arc_summary(project_id, start_chapter=1, end_chapter=5, summary_text="   ")

    arc1 = chrono.save_arc_summary(
        project_id,
        start_chapter=1,
        end_chapter=10,
        summary_text="Перший сценарій у метро.",
    )
    arc2 = chrono.save_arc_summary(
        project_id,
        start_chapter=11,
        end_chapter=20,
        summary_text="Битва на станції Чунмуро.",
    )
    assert arc1.id is not None and arc2.id is not None

    arcs_before_15 = chrono.get_arc_summaries(project_id, before_chapter=15)
    assert [a.start_chapter for a in arcs_before_15] == [1]

    all_arcs = chrono.get_arc_summaries(project_id)
    assert [a.start_chapter for a in all_arcs] == [1, 11]
    arcs_block = chrono.format_arc_summaries_block(all_arcs)
    assert arcs_block.startswith("<arc_summaries>")
    assert "Перший сценарій" in arcs_block
    assert chrono.format_arc_summaries_block([]) == ""

    with get_session(seeded_engine) as session:
        chapters = [
            Chapter(
                project_id=project_id,
                chapter_number=i,
                title=f"Глава {i}",
                status=ChapterStatus.EDITED,
                raw_text=f"raw {i}",
                chapter_summary=f"Подія глави {i}.",
                content_hash=f"hash_{i}",
            )
            for i in range(1, 21)
        ]
        chapters.append(
            Chapter(
                project_id=project_id,
                chapter_number=21,
                title="Без саммарі",
                raw_text="raw 21",
                chapter_summary=None,
                content_hash="hash_21",
            )
        )
        session.add_all(chapters)

    recent = chrono.get_recent_chapter_summaries(project_id, before_chapter=21, window_size=15)
    assert [ch.chapter_number for ch in recent] == list(range(6, 21))

    recent_block = chrono.format_recent_chronology_block(recent)
    assert recent_block.startswith("<recent_chronology>")
    assert recent_block.endswith("</recent_chronology>")
    assert "[Глава 6 (Глава 6)] Подія глави 6." in recent_block
    assert "[Глава 5" not in recent_block
    assert chrono.format_recent_chronology_block([]) == ""


def test_preset_service_seeding_custom_and_static_prefix(seeded_engine: Engine) -> None:
    service = PresetService(engine=seeded_engine)

    presets = service.list_presets()
    codes = [p.code for p in presets]
    assert codes == sorted(codes)
    assert {"kr_ua", "jp_ua", "en_ua"}.issubset(set(codes))

    kr = service.get_preset_by_code("kr_ua")
    assert kr.id is not None
    assert service.get_preset(kr.id).code == "kr_ua"

    with pytest.raises(PresetNotFoundError):
        service.get_preset(999_999)
    with pytest.raises(PresetNotFoundError):
        service.get_preset_by_code("unknown_code")

    custom = service.save_custom_preset(
        code="zh_ua",
        name="Китайська → Українська",
        source_lang="zh",
        target_lang="uk",
        stage1_prompt="Етап 1 промпт",
        stage2_prompt="Етап 2 промпт",
        stage3_prompt="Етап 3 промпт",
        transliteration_rules="Система Палладія / українська адаптація.",
    )
    assert custom.is_custom is True
    assert service.get_preset_by_code("zh_ua").name == "Китайська → Українська"

    arc_block = "<arc_summaries>\n[Глави 1–10] Початок.\n</arc_summaries>"
    p1 = service.build_static_system_prefix(custom, stage="stage1", arc_summaries_block=arc_block)
    p2 = service.build_static_system_prefix(custom, stage="stage2", arc_summaries_block=arc_block)
    p3 = service.build_static_system_prefix(custom, stage="stage3", arc_summaries_block=arc_block)

    assert p1 == service.build_static_system_prefix(
        custom, stage="stage1", arc_summaries_block=arc_block
    )
    assert "Етап 1 промпт" in p1 and "JSON" in p1
    assert "Етап 2 промпт" in p2 and "<translation>" in p2 and "[[IMG:xxx]]" in p2
    assert "Етап 3 промпт" in p3 and "<edited_text>" in p3 and "<summary_update>" in p3

    for prefix in (p1, p2, p3):
        assert "<transliteration_rules>" in prefix
        assert "<arc_summaries>" in prefix
        assert "<glossary>" not in prefix
        assert "<recent_chronology>" not in prefix


def test_stage_format_contracts_and_yaml_presets_match_strict_schemas(
    seeded_engine: Engine,
) -> None:
    service = PresetService(engine=seeded_engine)

    for code in ("kr_ua", "jp_ua", "en_ua"):
        preset = service.get_preset_by_code(code)
        p1 = service.build_static_system_prefix(preset, stage="stage1")
        p2 = service.build_static_system_prefix(preset, stage="stage2")
        p3 = service.build_static_system_prefix(preset, stage="stage3")

        # Stage 1 має збігатися з LLMStage1Output/FlagItem (без severity/description/info)
        assert '"paragraph_index"' in p1
        assert '"quote"' in p1
        assert '"level": "warning|critical"' in p1
        assert '"explanation"' in p1
        assert "severity" not in p1
        assert "description" not in p1
        assert '"info|' not in p1 and "|info" not in p1

        # Stage 2/3 мають містити явний формат <flag>, <footnote> та правило <previous_context>
        assert "<flag paragraph_index=" in p2
        assert "<previous_context>" in p2
        assert "<flag paragraph_index=" in p3
        assert '<footnote marker="[1]">' in p3
        assert "<previous_context>" in p3


def test_latin_cyrillic_word_boundary_vs_korean_stem_matching(seeded_engine: Engine) -> None:
    project_id = _create_project(seeded_engine)
    service = GlossaryService(engine=seeded_engine)

    created = service.upsert_extracted_terms(
        project_id,
        1,
        [
            ExtractedTermInput(
                original_term="Art",
                translated_term="Мистецтво",
                aliases=("Бос",),
                category="skill",
            ),
            ExtractedTermInput(
                original_term="김독자",
                translated_term="Кім Докча",
                category="character",
            ),
        ],
    )
    art_term = next(t for t in created if t.original_term == "Art")
    assert art_term.id is not None

    # Латинське "Art" не повинно спрацьовувати всередині "start" / "article" / "босоніж"
    assert service.filter_for_text(project_id, "They will start reading an article босоніж.") == []
    # Окреме слово "Art" або "Бос" із пунктуацією має спрацювати
    assert [t.original_term for t in service.filter_for_text(project_id, "The Art of Sword!")] == [
        "Art"
    ]
    assert [t.original_term for t in service.filter_for_text(project_id, "Увійшов Бос.")] == ["Art"]

    # Корейська основа з аглютинативними суфіксами (김독자가 / 김독자는) має знаходитися
    matched_ko = service.filter_for_text(project_id, "김독자가 조용히 말했다.")
    assert [t.original_term for t in matched_ko] == ["김독자"]

    # find_affected_chapters також дотримується меж слів для латиниці/кирилиці
    with get_session(seeded_engine) as session:
        session.add_all(
            [
                Chapter(
                    project_id=project_id,
                    chapter_number=1,
                    title="Ch 1",
                    raw_text="Start of the journey",
                    draft_text="Початок подорожі босоніж",
                    content_hash="wb_h1",
                ),
                Chapter(
                    project_id=project_id,
                    chapter_number=2,
                    title="Ch 2",
                    raw_text="Start and then Art.",
                    draft_text="Спочатку старт, а потім Мистецтво.",
                    content_hash="wb_h2",
                ),
            ]
        )

    affected = service.find_affected_chapters(project_id, art_term.id)
    assert [ch.chapter_number for ch in affected] == [2]


def test_upsert_skips_empty_translation_and_upgrades_other_category(seeded_engine: Engine) -> None:
    project_id = _create_project(seeded_engine)
    service = GlossaryService(engine=seeded_engine)

    initial = service.upsert_extracted_terms(
        project_id,
        1,
        [
            ExtractedTermInput(original_term="EmptyTrans", translated_term="   "),
            ExtractedTermInput(
                original_term="Excalibur",
                translated_term="Екскалібур",
                category="other",
            ),
        ],
    )
    assert [t.original_term for t in initial] == ["Excalibur"]
    assert initial[0].category == "other"

    updated = service.upsert_extracted_terms(
        project_id,
        2,
        [
            ExtractedTermInput(
                original_term="Excalibur",
                translated_term="Екскалібур",
                category="item",
            ),
            ExtractedTermInput(original_term="AnotherEmpty", translated_term=""),
        ],
    )
    assert len(updated) == 1
    assert updated[0].original_term == "Excalibur"
    assert updated[0].category == "item"


def test_chronology_rejects_overlapping_arcs_and_skips_whitespace_summaries(
    seeded_engine: Engine,
) -> None:
    project_id = _create_project(seeded_engine)
    other_project_id = _create_project(seeded_engine, "Other Novel")
    chrono = ChronologyService(engine=seeded_engine)

    chrono.save_arc_summary(
        project_id,
        start_chapter=1,
        end_chapter=10,
        summary_text="Перша арка.",
    )

    for start_ch, end_ch in ((1, 10), (10, 15), (5, 8), (1, 20)):
        with pytest.raises(GlossaryError):
            chrono.save_arc_summary(
                project_id,
                start_chapter=start_ch,
                end_chapter=end_ch,
                summary_text="Перетин.",
            )

    # Інший проєкт і суміжна арка [11, 20] дозволені
    chrono.save_arc_summary(
        project_id,
        start_chapter=11,
        end_chapter=20,
        summary_text="Друга арка.",
    )
    chrono.save_arc_summary(
        other_project_id,
        start_chapter=1,
        end_chapter=10,
        summary_text="Арка іншого проєкту.",
    )

    with get_session(seeded_engine) as session:
        session.add_all(
            [
                Chapter(
                    project_id=project_id,
                    chapter_number=1,
                    title="Ch 1",
                    raw_text="raw 1",
                    chapter_summary="Валідне саммарі 1.",
                    content_hash="ws_1",
                ),
                Chapter(
                    project_id=project_id,
                    chapter_number=2,
                    title="Ch 2",
                    raw_text="raw 2",
                    chapter_summary="   \n\t  ",
                    content_hash="ws_2",
                ),
                Chapter(
                    project_id=project_id,
                    chapter_number=3,
                    title="Ch 3",
                    raw_text="raw 3",
                    chapter_summary="Валідне саммарі 3.",
                    content_hash="ws_3",
                ),
            ]
        )

    recent = chrono.get_recent_chapter_summaries(project_id, before_chapter=4, window_size=10)
    assert [ch.chapter_number for ch in recent] == [1, 3]


def test_cjk_and_latin_mixed_word_boundaries(seeded_engine: Engine) -> None:
    project_id = _create_project(seeded_engine)
    service = GlossaryService(engine=seeded_engine)

    service.upsert_extracted_terms(
        project_id,
        1,
        [
            ExtractedTermInput(original_term="HP", translated_term="ОЗ"),
            ExtractedTermInput(original_term="S", translated_term="S-ранг"),
            ExtractedTermInput(original_term="MP", translated_term="ОМ"),
            ExtractedTermInput(original_term="NPC", translated_term="НІП"),
            ExtractedTermInput(original_term="Alice", translated_term="Аліса"),
            ExtractedTermInput(original_term="[System]", translated_term="[Система]"),
            ExtractedTermInput(original_term="cat", translated_term="кіт"),
        ],
    )

    assert [t.original_term for t in service.filter_for_text(project_id, "HP회복")] == ["HP"]
    assert [t.original_term for t in service.filter_for_text(project_id, "S급")] == ["S"]
    assert [t.original_term for t in service.filter_for_text(project_id, "MPを消費")] == ["MP"]
    assert [t.original_term for t in service.filter_for_text(project_id, "NPC가")] == ["NPC"]
    assert [t.original_term for t in service.filter_for_text(project_id, "Aliceさん")] == ["Alice"]
    assert [t.original_term for t in service.filter_for_text(project_id, "[System] alert")] == [
        "[System]"
    ]

    # Підрядок усередині латинського слова все ще не повинен спрацьовувати
    assert service.filter_for_text(project_id, "scatter the category") == []
    assert service.filter_for_text(project_id, "SS급") == []
