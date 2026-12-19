"""Сервіси знань, двошарової хронології та мовних профілів Amalgam."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import ahocorasick
from sqlalchemy import Engine, func
from sqlmodel import Session, col, or_, select

from app.core.config import Settings, get_settings
from app.core.exceptions import GlossaryError, PresetNotFoundError
from app.db.models import (
    ArcSummary,
    Chapter,
    GlossaryStatus,
    GlossaryTerm,
    LanguagePreset,
)
from app.db.session import get_engine, get_session

logger = logging.getLogger(__name__)

_STAGE_FORMAT_CONTRACTS: dict[Literal["stage1", "stage2", "stage3"], str] = {
    "stage1": (
        "<output_contract>\n"
        "Поверни ВИКЛЮЧНО валідний JSON (без markdown-обгорток), що відповідає схемі:\n"
        '{"terms": [{"original_term": "...", "translated_term": "...", '
        '"aliases": ["..."], "category": "character|location|skill|item|other", '
        '"gender_or_notes": "..."}], '
        '"chapter_summary": "Короткий подієвий підсумок глави (2–3 речення).", '
        '"flags": [{"paragraph_index": 0, "quote": "...", '
        '"level": "warning|critical", "explanation": "..."}]}\n'
        "Поле paragraph_index — 0-базовий індекс абзацу в <source_text>; "
        "якщо зауважень немає, поверни порожній масив [].\n"
        "</output_contract>"
    ),
    "stage2": (
        "<output_contract>\n"
        "Поверни відповідь строго в XML-тегах:\n"
        "<translation>\n...\n</translation>\n"
        "<flags>\n"
        '<flag paragraph_index="0" level="warning|critical" quote="..." explanation="..."/>\n'
        "</flags>\n"
        "Атрибут paragraph_index — 0-базовий індекс абзацу в поточному тексті; "
        "якщо зауважень немає, залиш <flags></flags> порожнім.\n"
        "КОНТЕКСТ ПЕРЕКРИТТЯ: блок <previous_context> (якщо присутній) призначений ВИКЛЮЧНО "
        "для читання та узгодження стилю — НІКОЛИ не перекладай і не повторюй його у "
        "<translation>.\n"
        "ІНВАРІАНТИ ЦІЛІСНОСТІ: збережи 100% усіх якорів [[IMG:xxx]] без змін і дублювань, "
        "системних вікон у квадратних дужках [...], роздільників сцен *** та курсиву *...*.\n"
        "</output_contract>"
    ),
    "stage3": (
        "<output_contract>\n"
        "Поверни відповідь строго в XML-тегах:\n"
        "<edited_text>\n...\n</edited_text>\n"
        "<footnotes>\n"
        '<footnote marker="[1]">Текст примітки</footnote>\n'
        "</footnotes>\n"
        "<summary_update>\n"
        "Короткий оновлений підсумок глави (2–3 речення) або залиш порожнім.\n"
        "</summary_update>\n"
        "<flags>\n"
        '<flag paragraph_index="0" level="warning|critical" quote="..." explanation="..."/>\n'
        "</flags>\n"
        "Якщо приміток або зауважень немає, залиш <footnotes></footnotes> та/або "
        "<flags></flags> порожніми. Атрибут paragraph_index — 0-базовий індекс абзацу "
        "в поточному тексті.\n"
        "КОНТЕКСТ ПЕРЕКРИТТЯ: блок <previous_context> (якщо присутній) призначений ВИКЛЮЧНО "
        "для читання та узгодження стилю — НІКОЛИ не повторюй його в <edited_text>.\n"
        "ІНВАРІАНТИ ЦІЛІСНОСТІ: збережи 100% усіх якорів [[IMG:xxx]] без змін і дублювань, "
        "системних вікон [...], роздільників сцен *** та курсиву *...*.\n"
        "</output_contract>"
    ),
}


@dataclass(frozen=True, slots=True)
class ExtractedTermInput:
    """Вхідна структура терміна, витягнутого на Етапі 1 (NER)."""

    original_term: str
    translated_term: str
    aliases: tuple[str, ...] = ()
    category: str = "other"
    gender_or_notes: str = ""


@dataclass(frozen=True, slots=True)
class _ParsedImportEntry:
    """Валідований запис для пакетного імпорту глосарію з JSON."""

    original_term: str
    translated_term: str
    aliases: tuple[str, ...]
    category: str
    gender_or_notes: str
    first_chapter_num: int
    status: GlossaryStatus | None


def parse_aliases_json(aliases_json: str) -> list[str]:
    """Безпечно розбирає JSON-масив псевдонімів у список непорожніх рядків."""
    try:
        parsed: Any = json.loads(aliases_json)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning("Некоректний JSON псевдонімів у глосарії: %s", exc)
        return []

    if not isinstance(parsed, list):
        logger.warning("Очікувався JSON-список псевдонімів, отримано %s.", type(parsed).__name__)
        return []

    result: list[str] = []
    for item in parsed:
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned:
                result.append(cleaned)
    return result


def _merge_aliases(existing: Sequence[str], incoming: Sequence[str]) -> list[str]:
    """Об'єднує списки псевдонімів зі збереженням порядку та регістронезалежною дедуплікацією."""
    merged: list[str] = []
    seen_lower: set[str] = set()
    for raw in (*existing, *incoming):
        cleaned = raw.strip()
        if not cleaned:
            continue
        lowered = cleaned.lower()
        if lowered not in seen_lower:
            seen_lower.add(lowered)
            merged.append(cleaned)
    return merged


def _is_cjk_or_hangul(ch: str) -> bool:
    """Повертає True для ієрогліфів CJK, хірагани, катакани та хангиля."""
    code = ord(ch)
    return (
        0x1100 <= code <= 0x11FF
        or 0x3040 <= code <= 0x30FF
        or 0x3130 <= code <= 0x318F
        or 0x31F0 <= code <= 0x31FF
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xA960 <= code <= 0xA97F
        or 0xAC00 <= code <= 0xD7AF
        or 0xD7B0 <= code <= 0xD7FF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF65 <= code <= 0xFF9F
        or 0x20000 <= code <= 0x2FA1F
    )


def _is_non_cjk_word_char(ch: str) -> bool:
    """Повертає True для алфавітно-цифрового символу, що не належить до CJK/Hangul."""
    return ch.isalnum() and not _is_cjk_or_hangul(ch)


def _requires_word_boundary(needle: str) -> bool:
    """Повертає True, якщо ліва або права межа ключа є не-CJK словесним символом."""
    if not needle:
        return False
    return _is_non_cjk_word_char(needle[0]) or _is_non_cjk_word_char(needle[-1])


def _has_word_boundary(
    text: str,
    start_idx: int,
    end_idx: int,
    *,
    check_left: bool = True,
    check_right: bool = True,
) -> bool:
    """Перевіряє, що не-CJK символи навколо [start_idx..end_idx] не зливаються в інше слово."""
    if check_left and start_idx > 0 and _is_non_cjk_word_char(text[start_idx - 1]):
        return False
    next_idx = end_idx + 1
    return not (
        check_right
        and next_idx < len(text)
        and _is_non_cjk_word_char(text[next_idx])
    )


def _build_needle_automaton(needle_map: dict[str, set[int]]) -> ahocorasick.Automaton:
    """Будує та компілює автомат Ахо — Корасік із метаданими перевірки меж слів."""
    automaton = ahocorasick.Automaton()
    for needle, term_ids in needle_map.items():
        check_left = bool(needle) and _is_non_cjk_word_char(needle[0])
        check_right = bool(needle) and _is_non_cjk_word_char(needle[-1])
        automaton.add_word(needle, (len(needle), check_left, check_right, term_ids))
    automaton.make_automaton()
    return automaton


def _iter_matched_term_ids(
    automaton: ahocorasick.Automaton,
    text: str,
) -> Iterator[set[int]]:
    """Ітерує множини term_id з урахуванням не-CJK меж слів."""
    lowered = text.lower()
    for end_idx, (needle_len, check_left, check_right, term_ids) in automaton.iter(lowered):
        if check_left or check_right:
            start_idx = end_idx - needle_len + 1
            if not _has_word_boundary(
                lowered,
                start_idx,
                end_idx,
                check_left=check_left,
                check_right=check_right,
            ):
                continue
        yield term_ids


def _collect_term_needles(
    term: GlossaryTerm,
    *,
    include_translation: bool = False,
    extra: str | None = None,
) -> list[str]:
    """Збирає нормалізовані нижньорегістрові пошукові ключі для терміна."""
    candidates: list[str] = [term.original_term, *parse_aliases_json(term.aliases_json)]
    if include_translation:
        candidates.append(term.translated_term)
    if extra is not None:
        candidates.append(extra)

    needles: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        normalized = raw.strip().lower()
        if normalized and normalized not in seen:
            seen.add(normalized)
            needles.append(normalized)
    return needles


def _deduplicate_extracted_inputs(terms: Sequence[ExtractedTermInput]) -> list[ExtractedTermInput]:
    """Дедуплікує вхідні терміни за original_term та відкидає записи без оригіналу/перекладу."""
    ordered: dict[str, ExtractedTermInput] = {}
    for item in terms:
        original = item.original_term.strip()
        translated = item.translated_term.strip()
        if not original or not translated:
            continue
        category = item.category.strip() or "other"
        notes = item.gender_or_notes.strip()
        aliases = tuple(_merge_aliases((), item.aliases))

        if original not in ordered:
            ordered[original] = ExtractedTermInput(
                original_term=original,
                translated_term=translated,
                aliases=aliases,
                category=category,
                gender_or_notes=notes,
            )
            continue

        prev = ordered[original]
        ordered[original] = ExtractedTermInput(
            original_term=original,
            translated_term=prev.translated_term or translated,
            aliases=tuple(_merge_aliases(prev.aliases, aliases)),
            category=prev.category if prev.category != "other" else category,
            gender_or_notes=prev.gender_or_notes or notes,
        )
    return list(ordered.values())


def _parse_import_entry(raw_item: Any, index: int) -> _ParsedImportEntry:
    """Валідує та перетворює один словниковий запис імпорту JSON."""
    if not isinstance(raw_item, dict):
        raise GlossaryError(f"Запис #{index} у JSON має бути об'єктом.")

    raw_orig = raw_item.get("original_term")
    raw_trans = raw_item.get("translated_term")
    if not isinstance(raw_orig, str) or not raw_orig.strip():
        raise GlossaryError(f"Запис #{index}: відсутнє непорожнє поле 'original_term'.")
    if not isinstance(raw_trans, str) or not raw_trans.strip():
        raise GlossaryError(f"Запис #{index}: відсутнє непорожнє поле 'translated_term'.")

    raw_aliases = raw_item.get("aliases", [])
    if raw_aliases is None:
        raw_aliases = []
    if not isinstance(raw_aliases, list) or not all(isinstance(a, str) for a in raw_aliases):
        raise GlossaryError(f"Запис #{index}: поле 'aliases' має бути списком рядків.")

    raw_cat = raw_item.get("category", "other")
    category = raw_cat.strip() if isinstance(raw_cat, str) and raw_cat.strip() else "other"

    raw_notes = raw_item.get("gender_or_notes", "")
    notes = raw_notes.strip() if isinstance(raw_notes, str) else ""

    raw_chap = raw_item.get("first_chapter_num", 1)
    if not isinstance(raw_chap, int) or isinstance(raw_chap, bool) or raw_chap < 1:
        raise GlossaryError(f"Запис #{index}: 'first_chapter_num' має бути цілим числом >= 1.")

    status: GlossaryStatus | None = None
    if "status" in raw_item and raw_item["status"] is not None:
        try:
            status = GlossaryStatus(str(raw_item["status"]).strip())
        except ValueError as exc:
            raise GlossaryError(
                f"Запис #{index}: невідомий статус '{raw_item['status']}'."
            ) from exc

    return _ParsedImportEntry(
        original_term=raw_orig.strip(),
        translated_term=raw_trans.strip(),
        aliases=tuple(_merge_aliases((), raw_aliases)),
        category=category,
        gender_or_notes=notes,
        first_chapter_num=raw_chap,
        status=status,
    )


class GlossaryService:
    """Управління локальним глосарієм, Ахо — Корасік фільтрацією та впливом змін на глави."""

    def __init__(self, *, engine: Engine | None = None, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._engine = engine or get_engine(self._settings)

    def filter_for_text(
        self,
        project_id: int,
        text: str,
        *,
        only_confirmed: bool = False,
    ) -> list[GlossaryTerm]:
        """Знаходить терміни проєкту, що зустрічаються в тексті (оригінал або псевдоніми)."""
        if not text:
            return []

        with get_session(self._engine) as session:
            statement = select(GlossaryTerm).where(GlossaryTerm.project_id == project_id)
            if only_confirmed:
                statement = statement.where(GlossaryTerm.status == GlossaryStatus.CONFIRMED)
            all_terms = list(session.exec(statement).all())

        term_by_id: dict[int, GlossaryTerm] = {}
        needle_map: dict[str, set[int]] = {}
        for term in all_terms:
            if term.id is None:
                continue
            term_by_id[term.id] = term
            for needle in _collect_term_needles(term):
                needle_map.setdefault(needle, set()).add(term.id)

        if not needle_map:
            return []

        automaton = _build_needle_automaton(needle_map)
        matched_ids: set[int] = set()
        for term_ids in _iter_matched_term_ids(automaton, text):
            matched_ids.update(term_ids)

        return sorted(
            (term_by_id[tid] for tid in matched_ids),
            key=lambda t: (t.first_chapter_num, t.id or 0),
        )

    def format_glossary_prompt_block(self, terms: Sequence[GlossaryTerm]) -> str:
        """Форматує знайдені терміни у компактний XML-блок <glossary> для промпту."""
        if not terms:
            return ""

        lines: list[str] = ["<glossary>"]
        for term in terms:
            parts = [f"- {term.original_term} -> {term.translated_term}"]
            aliases = parse_aliases_json(term.aliases_json)
            if aliases:
                parts.append(f"aliases: {', '.join(aliases)}")
            parts.append(f"category: {term.category}")
            if term.gender_or_notes.strip():
                parts.append(f"notes: {term.gender_or_notes.strip()}")
            lines.append(" | ".join(parts))
        lines.append("</glossary>")
        return "\n".join(lines)

    def upsert_extracted_terms(
        self,
        project_id: int,
        chapter_number: int,
        terms: Sequence[ExtractedTermInput],
    ) -> list[GlossaryTerm]:
        """Додає нові терміни як PENDING_REVIEW та безпечно зливає дані існуючих."""
        deduped = _deduplicate_extracted_inputs(terms)
        if not deduped:
            return []

        saved_terms: list[GlossaryTerm] = []
        with get_session(self._engine) as session:
            for item in deduped:
                existing = self._find_by_original(session, project_id, item.original_term)
                if existing is None:
                    created = GlossaryTerm(
                        project_id=project_id,
                        original_term=item.original_term,
                        translated_term=item.translated_term,
                        aliases_json=json.dumps(list(item.aliases), ensure_ascii=False),
                        category=item.category,
                        gender_or_notes=item.gender_or_notes,
                        first_chapter_num=chapter_number,
                        status=GlossaryStatus.PENDING_REVIEW,
                    )
                    session.add(created)
                    session.flush()
                    saved_terms.append(created)
                    continue

                self._merge_existing_term(existing, item)
                session.add(existing)
                saved_terms.append(existing)
        return saved_terms

    def confirm_term(
        self,
        term_id: int,
        *,
        translated_term: str | None = None,
    ) -> GlossaryTerm:
        """Підтверджує термін у глосарії та (за потреби) оновлює його переклад."""
        with get_session(self._engine) as session:
            term = session.get(GlossaryTerm, term_id)
            if term is None:
                raise GlossaryError(f"Термін з id={term_id} не знайдено.")
            if translated_term is not None:
                cleaned = translated_term.strip()
                if not cleaned:
                    raise GlossaryError("Переклад терміна не може бути порожнім.")
                term.translated_term = cleaned
            term.status = GlossaryStatus.CONFIRMED
            session.add(term)
        return term

    def update_term(
        self,
        term_id: int,
        *,
        translated_term: str | None = None,
        aliases: Sequence[str] | None = None,
        category: str | None = None,
        gender_or_notes: str | None = None,
        status: GlossaryStatus | None = None,
    ) -> GlossaryTerm:
        """Оновлює поля наявного терміна глосарію."""
        with get_session(self._engine) as session:
            term = session.get(GlossaryTerm, term_id)
            if term is None:
                raise GlossaryError(f"Термін з id={term_id} не знайдено.")
            if translated_term is not None:
                cleaned = translated_term.strip()
                if not cleaned:
                    raise GlossaryError("Переклад терміна не може бути порожнім.")
                term.translated_term = cleaned
            if aliases is not None:
                merged_aliases = _merge_aliases((), aliases)
                term.aliases_json = json.dumps(merged_aliases, ensure_ascii=False)
            if category is not None:
                term.category = category.strip()
            if gender_or_notes is not None:
                term.gender_or_notes = gender_or_notes.strip()
            if status is not None:
                term.status = status
            session.add(term)
        return term

    def find_affected_chapters(
        self,
        project_id: int,
        term_id: int,
        *,
        previous_translation: str | None = None,
    ) -> list[Chapter]:
        """Повертає перекладені глави, у яких зустрічається термін або його попередній переклад."""
        with get_session(self._engine) as session:
            term = session.get(GlossaryTerm, term_id)
            if term is None or term.project_id != project_id:
                raise GlossaryError(f"Термін з id={term_id} не знайдено у проєкті {project_id}.")

            needles = _collect_term_needles(
                term,
                include_translation=True,
                extra=previous_translation,
            )
            if not needles:
                return []

            has_draft = (col(Chapter.draft_text).is_not(None)) & (Chapter.draft_text != "")
            has_final = (col(Chapter.final_text).is_not(None)) & (Chapter.final_text != "")
            statement = (
                select(Chapter)
                .where(Chapter.project_id == project_id)
                .where(or_(has_draft, has_final))
                .order_by(col(Chapter.chapter_number).asc())
            )
            chapters = list(session.exec(statement).all())

        automaton = _build_needle_automaton({needle: {1} for needle in needles})
        affected: list[Chapter] = []
        for chapter in chapters:
            texts = (chapter.raw_text, chapter.draft_text or "", chapter.final_text or "")
            if any(
                text and next(_iter_matched_term_ids(automaton, text), None) is not None
                for text in texts
            ):
                affected.append(chapter)
        return affected

    def export_json(self, project_id: int) -> str:
        """Експортує глосарій проєкту в детермінований UTF-8 JSON."""
        with get_session(self._engine) as session:
            terms = list(
                session.exec(
                    select(GlossaryTerm)
                    .where(GlossaryTerm.project_id == project_id)
                    .order_by(col(GlossaryTerm.first_chapter_num).asc(), col(GlossaryTerm.id).asc())
                ).all()
            )

        payload = [
            {
                "original_term": term.original_term,
                "translated_term": term.translated_term,
                "aliases": parse_aliases_json(term.aliases_json),
                "category": term.category,
                "gender_or_notes": term.gender_or_notes,
                "first_chapter_num": term.first_chapter_num,
                "status": term.status.value,
            }
            for term in terms
        ]
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def import_json(self, project_id: int, payload: str) -> int:
        """Валідує та імпортує терміни з JSON у глосарій проєкту, повертає кількість."""
        try:
            raw_data: Any = json.loads(payload)
        except (json.JSONDecodeError, TypeError) as exc:
            raise GlossaryError(f"Некоректний JSON глосарію: {exc}") from exc

        if not isinstance(raw_data, list):
            raise GlossaryError("JSON глосарію повинен бути списком об'єктів.")

        entries = [_parse_import_entry(item, idx) for idx, item in enumerate(raw_data, start=1)]
        if not entries:
            return 0

        with get_session(self._engine) as session:
            for entry in entries:
                existing = self._find_by_original(session, project_id, entry.original_term)
                if existing is None:
                    session.add(
                        GlossaryTerm(
                            project_id=project_id,
                            original_term=entry.original_term,
                            translated_term=entry.translated_term,
                            aliases_json=json.dumps(list(entry.aliases), ensure_ascii=False),
                            category=entry.category,
                            gender_or_notes=entry.gender_or_notes,
                            first_chapter_num=entry.first_chapter_num,
                            status=entry.status or GlossaryStatus.PENDING_REVIEW,
                        )
                    )
                    session.flush()
                    continue

                self._apply_import_to_existing(existing, entry)
                session.add(existing)
        return len(entries)

    @staticmethod
    def _find_by_original(
        session: Session,
        project_id: int,
        original_term: str,
    ) -> GlossaryTerm | None:
        return session.exec(
            select(GlossaryTerm)
            .where(GlossaryTerm.project_id == project_id)
            .where(GlossaryTerm.original_term == original_term)
        ).first()

    @staticmethod
    def _merge_existing_term(existing: GlossaryTerm, item: ExtractedTermInput) -> None:
        merged_aliases = _merge_aliases(parse_aliases_json(existing.aliases_json), item.aliases)
        existing.aliases_json = json.dumps(merged_aliases, ensure_ascii=False)

        existing_cat = existing.category.strip()
        incoming_cat = item.category.strip()
        if incoming_cat and (
            not existing_cat or (existing_cat == "other" and incoming_cat != "other")
        ):
            existing.category = incoming_cat
        if not existing.gender_or_notes.strip() and item.gender_or_notes:
            existing.gender_or_notes = item.gender_or_notes
        if existing.status != GlossaryStatus.CONFIRMED and item.translated_term:
            existing.translated_term = item.translated_term

    @staticmethod
    def _apply_import_to_existing(existing: GlossaryTerm, entry: _ParsedImportEntry) -> None:
        merged_aliases = _merge_aliases(parse_aliases_json(existing.aliases_json), entry.aliases)
        existing.aliases_json = json.dumps(merged_aliases, ensure_ascii=False)

        if not existing.category.strip() and entry.category:
            existing.category = entry.category
        if not existing.gender_or_notes.strip() and entry.gender_or_notes:
            existing.gender_or_notes = entry.gender_or_notes

        if existing.status != GlossaryStatus.CONFIRMED:
            existing.translated_term = entry.translated_term
            if entry.status is not None:
                existing.status = entry.status
        elif entry.status == GlossaryStatus.CONFIRMED:
            existing.translated_term = entry.translated_term


class ChronologyService:
    """Дворівнева хронологія сюжету: глобальні арки (Tier 1) і ковзне вікно глав (Tier 2)."""

    def __init__(self, *, engine: Engine | None = None, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._engine = engine or get_engine(self._settings)

    def get_arc_summaries(
        self,
        project_id: int,
        *,
        before_chapter: int | None = None,
    ) -> list[ArcSummary]:
        """Повертає глобальні підсумки арок проєкту у порядку зростання start_chapter."""
        with get_session(self._engine) as session:
            statement = select(ArcSummary).where(ArcSummary.project_id == project_id)
            if before_chapter is not None:
                statement = statement.where(ArcSummary.end_chapter < before_chapter)
            statement = statement.order_by(
                col(ArcSummary.start_chapter).asc(),
                col(ArcSummary.id).asc(),
            )
            return list(session.exec(statement).all())

    def save_arc_summary(
        self,
        project_id: int,
        *,
        start_chapter: int,
        end_chapter: int,
        summary_text: str,
    ) -> ArcSummary:
        """Валідує та зберігає новий глобальний підсумок сюжетної арки."""
        if start_chapter < 1:
            raise GlossaryError("Початкова глава арки має бути >= 1.")
        if start_chapter > end_chapter:
            raise GlossaryError("start_chapter не може перевищувати end_chapter.")
        cleaned_summary = summary_text.strip()
        if not cleaned_summary:
            raise GlossaryError("Текст підсумку арки не може бути порожнім.")

        arc = ArcSummary(
            project_id=project_id,
            start_chapter=start_chapter,
            end_chapter=end_chapter,
            summary_text=cleaned_summary,
        )
        with get_session(self._engine) as session:
            overlapping = session.exec(
                select(ArcSummary)
                .where(ArcSummary.project_id == project_id)
                .where(ArcSummary.start_chapter <= end_chapter)
                .where(ArcSummary.end_chapter >= start_chapter)
            ).first()
            if overlapping is not None:
                raise GlossaryError(
                    f"Діапазон арки [{start_chapter}–{end_chapter}] перетинається "
                    f"з існуючою аркою [{overlapping.start_chapter}–{overlapping.end_chapter}]."
                )
            session.add(arc)
        return arc

    def get_recent_chapter_summaries(
        self,
        project_id: int,
        *,
        before_chapter: int,
        window_size: int = 15,
    ) -> list[Chapter]:
        """Повертає до window_size останніх глав із саммарі перед before_chapter (у порядку asc)."""
        if window_size <= 0:
            return []

        with get_session(self._engine) as session:
            statement = (
                select(Chapter)
                .where(Chapter.project_id == project_id)
                .where(Chapter.chapter_number < before_chapter)
                .where(col(Chapter.chapter_summary).is_not(None))
                .where(func.trim(col(Chapter.chapter_summary), " \t\n\r") != "")
                .order_by(col(Chapter.chapter_number).desc(), col(Chapter.id).desc())
                .limit(window_size)
            )
            recent_desc = list(session.exec(statement).all())
        return list(reversed(recent_desc))

    def format_arc_summaries_block(self, arcs: Sequence[ArcSummary]) -> str:
        """Форматує глобальні підсумки арок у блок <arc_summaries> для Prompt Caching."""
        if not arcs:
            return ""
        lines = ["<arc_summaries>"]
        for arc in arcs:
            lines.append(
                f"[Глави {arc.start_chapter}–{arc.end_chapter}] {arc.summary_text.strip()}"
            )
        lines.append("</arc_summaries>")
        return "\n".join(lines)

    def format_recent_chronology_block(self, chapters: Sequence[Chapter]) -> str:
        """Форматує ковзне вікно останніх глав у блок <recent_chronology>."""
        entries: list[str] = []
        for chapter in chapters:
            summary = (chapter.chapter_summary or "").strip()
            if not summary:
                continue
            title_part = f" ({chapter.title.strip()})" if chapter.title.strip() else ""
            entries.append(f"[Глава {chapter.chapter_number}{title_part}] {summary}")

        if not entries:
            return ""
        return "\n".join(["<recent_chronology>", *entries, "</recent_chronology>"])


class PresetService:
    """Робота з мовними профілями (YAML/custom) і формування кешованого статичного префіксу."""

    def __init__(self, *, engine: Engine | None = None, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._engine = engine or get_engine(self._settings)

    def list_presets(self) -> list[LanguagePreset]:
        """Повертає всі мовні профілі, впорядковані за кодом."""
        with get_session(self._engine) as session:
            return list(
                session.exec(
                    select(LanguagePreset).order_by(col(LanguagePreset.code).asc())
                ).all()
            )

    def get_preset(self, preset_id: int) -> LanguagePreset:
        """Повертає мовний профіль за ID або кидає PresetNotFoundError."""
        with get_session(self._engine) as session:
            preset = session.get(LanguagePreset, preset_id)
            if preset is None:
                raise PresetNotFoundError(f"Мовний профіль з id={preset_id} не знайдено.")
            return preset

    def get_preset_by_code(self, code: str) -> LanguagePreset:
        """Повертає мовний профіль за унікальним кодом або кидає PresetNotFoundError."""
        normalized_code = code.strip()
        with get_session(self._engine) as session:
            preset = session.exec(
                select(LanguagePreset).where(LanguagePreset.code == normalized_code)
            ).first()
            if preset is None:
                raise PresetNotFoundError(
                    f"Мовний профіль із кодом '{normalized_code}' не знайдено."
                )
            return preset

    def save_custom_preset(
        self,
        *,
        code: str,
        name: str,
        source_lang: str,
        target_lang: str,
        stage1_prompt: str,
        stage2_prompt: str,
        stage3_prompt: str,
        transliteration_rules: str = "",
    ) -> LanguagePreset:
        """Створює або оновлює користувацький мовний профіль (is_custom=True)."""
        normalized_code = code.strip()
        if not normalized_code:
            raise GlossaryError("Код мовного профілю не може бути порожнім.")

        with get_session(self._engine) as session:
            existing = session.exec(
                select(LanguagePreset).where(LanguagePreset.code == normalized_code)
            ).first()
            if existing is None:
                preset = LanguagePreset(
                    code=normalized_code,
                    name=name.strip() or normalized_code,
                    source_lang=source_lang.strip(),
                    target_lang=target_lang.strip(),
                    stage1_prompt=stage1_prompt.strip(),
                    stage2_prompt=stage2_prompt.strip(),
                    stage3_prompt=stage3_prompt.strip(),
                    transliteration_rules=transliteration_rules.strip(),
                    is_custom=True,
                )
                session.add(preset)
                return preset

            existing.name = name.strip() or normalized_code
            existing.source_lang = source_lang.strip()
            existing.target_lang = target_lang.strip()
            existing.stage1_prompt = stage1_prompt.strip()
            existing.stage2_prompt = stage2_prompt.strip()
            existing.stage3_prompt = stage3_prompt.strip()
            existing.transliteration_rules = transliteration_rules.strip()
            existing.is_custom = True
            session.add(existing)
            return existing

    def build_static_system_prefix(
        self,
        preset: LanguagePreset,
        *,
        stage: Literal["stage1", "stage2", "stage3"],
        arc_summaries_block: str = "",
    ) -> str:
        """Будує детермінований статичний системний префікс для Prompt Caching."""
        stage_prompts: dict[Literal["stage1", "stage2", "stage3"], str] = {
            "stage1": preset.stage1_prompt,
            "stage2": preset.stage2_prompt,
            "stage3": preset.stage3_prompt,
        }
        sections: list[str] = []

        stage_prompt = stage_prompts[stage].strip()
        if stage_prompt:
            sections.append(stage_prompt)

        rules = preset.transliteration_rules.strip()
        if rules:
            sections.append(f"<transliteration_rules>\n{rules}\n</transliteration_rules>")

        sections.append(_STAGE_FORMAT_CONTRACTS[stage])

        arcs = arc_summaries_block.strip()
        if arcs:
            sections.append(arcs)

        return "\n\n".join(sections)
