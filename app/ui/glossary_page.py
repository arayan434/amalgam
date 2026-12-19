"""Сторінка глосарію та точкової перередактури глав для NiceGUI."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from nicegui import events, ui

from app.core.exceptions import AmalgamError
from app.db.models import GlossaryStatus
from app.services.workspace_service import (
    ChapterSummaryDTO,
    GlossaryTermDTO,
    WorkspaceService,
)
from app.ui.theme import (
    DEFAULT_PAGE_SIZE,
    build_page_shell,
    paginate_items,
    render_empty_state,
    render_pagination_controls,
    status_badge_meta,
)

_CATEGORY_OPTIONS: dict[str, str] = {
    "character": "Персонаж",
    "location": "Локація",
    "skill": "Вміння / навичка",
    "item": "Предмет / артефакт",
    "other": "Інше",
}

_STATUS_FILTER_OPTIONS: dict[str, str] = {
    "all": "Усі статуси",
    GlossaryStatus.CONFIRMED.value: "Підтверджені",
    GlossaryStatus.PENDING_REVIEW.value: "Очікують перевірки",
}

_TERM_STATUS_OPTIONS: dict[str, str] = {
    GlossaryStatus.CONFIRMED.value: "Підтверджено",
    GlossaryStatus.PENDING_REVIEW.value: "Очікує перевірки",
}


_SEARCH_DEBOUNCE_SECONDS: float = 0.25
_MAX_GLOSSARY_JSON_BYTES: int = 10 * 1024 * 1024


@dataclass
class _GlossaryPageState:
    """Локальний стан фільтрів та масового вибору на сторінці глосарію."""

    search_query: str = ""
    status_filter: str = "all"
    selected_ids: set[int] = field(default_factory=set)
    highlighted_term_id: int | None = None
    has_scrolled_to_term: bool = False
    search_timer: ui.timer | None = None
    current_page: int = 1


@dataclass(frozen=True, slots=True)
class _TermFormInputs:
    """Поля форми створення/редагування терміна глосарію."""

    translated_input: ui.input
    aliases_input: ui.input
    category_select: ui.select
    status_select: ui.select
    notes_input: ui.textarea


def _parse_aliases_csv(raw: str) -> list[str]:
    """Розбирає рядок псевдонімів через кому в список непорожніх значень."""
    return [part.strip() for part in raw.split(",") if part.strip()]


def _parse_status_filter(raw: str) -> GlossaryStatus | None:
    """Перетворює значення фільтра статусу на GlossaryStatus або None для всіх."""
    if raw == GlossaryStatus.CONFIRMED.value:
        return GlossaryStatus.CONFIRMED
    if raw == GlossaryStatus.PENDING_REVIEW.value:
        return GlossaryStatus.PENDING_REVIEW
    return None


def _category_label(category: str) -> str:
    """Повертає локалізовану назву категорії терміна."""
    return _CATEGORY_OPTIONS.get(category, category or "Інше")


def _render_term_status_badge(status: GlossaryStatus) -> None:
    """Рендерить доступний бейдж статусу терміна з іконкою та текстом."""
    if status == GlossaryStatus.CONFIRMED:
        icon, label, badge_cls = "check_circle", "Підтверджено", "amalgam-badge-edited"
    else:
        icon, label, badge_cls = "pending", "Очікує перевірки", "amalgam-badge-translated"
    with ui.row().classes(f"amalgam-badge {badge_cls}"):
        ui.icon(icon, size="15px")
        ui.label(label)


def _render_chapter_status_badge(chapter: ChapterSummaryDTO) -> None:
    """Рендерить бейдж статусу глави з іконкою та українською міткою."""
    label, icon, badge_cls = status_badge_meta(chapter.status)
    with ui.row().classes(f"amalgam-badge {badge_cls}"):
        ui.icon(icon, size="15px")
        ui.label(label)


def _render_term_form_inputs(
    *,
    translated_term: str = "",
    aliases_csv: str = "",
    category: str = "other",
    status_value: str = GlossaryStatus.CONFIRMED.value,
    notes: str = "",
) -> _TermFormInputs:
    """Створює спільні поля введення для діалогів створення й редагування терміна."""
    category_opts = {**_CATEGORY_OPTIONS}
    if category and category not in category_opts:
        category_opts[category] = category

    trans_input = ui.input(label="Переклад *", value=translated_term).classes("w-full")
    aliases_input = ui.input(
        label="Псевдоніми (через кому)",
        placeholder="Напр.: Сатору, Сенсей",
        value=aliases_csv,
    ).classes("w-full")
    with ui.row().classes("w-full gap-3"):
        cat_select = ui.select(
            category_opts,
            label="Категорія",
            value=category or "other",
        ).classes("flex-1")
        status_select = ui.select(
            _TERM_STATUS_OPTIONS,
            label="Статус",
            value=status_value,
        ).classes("flex-1")
    notes_input = ui.textarea(
        label="Рід, відмінок або примітки",
        placeholder="Напр.: чол. рід, не відмінюється",
        value=notes,
    ).classes("w-full")
    return _TermFormInputs(
        translated_input=trans_input,
        aliases_input=aliases_input,
        category_select=cat_select,
        status_select=status_select,
        notes_input=notes_input,
    )


def _close_dialog(dialog: ui.dialog) -> None:
    """Закриває модальний діалог та видаляє його з DOM NiceGUI."""
    if not dialog.is_deleted:
        dialog.close()
        dialog.delete()


def _bind_dialog_cleanup(dialog: ui.dialog) -> None:
    """Гарантує видалення діалогу при закритті (Esc або клік зовні)."""
    dialog.on("hide", lambda: dialog.delete() if not dialog.is_deleted else None)


def _scroll_to_highlighted_term(term_id: int) -> None:
    """Прокручує сторінку до підсвіченої картки терміна після монтування DOM."""
    dom_id = f"glossary-term-{term_id}"
    ui.timer(
        0.15,
        lambda target_id=dom_id: ui.run_javascript(
            f"const el = document.getElementById({json.dumps(target_id)}); "
            "if (el) { el.scrollIntoView({behavior: 'smooth', block: 'center'}); }"
        ),
        once=True,
    )


def _open_create_term_dialog(
    service: WorkspaceService,
    project_id: int,
    on_saved: Callable[[], Any],
) -> None:
    """Відкриває модальний діалог додавання нового терміна глосарію."""
    with ui.dialog() as dialog, ui.card().classes("w-full max-w-lg p-5 gap-3"):
        _bind_dialog_cleanup(dialog)
        ui.label("Додати термін до глосарію").classes("text-lg font-bold")
        orig_input = ui.input(label="Оригінальний термін *").classes("w-full")
        fields = _render_term_form_inputs()

        async def _submit() -> None:
            save_btn.disable()
            try:
                await asyncio.to_thread(
                    service.create_glossary_term,
                    project_id,
                    original_term=str(orig_input.value or ""),
                    translated_term=str(fields.translated_input.value or ""),
                    aliases=_parse_aliases_csv(str(fields.aliases_input.value or "")),
                    category=str(fields.category_select.value or "other"),
                    gender_or_notes=str(fields.notes_input.value or ""),
                    status=GlossaryStatus(str(fields.status_select.value)),
                )
            except (AmalgamError, ValueError) as exc:
                ui.notify(str(exc), type="negative")
                return
            finally:
                save_btn.enable()
            _close_dialog(dialog)
            ui.notify("Термін додано до глосарію.", type="positive")
            on_saved()

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Скасувати", on_click=lambda: _close_dialog(dialog)).props("flat")
            save_btn = ui.button("Зберегти термін", icon="add").props("color=primary")
        save_btn.on_click(_submit)
    dialog.open()


def _open_rescan_prompt_dialog(
    service: WorkspaceService,
    project_id: int,
    updated_term: GlossaryTermDTO,
    previous_translation: str,
) -> None:
    """Пропонує знайти зачеплені глави після зміни перекладу терміна."""
    with ui.dialog() as dialog, ui.card().classes("w-full max-w-md p-5 gap-3"):
        _bind_dialog_cleanup(dialog)
        ui.label("Переклад терміна змінено").classes("text-lg font-bold")
        ui.label(
            f"Термін «{updated_term.original_term}» тепер перекладається як "
            f"«{updated_term.translated_term}» (раніше: «{previous_translation}»)."
        ).classes("text-sm")
        ui.label(
            "Перевірити вже перекладені глави на наявність цього терміна "
            "для точкової перередактури?"
        ).classes("text-sm text-[var(--amalgam-text-muted)]")

        async def _scan_now() -> None:
            _close_dialog(dialog)
            await _open_affected_chapters_dialog(
                service,
                project_id,
                updated_term,
                previous_translation=previous_translation,
            )

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Пізніше", on_click=lambda: _close_dialog(dialog)).props("flat")
            ui.button(
                "Знайти зачеплені глави",
                icon="manage_search",
                on_click=_scan_now,
            ).props("color=primary")
    dialog.open()


def _open_edit_term_dialog(
    service: WorkspaceService,
    project_id: int,
    term: GlossaryTermDTO,
    on_saved: Callable[[], Any],
) -> None:
    """Відкриває модальний діалог редагування наявного терміна глосарію."""
    with ui.dialog() as dialog, ui.card().classes("w-full max-w-lg p-5 gap-3"):
        _bind_dialog_cleanup(dialog)
        ui.label("Редагувати термін").classes("text-lg font-bold")
        ui.label(f"Оригінал: {term.original_term}").classes(
            "text-sm font-medium text-[var(--amalgam-text-muted)]"
        )
        fields = _render_term_form_inputs(
            translated_term=term.translated_term,
            aliases_csv=", ".join(term.aliases),
            category=term.category or "other",
            status_value=term.status.value,
            notes=term.gender_or_notes,
        )

        async def _submit() -> None:
            previous_translation = term.translated_term
            save_btn.disable()
            try:
                updated = await asyncio.to_thread(
                    service.update_glossary_term,
                    term.id,
                    translated_term=str(fields.translated_input.value or ""),
                    aliases=_parse_aliases_csv(str(fields.aliases_input.value or "")),
                    category=str(fields.category_select.value or "other"),
                    gender_or_notes=str(fields.notes_input.value or ""),
                    status=GlossaryStatus(str(fields.status_select.value)),
                )
            except (AmalgamError, ValueError) as exc:
                ui.notify(str(exc), type="negative")
                return
            finally:
                save_btn.enable()
            _close_dialog(dialog)
            on_saved()
            if updated.translated_term != previous_translation:
                ui.notify("Переклад терміна оновлено.", type="positive")
                _open_rescan_prompt_dialog(service, project_id, updated, previous_translation)
                return
            ui.notify("Термін оновлено.", type="positive")

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Скасувати", on_click=lambda: _close_dialog(dialog)).props("flat")
            save_btn = ui.button("Зберегти зміни", icon="edit").props("color=primary")
        save_btn.on_click(_submit)
    dialog.open()


async def _execute_single_reedit(
    service: WorkspaceService,
    chapter: ChapterSummaryDTO,
    *,
    directive: str,
    term_old: str,
    term_new: str,
    force_overwrite: bool,
) -> None:
    """Виконує точкову перередактуру однієї глави в робочому потоці без блокування UI."""
    cleaned_directive = directive.strip()
    if not cleaned_directive:
        ui.notify("Вкажіть директиву для перередактури.", type="warning")
        return

    ui.notify(f"Запуск перередактури глави {chapter.chapter_number}...", type="info")
    try:
        await asyncio.to_thread(
            service.request_targeted_reedit,
            chapter.id,
            directive=cleaned_directive,
            term_old=term_old.strip(),
            term_new=term_new.strip(),
            force_overwrite=force_overwrite,
        )
    except AmalgamError as exc:
        ui.notify(f"Глава {chapter.chapter_number}: {exc}", type="negative")
        return
    ui.notify(f"Главу {chapter.chapter_number} перередаговано.", type="positive")


async def _execute_batch_reedit(
    service: WorkspaceService,
    chapters: list[ChapterSummaryDTO],
    selected_ids: set[int],
    *,
    directive: str,
    term_old: str,
    term_new: str,
    force_overwrite: bool,
) -> None:
    """Послідовно запускає точкову перередактуру для вибраних зачеплених глав."""
    targets = [ch for ch in chapters if ch.id in selected_ids]
    if not targets:
        ui.notify("Оберіть хоча б одну главу для перередактури.", type="warning")
        return
    cleaned_directive = directive.strip()
    if not cleaned_directive:
        ui.notify("Вкажіть директиву для перередактури.", type="warning")
        return

    ui.notify(f"Запуск перередактури для {len(targets)} глав...", type="info")
    succeeded = 0
    for ch in targets:
        try:
            await asyncio.to_thread(
                service.request_targeted_reedit,
                ch.id,
                directive=cleaned_directive,
                term_old=term_old.strip(),
                term_new=term_new.strip(),
                force_overwrite=force_overwrite,
            )
            succeeded += 1
        except AmalgamError as exc:
            ui.notify(f"Глава {ch.chapter_number}: {exc}", type="negative")

    if succeeded:
        ui.notify(f"Перередаговано глав: {succeeded} із {len(targets)}.", type="positive")


def _render_affected_chapter_row(
    service: WorkspaceService,
    project_id: int,
    chapter: ChapterSummaryDTO,
    selected_chapter_ids: set[int],
    get_reedit_params: Callable[[], tuple[str, str, str, bool]],
) -> None:
    """Рендерить рядок зачепленої глави з посиланням у читалку та кнопкою перередактури."""
    chapter_label = f"Глава {chapter.chapter_number}"
    if chapter.title.strip():
        chapter_label = f"{chapter_label}: {chapter.title.strip()}"

    def _toggle_select(e: events.ValueChangeEventArguments) -> None:
        if bool(e.value):
            selected_chapter_ids.add(chapter.id)
        else:
            selected_chapter_ids.discard(chapter.id)

    async def _reedit_one() -> None:
        directive, term_old, term_new, force_overwrite = get_reedit_params()
        await _execute_single_reedit(
            service,
            chapter,
            directive=directive,
            term_old=term_old,
            term_new=term_new,
            force_overwrite=force_overwrite,
        )

    with ui.row().classes(
        "w-full items-center justify-between gap-3 p-3 rounded border "
        "border-[var(--amalgam-border-subtle)] bg-[var(--amalgam-surface-alt)] flex-wrap"
    ):
        with ui.row().classes("items-center gap-2 flex-1 min-w-[220px] flex-wrap"):
            ui.checkbox(value=chapter.id in selected_chapter_ids, on_change=_toggle_select)
            ui.label(chapter_label).classes("font-medium text-sm")
            _render_chapter_status_badge(chapter)
            if chapter.is_manually_edited:
                with ui.row().classes("amalgam-badge amalgam-badge-extracted"):
                    ui.icon("edit", size="14px")
                    ui.label("Ручна правка")

        with ui.row().classes("items-center gap-2"):
            with ui.link(target=f"/project/{project_id}/reader/{chapter.id}").classes(
                "amalgam-nav-link text-sm py-1 px-2"
            ):
                ui.icon("menu_book", size="18px")
                ui.label("Відкрити в читалці")
            ui.button(
                "Відправити на перередактуру",
                icon="auto_fix_high",
                on_click=_reedit_one,
            ).props("dense outline color=primary")


def _render_affected_chapters_list(
    service: WorkspaceService,
    project_id: int,
    affected: list[ChapterSummaryDTO],
    selected_chapter_ids: set[int],
    get_params: Callable[[], tuple[str, str, str, bool]],
) -> None:
    """Рендерить список знайдених глав або порожній стан усередині діалогу."""
    if not affected:
        render_empty_state(
            icon="manage_search",
            title="Зачеплених глав не знайдено",
            subtitle="Цей термін поки не трапляється у перекладених главах проєкту.",
        )
        return

    ui.label(f"Знайдено перекладених глав: {len(affected)}").classes(
        "text-sm text-[var(--amalgam-text-muted)]"
    )
    with ui.column().classes("w-full gap-2 max-h-96 overflow-y-auto pr-1"):
        for chapter in affected:
            _render_affected_chapter_row(
                service,
                project_id,
                chapter,
                selected_chapter_ids,
                get_params,
            )


def _render_affected_dialog_footer(
    service: WorkspaceService,
    affected: list[ChapterSummaryDTO],
    selected_chapter_ids: set[int],
    get_params: Callable[[], tuple[str, str, str, bool]],
    dialog: ui.dialog,
) -> None:
    """Рендерить футер діалогу зачеплених глав із пакетною перередактурою."""

    async def _reedit_selected() -> None:
        directive, term_old, term_new, force_overwrite = get_params()
        await _execute_batch_reedit(
            service,
            affected,
            selected_chapter_ids,
            directive=directive,
            term_old=term_old,
            term_new=term_new,
            force_overwrite=force_overwrite,
        )

    with ui.row().classes("w-full justify-end gap-2 mt-2"):
        if affected:
            ui.button(
                "Відправити обрані на перередактуру",
                icon="auto_fix_high",
                on_click=_reedit_selected,
            ).props("color=primary")
        ui.button("Закрити", on_click=lambda: _close_dialog(dialog)).props("flat")


async def _open_affected_chapters_dialog(
    service: WorkspaceService,
    project_id: int,
    term: GlossaryTermDTO,
    *,
    previous_translation: str = "",
) -> None:
    """Шукає зачеплені глави та відкриває діалог із посиланнями й точковою перередактурою."""
    try:
        affected = await asyncio.to_thread(
            service.find_affected_chapters,
            project_id,
            term.id,
            previous_translation=previous_translation.strip() or None,
        )
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return

    selected_chapter_ids: set[int] = set()
    default_directive = (
        f"Узгодь переклад терміна «{term.original_term}» як «{term.translated_term}» "
        "з урахуванням українських відмінків і граматичного узгодження."
    )

    with ui.dialog() as dialog, ui.card().classes("w-full max-w-3xl p-5 gap-3"):
        _bind_dialog_cleanup(dialog)
        ui.label(f"Зачеплені глави: {term.original_term} -> {term.translated_term}").classes(
            "text-lg font-bold"
        )
        old_term_input = ui.input(
            label="Попередній варіант перекладу (опціонально)",
            value=previous_translation,
        ).classes("w-full")
        directive_input = ui.textarea(
            label="Директива для редактора (Етап 3)",
            value=default_directive,
        ).classes("w-full")
        force_checkbox = ui.checkbox("Перезаписати глави з ручною правкою", value=False)

        def _get_params() -> tuple[str, str, str, bool]:
            return (
                str(directive_input.value or ""),
                str(old_term_input.value or ""),
                term.translated_term,
                bool(force_checkbox.value),
            )

        _render_affected_chapters_list(
            service, project_id, affected, selected_chapter_ids, _get_params
        )
        _render_affected_dialog_footer(
            service, affected, selected_chapter_ids, _get_params, dialog
        )
    dialog.open()


def _render_term_card_actions(
    service: WorkspaceService,
    project_id: int,
    term: GlossaryTermDTO,
    state: _GlossaryPageState,
    on_refresh: Callable[[], Any],
) -> None:
    """Рендерить кнопки дій у картці терміна глосарію."""

    with ui.row().classes("w-full justify-end gap-2 pt-1 flex-wrap"):
        if term.status == GlossaryStatus.PENDING_REVIEW:
            confirm_btn = ui.button("Затвердити термін", icon="check_circle").props(
                "dense color=positive"
            )

            async def _confirm_one(btn: ui.button = confirm_btn) -> None:
                btn.disable()
                try:
                    await asyncio.to_thread(service.confirm_glossary_term, term.id)
                except AmalgamError as exc:
                    ui.notify(str(exc), type="negative")
                    return
                finally:
                    btn.enable()
                state.selected_ids.discard(term.id)
                ui.notify(f"Термін «{term.original_term}» затверджено.", type="positive")
                on_refresh()

            confirm_btn.on_click(_confirm_one)
        ui.button(
            "Редагувати",
            icon="edit",
            on_click=lambda t=term: _open_edit_term_dialog(service, project_id, t, on_refresh),
        ).props("dense outline")
        ui.button(
            "Знайти зачеплені глави",
            icon="manage_search",
            on_click=lambda t=term: _open_affected_chapters_dialog(service, project_id, t),
        ).props("dense outline color=primary")


def _render_term_card(
    service: WorkspaceService,
    project_id: int,
    term: GlossaryTermDTO,
    state: _GlossaryPageState,
    on_refresh: Callable[[], Any],
) -> None:
    """Рендерить картку одного терміна глосарію з чекбоксом, метаданими та діями."""

    def _toggle_checked(e: events.ValueChangeEventArguments) -> None:
        if bool(e.value):
            state.selected_ids.add(term.id)
        else:
            state.selected_ids.discard(term.id)

    card_classes = "amalgam-card w-full p-4 gap-2"
    if state.highlighted_term_id == term.id:
        card_classes += (
            " ring-2 ring-[var(--amalgam-accent)] border-[var(--amalgam-accent)]"
            " bg-[var(--amalgam-surface-alt)]"
        )

    with ui.card().classes(card_classes).props(f'id="glossary-term-{term.id}"'):
        with ui.row().classes("w-full items-start justify-between gap-3 flex-wrap"):
            with ui.row().classes("items-center gap-3 flex-1 min-w-[240px] flex-wrap"):
                ui.checkbox(value=term.id in state.selected_ids, on_change=_toggle_checked)
                ui.label(term.original_term).classes("text-base font-bold")
                ui.icon("arrow_forward", size="18px").classes("text-[var(--amalgam-text-muted)]")
                ui.label(term.translated_term).classes("text-base font-semibold")
                _render_term_status_badge(term.status)

            with ui.row().classes("items-center gap-2 flex-wrap"):
                with ui.row().classes("amalgam-badge amalgam-badge-new"):
                    ui.label(_category_label(term.category))
                with ui.row().classes("amalgam-badge amalgam-badge-extracted"):
                    ui.label(f"Глава {term.first_chapter_num}")

        if term.aliases:
            with ui.row().classes("items-center gap-1 flex-wrap pl-8"):
                ui.label("Псевдоніми:").classes("text-xs text-[var(--amalgam-text-muted)] mr-1")
                for alias in term.aliases:
                    ui.label(alias).classes(
                        "text-xs px-2 py-0.5 rounded bg-[var(--amalgam-surface-alt)] "
                        "border border-[var(--amalgam-border-subtle)]"
                    )

        if term.gender_or_notes.strip():
            ui.label(term.gender_or_notes).classes(
                "text-sm text-[var(--amalgam-text-muted)] pl-8"
            )

        _render_term_card_actions(service, project_id, term, state, on_refresh)


async def _handle_bulk_confirm(
    service: WorkspaceService,
    state: _GlossaryPageState,
    confirm_btn: ui.button,
    on_refresh: Callable[[], Any],
) -> None:
    """Масово затверджує вибрані терміни глосарію у фоновому потоці."""
    if not state.selected_ids:
        ui.notify("Оберіть хоча б один термін для затвердження.", type="warning")
        return
    confirm_btn.disable()
    try:
        confirmed = await asyncio.to_thread(
            service.bulk_confirm_terms, list(state.selected_ids)
        )
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return
    finally:
        confirm_btn.enable()
    state.selected_ids.clear()
    ui.notify(f"Затверджено термінів: {confirmed}.", type="positive")
    on_refresh()


async def _handle_export_json(
    service: WorkspaceService,
    project_id: int,
    export_btn: ui.button,
) -> None:
    """Ініціює генерацію та завантаження JSON-файлу глосарію проєкту."""
    export_btn.disable()
    try:
        payload = await asyncio.to_thread(service.export_glossary_json, project_id)
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return
    finally:
        export_btn.enable()
    ui.download(payload.encode("utf-8"), filename=f"glossary_project_{project_id}.json")


def _render_action_buttons(
    service: WorkspaceService,
    project_id: int,
    state: _GlossaryPageState,
    on_refresh: Callable[[], Any],
) -> None:
    """Рендерить кнопки створення, масового підтвердження, експорту та імпорту JSON."""

    async def _import_json(e: events.UploadEventArguments) -> None:
        try:
            if e.file.size() > _MAX_GLOSSARY_JSON_BYTES:
                raise AmalgamError("JSON-файл глосарію перевищує ліміт 10 МБ.")
            text = await e.file.text()
            imported = await asyncio.to_thread(service.import_glossary_json, project_id, text)
        except (AmalgamError, UnicodeDecodeError) as exc:
            ui.notify(f"Помилка імпорту JSON: {exc}", type="negative")
            return
        finally:
            upload_el.reset()
        ui.notify(f"Імпортовано термінів: {imported}.", type="positive")
        on_refresh()

    with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
        with ui.row().classes("items-center gap-2 flex-wrap"):
            ui.button(
                "Додати термін",
                icon="add",
                on_click=lambda: _open_create_term_dialog(service, project_id, on_refresh),
            ).props("color=primary")
            bulk_btn = ui.button("Затвердити обрані", icon="check_circle").props(
                "outline color=positive"
            )
            bulk_btn.on_click(
                lambda: _handle_bulk_confirm(service, state, bulk_btn, on_refresh)
            )
            export_btn = ui.button("Експорт JSON", icon="download").props("outline")
            export_btn.on_click(lambda: _handle_export_json(service, project_id, export_btn))

        upload_el = (
            ui.upload(
                label="Імпорт JSON",
                auto_upload=True,
                max_file_size=_MAX_GLOSSARY_JSON_BYTES,
                on_upload=_import_json,
            )
            .props('accept=".json,application/json" flat bordered')
            .classes("max-w-[260px]")
        )


def _render_action_bar(
    service: WorkspaceService,
    project_id: int,
    state: _GlossaryPageState,
    on_refresh: Callable[[], Any],
) -> None:
    """Рендерить панель пошуку, фільтрації, створення, експорту та імпорту глосарію."""

    def _on_search_change(e: events.ValueChangeEventArguments) -> None:
        state.search_query = str(e.value or "")
        if state.search_timer is not None:
            state.search_timer.cancel()
            state.search_timer = None

        def _fire_search() -> None:
            state.search_timer = None
            state.current_page = 1
            on_refresh()

        state.search_timer = ui.timer(_SEARCH_DEBOUNCE_SECONDS, _fire_search, once=True)

    def _on_status_change(e: events.ValueChangeEventArguments) -> None:
        state.status_filter = str(e.value or "all")
        state.current_page = 1
        on_refresh()

    with ui.card().classes("amalgam-card w-full p-4 gap-3"):
        with ui.row().classes("w-full items-center gap-3 flex-wrap"):
            search_input = ui.input(
                placeholder="Пошук за оригіналом, перекладом або псевдонімами...",
                value=state.search_query,
                on_change=_on_search_change,
            ).classes("flex-1 min-w-[260px]")
            search_input.props("outlined dense clearable")
            with search_input.add_slot("prepend"):
                ui.icon("search")

            ui.select(
                _STATUS_FILTER_OPTIONS,
                label="Статус",
                value=state.status_filter,
                on_change=_on_status_change,
            ).props("outlined dense").classes("min-w-[210px]")

        _render_action_buttons(service, project_id, state, on_refresh)


def _render_missing_project(error_message: str) -> None:
    """Відображає доступний порожній стан, якщо проєкт не знайдено."""
    build_page_shell(page_title="Проєкт не знайдено", active_nav="glossary")
    render_empty_state(
        icon="menu_open",
        title="Проєкт не знайдено",
        subtitle=error_message,
    )
    with ui.row().classes("w-full justify-center mt-2"):
        ui.button(
            "До списку проєктів",
            icon="dashboard",
            on_click=lambda: ui.navigate.to("/"),
        )


def register_glossary_page(service: WorkspaceService) -> None:
    """Реєструє маршрут сторінки глосарію та точкової перередактури в NiceGUI."""

    @ui.page("/project/{project_id}/glossary")
    async def glossary_page(project_id: int, term_id: int | None = None) -> None:
        try:
            project = await asyncio.to_thread(service.get_project_card, project_id)
        except AmalgamError as exc:
            _render_missing_project(str(exc))
            return

        build_page_shell(
            page_title=f"Глосарій: {project.title}",
            active_nav="glossary",
            project_id=project_id,
            project_title=project.title,
        )
        state = _GlossaryPageState(highlighted_term_id=term_id)

        @ui.refreshable
        async def terms_list() -> None:
            try:
                terms = await asyncio.to_thread(
                    service.list_glossary_terms,
                    project_id,
                    search=state.search_query,
                    status=_parse_status_filter(state.status_filter),
                )
            except AmalgamError as exc:
                ui.notify(str(exc), type="negative")
                return

            if not terms:
                render_empty_state(
                    icon="menu_open",
                    title="Глосарій порожній",
                    subtitle="Терміни з'являться після Етапу 1 або додайте їх вручну.",
                    action_label="Додати термін",
                    on_action=lambda: _open_create_term_dialog(
                        service, project_id, terms_list.refresh
                    ),
                )
                return

            state.selected_ids.intersection_update({t.id for t in terms})
            if state.highlighted_term_id is not None and not state.has_scrolled_to_term:
                for idx, term in enumerate(terms):
                    if term.id == state.highlighted_term_id:
                        state.current_page = (idx // DEFAULT_PAGE_SIZE) + 1
                        break

            page_terms, safe_page, total_pages = paginate_items(
                terms,
                state.current_page,
                DEFAULT_PAGE_SIZE,
            )
            state.current_page = safe_page

            with ui.column().classes("w-full gap-3"):
                for term in page_terms:
                    _render_term_card(service, project_id, term, state, terms_list.refresh)

            def _on_page_change(next_page: int) -> None:
                state.current_page = next_page
                terms_list.refresh()

            render_pagination_controls(
                current_page=safe_page,
                total_pages=total_pages,
                total_items=len(terms),
                on_page_change=_on_page_change,
            )

            if (
                state.highlighted_term_id is not None
                and not state.has_scrolled_to_term
                and any(t.id == state.highlighted_term_id for t in page_terms)
            ):
                state.has_scrolled_to_term = True
                _scroll_to_highlighted_term(state.highlighted_term_id)

        with ui.column().classes("w-full max-w-6xl mx-auto gap-4 pb-8"):
            _render_action_bar(service, project_id, state, terms_list.refresh)
            await terms_list()
