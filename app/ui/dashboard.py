"""Екрани дашборду проєктів та детального огляду книги в NiceGUI."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Coroutine, Sequence
from typing import Any, Literal

from nicegui import ui

from app.core.exceptions import AmalgamError, CircuitBreakerError, SafetyRefusalError
from app.db.models import ChapterStatus
from app.services.workspace_service import (
    ChapterSummaryDTO,
    PresetDTO,
    ProjectCardDTO,
    WorkspaceService,
    build_model_select_options,
    format_model_catalog_summary,
)
from app.ui.theme import (
    DEFAULT_PAGE_SIZE,
    build_page_shell,
    clear_pinned_project_if_matches,
    paginate_items,
    render_circuit_breaker_banner,
    render_empty_state,
    render_pagination_controls,
    safe_notify,
    status_badge_meta,
)

_PIPELINE_MODES: dict[str, str] = {
    "full": "Повний конвеєр (Етапи 1-3)",
    "stage1": "Етап 1 (NER і саммарі)",
    "stage2": "Етап 2 (Чорновий переклад)",
    "stage3": "Етап 3 (Літературна редактура)",
}
_BATCH_PROVIDERS: dict[str, str] = {
    "gemini": "Google Gemini",
    "openai": "OpenAI",
    "anthropic": "Anthropic Claude",
}
_BATCH_STAGES: dict[str, str] = {
    "stage1": "Етап 1 (NER і саммарі)",
    "stage2": "Етап 2 (Чорновий переклад)",
    "stage3": "Етап 3 (Літературна редактура)",
}
_CHAPTER_SCOPES: dict[str, str] = {
    "untranslated": "Усі неперекладені",
    "selected": "Вибрані глави",
    "range": "Діапазон глав",
    "all": "Усі глави",
}

PipelineMode = Literal["full", "stage1", "stage2", "stage3"]
BatchStage = Literal["stage1", "stage2", "stage3"]


def _render_badge(*, icon: str, text: str, badge_cls: str) -> None:
    """Рендерить доступний бейдж із Material-іконкою та текстом."""
    with ui.element("span").classes(f"amalgam-badge {badge_cls}"):
        ui.icon(icon, size="15px")
        ui.label(text)


def _preset_select_options(presets: list[PresetDTO]) -> dict[int, str]:
    """Формує словник варіантів вибору мовного профілю для ui.select."""
    options: dict[int, str] = {0: "(Без пресета)"}
    for preset in presets:
        options[preset.id] = f"{preset.name} ({preset.source_lang} -> {preset.target_lang})"
    return options


async def _invoke_refresh(callback: Callable[[], Any]) -> None:
    """Викликає синхронний або асинхронний колбек оновлення UI."""
    result = callback()
    if inspect.isawaitable(result):
        await result


def _normalize_pipeline_mode(raw: Any) -> PipelineMode:
    """Валідує та повертає допустимий режим запуску конвеєра."""
    value = str(raw or "full").strip()
    if value == "stage1":
        return "stage1"
    if value == "stage2":
        return "stage2"
    if value == "stage3":
        return "stage3"
    return "full"


def _normalize_batch_stage(raw: Any) -> BatchStage:
    """Валідує та повертає допустимий етап для Batch API."""
    value = str(raw or "stage2").strip()
    if value == "stage1":
        return "stage1"
    if value == "stage3":
        return "stage3"
    return "stage2"


def _resolve_target_chapter_ids(
    chapters: list[ChapterSummaryDTO],
    *,
    scope: str,
    selected_ids: Sequence[int],
    range_start: int,
    range_end: int,
) -> list[int]:
    """Обчислює впорядкований список ID глав відповідно до вибраного обсягу."""
    if scope == "all":
        return [chapter.id for chapter in chapters]
    if scope == "selected":
        selected_set = {int(cid) for cid in selected_ids}
        return [chapter.id for chapter in chapters if chapter.id in selected_set]
    if scope == "range":
        low = min(range_start, range_end)
        high = max(range_start, range_end)
        return [
            chapter.id
            for chapter in chapters
            if low <= chapter.chapter_number <= high
        ]
    return [chapter.id for chapter in chapters if chapter.status.value != "edited"]


def _navigate_to(target: str) -> Callable[[], None]:
    """Повертає обробник переходу на вказаний маршрут без замикання на цикл."""

    def _go() -> None:
        ui.navigate.to(target)

    return _go


def _make_unlock_handler(
    service: WorkspaceService,
    project_id: int,
    on_refresh: Callable[[], Any],
) -> Callable[[], Coroutine[Any, Any, None]]:
    """Створює асинхронний обробник ручного розблокування Circuit Breaker для проєкту."""

    async def _unlock() -> None:
        try:
            await asyncio.to_thread(service.unlock_circuit_breaker, project_id)
        except AmalgamError as exc:
            safe_notify(None, str(exc), type="negative")
            return
        safe_notify(None, "Конвеєр розблоковано", type="positive")
        try:
            await _invoke_refresh(on_refresh)
        except RuntimeError:
            return

    return _unlock


def _build_create_project_dialog(
    service: WorkspaceService,
    on_created: Callable[[], Any],
) -> Callable[[], Coroutine[Any, Any, None]]:
    """Повертає асинхронну функцію відкриття нового діалогу створення проєкту."""

    async def _open_dialog() -> None:
        try:
            presets = await asyncio.to_thread(service.list_presets)
            catalog = await asyncio.to_thread(service.list_available_models)
        except AmalgamError as exc:
            ui.notify(str(exc), type="negative")
            return

        preset_options = _preset_select_options(presets)
        default_preset = presets[0].id if presets else 0
        dialog = ui.dialog()
        is_submitting = False

        def _cleanup_dialog() -> None:
            if not dialog.is_deleted:
                dialog.delete()

        def _cancel_dialog() -> None:
            if not dialog.is_deleted:
                dialog.close()
                dialog.delete()

        dialog.on("hide", lambda _: _cleanup_dialog())

        with dialog, ui.card().classes("w-full max-w-xl p-5 gap-3"):
            ui.label("Створити проєкт перекладу").classes("text-lg font-bold")
            title_input = ui.input("Назва книги / проєкту *").classes("w-full")
            author_input = ui.input("Автор").classes("w-full")
            desc_input = ui.textarea("Короткий опис").props("rows=2").classes("w-full")
            preset_select = ui.select(
                preset_options,
                label="Мовний профіль",
                value=default_preset,
            ).classes("w-full")
            autopilot_switch = ui.switch("Автопілот конвеєра", value=True)
            initial_model_options = build_model_select_options(catalog.models)
            with ui.expansion("Моделі LLM (опціонально)", icon="tune").classes("w-full"):
                with ui.row().classes("w-full items-center justify-between gap-2 pb-1"):
                    catalog_status_label = ui.label(
                        format_model_catalog_summary(catalog)
                    ).classes("text-xs text-[var(--amalgam-text-muted)]")
                    refresh_models_btn = ui.button("Оновити з API", icon="refresh").props(
                        "outline dense size=sm"
                    )
                stage1_input = ui.select(
                    options=dict(initial_model_options),
                    label="Модель Етапу 1 (NER і саммарі)",
                    value=None,
                    clearable=True,
                    with_input=True,
                    new_value_mode="add-unique",
                ).classes("w-full")
                stage2_input = ui.select(
                    options=dict(initial_model_options),
                    label="Модель Етапу 2 (Переклад)",
                    value=None,
                    clearable=True,
                    with_input=True,
                    new_value_mode="add-unique",
                ).classes("w-full")
                stage3_input = ui.select(
                    options=dict(initial_model_options),
                    label="Модель Етапу 3 (Редактура)",
                    value=None,
                    clearable=True,
                    with_input=True,
                    new_value_mode="add-unique",
                ).classes("w-full")
                supervisor_input = ui.select(
                    options=dict(initial_model_options),
                    label="Модель AI-Супервізора",
                    value=None,
                    clearable=True,
                    with_input=True,
                    new_value_mode="add-unique",
                ).classes("w-full")

            is_refreshing_models = False

            async def _refresh_models() -> None:
                nonlocal is_refreshing_models
                if is_refreshing_models or dialog.is_deleted:
                    return
                is_refreshing_models = True
                if not refresh_models_btn.is_deleted:
                    refresh_models_btn.disable()
                try:
                    refreshed = await asyncio.to_thread(
                        service.list_available_models,
                        force_refresh=True,
                    )
                except AmalgamError as exc:
                    ui.notify(str(exc), type="negative")
                    return
                finally:
                    is_refreshing_models = False
                    if not refresh_models_btn.is_deleted:
                        refresh_models_btn.enable()

                if dialog.is_deleted:
                    return
                for sel in (stage1_input, stage2_input, stage3_input, supervisor_input):
                    if sel.is_deleted:
                        continue
                    current_val = str(sel.value or "").strip()
                    sel.set_options(
                        build_model_select_options(refreshed.models, current_val),
                        value=current_val or None,
                    )
                if not catalog_status_label.is_deleted:
                    catalog_status_label.text = format_model_catalog_summary(refreshed)
                ui.notify(f"Завантажено моделей з API: {len(refreshed.models)}", type="positive")

            refresh_models_btn.on_click(_refresh_models)

            with ui.row().classes("w-full justify-end gap-2 pt-2"):
                cancel_btn = ui.button("Скасувати", on_click=_cancel_dialog).props("flat")
                submit_btn = ui.button("Створити проєкт", icon="add")

            async def _submit() -> None:
                nonlocal is_submitting
                if is_submitting or dialog.is_deleted:
                    return

                preset_val = preset_select.value
                preset_id = None if preset_val in (None, 0, "0", "") else int(preset_val)
                title = str(title_input.value or "")
                author = str(author_input.value or "")
                description = str(desc_input.value or "")
                autopilot_mode = bool(autopilot_switch.value)
                stage1_model = str(stage1_input.value or "")
                stage2_model = str(stage2_input.value or "")
                stage3_model = str(stage3_input.value or "")
                supervisor_model = str(supervisor_input.value or "")

                is_submitting = True
                if not submit_btn.is_deleted:
                    submit_btn.disable()
                if not cancel_btn.is_deleted:
                    cancel_btn.disable()
                try:
                    await asyncio.to_thread(
                        service.create_project,
                        title=title,
                        author=author,
                        description=description,
                        language_preset_id=preset_id,
                        autopilot_mode=autopilot_mode,
                        stage1_model=stage1_model,
                        stage2_model=stage2_model,
                        stage3_model=stage3_model,
                        supervisor_model=supervisor_model,
                    )
                except AmalgamError as exc:
                    ui.notify(str(exc), type="negative")
                    return
                finally:
                    is_submitting = False
                    if not submit_btn.is_deleted:
                        submit_btn.enable()
                    if not cancel_btn.is_deleted:
                        cancel_btn.enable()

                if not dialog.is_deleted:
                    dialog.close()
                    dialog.delete()
                ui.notify("Проєкт створено", type="positive")
                await _invoke_refresh(on_created)

            submit_btn.on_click(_submit)

        dialog.open()

    return _open_dialog


def _render_project_card(
    service: WorkspaceService,
    card: ProjectCardDTO,
    on_refresh: Callable[[], Any],
) -> None:
    """Рендерить зведену картку проєкту з прогресом, витратами та швидкими діями."""
    if card.circuit_breaker_tripped:
        render_circuit_breaker_banner(
            project_title=card.title,
            on_unlock=_make_unlock_handler(service, card.id, on_refresh),
        )

    with ui.card().classes("amalgam-card w-full p-4 gap-3"):
        _render_card_header(card)
        with ui.column().classes("w-full gap-1"):
            ui.linear_progress(value=card.progress_ratio, show_value=False).classes("w-full")
            ui.label(
                f"Редаговано {card.edited_chapters}/{card.total_chapters} глав "
                f"(помилок: {card.error_chapters})"
            ).classes("text-sm")
        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap text-sm"):
            ui.label(
                f"вх: {card.total_input_tokens:,} | кеш: {card.total_cached_tokens:,} "
                f"| вих: {card.total_output_tokens:,}"
            ).classes("text-[var(--amalgam-text-muted)]")
            ui.label(f"${card.total_cost_usd:.4f}").classes("font-semibold")
        _render_card_actions(card.id)


def _render_card_header(card: ProjectCardDTO) -> None:
    """Відображає заголовок, автора, профіль та статус-бейджі картки проєкту."""
    author_text = card.author or "Автор не вказаний"
    with ui.row().classes("w-full items-start justify-between gap-3 flex-wrap"):
        with ui.column().classes("gap-1 flex-1 min-w-[220px]"):
            ui.link(card.title, target=f"/project/{card.id}").classes(
                "text-lg font-bold no-underline text-current hover:underline"
            )
            ui.label(f"{author_text} | Профіль: {card.preset_name}").classes(
                "text-sm text-[var(--amalgam-text-muted)]"
            )
        with ui.row().classes("items-center gap-2 flex-wrap"):
            if card.autopilot_mode:
                _render_badge(
                    icon="smart_toy",
                    text="Автопілот",
                    badge_cls="amalgam-badge-edited",
                )
            else:
                _render_badge(
                    icon="tune",
                    text="Напівавтомат",
                    badge_cls="amalgam-badge-extracted",
                )
            if card.active_batches > 0:
                _render_badge(
                    icon="sync",
                    text=f"Активні пакети: {card.active_batches}",
                    badge_cls="amalgam-badge-translated",
                )
            if card.unresolved_critical_events > 0:
                _render_badge(
                    icon="warning",
                    text=f"Критичні події: {card.unresolved_critical_events}",
                    badge_cls="amalgam-badge-error",
                )


def _render_card_actions(project_id: int) -> None:
    """Рендерить панель швидких переходів для картки проєкту."""
    with ui.row().classes("w-full items-center gap-2 flex-wrap pt-1"):
        ui.button(
            "Відкрити огляд",
            icon="auto_stories",
            on_click=_navigate_to(f"/project/{project_id}"),
        )
        ui.button(
            "Читалка",
            icon="translate",
            on_click=_navigate_to(f"/project/{project_id}/reader"),
        ).props("outline")
        ui.button(
            "Глосарій",
            icon="menu_open",
            on_click=_navigate_to(f"/project/{project_id}/glossary"),
        ).props("outline")
        ui.button(
            "Імпорт / Експорт",
            icon="upload_file",
            on_click=_navigate_to(f"/project/{project_id}/import"),
        ).props("outline")
        ui.button(
            "Налаштування",
            icon="settings",
            on_click=_navigate_to(f"/project/{project_id}/settings"),
        ).props("outline")


def _render_project_summary_row(card: ProjectCardDTO) -> None:
    """Рендерить рядок ключових показників проєкту на сторінці огляду."""
    mode_label = "Автопілот" if card.autopilot_mode else "Напівавтомат"
    with ui.row().classes("w-full gap-3 flex-wrap"):
        _render_stat_box(
            label="Прогрес глав",
            value=f"{card.edited_chapters}/{card.total_chapters}",
            hint=f"Чорновиків: {card.translated_chapters} | Помилок: {card.error_chapters}",
        )
        _render_stat_box(
            label="Режим і профіль",
            value=mode_label,
            hint=f"Профіль: {card.preset_name}",
        )
        _render_stat_box(
            label="Використання токенів",
            value=f"{card.total_input_tokens:,} вх",
            hint=f"кеш: {card.total_cached_tokens:,} | вих: {card.total_output_tokens:,}",
        )
        _render_stat_box(
            label="Загальні витрати",
            value=f"${card.total_cost_usd:.4f}",
            hint=(
                f"Активних пакетів: {card.active_batches} | "
                f"Критичних подій: {card.unresolved_critical_events}"
            ),
        )


def _render_stat_box(*, label: str, value: str, hint: str) -> None:
    """Відображає компактну картку метрики проєкту."""
    with ui.card().classes("amalgam-card !min-h-0 flex-1 min-w-[200px] p-3 gap-1"):
        ui.label(label).classes("text-xs uppercase tracking-wide text-[var(--amalgam-text-muted)]")
        ui.label(value).classes("text-xl font-bold")
        ui.label(hint).classes("text-xs text-[var(--amalgam-text-muted)]")


def _summarize_chapters_caption(chapters: list[ChapterSummaryDTO]) -> str:
    """Формує коротке зведення статусів глав для згорнутого списку."""
    edited_count = sum(1 for ch in chapters if ch.status == ChapterStatus.EDITED)
    draft_count = sum(1 for ch in chapters if ch.status == ChapterStatus.TRANSLATED)
    error_count = sum(1 for ch in chapters if ch.status == ChapterStatus.ERROR)
    return (
        f"Редаговано: {edited_count} · "
        f"Чорновиків: {draft_count} · "
        f"Помилок: {error_count}"
    )


def _render_chapter_row(project_id: int, chapter: ChapterSummaryDTO) -> None:
    """Рендерить компактний однорядковий елемент глави з переходом до читалки."""
    status_label, status_icon, status_cls = status_badge_meta(chapter.status)
    reader_url = f"/project/{project_id}/reader/{chapter.id}"
    chapter_title = chapter.title or "Без назви"
    row_cls = (
        "w-full items-center justify-between gap-2 flex-nowrap px-3 py-1.5 rounded-md "
        "bg-[var(--amalgam-surface-alt)] border border-[var(--amalgam-border-subtle)] text-sm"
    )
    with ui.row().classes(row_cls):
        with ui.row().classes("items-center gap-2 min-w-0 flex-1 flex-nowrap"):
            ui.label(f"#{chapter.chapter_number}").classes(
                "font-mono text-xs text-[var(--amalgam-text-muted)] shrink-0 min-w-[34px]"
            )
            ui.link(
                chapter_title,
                target=reader_url,
            ).classes("truncate text-sm font-medium no-underline text-current hover:underline")
        with ui.row().classes("items-center gap-2 shrink-0 flex-nowrap"):
            _render_badge(icon=status_icon, text=status_label, badge_cls=status_cls)
            if chapter.is_manually_edited:
                _render_badge(
                    icon="lock",
                    text="Ручна правка",
                    badge_cls="amalgam-badge-translated",
                )
            ui.label(f"{chapter.char_count:,} симв.").classes(
                "text-xs text-[var(--amalgam-text-muted)] whitespace-nowrap"
            )
            ui.button(
                icon="open_in_new",
                on_click=_navigate_to(reader_url),
            ).props('flat round dense size=sm aria-label="Відкрити главу"').tooltip(
                "Відкрити в читалці"
            )


def _render_missing_project_card(message: str) -> None:
    """Відображає дружню картку помилки, якщо проєкт не знайдено."""
    with ui.card().classes("amalgam-card w-full max-w-xl p-5 gap-3"):
        with ui.row().classes("items-center gap-2 text-[var(--amalgam-critical-text)]"):
            ui.icon("error", size="24px")
            ui.label("Не вдалося завантажити проєкт").classes("text-lg font-bold")
        ui.label(message).classes("text-sm")
        ui.button(
            "Повернутися до дашборду",
            icon="arrow_back",
            on_click=_navigate_to("/"),
        )


async def _render_dashboard_view(service: WorkspaceService) -> None:
    """Рендерить головну сторінку дашборду зі списком проєктів і діалогом створення."""
    build_page_shell(page_title="Дашборд проєктів", active_nav="dashboard")
    open_create_dialog = _build_create_project_dialog(
        service,
        on_created=lambda: render_projects.refresh(),
    )

    with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap mb-4"):
        ui.label(
            "Керуйте книгами, відстежуйте прогрес конвеєра та витрати токенів."
        ).classes("text-sm text-[var(--amalgam-text-muted)]")
        ui.button("Створити проєкт", icon="add", on_click=open_create_dialog)

    @ui.refreshable
    async def render_projects() -> None:
        cards = await asyncio.to_thread(service.list_project_cards)
        if not cards:
            render_empty_state(
                icon="auto_stories",
                title="Проєктів ще немає",
                subtitle="Створіть перший проєкт перекладу та завантажте текст книги.",
                action_label="Створити проєкт",
                on_action=open_create_dialog,
            )
            return
        with ui.column().classes("w-full gap-4"):
            for card in cards:
                _render_project_card(service, card, render_projects.refresh)

    await render_projects()


async def _render_project_overview_view(service: WorkspaceService, project_id: int) -> None:
    """Рендерить сторінку огляду конкретного проєкту, запуску перекладу та списку глав."""
    try:
        initial_card = await asyncio.to_thread(service.get_project_card, project_id)
    except AmalgamError as exc:
        clear_pinned_project_if_matches(project_id)
        build_page_shell(page_title="Проєкт не знайдено", active_nav="project")
        _render_missing_project_card(str(exc))
        return

    build_page_shell(
        page_title=initial_card.title,
        active_nav="project",
        project_id=initial_card.id,
        project_title=initial_card.title,
    )

    @ui.refreshable
    async def render_overview() -> None:
        card = await asyncio.to_thread(service.get_project_card, project_id)
        chapters = await asyncio.to_thread(service.list_chapters, project_id)
        with ui.column().classes("w-full gap-4"):
            if card.circuit_breaker_tripped:
                render_circuit_breaker_banner(
                    project_title=card.title,
                    on_unlock=_make_unlock_handler(service, card.id, render_overview.refresh),
                )
            _render_project_summary_row(card)
            if chapters:
                _render_pipeline_controls_section(
                    service,
                    card,
                    chapters,
                    on_refresh=render_overview.refresh,
                )
            _render_chapters_section(project_id, chapters)

    await render_overview()


def register_dashboard_page(service: WorkspaceService) -> None:
    """Реєструє маршрути дашборду проєктів та сторінки огляду проєкту."""

    @ui.page("/")
    async def dashboard_page() -> None:
        await _render_dashboard_view(service)

    @ui.page("/project/{project_id}")
    async def project_overview_page(project_id: int) -> None:
        await _render_project_overview_view(service, project_id)


def _render_chapter_scope_picker(
    chapters: list[ChapterSummaryDTO],
) -> Callable[[], list[int]]:
    """Рендерить селектор обсягу глав (неперекладені / вибрані / діапазон / усі)."""
    chapter_numbers = [chapter.chapter_number for chapter in chapters]
    min_num = min(chapter_numbers)
    max_num = max(chapter_numbers)
    chapter_options = {
        chapter.id: f"Глава {chapter.chapter_number}. {chapter.title or 'Без назви'}"
        for chapter in chapters
    }

    scope_select = ui.select(
        _CHAPTER_SCOPES,
        label="Обсяг глав",
        value="untranslated",
    ).classes("w-full")

    selected_select = ui.select(
        chapter_options,
        label="Виберіть конкретні глави",
        multiple=True,
        value=[],
    ).props("use-chips clearable").classes("w-full")
    selected_select.bind_visibility_from(scope_select, "value", value="selected")

    with ui.row().classes("w-full gap-3 flex-wrap") as range_row:
        range_from = ui.number(
            "Від глави",
            value=min_num,
            min=min_num,
            max=max_num,
            precision=0,
        ).classes("flex-1 min-w-[140px]")
        range_to = ui.number(
            "До глави",
            value=max_num,
            min=min_num,
            max=max_num,
            precision=0,
        ).classes("flex-1 min-w-[140px]")
    range_row.bind_visibility_from(scope_select, "value", value="range")

    def _current_target_ids() -> list[int]:
        raw_selected = selected_select.value
        selected_ids = (
            [int(item) for item in raw_selected]
            if isinstance(raw_selected, (list, tuple, set))
            else []
        )
        start_val = int(range_from.value) if range_from.value is not None else min_num
        end_val = int(range_to.value) if range_to.value is not None else max_num
        return _resolve_target_chapter_ids(
            chapters,
            scope=str(scope_select.value or "untranslated"),
            selected_ids=selected_ids,
            range_start=start_val,
            range_end=end_val,
        )

    scope_count_label = ui.label("").classes(
        "text-sm font-medium text-[var(--amalgam-text-muted)]"
    )

    def _update_scope_summary(*_: Any) -> None:
        if not scope_count_label.is_deleted:
            scope_count_label.set_text(f"Обрано глав до запуску: {len(_current_target_ids())}")

    _update_scope_summary()
    scope_select.on_value_change(_update_scope_summary)
    selected_select.on_value_change(_update_scope_summary)
    range_from.on_value_change(_update_scope_summary)
    range_to.on_value_change(_update_scope_summary)
    return _current_target_ids


def _render_pipeline_controls_section(
    service: WorkspaceService,
    card: ProjectCardDTO,
    chapters: list[ChapterSummaryDTO],
    on_refresh: Callable[[], Any],
) -> None:
    """Рендерить панель «Запуск перекладу» для Realtime-конвеєра та Batch API."""
    with ui.card().classes("amalgam-card !min-h-0 w-full p-5 gap-4"):
        with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("play_circle", size="22px")
                ui.label("Запуск перекладу").classes("text-lg font-semibold")
            if card.autopilot_mode:
                _render_badge(
                    icon="smart_toy",
                    text="Автопілот увімкнено",
                    badge_cls="amalgam-badge-edited",
                )
            else:
                _render_badge(
                    icon="tune",
                    text="Напівавтомат (пауза перед редакцією)",
                    badge_cls="amalgam-badge-extracted",
                )

        autopilot_hint = (
            "Автопілот: глави проходять Етапи 1-3 без зупинки, якщо немає критичних прапорців."
            if card.autopilot_mode
            else "Напівавтомат: після Етапу 2 конвеєр призупиняється для перевірки чорновика."
        )
        ui.label(autopilot_hint).classes("text-sm text-[var(--amalgam-text-muted)]")
        get_target_ids = _render_chapter_scope_picker(chapters)

        with ui.grid(columns=2).classes("w-full gap-4"):
            with ui.column().classes(
                "gap-3 p-4 rounded-lg border border-[var(--amalgam-border-subtle)]"
            ):
                ui.label("Realtime-запуск").classes("font-semibold text-base")
                mode_select = ui.select(
                    _PIPELINE_MODES,
                    label="Режим конвеєра",
                    value="full",
                ).classes("w-full")
                force_checkbox = ui.checkbox(
                    "Перезаписати вручну відредаговані глави",
                    value=False,
                )
                realtime_btn = ui.button("Запустити Realtime", icon="play_arrow").classes(
                    "w-full min-h-[40px]"
                )

            with ui.column().classes(
                "gap-3 p-4 rounded-lg border border-[var(--amalgam-border-subtle)]"
            ):
                ui.label("Пакетний режим (Batch API)").classes("font-semibold text-base")
                provider_select = ui.select(
                    _BATCH_PROVIDERS,
                    label="Провайдер Batch",
                    value="gemini",
                ).classes("w-full")
                batch_stage_select = ui.select(
                    _BATCH_STAGES,
                    label="Етап пакетної обробки",
                    value="stage2",
                ).classes("w-full")
                batch_btn = ui.button(
                    "Відправити в Batch (50% економії)",
                    icon="cloud_upload",
                ).props("outline").classes("w-full min-h-[40px]")

        with ui.row().classes("items-center gap-2") as status_row:
            ui.spinner(size="sm")
            status_label = ui.label("").classes("text-sm text-[var(--amalgam-text-muted)]")
        status_row.set_visibility(False)

        is_running = False

        def _set_running_state(running: bool, message: str = "") -> None:
            nonlocal is_running
            is_running = running
            if not status_row.is_deleted:
                status_row.set_visibility(running)
            if not status_label.is_deleted:
                status_label.set_text(message)
            for btn in (realtime_btn, batch_btn):
                if not btn.is_deleted:
                    if running:
                        btn.disable()
                    else:
                        btn.enable()

        async def _run_realtime() -> None:
            if is_running:
                return
            target_ids = get_target_ids()
            if not target_ids:
                ui.notify("Немає глав у вибраному обсязі для запуску.", type="warning")
                return

            selected_mode = _normalize_pipeline_mode(mode_select.value)
            force_overwrite = bool(force_checkbox.value)
            _set_running_state(True, f"Виконання Realtime ({len(target_ids)} гл.)...")
            try:
                results = await asyncio.to_thread(
                    service.run_chapters_pipeline,
                    card.id,
                    target_ids,
                    mode=selected_mode,
                    force_overwrite=force_overwrite,
                )
            except CircuitBreakerError as exc:
                safe_notify(status_row, f"Аварійна зупинка конвеєра: {exc}", type="negative")
                if not status_row.is_deleted:
                    await _invoke_refresh(on_refresh)
                return
            except SafetyRefusalError as exc:
                safe_notify(
                    status_row,
                    f"Зупинка фільтром безпеки ({exc.model_name}, {exc.finish_reason}): {exc}",
                    type="negative",
                )
                if not status_row.is_deleted:
                    await _invoke_refresh(on_refresh)
                return
            except AmalgamError as exc:
                safe_notify(status_row, str(exc), type="negative")
                if not status_row.is_deleted:
                    await _invoke_refresh(on_refresh)
                return
            finally:
                _set_running_state(False)

            flags_count = sum(len(item.flags) for item in results)
            paused_count = sum(1 for item in results if item.paused_for_review)
            summary_msg = (
                f"Оброблено глав: {len(results)} | "
                f"Прапорців: {flags_count} | На перевірці: {paused_count}"
            )
            safe_notify(
                status_row,
                summary_msg,
                type="warning" if paused_count > 0 else "positive",
            )
            skipped_manual = int(getattr(service, "last_bulk_skipped_manual_count", 0))
            if skipped_manual > 0:
                safe_notify(
                    status_row,
                    f"Пропущено вручну відредагованих глав (збережено правки): {skipped_manual}.",
                    type="info",
                )
            if not status_row.is_deleted:
                await _invoke_refresh(on_refresh)

        async def _submit_batch() -> None:
            if is_running:
                return
            target_ids = get_target_ids()
            if not target_ids:
                safe_notify(status_row, "Немає глав у вибраному обсязі для Batch.", type="warning")
                return

            provider = str(provider_select.value or "gemini")
            stage = _normalize_batch_stage(batch_stage_select.value)
            _set_running_state(True, f"Відправлення Batch ({len(target_ids)} гл.)...")
            try:
                job = await asyncio.to_thread(
                    service.submit_batch_job,
                    card.id,
                    provider=provider,
                    stage=stage,
                    chapter_ids=target_ids,
                )
            except AmalgamError as exc:
                safe_notify(status_row, str(exc), type="negative")
                if not status_row.is_deleted:
                    await _invoke_refresh(on_refresh)
                return
            finally:
                _set_running_state(False)

            safe_notify(
                status_row,
                f"Batch-завдання #{job.id} створено (статус: {job.status}, "
                f"глав: {len(job.chapter_ids)})",
                type="positive",
            )
            if not status_row.is_deleted:
                await _invoke_refresh(on_refresh)

        realtime_btn.on_click(_run_realtime)
        batch_btn.on_click(_submit_batch)


def _render_chapters_section(project_id: int, chapters: list[ChapterSummaryDTO]) -> None:
    """Рендерить компактний згортаний список глав або порожній стан із переходом до імпорту."""
    if not chapters:
        render_empty_state(
            icon="upload_file",
            title="Глав ще немає",
            subtitle=(
                "Імпортуйте текст книги (.txt, .md, .fb2 або .epub), "
                "щоб розпочати обробку глав."
            ),
            action_label="Перейти до імпорту",
            on_action=_navigate_to(f"/project/{project_id}/import"),
        )
        return

    page_state: dict[str, int] = {"page": 1}

    with (
        ui.card().classes("amalgam-card !min-h-0 w-full p-0 overflow-hidden"),
        ui.expansion(
            text=f"Список глав ({len(chapters)})",
            caption=_summarize_chapters_caption(chapters),
            icon="format_list_numbered",
            value=False,
        ).classes("w-full"),
    ):
        @ui.refreshable
        def chapters_list_body() -> None:
            page_chapters, safe_page, total_pages = paginate_items(
                chapters,
                page_state["page"],
                DEFAULT_PAGE_SIZE,
            )
            page_state["page"] = safe_page
            with ui.column().classes("w-full gap-1 max-h-[380px] overflow-y-auto px-3 pb-2 pt-1"):
                for chapter in page_chapters:
                    _render_chapter_row(project_id, chapter)

            def _on_page_change(next_page: int) -> None:
                page_state["page"] = next_page
                chapters_list_body.refresh()

            render_pagination_controls(
                current_page=safe_page,
                total_pages=total_pages,
                total_items=len(chapters),
                on_page_change=_on_page_change,
            )

        chapters_list_body()


__all__: list[str] = ["register_dashboard_page"]
