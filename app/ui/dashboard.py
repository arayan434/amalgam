"""Екрани дашборду проєктів та детального огляду книги в NiceGUI."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nicegui import ui

from app.core.exceptions import AmalgamError
from app.services.workspace_service import (
    ChapterSummaryDTO,
    PresetDTO,
    ProjectCardDTO,
    WorkspaceService,
)
from app.ui.theme import (
    build_page_shell,
    render_circuit_breaker_banner,
    render_empty_state,
    status_badge_meta,
)


def _render_badge(*, icon: str, text: str, badge_cls: str) -> None:
    """Рендерить доступний бейдж із Material-іконкою та текстом."""
    with ui.element("span").classes(f"amalgam-badge {badge_cls}"):
        ui.icon(icon, size="15px")
        ui.label(text)


def _preset_select_options(presets: list[PresetDTO]) -> dict[int, str]:
    """Формує словник варіантів вибору мовного профілю для ui.select."""
    options: dict[int, str] = {0: "Не вказано"}
    for preset in presets:
        options[preset.id] = f"{preset.name} ({preset.source_lang} -> {preset.target_lang})"
    return options


def _navigate_to(target: str) -> Callable[[], None]:
    """Повертає обробник переходу на вказаний маршрут без замикання на цикл."""

    def _go() -> None:
        ui.navigate.to(target)

    return _go


def _make_unlock_handler(
    service: WorkspaceService,
    project_id: int,
    on_refresh: Callable[[], Any],
) -> Callable[[], None]:
    """Створює обробник ручного розблокування Circuit Breaker для проєкту."""

    def _unlock() -> None:
        try:
            service.unlock_circuit_breaker(project_id)
        except AmalgamError as exc:
            ui.notify(str(exc), type="negative")
            return
        ui.notify("Конвеєр розблоковано", type="positive")
        on_refresh()

    return _unlock


def _reset_create_dialog(
    service: WorkspaceService,
    fields: dict[str, Any],
) -> None:
    """Скидає поля діалогу створення проєкту та оновлює список профілів."""
    presets = service.list_presets()
    preset_select: ui.select = fields["preset"]
    preset_select.options = _preset_select_options(presets)
    preset_select.value = presets[0].id if presets else 0
    preset_select.update()
    fields["title"].value = ""
    fields["author"].value = ""
    fields["description"].value = ""
    fields["autopilot"].value = True
    fields["stage1"].value = ""
    fields["stage2"].value = ""
    fields["stage3"].value = ""
    fields["supervisor"].value = ""


def _submit_create_project(
    service: WorkspaceService,
    fields: dict[str, Any],
    dialog: ui.dialog,
    on_created: Callable[[], Any],
) -> None:
    """Валідує форму та створює новий проєкт через WorkspaceService."""
    preset_val = fields["preset"].value
    preset_id = None if preset_val in (None, 0) else int(preset_val)
    try:
        service.create_project(
            title=str(fields["title"].value or ""),
            author=str(fields["author"].value or ""),
            description=str(fields["description"].value or ""),
            language_preset_id=preset_id,
            autopilot_mode=bool(fields["autopilot"].value),
            stage1_model=str(fields["stage1"].value or ""),
            stage2_model=str(fields["stage2"].value or ""),
            stage3_model=str(fields["stage3"].value or ""),
            supervisor_model=str(fields["supervisor"].value or ""),
        )
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return
    dialog.close()
    ui.notify("Проєкт створено", type="positive")
    on_created()


def _build_create_project_dialog(
    service: WorkspaceService,
    on_created: Callable[[], Any],
) -> Callable[[], None]:
    """Створює діалог нового проєкту та повертає функцію його відкриття."""
    dialog = ui.dialog()
    with dialog, ui.card().classes("w-full max-w-xl p-5 gap-3"):
        ui.label("Створити проєкт перекладу").classes("text-lg font-bold")
        title_input = ui.input("Назва книги / проєкту *").classes("w-full")
        author_input = ui.input("Автор").classes("w-full")
        desc_input = ui.textarea("Короткий опис").props("rows=2").classes("w-full")
        preset_select = ui.select({0: "Не вказано"}, label="Мовний профіль", value=0).classes(
            "w-full"
        )
        autopilot_switch = ui.switch("Автопілот конвеєра", value=True)
        with ui.expansion("Моделі LLM (опціонально)", icon="tune").classes("w-full"):
            stage1_input = ui.input("Модель Етапу 1 (NER і саммарі)").classes("w-full")
            stage2_input = ui.input("Модель Етапу 2 (Переклад)").classes("w-full")
            stage3_input = ui.input("Модель Етапу 3 (Редактура)").classes("w-full")
            supervisor_input = ui.input("Модель AI-Супервізора").classes("w-full")

        fields: dict[str, Any] = {
            "title": title_input,
            "author": author_input,
            "description": desc_input,
            "preset": preset_select,
            "autopilot": autopilot_switch,
            "stage1": stage1_input,
            "stage2": stage2_input,
            "stage3": stage3_input,
            "supervisor": supervisor_input,
        }
        with ui.row().classes("w-full justify-end gap-2 pt-2"):
            ui.button("Скасувати", on_click=dialog.close).props("flat")
            ui.button(
                "Створити проєкт",
                icon="add",
                on_click=lambda: _submit_create_project(service, fields, dialog, on_created),
            )

    def _open_dialog() -> None:
        _reset_create_dialog(service, fields)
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


def _render_chapter_row(project_id: int, chapter: ChapterSummaryDTO) -> None:
    """Рендерить рядок глави зі статусом, блокуванням ручної правки та посиланням."""
    status_label, status_icon, status_cls = status_badge_meta(chapter.status)
    reader_url = f"/project/{project_id}/reader/{chapter.id}"
    chapter_title = chapter.title or "Без назви"
    row_cls = (
        "w-full items-center justify-between gap-3 flex-wrap px-4 py-3 rounded-lg "
        "bg-[var(--amalgam-surface)] border border-[var(--amalgam-border-subtle)]"
    )
    with ui.row().classes(row_cls):
        with ui.row().classes("items-center gap-2 flex-1 min-w-[220px]"):
            ui.link(
                f"Глава {chapter.chapter_number}. {chapter_title}",
                target=reader_url,
            ).classes("font-semibold text-base no-underline text-current hover:underline")
        with ui.row().classes("items-center gap-2 flex-wrap"):
            _render_badge(icon=status_icon, text=status_label, badge_cls=status_cls)
            if chapter.is_manually_edited:
                _render_badge(
                    icon="lock",
                    text="Ручна правка",
                    badge_cls="amalgam-badge-translated",
                )
            ui.label(f"{chapter.char_count:,} симв.").classes(
                "text-sm text-[var(--amalgam-text-muted)]"
            )
            ui.button("Читати", icon="translate", on_click=_navigate_to(reader_url)).props(
                "flat dense"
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


def _render_dashboard_view(service: WorkspaceService) -> None:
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
    def render_projects() -> None:
        cards = service.list_project_cards()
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

    render_projects()


def _render_project_overview_view(service: WorkspaceService, project_id: int) -> None:
    """Рендерить сторінку огляду конкретного проєкту та списку його глав."""
    try:
        initial_card = service.get_project_card(project_id)
    except AmalgamError as exc:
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
    def render_overview() -> None:
        card = service.get_project_card(project_id)
        chapters = service.list_chapters(project_id)
        with ui.column().classes("w-full gap-4"):
            if card.circuit_breaker_tripped:
                render_circuit_breaker_banner(
                    project_title=card.title,
                    on_unlock=_make_unlock_handler(service, card.id, render_overview.refresh),
                )
            _render_project_summary_row(card)
            _render_overview_actions(card.id)
            _render_chapters_section(project_id, chapters)

    render_overview()


def register_dashboard_page(service: WorkspaceService) -> None:
    """Реєструє маршрути дашборду проєктів та сторінки огляду проєкту."""

    @ui.page("/")
    def dashboard_page() -> None:
        _render_dashboard_view(service)

    @ui.page("/project/{project_id}")
    def project_overview_page(project_id: int) -> None:
        _render_project_overview_view(service, project_id)


def _render_overview_actions(project_id: int) -> None:
    """Рендерить панель навігаційних кнопок на сторінці огляду проєкту."""
    with ui.row().classes("w-full items-center gap-2 flex-wrap"):
        ui.button(
            "Читалка та редактор",
            icon="translate",
            on_click=_navigate_to(f"/project/{project_id}/reader"),
        )
        ui.button(
            "Глосарій і хронологія",
            icon="menu_open",
            on_click=_navigate_to(f"/project/{project_id}/glossary"),
        ).props("outline")
        ui.button(
            "Імпорт та експорт",
            icon="upload_file",
            on_click=_navigate_to(f"/project/{project_id}/import"),
        ).props("outline")
        ui.button(
            "Налаштування",
            icon="settings",
            on_click=_navigate_to(f"/project/{project_id}/settings"),
        ).props("outline")


def _render_chapters_section(project_id: int, chapters: list[ChapterSummaryDTO]) -> None:
    """Рендерить список глав або порожній стан із переходом до імпорту."""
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

    ui.label(f"Список глав ({len(chapters)})").classes("text-lg font-semibold")
    with ui.column().classes("w-full gap-2"):
        for chapter in chapters:
            _render_chapter_row(project_id, chapter)


__all__: list[str] = ["register_dashboard_page"]
