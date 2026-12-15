"""Екран налаштувань провайдерів, моделей проєкту, мовних профілів та аналітики."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nicegui import ui

from app.core.exceptions import AmalgamError
from app.services.workspace_service import (
    ApiKeyStatusDTO,
    PresetDTO,
    ProjectCardDTO,
    UsageSummaryDTO,
    WorkspaceService,
)
from app.ui.theme import (
    THEME_MODE_LABELS,
    build_page_shell,
    get_saved_theme_mode,
    set_saved_theme_mode,
    theme_mode_to_dark_value,
)

_NEW_PRESET_KEY: str = "__new__"


def _render_badge(*, icon: str, text: str, badge_cls: str) -> None:
    """Рендерить доступний бейдж із Material-іконкою та текстом."""
    with ui.element("span").classes(f"amalgam-badge {badge_cls}"):
        ui.icon(icon, size="15px")
        ui.label(text)


def _navigate_to(target: str) -> Callable[[], None]:
    """Повертає обробник переходу на вказаний маршрут."""

    def _go() -> None:
        ui.navigate.to(target)

    return _go


def _render_section_heading(*, icon: str, title: str) -> None:
    """Рендерить заголовок секції з Material-іконкою."""
    with ui.row().classes("items-center gap-2"):
        ui.icon(icon, size="22px")
        ui.label(title).classes("text-lg font-semibold")


def _render_api_key_row(item: ApiKeyStatusDTO) -> None:
    """Рендерить один рядок статусу API-ключа провайдера."""
    row_cls = (
        "w-full items-center justify-between gap-3 flex-wrap px-3 py-2 rounded-md "
        "border border-[var(--amalgam-border-subtle)]"
    )
    with ui.row().classes(row_cls):
        with ui.column().classes("gap-0"):
            ui.label(item.provider).classes("font-medium")
            ui.label(item.env_var).classes(
                "text-xs font-mono text-[var(--amalgam-text-muted)]"
            )
        if item.is_configured:
            _render_badge(
                icon="check_circle",
                text="Налаштовано (через .env)",
                badge_cls="amalgam-badge-edited",
            )
        else:
            _render_badge(
                icon="warning",
                text="Не задано",
                badge_cls="amalgam-badge-translated",
            )


def _render_appearance_section(dark_mode: ui.dark_mode) -> None:
    """Секція вибору та збереження теми інтерфейсу (світла / темна / системна)."""
    current_mode = get_saved_theme_mode()
    with ui.card().classes("amalgam-card !min-h-0 w-full p-5 gap-3"):
        _render_section_heading(icon="palette", title="Зовнішній вигляд")
        ui.label(
            "Вибрана тема автоматично зберігається і застосовується на всіх сторінках "
            "та після перезапуску застосунку."
        ).classes("text-sm text-[var(--amalgam-text-muted)]")

        def _on_theme_change(event: Any) -> None:
            saved = set_saved_theme_mode(str(event.value or "light"))
            dark_mode.set_value(theme_mode_to_dark_value(saved))
            ui.notify(f"Тему «{THEME_MODE_LABELS[saved]}» збережено", type="positive")

        ui.toggle(
            options=dict(THEME_MODE_LABELS),
            value=current_mode,
            on_change=_on_theme_change,
        ).props('aria-label="Режим теми інтерфейсу"')


def _render_api_keys_section(service: WorkspaceService) -> None:
    """Секція 1: безпечний статус API-ключів провайдерів без розкриття секретів."""
    statuses = service.get_api_key_statuses()
    with ui.card().classes("amalgam-card !min-h-0 w-full p-5 gap-3"):
        _render_section_heading(icon="key", title="API-ключі провайдерів")
        ui.label(
            "Ключі доступу та адреси сервісів задаються виключно у файлі .env "
            "на вашому пристрої та ніколи не зберігаються в інтерфейсі."
        ).classes("text-sm text-[var(--amalgam-text-muted)]")
        with ui.column().classes("w-full gap-2"):
            for item in statuses:
                _render_api_key_row(item)


def _preset_options_map(presets: list[PresetDTO]) -> dict[int, str]:
    """Формує опції вибору мовного профілю для форми налаштувань проєкту."""
    options: dict[int, str] = {0: "Не вказано"}
    for preset in presets:
        options[preset.id] = f"{preset.name} ({preset.source_lang} -> {preset.target_lang})"
    return options


def _render_project_models_form(service: WorkspaceService, card: ProjectCardDTO) -> None:
    """Рендерить поля моделей LLM, профілю й автопілоту для конкретного проєкту."""
    presets = service.list_presets()
    preset_options = _preset_options_map(presets)
    current_preset = (
        card.language_preset_id
        if card.language_preset_id is not None and card.language_preset_id in preset_options
        else 0
    )

    with ui.grid(columns=2).classes("w-full gap-3"):
        stage1_input = ui.input(
            "Модель Етапу 1 (NER і саммарі)",
            value=card.stage1_model,
        ).classes("w-full")
        stage2_input = ui.input(
            "Модель Етапу 2 (Переклад)",
            value=card.stage2_model,
        ).classes("w-full")
        stage3_input = ui.input(
            "Модель Етапу 3 (Редактура)",
            value=card.stage3_model,
        ).classes("w-full")
        supervisor_input = ui.input(
            "Модель AI-Супервізора",
            value=card.supervisor_model,
        ).classes("w-full")

    preset_select = ui.select(
        preset_options,
        label="Мовний профіль",
        value=current_preset,
    ).classes("w-full")
    autopilot_switch = ui.switch("Автопілот конвеєра", value=card.autopilot_mode)

    def _save_project() -> None:
        preset_val = preset_select.value
        selected_preset_id = None if preset_val in (None, 0) else int(preset_val)
        try:
            service.update_project_settings(
                card.id,
                language_preset_id=selected_preset_id,
                autopilot_mode=bool(autopilot_switch.value),
                stage1_model=str(stage1_input.value or ""),
                stage2_model=str(stage2_input.value or ""),
                stage3_model=str(stage3_input.value or ""),
                supervisor_model=str(supervisor_input.value or ""),
            )
        except AmalgamError as exc:
            ui.notify(str(exc), type="negative")
            return
        ui.notify("Налаштування проєкту збережено", type="positive")

    with ui.row().classes("w-full justify-end pt-1"):
        ui.button("Зберегти налаштування проєкту", icon="save", on_click=_save_project)


def _render_project_models_section(
    service: WorkspaceService,
    project_id: int | None,
) -> None:
    """Секція 2: призначення моделей LLM, профілю та режиму автопілоту."""
    with ui.card().classes("amalgam-card !min-h-0 w-full p-5 gap-3"):
        _render_section_heading(icon="tune", title="Призначення моделей та режим проєкту")
        if project_id is not None:
            _render_project_models_form(service, service.get_project_card(project_id))
            return

        cards = service.list_project_cards()
        if not cards:
            ui.label(
                "Проєктів ще немає. Створіть перший проєкт на дашборді, "
                "щоб налаштувати моделі LLM."
            ).classes("text-sm text-[var(--amalgam-text-muted)]")
            ui.button("Перейти до дашборду", icon="dashboard", on_click=_navigate_to("/"))
            return

        project_options = {c.id: c.title for c in cards}

        @ui.refreshable
        def render_selected_form(selected_id: int) -> None:
            _render_project_models_form(service, service.get_project_card(selected_id))

        project_select = ui.select(
            project_options,
            label="Виберіть проєкт",
            value=cards[0].id,
            on_change=lambda evt: render_selected_form.refresh(int(evt.value)),
        ).classes("w-full")
        render_selected_form(int(project_select.value))


def _preset_selector_options(presets: list[PresetDTO]) -> dict[str, str]:
    """Формує словник існуючих мовних профілів + пункт створення нового."""
    options: dict[str, str] = {_NEW_PRESET_KEY: "Створити новий мовний профіль"}
    for preset in presets:
        tag = "користувацький" if preset.is_custom else "вбудований"
        options[preset.code] = f"{preset.name} ({preset.code}, {tag})"
    return options


def _apply_preset_to_inputs(
    preset: PresetDTO | None,
    inputs: dict[str, ui.input | ui.textarea],
) -> None:
    """Заповнює поля редактора даними вибраного мовного профілю або очищує їх."""
    inputs["code"].value = preset.code if preset else ""
    inputs["name"].value = preset.name if preset else ""
    inputs["source"].value = preset.source_lang if preset else ""
    inputs["target"].value = preset.target_lang if preset else ""
    inputs["translit"].value = preset.transliteration_rules if preset else ""
    inputs["stage1"].value = preset.stage1_prompt if preset else ""
    inputs["stage2"].value = preset.stage2_prompt if preset else ""
    inputs["stage3"].value = preset.stage3_prompt if preset else ""


def _save_preset_from_inputs(
    service: WorkspaceService,
    inputs: dict[str, ui.input | ui.textarea],
    preset_select: ui.select,
    presets_by_code: dict[str, PresetDTO],
    on_preset_saved: Callable[[], Any],
) -> None:
    """Зберігає користувацький мовний профіль і оновлює список профілів у UI."""
    try:
        saved = service.save_custom_preset(
            code=str(inputs["code"].value or ""),
            name=str(inputs["name"].value or ""),
            source_lang=str(inputs["source"].value or ""),
            target_lang=str(inputs["target"].value or ""),
            transliteration_rules=str(inputs["translit"].value or ""),
            stage1_prompt=str(inputs["stage1"].value or ""),
            stage2_prompt=str(inputs["stage2"].value or ""),
            stage3_prompt=str(inputs["stage3"].value or ""),
        )
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return
    refreshed = service.list_presets()
    presets_by_code.clear()
    presets_by_code.update({p.code: p for p in refreshed})
    preset_select.options = _preset_selector_options(refreshed)
    preset_select.value = saved.code
    preset_select.update()
    ui.notify("Мовний профіль збережено", type="positive")
    on_preset_saved()


def _render_preset_editor_section(
    service: WorkspaceService,
    on_preset_saved: Callable[[], Any],
) -> None:
    """Секція 3: редактор існуючих та користувацьких мовних профілів."""
    with ui.card().classes("amalgam-card !min-h-0 w-full p-5 gap-3"):
        _render_section_heading(icon="language", title="Редактор мовних профілів")
        presets = service.list_presets()
        presets_by_code: dict[str, PresetDTO] = {p.code: p for p in presets}

        preset_select = ui.select(
            _preset_selector_options(presets),
            label="Виберіть профіль для редагування або створіть новий",
            value=_NEW_PRESET_KEY,
        ).classes("w-full")

        with ui.grid(columns=2).classes("w-full gap-3"):
            code_input = ui.input("Код профілю * (напр. ja-uk-custom)").classes("w-full")
            name_input = ui.input("Назва профілю *").classes("w-full")
            source_input = ui.input("Мова оригіналу").classes("w-full")
            target_input = ui.input("Мова перекладу").classes("w-full")

        translit_input = ui.textarea("Правила транслітерації").props("rows=3").classes("w-full")
        stage1_input = (
            ui.textarea("Промпт Етапу 1 (NER і саммарі)").props("rows=3").classes("w-full")
        )
        stage2_input = ui.textarea("Промпт Етапу 2 (Переклад)").props("rows=4").classes("w-full")
        stage3_input = ui.textarea("Промпт Етапу 3 (Редактура)").props("rows=4").classes("w-full")
        inputs: dict[str, ui.input | ui.textarea] = {
            "code": code_input,
            "name": name_input,
            "source": source_input,
            "target": target_input,
            "translit": translit_input,
            "stage1": stage1_input,
            "stage2": stage2_input,
            "stage3": stage3_input,
        }

        preset_select.on_value_change(
            lambda evt: _apply_preset_to_inputs(
                presets_by_code.get(str(evt.value or _NEW_PRESET_KEY)),
                inputs,
            )
        )
        with ui.row().classes("w-full justify-end pt-1"):
            ui.button(
                "Зберегти мовний профіль",
                icon="save",
                on_click=lambda: _save_preset_from_inputs(
                    service, inputs, preset_select, presets_by_code, on_preset_saved
                ),
            )


def _render_kpi_card(*, label: str, value: str) -> None:
    """Рендерить компактну KPI-картку статистики використання LLM."""
    with ui.card().classes("amalgam-card !min-h-0 flex-1 min-w-[160px] p-3 gap-1"):
        ui.label(label).classes("text-xs uppercase tracking-wide text-[var(--amalgam-text-muted)]")
        ui.label(value).classes("text-xl font-bold")


def _build_usage_table_rows(summary: UsageSummaryDTO) -> list[dict[str, str | int]]:
    """Перетворює агрегацію за етапами у рядки таблиці NiceGUI."""
    rows: list[dict[str, str | int]] = []
    for stage_name, stats in sorted(summary.by_stage.items()):
        rows.append(
            {
                "stage": stage_name,
                "calls": int(stats.get("calls", 0)),
                "input_tokens": f"{int(stats.get('input_tokens', 0)):,}",
                "cached_tokens": f"{int(stats.get('cached_tokens', 0)):,}",
                "output_tokens": f"{int(stats.get('output_tokens', 0)):,}",
                "cost_usd": f"${float(stats.get('cost_usd', 0.0)):.4f}",
            }
        )
    return rows


def _render_usage_analytics_section(
    service: WorkspaceService,
    project_id: int | None,
) -> None:
    """Секція 4: KPI-метрики токенів, частки кешування та таблиця витрат за етапами."""
    summary = service.get_usage_summary(project_id=project_id)
    scope_hint = (
        "Статистика поточного проєкту."
        if project_id is not None
        else "Сумарна статистика за всіма проєктами."
    )
    with ui.card().classes("amalgam-card !min-h-0 w-full p-5 gap-3"):
        _render_section_heading(icon="analytics", title="Аналітика токенів та витрат")
        ui.label(scope_hint).classes("text-sm text-[var(--amalgam-text-muted)]")
        with ui.row().classes("w-full gap-3 flex-wrap"):
            _render_kpi_card(label="Вхідні токени", value=f"{summary.total_input_tokens:,}")
            _render_kpi_card(label="Кешовані токени", value=f"{summary.total_cached_tokens:,}")
            _render_kpi_card(label="Частка кешу", value=f"{summary.cache_hit_ratio * 100:.1f}%")
            _render_kpi_card(label="Вихідні токени", value=f"{summary.total_output_tokens:,}")
            _render_kpi_card(label="Витрати (USD)", value=f"${summary.total_cost_usd:.4f}")

        columns = [
            {"name": "stage", "label": "Етап", "field": "stage", "align": "left"},
            {"name": "calls", "label": "Викликів", "field": "calls", "align": "right"},
            {"name": "input_tokens", "label": "Вхідні", "field": "input_tokens", "align": "right"},
            {
                "name": "cached_tokens",
                "label": "Кешовані",
                "field": "cached_tokens",
                "align": "right",
            },
            {
                "name": "output_tokens",
                "label": "Вихідні",
                "field": "output_tokens",
                "align": "right",
            },
            {"name": "cost_usd", "label": "Витрати (USD)", "field": "cost_usd", "align": "right"},
        ]
        rows = _build_usage_table_rows(summary)
        ui.table(columns=columns, rows=rows, row_key="stage").classes("w-full")
        if not rows:
            ui.label("Деталізація за етапами з'явиться після перших викликів LLM.").classes(
                "text-sm text-[var(--amalgam-text-muted)]"
            )


def _render_missing_project_card(message: str) -> None:
    """Рендерить повідомлення про відсутність проєкту з поверненням на дашборд."""
    with ui.card().classes("amalgam-card !min-h-0 w-full max-w-xl p-5 gap-3"):
        with ui.row().classes("items-center gap-2 text-[var(--amalgam-critical-text)]"):
            ui.icon("error", size="24px")
            ui.label("Проєкт не знайдено").classes("text-lg font-bold")
        ui.label(message).classes("text-sm")
        ui.button(
            "Повернутися до дашборду",
            icon="arrow_back",
            on_click=_navigate_to("/"),
        )


def _render_settings_view(service: WorkspaceService, project_id: int | None) -> None:
    """Спільний рендер сторінки налаштувань і аналітики для глобального та проєктного URL."""
    project_title: str | None = None
    if project_id is not None:
        try:
            card = service.get_project_card(project_id)
        except AmalgamError as exc:
            build_page_shell(page_title="Налаштування та аналітика", active_nav="settings")
            _render_missing_project_card(str(exc))
            return
        project_title = card.title

    dark_mode = build_page_shell(
        page_title="Налаштування та аналітика",
        active_nav="settings",
        project_id=project_id,
        project_title=project_title,
    )

    with ui.column().classes("w-full gap-5"):
        _render_appearance_section(dark_mode)
        _render_api_keys_section(service)

        @ui.refreshable
        def render_project_section() -> None:
            _render_project_models_section(service, project_id)

        render_project_section()
        _render_preset_editor_section(service, on_preset_saved=render_project_section.refresh)
        _render_usage_analytics_section(service, project_id)


def register_settings_page(service: WorkspaceService) -> None:
    """Реєструє глобальний та проєктний маршрути налаштувань і аналітики."""

    @ui.page("/settings")
    def global_settings_page() -> None:
        _render_settings_view(service, None)

    @ui.page("/project/{project_id}/settings")
    def project_settings_page(project_id: int) -> None:
        _render_settings_view(service, project_id)


__all__: list[str] = ["register_settings_page"]
