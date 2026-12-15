"""Екран налаштувань провайдерів, моделей проєкту, мовних профілів та аналітики."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from typing import Any

from nicegui import ui

from app.core.exceptions import AmalgamError
from app.services.workspace_service import (
    ApiKeyStatusDTO,
    ModelCatalogResultDTO,
    PresetDTO,
    ProjectCardDTO,
    UsageSummaryDTO,
    WorkspaceService,
    build_model_select_options,
    format_model_catalog_summary,
)
from app.ui.theme import (
    THEME_MODE_LABELS,
    ThemeMode,
    apply_theme_mode,
    build_page_shell,
    clear_pinned_project_if_matches,
    get_saved_theme_mode,
    subscribe_theme_change,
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


async def _invoke_refresh(callback: Callable[[], Any]) -> None:
    """Викликає синхронний або асинхронний колбек оновлення UI."""
    result = callback()
    if inspect.isawaitable(result):
        await result


def _normalize_theme_mode(raw: Any) -> ThemeMode:
    """Нормалізує значення теми до одного з допустимих літералів ThemeMode."""
    cleaned = str(raw or "light").strip().lower()
    if cleaned == "dark":
        return "dark"
    if cleaned == "auto":
        return "auto"
    return "light"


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
    syncing_theme = False

    with ui.card().classes("amalgam-card !min-h-0 w-full p-5 gap-3"):
        _render_section_heading(icon="palette", title="Зовнішній вигляд")
        ui.label(
            "Вибрана тема автоматично зберігається і застосовується на всіх сторінках "
            "та після перезапуску застосунку."
        ).classes("text-sm text-[var(--amalgam-text-muted)]")

        theme_toggle = ui.toggle(
            options=dict(THEME_MODE_LABELS),
            value=current_mode,
        ).props('aria-label="Режим теми інтерфейсу"')

        def _on_theme_change(event: Any) -> None:
            nonlocal syncing_theme
            if syncing_theme:
                return
            selected_mode = _normalize_theme_mode(event.value)
            syncing_theme = True
            try:
                apply_theme_mode(selected_mode, dark_mode=dark_mode)
            finally:
                syncing_theme = False
            ui.notify(f"Тему «{THEME_MODE_LABELS[selected_mode]}» збережено", type="positive")

        def _on_external_theme_change(mode: ThemeMode) -> None:
            nonlocal syncing_theme
            if syncing_theme or theme_toggle.is_deleted or theme_toggle.value == mode:
                return
            syncing_theme = True
            try:
                theme_toggle.set_value(mode)
            finally:
                syncing_theme = False

        theme_toggle.on_value_change(_on_theme_change)
        subscribe_theme_change(dark_mode, _on_external_theme_change)


async def _render_api_keys_section(service: WorkspaceService) -> None:
    """Секція 1: безпечний статус API-ключів провайдерів без розкриття секретів."""
    statuses = await asyncio.to_thread(service.get_api_key_statuses)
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
    options: dict[int, str] = {0: "(Без пресета)"}
    for preset in presets:
        options[preset.id] = f"{preset.name} ({preset.source_lang} -> {preset.target_lang})"
    return options


def _render_project_models_form(
    service: WorkspaceService,
    card: ProjectCardDTO,
    presets: list[PresetDTO],
    catalog: ModelCatalogResultDTO,
) -> None:
    """Рендерить поля моделей LLM (зі списком із API), профілю й автопілоту."""
    preset_options = _preset_options_map(presets)
    current_preset = (
        card.language_preset_id
        if card.language_preset_id is not None and card.language_preset_id in preset_options
        else 0
    )

    with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
        catalog_status_label = ui.label(format_model_catalog_summary(catalog)).classes(
            "text-xs text-[var(--amalgam-text-muted)]"
        )
        refresh_models_btn = ui.button(
            "Оновити моделі з API",
            icon="refresh",
        ).props("outline dense size=sm")

    def _options_for(val: str | None) -> dict[str, str]:
        return build_model_select_options(catalog.models, val)

    with ui.grid(columns=2).classes("w-full gap-3"):
        stage1_select = ui.select(
            options=_options_for(card.stage1_model),
            label="Модель Етапу 1 (NER і саммарі)",
            value=card.stage1_model or None,
            with_input=True,
            new_value_mode="add-unique",
        ).classes("w-full")
        stage2_select = ui.select(
            options=_options_for(card.stage2_model),
            label="Модель Етапу 2 (Переклад)",
            value=card.stage2_model or None,
            with_input=True,
            new_value_mode="add-unique",
        ).classes("w-full")
        stage3_select = ui.select(
            options=_options_for(card.stage3_model),
            label="Модель Етапу 3 (Редактура)",
            value=card.stage3_model or None,
            with_input=True,
            new_value_mode="add-unique",
        ).classes("w-full")
        supervisor_select = ui.select(
            options=_options_for(card.supervisor_model),
            label="Модель AI-Супервізора",
            value=card.supervisor_model or None,
            with_input=True,
            new_value_mode="add-unique",
        ).classes("w-full")

    is_refreshing_models = False

    async def _refresh_models() -> None:
        nonlocal is_refreshing_models
        if is_refreshing_models:
            return
        is_refreshing_models = True
        if not refresh_models_btn.is_deleted:
            refresh_models_btn.disable()
        try:
            refreshed = await asyncio.to_thread(service.list_available_models, force_refresh=True)
        except AmalgamError as exc:
            ui.notify(str(exc), type="negative")
            return
        finally:
            is_refreshing_models = False
            if not refresh_models_btn.is_deleted:
                refresh_models_btn.enable()

        for sel in (stage1_select, stage2_select, stage3_select, supervisor_select):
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

    preset_select = ui.select(
        preset_options,
        label="Мовний профіль",
        value=current_preset,
    ).classes("w-full")
    with ui.row().classes("items-center gap-1 text-xs text-[var(--amalgam-text-muted)]"):
        ui.label("Створити або змінити мовні профілі можна в")
        ui.link("Налаштуваннях програми", target="/settings").classes(
            "text-[var(--amalgam-primary)] underline"
        )
    autopilot_switch = ui.switch("Автопілот конвеєра", value=card.autopilot_mode)

    with ui.row().classes("w-full justify-end pt-1"):
        save_btn = ui.button("Зберегти налаштування проєкту", icon="save")

    is_saving = False

    async def _save_project() -> None:
        nonlocal is_saving
        if is_saving:
            return
        preset_val = preset_select.value
        selected_preset_id = None if preset_val in (None, 0, "0", "") else int(preset_val)
        autopilot_mode = bool(autopilot_switch.value)
        stage1_model = str(stage1_select.value or "").strip()
        stage2_model = str(stage2_select.value or "").strip()
        stage3_model = str(stage3_select.value or "").strip()
        supervisor_model = str(supervisor_select.value or "").strip()

        is_saving = True
        if not save_btn.is_deleted:
            save_btn.disable()
        try:
            await asyncio.to_thread(
                service.update_project_settings,
                card.id,
                language_preset_id=selected_preset_id,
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
            is_saving = False
            if not save_btn.is_deleted:
                save_btn.enable()
        ui.notify("Налаштування проєкту збережено", type="positive")

    save_btn.on_click(_save_project)


async def _render_project_models_section(
    service: WorkspaceService,
    project_id: int,
) -> None:
    """Секція налаштувань конкретного проєкту: моделі LLM, профіль та автопілот."""
    with ui.card().classes("amalgam-card !min-h-0 w-full p-5 gap-3"):
        _render_section_heading(icon="tune", title="Призначення моделей та режим проєкту")
        card = await asyncio.to_thread(service.get_project_card, project_id)
        presets = await asyncio.to_thread(service.list_presets)
        catalog = await asyncio.to_thread(service.list_available_models)
        _render_project_models_form(service, card, presets, catalog)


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


async def _save_preset_from_inputs(
    service: WorkspaceService,
    inputs: dict[str, ui.input | ui.textarea],
    preset_select: ui.select,
    presets_by_code: dict[str, PresetDTO],
    on_preset_saved: Callable[[], Any],
    save_btn: ui.button,
) -> None:
    """Асинхронно зберігає користувацький мовний профіль і оновлює список профілів у UI."""
    code = str(inputs["code"].value or "")
    name = str(inputs["name"].value or "")
    source_lang = str(inputs["source"].value or "")
    target_lang = str(inputs["target"].value or "")
    transliteration_rules = str(inputs["translit"].value or "")
    stage1_prompt = str(inputs["stage1"].value or "")
    stage2_prompt = str(inputs["stage2"].value or "")
    stage3_prompt = str(inputs["stage3"].value or "")

    if not save_btn.is_deleted:
        save_btn.disable()
    try:
        saved = await asyncio.to_thread(
            service.save_custom_preset,
            code=code,
            name=name,
            source_lang=source_lang,
            target_lang=target_lang,
            transliteration_rules=transliteration_rules,
            stage1_prompt=stage1_prompt,
            stage2_prompt=stage2_prompt,
            stage3_prompt=stage3_prompt,
        )
        refreshed = await asyncio.to_thread(service.list_presets)
    except AmalgamError as exc:
        ui.notify(str(exc), type="negative")
        return
    finally:
        if not save_btn.is_deleted:
            save_btn.enable()

    presets_by_code.clear()
    presets_by_code.update({p.code: p for p in refreshed})
    if not preset_select.is_deleted:
        preset_select.options = _preset_selector_options(refreshed)
        preset_select.value = saved.code
        preset_select.update()
    ui.notify("Мовний профіль збережено", type="positive")
    await _invoke_refresh(on_preset_saved)


async def _render_preset_editor_section(
    service: WorkspaceService,
    on_preset_saved: Callable[[], Any],
) -> None:
    """Секція 3: редактор існуючих та користувацьких мовних профілів."""
    with ui.card().classes("amalgam-card !min-h-0 w-full p-5 gap-3"):
        _render_section_heading(icon="language", title="Редактор мовних профілів")
        presets = await asyncio.to_thread(service.list_presets)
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
            save_btn = ui.button("Зберегти мовний профіль", icon="save")

        is_saving = False

        async def _on_save_preset() -> None:
            nonlocal is_saving
            if is_saving:
                return
            is_saving = True
            try:
                await _save_preset_from_inputs(
                    service,
                    inputs,
                    preset_select,
                    presets_by_code,
                    on_preset_saved,
                    save_btn,
                )
            finally:
                is_saving = False

        save_btn.on_click(_on_save_preset)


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


async def _render_usage_analytics_section(
    service: WorkspaceService,
    project_id: int | None,
) -> None:
    """Секція 4: KPI-метрики токенів, частки кешування та таблиця витрат за етапами."""
    summary = await asyncio.to_thread(service.get_usage_summary, project_id=project_id)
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


def _format_log_size_label(size_bytes: int, rotated_count: int) -> str:
    """Форматує розмір основного файлу логів і кількість збережених копій."""
    if size_bytes <= 0:
        size_text = "0 Б"
    elif size_bytes < 1024:
        size_text = f"{size_bytes} Б"
    else:
        size_text = f"{size_bytes / 1024:.1f} КБ"
    return f"Розмір: {size_text} · Файлів ротації: {rotated_count}"


async def _render_system_logs_section(service: WorkspaceService) -> None:
    """Секція централізованого журналу логів із переглядом та відкриттям у редакторі."""
    with ui.card().classes("amalgam-card !min-h-0 w-full p-5 gap-3"):
        _render_section_heading(icon="article", title="Централізований журнал логів")
        ui.label(
            "Усі події програми, запити до LLM, попередження й помилки автоматично записуються "
            "у єдиний файл журналу з ротацією та маскуванням API-ключів."
        ).classes("text-sm text-[var(--amalgam-text-muted)]")

        @ui.refreshable
        async def logs_area() -> None:
            status = await asyncio.to_thread(service.get_log_file_status, max_lines=100)
            with ui.row().classes(
                "w-full items-center justify-between gap-2 flex-wrap px-3 py-2 rounded-md "
                "border border-[var(--amalgam-border-subtle)]"
            ):
                with ui.column().classes("gap-0 min-w-0 flex-1"):
                    ui.label(str(status.log_path)).classes(
                        "text-xs font-mono break-all"
                    )
                    ui.label(
                        _format_log_size_label(status.size_bytes, status.rotated_count)
                    ).classes("text-xs text-[var(--amalgam-text-muted)]")

                with ui.row().classes("items-center gap-2 shrink-0"):
                    async def _open_in_editor() -> None:
                        try:
                            opened = await asyncio.to_thread(
                                service.open_log_file_in_system_editor
                            )
                        except AmalgamError as exc:
                            ui.notify(str(exc), type="negative")
                            return
                        ui.notify(f"Відкрито файл логів: {opened.name}", type="positive")

                    ui.button(
                        "Оновити",
                        icon="refresh",
                        on_click=logs_area.refresh,
                    ).props("outline dense")
                    ui.button(
                        "Відкрити файл логів",
                        icon="open_in_new",
                        on_click=_open_in_editor,
                    ).props("dense")

            with ui.expansion(
                text="Останні записи журналу (до 100 рядків)",
                icon="terminal",
                value=False,
            ).classes(
                "w-full rounded-md border border-[var(--amalgam-border-subtle)]"
            ):
                if not status.recent_lines:
                    ui.label("Журнал поки порожній.").classes(
                        "text-sm text-[var(--amalgam-text-muted)] p-3"
                    )
                else:
                    with ui.column().classes(
                        "w-full max-h-[280px] overflow-y-auto p-3 "
                        "bg-[var(--amalgam-surface-alt)]"
                    ):
                        ui.label("\n".join(status.recent_lines)).classes(
                            "whitespace-pre-wrap font-mono text-xs leading-relaxed m-0 break-all"
                        )

        await logs_area()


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


async def _render_app_settings_view(service: WorkspaceService) -> None:
    """Рендерить глобальні налаштування програми (/settings)."""
    dark_mode = build_page_shell(
        page_title="Налаштування програми",
        active_nav="settings",
    )

    with ui.column().classes("w-full gap-5"):
        _render_appearance_section(dark_mode)
        await _render_api_keys_section(service)
        await _render_preset_editor_section(
            service,
            on_preset_saved=lambda: None,
        )
        await _render_usage_analytics_section(service, None)
        await _render_system_logs_section(service)


async def _render_project_settings_view(service: WorkspaceService, project_id: int) -> None:
    """Рендерить налаштування та аналітику конкретного проєкту (/project/{id}/settings)."""
    try:
        card = await asyncio.to_thread(service.get_project_card, project_id)
    except AmalgamError as exc:
        clear_pinned_project_if_matches(project_id)
        build_page_shell(page_title="Налаштування проєкту", active_nav="project_settings")
        _render_missing_project_card(str(exc))
        return

    build_page_shell(
        page_title=f"Налаштування проєкту — {card.title}",
        active_nav="project_settings",
        project_id=project_id,
        project_title=card.title,
    )

    with ui.column().classes("w-full gap-5"):
        await _render_project_models_section(service, project_id)
        await _render_usage_analytics_section(service, project_id)


def register_settings_page(service: WorkspaceService) -> None:
    """Реєструє глобальний та проєктний маршрути налаштувань і аналітики."""

    @ui.page("/settings")
    async def global_settings_page() -> None:
        await _render_app_settings_view(service)

    @ui.page("/project/{project_id}/settings")
    async def project_settings_page(project_id: int) -> None:
        await _render_project_settings_view(service, project_id)


__all__: list[str] = ["register_settings_page"]
