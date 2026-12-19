"""Єдина система дизайн-токенів, доступності (WCAG 2.2 AA) та каркасу UI для NiceGUI."""

from __future__ import annotations

import asyncio
import html
import logging
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeVar

from nicegui import app, ui

from app.db.models import ChapterStatus

logger = logging.getLogger(__name__)

ThemeMode = Literal["light", "dark", "auto"]
THEME_STORAGE_KEY: str = "amalgam_theme_mode"
PINNED_PROJECT_STORAGE_KEY: str = "amalgam_pinned_project"
THEME_MODE_LABELS: dict[ThemeMode, str] = {
    "light": "Світла",
    "dark": "Темна",
    "auto": "Системна (авто)",
}
_VALID_THEME_MODES: frozenset[str] = frozenset({"light", "dark", "auto"})
DEFAULT_PAGE_SIZE: int = 50
_T = TypeVar("_T")

AMALGAM_THEME_CSS: str = """
:root {
    --amalgam-bg: #f6f7f9;
    --amalgam-surface: #ffffff;
    --amalgam-surface-alt: #eef1f5;
    --amalgam-border: #64748b;
    --amalgam-border-subtle: #cbd5e1;
    --amalgam-text: #111827;
    --amalgam-text-muted: #4b5563;
    --amalgam-primary: #1d4ed8;
    --amalgam-primary-contrast: #ffffff;
    --amalgam-accent: #1d4ed8;
    --amalgam-warning-bg: #fef3c7;
    --amalgam-warning-border: #b45309;
    --amalgam-warning-text: #78350f;
    --amalgam-critical-bg: #fee2e2;
    --amalgam-critical-border: #b91c1c;
    --amalgam-critical-text: #7f1d1d;
    --amalgam-success-bg: #dcfce7;
    --amalgam-success-text: #14532d;
    --amalgam-info-bg: #dbeafe;
    --amalgam-info-text: #1e3a8a;
    --amalgam-neutral-bg: #e5e7eb;
    --amalgam-neutral-text: #1f2937;
    --amalgam-diff-del-bg: #fecaca;
    --amalgam-diff-del-text: #7f1d1d;
    --amalgam-diff-ins-bg: #bbf7d0;
    --amalgam-diff-ins-text: #14532d;
    --amalgam-focus-ring: #1d4ed8;
    --amalgam-sidebar-width: 260px;
}

body.body--dark {
    --amalgam-bg: #0f172a;
    --amalgam-surface: #1e293b;
    --amalgam-surface-alt: #273449;
    --amalgam-border: #94a3b8;
    --amalgam-border-subtle: #475569;
    --amalgam-text: #f8fafc;
    --amalgam-text-muted: #cbd5e1;
    --amalgam-primary: #2563eb;
    --amalgam-primary-contrast: #ffffff;
    --amalgam-accent: #93c5fd;
    --amalgam-warning-bg: #451a03;
    --amalgam-warning-border: #f59e0b;
    --amalgam-warning-text: #fde68a;
    --amalgam-critical-bg: #450a0a;
    --amalgam-critical-border: #f87171;
    --amalgam-critical-text: #fecaca;
    --amalgam-success-bg: #14532d;
    --amalgam-success-text: #bbf7d0;
    --amalgam-info-bg: #1e3a8a;
    --amalgam-info-text: #dbeafe;
    --amalgam-neutral-bg: #334155;
    --amalgam-neutral-text: #f1f5f9;
    --amalgam-diff-del-bg: #7f1d1d;
    --amalgam-diff-del-text: #fecaca;
    --amalgam-diff-ins-bg: #14532d;
    --amalgam-diff-ins-text: #bbf7d0;
    --amalgam-focus-ring: #93c5fd;
}

body {
    background-color: var(--amalgam-bg);
    color: var(--amalgam-text);
    font-family: 'Noto Sans', 'Segoe UI', 'Malgun Gothic', 'Meiryo', sans-serif;
}

:focus-visible {
    outline: 2px solid var(--amalgam-focus-ring);
    outline-offset: 2px;
}

.amalgam-header {
    background-color: var(--amalgam-surface);
    color: var(--amalgam-text);
    border-bottom: 1px solid var(--amalgam-border-subtle);
}

.amalgam-sidebar {
    width: var(--amalgam-sidebar-width);
    min-width: var(--amalgam-sidebar-width);
    max-width: var(--amalgam-sidebar-width);
    background-color: var(--amalgam-surface);
    color: var(--amalgam-text);
}

.amalgam-page-title {
    font-size: 1.5rem;
    font-weight: 700;
    line-height: 1.3;
    color: var(--amalgam-text);
    margin: 0 0 1rem 0;
}

.amalgam-card {
    background-color: var(--amalgam-surface);
    border: 1px solid var(--amalgam-border-subtle);
    border-radius: 8px;
    min-height: 140px;
}

.amalgam-nav-link {
    display: flex;
    align-items: center;
    gap: 0.625rem;
    min-height: 40px;
    padding: 0.5rem 0.75rem;
    border-radius: 6px;
    color: var(--amalgam-text);
    text-decoration: none;
    font-weight: 500;
}

.amalgam-nav-link:hover {
    background-color: var(--amalgam-surface-alt);
}

.amalgam-nav-link-active {
    background-color: var(--amalgam-info-bg);
    color: var(--amalgam-info-text);
    font-weight: 600;
}

.amalgam-reader-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    line-height: 1.72;
    font-family: 'Noto Sans', 'Segoe UI', 'Malgun Gothic', 'Meiryo', sans-serif;
}

@media (max-width: 1024px) {
    .amalgam-reader-grid {
        grid-template-columns: 1fr;
    }
}

.amalgam-reader-cell {
    background-color: var(--amalgam-surface);
    border: 1px solid var(--amalgam-border-subtle);
    border-radius: 6px;
    padding: 0.875rem 1rem;
    min-height: 3.5rem;
    overflow-wrap: anywhere;
    color: var(--amalgam-text);
}

.amalgam-flag {
    border-radius: 4px;
    padding: 0.05rem 0.25rem;
    border-bottom: 2px solid transparent;
}

.amalgam-flag-warning {
    background-color: var(--amalgam-warning-bg);
    color: var(--amalgam-warning-text);
    border-bottom-color: var(--amalgam-warning-border);
}

.amalgam-flag-critical {
    background-color: var(--amalgam-critical-bg);
    color: var(--amalgam-critical-text);
    border-bottom-color: var(--amalgam-critical-border);
}

.amalgam-flag-badge {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 700;
    padding: 0 0.3rem;
    margin-right: 0.25rem;
    border-radius: 3px;
    border: 1px solid currentColor;
}

.amalgam-diff-del {
    background-color: var(--amalgam-diff-del-bg);
    color: var(--amalgam-diff-del-text);
    text-decoration: line-through;
    padding: 0 0.2rem;
    border-radius: 3px;
}

.amalgam-diff-ins {
    background-color: var(--amalgam-diff-ins-bg);
    color: var(--amalgam-diff-ins-text);
    text-decoration: underline;
    text-decoration-thickness: 1.5px;
    text-underline-offset: 2px;
    padding: 0 0.2rem;
    border-radius: 3px;
}

.amalgam-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    padding: 0.15rem 0.5rem;
    border-radius: 9999px;
    font-size: 0.78rem;
    font-weight: 600;
}

.amalgam-badge-new {
    background-color: var(--amalgam-neutral-bg);
    color: var(--amalgam-neutral-text);
}

.amalgam-badge-extracted {
    background-color: var(--amalgam-info-bg);
    color: var(--amalgam-info-text);
}

.amalgam-badge-translated {
    background-color: var(--amalgam-warning-bg);
    color: var(--amalgam-warning-text);
}

.amalgam-badge-edited {
    background-color: var(--amalgam-success-bg);
    color: var(--amalgam-success-text);
}

.amalgam-badge-info {
    background-color: var(--amalgam-info-bg);
    color: var(--amalgam-info-text);
}

.amalgam-badge-error {
    background-color: var(--amalgam-critical-bg);
    color: var(--amalgam-critical-text);
}

.amalgam-critical-banner {
    background-color: var(--amalgam-critical-bg);
    color: var(--amalgam-critical-text);
    border: 1px solid var(--amalgam-critical-border);
    border-radius: 8px;
    padding: 1rem 1.25rem;
}

.amalgam-empty-state {
    background-color: var(--amalgam-surface);
    border: 1px dashed var(--amalgam-border);
    border-radius: 8px;
    padding: 2.5rem 1.5rem;
    min-height: 220px;
}

.amalgam-code {
    background-color: var(--amalgam-surface-alt);
    border: 1px solid var(--amalgam-border-subtle);
    color: var(--amalgam-text);
    font-family: ui-monospace, 'Cascadia Code', 'JetBrains Mono', Consolas, monospace;
    line-height: 1.6;
    border-radius: 6px;
    padding: 0.75rem 1rem;
}
"""

_STATUS_BADGE_MAP: dict[ChapterStatus, tuple[str, str, str]] = {
    ChapterStatus.NEW: ("Нова", "auto_stories", "amalgam-badge-new"),
    ChapterStatus.EXTRACTED: ("Терміни витягнуто", "search", "amalgam-badge-extracted"),
    ChapterStatus.TRANSLATED: ("Чорновик готовий", "translate", "amalgam-badge-translated"),
    ChapterStatus.EDITED: ("Відредаговано", "check_circle", "amalgam-badge-edited"),
    ChapterStatus.ERROR: ("Помилка", "error", "amalgam-badge-error"),
}


def apply_theme_styles() -> None:
    """Підключає єдину таблицю стилів і дизайн-токени Amalgam до поточної сторінки."""
    ui.add_css(AMALGAM_THEME_CSS)


def status_badge_meta(status: ChapterStatus) -> tuple[str, str, str]:
    """Повертає (українська_мітка, material_icon, css_class) для статусу глави."""
    return _STATUS_BADGE_MAP.get(
        status,
        ("Невідомо", "warning", "amalgam-badge-new"),
    )


def _render_nav_item(*, label: str, icon: str, target: str, is_active: bool) -> None:
    link_cls = "amalgam-nav-link amalgam-nav-link-active" if is_active else "amalgam-nav-link"
    with ui.link(target=target).classes(link_cls) as nav_link:
        if is_active:
            nav_link.props('aria-current="page"')
        ui.icon(icon, size="20px")
        ui.label(label)


def get_saved_theme_mode() -> ThemeMode:
    """Повертає збережений режим теми інтерфейсу ('light', 'dark' або 'auto')."""
    raw = str(app.storage.general.get(THEME_STORAGE_KEY, "light")).strip().lower()
    if raw == "dark":
        return "dark"
    if raw == "auto":
        return "auto"
    return "light"


def set_saved_theme_mode(mode: str) -> ThemeMode:
    """Зберігає вибраний режим теми у локальному сховищі NiceGUI."""
    cleaned = mode.strip().lower()
    normalized: ThemeMode = (
        "dark" if cleaned == "dark" else "auto" if cleaned == "auto" else "light"
    )
    app.storage.general[THEME_STORAGE_KEY] = normalized
    return normalized


def get_pinned_project() -> tuple[int, str] | None:
    """Повертає збережений (project_id, title) закріпленого проєкту або None."""
    raw = app.storage.general.get(PINNED_PROJECT_STORAGE_KEY)
    if not isinstance(raw, dict):
        return None
    raw_id = raw.get("id")
    if isinstance(raw_id, bool):
        return None
    try:
        project_id = int(raw_id) if raw_id is not None else 0
    except (TypeError, ValueError):
        return None
    if project_id <= 0:
        return None
    title = str(raw.get("title") or "").strip()
    if not title:
        title = f"Проєкт #{project_id}"
    return (project_id, title)


def set_pinned_project(project_id: int, project_title: str) -> tuple[int, str]:
    """Зберігає останній відкритий проєкт як закріплений у бічній панелі."""
    normalized_id = int(project_id)
    cleaned_title = project_title.strip() or f"Проєкт #{normalized_id}"
    app.storage.general[PINNED_PROJECT_STORAGE_KEY] = {
        "id": normalized_id,
        "title": cleaned_title,
    }
    return (normalized_id, cleaned_title)


def clear_pinned_project() -> None:
    """Відкріплює поточний закріплений проєкт із локального сховища NiceGUI."""
    app.storage.general.pop(PINNED_PROJECT_STORAGE_KEY, None)


def clear_pinned_project_if_matches(project_id: int) -> None:
    """Видаляє закріплення, якщо збережений проєкт збігається з project_id (напр., видалений)."""
    pinned = get_pinned_project()
    if pinned is not None and pinned[0] == project_id:
        clear_pinned_project()


def theme_mode_to_dark_value(mode: ThemeMode) -> bool | None:
    """Перетворює режим теми на значення ui.dark_mode (True/False/None)."""
    if mode == "dark":
        return True
    if mode == "auto":
        return None
    return False


def theme_mode_icon(mode: ThemeMode) -> str:
    """Повертає Material-іконку для кнопки перемикання теми."""
    if mode == "dark":
        return "light_mode"
    if mode == "auto":
        return "brightness_auto"
    return "dark_mode"


_THEME_CONTROLLER_ATTR: str = "_amalgam_theme_controller"
HeaderAlertsProvider = Callable[[], tuple[int, int]]
_HEADER_ALERTS_PROVIDER: HeaderAlertsProvider | None = None


def set_header_alerts_provider(provider: HeaderAlertsProvider | None) -> None:
    """Реєструє постачальник лічильників попереджень і помилок для шапки інтерфейсу."""
    global _HEADER_ALERTS_PROVIDER
    _HEADER_ALERTS_PROVIDER = provider


def get_header_alerts_provider() -> HeaderAlertsProvider | None:
    """Повертає зареєстрований постачальник лічильників попереджень і помилок."""
    return _HEADER_ALERTS_PROVIDER


def safe_notify(
    anchor: Any | None,
    message: str,
    *,
    type: Literal["positive", "negative", "warning", "info", "ongoing"] = "info",
) -> None:
    """Показує сповіщення NiceGUI лише якщо пов'язаний елемент і слот ще активні."""
    if anchor is not None and getattr(anchor, "is_deleted", False):
        return
    try:
        ui.notify(message, type=type)
    except RuntimeError:
        logger.debug("Пропущено сповіщення після закриття UI-слота: %s", message)


class ThemeController:
    """Контролер синхронізації теми між шапкою інтерфейсу та сторінкою налаштувань."""

    def __init__(self, dark_mode: ui.dark_mode) -> None:
        self._dark_mode = dark_mode
        self._subscribers: list[Callable[[ThemeMode], None]] = []

    @property
    def current_mode(self) -> ThemeMode:
        """Повертає поточний збережений режим теми."""
        return get_saved_theme_mode()

    def subscribe(self, callback: Callable[[ThemeMode], None]) -> None:
        """Реєструє підписника на зміну режиму теми."""
        if callback not in self._subscribers:
            self._subscribers.append(callback)

    def apply(self, mode: ThemeMode | str) -> ThemeMode:
        """Зберігає режим теми, оновлює ui.dark_mode і сповіщає всіх підписників."""
        normalized = set_saved_theme_mode(mode)
        self._dark_mode.set_value(theme_mode_to_dark_value(normalized))
        for subscriber in list(self._subscribers):
            try:
                subscriber(normalized)
            except Exception:
                logger.warning(
                    "Не вдалося синхронізувати підписника теми оформлення",
                    exc_info=True,
                )
        return normalized

    def toggle(self) -> ThemeMode:
        """Перемикає тему між світлою та темною і зберігає вибір."""
        next_mode: ThemeMode = "light" if self.current_mode == "dark" else "dark"
        return self.apply(next_mode)


def get_theme_controller(dark_mode: ui.dark_mode | None) -> ThemeController | None:
    """Повертає контролер теми, прикріплений до екземпляра ui.dark_mode."""
    if dark_mode is None:
        return None
    controller = getattr(dark_mode, _THEME_CONTROLLER_ATTR, None)
    return controller if isinstance(controller, ThemeController) else None


def apply_theme_mode(
    mode: ThemeMode,
    *,
    dark_mode: ui.dark_mode | None = None,
) -> None:
    """Застосовує й зберігає режим теми, синхронізуючи контролер сторінки."""
    controller = get_theme_controller(dark_mode)
    if controller is not None:
        controller.apply(mode)
        return
    normalized = set_saved_theme_mode(mode)
    if dark_mode is not None:
        dark_mode.set_value(theme_mode_to_dark_value(normalized))


def subscribe_theme_change(
    dark_mode: ui.dark_mode | None,
    callback: Callable[[ThemeMode], None],
) -> None:
    """Підписує callback на зміни теми поточного каркасу сторінки."""
    controller = get_theme_controller(dark_mode)
    if controller is not None:
        controller.subscribe(callback)


def _apply_alert_badge_state(
    badge: ui.row,
    label: ui.label,
    link: ui.link,
    *,
    count: int,
    active_cls: str,
    title_prefix: str,
) -> None:
    """Оновлює текст, контрастний бейдж і підказку індикатора в шапці."""
    if badge.is_deleted or label.is_deleted or link.is_deleted:
        return
    normalized = max(0, int(count))
    label.set_text(str(normalized))
    badge.classes(
        add=active_cls if normalized > 0 else "amalgam-badge-new",
        remove="amalgam-badge-new" if normalized > 0 else active_cls,
    )
    hint = f"{title_prefix}: {normalized} (відкрити в Супервізорі)"
    link.props(f'aria-label="{html.escape(hint, quote=True)}"')
    link.tooltip(hint)


def _render_header_alert_indicators() -> None:
    """Рендерить індикатори попереджень і помилок поруч із перемикачем теми."""
    base_cls = (
        "amalgam-badge amalgam-badge-new items-center gap-1 px-2.5 py-1 "
        "min-h-[36px] cursor-pointer"
    )
    with ui.link(target="/supervisor?level=warning").classes("no-underline") as warn_link:
        warn_link.props('aria-label="Попередження: 0 (відкрити в Супервізорі)"')
        warn_link.tooltip("Попередження: 0 (відкрити в Супервізорі)")
        with ui.row().classes(base_cls) as warn_badge:
            ui.icon("warning_amber", size="16px")
            warn_label = ui.label("0").classes("text-xs font-semibold tabular-nums")

    with ui.link(target="/supervisor?level=critical").classes("no-underline") as err_link:
        err_link.props('aria-label="Помилки: 0 (відкрити в Супервізорі)"')
        err_link.tooltip("Помилки: 0 (відкрити в Супервізорі)")
        with ui.row().classes(base_cls) as err_badge:
            ui.icon("error_outline", size="16px")
            err_label = ui.label("0").classes("text-xs font-semibold tabular-nums")

    provider = get_header_alerts_provider()
    if provider is None:
        return

    poll_timer: ui.timer | None = None

    async def _refresh_alerts() -> None:
        if warn_badge.is_deleted or err_badge.is_deleted:
            if poll_timer is not None:
                poll_timer.cancel()
            return
        try:
            warnings_count, errors_count = await asyncio.to_thread(provider)
        except Exception:
            logger.debug(
                "Не вдалося оновити індикатори попереджень і помилок у шапці",
                exc_info=True,
            )
            return

        _apply_alert_badge_state(
            warn_badge,
            warn_label,
            warn_link,
            count=warnings_count,
            active_cls="amalgam-badge-translated",
            title_prefix="Попередження",
        )
        _apply_alert_badge_state(
            err_badge,
            err_label,
            err_link,
            count=errors_count,
            active_cls="amalgam-badge-error",
            title_prefix="Помилки",
        )

    ui.timer(0.05, _refresh_alerts, once=True)
    poll_timer = ui.timer(5.0, _refresh_alerts)


def build_page_shell(
    *,
    page_title: str,
    active_nav: str,
    project_id: int | None = None,
    project_title: str | None = None,
) -> ui.dark_mode:
    """Формує єдину шапку, бічну панель навігації, перемикач теми та семантичний H1."""
    apply_theme_styles()
    saved_mode = get_saved_theme_mode()
    dark_mode = ui.dark_mode(value=theme_mode_to_dark_value(saved_mode))
    controller = ThemeController(dark_mode)
    setattr(dark_mode, _THEME_CONTROLLER_ATTR, controller)

    cleaned_project_title = project_title.strip() if project_title else ""
    if project_id is not None and cleaned_project_title:
        sidebar_project: tuple[int, str] | None = set_pinned_project(
            project_id,
            cleaned_project_title,
        )
    elif project_id is not None:
        existing_pin = get_pinned_project()
        fallback_title = (
            existing_pin[1]
            if existing_pin is not None and existing_pin[0] == project_id
            else f"Проєкт #{project_id}"
        )
        sidebar_project = (project_id, fallback_title)
    else:
        sidebar_project = get_pinned_project()

    drawer = ui.left_drawer(bordered=True).classes("amalgam-sidebar p-3 gap-1")

    with ui.header(bordered=True).classes("amalgam-header items-center justify-between px-4 py-2"):
        with ui.row().classes("items-center gap-3"):
            menu_btn = ui.button(icon="menu", on_click=drawer.toggle).props(
                'flat round dense aria-label="Перемкнути меню навігації"'
            )
            menu_btn.classes("min-w-[36px] min-h-[36px]")
            with ui.link(target="/").classes("flex items-center gap-2 no-underline text-current"):
                ui.icon("menu_book", size="24px")
                ui.label("Amalgam").classes("text-lg font-bold tracking-tight")
            if project_title:
                ui.label(f"/ {project_title}").classes(
                    "text-sm font-medium text-[var(--amalgam-text-muted)]"
                )

        with ui.row().classes("items-center gap-1.5"):
            _render_header_alert_indicators()
            theme_btn = ui.button(icon=theme_mode_icon(saved_mode)).props(
                'flat round dense aria-label="Перемкнути тему оформлення"'
            )
            theme_btn.classes("min-w-[36px] min-h-[36px]")

            def _sync_theme_button(mode: ThemeMode) -> None:
                theme_btn.props(f"icon={theme_mode_icon(mode)}")

            controller.subscribe(_sync_theme_button)
            theme_btn.on_click(controller.toggle)

    with drawer:
        ui.label("Навігація").classes(
            "text-xs font-semibold uppercase tracking-wider px-2 py-1 "
            "text-[var(--amalgam-text-muted)]"
        )
        _render_nav_item(
            label="Усі проєкти",
            icon="dashboard",
            target="/",
            is_active=(active_nav == "dashboard"),
        )
        _render_nav_item(
            label="Центр уваги (Супервізор)",
            icon="fact_check",
            target="/supervisor",
            is_active=(active_nav == "supervisor"),
        )
        _render_nav_item(
            label="Налаштування програми",
            icon="settings",
            target="/settings",
            is_active=(active_nav == "settings"),
        )

        if sidebar_project is not None:
            pinned_id, pinned_title = sidebar_project
            with ui.column().classes("w-full gap-1") as pinned_block:
                ui.separator().classes("my-2")
                with ui.row().classes(
                    "w-full items-center justify-between gap-1 px-2 py-1 flex-nowrap"
                ):
                    with ui.column().classes("min-w-0 flex-1 gap-0"):
                        ui.label("Закріплений проєкт").classes(
                            "text-[11px] font-semibold uppercase tracking-wider "
                            "text-[var(--amalgam-text-muted)]"
                        )
                        ui.label(pinned_title).classes(
                            "text-xs font-semibold truncate text-[var(--amalgam-text)]"
                        ).tooltip(pinned_title)

                    def _unpin_project() -> None:
                        clear_pinned_project()
                        if project_id is not None:
                            ui.navigate.to("/")
                            return
                        if not pinned_block.is_deleted:
                            pinned_block.set_visibility(False)
                        ui.notify("Проєкт відкріплено з бічної панелі", type="info")

                    ui.button(icon="close", on_click=_unpin_project).props(
                        'flat round dense size=xs aria-label="Відкріпити проєкт"'
                    ).tooltip("Відкріпити проєкт")

                is_same_project = project_id == pinned_id
                _render_nav_item(
                    label="Огляд проєкту",
                    icon="auto_stories",
                    target=f"/project/{pinned_id}",
                    is_active=(active_nav == "project" and is_same_project),
                )
                _render_nav_item(
                    label="Читалка та редактор",
                    icon="translate",
                    target=f"/project/{pinned_id}/reader",
                    is_active=(active_nav == "reader" and is_same_project),
                )
                _render_nav_item(
                    label="Глосарій і хронологія",
                    icon="menu_open",
                    target=f"/project/{pinned_id}/glossary",
                    is_active=(active_nav == "glossary" and is_same_project),
                )
                _render_nav_item(
                    label="Імпорт та експорт",
                    icon="upload_file",
                    target=f"/project/{pinned_id}/import",
                    is_active=(active_nav == "import" and is_same_project),
                )
                _render_nav_item(
                    label="Налаштування проєкту",
                    icon="tune",
                    target=f"/project/{pinned_id}/settings",
                    is_active=(active_nav == "project_settings" and is_same_project),
                )

    ui.html(html.escape(page_title, quote=True), tag="h1").classes("amalgam-page-title")
    return dark_mode


def render_empty_state(
    *,
    icon: str,
    title: str,
    subtitle: str,
    action_label: str | None = None,
    on_action: Callable[[], Any] | None = None,
) -> None:
    """Рендерить доступний порожній стан (Empty State) зі зрозумілою дією."""
    with ui.column().classes(
        "amalgam-empty-state w-full items-center justify-center text-center gap-3"
    ):
        ui.icon(icon, size="40px").classes("text-[var(--amalgam-text-muted)]")
        ui.html(html.escape(title, quote=True), tag="h2").classes("text-lg font-semibold m-0")
        ui.label(subtitle).classes("text-sm text-[var(--amalgam-text-muted)] max-w-md")
        if action_label and on_action is not None:
            ui.button(action_label, icon="add", on_click=on_action).classes("min-h-[38px] mt-1")


def render_circuit_breaker_banner(
    *,
    project_title: str,
    on_unlock: Callable[[], Any],
) -> None:
    """Рендерить критичний банер аварійного блокування конвеєра з кнопкою розблокування."""
    with ui.row().classes(
        "amalgam-critical-banner w-full items-center justify-between gap-4 flex-wrap"
    ):
        with ui.row().classes("items-start gap-3 flex-1 min-w-[240px]"):
            ui.icon("lock", size="28px")
            with ui.column().classes("gap-1"):
                ui.label(
                    f"Конвеєр проєкту «{project_title}» заблоковано (Circuit Breaker)"
                ).classes("font-bold text-base")
                ui.label(
                    "Спрацював автоматичний захист через перевищення ліміту токенів, "
                    "петлю генерації або серію збоїв API. Перевірте журнал подій і "
                    "розблокуйте конвеєр після усунення причини."
                ).classes("text-sm")
        ui.button(
            "Розблокувати конвеєр",
            icon="lock_open",
            color="negative",
            on_click=on_unlock,
        ).classes("min-h-[40px]")


def paginate_items(
    items: Sequence[_T],
    page: int,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> tuple[list[_T], int, int]:
    """Повертає (елементи_поточної_сторінки, безпечний_номер_сторінки, усього_сторінок)."""
    safe_size = max(1, page_size)
    total_pages = max(1, (len(items) + safe_size - 1) // safe_size)
    current_page = min(max(1, page), total_pages)
    start = (current_page - 1) * safe_size
    return list(items[start : start + safe_size]), current_page, total_pages


def render_pagination_controls(
    *,
    current_page: int,
    total_pages: int,
    total_items: int,
    on_page_change: Callable[[int], Any],
) -> None:
    """Рендерить компактні доступні елементи навігації сторінками (Prev / Next)."""
    if total_pages <= 1:
        return

    with ui.row().classes(
        "w-full items-center justify-between gap-2 flex-wrap px-2 py-2"
    ):
        ui.label(
            f"Сторінка {current_page} із {total_pages} (усього записів: {total_items})"
        ).classes("text-xs text-[var(--amalgam-text-muted)] tabular-nums")
        with ui.row().classes("items-center gap-2"):
            prev_btn = ui.button(
                "Попередня",
                icon="chevron_left",
                on_click=lambda: on_page_change(max(1, current_page - 1)),
            ).props('dense outline no-caps aria-label="Попередня сторінка"')
            if current_page <= 1:
                prev_btn.disable()
            next_btn = ui.button(
                "Наступна",
                icon="chevron_right",
                on_click=lambda: on_page_change(min(total_pages, current_page + 1)),
            ).props('dense outline no-caps aria-label="Наступна сторінка"')
            if current_page >= total_pages:
                next_btn.disable()


def render_partial_error_card(
    *,
    title: str,
    message: str,
    on_retry: Callable[[], Any],
) -> None:
    """Рендерить картку часткової помилки секції з кнопкою повторної спроби."""
    with ui.row().classes(
        "amalgam-critical-banner w-full items-center justify-between gap-3 flex-wrap"
    ):
        with ui.row().classes("items-start gap-2.5 flex-1 min-w-[220px]"):
            ui.icon("error_outline", size="22px")
            with ui.column().classes("gap-0.5"):
                ui.label(title).classes("text-sm font-bold")
                ui.label(message).classes("text-xs")
        ui.button(
            "Спробувати ще раз",
            icon="refresh",
            on_click=on_retry,
        ).props("outline dense no-caps").classes("min-h-[34px]")
