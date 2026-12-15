"""Модуль Web Scraper: безпечний імпорт глав із веб-сторінок із захистом від SSRF."""

from __future__ import annotations

import ipaddress
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup, NavigableString, Tag
from soupsieve import SelectorSyntaxError

from app.core.config import Settings, get_settings
from app.core.exceptions import EncodingError, ScraperError
from app.services.ingestor import (
    BaseParser,
    IngestPreview,
    ParsedChapter,
    compute_content_hash,
    decode_bytes_to_utf8,
    normalize_text,
    split_text_into_chapters,
)

logger = logging.getLogger(__name__)

ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
DEFAULT_WEB_CONTENT_SELECTOR: str = "article, main, body"
BLOCK_TAG_NAMES: tuple[str, ...] = (
    "p",
    "div",
    "blockquote",
    "li",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "pre",
    "section",
    "article",
)


@dataclass(frozen=True, slots=True)
class ScrapeRequest:
    """Параметри запиту для веб-імпорту глав книги."""

    urls: tuple[str, ...]
    content_selector: str
    title_selector: str | None = None
    book_title: str = "Веб-імпорт"


def _is_disallowed_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Перевіряє, чи належить IP-адреса до приватних, локальних або службових діапазонів."""
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    ):
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return _is_disallowed_ip(ip.ipv4_mapped)
    return False


def validate_scrape_url(url: str, *, allow_private_hosts: bool = False) -> str:
    """Валідує URL для скрапінгу та блокує локальні/приватні адреси (захист від SSRF)."""
    cleaned = url.strip()
    if not cleaned:
        raise ScraperError("URL для веб-імпорту не може бути порожнім.")

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise ScraperError(
            f"Недозволена схема URL '{parsed.scheme or '<порожня>'}'. "
            "Дозволено лише http або https."
        )

    hostname = parsed.hostname
    if not hostname:
        raise ScraperError(f"У URL '{cleaned}' відсутнє коректне ім'я хоста.")

    if not allow_private_hosts:
        normalized_host = hostname.lower().rstrip(".")
        if (
            normalized_host == "localhost"
            or normalized_host.endswith(".localhost")
            or normalized_host.endswith(".local")
            or normalized_host.endswith(".internal")
        ):
            raise ScraperError(
                f"Доступ до локального або внутрішнього хоста '{hostname}' заблоковано (SSRF)."
            )

        try:
            ip = ipaddress.ip_address(normalized_host)
        except ValueError:
            ip = None

        if ip is not None and _is_disallowed_ip(ip):
            raise ScraperError(
                f"Доступ до приватної або службової IP-адреси '{hostname}' заблоковано (SSRF)."
            )

    return cleaned


def _extract_title(
    soup: BeautifulSoup,
    *,
    title_selector: str | None,
    fallback_title: str,
) -> str:
    """Витягує заголовок глави за CSS-селектором або через теги h1/h2/title."""
    title = ""
    if title_selector is not None and title_selector.strip():
        cleaned_selector = title_selector.strip()
        try:
            title_el = soup.select_one(cleaned_selector)
        except (SelectorSyntaxError, ValueError) as exc:
            raise ScraperError(
                f"Некоректний CSS-селектор заголовка '{cleaned_selector}': {exc}"
            ) from exc
        if title_el is not None:
            title = " ".join(title_el.get_text(" ", strip=True).split())

    if not title:
        fallback_el = soup.find(["h1", "h2", "title"])
        if fallback_el is not None:
            title = " ".join(fallback_el.get_text(" ", strip=True).split())

    return title or fallback_title


def _extract_node_text(node: Tag) -> str:
    """Витягує чистий текст блоку HTML зі збереженням *курсиву*, роздільників *** та абзаців."""
    for text_node in list(node.find_all(string=True)):
        if (
            type(text_node) is NavigableString
            and text_node.parent is not None
            and text_node.parent.name != "pre"
        ):
            text_node.replace_with(re.sub(r"\s+", " ", str(text_node)))

    for em in list(node.find_all(["em", "i"])):
        if em.parent is None:
            continue
        em_text = em.get_text(strip=True)
        if em_text:
            em.replace_with(f"*{em_text}*")

    for hr in list(node.find_all("hr")):
        if hr.parent is not None:
            hr.replace_with("\n\n***\n\n")

    for br in list(node.find_all("br")):
        if br.parent is not None:
            br.replace_with("\n")

    for block in list(node.find_all(BLOCK_TAG_NAMES)):
        if block.parent is None:
            continue
        block.insert_before("\n\n")
        block.insert_after("\n\n")

    raw_text = node.get_text()
    normalized_breaks = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in normalized_breaks.split("\n")]
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return normalize_text(collapsed)


class WebScraper(BaseParser):
    """Веб-парсер глав художніх текстів із підтримкою CSS-селекторів та SSRF-захистом."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        timeout_seconds: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        allow_private_hosts: bool = False,
    ) -> None:
        if timeout_seconds <= 0:
            raise ScraperError("Таймаут HTTP-запиту має бути додатним числом.")
        self._settings = settings or get_settings()
        self._timeout_seconds = timeout_seconds
        self._transport = transport
        self._allow_private_hosts = allow_private_hosts

    def fetch_html(self, url: str) -> str:
        """Завантажує HTML-сторінку з перевіркою SSRF, ліміту розміру та кодування."""
        safe_url = validate_scrape_url(url, allow_private_hosts=self._allow_private_hosts)

        try:
            with httpx.Client(
                timeout=self._timeout_seconds,
                follow_redirects=True,
                transport=self._transport,
            ) as client:
                response = client.get(safe_url)
                validate_scrape_url(
                    str(response.url),
                    allow_private_hosts=self._allow_private_hosts,
                )
                response.raise_for_status()
        except ScraperError:
            raise
        except httpx.HTTPError as exc:
            logger.warning("Помилка HTTP під час завантаження '%s': %s", safe_url, exc)
            raise ScraperError(f"Не вдалося завантажити сторінку '{safe_url}': {exc}") from exc

        content_bytes = response.content
        if len(content_bytes) > self._settings.max_upload_size_bytes:
            raise ScraperError(
                f"Розмір HTML-відповіді ({len(content_bytes)} байт) перевищує ліміт "
                f"{self._settings.max_upload_size_bytes} байт."
            )

        try:
            return decode_bytes_to_utf8(content_bytes)
        except EncodingError as exc:
            raise ScraperError(
                f"Не вдалося декодувати HTML зі сторінки '{safe_url}': {exc}"
            ) from exc

    def extract_chapter_from_html(
        self,
        html_text: str,
        *,
        content_selector: str,
        title_selector: str | None = None,
        fallback_title: str = "Глава 1",
    ) -> tuple[str, str]:
        """Витягує заголовок і нормалізований текст глави з HTML за CSS-селекторами."""
        cleaned_selector = content_selector.strip()
        if not cleaned_selector:
            raise ScraperError("CSS-селектор контенту не може бути порожнім.")

        soup = BeautifulSoup(html_text, "html.parser")
        for noisy_tag in soup.find_all(["script", "style", "noscript"]):
            noisy_tag.decompose()

        chapter_title = _extract_title(
            soup,
            title_selector=title_selector,
            fallback_title=fallback_title,
        )

        try:
            content_nodes = soup.select(cleaned_selector)
        except (SelectorSyntaxError, ValueError) as exc:
            raise ScraperError(
                f"Некоректний CSS-селектор контенту '{cleaned_selector}': {exc}"
            ) from exc

        if not content_nodes:
            raise ScraperError(
                f"Контент за CSS-селектором '{cleaned_selector}' не знайдено."
            )

        selected_ids = {id(node) for node in content_nodes}
        top_level_nodes = [
            node
            for node in content_nodes
            if not any(id(parent) in selected_ids for parent in node.parents)
        ]

        parts = [_extract_node_text(node) for node in top_level_nodes]
        combined = normalize_text("\n\n".join(part for part in parts if part))
        if not combined:
            raise ScraperError(
                f"Текст за CSS-селектором '{cleaned_selector}' виявився порожнім."
            )

        return chapter_title, combined

    def scrape_urls(
        self,
        urls: Sequence[str],
        *,
        content_selector: str,
        title_selector: str | None = None,
        book_title: str = "Веб-імпорт",
    ) -> IngestPreview:
        """Послідовно завантажує та парсить список URL у структуру IngestPreview."""
        if not urls:
            raise ScraperError("Список URL для імпорту не може бути порожнім.")

        cleaned_selector = content_selector.strip()
        if not cleaned_selector:
            raise ScraperError("CSS-селектор контенту не може бути порожнім.")

        chapters: list[ParsedChapter] = []
        for idx, raw_url in enumerate(urls, start=1):
            html_text = self.fetch_html(raw_url)
            title, raw_text = self.extract_chapter_from_html(
                html_text,
                content_selector=cleaned_selector,
                title_selector=title_selector,
                fallback_title=f"Глава {idx}",
            )
            normalized = normalize_text(raw_text)
            chapters.append(
                ParsedChapter(
                    chapter_number=idx,
                    title=title,
                    raw_text=normalized,
                    content_hash=compute_content_hash(normalized),
                )
            )

        resolved_book_title = book_title.strip() or "Веб-імпорт"
        return IngestPreview(
            source_name=urls[0].strip(),
            title=resolved_book_title,
            chapters=chapters,
        )

    def parse(self, source: Any, *, custom_pattern: str | None = None) -> IngestPreview:
        """Реалізує BaseParser.parse для ScrapeRequest або одного URL-рядка."""
        if isinstance(source, ScrapeRequest):
            preview = self.scrape_urls(
                source.urls,
                content_selector=source.content_selector,
                title_selector=source.title_selector,
                book_title=source.book_title,
            )
        elif isinstance(source, str):
            preview = self.scrape_urls(
                [source],
                content_selector=DEFAULT_WEB_CONTENT_SELECTOR,
            )
        else:
            raise ScraperError(
                f"Непідтримуваний тип джерела для WebScraper: {type(source).__name__}"
            )

        if custom_pattern and len(preview.chapters) == 1:
            split_chapters = split_text_into_chapters(
                preview.chapters[0].raw_text,
                default_title=preview.chapters[0].title,
                custom_pattern=custom_pattern,
            )
            return replace(preview, chapters=split_chapters)

        return preview
