"""Модуль Web Scraper: безпечний імпорт глав із веб-сторінок із захистом від SSRF."""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, NavigableString, Tag
from soupsieve import SelectorSyntaxError

from app.core.config import MAX_UPLOAD_SIZE_BYTES, Settings, get_settings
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
REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
MAX_REDIRECTS: int = 5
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


_NAT64_WELL_KNOWN_PREFIX: ipaddress.IPv6Network = ipaddress.IPv6Network("64:ff9b::/96")
_NAT64_LOCAL_USE_PREFIX: ipaddress.IPv6Network = ipaddress.IPv6Network("64:ff9b:1::/48")
_IPV4_TRANSLATED_PREFIX: ipaddress.IPv6Network = ipaddress.IPv6Network("::ffff:0:0/96")
_IPV4_COMPATIBLE_PREFIX: ipaddress.IPv6Network = ipaddress.IPv6Network("::/96")


@dataclass(frozen=True, slots=True)
class ScrapeRequest:
    """Параметри запиту для веб-імпорту глав книги."""

    urls: tuple[str, ...]
    content_selector: str
    title_selector: str | None = None
    book_title: str = "Веб-імпорт"


def _is_disallowed_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Перевіряє, чи належить IP-адреса до приватних, локальних або службових діапазонів."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip in _NAT64_LOCAL_USE_PREFIX:
            return True
        if ip.is_unspecified or ip.is_loopback:
            return True
        if ip in _NAT64_WELL_KNOWN_PREFIX:
            embedded_v4 = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
            return _is_disallowed_ip(embedded_v4)
        if ip.ipv4_mapped is not None and _is_disallowed_ip(ip.ipv4_mapped):
            return True
        if ip in _IPV4_TRANSLATED_PREFIX:
            embedded_v4 = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
            if _is_disallowed_ip(embedded_v4):
                return True
        if ip in _IPV4_COMPATIBLE_PREFIX:
            embedded_v4 = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
            if _is_disallowed_ip(embedded_v4):
                return True
        if ip.sixtofour is not None and _is_disallowed_ip(ip.sixtofour):
            return True
        if ip.teredo is not None:
            teredo_server, teredo_client = ip.teredo
            if _is_disallowed_ip(teredo_server) or _is_disallowed_ip(teredo_client):
                return True
    return (
        ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_private
        or not ip.is_global
    )


def _resolve_host_ips(
    hostname: str,
    *,
    resolver_fn: Callable[[str], Sequence[str]] | None = None,
) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Розв'язує доменне ім'я у список IP-адрес для перевірки SSRF (fail-closed)."""
    raw_ips: list[str] = []
    try:
        if resolver_fn is not None:
            raw_ips.extend(resolver_fn(hostname))
        else:
            addr_infos = socket.getaddrinfo(hostname, None)
            for _family, _type, _proto, _canonname, sockaddr in addr_infos:
                if sockaddr and isinstance(sockaddr[0], str):
                    raw_ips.append(sockaddr[0])
    except (socket.gaierror, UnicodeError) as exc:
        raise ScraperError(
            f"Не вдалося розв'язати DNS для хоста '{hostname}' (SSRF fail-closed): {exc}"
        ) from exc

    resolved: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for raw_ip in raw_ips:
        cleaned_ip = raw_ip.split("%", 1)[0].strip()
        if not cleaned_ip:
            continue
        try:
            resolved.append(ipaddress.ip_address(cleaned_ip))
        except ValueError:
            logger.debug(
                "Ігноровано некоректний IP '%s' під час DNS-розв'язання '%s'.",
                raw_ip,
                hostname,
            )

    if not resolved:
        raise ScraperError(
            f"DNS-розв'язання хоста '{hostname}' не повернуло жодної валідної IP-адреси "
            "(SSRF fail-closed)."
        )
    return resolved


def validate_and_resolve_scrape_url(
    url: str,
    *,
    allow_private_hosts: bool = False,
    resolver_fn: Callable[[str], Sequence[str]] | None = None,
) -> tuple[str, str | None]:
    """Валідує URL для скрапінгу та повертає (cleaned_url, pinned_ip) проти SSRF і TOCTOU."""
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

    if parsed.username is not None or parsed.password is not None:
        raise ScraperError(
            "URL із обліковими даними (userinfo) заборонено з міркувань безпеки (SSRF)."
        )

    hostname = parsed.hostname
    if not hostname:
        raise ScraperError(f"У URL '{cleaned}' відсутнє коректне ім'я хоста.")

    if allow_private_hosts:
        return cleaned, None

    normalized_host = hostname.lower().rstrip(".")
    if (
        not normalized_host
        or normalized_host == "localhost"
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

    if ip is not None:
        if _is_disallowed_ip(ip):
            raise ScraperError(
                f"Доступ до приватної або службової IP-адреси '{hostname}' заблоковано (SSRF)."
            )
        return cleaned, None

    resolved_ips = _resolve_host_ips(normalized_host, resolver_fn=resolver_fn)
    for resolved_ip in resolved_ips:
        if _is_disallowed_ip(resolved_ip):
            raise ScraperError(
                f"Домен '{hostname}' розв'язано у приватну або службову IP-адресу "
                f"'{resolved_ip}' (SSRF)."
            )

    return cleaned, str(resolved_ips[0])


def validate_scrape_url(
    url: str,
    *,
    allow_private_hosts: bool = False,
    resolver_fn: Callable[[str], Sequence[str]] | None = None,
) -> str:
    """Валідує URL для скрапінгу та блокує локальні/приватні адреси і DNS-rebinding (SSRF)."""
    cleaned, _pinned_ip = validate_and_resolve_scrape_url(
        url,
        allow_private_hosts=allow_private_hosts,
        resolver_fn=resolver_fn,
    )
    return cleaned


def _format_host_header(hostname: str, *, scheme: str, port: int | None) -> str:
    """Формує заголовок Host зі збереженням оригінального імені хоста і нестандартного порту."""
    display_host = f"[{hostname}]" if ":" in hostname and not hostname.startswith("[") else hostname
    default_port = 443 if scheme == "https" else 80
    if port is not None and port != default_port:
        return f"{display_host}:{port}"
    return display_host


def _encode_sni_hostname(hostname: str) -> bytes:
    """Кодує ім'я хоста для TLS SNI (ASCII або IDNA для інтернаціоналізованих доменів)."""
    try:
        return hostname.encode("ascii")
    except UnicodeEncodeError:
        return hostname.encode("idna")


class _PinnedIPTransport(httpx.BaseTransport):
    """HTTP-транспорт, що закріплює запит за перевіреним IP проти DNS-rebinding (TOCTOU)."""

    def __init__(
        self,
        *,
        pinned_ip: str,
        inner: httpx.BaseTransport | None = None,
    ) -> None:
        self._pinned_ip = pinned_ip
        self._inner: httpx.BaseTransport = (
            inner if inner is not None else httpx.HTTPTransport(trust_env=False)
        )

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        original_hostname = request.url.host
        ascii_hostname_bytes = _encode_sni_hostname(original_hostname)
        ascii_hostname = ascii_hostname_bytes.decode("ascii")
        scheme = request.url.scheme.lower()
        target_host = (
            f"[{self._pinned_ip}]"
            if ":" in self._pinned_ip and not self._pinned_ip.startswith("[")
            else self._pinned_ip
        )
        rewritten_url = request.url.copy_with(host=target_host)

        headers = request.headers.copy()
        headers["host"] = _format_host_header(
            ascii_hostname,
            scheme=scheme,
            port=request.url.port,
        )

        extensions = dict(request.extensions)
        if scheme == "https":
            extensions["sni_hostname"] = ascii_hostname_bytes

        pinned_request = httpx.Request(
            method=request.method,
            url=rewritten_url,
            headers=headers,
            stream=request.stream,
            extensions=extensions,
        )
        return self._inner.handle_request(pinned_request)

    def close(self) -> None:
        self._inner.close()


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


def _read_stream_bounded(response: httpx.Response, *, max_bytes: int) -> bytes:
    """Читає потокову HTTP-відповідь із раннім перериванням при перевищенні ліміту байтів."""
    content_length_raw = response.headers.get("content-length")
    if content_length_raw is not None:
        try:
            content_length = int(content_length_raw.strip())
        except ValueError:
            content_length = None
        if content_length is not None and content_length > max_bytes:
            raise ScraperError(
                f"Розмір HTML-відповіді ({content_length} байт) перевищує ліміт "
                f"{max_bytes} байт."
            )

    chunks: list[bytes] = []
    total_bytes = 0
    for chunk in response.iter_bytes():
        if not chunk:
            continue
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise ScraperError(
                f"Розмір HTML-відповіді (>{max_bytes} байт) перевищує ліміт "
                f"{max_bytes} байт."
            )
        chunks.append(chunk)
    return b"".join(chunks)


class WebScraper(BaseParser):
    """Веб-парсер глав художніх текстів із підтримкою CSS-селекторів та SSRF-захистом."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        timeout_seconds: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        allow_private_hosts: bool = False,
        max_bytes: int | None = None,
        resolver_fn: Callable[[str], Sequence[str]] | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ScraperError("Таймаут HTTP-запиту має бути додатним числом.")
        self._settings = settings or get_settings()
        resolved_max_bytes = (
            max_bytes
            if max_bytes is not None
            else (self._settings.max_upload_size_bytes or MAX_UPLOAD_SIZE_BYTES)
        )
        if resolved_max_bytes <= 0:
            raise ScraperError("Ліміт розміру відповіді (max_bytes) має бути додатним числом.")
        self._timeout_seconds = timeout_seconds
        self._transport = transport
        self._allow_private_hosts = allow_private_hosts
        self._max_bytes = resolved_max_bytes
        self._resolver_fn = resolver_fn

    def fetch_html(self, url: str, *, max_bytes: int | None = None) -> str:
        """Завантажує HTML-сторінку з перевіркою SSRF, ручними редиректами та потоковим лімітом."""
        effective_max_bytes = self._max_bytes if max_bytes is None else max_bytes
        if effective_max_bytes <= 0:
            raise ScraperError("Ліміт розміру відповіді (max_bytes) має бути додатним числом.")

        current_url, pinned_ip = validate_and_resolve_scrape_url(
            url,
            allow_private_hosts=self._allow_private_hosts,
            resolver_fn=self._resolver_fn,
        )
        content_bytes = b""

        try:
            for redirect_hop in range(MAX_REDIRECTS + 1):
                hop_transport: httpx.BaseTransport | None
                if self._transport is not None:
                    hop_transport = self._transport
                elif pinned_ip is not None:
                    hop_transport = _PinnedIPTransport(pinned_ip=pinned_ip)
                else:
                    hop_transport = None

                with (
                    httpx.Client(
                        timeout=self._timeout_seconds,
                        follow_redirects=False,
                        transport=hop_transport,
                        trust_env=False,
                    ) as client,
                    client.stream("GET", current_url) as response,
                ):
                    if response.status_code in REDIRECT_STATUS_CODES:
                        if redirect_hop >= MAX_REDIRECTS:
                            raise ScraperError(
                                f"Перевищено максимальну кількість перенаправлень "
                                f"({MAX_REDIRECTS}) для '{current_url}'."
                            )
                        location = response.headers.get("location")
                        if not location or not location.strip():
                            raise ScraperError(
                                f"Сервер повернув редирект {response.status_code} без "
                                f"заголовка Location для '{current_url}'."
                            )
                        prev_scheme = urlparse(current_url).scheme.lower()
                        next_url = urljoin(current_url, location.strip())
                        next_scheme = urlparse(next_url).scheme.lower()
                        current_url, pinned_ip = validate_and_resolve_scrape_url(
                            next_url,
                            allow_private_hosts=self._allow_private_hosts,
                            resolver_fn=self._resolver_fn,
                        )
                        if prev_scheme == "https" and next_scheme == "http":
                            raise ScraperError(
                                f"Редирект зі зниженням схеми (https -> http) "
                                f"на '{next_url}' заблоковано."
                            )
                        continue

                    response.raise_for_status()
                    content_bytes = _read_stream_bounded(
                        response,
                        max_bytes=effective_max_bytes,
                    )
                    break
        except ScraperError:
            raise
        except httpx.HTTPError as exc:
            logger.warning("Помилка HTTP під час завантаження '%s': %s", current_url, exc)
            raise ScraperError(f"Не вдалося завантажити сторінку '{current_url}': {exc}") from exc

        try:
            return decode_bytes_to_utf8(content_bytes)
        except EncodingError as exc:
            raise ScraperError(
                f"Не вдалося декодувати HTML зі сторінки '{current_url}': {exc}"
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
