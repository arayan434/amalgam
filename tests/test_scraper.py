"""Тести модуля Web Scraper (SSRF-захист, CSS-селектори, MockTransport, SmartIngestor)."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from sqlmodel import col, select

from app.core.config import Settings
from app.core.exceptions import ScraperError
from app.db.models import Chapter, Project
from app.db.session import create_db_engine, get_session, init_db
from app.services.ingestor import SmartIngestor
from app.services.scraper import (
    ScrapeRequest,
    WebScraper,
    _is_disallowed_ip,
    _PinnedIPTransport,
    validate_and_resolve_scrape_url,
    validate_scrape_url,
)

_PUBLIC_RESOLVER = lambda _host: ["93.184.216.34"]  # noqa: E731


def test_multi_url_scraping_formatting_and_commit(tmp_data_dir: Path) -> None:
    pages: dict[str, str] = {
        "https://novel.example.com/ch1": """<!DOCTYPE html>
<html>
<head><title>Ignored Page Title</title><style>.ad { display: none; }</style></head>
<body>
  <script>console.log("ads");</script>
  <noscript>Enable JS</noscript>
  <h1 class="chapter-title">Глава 1: Пробудження</h1>
  <div class="chapter-body">
    <p>Перший абзац із <em>важливим курсивом</em>!</p>
    <hr>
    <p>Текст після <i>розділювача</i>.</p>
  </div>
</body>
</html>""",
        "https://novel.example.com/ch2": """<!DOCTYPE html>
<html>
<body>
  <h1 class="chapter-title">Глава 2: Випробування</h1>
  <div class="chapter-body">
    <p>Друга глава почалася.</p>
    <p>Фінальний абзац.</p>
  </div>
</body>
</html>""",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        html_body = pages.get(str(request.url))
        if html_body is None:
            return httpx.Response(404, text="Not Found")
        return httpx.Response(200, text=html_body)

    settings = Settings(data_dir=tmp_data_dir)
    engine = create_db_engine(settings.db_path)
    init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)

    try:
        with get_session(engine) as session:
            project = Project(title="Веб-книга")
            session.add(project)
            session.flush()
            assert project.id is not None
            project_id = project.id

        scraper = WebScraper(
            settings=settings,
            transport=httpx.MockTransport(handler),
            resolver_fn=_PUBLIC_RESOLVER,
        )
        preview = scraper.scrape_urls(
            [
                "https://novel.example.com/ch1",
                "https://novel.example.com/ch2",
            ],
            content_selector="div.chapter-body",
            title_selector="h1.chapter-title",
            book_title="Хроніки Амальгами",
        )

        assert preview.source_name == "https://novel.example.com/ch1"
        assert preview.title == "Хроніки Амальгами"
        assert len(preview.chapters) == 2

        ch1, ch2 = preview.chapters
        assert ch1.chapter_number == 1
        assert ch1.title == "Глава 1: Пробудження"
        assert "*важливим курсивом*" in ch1.raw_text
        assert "*розділювача*" in ch1.raw_text
        assert "\n\n***\n\n" in ch1.raw_text
        assert "console.log" not in ch1.raw_text
        assert "Enable JS" not in ch1.raw_text
        assert "display: none" not in ch1.raw_text

        assert ch2.chapter_number == 2
        assert ch2.title == "Глава 2: Випробування"
        assert ch2.raw_text == "Друга глава почалася.\n\nФінальний абзац."

        ingestor = SmartIngestor(engine=engine, settings=settings)
        commit_result = ingestor.commit_preview(project_id, preview)
        assert commit_result.imported_chapters == 2
        assert commit_result.skipped_duplicates == 0

        # Повторний коміт дедуплікує глави за content_hash
        duplicate_commit = ingestor.commit_preview(project_id, preview)
        assert duplicate_commit.imported_chapters == 0
        assert duplicate_commit.skipped_duplicates == 2

        with get_session(engine) as session:
            saved = session.exec(
                select(Chapter)
                .where(Chapter.project_id == project_id)
                .order_by(col(Chapter.chapter_number))
            ).all()
            assert len(saved) == 2
            assert saved[0].title == "Глава 1: Пробудження"
            assert saved[1].content_hash == ch2.content_hash
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    "blocked_url",
    [
        "",
        "   ",
        "file:///etc/passwd",
        "ftp://example.com/book.html",
        "https:///no-host",
        "http://127.0.0.1/secret",
        "http://169.254.169.254/latest",
        "http://localhost:8080",
        "http://10.0.0.1/internal",
        "http://192.168.1.50/admin",
        "http://[::1]/secret",
        "http://service.local/api",
        "http://metadata.internal/token",
    ],
)
def test_validate_scrape_url_blocks_unsafe_and_ssrf_targets(blocked_url: str) -> None:
    with pytest.raises(ScraperError):
        validate_scrape_url(blocked_url)


def test_validate_scrape_url_allows_private_when_explicitly_enabled() -> None:
    assert (
        validate_scrape_url("http://127.0.0.1:8080/ch1", allow_private_hosts=True)
        == "http://127.0.0.1:8080/ch1"
    )
    assert (
        validate_scrape_url("http://localhost:8080/ch1", allow_private_hosts=True)
        == "http://localhost:8080/ch1"
    )


def test_redirect_to_private_host_is_blocked_by_ssrf_guard(tmp_data_dir: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://public.example.com/redirect":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1/secret"})
        return httpx.Response(200, text="<article><p>Secret</p></article>")

    scraper = WebScraper(
        settings=Settings(data_dir=tmp_data_dir),
        transport=httpx.MockTransport(handler),
        resolver_fn=_PUBLIC_RESOLVER,
    )
    with pytest.raises(ScraperError, match="SSRF"):
        scraper.fetch_html("https://public.example.com/redirect")


def test_http_404_and_transport_errors_raise_scraper_error(tmp_data_dir: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "missing" in str(request.url):
            return httpx.Response(404, text="Not Found")
        raise httpx.ConnectError("Connection refused", request=request)

    scraper = WebScraper(
        settings=Settings(data_dir=tmp_data_dir),
        transport=httpx.MockTransport(handler),
        resolver_fn=_PUBLIC_RESOLVER,
    )

    with pytest.raises(ScraperError):
        scraper.fetch_html("https://novel.example.com/missing")

    with pytest.raises(ScraperError):
        scraper.fetch_html("https://novel.example.com/unreachable")


def test_missing_or_invalid_css_selector_and_empty_text_raise_scraper_error(
    tmp_data_dir: Path,
) -> None:
    scraper = WebScraper(settings=Settings(data_dir=tmp_data_dir))
    html = (
        "<html><body><article><p>Реальний текст</p></article>"
        "<div class='only-script'><script>var x = 1;</script></div></body></html>"
    )

    with pytest.raises(ScraperError):
        scraper.extract_chapter_from_html(html, content_selector="div.does-not-exist")

    with pytest.raises(ScraperError):
        scraper.extract_chapter_from_html(html, content_selector="div..[[invalid")

    with pytest.raises(ScraperError):
        scraper.extract_chapter_from_html(html, content_selector="   ")

    with pytest.raises(ScraperError):
        scraper.extract_chapter_from_html(html, content_selector="div.only-script")


def test_oversized_response_and_bad_encoding_raise_scraper_error(tmp_data_dir: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "huge" in str(request.url):
            return httpx.Response(200, content=b"A" * 128)
        return httpx.Response(200, content=b"\x98\xfe\xff")

    settings = Settings(data_dir=tmp_data_dir, max_upload_size_bytes=64)
    scraper = WebScraper(
        settings=settings,
        transport=httpx.MockTransport(handler),
        resolver_fn=_PUBLIC_RESOLVER,
    )

    with pytest.raises(ScraperError, match="ліміт"):
        scraper.fetch_html("https://novel.example.com/huge")

    with pytest.raises(ScraperError, match="декодувати"):
        scraper.fetch_html("https://novel.example.com/bad-bytes")


def test_parse_supports_scrape_request_single_url_and_custom_pattern(tmp_data_dir: Path) -> None:
    html = """<!DOCTYPE html>
<html>
<head><title>Збірник</title></head>
<body>
  <article>
    <p>=== ГЛАВА 1 ===</p>
    <p>Перший епізод.</p>
    <p>=== ГЛАВА 2 ===</p>
    <p>Другий епізод.</p>
  </article>
</body>
</html>"""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=html)

    scraper = WebScraper(
        settings=Settings(data_dir=tmp_data_dir),
        transport=httpx.MockTransport(handler),
        resolver_fn=_PUBLIC_RESOLVER,
    )

    # Рядок URL з дефолтним селектором article, main, body та custom_pattern
    preview_from_str = scraper.parse(
        "https://novel.example.com/omnibus",
        custom_pattern=r"^===\s*ГЛАВА\s+\d+\s*===$",
    )
    assert len(preview_from_str.chapters) == 2
    assert preview_from_str.chapters[0].raw_text == "Перший епізод."
    assert preview_from_str.chapters[1].raw_text == "Другий епізод."

    # ScrapeRequest
    req = ScrapeRequest(
        urls=("https://novel.example.com/omnibus",),
        content_selector="article",
        book_title="Моя веб-книга",
    )
    preview_from_req = scraper.parse(req)
    assert preview_from_req.title == "Моя веб-книга"
    assert len(preview_from_req.chapters) == 1
    assert preview_from_req.chapters[0].title == "Збірник"

    # Непідтримуваний тип джерела
    with pytest.raises(ScraperError):
        scraper.parse(12345)


@pytest.mark.parametrize(
    "rebound_ip",
    [
        "127.0.0.1",
        "169.254.169.254",
        "10.0.0.1",
        "::1",
    ],
)
def test_dns_rebinding_returning_private_ip_is_blocked(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    rebound_ip: str,
) -> None:
    def fake_getaddrinfo(
        host: str,
        _port: object,
        *_args: object,
        **_kwargs: object,
    ) -> list[tuple[object, object, int, str, tuple[str, int]]]:
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", (rebound_ip, 0)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    with pytest.raises(ScraperError, match="SSRF"):
        validate_scrape_url("https://rebind.example.com/ch1")

    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, text="<article><p>Should never fetch</p></article>")

    scraper = WebScraper(
        settings=Settings(data_dir=tmp_data_dir),
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ScraperError, match="SSRF"):
        scraper.fetch_html("https://rebind.example.com/ch1")
    assert called is False

    # Коли DNS недоступний (gaierror), SSRF-захист працює fail-closed і блокує запит
    def offline_getaddrinfo(*_args: object, **_kwargs: object) -> list[object]:
        raise socket.gaierror("DNS unavailable")

    monkeypatch.setattr(socket, "getaddrinfo", offline_getaddrinfo)
    with pytest.raises(ScraperError, match="fail-closed"):
        validate_scrape_url("https://novel.example.com/ch1")


def test_manual_redirect_chain_and_loop_limit(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def public_or_rebind_getaddrinfo(
        host: str,
        _port: object,
        *_args: object,
        **_kwargs: object,
    ) -> list[tuple[object, object, int, str, tuple[str, int]]]:
        if host == "rebind.example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("169.254.169.254", 0))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", public_or_rebind_getaddrinfo)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/hop0":
            return httpx.Response(301, headers={"Location": "/hop1"})
        if path == "/hop1":
            return httpx.Response(302, headers={"Location": "hop2"})
        if path == "/hop2":
            return httpx.Response(303, headers={"Location": "https://cdn.example.org/hop3"})
        if path == "/hop3":
            return httpx.Response(307, headers={"Location": "/hop4"})
        if path == "/hop4":
            return httpx.Response(308, headers={"Location": "/final"})
        if path == "/final":
            return httpx.Response(200, text="<article><p>Успіх після 5 хопів.</p></article>")
        if path == "/too-many-start":
            return httpx.Response(302, headers={"Location": "/too-many-1"})
        if path.startswith("/too-many-"):
            step = int(path.removeprefix("/too-many-"))
            return httpx.Response(302, headers={"Location": f"/too-many-{step + 1}"})
        if path == "/no-location":
            return httpx.Response(302)
        if path == "/to-rebind":
            return httpx.Response(302, headers={"Location": "https://rebind.example.com/secret"})
        if request.url.host == "rebind.example.com":
            raise AssertionError("HTTP request should not be sent to DNS-rebound host")
        return httpx.Response(404, text="Not found")

    scraper = WebScraper(
        settings=Settings(data_dir=tmp_data_dir),
        transport=httpx.MockTransport(handler),
    )

    # Рівно 5 редиректів (301/302/303/307/308, включно з відносними Location) дозволено
    html_text = scraper.fetch_html("https://novel.example.com/hop0")
    assert "Успіх після 5 хопів." in html_text

    # Більше 5 редиректів заблоковано
    with pytest.raises(ScraperError, match="перенаправлень"):
        scraper.fetch_html("https://novel.example.com/too-many-start")

    # Редирект без Location заблоковано
    with pytest.raises(ScraperError, match="Location"):
        scraper.fetch_html("https://novel.example.com/no-location")

    # Редирект на домен, що розв'язується у приватний IP, заблоковано до запиту
    with pytest.raises(ScraperError, match="SSRF"):
        scraper.fetch_html("https://novel.example.com/to-rebind")


def test_streaming_size_cap_aborts_before_oom(tmp_data_dir: Path) -> None:
    chunks_yielded = 0

    class HugeStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            nonlocal chunks_yielded
            for _ in range(100):
                chunks_yielded += 1
                yield b"X" * 1024

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/huge-stream":
            return httpx.Response(200, stream=HugeStream())
        if request.url.path == "/huge-header":
            return httpx.Response(
                200,
                headers={"Content-Length": "999999999"},
                stream=HugeStream(),
            )
        return httpx.Response(200, text="<article><p>Small</p></article>")

    scraper = WebScraper(
        settings=Settings(data_dir=tmp_data_dir),
        transport=httpx.MockTransport(handler),
        max_bytes=2048,
        resolver_fn=_PUBLIC_RESOLVER,
    )

    with pytest.raises(ScraperError, match="ліміт"):
        scraper.fetch_html("https://novel.example.com/huge-stream")
    assert chunks_yielded <= 3

    chunks_yielded = 0
    with pytest.raises(ScraperError, match="ліміт"):
        scraper.fetch_html("https://novel.example.com/huge-header")
    assert chunks_yielded == 0


@pytest.mark.parametrize(
    "blocked_ip",
    [
        "127.0.0.1",
        "10.0.0.1",
        "100.64.0.1",
        "169.254.169.254",
        "192.0.2.1",
        "224.0.0.1",
        "ff02::1",
        "::",
        "::1",
        "::127.0.0.1",
        "::169.254.169.254",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
        "::ffff:0:127.0.0.1",
        "::ffff:0:169.254.169.254",
        "64:ff9b::127.0.0.1",
        "64:ff9b::169.254.169.254",
        "64:ff9b::10.0.0.1",
        "64:ff9b:1::127.0.0.1",
        "64:ff9b:1::192.168.1.1",
        "64:ff9b:1::93.184.216.34",
        "2002:7f00:0001::1",
        "2001:0000:4136:e378:8000:63bf:3fff:fdd2",
    ],
)
def test_is_disallowed_ip_blocks_non_global_and_embedded_ipv4(blocked_ip: str) -> None:
    assert _is_disallowed_ip(ipaddress.ip_address(blocked_ip)) is True


def test_is_disallowed_ip_allows_public_addresses() -> None:
    assert _is_disallowed_ip(ipaddress.ip_address("93.184.216.34")) is False
    assert _is_disallowed_ip(ipaddress.ip_address("64:ff9b::93.184.216.34")) is False


def test_resolve_host_ips_fail_closed_on_empty_or_invalid_results() -> None:
    with pytest.raises(ScraperError, match="fail-closed"):
        validate_and_resolve_scrape_url(
            "https://empty.example.com/ch1",
            resolver_fn=lambda _h: [],
        )
    with pytest.raises(ScraperError, match="fail-closed"):
        validate_and_resolve_scrape_url(
            "https://badip.example.com/ch1",
            resolver_fn=lambda _h: ["not-an-ip", "   "],
        )


def test_validate_and_resolve_scrape_url_returns_pinned_ip_rules() -> None:
    url, pinned = validate_and_resolve_scrape_url(
        "https://public.example.com/ch1",
        resolver_fn=lambda _h: ["93.184.216.34", "93.184.216.35"],
    )
    assert url == "https://public.example.com/ch1"
    assert pinned == "93.184.216.34"

    # IP-літерал і allow_private_hosts повертають pinned_ip=None
    url_ip, pinned_ip = validate_and_resolve_scrape_url("https://93.184.216.34/ch1")
    assert url_ip == "https://93.184.216.34/ch1"
    assert pinned_ip is None

    url_priv, pinned_priv = validate_and_resolve_scrape_url(
        "http://127.0.0.1:8080/ch1",
        allow_private_hosts=True,
    )
    assert url_priv == "http://127.0.0.1:8080/ch1"
    assert pinned_priv is None


def test_pinned_ip_transport_rewrites_url_preserves_host_and_sets_sni() -> None:
    captured: list[httpx.Request] = []
    closed = False

    class _RecordingTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, text="ok")

        def close(self) -> None:
            nonlocal closed
            closed = True

    # HTTPS зі стандартним портом та IPv4 pin
    t_v4 = _PinnedIPTransport(pinned_ip="93.184.216.34", inner=_RecordingTransport())
    try:
        req = httpx.Request("GET", "https://novel.example.com/ch1")
        resp = t_v4.handle_request(req)
        assert resp.status_code == 200
        sent = captured[-1]
        assert sent.url.host == "93.184.216.34"
        assert sent.headers["host"] == "novel.example.com"
        assert sent.extensions["sni_hostname"] == b"novel.example.com"

        # Нестандартний порт має зберігатися у Host
        req_port = httpx.Request("GET", "https://novel.example.com:8443/ch1")
        t_v4.handle_request(req_port)
        assert captured[-1].headers["host"] == "novel.example.com:8443"
        assert captured[-1].url.port == 8443

        # HTTP не повинен встановлювати sni_hostname
        req_http = httpx.Request("GET", "http://novel.example.com:8080/ch1")
        t_v4.handle_request(req_http)
        assert captured[-1].headers["host"] == "novel.example.com:8080"
        assert "sni_hostname" not in captured[-1].extensions

        # IDNA-домен має кодуватися у punycode для SNI
        req_idna = httpx.Request("GET", "https://книга.example/ch1")
        t_v4.handle_request(req_idna)
        assert captured[-1].extensions["sni_hostname"] == "книга.example".encode("idna")
    finally:
        t_v4.close()
    assert closed is True

    # IPv6 pin має братися у квадратні дужки
    captured_v6: list[httpx.Request] = []

    class _RecordingV6(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            captured_v6.append(request)
            return httpx.Response(200, text="ok")

    t_v6 = _PinnedIPTransport(pinned_ip="2606:2800:220:1:248:1893:25c8:1946", inner=_RecordingV6())
    t_v6.handle_request(httpx.Request("GET", "https://novel.example.com/ch1"))
    assert str(captured_v6[0].url).startswith("https://[2606:2800:220:1:248:1893:25c8:1946]/ch1")
    assert captured_v6[0].headers["host"] == "novel.example.com"
    assert captured_v6[0].extensions["sni_hostname"] == b"novel.example.com"
    t_v6.close()


def test_fetch_html_uses_pinned_transport_and_blocks_rebind_per_hop(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_pins: list[str] = []
    dns_calls = 0

    def fake_resolver(host: str) -> list[str]:
        nonlocal dns_calls
        dns_calls += 1
        if host == "first.example.com":
            return ["93.184.216.34"]
        if host == "second.example.com":
            return ["93.184.216.35"]
        return ["127.0.0.1"]

    class _FakePinnedTransport(httpx.BaseTransport):
        def __init__(self, *, pinned_ip: str, inner: httpx.BaseTransport | None = None) -> None:
            self.pinned_ip = pinned_ip
            seen_pins.append(pinned_ip)

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.host == "first.example.com":
                return httpx.Response(
                    302,
                    headers={"Location": "https://second.example.com/final"},
                )
            return httpx.Response(200, text="<article><p>Закріплено!</p></article>")

    monkeypatch.setattr("app.services.scraper._PinnedIPTransport", _FakePinnedTransport)
    scraper = WebScraper(
        settings=Settings(data_dir=tmp_data_dir),
        resolver_fn=fake_resolver,
    )
    html_text = scraper.fetch_html("https://first.example.com/start")
    assert "Закріплено!" in html_text
    assert seen_pins == ["93.184.216.34", "93.184.216.35"]
    assert dns_calls == 2


def test_scraper_rejects_userinfo_https_downgrade_idna_error_and_disables_trust_env(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. URL з userinfo блокується
    with pytest.raises(ScraperError, match="userinfo"):
        validate_scrape_url("https://user:pass@novel.example.com/ch1")
    with pytest.raises(ScraperError, match="userinfo"):
        validate_scrape_url("https://novel.example.com@93.184.216.34/ch1")

    # 2. UnicodeError (некоректна IDNA-мітка) -> ScraperError (fail-closed)
    def bad_idna_getaddrinfo(*_args: object, **_kwargs: object) -> list[object]:
        raise UnicodeError("label too long")

    monkeypatch.setattr(socket, "getaddrinfo", bad_idna_getaddrinfo)
    with pytest.raises(ScraperError, match="fail-closed"):
        validate_scrape_url("https://invalid.example.com/ch1")

    # 3. Редирект зі зниженням схеми https -> http блокується
    def downgrade_handler(request: httpx.Request) -> httpx.Response:
        if request.url.scheme == "https":
            return httpx.Response(302, headers={"Location": "http://novel.example.com/plain"})
        raise AssertionError("HTTP request must not follow https -> http downgrade")

    scraper = WebScraper(
        settings=Settings(data_dir=tmp_data_dir),
        transport=httpx.MockTransport(downgrade_handler),
        resolver_fn=_PUBLIC_RESOLVER,
    )
    with pytest.raises(ScraperError, match="https -> http"):
        scraper.fetch_html("https://novel.example.com/secure")

    # 4. trust_env=False у _PinnedIPTransport та httpx.Client усередині fetch_html()
    captured_transport_kwargs: list[dict[str, object]] = []
    real_http_transport = httpx.HTTPTransport

    def _recording_http_transport(*args: object, **kwargs: object) -> httpx.HTTPTransport:
        captured_transport_kwargs.append(dict(kwargs))
        return real_http_transport(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "HTTPTransport", _recording_http_transport)
    pinned = _PinnedIPTransport(pinned_ip="93.184.216.34")
    pinned.close()
    assert captured_transport_kwargs == [{"trust_env": False}]

    captured_client_kwargs: list[dict[str, object]] = []
    real_client = httpx.Client

    def _recording_client(*args: object, **kwargs: object) -> httpx.Client:
        captured_client_kwargs.append(dict(kwargs))
        return real_client(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "Client", _recording_client)
    scraper_ok = WebScraper(
        settings=Settings(data_dir=tmp_data_dir),
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, text="<article><p>OK</p></article>")
        ),
        resolver_fn=_PUBLIC_RESOLVER,
    )
    assert "OK" in scraper_ok.fetch_html("https://novel.example.com/ok")
    assert captured_client_kwargs[-1]["trust_env"] is False
