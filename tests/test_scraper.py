"""Тести модуля Web Scraper (SSRF-захист, CSS-селектори, MockTransport, SmartIngestor)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from sqlmodel import col, select

from app.core.config import Settings
from app.core.exceptions import ScraperError
from app.db.models import Chapter, Project
from app.db.session import create_db_engine, get_session, init_db
from app.services.ingestor import SmartIngestor
from app.services.scraper import ScrapeRequest, WebScraper, validate_scrape_url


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

        scraper = WebScraper(settings=settings, transport=httpx.MockTransport(handler))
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
    scraper = WebScraper(settings=settings, transport=httpx.MockTransport(handler))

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
