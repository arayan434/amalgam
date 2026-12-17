"""Тести модуля Smart Ingestor (.txt, .md, .fb2, .epub, ліміти, дедуплікація, медіа)."""

from __future__ import annotations

import base64
import io
import zipfile
from pathlib import Path
from typing import Any, Literal

import pytest
from ebooklib import epub
from sqlmodel import Session as SqlSession
from sqlmodel import col, select

from app.core.config import Settings
from app.core.exceptions import (
    FileSizeLimitError,
    IngestionError,
    InvalidRegexError,
    UnsupportedFormatError,
)
from app.db.models import Chapter, MediaAsset, Project
from app.db.session import create_db_engine, get_session, init_db
from app.services.ingestor import (
    ExtractedMedia,
    IngestPreview,
    ParsedChapter,
    SmartIngestor,
    compute_content_hash,
)

TINY_PNG_BYTES: bytes = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _setup_ingestor(tmp_data_dir: Path, *, max_bytes: int = 50 * 1024 * 1024) -> tuple[
    SmartIngestor,
    Settings,
    int,
    object,
]:
    settings = Settings(data_dir=tmp_data_dir, max_upload_size_bytes=max_bytes)
    engine = create_db_engine(settings.db_path)
    init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)
    with get_session(engine) as session:
        project = Project(title="Ingest Test")
        session.add(project)
        session.flush()
        assert project.id is not None
        project_id = project.id
    return SmartIngestor(engine=engine, settings=settings), settings, project_id, engine


def test_txt_multilingual_splitting_and_deduplication(tmp_data_dir: Path) -> None:
    ingestor, _settings, project_id, engine = _setup_ingestor(tmp_data_dir)
    try:
        novel_txt = tmp_data_dir / "novel.txt"
        novel_txt.write_text(
            "제1화 시작\nПерший абзац корейської новели.\n\n"
            "Chapter 2 Awakening\nДругий абзац англійською.\n\n"
            "Глава 3 Фінал\nТретій абзац українською.\n",
            encoding="utf-8",
        )

        preview = ingestor.parse(novel_txt)
        assert len(preview.chapters) == 3
        assert preview.chapters[0].title == "제1화 시작"
        assert preview.chapters[1].title == "Chapter 2 Awakening"
        assert preview.chapters[2].title == "Глава 3 Фінал"

        first_commit = ingestor.commit_preview(project_id, preview)
        assert first_commit.imported_chapters == 3
        assert first_commit.skipped_duplicates == 0

        # Повторний імпорт того ж файлу пропускає всі дублікати за content_hash
        second_commit = ingestor.commit_preview(project_id, preview)
        assert second_commit.imported_chapters == 0
        assert second_commit.skipped_duplicates == 3
    finally:
        engine.dispose()  # type: ignore[attr-defined]


def test_windows_1251_decoding_and_custom_regex(tmp_data_dir: Path) -> None:
    ingestor, _settings, _project_id, engine = _setup_ingestor(tmp_data_dir)
    try:
        cp1251_file = tmp_data_dir / "legacy.txt"
        content = (
            "=== ЕПІЗОД 1 ===\nТекст у кодуванні Windows-1251.\n"
            "=== ЕПІЗОД 2 ===\nДруга частина."
        )
        cp1251_file.write_bytes(content.encode("cp1251"))

        preview = ingestor.parse(cp1251_file, custom_pattern=r"^===\s*ЕПІЗОД\s+\d+\s*===$")
        assert len(preview.chapters) == 2
        assert "Windows-1251" in preview.chapters[0].raw_text

        with pytest.raises(InvalidRegexError):
            ingestor.parse(cp1251_file, custom_pattern=r"[invalid(")
    finally:
        engine.dispose()  # type: ignore[attr-defined]


def test_file_size_limit_and_unsupported_format(tmp_data_dir: Path) -> None:
    ingestor, _settings, _project_id, engine = _setup_ingestor(tmp_data_dir, max_bytes=32)
    try:
        big_file = tmp_data_dir / "too_big.txt"
        big_file.write_text("A" * 100, encoding="utf-8")
        with pytest.raises(FileSizeLimitError):
            ingestor.parse(big_file)

        bad_ext = tmp_data_dir / "book.docx"
        bad_ext.write_bytes(b"fake")
        with pytest.raises(UnsupportedFormatError):
            ingestor.parse(bad_ext)
    finally:
        engine.dispose()  # type: ignore[attr-defined]


def test_fb2_parsing_extracts_images_and_blocks_xxe(tmp_data_dir: Path) -> None:
    ingestor, settings, project_id, engine = _setup_ingestor(tmp_data_dir)
    try:
        img_b64 = base64.b64encode(TINY_PNG_BYTES).decode("ascii")
        fb2_xml = f"""<?xml version="1.0" encoding="utf-8"?>
<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0"
             xmlns:l="http://www.w3.org/1999/xlink">
  <description>
    <title-info>
      <author><first-name>Тарас</first-name><last-name>Тестовий</last-name></author>
      <book-title>Хроніки Амальгами</book-title>
    </title-info>
  </description>
  <body>
    <section>
      <title><p>Розділ 1</p></title>
      <p>Перший абзац із <emphasis>курсивом</emphasis>.</p>
      <image l:href="#pic1.png"/>
      <p>Текст після ілюстрації.</p>
    </section>
  </body>
  <binary id="pic1.png" content-type="image/png">{img_b64}</binary>
</FictionBook>
"""
        fb2_path = tmp_data_dir / "sample.fb2"
        fb2_path.write_text(fb2_xml, encoding="utf-8")

        preview = ingestor.parse(fb2_path)
        assert preview.title == "Хроніки Амальгами"
        assert preview.author == "Тарас Тестовий"
        assert len(preview.chapters) == 1
        assert "*курсивом*" in preview.chapters[0].raw_text
        assert "[[IMG:001]]" in preview.chapters[0].raw_text
        assert len(preview.media_items) == 1

        commit = ingestor.commit_preview(project_id, preview)
        assert commit.imported_chapters == 1
        assert commit.saved_media == 1

        with get_session(engine) as session:  # type: ignore[arg-type]
            assets = session.exec(select(MediaAsset)).all()
            assert len(assets) == 1
            assert assets[0].anchor_code == "[[IMG:001]]"
            saved_file = Path(assets[0].file_path)
            assert saved_file.exists()
            assert saved_file.resolve().is_relative_to(settings.media_dir.resolve())

        # XXE-захист через defusedxml
        xxe_fb2 = tmp_data_dir / "xxe.fb2"
        xxe_fb2.write_text(
            '<?xml version="1.0"?>'
            '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<FictionBook><body><section><p>&xxe;</p></section></body></FictionBook>",
            encoding="utf-8",
        )
        with pytest.raises(IngestionError):
            ingestor.parse(xxe_fb2)
    finally:
        engine.dispose()  # type: ignore[attr-defined]


def test_epub_parsing_and_media_extraction(tmp_data_dir: Path) -> None:
    ingestor, settings, project_id, engine = _setup_ingestor(tmp_data_dir)
    try:
        book = epub.EpubBook()
        book.set_identifier("amalgam-test-001")
        book.set_title("Тестовий EPUB")
        book.set_language("uk")
        book.add_author("Автор Тесту")

        img_item = epub.EpubItem(
            uid="img1",
            file_name="images/hero.png",
            media_type="image/png",
            content=TINY_PNG_BYTES,
        )
        book.add_item(img_item)

        ch1 = epub.EpubHtml(title="Глава 1", file_name="chap_01.xhtml", lang="uk")
        ch1.content = (
            "<html><body><h1>Глава 1</h1>"
            "<p>Початок пригоди з <em>думками</em>.</p>"
            '<p><img src="images/hero.png" alt="Hero"/></p>'
            "</body></html>"
        )
        ch2 = epub.EpubHtml(title="Глава 2", file_name="chap_02.xhtml", lang="uk")
        ch2.content = "<html><body><h1>Глава 2</h1><p>Продовження історії.</p></body></html>"

        book.add_item(ch1)
        book.add_item(ch2)
        book.spine = [ch1, ch2]
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())

        epub_path = tmp_data_dir / "sample.epub"
        epub.write_epub(str(epub_path), book)

        preview = ingestor.parse(epub_path)
        assert preview.title == "Тестовий EPUB"
        assert preview.author == "Автор Тесту"
        assert len(preview.chapters) == 2
        assert "[[IMG:001]]" in preview.chapters[0].raw_text
        assert "*думками*" in preview.chapters[0].raw_text

        commit = ingestor.commit_preview(project_id, preview)
        assert commit.imported_chapters == 2
        assert commit.saved_media == 1

        with get_session(engine) as session:  # type: ignore[arg-type]
            chapters = session.exec(select(Chapter)).all()
            assets = session.exec(select(MediaAsset)).all()
            assert len(chapters) == 2
            assert len(assets) == 1
            assert Path(assets[0].file_path).resolve().is_relative_to(settings.media_dir.resolve())
    finally:
        engine.dispose()  # type: ignore[attr-defined]


def test_epub_zip_bomb_and_cumulative_size_rejected(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    max_bytes = 32 * 1024
    ingestor, _settings, _project_id, engine = _setup_ingestor(tmp_data_dir, max_bytes=max_bytes)
    try:
        # 1) Один запис: стиснутий розмір ~1 КБ, розпакований 200 КБ (> max_bytes)
        single_bomb = tmp_data_dir / "single_bomb.epub"
        with zipfile.ZipFile(single_bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("mimetype", "application/epub+zip")
            zf.writestr("bomb.xhtml", "A" * (200 * 1024))
        assert single_bomb.stat().st_size < max_bytes
        with pytest.raises(FileSizeLimitError):
            ingestor.parse(single_bomb)

        # 2) Сумарний ліміт: кожен запис <= max_bytes (25 КБ),
        # але 3 записи = 75 КБ (> max_bytes * 2)
        cumulative_bomb = tmp_data_dir / "cumulative_bomb.epub"
        with zipfile.ZipFile(cumulative_bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx in range(3):
                zf.writestr(f"part_{idx}.txt", "B" * (25 * 1024))
        assert cumulative_bomb.stat().st_size < max_bytes
        with pytest.raises(FileSizeLimitError):
            ingestor.parse(cumulative_bomb)

        # 3) Підроблений заголовок info.file_size = 10 при потоці > max_bytes (читання чанками)
        spoofed_bomb = tmp_data_dir / "spoofed_header.epub"
        with zipfile.ZipFile(spoofed_bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("chap.xhtml", "C" * (120 * 1024))

        class _FakeSpoofedStream(io.BytesIO):
            def __init__(self, payload: bytes) -> None:
                super().__init__(payload)
                self.total_read = 0

            def read(self, size: int | None = -1) -> bytes:
                data = super().read(size)
                self.total_read += len(data)
                return data

        fake_stream = _FakeSpoofedStream(b"D" * (120 * 1024))
        real_zip_cls = zipfile.ZipFile

        class _SpoofedZipFile:
            def __init__(self, file: Path | str, mode: Literal["r"] = "r") -> None:
                self._inner: zipfile.ZipFile = real_zip_cls(file, mode)

            def __enter__(self) -> _SpoofedZipFile:
                self._inner.__enter__()
                return self

            def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
                self._inner.__exit__(exc_type, exc_val, exc_tb)

            def infolist(self) -> list[zipfile.ZipInfo]:
                infos = self._inner.infolist()
                for item in infos:
                    item.file_size = 10
                return infos

            def open(
                self,
                name: str | zipfile.ZipInfo,
                mode: str = "r",
                pwd: bytes | None = None,
            ) -> Any:
                return fake_stream

        monkeypatch.setattr(zipfile, "ZipFile", _SpoofedZipFile)
        with pytest.raises(FileSizeLimitError):
            ingestor.parse(spoofed_bomb)
        assert fake_stream.total_read <= max_bytes + 1
    finally:
        engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "bad_entry",
    [
        "../../evil.txt",
        "/etc/passwd",
        r"C:\evil\payload.xml",
    ],
)
def test_epub_zip_slip_traversal_rejected(tmp_data_dir: Path, bad_entry: str) -> None:
    ingestor, _settings, _project_id, engine = _setup_ingestor(tmp_data_dir)
    try:
        evil_epub = tmp_data_dir / "traversal.epub"
        with zipfile.ZipFile(evil_epub, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("mimetype", "application/epub+zip")
            zf.writestr(bad_entry, "pwned")

        with pytest.raises(IngestionError):
            ingestor.parse(evil_epub)
    finally:
        engine.dispose()  # type: ignore[attr-defined]


def test_malformed_and_xxe_xml_in_fb2_and_epub_rejected(tmp_data_dir: Path) -> None:
    ingestor, _settings, _project_id, engine = _setup_ingestor(tmp_data_dir)
    try:
        # 1) Пошкоджений XML у FB2
        malformed_fb2 = tmp_data_dir / "broken.fb2"
        malformed_fb2.write_text("<FictionBook><body><section><p>unclosed", encoding="utf-8")
        with pytest.raises(IngestionError):
            ingestor.parse(malformed_fb2)

        # 2) XXE у EPUB XHTML (пишемо напряму у ZIP, щоб ebooklib не зрізав DOCTYPE)
        xxe_epub = tmp_data_dir / "xxe.epub"
        with zipfile.ZipFile(xxe_epub, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("mimetype", "application/epub+zip")
            zf.writestr(
                "EPUB/chap_01.xhtml",
                '<?xml version="1.0"?>'
                '<!DOCTYPE html [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
                "<html><body><p>&xxe;</p></body></html>",
            )
        with pytest.raises(IngestionError):
            ingestor.parse(xxe_epub)

        # 3) XXE / пошкоджений XML у META-INF/container.xml всередині EPUB
        malformed_epub = tmp_data_dir / "broken_container.epub"
        with zipfile.ZipFile(malformed_epub, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("mimetype", "application/epub+zip")
            zf.writestr("META-INF/container.xml", "<container><broken></container>")
        with pytest.raises(IngestionError):
            ingestor.parse(malformed_epub)
    finally:
        engine.dispose()  # type: ignore[attr-defined]


def test_media_svg_blocked_and_rollback_cleans_up_files_on_db_failure(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ingestor, settings, project_id, engine = _setup_ingestor(tmp_data_dir)
    try:
        # 1) SVG у FB2 блокується і не потрапляє у медіа
        svg_bytes = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
        svg_b64 = base64.b64encode(svg_bytes).decode("ascii")
        fb2_svg = tmp_data_dir / "with_svg.fb2"
        fb2_svg.write_text(
            f"""<?xml version="1.0" encoding="utf-8"?>
<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0"
             xmlns:l="http://www.w3.org/1999/xlink">
  <body><section><p>Текст глави.</p><image l:href="#evil.svg"/></section></body>
  <binary id="evil.svg" content-type="image/svg+xml">{svg_b64}</binary>
</FictionBook>""",
            encoding="utf-8",
        )
        svg_preview = ingestor.parse(fb2_svg)
        assert svg_preview.media_items == []

        # 2) Прямий commit_preview із SVG відхиляється з IngestionError і без орфан-файлів
        project_media_dir = settings.media_dir / f"project_{project_id}"
        bad_preview = IngestPreview(
            source_name="manual.fb2",
            title="Test",
            chapters=[
                ParsedChapter(
                    chapter_number=1,
                    title="Глава 1",
                    raw_text="Текст [[IMG:001]]",
                    content_hash=compute_content_hash("Текст [[IMG:001]]"),
                    media_anchors=("[[IMG:001]]",),
                )
            ],
            media_items=[
                ExtractedMedia(
                    anchor_code="[[IMG:001]]",
                    data=TINY_PNG_BYTES,
                    mime_type="image/png",
                    suggested_ext=".png",
                ),
                ExtractedMedia(
                    anchor_code="[[IMG:002]]",
                    data=b"<svg></svg>",
                    mime_type="image/svg+xml",
                    suggested_ext=".svg",
                ),
            ],
        )
        with pytest.raises(IngestionError):
            ingestor.commit_preview(project_id, bad_preview)

        assert not list(project_media_dir.glob("*")) if project_media_dir.exists() else True
        with get_session(engine) as session:  # type: ignore[arg-type]
            assert session.exec(select(Chapter)).all() == []
            assert session.exec(select(MediaAsset)).all() == []

        # 3) Відкат при збої commit у БД: уже записаний на диск PNG видаляється
        valid_preview = IngestPreview(
            source_name="manual.fb2",
            title="Test",
            chapters=[
                ParsedChapter(
                    chapter_number=1,
                    title="Глава 1",
                    raw_text="Унікальний текст [[IMG:001]]",
                    content_hash=compute_content_hash("Унікальний текст [[IMG:001]]"),
                    media_anchors=("[[IMG:001]]",),
                )
            ],
            media_items=[
                ExtractedMedia(
                    anchor_code="[[IMG:001]]",
                    data=TINY_PNG_BYTES,
                    mime_type="image/png",
                    suggested_ext=".png",
                )
            ],
        )

        def _failing_commit(self: Any) -> None:
            raise RuntimeError("Simulated DB commit failure")

        monkeypatch.setattr(SqlSession, "commit", _failing_commit)
        with pytest.raises(RuntimeError, match="Simulated DB commit failure"):
            ingestor.commit_preview(project_id, valid_preview)

        assert not list(project_media_dir.glob("*")) if project_media_dir.exists() else True
    finally:
        engine.dispose()  # type: ignore[attr-defined]


def test_empty_inputs_and_deterministic_chapter_dedup(tmp_data_dir: Path) -> None:
    ingestor, _settings, project_id, engine = _setup_ingestor(tmp_data_dir)
    try:
        empty_file = tmp_data_dir / "empty.txt"
        empty_file.write_text("", encoding="utf-8")
        with pytest.raises(IngestionError):
            ingestor.parse(empty_file)

        whitespace_file = tmp_data_dir / "spaces.txt"
        whitespace_file.write_text("   \n\t\n  ", encoding="utf-8")
        with pytest.raises(IngestionError):
            ingestor.parse(whitespace_file)

        # Детермінована нумерація і дедуплікація дубліката всередині одного прев'ю
        dup_text = "Глава A\nОднаковий текст."
        out_of_order_preview = IngestPreview(
            source_name="manual.txt",
            title="Order Test",
            chapters=[
                ParsedChapter(
                    chapter_number=2,
                    title="Друга",
                    raw_text="Другий текст.",
                    content_hash=compute_content_hash("Другий текст."),
                ),
                ParsedChapter(
                    chapter_number=1,
                    title="Перша",
                    raw_text=dup_text,
                    content_hash=compute_content_hash(dup_text),
                ),
                ParsedChapter(
                    chapter_number=3,
                    title="Дублікат першої",
                    raw_text=dup_text,
                    content_hash=compute_content_hash(dup_text),
                ),
            ],
        )
        result = ingestor.commit_preview(project_id, out_of_order_preview)
        assert result.imported_chapters == 2
        assert result.skipped_duplicates == 1

        with get_session(engine) as session:  # type: ignore[arg-type]
            chapters = session.exec(
                select(Chapter)
                .where(Chapter.project_id == project_id)
                .order_by(col(Chapter.chapter_number))
            ).all()
            expected = [(1, "Перша"), (2, "Друга")]
            assert [(c.chapter_number, c.title) for c in chapters] == expected
    finally:
        engine.dispose()  # type: ignore[attr-defined]
