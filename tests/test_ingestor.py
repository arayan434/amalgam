"""Тести модуля Smart Ingestor (.txt, .md, .fb2, .epub, ліміти, дедуплікація, медіа)."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from ebooklib import epub
from sqlmodel import select

from app.core.config import Settings
from app.core.exceptions import (
    FileSizeLimitError,
    IngestionError,
    InvalidRegexError,
    UnsupportedFormatError,
)
from app.db.models import Chapter, MediaAsset, Project
from app.db.session import create_db_engine, get_session, init_db
from app.services.ingestor import SmartIngestor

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
