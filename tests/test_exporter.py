"""Тести модуля BookExporter (.epub, .fb2, .md, .txt, безпека CWE-22, виноски, медіа)."""

from __future__ import annotations

import base64
import json
import zipfile
from pathlib import Path
from xml.etree.ElementTree import Element

import pytest
from defusedxml import ElementTree as DefusedET
from ebooklib import ITEM_COVER, ITEM_IMAGE, ITEM_STYLE, epub
from sqlalchemy import Engine

from app.core.config import Settings
from app.core.exceptions import ExportError, PathSecurityError
from app.db.models import Chapter, ChapterStatus, LanguagePreset, MediaAsset, Project
from app.db.session import create_db_engine, get_session, init_db
from app.services.exporter import BookExporter, ExportFormat

TINY_PNG_BYTES: bytes = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[1] if "}" in tag else tag


def _setup_exporter_fixture(tmp_data_dir: Path) -> tuple[BookExporter, Settings, int, Engine]:
    settings = Settings(data_dir=tmp_data_dir)
    settings.ensure_directories()
    engine = create_db_engine(settings.db_path)
    init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)

    cover_path = settings.covers_dir / "cover.png"
    cover_path.write_bytes(TINY_PNG_BYTES)

    media_path = settings.media_dir / "hero.png"
    media_path.write_bytes(TINY_PNG_BYTES)

    with get_session(engine) as session:
        preset = LanguagePreset(
            code="kr_ua_test",
            name="Test KR->UA",
            source_lang="ko",
            target_lang="uk",
        )
        session.add(preset)
        session.flush()

        project = Project(
            title="Хроніки: Амальгама / Том 1",
            author="Іван Тестенко",
            description="Опис із *курсивом* та <script>xss</script>.",
            cover_path=str(cover_path),
            language_preset_id=preset.id,
        )
        session.add(project)
        session.flush()
        assert project.id is not None
        project_id = project.id

        ch1 = Chapter(
            project_id=project_id,
            chapter_number=1,
            title="Глава 1. Початок",
            status=ChapterStatus.EDITED,
            raw_text="Сирий текст, який не має потрапити у фінал.",
            draft_text="Чорновик, який не має потрапити у фінал.",
            final_text=(
                "[Системне вікно]\n\n"
                "Перший абзац із *курсивом* та небезпечним "
                '<script>alert(1)</script> & "test" [1].\n\n'
                "[[IMG:001]]\n\n"
                "***\n\n"
                "Фінальний абзац після сцени."
            ),
            footnotes_json=json.dumps(
                [{"marker": "[1]", "text": "Пояснення з & та *деталями*."}],
                ensure_ascii=False,
            ),
            content_hash="hash_ch1",
        )
        ch2 = Chapter(
            project_id=project_id,
            chapter_number=2,
            title="Глава 2. Продовження",
            status=ChapterStatus.TRANSLATED,
            raw_text="Сирий текст другої глави.",
            draft_text="Текст із чорновика для другої глави, повтор [[IMG:001]].",
            final_text=None,
            footnotes_json=json.dumps(
                [{"marker": "[2]", "text": "Примітка другої глави."}],
                ensure_ascii=False,
            ),
            content_hash="hash_ch2",
        )
        session.add(ch1)
        session.add(ch2)
        session.flush()

        asset = MediaAsset(
            project_id=project_id,
            chapter_id=ch1.id,
            anchor_code="[[IMG:001]]",
            file_path=str(media_path),
            mime_type="image/png",
        )
        session.add(asset)

    return BookExporter(engine=engine, settings=settings), settings, project_id, engine


def test_export_epub_valid_structure_and_escaping(tmp_data_dir: Path) -> None:
    exporter, _settings, project_id, engine = _setup_exporter_fixture(tmp_data_dir)
    try:
        result = exporter.export_book(project_id, fmt=ExportFormat.EPUB)
        assert result.format == ExportFormat.EPUB
        assert result.chapter_count == 2
        assert result.image_count == 1
        assert result.footnote_count == 2
        assert result.file_path.exists()
        assert result.file_path.suffix == ".epub"

        book = epub.read_epub(str(result.file_path))
        title_meta = book.get_metadata("DC", "title")
        assert title_meta and title_meta[0][0] == "Хроніки: Амальгама / Том 1"

        css_items = [
            item
            for item in book.get_items_of_type(ITEM_STYLE)
            if "amalgam.css" in item.get_name()
        ]
        assert len(css_items) == 1

        image_items = list(book.get_items_of_type(ITEM_IMAGE))
        assert len(image_items) == 1
        assert image_items[0].get_name() == "images/img_001.png"

        cover_items = list(book.get_items_of_type(ITEM_COVER))
        assert len(cover_items) == 1

        xhtml_contents: list[str] = []
        for item in book.get_items():
            if item.get_name().endswith(".xhtml") and "chap_" in item.get_name():
                raw_content = item.get_content()
                xhtml_contents.append(
                    raw_content.decode("utf-8") if isinstance(raw_content, bytes) else raw_content
                )
        assert len(xhtml_contents) == 2

        ch1_html = xhtml_contents[0]
        assert 'class="system-window"' in ch1_html
        assert "[Системне вікно]" in ch1_html
        assert "<em>курсивом</em>" in ch1_html
        assert '<hr class="scene-break"' in ch1_html
        assert 'class="illustration"' in ch1_html
        assert '<aside class="footnotes">' in ch1_html
        assert "<ol>" in ch1_html
        assert '<li id="fn-1-1">' in ch1_html
        assert "Пояснення з &amp; та <em>деталями</em>." in ch1_html
        assert "<script>alert(1)</script>" not in ch1_html
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in ch1_html
        assert "Сирий текст" not in ch1_html

        ch2_html = xhtml_contents[1]
        assert "Текст із чорновика для другої глави" in ch2_html
    finally:
        engine.dispose()


def test_export_fb2_valid_xml_structure_and_notes(tmp_data_dir: Path) -> None:
    exporter, _settings, project_id, engine = _setup_exporter_fixture(tmp_data_dir)
    try:
        result = exporter.export_book(
            project_id,
            fmt=ExportFormat.FB2,
            filename="custom_book",
        )
        assert result.format == ExportFormat.FB2
        assert result.file_path.name == "custom_book.fb2"
        assert result.chapter_count == 2
        assert result.image_count == 1
        assert result.footnote_count == 2

        xml_bytes = result.file_path.read_bytes()
        xml_text = xml_bytes.decode("utf-8")
        assert "<script>alert(1)</script>" not in xml_text
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in xml_text

        root: Element = DefusedET.fromstring(xml_bytes)
        all_tags = [_strip_ns(el.tag) for el in root.iter()]
        assert "coverpage" in all_tags
        assert "cite" in all_tags
        assert "emphasis" in all_tags
        assert "empty-line" in all_tags
        assert "image" in all_tags

        binaries = [el for el in root if _strip_ns(el.tag) == "binary"]
        assert len(binaries) == 2  # cover + img_001

        bodies = [el for el in root if _strip_ns(el.tag) == "body"]
        notes_bodies = [b for b in bodies if b.attrib.get("name") == "notes"]
        assert len(notes_bodies) == 1
        note_sections = [
            el for el in notes_bodies[0] if _strip_ns(el.tag) == "section"
        ]
        assert len(note_sections) == 2

        note_links = [
            el
            for el in bodies[0].iter()
            if _strip_ns(el.tag) == "a" and el.attrib.get("type") == "note"
        ]
        assert len(note_links) == 1
    finally:
        engine.dispose()


def test_export_markdown_and_txt_formats(tmp_data_dir: Path) -> None:
    exporter, _settings, project_id, engine = _setup_exporter_fixture(tmp_data_dir)
    try:
        md_res = exporter.export_book(project_id, fmt=ExportFormat.MD, filename="novel.md")
        assert md_res.file_path.exists()
        md_text = md_res.file_path.read_text(encoding="utf-8")
        assert "# Хроніки: Амальгама / Том 1" in md_text
        assert "## Глава 1. Початок" in md_text
        assert "> [Системне вікно]" in md_text
        assert "![Ілюстрація](novel_media/hero.png)" in md_text
        copied_media = md_res.file_path.parent / "novel_media" / "hero.png"
        assert copied_media.exists()
        assert copied_media.read_bytes() == TINY_PNG_BYTES
        assert "***" in md_text
        assert "### Примітки перекладача" in md_text
        assert "Пояснення з & та *деталями*." in md_text

        txt_res = exporter.export_book(project_id, fmt=ExportFormat.TXT, filename="novel.txt")
        assert txt_res.file_path.exists()
        txt_text = txt_res.file_path.read_text(encoding="utf-8")
        assert "Хроніки: Амальгама / Том 1" in txt_text
        assert "Глава 1. Початок" in txt_text
        assert "[Системне вікно]" in txt_text
        assert "[Ілюстрація: [[IMG:001]]]" in txt_text
        assert "***" in txt_text
        assert "Примітки перекладача:" in txt_text
        assert "Примітка другої глави." in txt_text
    finally:
        engine.dispose()


def test_cwe22_path_traversal_rejection(tmp_data_dir: Path) -> None:
    exporter, settings, project_id, engine = _setup_exporter_fixture(tmp_data_dir)
    try:
        with pytest.raises(PathSecurityError):
            exporter.export_book(
                project_id,
                fmt=ExportFormat.EPUB,
                filename="../evil.epub",
            )

        outside_file = tmp_data_dir.parent / "outside.png"
        outside_file.write_bytes(TINY_PNG_BYTES)

        with get_session(engine) as session:
            asset = session.get(MediaAsset, 1)
            assert asset is not None
            asset.file_path = str(outside_file)
            session.add(asset)

        with pytest.raises(PathSecurityError):
            exporter.export_book(project_id, fmt=ExportFormat.FB2)

        # Повертаємо валідний шлях медіа, перевіряємо cover_path traversal
        with get_session(engine) as session:
            asset = session.get(MediaAsset, 1)
            assert asset is not None
            asset.file_path = str(settings.media_dir / "hero.png")
            session.add(asset)
            project = session.get(Project, project_id)
            assert project is not None
            project.cover_path = "../../outside_cover.png"
            session.add(project)

        with pytest.raises(PathSecurityError):
            exporter.export_book(project_id, fmt=ExportFormat.EPUB)
    finally:
        engine.dispose()


def test_export_errors_and_resilience(
    tmp_data_dir: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings(data_dir=tmp_data_dir)
    settings.ensure_directories()
    engine = create_db_engine(settings.db_path)
    init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)
    exporter = BookExporter(engine=engine, settings=settings)

    try:
        with pytest.raises(ExportError):
            exporter.export_book(9999, fmt=ExportFormat.EPUB)

        with get_session(engine) as session:
            empty_project = Project(title="Порожній проєкт")
            session.add(empty_project)
            session.flush()
            assert empty_project.id is not None
            empty_id = empty_project.id

        with pytest.raises(ExportError):
            exporter.export_book(empty_id, fmt=ExportFormat.MD)

        # Перевірка fallback на raw_text, битого footnotes_json та відсутнього файлу медіа
        with get_session(engine) as session:
            ch = Chapter(
                project_id=empty_id,
                chapter_number=1,
                title="",
                raw_text="Тільки сирий текст. [[IMG:002]]",
                footnotes_json="{invalid json",
                content_hash="hash_raw",
            )
            session.add(ch)

        res = exporter.export_book(empty_id, fmt=ExportFormat.TXT)
        assert res.chapter_count == 1
        assert res.footnote_count == 0
        assert "Тільки сирий текст." in res.file_path.read_text(encoding="utf-8")

        with get_session(engine) as session:
            session.add(
                MediaAsset(
                    project_id=empty_id,
                    anchor_code="[[IMG:002]]",
                    file_path=str(settings.media_dir / "missing.png"),
                    mime_type="image/png",
                )
            )

        caplog.clear()
        res_epub = exporter.export_book(empty_id, fmt=ExportFormat.EPUB)
        assert res_epub.file_path.exists()
        assert res_epub.image_count == 0
        assert any("не знайдено на диску" in rec.message for rec in caplog.records)
    finally:
        engine.dispose()


def test_missing_media_and_cover_resilience_preserves_placeholders(
    tmp_data_dir: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    exporter, settings, project_id, engine = _setup_exporter_fixture(tmp_data_dir)
    try:
        # Видаляємо обкладинку з диска та додаємо відсутній медіа-файл [[IMG:002]]
        (settings.covers_dir / "cover.png").unlink()
        with get_session(engine) as session:
            ch1 = session.get(Chapter, 1)
            assert ch1 is not None
            ch1.final_text = f"{ch1.final_text}\n\n[[IMG:002]]"
            session.add(ch1)
            session.add(
                MediaAsset(
                    project_id=project_id,
                    chapter_id=ch1.id,
                    anchor_code="[[IMG:002]]",
                    file_path=str(settings.media_dir / "missing_img2.png"),
                    mime_type="image/png",
                )
            )

        caplog.clear()
        epub_res = exporter.export_book(project_id, fmt=ExportFormat.EPUB)
        fb2_res = exporter.export_book(project_id, fmt=ExportFormat.FB2)
        md_res = exporter.export_book(project_id, fmt=ExportFormat.MD)

        assert epub_res.image_count == 1
        assert fb2_res.image_count == 1
        assert md_res.image_count == 1

        fb2_text = fb2_res.file_path.read_text(encoding="utf-8")
        assert "[Ілюстрація: [[IMG:002]]]" in fb2_text
        DefusedET.fromstring(fb2_res.file_path.read_bytes())

        md_text = md_res.file_path.read_text(encoding="utf-8")
        assert f"![Ілюстрація]({md_res.file_path.stem}_media/hero.png)" in md_text
        assert "[Ілюстрація: [[IMG:002]]]" in md_text
        assert (md_res.file_path.parent / f"{md_res.file_path.stem}_media" / "hero.png").exists()

        book = epub.read_epub(str(epub_res.file_path))
        chap1_bytes = next(
            item.get_content()
            for item in book.get_items()
            if item.get_name() == "chap_001.xhtml"
        )
        chap1_html = chap1_bytes.decode("utf-8") if isinstance(chap1_bytes, bytes) else chap1_bytes
        assert "[Ілюстрація: [[IMG:002]]]" in chap1_html
        assert any("cover.png" in rec.message for rec in caplog.records)
        assert any("missing_img2.png" in rec.message for rec in caplog.records)
    finally:
        engine.dispose()


def test_atomic_write_cleans_temp_files_on_failure(
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter, settings, project_id, engine = _setup_exporter_fixture(tmp_data_dir)
    exports_dir = settings.resolved_data_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    target_path = exports_dir / "atomic_test.epub"
    target_path.write_bytes(b"ORIGINAL_VALID_CONTENT")

    def failing_write_epub(file_path: str, _book: object) -> None:
        Path(file_path).write_bytes(b"PARTIAL_CORRUPT_DATA")
        raise RuntimeError("Simulated disk error")

    monkeypatch.setattr(epub, "write_epub", failing_write_epub)

    try:
        with pytest.raises(RuntimeError, match="Simulated disk error"):
            exporter.export_book(
                project_id,
                fmt=ExportFormat.EPUB,
                filename="atomic_test.epub",
            )

        assert target_path.read_bytes() == b"ORIGINAL_VALID_CONTENT"
        leftover_temps = [p for p in exports_dir.iterdir() if p.name.endswith(".tmp")]
        assert leftover_temps == []
    finally:
        engine.dispose()


def test_full_xml_xhtml_fb2_escaping_and_control_char_sanitization(tmp_data_dir: Path) -> None:
    settings = Settings(data_dir=tmp_data_dir)
    settings.ensure_directories()
    engine = create_db_engine(settings.db_path)
    init_db(engine, presets_dir=tmp_data_dir / "no_presets", settings=settings)

    try:
        with get_session(engine) as session:
            project = Project(
                title='Книга <script>xss</script> & "Test"\x00',
                author='Автор <evil> & "One"\x07',
                description='Анотація <img src=x onerror=alert(1)> & *курс*\x0b',
            )
            session.add(project)
            session.flush()
            assert project.id is not None
            project_id = project.id

            session.add(
                Chapter(
                    project_id=project_id,
                    chapter_number=1,
                    title='Глава <1> & "Початок"\x00',
                    final_text=(
                        '[Вікно <tag> & "quote"]\n\n'
                        'Текст *<bold>&"q"* та <script>alert(1)</script> [1].\x07'
                    ),
                    footnotes_json=json.dumps(
                        [{"marker": "[1&<2>]", "text": 'Примітка <script>x</script> & "y"'}],
                        ensure_ascii=False,
                    ),
                    content_hash="xss_hash",
                )
            )

        exporter = BookExporter(engine=engine, settings=settings)
        epub_res = exporter.export_book(project_id, fmt=ExportFormat.EPUB, filename="xss.epub")
        fb2_res = exporter.export_book(project_id, fmt=ExportFormat.FB2, filename="xss.fb2")

        fb2_bytes = fb2_res.file_path.read_bytes()
        fb2_text = fb2_bytes.decode("utf-8")
        DefusedET.fromstring(fb2_bytes)
        assert "<script>" not in fb2_text
        assert "<evil>" not in fb2_text
        assert "&lt;script&gt;xss&lt;/script&gt;" in fb2_text

        with zipfile.ZipFile(epub_res.file_path) as zf:
            for name in zf.namelist():
                if name.endswith((".opf", ".ncx", ".xhtml")):
                    content = zf.read(name).decode("utf-8")
                    assert "<script>" not in content
                    assert "<evil>" not in content
                    assert "onerror=" not in content or "&lt;img" in content
    finally:
        engine.dispose()


def test_strict_media_and_cover_dir_isolation(tmp_data_dir: Path) -> None:
    exporter, settings, project_id, engine = _setup_exporter_fixture(tmp_data_dir)
    try:
        # Файл усередині data_dir, але поза media_dir/covers_dir (напр. amalgam.db або logs)
        log_file = settings.logs_dir / "secret.log"
        log_file.write_text("SECRET", encoding="utf-8")

        with get_session(engine) as session:
            asset = session.get(MediaAsset, 1)
            assert asset is not None
            asset.file_path = str(log_file)
            session.add(asset)

        with pytest.raises(PathSecurityError):
            exporter.export_book(project_id, fmt=ExportFormat.EPUB)

        # Повертаємо медіа у media_dir, перевіряємо, що cover_path не може читати data/amalgam.db
        with get_session(engine) as session:
            asset = session.get(MediaAsset, 1)
            assert asset is not None
            asset.file_path = str(settings.media_dir / "hero.png")
            session.add(asset)
            project = session.get(Project, project_id)
            assert project is not None
            project.cover_path = str(settings.db_path)
            session.add(project)

        with pytest.raises(PathSecurityError):
            exporter.export_book(project_id, fmt=ExportFormat.FB2)
    finally:
        engine.dispose()


def test_img_anchors_inside_system_windows_are_rendered_not_leaked(tmp_data_dir: Path) -> None:
    exporter, settings, project_id, engine = _setup_exporter_fixture(tmp_data_dir)
    try:
        with get_session(engine) as session:
            ch1 = session.get(Chapter, 1)
            assert ch1 is not None
            ch1.final_text = "[Нагорода отримана\n[[IMG:001]]\n[[IMG:999]]\nОпис нагороди]"
            session.add(ch1)
            asset = session.get(MediaAsset, 1)
            assert asset is not None
            # Також перевіряємо санітизацію mime_type у FB2 <binary>
            asset.mime_type = "image/png\x00\x07"
            session.add(asset)

        epub_res = exporter.export_book(project_id, fmt=ExportFormat.EPUB, filename="sys_img.epub")
        fb2_res = exporter.export_book(project_id, fmt=ExportFormat.FB2, filename="sys_img.fb2")
        md_res = exporter.export_book(project_id, fmt=ExportFormat.MD, filename="sys_img.md")

        # EPUB: якір [[IMG:001]] у системному вікні став <img>, а відсутній [[IMG:999]] — заповнювач
        book = epub.read_epub(str(epub_res.file_path))
        chap1_bytes = next(
            item.get_content()
            for item in book.get_items()
            if item.get_name() == "chap_001.xhtml"
        )
        chap1_html = chap1_bytes.decode("utf-8") if isinstance(chap1_bytes, bytes) else chap1_bytes
        assert 'class="system-window"' in chap1_html
        assert '<img src="images/img_001.png"' in chap1_html
        assert "[Ілюстрація: [[IMG:999]]]" in chap1_html

        # FB2: валідний XML, mime_type санітизований, <image> всередині <cite>
        fb2_bytes = fb2_res.file_path.read_bytes()
        root = DefusedET.fromstring(fb2_bytes)
        cites = [el for el in root.iter() if _strip_ns(el.tag) == "cite"]
        assert cites
        cite_images = [el for el in cites[0].iter() if _strip_ns(el.tag) == "image"]
        assert len(cite_images) == 1
        assert "[Ілюстрація: [[IMG:999]]]" in fb2_res.file_path.read_text(encoding="utf-8")
        binaries = [
            el for el in root if _strip_ns(el.tag) == "binary" and el.attrib["id"] != "cover"
        ]
        assert binaries[0].attrib["content-type"] == "image/png"

        # MD: якір замінено на посилання до sys_img_media/hero.png, а не залишено [[IMG:001]]
        md_text = md_res.file_path.read_text(encoding="utf-8")
        assert "> ![Ілюстрація](sys_img_media/hero.png)" in md_text
        assert "> [Ілюстрація: [[IMG:999]]]" in md_text
        assert (settings.resolved_data_dir / "exports" / "sys_img_media" / "hero.png").exists()
    finally:
        engine.dispose()
