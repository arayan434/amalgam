"""Модуль Smart Ingestor: безпечний імпорт книг, автонарізка глав та екстракція медіа."""

from __future__ import annotations

import base64
import hashlib
import logging
import posixpath
import re
import zipfile
import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from xml.etree.ElementTree import Element

from bs4 import BeautifulSoup
from defusedxml import DefusedXmlException
from defusedxml import ElementTree as DefusedET
from ebooklib import ITEM_DOCUMENT, ITEM_IMAGE, epub
from sqlalchemy import Engine
from sqlmodel import col, select

from app.core.config import (
    MAX_UPLOAD_SIZE_BYTES,
    Settings,
    get_settings,
    safe_resolve_path,
)
from app.core.exceptions import (
    EncodingError,
    FileSizeLimitError,
    IngestionError,
    InvalidRegexError,
    UnsupportedFormatError,
)
from app.db.models import Chapter, ChapterStatus, MediaAsset
from app.db.session import get_engine, get_session

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md", ".fb2", ".epub"})

DEFAULT_CHAPTER_PATTERNS: tuple[str, ...] = (
    r"^제\s*\d+\s*[화장편](?:[\s:.\-–—].*)?$",
    r"^第\s*[\d一二三四五六七八九十百千零〇]+\s*[章话話回节節](?:[\s:.\-–—].*)?$",
    r"^(?:Chapter|Episode|Prologue|Epilogue)\s*(?:\d+)?(?:[\s:.\-–—].*)?$",
    r"^(?:Глава|Розділ|Частина|Пролог|Епілог|Эпилог)\s*(?:\d+)?(?:[\s:.\-–—].*)?$",
)

MARKDOWN_HEADING_PATTERN: str = r"^#{1,2}\s+\S.*$"
IMG_ANCHOR_RE: re.Pattern[str] = re.compile(r"\[\[IMG:\d{3,}\]\]")

MIME_TO_EXT: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
EXT_TO_CANONICAL_MIME: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
_ZIP_READ_CHUNK_SIZE: int = 64 * 1024
_EPUB_STRICT_XML_SUFFIXES: frozenset[str] = frozenset({".xml", ".opf", ".ncx"})
_EPUB_XHTML_SUFFIXES: frozenset[str] = frozenset({".xhtml", ".html", ".htm"})


@dataclass(frozen=True, slots=True)
class ExtractedMedia:
    """Зображення, витягнуте з книги до моменту збереження на диск і в БД."""

    anchor_code: str
    data: bytes
    mime_type: str
    suggested_ext: str


@dataclass(frozen=True, slots=True)
class ParsedChapter:
    """Попередньо розпізнана глава для таблиці прев'ю перед записом у БД."""

    chapter_number: int
    title: str
    raw_text: str
    content_hash: str
    media_anchors: tuple[str, ...] = ()

    @property
    def char_count(self) -> int:
        """Кількість символів у тексті глави."""
        return len(self.raw_text)


@dataclass(frozen=True, slots=True)
class IngestPreview:
    """Результат парсингу файлу для попереднього перегляду перед імпортом у БД."""

    source_name: str
    title: str
    author: str = ""
    description: str = ""
    chapters: list[ParsedChapter] = field(default_factory=list)
    media_items: list[ExtractedMedia] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class IngestCommitResult:
    """Підсумок збереження глав і медіа у БД."""

    imported_chapters: int
    skipped_duplicates: int
    saved_media: int


class BaseParser(ABC):
    """Абстрактний інтерфейс парсера (файловий імпорт / майбутній Web Scraper)."""

    @abstractmethod
    def parse(self, source: Any, *, custom_pattern: str | None = None) -> IngestPreview:
        """Парсить джерело та повертає структуру попереднього перегляду."""


def compute_content_hash(text: str) -> str:
    """Обчислює SHA-256 хеш нормалізованого тексту глави для дедуплікації."""
    normalized = normalize_text(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def normalize_text(text: str) -> str:
    """Нормалізує переноси рядків та зайві пробіли на краях тексту."""
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in unified.split("\n")]
    return "\n".join(lines).strip()


def decode_bytes_to_utf8(raw_bytes: bytes) -> str:
    """Декодує байти у UTF-8 із резервною підтримкою UTF-16 (за BOM) та Windows-1251."""
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw_bytes.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise EncodingError("Не вдалося декодувати UTF-16 файл.") from exc

    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise EncodingError("Не вдалося декодувати файл у UTF-8 або Windows-1251.")


def _compile_chapter_regex(custom_pattern: str | None, *, is_markdown: bool) -> re.Pattern[str]:
    """Компілює регулярний вираз для пошуку заголовків глав."""
    if custom_pattern is not None and custom_pattern.strip():
        try:
            return re.compile(custom_pattern, flags=re.IGNORECASE | re.MULTILINE)
        except re.error as exc:
            raise InvalidRegexError(f"Некоректний регулярний вираз: {exc}") from exc

    patterns = list(DEFAULT_CHAPTER_PATTERNS)
    if is_markdown:
        patterns.insert(0, MARKDOWN_HEADING_PATTERN)
    combined = "|".join(f"(?:{p})" for p in patterns)
    return re.compile(combined, flags=re.IGNORECASE | re.MULTILINE)


def split_text_into_chapters(
    text: str,
    *,
    default_title: str = "Глава 1",
    custom_pattern: str | None = None,
    is_markdown: bool = False,
) -> list[ParsedChapter]:
    """Розбиває монолітний текст на глави за вбудованими патернами або RegExp."""
    cleaned = normalize_text(text)
    if not cleaned:
        return []

    pattern = _compile_chapter_regex(custom_pattern, is_markdown=is_markdown)
    matches = list(pattern.finditer(cleaned))
    if not matches:
        anchors = tuple(IMG_ANCHOR_RE.findall(cleaned))
        return [
            ParsedChapter(
                chapter_number=1,
                title=default_title,
                raw_text=cleaned,
                content_hash=compute_content_hash(cleaned),
                media_anchors=anchors,
            )
        ]

    chapters: list[ParsedChapter] = []
    preamble = cleaned[: matches[0].start()].strip()
    if preamble:
        chapters.append(_make_parsed_chapter(1, "Пролог / Вступ", preamble))

    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        heading = match.group(0).lstrip("#").strip()
        body = cleaned[start:end].strip()
        full_body = body if body else heading
        chapters.append(_make_parsed_chapter(len(chapters) + 1, heading, full_body))

    return chapters


def _make_parsed_chapter(number: int, title: str, text: str) -> ParsedChapter:
    normalized = normalize_text(text)
    anchors = tuple(IMG_ANCHOR_RE.findall(normalized))
    return ParsedChapter(
        chapter_number=number,
        title=title.strip() or f"Глава {number}",
        raw_text=normalized,
        content_hash=compute_content_hash(normalized),
        media_anchors=anchors,
    )


def _strip_ns(tag: str) -> str:
    """Видаляє XML-простір імен із назви тега."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _looks_like_svg(data: bytes) -> bool:
    """Визначає SVG-вміст за префіксом, щоб заблокувати SVG-скрипти під виглядом растру."""
    head = data.lstrip()[:512].lower()
    return b"<svg" in head or b"<!doctype svg" in head


def _resolve_safe_media_type(mime_type: str, fallback_name: str = "") -> tuple[str, str] | None:
    """Перевіряє та нормалізує MIME-тип і розширення до безпечних растрових зображень."""
    mime_clean = mime_type.split(";", 1)[0].strip().lower()
    raw_suffix = Path(fallback_name).suffix.lower() if fallback_name else ""
    norm_suffix = ".jpg" if raw_suffix == ".jpe" else raw_suffix

    if mime_clean == "image/svg+xml" or norm_suffix == ".svg":
        return None

    if mime_clean in MIME_TO_EXT:
        if norm_suffix and norm_suffix not in EXT_TO_CANONICAL_MIME:
            return None
        ext = MIME_TO_EXT[mime_clean]
        return EXT_TO_CANONICAL_MIME[ext], ext

    if (
        mime_clean in {"", "application/octet-stream", "image/*"}
        and norm_suffix in EXT_TO_CANONICAL_MIME
    ):
        ext = ".jpg" if norm_suffix == ".jpeg" else norm_suffix
        return EXT_TO_CANONICAL_MIME[ext], ext

    return None


def _guess_extension(mime_type: str, fallback_name: str = "") -> str:
    resolved = _resolve_safe_media_type(mime_type, fallback_name=fallback_name)
    if resolved is None:
        raise IngestionError(
            f"Недозволений формат медіа-файлу: mime='{mime_type}', name='{fallback_name}'."
        )
    return resolved[1]


def _extract_fb2_inline_text(elem: Element) -> str:
    """Рекурсивно витягує текст FB2-елемента зі збереженням курсиву."""
    parts: list[str] = []
    if elem.text:
        parts.append(elem.text)

    for child in elem:
        tag = _strip_ns(child.tag)
        inner = _extract_fb2_inline_text(child)
        if tag == "emphasis" and inner.strip():
            parts.append(f"*{inner.strip()}*")
        elif inner:
            parts.append(inner)
        if child.tail:
            parts.append(child.tail)

    return "".join(parts)


def _parse_fb2_bytes(
    raw_bytes: bytes,
    *,
    source_name: str,
    custom_pattern: str | None = None,
) -> IngestPreview:
    """Безпечно парсить .fb2 через defusedxml, витягуючи метадані, глави та ілюстрації."""
    try:
        root = DefusedET.fromstring(raw_bytes)
    except DefusedXmlException as exc:
        raise IngestionError(f"Виявлено небезпечний XML у FB2: {exc}") from exc
    except DefusedET.ParseError:
        decoded = decode_bytes_to_utf8(raw_bytes)
        decoded = re.sub(
            r'encoding=["\'][^"\']+["\']',
            'encoding="utf-8"',
            decoded,
            count=1,
            flags=re.IGNORECASE,
        )
        try:
            root = DefusedET.fromstring(decoded.encode("utf-8"))
        except (DefusedXmlException, DefusedET.ParseError) as exc:
            raise IngestionError(f"Не вдалося розпарсити FB2 XML: {exc}") from exc

    title, author, description = _extract_fb2_metadata(root, fallback_title=Path(source_name).stem)
    binaries = _extract_fb2_binaries(root)

    media_items: list[ExtractedMedia] = []
    anchor_by_id: dict[str, str] = {}
    chapters: list[ParsedChapter] = []

    for body in root:
        if _strip_ns(body.tag) != "body":
            continue
        _collect_fb2_sections(
            body,
            binaries=binaries,
            anchor_by_id=anchor_by_id,
            media_items=media_items,
            chapters=chapters,
        )

    if len(chapters) == 1 and custom_pattern:
        chapters = split_text_into_chapters(
            chapters[0].raw_text,
            default_title=chapters[0].title,
            custom_pattern=custom_pattern,
        )

    return IngestPreview(
        source_name=source_name,
        title=title,
        author=author,
        description=description,
        chapters=chapters,
        media_items=media_items,
    )


def _extract_fb2_metadata(root: Element, *, fallback_title: str) -> tuple[str, str, str]:
    title = fallback_title
    author = ""
    description = ""
    for elem in root.iter():
        tag = _strip_ns(elem.tag)
        if tag == "book-title" and elem.text and elem.text.strip():
            title = elem.text.strip()
        elif tag == "author" and not author:
            names = [
                child.text.strip()
                for child in elem
                if _strip_ns(child.tag) in {"first-name", "middle-name", "last-name", "nickname"}
                and child.text
                and child.text.strip()
            ]
            if names:
                author = " ".join(names)
        elif tag == "annotation" and not description:
            description = normalize_text(_extract_fb2_inline_text(elem))
    return title, author, description


def _extract_fb2_binaries(root: Element) -> dict[str, tuple[bytes, str]]:
    binaries: dict[str, tuple[bytes, str]] = {}
    for elem in root:
        if _strip_ns(elem.tag) != "binary":
            continue
        bin_id = elem.attrib.get("id", "").strip()
        if not bin_id or not elem.text:
            continue
        mime_type = elem.attrib.get("content-type", "image/jpeg").strip()
        try:
            decoded = base64.b64decode(elem.text, validate=False)
        except (ValueError, TypeError):
            logger.warning("Пропущено пошкоджений base64-блок FB2 id='%s'", bin_id)
            continue
        resolved = _resolve_safe_media_type(mime_type, fallback_name=bin_id)
        if resolved is None or _looks_like_svg(decoded):
            logger.warning(
                "Пропущено недозволений медіа-об'єкт FB2 id='%s' (%s)",
                bin_id,
                mime_type,
            )
            continue
        canonical_mime, _ext = resolved
        binaries[bin_id] = (decoded, canonical_mime)
    return binaries


def _register_media_anchor(
    media_key: str,
    data: bytes,
    mime_type: str,
    *,
    anchor_by_key: dict[str, str],
    media_items: list[ExtractedMedia],
) -> str:
    existing = anchor_by_key.get(media_key)
    if existing is not None:
        return existing

    resolved = _resolve_safe_media_type(mime_type, fallback_name=media_key)
    if resolved is None or _looks_like_svg(data):
        raise IngestionError(
            f"Недозволений формат або вміст зображення '{media_key}' ({mime_type})."
        )
    canonical_mime, safe_ext = resolved

    anchor = f"[[IMG:{len(media_items) + 1:03d}]]"
    anchor_by_key[media_key] = anchor
    media_items.append(
        ExtractedMedia(
            anchor_code=anchor,
            data=data,
            mime_type=canonical_mime,
            suggested_ext=safe_ext,
        )
    )
    return anchor


def _collect_fb2_sections(
    parent: Element,
    *,
    binaries: dict[str, tuple[bytes, str]],
    anchor_by_id: dict[str, str],
    media_items: list[ExtractedMedia],
    chapters: list[ParsedChapter],
) -> None:
    sections = [child for child in parent if _strip_ns(child.tag) == "section"]
    if not sections:
        return

    for section in sections:
        nested = [child for child in section if _strip_ns(child.tag) == "section"]
        if nested:
            _collect_fb2_sections(
                section,
                binaries=binaries,
                anchor_by_id=anchor_by_id,
                media_items=media_items,
                chapters=chapters,
            )
            continue

        sec_title, paragraphs = _extract_fb2_section_content(
            section,
            binaries=binaries,
            anchor_by_id=anchor_by_id,
            media_items=media_items,
        )
        body_text = "\n\n".join(p for p in paragraphs if p)
        if body_text:
            chapters.append(
                _make_parsed_chapter(
                    len(chapters) + 1,
                    sec_title or f"Глава {len(chapters) + 1}",
                    body_text,
                )
            )


def _extract_fb2_section_content(
    section: Element,
    *,
    binaries: dict[str, tuple[bytes, str]],
    anchor_by_id: dict[str, str],
    media_items: list[ExtractedMedia],
) -> tuple[str, list[str]]:
    title_parts: list[str] = []
    paragraphs: list[str] = []

    for child in section:
        tag = _strip_ns(child.tag)
        if tag == "title":
            txt = normalize_text(_extract_fb2_inline_text(child))
            if txt:
                title_parts.append(txt.replace("\n", " "))
        elif tag == "empty-line":
            paragraphs.append("***")
        elif tag == "image":
            href = _get_xlink_href(child).lstrip("#")
            if href in binaries:
                data, mime = binaries[href]
                anchor = _register_media_anchor(
                    href,
                    data,
                    mime,
                    anchor_by_key=anchor_by_id,
                    media_items=media_items,
                )
                paragraphs.append(anchor)
        elif tag in {"p", "subtitle", "poem", "cite", "epigraph"}:
            txt = normalize_text(_extract_fb2_inline_text(child))
            if txt:
                paragraphs.append(txt)

    return " — ".join(title_parts), paragraphs


def _get_xlink_href(elem: Element) -> str:
    for key, value in elem.attrib.items():
        if key.endswith("href"):
            return value
    return ""


def _validate_zip_entry_name(entry_name: str) -> None:
    """Відхиляє path traversal та абсолютні шляхи всередині ZIP/EPUB архіву."""
    if not entry_name or "\x00" in entry_name:
        raise IngestionError("Виявлено порожній або некоректний шлях у архіві EPUB.")
    if entry_name.startswith(("/", "\\")):
        raise IngestionError(f"Виявлено абсолютний шлях у архіві EPUB: '{entry_name}'")
    if PureWindowsPath(entry_name).drive or re.match(r"^[A-Za-z]:", entry_name):
        raise IngestionError(f"Виявлено шлях із буквою диска в архіві EPUB: '{entry_name}'")
    parts = re.split(r"[/\\]", entry_name)
    if ".." in parts:
        raise IngestionError(f"Виявлено path traversal у архіві EPUB: '{entry_name}'")


def _validate_epub_xml_entry(entry_name: str, raw_bytes: bytes) -> None:
    """Перевіряє XML/XHTML записи EPUB через defusedxml до запуску ebooklib."""
    suffix = PurePosixPath(entry_name.replace("\\", "/")).suffix.lower()
    if suffix not in (_EPUB_STRICT_XML_SUFFIXES | _EPUB_XHTML_SUFFIXES | {".svg"}):
        return
    try:
        DefusedET.fromstring(raw_bytes)
    except DefusedXmlException as exc:
        raise IngestionError(
            f"Виявлено небезпечний XML у EPUB ('{entry_name}'): {exc}"
        ) from exc
    except DefusedET.ParseError as exc:
        if suffix in _EPUB_STRICT_XML_SUFFIXES:
            raise IngestionError(
                f"Пошкоджений XML у EPUB ('{entry_name}'): {exc}"
            ) from exc
        logger.debug(
            "EPUB XHTML '%s' містить HTML-сутності; буде використано html.parser.",
            entry_name,
        )


def _validate_epub_archive(file_path: Path, *, max_bytes: int) -> None:
    """Захищає від ZIP-бомб, path traversal та XXE перед читанням EPUB через ebooklib."""
    per_entry_limit = max(1, max_bytes)
    total_limit = per_entry_limit * 2
    total_bytes = 0

    try:
        with zipfile.ZipFile(file_path, "r") as zip_ref:
            infos = zip_ref.infolist()
            if not infos:
                raise IngestionError(f"Архів EPUB '{file_path.name}' порожній.")

            for info in infos:
                _validate_zip_entry_name(info.filename)
                if info.is_dir():
                    continue

                if info.file_size > per_entry_limit:
                    raise FileSizeLimitError(
                        f"Запис '{info.filename}' в EPUB ({info.file_size} байт) "
                        f"перевищує ліміт {per_entry_limit} байт."
                    )
                if total_bytes + info.file_size > total_limit:
                    raise FileSizeLimitError(
                        f"Сумарний розмір розпакованого EPUB перевищує ліміт {total_limit} байт."
                    )

                suffix = PurePosixPath(info.filename.replace("\\", "/")).suffix.lower()
                xml_suffixes = _EPUB_STRICT_XML_SUFFIXES | _EPUB_XHTML_SUFFIXES | {".svg"}
                is_xml_entry = suffix in xml_suffixes
                xml_chunks: list[bytes] = []
                entry_bytes = 0

                with zip_ref.open(info, "r") as member_stream:
                    while True:
                        remaining_entry = per_entry_limit - entry_bytes
                        remaining_total = total_limit - total_bytes
                        allowed_now = min(
                            _ZIP_READ_CHUNK_SIZE,
                            remaining_entry + 1,
                            remaining_total + 1,
                        )
                        chunk = member_stream.read(allowed_now)
                        if not chunk:
                            break
                        chunk_len = len(chunk)
                        entry_bytes += chunk_len
                        total_bytes += chunk_len
                        if entry_bytes > per_entry_limit:
                            raise FileSizeLimitError(
                                f"Розпакований запис '{info.filename}' в EPUB перевищує "
                                f"ліміт {per_entry_limit} байт."
                            )
                        if total_bytes > total_limit:
                            raise FileSizeLimitError(
                                f"Сумарний розпакований розмір EPUB перевищує "
                                f"ліміт {total_limit} байт."
                            )
                        if is_xml_entry:
                            xml_chunks.append(chunk)

                if is_xml_entry and xml_chunks:
                    _validate_epub_xml_entry(info.filename, b"".join(xml_chunks))
    except (FileSizeLimitError, IngestionError):
        raise
    except (zipfile.BadZipFile, zlib.error, RuntimeError, EOFError, OSError, ValueError) as exc:
        raise IngestionError(f"Не вдалося відкрити EPUB '{file_path.name}': {exc}") from exc


def _parse_epub_file(
    file_path: Path,
    *,
    custom_pattern: str | None = None,
    max_bytes: int = MAX_UPLOAD_SIZE_BYTES,
) -> IngestPreview:
    """Парсить .epub через ebooklib із безпечною перевіркою архіву, тексту та ілюстрацій."""
    _validate_epub_archive(file_path, max_bytes=max_bytes)

    try:
        book = epub.read_epub(str(file_path))
    except Exception as exc:
        raise IngestionError(f"Не вдалося відкрити EPUB '{file_path.name}': {exc}") from exc

    title_meta = book.get_metadata("DC", "title")
    author_meta = book.get_metadata("DC", "creator")
    desc_meta = book.get_metadata("DC", "description")

    book_title = str(title_meta[0][0]).strip() if title_meta else file_path.stem
    book_author = str(author_meta[0][0]).strip() if author_meta else ""
    book_desc = str(desc_meta[0][0]).strip() if desc_meta else ""

    images_by_path: dict[str, tuple[bytes, str]] = {}
    for item in book.get_items_of_type(ITEM_IMAGE):
        norm_name = posixpath.normpath(item.get_name()).lstrip("/")
        mime = item.media_type or ""
        raw_content = item.get_content()
        img_bytes = raw_content if isinstance(raw_content, bytes) else raw_content.encode("utf-8")
        resolved = _resolve_safe_media_type(mime, fallback_name=norm_name)
        if resolved is None or _looks_like_svg(img_bytes):
            logger.warning(
                "Пропущено недозволене зображення в EPUB '%s' (%s)",
                norm_name,
                mime,
            )
            continue
        canonical_mime, _ext = resolved
        images_by_path[norm_name] = (img_bytes, canonical_mime)
        images_by_path[Path(norm_name).name] = (img_bytes, canonical_mime)

    media_items: list[ExtractedMedia] = []
    anchor_by_key: dict[str, str] = {}
    chapters: list[ParsedChapter] = []

    for item in _iter_epub_documents_in_order(book):
        doc_dir = posixpath.dirname(item.get_name())
        doc_title, doc_text = _extract_epub_xhtml(
            item.get_content(),
            doc_dir=doc_dir,
            images_by_path=images_by_path,
            anchor_by_key=anchor_by_key,
            media_items=media_items,
        )
        if not doc_text:
            continue
        chapters.append(
            _make_parsed_chapter(
                len(chapters) + 1,
                doc_title or f"Глава {len(chapters) + 1}",
                doc_text,
            )
        )

    if len(chapters) == 1 and custom_pattern:
        chapters = split_text_into_chapters(
            chapters[0].raw_text,
            default_title=chapters[0].title,
            custom_pattern=custom_pattern,
        )

    return IngestPreview(
        source_name=file_path.name,
        title=book_title,
        author=book_author,
        description=book_desc,
        chapters=chapters,
        media_items=media_items,
    )


def _iter_epub_documents_in_order(book: epub.EpubBook) -> list[Any]:
    """Повертає документи EPUB у порядку spine (або ITEM_DOCUMENT без nav як fallback)."""
    ordered: list[Any] = []
    seen_ids: set[str] = set()
    for spine_entry in book.spine:
        item_id = spine_entry[0] if isinstance(spine_entry, tuple) else str(spine_entry)
        item = book.get_item_with_id(item_id)
        if (
            item is not None
            and item.get_type() == ITEM_DOCUMENT
            and not isinstance(item, epub.EpubNav)
            and item_id not in seen_ids
        ):
            ordered.append(item)
            seen_ids.add(item_id)

    if ordered:
        return ordered

    return [
        item
        for item in book.get_items_of_type(ITEM_DOCUMENT)
        if not isinstance(item, epub.EpubNav)
    ]


def _extract_epub_xhtml(
    raw_bytes: bytes,
    *,
    doc_dir: str,
    images_by_path: dict[str, tuple[bytes, str]],
    anchor_by_key: dict[str, str],
    media_items: list[ExtractedMedia],
) -> tuple[str, str]:
    """Витягує заголовок і текст з XHTML-документа EPUB із підстановкою [[IMG:xxx]]."""
    decoded = decode_bytes_to_utf8(raw_bytes)
    try:
        DefusedET.fromstring(raw_bytes)
    except DefusedXmlException as exc:
        raise IngestionError(f"Виявлено небезпечний XML у EPUB: {exc}") from exc
    except DefusedET.ParseError:
        logger.debug("EPUB XHTML містить HTML-сутності; використано html.parser.")

    soup = BeautifulSoup(decoded, "html.parser")
    for tag in soup.find_all(["script", "style"]):
        tag.decompose()

    heading_tag = soup.find(["h1", "h2", "h3", "title"])
    doc_title = heading_tag.get_text(" ", strip=True) if heading_tag else ""

    for img in soup.find_all(["img", "image"]):
        src = str(img.get("src") or img.get("xlink:href") or img.get("href") or "").strip()
        resolved = posixpath.normpath(posixpath.join(doc_dir, src)).lstrip("/")
        image_entry = images_by_path.get(resolved) or images_by_path.get(Path(src).name)
        if image_entry is not None:
            data, mime = image_entry
            anchor = _register_media_anchor(
                resolved or src,
                data,
                mime,
                anchor_by_key=anchor_by_key,
                media_items=media_items,
            )
            img.replace_with(f"\n{anchor}\n")

    for em in soup.find_all(["em", "i"]):
        txt = em.get_text(strip=True)
        if txt:
            em.replace_with(f"*{txt}*")

    for hr in soup.find_all("hr"):
        hr.replace_with("\n***\n")

    body = soup.body or soup
    blocks = [
        normalize_text(block.get_text(" ", strip=True))
        for block in body.find_all(["p", "div", "blockquote", "li"])
        if not block.find(["p", "div", "blockquote"])
    ]
    non_empty = [b for b in blocks if b]
    if non_empty:
        return doc_title, "\n\n".join(non_empty)

    fallback = normalize_text(body.get_text("\n"))
    return doc_title, fallback


class SmartIngestor(BaseParser):
    """Сервіс імпорту книг (.txt, .md, .fb2, .epub) із прев'ю, дедуплікацією та медіа."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._engine = engine or get_engine(self._settings)

    def parse(
        self,
        source: Path | str,
        *,
        custom_pattern: str | None = None,
    ) -> IngestPreview:
        """Валідує файл (формат, ліміт 50 МБ) та повертає прев'ю глав і медіа."""
        if isinstance(source, str) and not source.strip():
            raise IngestionError("Шлях до файлу не може бути порожнім.")
        file_path = Path(source)
        if not file_path.exists() or not file_path.is_file():
            raise IngestionError(f"Файл не знайдено: {file_path}")

        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise UnsupportedFormatError(
                f"Формат '{ext}' не підтримується. Дозволено: {allowed}"
            )

        file_size = file_path.stat().st_size
        if file_size == 0:
            raise IngestionError(f"Файл '{file_path.name}' порожній.")
        if file_size > self._settings.max_upload_size_bytes:
            raise FileSizeLimitError(
                f"Розмір файлу ({file_size} байт) перевищує ліміт "
                f"{self._settings.max_upload_size_bytes} байт."
            )

        if ext == ".epub":
            preview = _parse_epub_file(
                file_path,
                custom_pattern=custom_pattern,
                max_bytes=self._settings.max_upload_size_bytes,
            )
        elif ext == ".fb2":
            raw_bytes = file_path.read_bytes()
            preview = _parse_fb2_bytes(
                raw_bytes,
                source_name=file_path.name,
                custom_pattern=custom_pattern,
            )
        else:
            raw_bytes = file_path.read_bytes()
            decoded = decode_bytes_to_utf8(raw_bytes)
            chapters = split_text_into_chapters(
                decoded,
                default_title=file_path.stem,
                custom_pattern=custom_pattern,
                is_markdown=(ext == ".md"),
            )
            preview = IngestPreview(
                source_name=file_path.name,
                title=file_path.stem,
                chapters=chapters,
            )

        if not preview.chapters:
            raise IngestionError(f"У файлі '{file_path.name}' не знайдено жодної глави з текстом.")
        return preview

    def commit_preview(
        self,
        project_id: int,
        preview: IngestPreview,
    ) -> IngestCommitResult:
        """Зберігає глави (з дедуплікацією за content_hash) та медіа-файли у БД."""
        if project_id <= 0:
            raise IngestionError(f"Некоректний ідентифікатор проєкту: {project_id}")

        self._settings.ensure_directories()

        imported = 0
        skipped = 0
        saved_media = 0
        anchor_to_chapter_id: dict[str, int] = {}
        created_files: list[Path] = []
        ordered_chapters = sorted(preview.chapters, key=lambda ch: ch.chapter_number)

        try:
            with get_session(self._engine) as session:
                existing_hashes = set(
                    session.exec(
                        select(Chapter.content_hash).where(Chapter.project_id == project_id)
                    ).all()
                )
                max_num_result = session.exec(
                    select(Chapter.chapter_number)
                    .where(Chapter.project_id == project_id)
                    .order_by(col(Chapter.chapter_number).desc())
                ).first()
                next_number = (int(max_num_result) if max_num_result is not None else 0) + 1

                for parsed in ordered_chapters:
                    effective_hash = parsed.content_hash or compute_content_hash(parsed.raw_text)
                    if effective_hash in existing_hashes:
                        skipped += 1
                        continue

                    chapter = Chapter(
                        project_id=project_id,
                        chapter_number=next_number,
                        title=parsed.title,
                        status=ChapterStatus.NEW,
                        raw_text=parsed.raw_text,
                        content_hash=effective_hash,
                    )
                    session.add(chapter)
                    session.flush()
                    if chapter.id is not None:
                        for anchor in parsed.media_anchors:
                            anchor_to_chapter_id[anchor] = chapter.id
                    existing_hashes.add(effective_hash)
                    next_number += 1
                    imported += 1

                saved_media = self._save_media_assets(
                    session=session,
                    project_id=project_id,
                    media_items=preview.media_items,
                    anchor_to_chapter_id=anchor_to_chapter_id,
                    created_files=created_files,
                )
        except Exception:
            for orphan_path in reversed(created_files):
                try:
                    orphan_path.unlink(missing_ok=True)
                except OSError as cleanup_exc:
                    logger.warning(
                        "Не вдалося видалити медіа-файл '%s' під час відкату: %s",
                        orphan_path,
                        cleanup_exc,
                    )
            raise

        return IngestCommitResult(
            imported_chapters=imported,
            skipped_duplicates=skipped,
            saved_media=saved_media,
        )

    def _save_media_assets(
        self,
        *,
        session: Any,
        project_id: int,
        media_items: list[ExtractedMedia],
        anchor_to_chapter_id: dict[str, int],
        created_files: list[Path] | None = None,
    ) -> int:
        """Записує зображення у data/media/ із захистом CWE-22 та реєструє в БД."""
        if not media_items:
            return 0

        media_root = self._settings.media_dir.resolve()
        project_subdir = safe_resolve_path(media_root, f"project_{project_id}")
        project_subdir.mkdir(parents=True, exist_ok=True)

        saved = 0
        for item in media_items:
            resolved = _resolve_safe_media_type(
                item.mime_type,
                fallback_name=f"media{item.suggested_ext}",
            )
            if resolved is None or _looks_like_svg(item.data):
                raise IngestionError(
                    f"Недозволений формат медіа '{item.anchor_code}': "
                    f"mime='{item.mime_type}', ext='{item.suggested_ext}'."
                )
            canonical_mime, safe_ext = resolved
            safe_code = re.sub(r"[^A-Za-z0-9_-]", "", item.anchor_code)
            if not safe_code:
                raise IngestionError(f"Некоректний код медіа-якоря: '{item.anchor_code}'")
            filename = f"{safe_code}{safe_ext}"
            target_path = safe_resolve_path(project_subdir, filename)
            if created_files is not None and not target_path.exists():
                created_files.append(target_path)
            target_path.write_bytes(item.data)

            session.add(
                MediaAsset(
                    project_id=project_id,
                    chapter_id=anchor_to_chapter_id.get(item.anchor_code),
                    anchor_code=item.anchor_code,
                    file_path=str(target_path),
                    mime_type=canonical_mime,
                )
            )
            saved += 1
        return saved
