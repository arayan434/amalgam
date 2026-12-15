"""Сервіс експорту перекладеної книги у формати .epub, .fb2, .md та .txt."""

from __future__ import annotations

import base64
import html
import json
import logging
import mimetypes
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, register_namespace, tostring

from ebooklib import epub
from sqlalchemy import Engine
from sqlmodel import col, select

from app.core.config import Settings, get_settings, safe_resolve_path
from app.core.exceptions import ExportError
from app.db.models import Chapter, LanguagePreset, MediaAsset, Project
from app.db.session import get_engine, get_session
from app.services.ingestor import IMG_ANCHOR_RE

logger = logging.getLogger(__name__)

FB2_NS: str = "http://www.gribuser.ru/xml/fictionbook/2.0"
XLINK_NS: str = "http://www.w3.org/1999/xlink"

ITALIC_RE: re.Pattern[str] = re.compile(r"(?<!\*)\*(?!\s)([^*]+?)(?<!\s)\*(?!\*)")
SCENE_BREAK_RE: re.Pattern[str] = re.compile(r"^(?:\*\s*){3,}$")
FILENAME_UNSAFE_RE: re.Pattern[str] = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')

EXT_TO_MIME: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
}

AMALGAM_CSS: str = """\
body {
    font-family: Georgia, "Times New Roman", serif;
    line-height: 1.65;
    margin: 1.5em;
    color: #1f2937;
}
h1, h2 {
    line-height: 1.3;
    margin-bottom: 1em;
}
p {
    margin: 0 0 0.9em 0;
    text-indent: 1.2em;
}
.system-window {
    border: 1px solid #64748b;
    background-color: #f1f5f9;
    padding: 0.8em 1em;
    margin: 1.1em 0;
    border-radius: 4px;
    font-family: "Courier New", monospace;
}
.system-window p {
    text-indent: 0;
    margin: 0.25em 0;
}
figure.illustration {
    margin: 1.2em auto;
    text-align: center;
}
figure.illustration img {
    max-width: 100%;
    height: auto;
}
hr.scene-break {
    border: none;
    border-top: 1px solid #94a3b8;
    width: 40%;
    margin: 1.5em auto;
}
aside.footnotes {
    margin-top: 2em;
    padding-top: 1em;
    border-top: 1px solid #cbd5e1;
    font-size: 0.9em;
}
aside.footnotes ol {
    padding-left: 1.5em;
}
"""


class ExportFormat(StrEnum):
    """Підтримувані формати експорту книги."""

    EPUB = "epub"
    FB2 = "fb2"
    MD = "md"
    TXT = "txt"


@dataclass(frozen=True, slots=True)
class ExportResult:
    """Підсумок експорту книги на диск."""

    file_path: Path
    format: ExportFormat
    chapter_count: int
    image_count: int
    footnote_count: int


@dataclass(frozen=True, slots=True)
class _ValidatedMedia:
    """Перевірений медіа-файл, готовий до вбудовування."""

    anchor_code: str
    path: Path
    mime_type: str
    data: bytes
    ext: str
    item_id: str


@dataclass(frozen=True, slots=True)
class _PreparedChapter:
    """Підготовлена до експорту глава з обраним текстом і виносками."""

    chapter_number: int
    title: str
    text: str
    footnotes: list[tuple[str, str]]


@dataclass(frozen=True, slots=True)
class _ExportContext:
    """Повний контекст книги для генерації обраного формату."""

    project: Project
    language: str
    cover: _ValidatedMedia | None
    chapters: list[_PreparedChapter]
    media_by_anchor: dict[str, _ValidatedMedia]
    referenced_media: list[_ValidatedMedia]
    total_footnotes: int


def _resolve_chapter_text(chapter: Chapter) -> str:
    """Обирає текст глави за пріоритетом: final_text -> draft_text -> raw_text."""
    for candidate in (chapter.final_text, chapter.draft_text, chapter.raw_text):
        if candidate is not None and candidate.strip():
            return candidate
    return ""


def _parse_footnotes(raw_json: str, *, chapter_number: int) -> list[tuple[str, str]]:
    """Безпечно розбирає footnotes_json у список пар (marker, text)."""
    if not raw_json or not raw_json.strip():
        return []
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        logger.warning(
            "Некоректний JSON виносок у главі %d: %s",
            chapter_number,
            exc,
        )
        return []

    if not isinstance(parsed, list):
        logger.warning(
            "Очікувався JSON-список виносок у главі %d, отримано %s.",
            chapter_number,
            type(parsed).__name__,
        )
        return []

    footnotes: list[tuple[str, str]] = []
    for item in parsed:
        marker = ""
        text = ""
        if isinstance(item, dict):
            marker = str(item.get("marker", "")).strip()
            text = str(item.get("text", "")).strip()
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            marker = str(item[0]).strip()
            text = str(item[1]).strip()
        else:
            logger.warning("Пропущено некоректний елемент виноски у главі %d.", chapter_number)
            continue

        if not marker or not text:
            logger.warning("Пропущено порожню виноску у главі %d.", chapter_number)
            continue
        footnotes.append((marker, text))
    return footnotes


def _guess_mime_type(path: Path, explicit_mime: str = "") -> str:
    """Визначає MIME-тип зображення за явним значенням або розширенням файлу."""
    cleaned = explicit_mime.strip().lower()
    if cleaned:
        return cleaned
    ext_mime = EXT_TO_MIME.get(path.suffix.lower())
    if ext_mime:
        return ext_mime
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "image/jpeg"


def _sanitize_default_filename(title: str, *, project_id: int, fmt: ExportFormat) -> str:
    """Формує безпечну назву файлу на основі заголовка проєкту."""
    cleaned = FILENAME_UNSAFE_RE.sub("_", title).strip(" .")
    stem = cleaned or f"project_{project_id}"
    return f"{stem}.{fmt.value}"


def _resolve_output_path(
    target_dir: Path,
    *,
    project: Project,
    project_id: int,
    fmt: ExportFormat,
    filename: str | None,
) -> Path:
    """Валідує цільовий шлях експорту (CWE-22) та гарантує правильне розширення."""
    expected_ext = f".{fmt.value}"
    if filename is None:
        candidate_name = _sanitize_default_filename(
            project.title,
            project_id=project_id,
            fmt=fmt,
        )
    else:
        stripped = filename.strip()
        if not stripped:
            raise ExportError("Назва файлу для експорту не може бути порожньою.")
        candidate_name = (
            stripped if stripped.lower().endswith(expected_ext) else f"{stripped}{expected_ext}"
        )

    return safe_resolve_path(target_dir, candidate_name)


def _split_paragraphs(text: str) -> list[str]:
    """Нормалізує переноси та розбиває текст на непорожні абзаци."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []
    return [block.strip() for block in re.split(r"\n\s*\n", normalized) if block.strip()]


def _is_system_window(block: str) -> bool:
    """Перевіряє, чи є блок самостійним системним повідомленням у квадратних дужках [...]."""
    stripped = block.strip()
    if len(stripped) < 2:
        return False
    if stripped.startswith("[[") and stripped.endswith("]]"):
        return False
    return stripped.startswith("[") and stripped.endswith("]")


def _is_scene_break(block: str) -> bool:
    """Перевіряє, чи є блок роздільником сцен (***)."""
    return bool(SCENE_BREAK_RE.fullmatch(block.strip()))


def _split_block_with_anchors(block: str) -> list[tuple[str, str]]:
    """Розбиває блок на послідовність текстових сегментів і якорів [[IMG:xxx]]."""
    parts: list[tuple[str, str]] = []
    last_pos = 0
    for match in IMG_ANCHOR_RE.finditer(block):
        if match.start() > last_pos:
            parts.append(("text", block[last_pos : match.start()]))
        parts.append(("anchor", match.group(0)))
        last_pos = match.end()
    if last_pos < len(block):
        parts.append(("text", block[last_pos:]))
    return parts


def _format_xhtml_inline(text: str) -> str:
    """Екранує HTML/XML-символи та перетворює *курсив* на <em>...</em>."""
    escaped = html.escape(text, quote=True)
    return ITALIC_RE.sub(r"<em>\1</em>", escaped)


def _bracketed_marker(marker: str) -> str:
    """Повертає маркер виноски у квадратних дужках для зіставлення в тексті."""
    stripped = marker.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        return stripped
    return f"[{stripped}]"


def _fb2_tag(name: str) -> str:
    """Повертає повну кваліфіковану назву тега у просторі імен FictionBook 2.0."""
    return f"{{{FB2_NS}}}{name}"


def _append_text_to_xml(parent: Element, text: str) -> None:
    """Безпечно додає текстовий фрагмент до XML-елемента (в .text або tail останнього сина)."""
    if not text:
        return
    if len(parent) == 0:
        parent.text = (parent.text or "") + text
    else:
        last_child = parent[-1]
        last_child.tail = (last_child.tail or "") + text


def _append_fb2_inline(
    parent: Element,
    text: str,
    *,
    note_id_by_token: dict[str, str] | None = None,
) -> None:
    """Додає текст із *курсивом* та посиланнями на примітки до XML-елемента FB2."""
    if not text:
        return

    token_pattern: re.Pattern[str] | None = None
    if note_id_by_token:
        escaped_tokens = sorted(
            (re.escape(tok) for tok in note_id_by_token),
            key=len,
            reverse=True,
        )
        token_pattern = re.compile(
            rf"{ITALIC_RE.pattern}|({'|'.join(escaped_tokens)})"
        )
    else:
        token_pattern = ITALIC_RE

    pos = 0
    for match in token_pattern.finditer(text):
        if match.start() > pos:
            _append_text_to_xml(parent, text[pos : match.start()])

        italic_inner = match.group(1)
        if italic_inner is not None:
            em_elem = SubElement(parent, _fb2_tag("emphasis"))
            em_elem.text = italic_inner
        elif note_id_by_token is not None:
            note_token = match.group(0)
            note_id = note_id_by_token.get(note_token)
            if note_id is not None:
                link_elem = SubElement(
                    parent,
                    _fb2_tag("a"),
                    {f"{{{XLINK_NS}}}href": f"#{note_id}", "type": "note"},
                )
                link_elem.text = note_token
            else:
                _append_text_to_xml(parent, note_token)

        pos = match.end()

    if pos < len(text):
        _append_text_to_xml(parent, text[pos:])


def _render_epub_chapter_xhtml(
    chapter: _PreparedChapter,
    *,
    media_epub_paths: dict[str, str],
) -> bytes:
    """Генерує валідний та XSS-безпечний XHTML-документ глави для EPUB."""
    safe_title = html.escape(chapter.title, quote=True)
    body_parts: list[str] = [f"<h1>{safe_title}</h1>"]

    for block in _split_paragraphs(chapter.text):
        if _is_scene_break(block):
            body_parts.append('<hr class="scene-break"/>')
            continue

        if _is_system_window(block):
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            inner_html = "".join(f"<p>{_format_xhtml_inline(line)}</p>" for line in lines)
            body_parts.append(f'<div class="system-window">{inner_html}</div>')
            continue

        for kind, value in _split_block_with_anchors(block):
            if kind == "anchor":
                img_path = media_epub_paths.get(value)
                if img_path is not None:
                    escaped_src = html.escape(img_path, quote=True)
                    escaped_alt = html.escape(value, quote=True)
                    body_parts.append(
                        '<figure class="illustration">'
                        f'<img src="{escaped_src}" alt="{escaped_alt}"/>'
                        "</figure>"
                    )
                else:
                    body_parts.append(f"<p>{html.escape(f'[Ілюстрація: {value}]', quote=True)}</p>")
            else:
                lines = [line.strip() for line in value.splitlines() if line.strip()]
                if lines:
                    joined = "<br/>".join(_format_xhtml_inline(line) for line in lines)
                    body_parts.append(f"<p>{joined}</p>")

    if chapter.footnotes:
        items_html: list[str] = []
        for idx, (marker, note_text) in enumerate(chapter.footnotes, start=1):
            fn_id = f"fn-{chapter.chapter_number}-{idx}"
            safe_marker = html.escape(_bracketed_marker(marker), quote=True)
            safe_note = _format_xhtml_inline(note_text)
            items_html.append(
                f'<li id="{fn_id}"><strong>{safe_marker}</strong> {safe_note}</li>'
            )
        body_parts.append(
            '<aside class="footnotes">'
            "<h2>Примітки перекладача</h2>"
            f"<ol>{''.join(items_html)}</ol>"
            "</aside>"
        )

    xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        f"<head><title>{safe_title}</title></head>"
        f"<body>{''.join(body_parts)}</body>"
        "</html>"
    )
    return xhtml.encode("utf-8")


def _export_epub(ctx: _ExportContext, output_path: Path) -> None:
    """Збирає та записує EPUB-книгу через ebooklib."""
    book = epub.EpubBook()
    project_id = ctx.project.id if ctx.project.id is not None else 0
    book.set_identifier(f"amalgam-project-{project_id}")
    book.set_title(ctx.project.title.strip() or f"Проєкт {project_id}")
    book.set_language(ctx.language)

    if ctx.project.author.strip():
        book.add_author(ctx.project.author.strip())
    if ctx.project.description.strip():
        book.add_metadata("DC", "description", ctx.project.description.strip())

    if ctx.cover is not None:
        book.set_cover(f"cover{ctx.cover.ext}", ctx.cover.data)

    css_item = epub.EpubItem(
        uid="style_amalgam",
        file_name="style/amalgam.css",
        media_type="text/css",
        content=AMALGAM_CSS.encode("utf-8"),
    )
    book.add_item(css_item)

    media_epub_paths: dict[str, str] = {}
    for media in ctx.referenced_media:
        epub_img_path = f"images/{media.item_id}{media.ext}"
        img_item = epub.EpubItem(
            uid=media.item_id,
            file_name=epub_img_path,
            media_type=media.mime_type,
            content=media.data,
        )
        book.add_item(img_item)
        media_epub_paths[media.anchor_code] = epub_img_path

    epub_chapters: list[epub.EpubHtml] = []
    for idx, chapter in enumerate(ctx.chapters, start=1):
        ch_item = epub.EpubHtml(
            title=chapter.title,
            file_name=f"chap_{idx:03d}.xhtml",
            lang=ctx.language,
        )
        ch_item.content = _render_epub_chapter_xhtml(
            chapter,
            media_epub_paths=media_epub_paths,
        )
        ch_item.add_item(css_item)
        book.add_item(ch_item)
        epub_chapters.append(ch_item)

    book.toc = tuple(epub_chapters)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *epub_chapters]

    epub.write_epub(str(output_path), book)


def _add_fb2_author(title_info: Element, author_raw: str) -> None:
    """Додає елемент <author> до <title-info> FB2."""
    author_elem = SubElement(title_info, _fb2_tag("author"))
    parts = [p for p in author_raw.strip().split() if p]
    if not parts:
        SubElement(author_elem, _fb2_tag("nickname")).text = "Невідомий автор"
    elif len(parts) == 1:
        SubElement(author_elem, _fb2_tag("first-name")).text = parts[0]
    elif len(parts) == 2:
        SubElement(author_elem, _fb2_tag("first-name")).text = parts[0]
        SubElement(author_elem, _fb2_tag("last-name")).text = parts[1]
    else:
        SubElement(author_elem, _fb2_tag("first-name")).text = parts[0]
        SubElement(author_elem, _fb2_tag("middle-name")).text = parts[1]
        SubElement(author_elem, _fb2_tag("last-name")).text = " ".join(parts[2:])


def _export_fb2(ctx: _ExportContext, output_path: Path) -> None:
    """Збирає та записує FB2 XML-книгу з екрануванням, бінарними медіа та примітками."""
    register_namespace("", FB2_NS)
    register_namespace("l", XLINK_NS)

    root = Element(_fb2_tag("FictionBook"))
    description = SubElement(root, _fb2_tag("description"))
    title_info = SubElement(description, _fb2_tag("title-info"))

    SubElement(title_info, _fb2_tag("genre")).text = "sf_fantasy"
    _add_fb2_author(title_info, ctx.project.author)
    SubElement(title_info, _fb2_tag("book-title")).text = (
        ctx.project.title.strip() or "Без назви"
    )

    if ctx.project.description.strip():
        annotation = SubElement(title_info, _fb2_tag("annotation"))
        for line in _split_paragraphs(ctx.project.description):
            p_elem = SubElement(annotation, _fb2_tag("p"))
            _append_fb2_inline(p_elem, line)

    if ctx.cover is not None:
        coverpage = SubElement(title_info, _fb2_tag("coverpage"))
        SubElement(
            coverpage,
            _fb2_tag("image"),
            {f"{{{XLINK_NS}}}href": "#cover"},
        )

    SubElement(title_info, _fb2_tag("lang")).text = ctx.language

    doc_info = SubElement(description, _fb2_tag("document-info"))
    SubElement(doc_info, _fb2_tag("program-used")).text = "Amalgam Novel Translator"

    main_body = SubElement(root, _fb2_tag("body"))
    book_title_elem = SubElement(main_body, _fb2_tag("title"))
    SubElement(book_title_elem, _fb2_tag("p")).text = (
        ctx.project.title.strip() or "Без назви"
    )

    notes_entries: list[tuple[str, str, str]] = []

    for chapter in ctx.chapters:
        section = SubElement(main_body, _fb2_tag("section"))
        sec_title = SubElement(section, _fb2_tag("title"))
        SubElement(sec_title, _fb2_tag("p")).text = chapter.title

        note_id_by_token: dict[str, str] = {}
        for fn_idx, (marker, note_text) in enumerate(chapter.footnotes, start=1):
            note_id = f"note_{chapter.chapter_number}_{fn_idx}"
            token = _bracketed_marker(marker)
            note_id_by_token[token] = note_id
            notes_entries.append((note_id, token, note_text))

        for block in _split_paragraphs(chapter.text):
            if _is_scene_break(block):
                SubElement(section, _fb2_tag("empty-line"))
                continue

            if _is_system_window(block):
                cite = SubElement(section, _fb2_tag("cite"))
                for line in block.splitlines():
                    stripped_line = line.strip()
                    if stripped_line:
                        p_elem = SubElement(cite, _fb2_tag("p"))
                        _append_fb2_inline(
                            p_elem,
                            stripped_line,
                            note_id_by_token=note_id_by_token,
                        )
                continue

            for kind, value in _split_block_with_anchors(block):
                if kind == "anchor":
                    media = ctx.media_by_anchor.get(value)
                    if media is not None:
                        SubElement(
                            section,
                            _fb2_tag("image"),
                            {f"{{{XLINK_NS}}}href": f"#{media.item_id}"},
                        )
                    else:
                        p_elem = SubElement(section, _fb2_tag("p"))
                        p_elem.text = f"[Ілюстрація: {value}]"
                else:
                    for line in value.splitlines():
                        stripped_line = line.strip()
                        if stripped_line:
                            p_elem = SubElement(section, _fb2_tag("p"))
                            _append_fb2_inline(
                                p_elem,
                                stripped_line,
                                note_id_by_token=note_id_by_token,
                            )

    if notes_entries:
        notes_body = SubElement(root, _fb2_tag("body"), {"name": "notes"})
        for note_id, token, note_text in notes_entries:
            note_section = SubElement(notes_body, _fb2_tag("section"), {"id": note_id})
            note_title = SubElement(note_section, _fb2_tag("title"))
            SubElement(note_title, _fb2_tag("p")).text = token
            note_p = SubElement(note_section, _fb2_tag("p"))
            _append_fb2_inline(note_p, note_text)

    if ctx.cover is not None:
        cover_bin = SubElement(
            root,
            _fb2_tag("binary"),
            {"id": "cover", "content-type": ctx.cover.mime_type},
        )
        cover_bin.text = base64.b64encode(ctx.cover.data).decode("ascii")

    for media in ctx.referenced_media:
        bin_elem = SubElement(
            root,
            _fb2_tag("binary"),
            {"id": media.item_id, "content-type": media.mime_type},
        )
        bin_elem.text = base64.b64encode(media.data).decode("ascii")

    xml_bytes = tostring(root, encoding="utf-8", xml_declaration=True)
    output_path.write_bytes(xml_bytes)


def _export_markdown(ctx: _ExportContext, output_path: Path) -> None:
    """Формує та записує книгу у форматі Markdown (.md)."""
    lines: list[str] = [f"# {ctx.project.title.strip() or 'Без назви'}"]
    if ctx.project.author.strip():
        lines.append(f"**Автор:** {ctx.project.author.strip()}")
    if ctx.project.description.strip():
        lines.append(ctx.project.description.strip())

    def _replace_anchor_md(match: re.Match[str]) -> str:
        anchor = match.group(0)
        media = ctx.media_by_anchor.get(anchor)
        target = media.path.name if media is not None else anchor
        return f"![Ілюстрація]({target})"

    for chapter in ctx.chapters:
        lines.append(f"## {chapter.title}")
        for block in _split_paragraphs(chapter.text):
            if _is_scene_break(block):
                lines.append("***")
                continue

            if _is_system_window(block):
                quoted_lines = [
                    f"> {line.strip()}"
                    for line in block.splitlines()
                    if line.strip()
                ]
                lines.append("\n".join(quoted_lines))
                continue

            restored = IMG_ANCHOR_RE.sub(_replace_anchor_md, block)
            lines.append(restored)

        if chapter.footnotes:
            fn_lines = ["### Примітки перекладача"]
            for marker, note_text in chapter.footnotes:
                fn_lines.append(f"- **{_bracketed_marker(marker)}** {note_text}")
            lines.append("\n".join(fn_lines))

    output_path.write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def _export_txt(ctx: _ExportContext, output_path: Path) -> None:
    """Формує та записує книгу у форматі чистого тексту (.txt)."""
    book_title = ctx.project.title.strip() or "Без назви"
    lines: list[str] = [f"{book_title}\n{'=' * len(book_title)}"]
    if ctx.project.author.strip():
        lines.append(f"Автор: {ctx.project.author.strip()}")
    if ctx.project.description.strip():
        lines.append(ctx.project.description.strip())

    for chapter in ctx.chapters:
        lines.append(f"{chapter.title}\n{'-' * len(chapter.title)}")
        for block in _split_paragraphs(chapter.text):
            if _is_scene_break(block):
                lines.append("***")
                continue

            restored = IMG_ANCHOR_RE.sub(
                lambda m: f"[Ілюстрація: {m.group(0)}]",
                block,
            )
            lines.append(restored)

        if chapter.footnotes:
            fn_lines = ["Примітки перекладача:"]
            for marker, note_text in chapter.footnotes:
                fn_lines.append(f"{_bracketed_marker(marker)} {note_text}")
            lines.append("\n".join(fn_lines))

    output_path.write_text("\n\n".join(lines) + "\n", encoding="utf-8")


class BookExporter:
    """Сервіс Stage 3 експорту книги у .epub, .fb2, .md та .txt."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._engine = engine or get_engine(self._settings)

    def export_book(
        self,
        project_id: int,
        *,
        fmt: ExportFormat,
        output_dir: Path | None = None,
        filename: str | None = None,
    ) -> ExportResult:
        """Експортує перекладену книгу в обраний формат із перевіркою шляхів (CWE-22)."""
        context = self._load_export_context(project_id)

        target_dir = (
            Path(output_dir).resolve()
            if output_dir is not None
            else (self._settings.resolved_data_dir / "exports").resolve()
        )
        output_path = _resolve_output_path(
            target_dir,
            project=context.project,
            project_id=project_id,
            fmt=fmt,
            filename=filename,
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if fmt == ExportFormat.EPUB:
            _export_epub(context, output_path)
        elif fmt == ExportFormat.FB2:
            _export_fb2(context, output_path)
        elif fmt == ExportFormat.MD:
            _export_markdown(context, output_path)
        elif fmt == ExportFormat.TXT:
            _export_txt(context, output_path)
        else:
            raise ExportError(f"Непідтримуваний формат експорту: {fmt}")

        return ExportResult(
            file_path=output_path,
            format=fmt,
            chapter_count=len(context.chapters),
            image_count=len(context.referenced_media),
            footnote_count=context.total_footnotes,
        )

    def _load_export_context(self, project_id: int) -> _ExportContext:
        """Завантажує проєкт, глави та валідовані медіа-ресурси з БД."""
        with get_session(self._engine) as session:
            project = session.get(Project, project_id)
            if project is None:
                raise ExportError(f"Проєкт id={project_id} не знайдено.")

            language = "uk"
            if project.language_preset_id is not None:
                preset = session.get(LanguagePreset, project.language_preset_id)
                if preset is not None and preset.target_lang.strip():
                    language = preset.target_lang.strip()

            db_chapters = list(
                session.exec(
                    select(Chapter)
                    .where(Chapter.project_id == project_id)
                    .order_by(col(Chapter.chapter_number).asc())
                ).all()
            )
            if not db_chapters:
                raise ExportError(f"Проєкт id={project_id} не містить жодної глави для експорту.")

            db_assets = list(
                session.exec(
                    select(MediaAsset).where(MediaAsset.project_id == project_id)
                ).all()
            )

        data_root = self._settings.resolved_data_dir

        cover: _ValidatedMedia | None = None
        if project.cover_path and project.cover_path.strip():
            resolved_cover = safe_resolve_path(data_root, project.cover_path)
            if not resolved_cover.exists() or not resolved_cover.is_file():
                raise ExportError(
                    f"Файл обкладинки '{project.cover_path}' не знайдено на диску."
                )
            cover = _ValidatedMedia(
                anchor_code="cover",
                path=resolved_cover,
                mime_type=_guess_mime_type(resolved_cover),
                data=resolved_cover.read_bytes(),
                ext=resolved_cover.suffix.lower() or ".jpg",
                item_id="cover",
            )

        media_by_anchor: dict[str, _ValidatedMedia] = {}
        for idx, asset in enumerate(db_assets, start=1):
            resolved_media = safe_resolve_path(data_root, asset.file_path)
            if not resolved_media.exists() or not resolved_media.is_file():
                raise ExportError(
                    f"Файл ілюстрації '{asset.file_path}' (якір {asset.anchor_code}) "
                    "не знайдено на диску."
                )
            if asset.anchor_code in media_by_anchor:
                logger.warning(
                    "Дублікат медіа-якоря '%s' у проєкті id=%d; збережено перший запис.",
                    asset.anchor_code,
                    project_id,
                )
                continue
            ext = resolved_media.suffix.lower() or ".png"
            media_by_anchor[asset.anchor_code] = _ValidatedMedia(
                anchor_code=asset.anchor_code,
                path=resolved_media,
                mime_type=_guess_mime_type(resolved_media, asset.mime_type),
                data=resolved_media.read_bytes(),
                ext=ext,
                item_id=f"img_{idx:03d}",
            )

        prepared_chapters: list[_PreparedChapter] = []
        referenced_anchors: dict[str, _ValidatedMedia] = {}
        total_footnotes = 0

        for ch in db_chapters:
            text = _resolve_chapter_text(ch)
            footnotes = _parse_footnotes(ch.footnotes_json, chapter_number=ch.chapter_number)
            total_footnotes += len(footnotes)

            for match in IMG_ANCHOR_RE.finditer(text):
                anchor = match.group(0)
                if anchor in media_by_anchor and anchor not in referenced_anchors:
                    referenced_anchors[anchor] = media_by_anchor[anchor]

            prepared_chapters.append(
                _PreparedChapter(
                    chapter_number=ch.chapter_number,
                    title=ch.title.strip() or f"Глава {ch.chapter_number}",
                    text=text,
                    footnotes=footnotes,
                )
            )

        return _ExportContext(
            project=project,
            language=language,
            cover=cover,
            chapters=prepared_chapters,
            media_by_anchor=media_by_anchor,
            referenced_media=list(referenced_anchors.values()),
            total_footnotes=total_footnotes,
        )
