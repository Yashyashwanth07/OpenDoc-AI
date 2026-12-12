"""Bounded in-memory document parsing and structure-aware splitting."""
import csv
import hashlib
import io
from pathlib import Path
import re
import unicodedata
import warnings
from zipfile import ZipFile

import pymupdf
from docx import Document
from openpyxl import load_workbook
import pandas as pd
from PIL import Image
from pydantic import BaseModel

from config.settings import Settings

SUPPORTED = ("pdf", "docx", "txt", "csv", "xlsx", "png", "jpg", "jpeg")
MAX_TEXT = 500_000
MAX_PIXELS = 12_000_000


class InputError(ValueError):
    """A safe, actionable input error."""


class Chunk(BaseModel, frozen=True):
    id: str
    document: str
    filename: str
    page: int | None = None
    section: str = ""
    text: str


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if c in "\n\t" or c.isprintable())
    return "\n".join(re.sub(r"\s+", " ", line).strip() for line in text.splitlines())


def ocr(image: Image.Image, cfg: Settings) -> str:
    import pytesseract

    image.thumbnail((1800, 1800))
    try:
        return pytesseract.image_to_string(
            image.convert("L"), lang=cfg.ocr_languages, timeout=12
        )
    except (OSError, RuntimeError):
        raise InputError("OCR failed. Check Tesseract and its configured languages.") from None


def check_archive(data: bytes, suffix: str) -> None:
    with ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        expected = "word/document.xml" if suffix == "docx" else "xl/workbook.xml"
        if (len(entries) > 1000 or sum(x.file_size for x in entries) > 24_000_000
                or expected not in archive.namelist() or any(x.flag_bits & 1 for x in entries)):
            raise InputError("The Office archive is invalid or exceeds expansion limits.")
        for entry in entries:
            if entry.filename.endswith((".xml", ".rels")):
                xml = archive.read(entry)
                if re.search(rb"<!\s*(DOCTYPE|ENTITY)", xml.replace(b"\x00", b""), re.I):
                    raise InputError("XML declarations with external entities are unsupported.")


def table_lines(rows):
    rows = iter(rows)
    headers = next(rows, ())
    for row_number, row in enumerate(rows, 2):
        values = [
            f"{headers[i] or f'Column {i + 1}'}: {str(value)[:500]}"
            for i, value in enumerate(row[:50]) if value is not None and str(value).strip()
        ]
        if values:
            yield f"Row {row_number} | " + " | ".join(values)


def text_sections(text: str):
    section, lines = "", []
    for line in text.splitlines():
        if re.match(r"^#{1,6}\s+", line):
            if lines:
                yield None, section, "\n".join(lines)
            section, lines = line.lstrip("# "), []
        else:
            lines.append(line)
    if lines:
        yield None, section, "\n".join(lines)


def blocks(data: bytes, suffix: str, cfg: Settings):
    if suffix == "pdf":
        if not data.startswith(b"%PDF-"):
            raise InputError("The file does not have a PDF signature.")
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass or len(doc) > cfg.max_blocks:
                raise InputError("The PDF is encrypted or exceeds the page limit.")
            titles = {page: title for _, title, page in doc.get_toc() if page > 0}
            scans = 0
            section = ""
            for number, page in enumerate(doc, 1):
                section = titles.get(number, section)
                text = page.get_text(sort=True)
                if len(text.strip()) < 24 and page.get_images():
                    scans += 1
                    if scans > 10:
                        raise InputError("Split scanned PDFs into batches of up to 10 scanned pages.")
                    scale = min(1.8, 1500 / max(page.rect.width, page.rect.height, 1))
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB)
                    text = ocr(Image.frombytes("RGB", (pix.width, pix.height), pix.samples), cfg)
                yield number, section, text
    elif suffix in {"png", "jpg", "jpeg"}:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                expected = "PNG" if suffix == "png" else "JPEG"
                if image.format != expected or image.width * image.height > MAX_PIXELS:
                    raise InputError("Invalid image format or image exceeds 12 megapixels.")
                yield 1, "", ocr(image, cfg)
    elif suffix == "docx":
        check_archive(data, suffix)
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        section, lines = "", []
        for item in Document(io.BytesIO(data)).iter_inner_content():
            if isinstance(item, Paragraph):
                if item.style and item.style.name.startswith("Heading"):
                    if lines:
                        yield None, section, "\n".join(lines)
                    section, lines = item.text, []
                else:
                    lines.append(item.text)
            elif isinstance(item, Table):
                lines.extend(table_lines(tuple(c.text for c in row.cells) for row in item.rows))
        if lines:
            yield None, section, "\n".join(lines)
    elif suffix == "xlsx":
        check_archive(data, suffix)
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True, keep_links=False)
        try:
            for sheet in workbook:
                if (sheet.max_row or 0) > 5001 or (sheet.max_column or 0) > 50:
                    raise InputError("Spreadsheet limits are 5,000 data rows and 50 columns per sheet.")
                rows = sheet.iter_rows(max_row=sheet.max_row or 5002, max_col=sheet.max_column or 50,
                                       values_only=True)
                yield None, sheet.title, "\n".join(table_lines(rows))
        finally:
            workbook.close()
    else:
        text = data.decode("utf-8-sig")
        if "\x00" in text or len(text) > MAX_TEXT:
            raise InputError("Upload a smaller UTF-8 text file.")
        if suffix == "csv":
            rows = list(csv.reader(io.StringIO(text), strict=True))
            if len(rows) > 5001 or max(map(len, rows), default=0) > 50:
                raise InputError("CSV limits are 5,000 data rows and 50 columns.")
            if rows:
                frame = pd.DataFrame(rows[1:], columns=rows[0])
                yield None, "CSV rows", "\n".join(table_lines(
                    [tuple(frame.columns), *frame.itertuples(index=False, name=None)]
                ))
        else:
            yield from text_sections(text)


def windows(text: str, target: int = 700):
    while len(text) > target:
        lower = target // 2
        cut = max(text.rfind("\n", lower, target), text.rfind(". ", lower, target) + 1)
        if cut < lower:
            cut = text.rfind(" ", lower, target)
        cut = cut if cut >= lower else target
        yield text[:cut].strip()
        restart = text.find(" ", max(0, cut - 90), cut)
        text = text[restart + 1 if restart >= 0 else cut:].lstrip()
    if text.strip():
        yield text.strip()


def ingest(filename: str, data: bytes, cfg: Settings) -> list[Chunk]:
    """Return a complete document or reject it without changing session state."""
    filename = Path(filename.replace("\\", "/")).name[:180]
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix not in SUPPORTED or not data or len(data) > cfg.upload_mb * 1024**2:
        raise InputError("Unsupported file, empty file or upload limit exceeded.")
    identity = hashlib.sha256(data).hexdigest()
    chunks, total = [], 0
    try:
        for number, (page, section, content) in enumerate(blocks(data, suffix, cfg), 1):
            total += len(content)
            if number > cfg.max_blocks or total > MAX_TEXT:
                raise InputError("The document exceeds text or section limits.")
            for part in windows(clean(content), 540 if suffix in {"csv", "xlsx"} else 700):
                if len(chunks) >= cfg.max_chunks:
                    raise InputError("The document exceeds the chunk limit.")
                chunks.append(Chunk(id=f"{identity}:{len(chunks)}", document=identity,
                                    filename=filename, page=page, section=clean(section)[:160],
                                    text=part))
    except InputError:
        raise
    except Exception:
        raise InputError("The file could not be parsed. Check its format and integrity.") from None
    if not chunks:
        raise InputError("No readable text was found.")
    return chunks

