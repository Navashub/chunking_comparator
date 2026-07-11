"""
parser/document.py — File Type Parser
=======================================
Converts uploaded files into plain text so the chunking engine
can process them. One entry point: parse(file_bytes, filename).
"""

import io
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class ParsedDocument:
    text:       str
    file_type:  str
    page_count: int
    char_count: int
    warning:    Optional[str] = None


def _parse_txt(file_bytes: bytes) -> ParsedDocument:
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1")
    return ParsedDocument(text=text, file_type="txt", page_count=1, char_count=len(text))


def _parse_pdf(file_bytes: bytes) -> ParsedDocument:
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("pdfplumber is required. Run: pip install pdfplumber")

    pages_text = []
    warning    = None
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        total_pages = len(pdf.pages)
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text and page_text.strip():
                pages_text.append(page_text.strip())

    text = "\n\n".join(pages_text)
    chars_per_page = len(text) / total_pages if total_pages else 0

    if chars_per_page < 50 and total_pages > 1:
        warning = (
            f"Low text density ({chars_per_page:.0f} chars/page). "
            f"This PDF may be scanned. OCR is not currently supported."
        )
    if not text.strip():
        raise ValueError(
            "No text could be extracted from this PDF. "
            "It may be a scanned document with no text layer."
        )
    return ParsedDocument(text=text, file_type="pdf", page_count=total_pages,
                          char_count=len(text), warning=warning)


def _parse_docx(file_bytes: bytes) -> ParsedDocument:
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx is required. Run: pip install python-docx")

    doc   = Document(io.BytesIO(file_bytes))
    lines = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = para.style.name.lower() if para.style else ""
        if "heading 1" in style_name:
            lines.append(f"# {text}")
        elif "heading 2" in style_name or "heading 3" in style_name:
            lines.append(f"## {text}")
        else:
            lines.append(text)

    for table in doc.tables:
        for row in table.rows:
            row_text = "  |  ".join(
                cell.text.strip() for cell in row.cells if cell.text.strip()
            )
            if row_text:
                lines.append(row_text)

    text = "\n\n".join(lines)
    if not text.strip():
        raise ValueError("No text could be extracted from this Word document.")
    return ParsedDocument(text=text, file_type="docx",
                          page_count=len(doc.paragraphs), char_count=len(text))


def _parse_md(file_bytes: bytes) -> ParsedDocument:
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1")
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return ParsedDocument(
        text=text.strip(), file_type="md",
        page_count=text.count("\n## ") + text.count("\n# ") + 1,
        char_count=len(text)
    )


SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx", ".md"}

def parse(file_bytes: bytes, filename: str) -> ParsedDocument:
    filename_lower = filename.lower()
    if filename_lower.endswith(".txt"):  return _parse_txt(file_bytes)
    elif filename_lower.endswith(".pdf"):  return _parse_pdf(file_bytes)
    elif filename_lower.endswith(".docx"): return _parse_docx(file_bytes)
    elif filename_lower.endswith(".md"):   return _parse_md(file_bytes)
    else:
        ext = filename.rsplit(".", 1)[-1] if "." in filename else "unknown"
        raise ValueError(
            f"Unsupported file type: .{ext}. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )