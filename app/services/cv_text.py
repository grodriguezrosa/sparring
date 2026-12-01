"""Plain text from an uploaded CV (PDF or Word .docx).

The file comes from the user, so it is untrusted: its size and its unpacked size are
bounded, its format is read from its first bytes (never from the name or the declared
content type), and only text is read (no macros, images or links are followed).
The text is personal data: it is returned to the caller and never stored or logged.
"""

import re
import zipfile
from collections.abc import Iterator
from io import BytesIO
from typing import Literal

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.schemas.profile import MAX_CHARS

MAX_CV_BYTES = 5 * 1024 * 1024  # 5 MB: a text CV is far smaller; this leaves room for photos
MAX_PDF_PAGES = 20
MAX_DOCX_UNPACKED_BYTES = 50 * 1024 * 1024  # a .docx is a ZIP: guard against zip bombs

type CVFormat = Literal["pdf", "docx"]

_PDF_MAGIC = b"%PDF-"
_ZIP_MAGIC = b"PK\x03\x04"  # .docx files are ZIP archives
_OLE_MAGIC = b"\xd0\xcf\x11\xe0"  # old binary Word .doc


class CVExtractionError(Exception):
    """The CV could not be read. The message is safe to show to the user."""


def extract_cv_text(content: bytes) -> str:
    """Return the CV's text, cleaned up, or raise CVExtractionError with a clear reason."""
    if len(content) > MAX_CV_BYTES:
        raise CVExtractionError(f"The CV file is larger than {MAX_CV_BYTES // (1024 * 1024)} MB.")

    cv_format = detect_format(content)
    raw = _pdf_text(content) if cv_format == "pdf" else _docx_text(content)
    text = normalize_text(raw)

    if not text:
        raise CVExtractionError(
            "No text was found in the CV. If it is a scanned PDF (an image), "
            "export it again as text or paste its content."
        )
    if len(text) > MAX_CHARS:
        raise CVExtractionError(f"The CV text is longer than {MAX_CHARS} characters.")
    return text


def detect_format(content: bytes) -> CVFormat:
    """Tell PDF from .docx by the file's first bytes (its "magic number")."""
    if content.startswith(_PDF_MAGIC):
        return "pdf"
    if content.startswith(_ZIP_MAGIC):
        return "docx"
    if content.startswith(_OLE_MAGIC):
        raise CVExtractionError("Old Word .doc files are not supported. Save it as .docx or PDF.")
    raise CVExtractionError("Unsupported file. Upload the CV as PDF or Word (.docx).")


def normalize_text(raw: str) -> str:
    """Tidy extracted text: no NUL bytes, single spaces, at most one blank line in a row."""
    lines = raw.replace("\x00", "").splitlines()
    text = "\n".join(re.sub(r"[ \t\u00a0]+", " ", line).strip() for line in lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _pdf_text(content: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            raise CVExtractionError("The PDF is password-protected. Upload a version without it.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise CVExtractionError(f"The PDF has more than {MAX_PDF_PAGES} pages.")
        return "\n\n".join(page.extract_text() for page in reader.pages)
    except PyPdfError as error:  # damaged file, or pypdf's own decompression limits
        raise CVExtractionError("The PDF could not be read. It may be damaged.") from error


def _docx_text(content: bytes) -> str:
    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            # Sizes declared in the ZIP index: checked before anything is unpacked.
            unpacked = sum(entry.file_size for entry in archive.infolist())
            if unpacked > MAX_DOCX_UNPACKED_BYTES:
                raise CVExtractionError("The Word file is too large once unpacked.")
            if "word/document.xml" not in archive.namelist():
                raise CVExtractionError("Unsupported file. Upload the CV as PDF or Word (.docx).")
        document = Document(BytesIO(content))
    except (zipfile.BadZipFile, KeyError, ValueError) as error:
        raise CVExtractionError("The Word file could not be read. It may be damaged.") from error
    return "\n".join(_block_lines(document.iter_inner_content()))


def _block_lines(blocks: Iterator[Paragraph | Table]) -> list[str]:
    """Paragraphs and tables in document order. CVs often lay out sections as tables."""
    lines: list[str] = []
    for block in blocks:
        if isinstance(block, Paragraph):
            lines.append(block.text)
        elif isinstance(block, Table):
            for row in block.rows:
                for cell in row.cells:
                    lines.extend(_block_lines(cell.iter_inner_content()))
    return lines
