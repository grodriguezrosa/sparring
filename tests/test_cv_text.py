import zipfile
from io import BytesIO

import pytest
from pypdf import PdfWriter

from app.schemas.profile import MAX_CHARS
from app.services.cv_text import (
    MAX_CV_BYTES,
    MAX_DOCX_UNPACKED_BYTES,
    MAX_PDF_PAGES,
    CVExtractionError,
    detect_format,
    extract_cv_text,
    normalize_text,
)
from tests.cv_files import make_docx, make_pdf


def test_pdf_text_keeps_accents_and_pages() -> None:
    pdf = make_pdf([["Ana García", "Python (FastAPI) y PostgreSQL"], ["Página dos"]])

    assert extract_cv_text(pdf) == "Ana García\nPython (FastAPI) y PostgreSQL\n\nPágina dos"


def test_docx_text_includes_tables_in_order() -> None:
    docx = make_docx(["Ana García", "Experiencia"], table=[["2020-2024", "Backend en Python"]])

    assert extract_cv_text(docx) == "Ana García\nExperiencia\n2020-2024\nBackend en Python"


def test_format_comes_from_the_content_not_the_name() -> None:
    assert detect_format(make_pdf([["x"]])) == "pdf"
    assert detect_format(make_docx(["x"])) == "docx"


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"plain text pretending to be a CV", "PDF or Word"),
        (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1 old word", ".doc"),
        (b"%PDF-1.4 truncated garbage", "could not be read"),
        (b"PK\x03\x04 not really a zip", "could not be read"),
    ],
)
def test_unsupported_or_damaged_files_are_rejected(content: bytes, reason: str) -> None:
    with pytest.raises(CVExtractionError, match=reason):
        extract_cv_text(content)


def test_a_zip_that_is_not_a_word_file_is_rejected() -> None:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("notes.txt", "hello")

    with pytest.raises(CVExtractionError, match="PDF or Word"):
        extract_cv_text(buffer.getvalue())


def test_a_docx_that_unpacks_too_big_is_rejected_before_reading_it() -> None:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        # Zeros compress to almost nothing: a small file that would unpack to > the limit.
        archive.writestr("word/document.xml", b"\0" * (MAX_DOCX_UNPACKED_BYTES + 1))

    with pytest.raises(CVExtractionError, match="too large once unpacked"):
        extract_cv_text(buffer.getvalue())


def test_files_over_the_size_limit_are_rejected() -> None:
    with pytest.raises(CVExtractionError, match="larger than"):
        extract_cv_text(b"%PDF-" + b"0" * MAX_CV_BYTES)


def test_pdfs_with_too_many_pages_are_rejected() -> None:
    with pytest.raises(CVExtractionError, match="pages"):
        extract_cv_text(make_pdf([["page"]] * (MAX_PDF_PAGES + 1)))


def test_password_protected_pdfs_are_rejected() -> None:
    writer = PdfWriter(clone_from=BytesIO(make_pdf([["secret CV"]])))
    writer.encrypt("password", algorithm="RC4-128")
    buffer = BytesIO()
    writer.write(buffer)

    with pytest.raises(CVExtractionError, match="password"):
        extract_cv_text(buffer.getvalue())


def test_a_cv_without_text_suggests_it_may_be_scanned() -> None:
    with pytest.raises(CVExtractionError, match="scanned"):
        extract_cv_text(make_pdf([[""]]))


def test_text_longer_than_the_profile_accepts_is_rejected() -> None:
    long_line = "x" * (MAX_CHARS + 1)

    with pytest.raises(CVExtractionError, match="longer than"):
        extract_cv_text(make_docx([long_line]))


def test_normalize_text_tidies_spaces_and_blank_lines() -> None:
    raw = "  Ana\t\tGarcía \u00a0 \n\n\n\nPython\x00 \n"

    assert normalize_text(raw) == "Ana García\n\nPython"
