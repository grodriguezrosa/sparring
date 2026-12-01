from collections.abc import Iterator

from fastapi.testclient import TestClient

from app.services.cv_text import MAX_CV_BYTES
from tests.cv_files import make_docx, make_pdf

PDF_TYPE = "application/pdf"
DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def test_returns_the_text_of_a_pdf_cv(client: TestClient) -> None:
    pdf = make_pdf([["Ana García", "Backend en Python"]])

    response = client.post("/cv-text", files={"file": ("cv.pdf", pdf, PDF_TYPE)})

    assert response.status_code == 200
    assert response.json() == {"text": "Ana García\nBackend en Python"}
    assert response.headers["Cache-Control"] == "no-store"


def test_returns_the_text_of_a_docx_cv(client: TestClient) -> None:
    docx = make_docx(["Ana García"], table=[["2020-2024", "Backend en Python"]])

    response = client.post("/cv-text", files={"file": ("cv.docx", docx, DOCX_TYPE)})

    assert response.status_code == 200
    assert response.json()["text"] == "Ana García\n2020-2024\nBackend en Python"


def test_the_declared_name_and_type_do_not_matter(client: TestClient) -> None:
    pdf = make_pdf([["Ana García"]])

    response = client.post("/cv-text", files={"file": ("cv.txt", pdf, "text/plain")})

    assert response.status_code == 200


def test_unreadable_files_get_a_clear_422(client: TestClient) -> None:
    response = client.post("/cv-text", files={"file": ("cv.pdf", b"not a cv", PDF_TYPE)})

    assert response.status_code == 422
    assert "PDF or Word" in response.json()["detail"]


def test_a_request_without_a_file_is_rejected(client: TestClient) -> None:
    assert client.post("/cv-text").status_code == 422


def test_files_over_the_limit_are_rejected(client: TestClient) -> None:
    too_big = b"%PDF-" + b"0" * MAX_CV_BYTES

    response = client.post("/cv-text", files={"file": ("cv.pdf", too_big, PDF_TYPE)})

    assert response.status_code == 413


def test_uploads_that_announce_a_huge_size_are_rejected(client: TestClient) -> None:
    response = client.post(
        "/cv-text",
        content=b"--x--",
        headers={
            "Content-Type": "multipart/form-data; boundary=x",
            "Content-Length": str(50 * 1024 * 1024),
        },
    )

    assert response.status_code == 413


def test_streamed_uploads_are_cut_off_at_the_limit(client: TestClient) -> None:
    def chunks() -> Iterator[bytes]:  # no Content-Length: the size is only known by counting
        yield b'--x\r\nContent-Disposition: form-data; name="file"; filename="cv.pdf"\r\n\r\n'
        for _ in range(MAX_CV_BYTES // (1024 * 1024) + 2):
            yield b"0" * (1024 * 1024)

    response = client.post(
        "/cv-text",
        content=chunks(),
        headers={"Content-Type": "multipart/form-data; boundary=x"},
    )

    assert response.status_code == 413


def test_only_one_file_is_accepted(client: TestClient) -> None:
    pdf = make_pdf([["Ana García"]])

    response = client.post(
        "/cv-text",
        files=[("file", ("a.pdf", pdf, PDF_TYPE)), ("file", ("b.pdf", pdf, PDF_TYPE))],
    )

    assert response.status_code == 400


def test_requires_an_access_code(client: TestClient) -> None:
    pdf = make_pdf([["Ana García"]])

    response = client.post(
        "/cv-text",
        files={"file": ("cv.pdf", pdf, PDF_TYPE)},
        headers={"X-Access-Code": "wrong-code-0123456789"},
    )

    assert response.status_code == 401
