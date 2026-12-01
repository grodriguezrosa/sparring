from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from scripts.text_interview import CVReadError, read_cv
from tests.cv_files import make_docx, make_pdf


@pytest.fixture
def api(client: TestClient) -> Iterator[httpx.Client]:
    """A real httpx.Client, like the script's, whose requests are answered by the app.

    The script cannot take the TestClient itself: Starlette builds it on httpx2, a different
    library, so its types do not match httpx's even though the methods look the same.
    """

    def to_app(request: httpx.Request) -> httpx.Response:
        answer = client.request(
            request.method, request.url.path, content=request.read(), headers=request.headers
        )
        return httpx.Response(answer.status_code, content=answer.content, headers=answer.headers)

    with httpx.Client(transport=httpx.MockTransport(to_app), base_url="http://test") as api:
        yield api


def test_text_cvs_are_read_as_they_are(api: httpx.Client, tmp_path: Path) -> None:
    cv = tmp_path / "cv.txt"
    cv.write_text("Ana García\nBackend en Python", encoding="utf-8")

    assert read_cv(api, cv) == "Ana García\nBackend en Python"


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("cv.pdf", make_pdf([["Ana García", "Backend en Python"]])),
        ("CV.DOCX", make_docx(["Ana García", "Backend en Python"])),
    ],
)
def test_pdf_and_word_cvs_go_through_the_endpoint(
    api: httpx.Client, tmp_path: Path, name: str, content: bytes
) -> None:
    cv = tmp_path / name
    cv.write_bytes(content)

    assert read_cv(api, cv) == "Ana García\nBackend en Python"


def test_the_endpoint_error_reaches_the_user(api: httpx.Client, tmp_path: Path) -> None:
    cv = tmp_path / "cv.doc"
    cv.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1 old word")

    with pytest.raises(CVReadError, match=r"\.doc files are not supported"):
        read_cv(api, cv)
