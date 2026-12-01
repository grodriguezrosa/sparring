from fastapi import APIRouter, Depends, HTTPException, Response, UploadFile, status

from app.api.security import require_access_code
from app.schemas.cv_text import CVText
from app.services.cv_text import MAX_CV_BYTES, CVExtractionError, extract_cv_text

router = APIRouter(tags=["cv"], dependencies=[Depends(require_access_code)])

# The multipart body also carries boundaries and headers around the file itself.
_MULTIPART_OVERHEAD_BYTES = 64 * 1024


# max_body_size: FastAPI parses the whole form (spooling the file to disk) BEFORE running
# dependencies or the endpoint, so the limit has to act while the body arrives. It answers
# 413 from the declared Content-Length, or as soon as the bytes received pass the limit.
# form_limits: one file and no other fields.
#
# A plain `def`, not `async def`: reading a PDF is CPU work, and FastAPI runs sync
# endpoints in a thread pool, so it does not block other requests meanwhile.
@router.post(
    "/cv-text",
    max_body_size=MAX_CV_BYTES + _MULTIPART_OVERHEAD_BYTES,
    form_limits={"max_files": 1, "max_fields": 0},
)
def cv_text(file: UploadFile, response: Response) -> CVText:
    """Extract the text of a CV uploaded as PDF or Word (.docx). Nothing is stored."""
    # The body limit includes the multipart overhead; the file itself gets the exact limit.
    # One byte over it is enough to know it is too big, without reading it all.
    content = file.file.read(MAX_CV_BYTES + 1)
    if len(content) > MAX_CV_BYTES:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "Content Too Large")
    try:
        text = extract_cv_text(content)
    except CVExtractionError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from error

    # Personal data: do not let browsers or proxies keep a copy.
    response.headers["Cache-Control"] = "no-store"
    return CVText(text=text)
