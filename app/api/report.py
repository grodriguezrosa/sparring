import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status

from app.api.deps import get_conversation_store, get_llm
from app.api.security import require_access_code
from app.llm.base import LLMClient
from app.schemas.report import InterviewReport, ReportRequest
from app.services.conversations import ConversationStore
from app.services.report import create_report

router = APIRouter(tags=["report"])


@router.post("/interview-report")
async def interview_report(
    request: ReportRequest,
    response: Response,
    access_id: Annotated[str, Depends(require_access_code)],
    llm: Annotated[LLMClient, Depends(get_llm)],
    conversations: Annotated[ConversationStore, Depends(get_conversation_store)],
) -> InterviewReport:
    """Final report of a voice interview: scores per topic, fit with the offer, feedback.

    Only the access code that started the interview can read it, and only while the
    session lives (2 hours): scores and transcript are kept in memory.
    """
    session = conversations.get(request.conversation_id)
    # Another code's interview gets the same 404 as one that does not exist: no hint.
    if session is None or not secrets.compare_digest(session.access_id, access_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown or expired interview.")
    if not session.progress.answers:
        raise HTTPException(status.HTTP_409_CONFLICT, "The interview has no answers yet.")

    # Personal feedback on the candidate's answers: do not let anything cache it.
    response.headers["Cache-Control"] = "no-store"
    return await create_report(
        llm, conversation_id=request.conversation_id, plan=session.plan, progress=session.progress
    )
