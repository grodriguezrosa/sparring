import hashlib
import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from app.config import Settings, get_settings


def require_access_code(
    settings: Annotated[Settings, Depends(get_settings)],
    x_access_code: Annotated[str | None, Header()] = None,
) -> str:
    """Reject the request unless it carries a valid X-Access-Code header.

    Returns a short, non-reversible id of the code, used as the key for per-code quotas,
    so the code itself is never stored anywhere else.
    """
    if x_access_code is None or not _is_valid(x_access_code, settings):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid access code.",
        )
    return access_id_for(x_access_code)


def access_id_for(access_code: str) -> str:
    """Short, non-reversible id of an access code (first 16 hex chars of its SHA-256)."""
    return hashlib.sha256(access_code.encode()).hexdigest()[:16]


def require_agent_llm_secret(
    settings: Annotated[Settings, Depends(get_settings)],
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """Only ElevenLabs may call the custom LLM endpoint: it sends our secret as a Bearer token."""
    expected = f"Bearer {settings.agent_llm_secret.get_secret_value()}"
    if authorization is None or not secrets.compare_digest(
        authorization.encode(), expected.encode()
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid agent secret.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _is_valid(candidate: str, settings: Settings) -> bool:
    # compare_digest takes the same time wherever the first difference is, so response
    # times do not reveal how much of a guessed code was right.
    return any(
        secrets.compare_digest(candidate.encode(), code.get_secret_value().encode())
        for code in settings.access_codes
    )
