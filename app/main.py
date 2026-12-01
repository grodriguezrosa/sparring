from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import agent_llm, cv_text, health, interview_plan, profile, report, voice
from app.api.deps import get_http_client
from app.api.errors import register_error_handlers


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield  # the app runs here
    # Shutdown: close the shared connection pool, if it was ever created.
    if get_http_client.cache_info().currsize:
        await get_http_client().aclose()
        get_http_client.cache_clear()  # a later start (e.g. the next test) gets a fresh one


app = FastAPI(title="Sparring API", lifespan=lifespan)

register_error_handlers(app)

app.include_router(health.router)
app.include_router(cv_text.router)
app.include_router(profile.router)
app.include_router(interview_plan.router)
app.include_router(voice.router)
app.include_router(agent_llm.router)
app.include_router(report.router)
