"""Score-driven interview flow (ADR 0003).

After each candidate answer the judge scores it against the current topic's expected
signals, and a small policy in code decides the interviewer's next move: follow up,
rephrase, move to the next topic or wrap up. The LLM then only has to phrase that move.
"""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal

from app.judge.base import AnswerToJudge, Assessment, Judge, JudgeError
from app.llm.base import ChatMessage
from app.schemas.agent_llm import IncomingMessage
from app.schemas.interview_plan import InterviewPlan

logger = logging.getLogger(__name__)

# The policy's knobs. Tune them here, with the tests, not in the prompt.
MAX_FOLLOW_UPS_PER_TOPIC = 2
MAX_REPHRASES_PER_QUESTION = 1
SOLID_DEPTH = 3.0  # "solid" on Jev's 0-4 scale: covered, whatever the suggested step
MIN_CONFIDENCE = 0.6  # below this, a "move on" from the judge is not trusted

type Move = Literal["open", "follow_up", "rephrase", "next_topic", "wrap_up"]
type AnswerMove = Literal["follow_up", "rephrase", "next_topic"]


@dataclass(frozen=True)
class Directive:
    """The interviewer's next move, and the topic (index in the plan) it is about."""

    move: Move
    topic_index: int


@dataclass(frozen=True)
class ScoredAnswer:
    """One scored answer, kept for the final report. The answer text itself is not kept."""

    topic_index: int
    question: str
    assessment: Assessment | None  # None when the judge failed
    move: AnswerMove


@dataclass
class InterviewProgress:
    """Where one interview is. Mutable: it changes after every answer."""

    topic_index: int = 0
    follow_ups: int = 0  # in the current topic
    rephrases: int = 0  # of the current question
    topic_started_at: datetime | None = None
    # Candidate turn number -> the decision taken for it, so repeated calls reuse it.
    directives: dict[int, Directive] = field(default_factory=dict)
    answers: list[ScoredAnswer] = field(default_factory=list)
    # The spoken turns so far, for the final report. Kept in memory only, and dropped with
    # the session (SESSION_TTL); never logged.
    transcript: list[ChatMessage] = field(default_factory=list)
    # One turn at a time per interview: two simultaneous calls must not both score.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)


def choose_move(
    assessment: Assessment | None, *, follow_ups: int, rephrases: int, topic_time_up: bool
) -> AnswerMove:
    """The policy: what to do after one answer. Pure, so every rule has a test."""
    if topic_time_up:
        return "next_topic"
    if assessment is None:
        # No score (the judge failed): stay predictable, follow up within the limits.
        return "follow_up" if follow_ups < MAX_FOLLOW_UPS_PER_TOPIC else "next_topic"
    if assessment.next_step == "rephrase" and rephrases < MAX_REPHRASES_PER_QUESTION:
        return "rephrase"
    covered = assessment.depth >= SOLID_DEPTH or (
        assessment.next_step == "move_on" and assessment.next_step_confidence >= MIN_CONFIDENCE
    )
    if covered or follow_ups >= MAX_FOLLOW_UPS_PER_TOPIC:
        return "next_topic"
    return "follow_up"


async def next_directive(
    progress: InterviewProgress,
    plan: InterviewPlan,
    history: Sequence[IncomingMessage],
    judge: Judge,
    *,
    started_at: datetime,
    now: datetime,
) -> Directive:
    """Decide the interviewer's move for the latest candidate turn, scoring it if needed."""
    turn = sum(1 for message in history if message.role == "user" and message.content)
    async with progress.lock:
        spoken = _spoken_turns(history)
        if len(spoken) >= len(progress.transcript):  # a late, repeated call must not shorten it
            progress.transcript = spoken
        if turn in progress.directives:
            return progress.directives[turn]
        directive = await _decide(progress, plan, history, judge, started_at=started_at, now=now)
        progress.directives[turn] = directive
        return directive


async def _decide(
    progress: InterviewProgress,
    plan: InterviewPlan,
    history: Sequence[IncomingMessage],
    judge: Judge,
    *,
    started_at: datetime,
    now: datetime,
) -> Directive:
    if progress.topic_started_at is None:
        # First answer: only "yes, I can hear you". Nothing to score yet.
        progress.topic_started_at = now
        return Directive(move="open", topic_index=0)
    if now - started_at >= timedelta(minutes=plan.duration_minutes) or _wrapped_up(progress):
        return Directive(move="wrap_up", topic_index=progress.topic_index)

    topic = plan.topics[progress.topic_index]
    question, answer = _last_exchange(history)
    try:
        assessment: Assessment | None = await judge.assess(
            AnswerToJudge(
                question=question, expected_signals=topic.good_answer_signals, answer=answer
            )
        )
    except JudgeError as error:
        # Never log the answer itself, only what went wrong.
        logger.warning("Judge failed, continuing without a score: %s", error)
        assessment = None

    move = choose_move(
        assessment,
        follow_ups=progress.follow_ups,
        rephrases=progress.rephrases,
        topic_time_up=now - progress.topic_started_at >= timedelta(minutes=topic.minutes),
    )
    progress.answers.append(ScoredAnswer(progress.topic_index, question, assessment, move))
    return _advance(progress, plan, move, now)


def _advance(
    progress: InterviewProgress, plan: InterviewPlan, move: AnswerMove, now: datetime
) -> Directive:
    """Update the progress for the chosen move and say where the interview goes next."""
    if move == "rephrase":
        progress.rephrases += 1
    elif move == "follow_up":
        progress.follow_ups += 1
        progress.rephrases = 0  # a follow-up is a new question
    elif progress.topic_index + 1 >= len(plan.topics):
        return Directive(move="wrap_up", topic_index=progress.topic_index)
    else:
        progress.topic_index += 1
        progress.follow_ups = progress.rephrases = 0
        progress.topic_started_at = now
    return Directive(move=move, topic_index=progress.topic_index)


def _spoken_turns(history: Sequence[IncomingMessage]) -> list[ChatMessage]:
    return [
        ChatMessage(role="user" if m.role == "user" else "assistant", content=m.content)
        for m in history
        if m.role in {"user", "assistant"} and m.content
    ]


def _wrapped_up(progress: InterviewProgress) -> bool:
    return any(directive.move == "wrap_up" for directive in progress.directives.values())


def _last_exchange(history: Sequence[IncomingMessage]) -> tuple[str, str]:
    """The interviewer's last question and everything the candidate said after it."""
    answer: list[str] = []
    for message in reversed(history):
        if message.role == "assistant" and message.content:
            return message.content, "\n".join(reversed(answer))
        if message.role == "user" and message.content:
            answer.append(message.content)
    return "", "\n".join(reversed(answer))
