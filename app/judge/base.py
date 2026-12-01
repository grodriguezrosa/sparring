"""The judge port: scores one interview answer and suggests what to do next (ADR 0001)."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

type NextStep = Literal["follow_up", "move_on", "rephrase"]

DEPTH_MIN = 0.0
DEPTH_MAX = 4.0


class JudgeError(Exception):
    """Failure talking to the judge: network, timeout, invalid key, unexpected response..."""


@dataclass(frozen=True)
class AnswerToJudge:
    """One question, what a strong answer would mention, and what the candidate said."""

    question: str
    expected_signals: Sequence[str]
    answer: str  # untrusted: the candidate's words, sent to the judge as data


@dataclass(frozen=True)
class Assessment:
    """The judge's verdict on one answer.

    depth: 0 (does not address the question) to 4 (expert), interpolated, so 2.6 is possible.
    The confidences (0-1) say how sure the judge is. What to do with low confidence is our
    decision, not the judge's.
    """

    depth: float
    depth_confidence: float
    next_step: NextStep
    next_step_confidence: float = 1.0


class Judge(Protocol):
    """The minimum we need from any judge (Jev, the fake one...)."""

    async def assess(self, item: AnswerToJudge) -> Assessment:
        """Score one answer. Raises JudgeError if the judge fails."""
        ...
