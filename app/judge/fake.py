from collections.abc import Sequence

from app.judge.base import AnswerToJudge, Assessment


class FakeJudge:
    """Judge for tests: returns the given assessments in order and records what it was asked."""

    def __init__(self, assessments: Sequence[Assessment]) -> None:
        self._assessments = list(assessments)
        self.items: list[AnswerToJudge] = []

    async def assess(self, item: AnswerToJudge) -> Assessment:
        self.items.append(item)
        return self._assessments.pop(0)
