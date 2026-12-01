from collections.abc import Sequence

from app.judge.base import AnswerToJudge, Assessment, JudgeError


class FakeJudge:
    """Judge for tests: returns the given assessments in order and records what it was asked.

    Once it runs out it raises JudgeError, like a judge that is down, so FakeJudge([]) is
    the double for "the judge is unavailable".
    """

    def __init__(self, assessments: Sequence[Assessment]) -> None:
        self._assessments = list(assessments)
        self.items: list[AnswerToJudge] = []

    async def assess(self, item: AnswerToJudge) -> Assessment:
        self.items.append(item)
        if not self._assessments:
            raise JudgeError("FakeJudge has no assessments left")
        return self._assessments.pop(0)
