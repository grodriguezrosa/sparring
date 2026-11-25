from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.interview_plan import Importance

# demonstrated: solid answer; partial: basic; not_demonstrated: weak answers;
# not_scored: answered, but the judge failed every time; not_covered: never reached.
type TopicStatus = Literal[
    "demonstrated", "partial", "not_demonstrated", "not_scored", "not_covered"
]


class ReportRequest(BaseModel):
    conversation_id: str = Field(pattern=r"^conv_[A-Za-z0-9]+$")


class TopicFeedback(BaseModel):
    """What the LLM writes for one topic of the plan."""

    topic_number: int = Field(description="Number of the topic in the plan, starting at 1")
    strengths: list[str] = Field(
        max_length=4, description="What the candidate did well, quoting what they said"
    )
    mistakes: list[str] = Field(
        max_length=4, description="Errors, gaps or vague points in the candidate's answers"
    )
    model_answer: str = Field(
        description="A strong answer to the topic's opening question, 3-6 sentences, spoken style"
    )
    to_reinforce: list[str] = Field(
        max_length=4, description="Concrete things to study or practise for this topic"
    )


class ReportDraft(BaseModel):
    """What the LLM generates. Scores and statuses are computed in code, not here."""

    summary: str = Field(description="Overall assessment in 3-5 sentences")
    topics: list[TopicFeedback]
    next_steps: list[str] = Field(
        max_length=5, description="The most useful things to work on before the real interview"
    )


class TopicReport(BaseModel):
    title: str
    requirement: str
    importance: Importance
    status: TopicStatus
    depth: float | None = Field(description="Best Jev depth in this topic, 0-4; None if unscored")
    answers_scored: int
    strengths: list[str] = []
    mistakes: list[str] = []
    model_answer: str = ""
    to_reinforce: list[str] = []


class InterviewReport(BaseModel):
    conversation_id: str
    score: float | None = Field(
        description="0-10, importance-weighted over the scored topics; None if nothing scored"
    )
    summary: str
    topics: list[TopicReport]
    next_steps: list[str]
