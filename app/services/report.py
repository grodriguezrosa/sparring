"""Final interview report.

Statuses and scores come from the judge's scores, computed in code so they are
deterministic and testable. The LLM only writes the feedback: strengths, mistakes, a model
answer and what to reinforce for each topic, from the transcript.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass

from app.llm.base import LLMClient
from app.llm.structured import generate_structured
from app.llm.untrusted import UNTRUSTED_DATA_POLICY, delimit
from app.schemas.interview_plan import InterviewPlan, InterviewTopic
from app.schemas.report import InterviewReport, ReportDraft, TopicFeedback, TopicReport, TopicStatus
from app.services.interview_flow import SOLID_DEPTH, InterviewProgress, ScoredAnswer
from app.services.interview_plan import IMPORTANCE_WEIGHTS

PARTIAL_DEPTH = 2.0  # "basic" on Jev's 0-4 scale
SCORE_SCALE = 10 / 4  # Jev's 0-4 depth to the 0-10 score people expect


@dataclass(frozen=True)
class TopicResult:
    status: TopicStatus
    depth: float | None  # best scored answer in the topic
    answers_scored: int


def topic_results(plan: InterviewPlan, answers: Sequence[ScoredAnswer]) -> list[TopicResult]:
    """One result per plan topic, judged by the candidate's BEST answer in it.

    The best, not the average: a weak first answer followed by a solid one after a
    follow-up still shows the candidate knows the topic.
    """
    results = []
    for index in range(len(plan.topics)):
        in_topic = [answer for answer in answers if answer.topic_index == index]
        depths = [a.assessment.depth for a in in_topic if a.assessment is not None]
        depth = max(depths) if depths else None
        results.append(TopicResult(_status(in_topic, depth), depth, len(depths)))
    return results


def _status(in_topic: Sequence[ScoredAnswer], depth: float | None) -> TopicStatus:
    if not in_topic:
        return "not_covered"
    if depth is None:
        return "not_scored"
    if depth >= SOLID_DEPTH:
        return "demonstrated"
    if depth >= PARTIAL_DEPTH:
        return "partial"
    return "not_demonstrated"


def overall_score(plan: InterviewPlan, results: Sequence[TopicResult]) -> float | None:
    """0-10, weighted by each topic's importance, over the topics that were scored."""
    weighted = [
        (result.depth, IMPORTANCE_WEIGHTS[topic.importance])
        for topic, result in zip(plan.topics, results, strict=True)
        if result.depth is not None
    ]
    if not weighted:
        return None
    mean_depth = sum(depth * weight for depth, weight in weighted) / sum(w for _, w in weighted)
    return round(mean_depth * SCORE_SCALE, 1)


SYSTEM_PROMPT = f"""You are a senior technical interviewer writing the feedback report of a
practice interview you have just finished, for the candidate to prepare the real one.

You receive the interview plan, the result of each topic (computed from the scores) and
the transcript. For EVERY topic of the plan, by its number (starting at 1), write:
- strengths and mistakes: based ONLY on what the candidate actually said in the
  transcript; quote or paraphrase it. Never invent answers. If a topic was not covered or
  the candidate said little, say so and leave the lists short or empty.
- model_answer: how a strong candidate would answer the topic's opening question, using
  the topic's good_answer_signals. Spoken style, 3-6 sentences.
- to_reinforce: concrete things to study or practise.
Then a summary of the whole interview and the most useful next steps, consistent with
the results: do not call a topic strong if its status is not_demonstrated.

Be direct and specific, like a mentor: no generic advice ("practise more"), no flattery.
Write every text in Spanish, addressing the candidate as "tú".

{UNTRUSTED_DATA_POLICY}"""


async def create_report(
    llm: LLMClient, *, conversation_id: str, plan: InterviewPlan, progress: InterviewProgress
) -> InterviewReport:
    results = topic_results(plan, progress.answers)
    draft = await generate_structured(
        llm,
        system=SYSTEM_PROMPT,
        user=_report_input(plan, results, progress),
        schema=ReportDraft,
    )
    # Match the feedback to the topics by number. Feedback for a topic that does not
    # exist is dropped; a topic the LLM skipped keeps empty feedback.
    feedback = {item.topic_number: item for item in draft.topics}
    topics = [
        _topic_report(topic, result, feedback.get(number))
        for number, (topic, result) in enumerate(zip(plan.topics, results, strict=True), 1)
    ]
    return InterviewReport(
        conversation_id=conversation_id,
        score=overall_score(plan, results),
        summary=draft.summary,
        topics=topics,
        next_steps=draft.next_steps,
    )


def _report_input(
    plan: InterviewPlan, results: Sequence[TopicResult], progress: InterviewProgress
) -> str:
    topic_results_data = [
        {
            "topic_number": number,
            "status": result.status,
            "best_depth_0_to_4": result.depth,
            "answers_scored": result.answers_scored,
        }
        for number, result in enumerate(results, 1)
    ]
    transcript = "\n".join(
        f"{'Entrevistador' if turn.role == 'assistant' else 'Candidato'}: {turn.content}"
        for turn in progress.transcript
    )
    return "\n\n".join(
        [
            delimit("interview_plan", plan.model_dump_json(indent=1)),
            delimit("interview_results", json.dumps(topic_results_data, indent=1)),
            delimit("transcript", transcript),
        ]
    )


def _topic_report(
    topic: InterviewTopic, result: TopicResult, feedback: TopicFeedback | None
) -> TopicReport:
    return TopicReport(
        title=topic.title,
        requirement=topic.requirement,
        importance=topic.importance,
        status=result.status,
        depth=result.depth,
        answers_scored=result.answers_scored,
        **(feedback.model_dump(exclude={"topic_number"}) if feedback else {}),
    )
