"""Score-driven interview flow (ADR 0003): what the interviewer does after each answer."""

from datetime import UTC, datetime, timedelta

import pytest

from app.judge.base import AnswerToJudge, Assessment
from app.llm.base import ChatMessage
from app.schemas.agent_llm import IncomingMessage
from app.services.interview_flow import (
    MAX_FOLLOW_UPS_PER_TOPIC,
    Directive,
    InterviewProgress,
    choose_move,
    next_directive,
)
from tests.fakes.judge import FakeJudge
from tests.plans import make_plan

pytestmark = pytest.mark.anyio

START = datetime(2026, 11, 25, 18, 0, tzinfo=UTC)
GREETING = ("assistant", "Hola, ¿me oyes bien?")
READY = ("user", "Sí, te oigo.")
OPENING = ("assistant", "Perfecto. ¿Cómo organizas los tests de un proyecto?")


def solid() -> Assessment:
    return Assessment(depth=3.4, depth_confidence=0.9, next_step="move_on")


def vague() -> Assessment:
    return Assessment(depth=1.5, depth_confidence=0.7, next_step="follow_up")


def no_answer() -> Assessment:
    return Assessment(depth=0.1, depth_confidence=0.9, next_step="rephrase")


def history(*pairs: tuple[str, str]) -> list[IncomingMessage]:
    return [IncomingMessage(role="system", content="(boilerplate)")] + [
        IncomingMessage(role=role, content=content) for role, content in pairs
    ]


# --- the policy: a pure function --------------------------------------------------------


def test_a_solid_answer_moves_on() -> None:
    assert choose_move(solid(), follow_ups=0, rephrases=0, topic_time_up=False) == "next_topic"


def test_a_vague_answer_gets_a_follow_up() -> None:
    assert choose_move(vague(), follow_ups=0, rephrases=0, topic_time_up=False) == "follow_up"


def test_follow_ups_are_limited_per_topic() -> None:
    move = choose_move(
        vague(), follow_ups=MAX_FOLLOW_UPS_PER_TOPIC, rephrases=0, topic_time_up=False
    )

    assert move == "next_topic"


def test_no_answer_gets_the_question_rephrased_once() -> None:
    assert choose_move(no_answer(), follow_ups=0, rephrases=0, topic_time_up=False) == "rephrase"
    assert choose_move(no_answer(), follow_ups=0, rephrases=1, topic_time_up=False) == "follow_up"


def test_an_unsure_move_on_with_a_low_score_digs_deeper() -> None:
    unsure = Assessment(
        depth=1.8, depth_confidence=0.5, next_step="move_on", next_step_confidence=0.4
    )

    assert choose_move(unsure, follow_ups=0, rephrases=0, topic_time_up=False) == "follow_up"


def test_a_high_score_moves_on_even_if_jev_suggests_a_follow_up() -> None:
    deep = Assessment(depth=3.2, depth_confidence=0.9, next_step="follow_up")

    assert choose_move(deep, follow_ups=0, rephrases=0, topic_time_up=False) == "next_topic"


@pytest.mark.parametrize("assessment", [vague(), no_answer(), None])
def test_when_the_topic_time_is_up_it_moves_on(assessment: Assessment | None) -> None:
    move = choose_move(assessment, follow_ups=0, rephrases=0, topic_time_up=True)

    assert move == "next_topic"


def test_without_a_score_it_follows_up_within_the_limits() -> None:
    assert choose_move(None, follow_ups=0, rephrases=0, topic_time_up=False) == "follow_up"
    move = choose_move(None, follow_ups=MAX_FOLLOW_UPS_PER_TOPIC, rephrases=0, topic_time_up=False)
    assert move == "next_topic"


# --- the flow over a conversation --------------------------------------------------------


async def test_the_first_answer_opens_the_interview_without_scoring() -> None:
    judge = FakeJudge([])
    progress = InterviewProgress()

    directive = await next_directive(
        progress, make_plan(), history(GREETING, READY), judge, started_at=START, now=START
    )

    assert directive == Directive(move="open", topic_index=0)
    assert judge.items == []


async def test_keeps_the_spoken_transcript_for_the_report() -> None:
    progress = InterviewProgress()
    turns = history(GREETING, READY, OPENING, ("user", "Uso pytest."))
    await next_directive(
        progress, make_plan(), turns[:3], FakeJudge([]), started_at=START, now=START
    )
    await next_directive(progress, make_plan(), turns, FakeJudge([]), started_at=START, now=START)

    assert progress.transcript == [
        ChatMessage(role="assistant", content=GREETING[1]),
        ChatMessage(role="user", content=READY[1]),
        ChatMessage(role="assistant", content=OPENING[1]),
        ChatMessage(role="user", content="Uso pytest."),
    ]

    # A late, repeated call for an earlier turn must not shorten it.
    await next_directive(
        progress, make_plan(), turns[:3], FakeJudge([]), started_at=START, now=START
    )
    assert len(progress.transcript) == 4


async def test_scores_the_last_answer_against_the_current_topic() -> None:
    plan = make_plan()
    judge = FakeJudge([vague()])
    progress = InterviewProgress()
    await next_directive(
        progress, plan, history(GREETING, READY), judge, started_at=START, now=START
    )

    directive = await next_directive(
        progress,
        plan,
        history(GREETING, READY, OPENING, ("user", "Uso pytest."), ("user", "Y mocks.")),
        judge,
        started_at=START,
        now=START + timedelta(minutes=2),
    )

    assert directive == Directive(move="follow_up", topic_index=0)
    assert judge.items == [
        AnswerToJudge(
            question=OPENING[1],
            expected_signals=plan.topics[0].good_answer_signals,
            answer="Uso pytest.\nY mocks.",  # everything said since the question
        )
    ]
    [scored] = progress.answers
    assert (scored.topic_index, scored.question, scored.assessment, scored.move) == (
        0,
        OPENING[1],
        vague(),
        "follow_up",
    )


async def test_a_repeated_call_for_the_same_turn_reuses_the_decision() -> None:
    judge = FakeJudge([solid()])  # only one: a second scoring would fail
    progress = InterviewProgress()
    turns = history(GREETING, READY, OPENING, ("user", "Fixtures en conftest..."))
    await next_directive(progress, make_plan(), turns[:3], judge, started_at=START, now=START)

    first = await next_directive(progress, make_plan(), turns, judge, started_at=START, now=START)
    again = await next_directive(progress, make_plan(), turns, judge, started_at=START, now=START)

    assert first == again == Directive(move="next_topic", topic_index=1)
    assert len(judge.items) == 1
    assert len(progress.answers) == 1


async def test_a_judge_failure_does_not_stop_the_interview() -> None:
    judge = FakeJudge([])  # raises JudgeError
    progress = InterviewProgress()
    turns = history(GREETING, READY, OPENING, ("user", "Pues..."))
    await next_directive(progress, make_plan(), turns[:3], judge, started_at=START, now=START)

    directive = await next_directive(
        progress, make_plan(), turns, judge, started_at=START, now=START
    )

    assert directive == Directive(move="follow_up", topic_index=0)
    assert progress.answers[0].assessment is None


async def test_moving_past_the_last_topic_wraps_up() -> None:
    plan = make_plan(topics=1)
    judge = FakeJudge([solid()])
    progress = InterviewProgress()
    turns = history(GREETING, READY, OPENING, ("user", "Respuesta completa"))
    await next_directive(progress, plan, turns[:3], judge, started_at=START, now=START)

    directive = await next_directive(progress, plan, turns, judge, started_at=START, now=START)

    assert directive == Directive(move="wrap_up", topic_index=0)


async def test_when_the_interview_time_is_up_it_wraps_up_without_scoring() -> None:
    plan = make_plan()
    judge = FakeJudge([])
    progress = InterviewProgress()
    turns = history(GREETING, READY, OPENING, ("user", "Respuesta"))
    await next_directive(progress, plan, turns[:3], judge, started_at=START, now=START)

    late = START + timedelta(minutes=plan.duration_minutes)
    directive = await next_directive(progress, plan, turns, judge, started_at=START, now=late)

    assert directive.move == "wrap_up"
    assert judge.items == []


async def test_the_topic_clock_restarts_on_each_new_topic() -> None:
    plan = make_plan()  # 10 minutes per topic
    judge = FakeJudge([solid(), vague()])
    progress = InterviewProgress()
    turns = history(GREETING, READY, OPENING, ("user", "Completa"))
    await next_directive(progress, plan, turns[:3], judge, started_at=START, now=START)
    nine_minutes = START + timedelta(minutes=9)
    await next_directive(progress, plan, turns, judge, started_at=START, now=nine_minutes)

    # 12 minutes into the interview, but only 3 into topic 2: still time to follow up.
    turns += history(("assistant", "Tema 2: ¿...?"), ("user", "Vaga"))[1:]
    later = START + timedelta(minutes=12)
    directive = await next_directive(progress, plan, turns, judge, started_at=START, now=later)

    assert directive == Directive(move="follow_up", topic_index=1)
