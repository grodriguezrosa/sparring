"""Final report: statuses and score computed in code, feedback written by the LLM."""

import json

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_conversation_store, get_llm
from app.api.security import access_id_for
from app.config import get_settings
from app.judge.base import Assessment
from app.llm.base import ChatMessage
from app.llm.untrusted import TAG
from app.main import app
from app.schemas.interview_plan import Importance, InterviewPlan
from app.services.conversations import ConversationStore
from app.services.interview_flow import AnswerMove, InterviewProgress, ScoredAnswer
from app.services.report import overall_score, topic_results
from tests.conftest import TEST_ACCESS_CODE
from tests.fakes.llm import FakeLLM
from tests.plans import make_plan, make_topic

PATH = "/interview-report"
CONVERSATION_ID = "conv_report123"


def scored(topic: int, depth: float | None, move: AnswerMove = "follow_up") -> ScoredAnswer:
    assessment = (
        None
        if depth is None
        else Assessment(depth=depth, depth_confidence=0.9, next_step="move_on")
    )
    return ScoredAnswer(topic_index=topic, question="¿...?", assessment=assessment, move=move)


def plan_with(*importances: Importance) -> InterviewPlan:
    topics = [make_topic(f"Tema {n}") for n in range(1, len(importances) + 1)]
    for topic, importance in zip(topics, importances, strict=True):
        topic.importance = importance
    return InterviewPlan(intro="Hola.", duration_minutes=30, topics=topics)


# --- statuses and score: pure functions -------------------------------------------------


def test_each_topic_gets_a_status_from_its_best_answer() -> None:
    answers = [
        scored(0, 1.2),
        scored(0, 3.3, "next_topic"),  # weak first, solid after the follow-up
        scored(1, 2.1, "next_topic"),
        scored(2, 0.8, "next_topic"),
        scored(3, None, "next_topic"),  # answered, but the judge failed
    ]

    results = topic_results(make_plan(topics=5), answers)

    assert [(r.status, r.depth, r.answers_scored) for r in results] == [
        ("demonstrated", 3.3, 2),
        ("partial", 2.1, 1),
        ("not_demonstrated", 0.8, 1),
        ("not_scored", None, 0),
        ("not_covered", None, 0),
    ]


def test_the_score_is_weighted_by_importance_over_scored_topics() -> None:
    plan = plan_with("high", "low", "high")
    answers = [scored(0, 4.0), scored(1, 0.0)]  # topic 3 never reached

    # (4.0 * 3 + 0.0 * 1) / (3 + 1) = 3.0 out of 4 -> 7.5 out of 10
    assert overall_score(plan, topic_results(plan, answers)) == 7.5


def test_no_scored_topic_means_no_score() -> None:
    plan = make_plan()

    assert overall_score(plan, topic_results(plan, [scored(0, None)])) is None


# --- the endpoint ------------------------------------------------------------------------


def draft_json(topics: int = 3) -> str:
    return json.dumps(
        {
            "summary": "Buen nivel en testing, flojo en despliegue.",
            "topics": [
                {
                    "topic_number": n,
                    "strengths": [f"Fortaleza {n}"],
                    "mistakes": [f"Fallo {n}"],
                    "model_answer": f"Respuesta modelo {n}.",
                    "to_reinforce": [f"Repasar {n}"],
                }
                for n in range(1, topics + 1)
            ],
            "next_steps": ["Practicar despliegues con Docker."],
        }
    )


def store() -> ConversationStore:
    conversations: ConversationStore = app.dependency_overrides[get_conversation_store]()
    return conversations


def start_interview(*, answers: list[ScoredAnswer], access_code: str = TEST_ACCESS_CODE) -> None:
    store().start(CONVERSATION_ID, plan=make_plan(), access_id=access_id_for(access_code))
    session = store().get(CONVERSATION_ID)
    assert session is not None
    progress: InterviewProgress = session.progress
    progress.answers.extend(answers)
    progress.transcript = [
        ChatMessage(role="assistant", content="¿Cómo organizas los tests?"),
        ChatMessage(role="user", content="Uso fixtures en conftest."),
    ]


def test_builds_the_report_from_the_scores_and_the_llm_feedback(client: TestClient) -> None:
    llm = FakeLLM([draft_json()])
    app.dependency_overrides[get_llm] = lambda: llm
    start_interview(answers=[scored(0, 3.5, "next_topic"), scored(1, 1.0)])

    response = client.post(PATH, json={"conversation_id": CONVERSATION_ID})

    assert response.status_code == 200, response.text
    report = response.json()
    assert report["conversation_id"] == CONVERSATION_ID
    assert report["summary"].startswith("Buen nivel")
    first, second, third = report["topics"]
    assert (first["status"], first["depth"], first["model_answer"]) == (
        "demonstrated",
        3.5,
        "Respuesta modelo 1.",
    )
    assert second["status"] == "not_demonstrated"
    assert third["status"] == "not_covered"
    assert third["to_reinforce"] == ["Repasar 3"]  # feedback even for topics not reached
    assert report["score"] == pytest.approx(5.6, abs=0.05)  # (3.5 + 1.0) / 2 = 2.25 -> 5.6
    assert response.headers["Cache-Control"] == "no-store"


def test_the_transcript_and_plan_go_to_the_llm_as_delimited_data(client: TestClient) -> None:
    llm = FakeLLM([draft_json()])
    app.dependency_overrides[get_llm] = lambda: llm
    start_interview(answers=[scored(0, 2.0)])

    client.post(PATH, json={"conversation_id": CONVERSATION_ID})

    [call] = llm.calls
    assert f'<{TAG} kind="transcript">' in call.user
    assert "Uso fixtures en conftest." in call.user
    assert f'<{TAG} kind="interview_plan">' in call.user
    assert "Uso fixtures en conftest." not in call.system  # never in the instructions


def test_missing_or_extra_feedback_from_the_llm_is_tolerated(client: TestClient) -> None:
    draft = json.loads(draft_json(topics=1))
    draft["topics"].append({**draft["topics"][0], "topic_number": 99})  # does not exist
    app.dependency_overrides[get_llm] = lambda: FakeLLM([json.dumps(draft)])
    start_interview(answers=[scored(0, 2.0)])

    response = client.post(PATH, json={"conversation_id": CONVERSATION_ID})

    assert response.status_code == 200
    topics = response.json()["topics"]
    assert len(topics) == 3
    assert topics[1]["model_answer"] == ""  # the LLM skipped topic 2


def test_unknown_conversation_returns_404(client: TestClient) -> None:
    app.dependency_overrides[get_llm] = lambda: FakeLLM([])

    response = client.post(PATH, json={"conversation_id": "conv_nobody"})

    assert response.status_code == 404


def test_another_access_code_cannot_read_the_report(client: TestClient) -> None:
    llm = FakeLLM([draft_json()])
    app.dependency_overrides[get_llm] = lambda: llm
    start_interview(answers=[scored(0, 2.0)], access_code="someone-else-code-0123456789")

    response = client.post(PATH, json={"conversation_id": CONVERSATION_ID})

    assert response.status_code == 404  # same answer as "does not exist": reveals nothing
    assert llm.calls == []


def test_an_interview_without_answers_has_no_report_yet(client: TestClient) -> None:
    llm = FakeLLM([draft_json()])
    app.dependency_overrides[get_llm] = lambda: llm
    start_interview(answers=[])

    response = client.post(PATH, json={"conversation_id": CONVERSATION_ID})

    assert response.status_code == 409
    assert llm.calls == []


def test_requires_an_access_code(client: TestClient) -> None:
    response = client.post(
        PATH, json={"conversation_id": CONVERSATION_ID}, headers={"X-Access-Code": ""}
    )

    assert response.status_code == 401


def test_rejects_a_malformed_conversation_id(client: TestClient) -> None:
    response = client.post(PATH, json={"conversation_id": "../../etc"})

    assert response.status_code == 422


# --- live: a short scripted interview through the real judge and LLM -----------------------


def sse_text(body: str) -> str:
    prefix = "data: "
    events = [line.removeprefix(prefix) for line in body.splitlines() if line.startswith(prefix)]
    return "".join(
        json.loads(event)["choices"][0]["delta"].get("content", "") for event in events[:-1]
    )


@pytest.mark.live
def test_live_report_after_a_scripted_interview(client: TestClient) -> None:
    settings = get_settings()
    conversations = ConversationStore()
    app.dependency_overrides[get_conversation_store] = lambda: conversations
    conversations.start(
        CONVERSATION_ID,
        plan=make_plan(topics=2),
        access_id=access_id_for(settings.access_codes[0].get_secret_value()),
    )
    agent = {"Authorization": f"Bearer {settings.agent_llm_secret.get_secret_value()}"}
    marker = f"<conversation_id>{CONVERSATION_ID}</conversation_id>"
    messages = [
        {"role": "system", "content": marker},
        {"role": "assistant", "content": "Hola, soy Mateo. ¿Me oyes bien?"},
    ]
    answers = [
        "Sí, te oigo perfectamente.",
        "Uso pytest, sin más.",
        "Las fixtures las pongo en conftest.py y uso parametrize para los casos límite.",
        "No lo sé muy bien, la verdad.",
    ]
    for answer in answers:
        messages.append({"role": "user", "content": answer})
        turn = client.post("/v1/chat/completions", json={"messages": messages}, headers=agent)
        assert turn.status_code == 200, turn.text
        reply = sse_text(turn.text)
        print(f"\nCandidato: {answer}\nMateo: {reply}")
        messages.append({"role": "assistant", "content": reply})

    response = client.post(PATH, json={"conversation_id": CONVERSATION_ID})

    assert response.status_code == 200, response.text
    report = response.json()
    print(json.dumps(report, ensure_ascii=False, indent=1))
    assert report["topics"][0]["status"] != "not_covered"
    assert report["summary"].strip()
