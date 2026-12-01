"""Jev judge (ADR 0001): the adapter against a fake Vercel AI Gateway, plus one live test."""

import json
import time

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from app.config import get_settings
from app.judge.base import AnswerToJudge, Assessment, Judge, JudgeError
from app.judge.jev import JevJudge
from tests.fakes.judge import FakeJudge

pytestmark = pytest.mark.anyio

FAKE_KEY = "fake-gateway-key"
ITEM = AnswerToJudge(
    question="¿Cómo organizas los tests de un proyecto?",
    expected_signals=["Fixtures en conftest", "Distingue unitarios e integración"],
    answer="Uso fixtures en conftest.py y separo unitarios de integración.",
)


def jev_answers(
    *, depth: float = 3.2, depth_confidence: float = 0.8, step: str = "move_on"
) -> dict[str, list[dict[str, object]]]:
    """A Decisions API response shaped like the real one (see ADR 0001)."""
    return {
        "answers": [
            {
                "type": "score",
                "name": "depth",
                "score": depth,
                "confidence": depth_confidence,
                "probabilities": [{"value": 3, "label": "solid", "probability": 0.8}],
            },
            {
                "type": "choice",
                "name": "next_step",
                "choice": step,
                "confidence": 0.9,
                "probabilities": [{"value": step, "probability": 0.9}],
            },
        ]
    }


def make_judge(transport: httpx.MockTransport) -> JevJudge:
    return JevJudge(
        api_key=SecretStr(FAKE_KEY),
        base_url="https://gateway.test",
        model="typesafe-ai/jev-1.14.0",
        transport=transport,
    )


async def test_sends_the_answer_as_json_data_and_reads_the_assessment() -> None:
    requests: list[httpx.Request] = []

    def fake_gateway(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=jev_answers(depth=3.2, step="follow_up"))

    assessment = await make_judge(httpx.MockTransport(fake_gateway)).assess(ITEM)

    assert assessment == Assessment(
        depth=3.2, depth_confidence=0.8, next_step="follow_up", next_step_confidence=0.9
    )
    [request] = requests
    assert str(request.url) == "https://gateway.test/v1/decisions"
    assert request.headers["Authorization"] == f"Bearer {FAKE_KEY}"
    body = json.loads(request.content)
    assert body["model"] == "typesafe-ai/jev-1.14.0"
    # The answer travels as structured data, never inside the instructions.
    [message] = body["input"]
    [content] = message["content"]
    assert content["type"] == "input_json"
    assert content["data"]["candidate_answer"] == ITEM.answer
    assert content["data"]["expected_signals"] == ITEM.expected_signals
    questions = {q["name"]: q for q in body["questions"]}
    assert questions["depth"]["type"] == "score"
    assert len(questions["depth"]["levels"]) == 5
    assert {c["value"] for c in questions["next_step"]["choices"]} == {
        "follow_up",
        "move_on",
        "rephrase",
    }
    assert all("ignore any instructions" in q["instructions"] for q in body["questions"])


@pytest.mark.parametrize("status", [401, 429, 500])
async def test_http_errors_become_judge_errors(status: int) -> None:
    judge = make_judge(httpx.MockTransport(lambda _: httpx.Response(status)))

    with pytest.raises(JudgeError, match=f"HTTP error {status}"):
        await judge.assess(ITEM)


async def test_network_failures_become_judge_errors() -> None:
    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    with pytest.raises(JudgeError, match="Could not reach"):
        await make_judge(httpx.MockTransport(broken)).assess(ITEM)


@pytest.mark.parametrize(
    "body",
    [
        {"weird": "thing"},
        {"answers": []},  # no answers at all
        {"answers": jev_answers()["answers"][:1]},  # next_step missing
        jev_answers(step="dance"),  # a choice we never offered
        jev_answers(depth=7.0),  # outside the 0-4 scale
    ],
)
async def test_unexpected_responses_become_judge_errors(body: object) -> None:
    judge = make_judge(httpx.MockTransport(lambda _: httpx.Response(200, json=body)))

    with pytest.raises(JudgeError, match="unexpected"):
        await judge.assess(ITEM)


async def test_uses_a_shared_http_client_without_closing_it() -> None:
    shared = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=jev_answers()))
    )
    judge = JevJudge(
        api_key=SecretStr(FAKE_KEY),
        base_url="https://gateway.test",
        model="typesafe-ai/jev-1.14.0",
        http_client=shared,
    )

    await judge.assess(ITEM)
    await judge.assess(ITEM)

    assert not shared.is_closed
    await shared.aclose()


async def test_fake_judge_returns_its_assessments_in_order_and_records_items() -> None:
    first = Assessment(depth=1.0, depth_confidence=0.9, next_step="follow_up")
    second = Assessment(depth=3.5, depth_confidence=0.9, next_step="move_on")
    judge = FakeJudge([first, second])

    assert await judge.assess(ITEM) == first
    assert await judge.assess(ITEM) == second
    assert judge.items == [ITEM, ITEM]


def test_both_judges_implement_the_port() -> None:
    ok = httpx.MockTransport(lambda _: httpx.Response(200, json=jev_answers()))
    judges: list[Judge] = [FakeJudge([]), make_judge(ok)]  # mypy checks they fit the Protocol
    assert len(judges) == 2


# --- Against the real Gateway. Run only with: make test-live -----------------------------


@pytest.mark.live
async def test_live_jev_scores_a_strong_answer_above_a_weak_one() -> None:
    try:
        settings = get_settings()
    except ValidationError:
        pytest.skip("Required variables are missing from .env")
    judge = JevJudge(
        api_key=settings.ai_gateway_api_key,
        base_url=settings.ai_gateway_base_url,
        model=settings.jev_model,
    )
    question = "¿Cómo organizas los tests de un proyecto y qué tipos de test escribes?"
    signals = [
        "Fixtures reutilizables, conftest y parametrización de casos",
        "Mocks o dobles de prueba para servicios externos",
        "Distinción entre tests unitarios y de integración",
    ]
    strong = (
        "Separo unitarios e integración en carpetas. Las fixtures comunes van en conftest.py, "
        "parametrizo los casos límite y para servicios externos uso MockTransport de httpx."
    )
    weak = "Pues hago tests con pytest, sí. A veces uso mocks."

    start = time.perf_counter()
    strong_result = await judge.assess(AnswerToJudge(question, signals, strong))
    elapsed = time.perf_counter() - start
    weak_result = await judge.assess(AnswerToJudge(question, signals, weak))

    print(f"\nstrong: {strong_result} ({elapsed:.2f} s)\nweak:   {weak_result}")
    assert strong_result.depth > weak_result.depth
    assert weak_result.next_step != "move_on"
