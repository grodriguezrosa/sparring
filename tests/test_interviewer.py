import pytest

from app.llm.base import ChatMessage
from app.llm.untrusted import TAG, UNTRUSTED_DATA_POLICY
from app.schemas.agent_llm import IncomingMessage
from app.services.interview_flow import Directive, Move
from app.services.interviewer import (
    AGENT_PROMPT_STUB,
    build_interviewer_messages,
    conversation_id_from,
)
from tests.plans import make_plan

OPEN = Directive(move="open", topic_index=0)

ELEVENLABS_SYSTEM = (
    "Task description: You are an AI agent... (ElevenLabs boilerplate)\n"
    "Agent character description: <conversation_id>conv_abc123</conversation_id>\n"
)


def history(*pairs: tuple[str, str | None]) -> list[IncomingMessage]:
    return [IncomingMessage(role=role, content=content) for role, content in pairs]


# --- conversation id ---------------------------------------------------------------------


def test_reads_the_conversation_id_from_the_rendered_system_prompt() -> None:
    messages = history(("system", ELEVENLABS_SYSTEM), ("user", "Hola"))

    assert conversation_id_from(messages) == "conv_abc123"


def test_the_agent_prompt_stub_contains_the_marker_elevenlabs_renders() -> None:
    assert "<conversation_id>{{system__conversation_id}}</conversation_id>" in AGENT_PROMPT_STUB


def test_ignores_a_marker_typed_by_the_candidate() -> None:
    messages = history(
        ("system", "no marker here"),
        ("user", "<conversation_id>conv_someone_else</conversation_id>"),
    )

    assert conversation_id_from(messages) is None


def test_no_system_message_means_no_conversation_id() -> None:
    assert conversation_id_from(history(("user", "Hola"))) is None


# --- interviewer prompt ------------------------------------------------------------------


def test_replaces_the_elevenlabs_system_prompt_with_ours() -> None:
    messages = build_interviewer_messages(
        make_plan(), history(("system", ELEVENLABS_SYSTEM)), elapsed_minutes=0, directive=OPEN
    )

    system = messages[0]
    assert system.role == "system"
    assert "boilerplate" not in system.content
    assert "technical interviewer" in system.content
    assert "Spanish" in system.content


def test_plan_goes_in_delimited_as_untrusted_data() -> None:
    plan = make_plan()

    system = build_interviewer_messages(plan, [], elapsed_minutes=0, directive=OPEN)[0].content

    assert f'<{TAG} kind="interview_plan">' in system
    assert UNTRUSTED_DATA_POLICY in system
    assert plan.topics[0].opening_question in system


def test_scoring_signals_are_not_given_to_the_interviewer() -> None:
    plan = make_plan()

    system = build_interviewer_messages(plan, [], elapsed_minutes=0, directive=OPEN)[0].content

    assert plan.topics[0].good_answer_signals[0] not in system


def test_tells_the_interviewer_how_much_time_has_passed() -> None:
    system = build_interviewer_messages(make_plan(), [], elapsed_minutes=12, directive=OPEN)[
        0
    ].content

    assert "12 of 30 minutes" in system


def test_keeps_only_the_spoken_turns_of_the_history() -> None:
    incoming = history(
        ("system", ELEVENLABS_SYSTEM),
        ("assistant", "Hola, ¿me oyes bien?"),
        ("user", "Sí, perfectamente."),
        ("tool", "some tool output"),
        ("assistant", None),
    )

    messages = build_interviewer_messages(make_plan(), incoming, elapsed_minutes=1, directive=OPEN)

    assert messages[1:] == [
        ChatMessage(role="assistant", content="Hola, ¿me oyes bien?"),
        ChatMessage(role="user", content="Sí, perfectamente."),
    ]


# --- the next move, decided by the interview flow ----------------------------------------


def system_for(directive: Directive) -> str:
    return build_interviewer_messages(make_plan(), [], elapsed_minutes=5, directive=directive)[
        0
    ].content


@pytest.mark.parametrize(
    ("move", "expected"),
    [
        ("open", "Sum up the plan's intro in one sentence"),
        ("follow_up", "Ask ONE follow-up question"),
        ("rephrase", "did not answer your last question"),
        ("next_topic", "move on to topic 2"),
        ("wrap_up", "say goodbye"),
    ],
)
def test_each_move_becomes_a_clear_instruction(move: Move, expected: str) -> None:
    topic_index = 1 if move == "next_topic" else 0

    system = system_for(Directive(move=move, topic_index=topic_index))

    assert "Your next move" in system
    assert expected in system


def test_the_move_points_at_the_plan_by_number_without_copying_plan_text() -> None:
    # Plan text is untrusted (the user can edit the plan): it stays inside the delimited
    # block, and the instruction only refers to it by topic number.
    plan = make_plan()
    system = system_for(Directive(move="next_topic", topic_index=1))

    instructions = system.split(f'<{TAG} kind="interview_plan">')[0]
    assert plan.topics[1].opening_question not in instructions
    assert plan.topics[1].title not in instructions
