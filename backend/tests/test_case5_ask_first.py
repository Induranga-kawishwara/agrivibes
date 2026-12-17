"""Tests for Case 5: Ask First (needs_clarification, slot filling, max 2 questions, saved field)."""

import asyncio

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.orchestrator.clarification import REQUIRED_SLOTS, classify_question
from agrivibe.agents.weather import build_weather_agent
from agrivibe.dependencies import get_chat_service
from agrivibe.main import app
from agrivibe.service.chatting import ChatService
from tests.fakes import ScriptedChatModel, load_fake_fieldsat
from tests.test_chat import REQUIREMENTS, calls, chat


def _setup_ask_first(vector_store, store=None, max_clarifications=2, **replies):
    store = store or InMemoryStore()
    fieldsat = asyncio.run(load_fake_fieldsat())
    names = ["orchestrator", "weather", "farm_context", "knowledge", "advisory"]
    models = {name: ScriptedChatModel(replies=list(replies.get(name, []))) for name in names}
    agent = build_orchestrator(
        models["orchestrator"],
        fieldsat,
        build_weather_agent(models["weather"], fieldsat),
        build_farm_context_agent(models["farm_context"], fieldsat),
        build_fieldoracle_agent(models["knowledge"], vector_store),
        build_advisory_agent(models["advisory"]),
        checkpointer=InMemorySaver(),
        store=store,
    )
    service = ChatService(agent, store=store, ask_first=True, max_clarifications=max_clarifications)
    app.dependency_overrides[get_chat_service] = lambda: service
    return models


def test_required_slots_defined_per_question_type():
    assert REQUIRED_SLOTS["knowledge"] == ()
    assert REQUIRED_SLOTS["market"] == ()
    assert REQUIRED_SLOTS["field_state"] == ("field_id",)
    assert REQUIRED_SLOTS["sell_decision"] == ("field_id",)
    assert REQUIRED_SLOTS["decision"] == ("field_id", "problem")


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Should I spray?", "decision"),
        ("Should I sell my harvest now or wait two weeks?", "sell_decision"),
        ("What was the price of Nadu rice last week?", "market"),
        ("Is my field stressed?", "field_state"),
        ("When is the first top dressing due?", "knowledge"),
    ],
)
def test_question_types(message, expected):
    assert classify_question(message) == expected


def test_spec_walkthrough_field_then_problem_then_answer(client, vector_store):
    models = _setup_ask_first(
        vector_store,
        orchestrator=[
            calls(("save_requirements", {**REQUIREMENTS, "problem": "leaf blast"})),
            calls(("ask_weather_agent", {"task": "Rain check"})),
            AIMessage(content="Wait until the rain passes before spraying Minneriya for leaf blast."),
        ],
        weather=[
            calls(("get_weather_context", {"field_id": "SL-PADDY-MINNERIYA"})),
            AIMessage(content="46 mm rain expected."),
        ],
    )

    first = chat(client, "Should I spray?", user_id="farmer-new")
    assert first["status"] == "needs_clarification"
    assert first["tools_called"] == []
    assert "which field" in first["answer"].lower()

    second = chat(client, "Minneriya", user_id="farmer-new", thread_id=first["thread_id"])
    assert second["status"] == "needs_clarification"
    assert second["tools_called"] == []
    assert "problem" in second["answer"].lower()
    assert "field" not in second["answer"].lower()  # the field is known: never re-asked
    assert models["orchestrator"].calls == 0

    third = chat(client, "Leaf blast", user_id="farmer-new", thread_id=first["thread_id"])
    assert third["status"] == "answered"
    assert "ask_weather_agent" in third["tools_called"]
    sent = models["orchestrator"].received[0][-1].text
    assert "Should I spray?" in sent and "Minneriya" in sent and "Leaf blast" in sent


def test_details_given_up_front_are_not_asked_again(client, vector_store):
    _setup_ask_first(vector_store, orchestrator=[AIMessage(content="Checking Minneriya for leaf blast.")])

    body = chat(client, "Should I spray my Minneriya field for leaf blast?", user_id="farmer-clear")

    assert body["status"] == "answered"


def test_never_more_than_two_questions_in_a_row(client, vector_store):
    _setup_ask_first(
        vector_store,
        max_clarifications=2,
        orchestrator=[AIMessage(content="Proceeding with general advice.")],
    )

    r1 = chat(client, "Should I do something?", user_id="farmer-vague")
    assert r1["status"] == "needs_clarification"
    r2 = chat(client, "Not sure", user_id="farmer-vague", thread_id=r1["thread_id"])
    assert r2["status"] == "needs_clarification"
    r3 = chat(client, "Still not sure", user_id="farmer-vague", thread_id=r1["thread_id"])
    assert r3["status"] == "answered"


def test_saved_field_means_no_field_question(client, vector_store):
    store = InMemoryStore()
    store.put(("farmers", "farmer-known"), "farm", {"field_id": "SL-PADDY-MINNERIYA", "crop": "paddy"})
    _setup_ask_first(
        vector_store,
        store=store,
        orchestrator=[AIMessage(content="Top dressing is due 30 days after sowing.")],
    )

    knowledge = chat(client, "When is the first top dressing due?", user_id="farmer-known")
    assert knowledge["status"] == "answered"

    decision = chat(client, "Should I spray?", user_id="farmer-known")
    assert decision["status"] == "needs_clarification"
    assert "field" not in decision["answer"].lower()


def test_knowledge_and_market_questions_never_ask(client, vector_store):
    _setup_ask_first(vector_store, orchestrator=[AIMessage(content="Answer.")] * 2)

    assert chat(client, "What is the urea rate for Bg 352?", user_id="new-1")["status"] == "answered"
    assert chat(client, "What was the price of Nadu rice last week?", user_id="new-2")["status"] == "answered"
