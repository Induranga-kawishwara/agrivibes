"""Tests for Case 5: Ask First (needs_clarification, slot filling, max 2 questions, saved field)."""

import asyncio

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.orchestrator.clarification import REQUIRED_SLOTS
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
    assert REQUIRED_SLOTS["field_state"] == ("field_id",)
    assert REQUIRED_SLOTS["decision"] == ("field_id", "problem")


def test_vague_decision_asks_first_and_continues_on_same_thread(client, vector_store):
    models = _setup_ask_first(
        vector_store,
        orchestrator=[
            calls(("save_requirements", REQUIREMENTS)),
            calls(("ask_weather_agent", {"task": "Rain check"})),
            AIMessage(content="Wait until the rain passes before spraying Minneriya."),
        ],
        weather=[
            calls(("get_weather_context", {"field_id": "SL-PADDY-MINNERIYA"})),
            AIMessage(content="46 mm rain expected."),
        ],
    )

    first = chat(client, "Should I spray?", user_id="farmer-new")
    assert first["status"] == "needs_clarification"
    assert first["tools_called"] == []
    assert "field" in first["answer"].lower()
    assert models["orchestrator"].calls == 0

    second = chat(client, "Minneriya", user_id="farmer-new", thread_id=first["thread_id"])
    assert second["status"] == "ok"
    assert "ask_weather_agent" in second["tools_called"]
    assert "Minneriya" in second["answer"]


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
    assert r3["status"] == "ok"


def test_saved_field_skips_field_question(client, vector_store):
    store = InMemoryStore()
    store.put(("farmers", "farmer-known"), "farm", {"field_id": "SL-PADDY-MINNERIYA", "crop": "paddy"})
    _setup_ask_first(
        vector_store,
        store=store,
        orchestrator=[AIMessage(content="Checking Minneriya before you spray.")],
    )

    body = chat(client, "Should I spray?", user_id="farmer-known")
    assert body["status"] == "ok"
