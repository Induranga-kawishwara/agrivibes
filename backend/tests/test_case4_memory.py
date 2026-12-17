"""Tests for Case 4: Memory with Manners (facts, updates, isolation, DELETE /memory/{user_id}, restart)."""

import asyncio
import os

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.weather import build_weather_agent
from agrivibe.dependencies import get_chat_service
from agrivibe.main import app
from agrivibe.service.chatting import ChatService
from tests.fakes import ScriptedChatModel, load_fake_fieldsat
from tests.test_chat import calls, chat


def _build_with_store(vector_store, store, replies):
    fieldsat = asyncio.run(load_fake_fieldsat())
    orch = ScriptedChatModel(replies=list(replies))
    agent = build_orchestrator(
        orch,
        fieldsat,
        build_weather_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_farm_context_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_fieldoracle_agent(ScriptedChatModel(replies=[]), vector_store),
        build_advisory_agent(ScriptedChatModel(replies=[])),
        checkpointer=InMemorySaver(),
        store=store,
    )
    app.state.store = store
    app.dependency_overrides[get_chat_service] = lambda: ChatService(agent, store=store)
    return orch


def test_memory_save_update_isolation_and_delete(client, vector_store):
    shared_store = InMemoryStore()

    # 1. Farmer-101 states field, variety, sowing_date
    _build_with_store(
        vector_store,
        shared_store,
        [
            calls(("save_requirements", {
                "field_id": "SL-PADDY-MINNERIYA", "crop": "paddy",
                "problem": "track farm", "timeframe": "now",
                "variety": "Bg 300", "sowing_date": "2026-10-02",
            })),
            AIMessage(content="Saved SL-PADDY-MINNERIYA, variety Bg 300, sown 2026-10-02."),
        ],
    )
    chat(client, "I farm Minneriya with Bg 300 sown on 2026-10-02.", user_id="farmer-101")

    saved = client.get("/memory/farmer-101").json()
    assert saved["farm"]["variety"] == "Bg 300"
    assert saved["farm"]["sowing_date"] == "2026-10-02"

    # 2. Update variety -> replaces old and mentions change
    orch2 = _build_with_store(
        vector_store,
        shared_store,
        [
            calls(("save_requirements", {
                "field_id": "SL-PADDY-MINNERIYA", "crop": "paddy",
                "problem": "update variety", "timeframe": "now",
                "variety": "Bg 352",
            })),
            AIMessage(content="Updated your variety from Bg 300 to Bg 352."),
        ],
    )
    body = chat(client, "Actually I switched to Bg 352.", user_id="farmer-101")
    assert "Bg 300 to Bg 352" in body["answer"]
    # ToolMessage sent to model included the change notice
    assert any("Updated variety from Bg 300 to Bg 352" in m.text for m in orch2.received[1])

    # 3. Simulated restart: new orchestrator with same store remembers farmer-101 only
    orch3 = _build_with_store(
        vector_store,
        shared_store,
        [AIMessage(content="Welcome back!"), AIMessage(content="Hello new farmer!")],
    )
    chat(client, "Hi", user_id="farmer-101")
    chat(client, "Hi", user_id="farmer-202")
    assert "This farmer's saved field is SL-PADDY-MINNERIYA" in orch3.received[0][0].text
    assert "variety Bg 352" in orch3.received[0][0].text
    assert "This farmer's saved field is" not in orch3.received[1][0].text

    # 4. DELETE /memory/{user_id} removes everything for farmer-101
    del_resp = client.delete("/memory/farmer-101")
    assert del_resp.status_code == 200
    assert client.get("/memory/farmer-101").json()["farm"] is None


SAVE_MINNERIYA = {
    "field_id": "SL-PADDY-MINNERIYA", "crop": "paddy", "problem": "track farm", "timeframe": "now",
    "variety": "Bg 300", "sowing_date": "2026-10-10",
}


def test_field_change_replaces_the_old_field_and_is_mentioned(client, vector_store):
    store = InMemoryStore()
    _build_with_store(vector_store, store, [calls(("save_requirements", SAVE_MINNERIYA)), AIMessage(content="Saved.")])
    chat(client, "I grow BG 300 on my Minneriya field, sown on 10 October.", user_id="farmer-101")

    orch = _build_with_store(
        vector_store,
        store,
        [
            calls(("save_requirements", {
                "field_id": "SL-PADDY-KALA-WEWA", "crop": "paddy", "problem": "new field", "timeframe": "now",
            })),
            AIMessage(content="I've updated your field from SL-PADDY-MINNERIYA to SL-PADDY-KALA-WEWA."),
        ],
    )
    chat(client, "I sold the Minneriya field. I now rent one in Kala Wewa.", user_id="farmer-101")

    farm = client.get("/memory/farmer-101").json()["farm"]
    assert farm["field_id"] == "SL-PADDY-KALA-WEWA"
    assert farm["variety"] == "Bg 300"  # not restated, so kept
    assert any("Updated field_id from SL-PADDY-MINNERIYA to SL-PADDY-KALA-WEWA" in m.text for m in orch.received[1])


def test_variety_and_sowing_date_are_never_guessed(client, vector_store):
    store = InMemoryStore()
    _build_with_store(
        vector_store,
        store,
        [
            calls(("save_requirements", {
                "field_id": "SL-PADDY-MINNERIYA", "crop": "paddy", "problem": "stress", "timeframe": "now",
            })),
            AIMessage(content="Saved."),
        ],
    )
    chat(client, "Is my Minneriya field stressed?", user_id="farmer-303")

    farm = client.get("/memory/farmer-303").json()["farm"]
    assert farm["variety"] is None
    assert farm["sowing_date"] is None


def test_delete_removes_only_that_farmer(client, vector_store):
    store = InMemoryStore()
    store.put(("farmers", "farmer-101"), "farm", {"field_id": "SL-PADDY-MINNERIYA", "crop": "paddy"})
    store.put(("farmers", "farmer-102"), "farm", {"field_id": "SL-PADDY-KALA-WEWA", "crop": "paddy"})
    orch = _build_with_store(vector_store, store, [AIMessage(content="Which field is this about?")])

    body = client.delete("/memory/farmer-101").json()
    assert body["items_deleted"] == 1
    assert client.get("/memory/farmer-101").json()["farm"] is None
    assert client.get("/memory/farmer-102").json()["farm"]["field_id"] == "SL-PADDY-KALA-WEWA"

    chat(client, "When is my top dressing due?", user_id="farmer-101")
    assert "This farmer's saved field is" not in orch.received[0][0].text


def test_forget_and_recall_in_chat(client, vector_store):
    store = InMemoryStore()
    store.put(("farmers", "farmer-404"), "farm", {"field_id": "SL-PADDY-MINNERIYA", "crop": "paddy"})
    orch = _build_with_store(
        vector_store,
        store,
        [
            calls(("get_my_memory", {})),
            AIMessage(content="I remember SL-PADDY-MINNERIYA."),
            calls(("forget_my_memory", {})),
            AIMessage(content="I have deleted everything I saved about you."),
        ],
    )

    recall = chat(client, "What do you remember about me?", user_id="farmer-404")
    assert recall["tools_called"] == ["get_my_memory"]
    assert any("SL-PADDY-MINNERIYA" in m.text for m in orch.received[1])

    forget = chat(client, "Forget everything about me.", user_id="farmer-404")
    assert forget["tools_called"] == ["forget_my_memory"]
    assert client.get("/memory/farmer-404").json()["farm"] is None


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="set TEST_DATABASE_URL to a Postgres to run")
def test_facts_survive_a_restart_in_postgres():
    """Two separate connections stand in for the backend before and after a restart."""
    from agrivibe.db.memory_store import create_store_and_checkpointer

    url = os.environ["TEST_DATABASE_URL"]

    async def scenario():
        store, _, stack = await create_store_and_checkpointer(url)
        store.put(("farmers", "farmer-restart"), "farm", {"field_id": "SL-PADDY-MINNERIYA", "variety": "Bg 300"})
        await stack.aclose()

        store, _, stack = await create_store_and_checkpointer(url)
        saved = store.get(("farmers", "farmer-restart"), "farm")
        store.delete(("farmers", "farmer-restart"), "farm")
        await stack.aclose()
        return saved

    saved = asyncio.run(scenario())
    assert saved is not None and saved.value["variety"] == "Bg 300"
