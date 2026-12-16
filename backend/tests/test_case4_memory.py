"""Tests for Case 4: Memory with Manners (facts, updates, isolation, DELETE /memory/{user_id}, restart)."""

import asyncio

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
