"""Tests for Case 1: The Fifth Specialist (MarketMCP + Market Agent)."""

import asyncio
import sys
from pathlib import Path

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.market import build_market_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.weather import build_weather_agent
from agrivibe.core.mcp import load_market_mcp
from agrivibe.dependencies import get_chat_service
from agrivibe.main import app
from agrivibe.service.chatting import ChatService
from tests.fakes import ScriptedChatModel, load_fake_fieldsat
from tests.test_chat import calls, chat

MARKET_SRC = str(Path(__file__).resolve().parents[2] / "market-mcp" / "src")
if MARKET_SRC not in sys.path:
    sys.path.insert(0, MARKET_SRC)

from market_mcp.server import create_server as create_market_server


def _build_with_market(vector_store, market_available=True, **replies):
    names = ["orchestrator", "weather", "farm_context", "knowledge", "market", "advisory"]
    models = {name: ScriptedChatModel(replies=list(replies.get(name, []))) for name in names}
    fieldsat = asyncio.run(load_fake_fieldsat())
    market_mcp = asyncio.run(
        load_market_mcp(create_market_server() if market_available else None, required=False)
    )
    market_agent = build_market_agent(models["market"], market_mcp) if market_mcp.available else None
    agent = build_orchestrator(
        models["orchestrator"],
        fieldsat,
        build_weather_agent(models["weather"], fieldsat),
        build_farm_context_agent(models["farm_context"], fieldsat),
        build_fieldoracle_agent(models["knowledge"], vector_store),
        build_advisory_agent(models["advisory"]),
        market_agent=market_agent,
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    service = ChatService(agent)
    app.dependency_overrides[get_chat_service] = lambda: service
    return agent, models


def test_price_question_routes_to_market_agent_only(client, vector_store):
    _build_with_market(
        vector_store,
        orchestrator=[
            calls(("ask_market_agent", {"question": "What is the price of Nadu paddy?"})),
            AIMessage(content="Nadu mill-gate price is 118.5 LKR/kg in 2026-W46 (rising)."),
        ],
        market=[
            calls(("get_paddy_prices", {"variety": "Nadu"})),
            AIMessage(content="Nadu is 118.5 LKR/kg in 2026-W46, rising from 108.0 LKR/kg."),
        ],
    )

    body = chat(client, "What is the current price of Nadu paddy?")

    assert body["tools_called"] == ["ask_market_agent"]
    assert body["missing"] == []
    assert "market" in body["findings"]
    assert body["findings"]["market"]["data"]["get_paddy_prices"]["latest_price_lkr_per_kg"] == 118.5


def test_sell_or_wait_routes_to_market_weather_then_advisory(client, vector_store):
    _, models = _build_with_market(
        vector_store,
        orchestrator=[
            calls(("save_requirements", {
                "field_id": "SL-PADDY-MINNERIYA", "crop": "paddy",
                "problem": "sell rice or wait", "timeframe": "this week", "variety": "Bg 352",
            })),
            calls(
                ("ask_market_agent", {"question": "Nadu price trend and guaranteed price"}),
                ("ask_weather_agent", {"task": "Rain forecast next 48 hours"}),
            ),
            calls(("ask_advisory_agent", {"decision": "Should the farmer sell Bg 352 now or wait?"})),
        ],
        market=[
            calls(("get_paddy_prices", {"variety": "Nadu"})),
            AIMessage(content="Nadu prices are rising to 118.5 LKR/kg (synthetic data)."),
        ],
        weather=[
            calls(("get_weather_context", {"field_id": "SL-PADDY-MINNERIYA"})),
            AIMessage(content="46 mm rain forecast in the next 48 hours."),
        ],
        advisory=[
            AIMessage(content="Nadu prices are rising (118.5 LKR/kg), but 46 mm rain is forecast; store safely if waiting."),
        ],
    )

    body = chat(client, "Should I sell my Bg 352 rice in Minneriya now or wait?")

    assert body["tools_called"] == [
        "save_requirements", "ask_market_agent", "ask_weather_agent", "ask_advisory_agent"
    ]
    assert "market" in body["findings"]
    assert "weather" in body["findings"]
    # Stretch: market finding is passed to Advisory Agent
    advisory_prompt = models["advisory"].received[0][-1].text
    assert "118.5" in advisory_prompt


def test_market_server_off_reports_unavailable_never_invents_price(client, vector_store):
    _build_with_market(
        vector_store,
        market_available=False,
        orchestrator=[
            calls(("ask_market_agent", {"question": "What is the price of Nadu paddy?"})),
            AIMessage(content="Price information is unavailable right now because the market server is off."),
        ],
    )

    body = chat(client, "What is the price of Nadu paddy?")

    assert body["missing"] == ["market"]
    assert "unavailable" in body["answer"].lower()
    assert body["findings"]["market"]["data"] == {}


def test_orchestrator_prompt_routes_price_and_sell_or_wait_questions():
    from agrivibe.agents.orchestrator.prompts import SYSTEM_PROMPT

    assert "ask_market_agent only" in SYSTEM_PROMPT
    assert "ask_market_agent and ask_weather_agent, then ask_advisory_agent" in SYSTEM_PROMPT


def test_non_market_question_keeps_baseline_routing(client, vector_store):
    _build_with_market(
        vector_store,
        orchestrator=[
            calls(("ask_knowledge_agent", {"question": "When is the first top dressing due?"})),
            AIMessage(content="The documents do not cover this."),
        ],
        knowledge=[
            calls(("search_knowledge", {"query": "first top dressing"})),
            AIMessage(content='{"found": false, "sentences": []}'),
        ],
    )

    body = chat(client, "When is the first top dressing due on the Minneriya field?")

    assert "ask_market_agent" not in body["tools_called"]
    assert "market" not in body["findings"]


def test_market_tool_failing_mid_question_is_reported_missing(client, vector_store):
    _build_with_market(
        vector_store,
        orchestrator=[
            calls(("ask_market_agent", {"question": "Price of Keeri Samba"})),
            AIMessage(content="Price information for Keeri Samba is unavailable."),
        ],
        market=[
            calls(("get_paddy_prices", {"variety": "Keeri Samba"})),
            AIMessage(content="Price information for Keeri Samba is unavailable; data exists for Nadu and Samba."),
        ],
    )

    body = chat(client, "What is the price of Keeri Samba?")

    assert body["missing"] == ["market"]
    assert body["findings"]["market"]["data"] == {}
