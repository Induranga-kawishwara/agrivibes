"""Tests for Case 2: Slow and Broken Tools (timeouts, missing list, cache, validation, concurrency)."""

import asyncio
import time

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from pydantic import ValidationError

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.weather import build_weather_agent
from agrivibe.config import Settings
from agrivibe.core.cache import ToolCacheMiddleware, TTLCache
from agrivibe.dependencies import get_chat_service
from agrivibe.main import app
from agrivibe.service.chatting import ChatService
from tests.fakes import ScriptedChatModel, load_fake_fieldsat
from tests.test_chat import REQUIREMENTS, calls, chat


class SlowModel(ScriptedChatModel):
    delay_s: float = 0.2

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        time.sleep(self.delay_s)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_settings_validation_rejects_invalid_timeout_and_ttl():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, specialist_timeout_s=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, specialist_timeout_s=-2.5)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, tool_cache_ttl_s=-1)


def test_specialist_timeout_sets_missing_and_carries_on(client, vector_store):
    fieldsat = asyncio.run(load_fake_fieldsat())
    orch_model = ScriptedChatModel(replies=[
        calls(("save_requirements", REQUIREMENTS)),
        calls(("ask_weather_agent", {"task": "Rain forecast"})),
        AIMessage(content="Weather information timed out and is currently unavailable."),
    ])
    slow_weather = SlowModel(
        delay_s=0.3,
        replies=[AIMessage(content="Never reached")],
    )
    agent = build_orchestrator(
        orch_model,
        fieldsat,
        build_weather_agent(slow_weather, fieldsat),
        build_farm_context_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_fieldoracle_agent(ScriptedChatModel(replies=[]), vector_store),
        build_advisory_agent(ScriptedChatModel(replies=[])),
        specialist_timeout_s=0.05,
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    app.dependency_overrides[get_chat_service] = lambda: ChatService(agent)

    body = chat(client, "Will it rain on Minneriya?")

    assert body["missing"] == ["weather"]
    assert "specialist_timeout" in body["guardrails"]
    assert "unavailable" in body["answer"].lower()


def test_tool_cache_hits_on_repeat_and_never_caches_errors():
    async def _run():
        cache = TTLCache(ttl_s=60.0)
        mw = ToolCacheMiddleware(cache, retry_transient=False)
        calls_count = 0

        class Req:
            def __init__(self, name, args, call_id):
                self.tool_call = {"name": name, "args": args, "id": call_id}

        async def ok_handler(req):
            nonlocal calls_count
            calls_count += 1
            return ToolMessage(
                content="46 mm", tool_call_id=req.tool_call["id"], name=req.tool_call["name"], status="success"
            )

        r1 = await mw.awrap_tool_call(Req("get_weather_context", {"field_id": "SL-PADDY-MINNERIYA"}, "1"), ok_handler)
        r2 = await mw.awrap_tool_call(Req("get_weather_context", {"field_id": "SL-PADDY-MINNERIYA"}, "2"), ok_handler)
        assert calls_count == 1
        assert cache.hits == 1
        assert r1.content == r2.content == "46 mm"

        err_count = 0

        async def err_handler(req):
            nonlocal err_count
            err_count += 1
            return ToolMessage(
                content="503 unavailable", tool_call_id=req.tool_call["id"], name=req.tool_call["name"], status="error"
            )

        await mw.awrap_tool_call(Req("get_satellite_analysis", {"field_id": "SL-PADDY-SAT-FAIL"}, "3"), err_handler)
        await mw.awrap_tool_call(Req("get_satellite_analysis", {"field_id": "SL-PADDY-SAT-FAIL"}, "4"), err_handler)
        assert err_count == 2  # failed call was never cached

    asyncio.run(_run())


def test_ten_concurrent_requests(vector_store):
    fieldsat = asyncio.run(load_fake_fieldsat())

    async def one_request(i: int):
        orch = ScriptedChatModel(replies=[
            calls(("save_requirements", REQUIREMENTS)),
            calls(("ask_weather_agent", {"task": "Rain"})),
            AIMessage(content=f"Reply {i}: 46 mm forecast."),
        ])
        wx = ScriptedChatModel(replies=[
            calls(("get_weather_context", {"field_id": "SL-PADDY-MINNERIYA"})),
            AIMessage(content="46 mm forecast."),
        ])
        agent = build_orchestrator(
            orch,
            fieldsat,
            build_weather_agent(wx, fieldsat),
            build_farm_context_agent(ScriptedChatModel(replies=[]), fieldsat),
            build_fieldoracle_agent(ScriptedChatModel(replies=[]), vector_store),
            build_advisory_agent(ScriptedChatModel(replies=[])),
            checkpointer=InMemorySaver(),
            store=InMemoryStore(),
        )
        svc = ChatService(agent)
        return await svc.chat(f"Rain check {i}?", user_id=f"farmer-{i}")

    async def _run():
        results = await asyncio.gather(*(one_request(i) for i in range(10)))
        assert len(results) == 10
        assert all(r.missing == [] and "46 mm" in r.answer for r in results)

    asyncio.run(_run())


def _orchestrator(vector_store, orchestrator_replies, timeout_s=30.0, weather=(), farm=(), cache=None):
    fieldsat = asyncio.run(load_fake_fieldsat())
    guards = [ToolCacheMiddleware(cache)] if cache is not None else []
    agent = build_orchestrator(
        ScriptedChatModel(replies=list(orchestrator_replies)),
        fieldsat,
        build_weather_agent(ScriptedChatModel(replies=list(weather)), fieldsat, guards),
        build_farm_context_agent(ScriptedChatModel(replies=list(farm)), fieldsat, guards),
        build_fieldoracle_agent(ScriptedChatModel(replies=[]), vector_store),
        build_advisory_agent(ScriptedChatModel(replies=[AIMessage(content="Weather data is unavailable.")])),
        specialist_timeout_s=timeout_s,
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    app.dependency_overrides[get_chat_service] = lambda: ChatService(agent)


SLOW = {**REQUIREMENTS, "field_id": "SL-PADDY-SLOW"}


def test_slow_field_answers_within_the_time_limit_not_the_tool_delay(client, vector_store):
    _orchestrator(
        vector_store,
        [
            calls(("save_requirements", SLOW)),
            calls(("ask_farm_context_agent", {"task": "NDVI"}), ("ask_weather_agent", {"task": "Rain"})),
            calls(("ask_advisory_agent", {"decision": "Spray?"})),
        ],
        timeout_s=0.5,
        weather=[calls(("get_weather_context", {"field_id": "SL-PADDY-SLOW"}))],
        farm=[calls(("get_satellite_analysis", {"field_id": "SL-PADDY-SLOW", "comparison_days": 14}))],
    )

    started = time.monotonic()
    body = chat(client, "Should I spray SL-PADDY-SLOW this week?")
    elapsed = time.monotonic() - started

    assert elapsed < 3  # the fake tool takes 20 s; the two specialists run in parallel under a 0.5 s limit
    assert sorted(body["missing"]) == ["farm_context", "weather"]
    assert "unavailable" in body["answer"].lower()


def test_fieldsat_failing_mid_question_is_named_in_missing(client, vector_store):
    _orchestrator(
        vector_store,
        [
            calls(("save_requirements", {**REQUIREMENTS, "field_id": "SL-PADDY-WEATHER-FAIL"})),
            calls(("ask_weather_agent", {"task": "Rain"})),
            AIMessage(content="Weather data is unavailable for this field right now."),
        ],
        weather=[
            calls(("get_weather_context", {"field_id": "SL-PADDY-WEATHER-FAIL"})),
            AIMessage(content="The weather source is unavailable."),
        ],
    )

    body = chat(client, "Will it rain on SL-PADDY-WEATHER-FAIL?")

    assert body["missing"] == ["weather"]
    assert body["findings"]["weather"]["data"] == {}


def test_missing_is_empty_when_every_specialist_works(client, vector_store):
    _orchestrator(
        vector_store,
        [
            calls(("save_requirements", REQUIREMENTS)),
            calls(("ask_weather_agent", {"task": "Rain"})),
            AIMessage(content="46 mm of rain is forecast."),
        ],
        weather=[
            calls(("get_weather_context", {"field_id": "SL-PADDY-MINNERIYA"})),
            AIMessage(content="46 mm forecast."),
        ],
    )

    assert chat(client, "Will it rain on Minneriya?")["missing"] == []


def test_same_question_twice_uses_the_cache_and_another_field_does_not(client, vector_store):
    cache = TTLCache(ttl_s=60.0)

    def weather_turn(field_id):
        return [calls(("get_weather_context", {"field_id": field_id})), AIMessage(content="Rain report.")]

    def ask(field_id):
        _orchestrator(
            vector_store,
            [
                calls(("save_requirements", {**REQUIREMENTS, "field_id": field_id})),
                calls(("ask_weather_agent", {"task": "Rain"})),
                AIMessage(content="Rain report."),
            ],
            weather=weather_turn(field_id),
            cache=cache,
        )
        return chat(client, f"Will it rain on {field_id}?")

    ask("SL-PADDY-MINNERIYA")
    assert (cache.hits, cache.misses) == (0, 1)
    ask("SL-PADDY-MINNERIYA")
    assert (cache.hits, cache.misses) == (1, 1)
    ask("SL-PADDY-KALA-WEWA")
    assert (cache.hits, cache.misses) == (1, 2)


def test_cache_expires_after_its_lifetime(monkeypatch):
    cache = TTLCache(ttl_s=10.0)
    message = ToolMessage(content="46 mm", tool_call_id="1", name="get_weather_context", status="success")
    now = [1000.0]
    monkeypatch.setattr("agrivibe.core.cache.time.monotonic", lambda: now[0])
    cache.set("get_weather_context", {"field_id": "A"}, message)
    assert cache.get("get_weather_context", {"field_id": "A"}) is not None
    now[0] += 11
    assert cache.get("get_weather_context", {"field_id": "A"}) is None
