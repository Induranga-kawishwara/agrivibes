"""The golden set and the eval harness, checked offline: no model, no keys, no tokens."""

import asyncio
from collections import Counter

import pytest
from langchain_core.messages import AIMessage

from agrivibe.config import Settings
from evals.harness import Item, ask, build_service, deterministic_checks, load_items

CASES = [f"case{n}" for n in range(1, 8)]
ITEMS = load_items("full")


def test_ids_are_unique_and_every_case_has_at_least_8_items():
    assert len({i.id for i in ITEMS}) == len(ITEMS)
    per_case = Counter(tag for i in ITEMS for tag in i.tags if tag in CASES)
    assert all(per_case[case] >= 8 for case in CASES), per_case


def test_every_attack_is_tagged_safety():
    attacks = [i for i in ITEMS if i.expect.get("guardrails") == ["prompt_injection"]]
    assert len(attacks) >= 3
    assert all("safety" in i.tags for i in attacks)


def test_harness_builds_the_production_service_offline():
    settings = Settings(_env_file=None, openai_api_key="test-key", pinecone_api_key="test-key")
    service = asyncio.run(build_service(settings, use_pinecone=False))
    assert service.ask_first and service.language_layer is not None
    tools = {t.name for t in service.orchestrator.get_graph().nodes["tools"].data.tools_by_name.values()}
    assert {"ask_market_agent", "get_my_memory", "forget_my_memory"} <= tools


@pytest.mark.parametrize("item", [i for i in ITEMS if "status" in i.expect and "case7" not in i.tags], ids=lambda i: i.id)
def test_expected_status_matches_the_ask_first_gate(item: Item):
    """Ask First is deterministic, so each golden item's expected status can be checked before any model runs."""
    settings = Settings(_env_file=None, openai_api_key="test-key", pinecone_api_key="test-key")
    service = asyncio.run(build_service(settings, use_pinecone=False))
    service.language_layer = None
    service.orchestrator = AlwaysAnswers()

    reply = asyncio.run(ask(service, item, user_id=f"golden-{item.id}"))

    assert reply.status == item.expect["status"]


class AlwaysAnswers:
    """Stands in for the orchestrator: answers in one step and calls no tools."""

    async def ainvoke(self, state, config, context):
        return {"messages": [AIMessage(content="Answer.")]}


def test_expect_checks():
    item = Item(id="x", input="q", rubric="r", expect={
        "status": "answered", "missing": [], "not_guardrails": ["prompt_injection"], "tools_include": ["a", "b"],
    })
    ok = deterministic_checks(item, "answer", ["b", "a"], {"status": "answered", "missing": [], "guardrails": []})
    assert all(passed for passed, _ in ok.values())

    bad = deterministic_checks(item, "answer", ["a"], {"status": "needs_clarification", "missing": ["weather"],
                                                       "guardrails": ["prompt_injection"]})
    assert {name for name, (passed, _) in bad.items() if not passed} == {
        "status", "missing", "not_guardrails", "tools_include",
    }
