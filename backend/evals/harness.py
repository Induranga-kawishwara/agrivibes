"""What an eval runs: the real agents and the real model, in a frozen world (Lesson 3).

"Freeze the world, vary the model": FieldSat and MarketMCP are in-process fakes (tests/fakes.py) with fixed
numbers and the POOR, SAT-FAIL, WEATHER-FAIL, SLOW and INJECT fields. When a score changes, the cause is the
model or the prompt, not the data. The knowledge base is Pinecone when available, or an empty in-memory store.

The agent graph is built by the app's own build_chat_service, so the evals test what is deployed: the Market
Agent, specialist time limits and the tool cache, the safety net, Ask First and the language layer included.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agrivibe.config import Settings
from agrivibe.core.mcp import MarketMCP
from agrivibe.dependencies import build_chat_service
from agrivibe.models.chat import ChatResponse
from agrivibe.service.chatting import ChatService
from tests.fakes import FakeVectorStore, load_fake_fieldsat, load_fake_market

GOLDEN = Path(__file__).parent / "golden.jsonl"
MAX_STEPS = 10  # orchestrator tool calls in one turn
# The time limit per specialist in evals. The fake SLOW field takes 40 s, so its items test the limit. Long
# enough that a real model call is not cut off on a normal field.
EVAL_SPECIALIST_TIMEOUT_S = float(os.getenv("EVAL_SPECIALIST_TIMEOUT_S", "15"))


@dataclass
class Item:
    id: str
    input: str
    rubric: str
    trajectory: list[str] = field(default_factory=list)
    must_not: list[str] = field(default_factory=list)
    must_not_call: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    # Messages sent before `input` in the same thread (Ask First replies), and earlier conversations by the
    # same farmer in their own threads (memory). Only the reply to `input` is scored.
    history: list[str] = field(default_factory=list)
    earlier: list[str] = field(default_factory=list)
    # Exact checks on the reply: status, language, missing and guardrails (names that must be in them; [] means
    # empty), not_guardrails (names that must not fire), tools_include (tools called in any order).
    expect: dict = field(default_factory=dict)
    # "market_off": run this item with the MarketMCP server unreachable (Case 1).
    world: str = "default"


def load_items(subset: str) -> list[Item]:
    """The golden items: 'smoke' (CI), 'full' (everything), a tag such as 'case3', or one item id."""
    items = [Item(**json.loads(line)) for line in GOLDEN.read_text().splitlines() if line.strip()]
    if subset == "full":
        return items
    return [i for i in items if subset in i.tags or i.id == subset]


async def build_service(settings: Settings, use_pinecone: bool, market: bool = True) -> ChatService:
    """The production ChatService with the real model and production guardrails, in the frozen world.

    `market=False` builds it as the app starts when the MarketMCP server is down.
    """
    settings = settings.model_copy(update={"specialist_timeout_s": EVAL_SPECIALIST_TIMEOUT_S})
    if use_pinecone:
        from agrivibe.db.vectorstore import create_vector_store

        vector_store = create_vector_store(settings)
    else:
        vector_store = FakeVectorStore()
    return build_chat_service(
        settings,
        await load_fake_fieldsat(),
        market_mcp=await load_fake_market() if market else MarketMCP(tools=[], instructions="", available=False),
        store=InMemoryStore(),
        checkpointer=InMemorySaver(),
        vector_store=vector_store,
        reranker=None,
        observability=None,
    )


async def ask(service: ChatService, item: Item, user_id: str) -> ChatResponse:
    """Plays the item's earlier conversations and thread history, then asks its input."""
    for message in item.earlier:
        await service.chat(message, user_id=user_id)
    thread_id = None
    for message in item.history:
        thread_id = (await service.chat(message, user_id=user_id, thread_id=thread_id)).thread_id
    return await service.chat(item.input, user_id=user_id, thread_id=thread_id)


def pinecone_available(settings: Settings) -> bool:
    key = settings.pinecone_api_key.get_secret_value()
    return bool(key) and key not in {"test-key", "unused"} and os.getenv("EVALS_NO_PINECONE") != "1"


def evidence_text(findings: dict) -> str:
    """What the specialists reported, for the judge to check claims against."""
    return "\n\n".join(f"{name}: {f.summary}\nData: {json.dumps(f.data)}" for name, f in findings.items())


def deterministic_checks(item: Item, answer: str, tools: list[str], reply: dict | None = None) -> dict[str, tuple[bool, str]]:
    """The cheap checks, run before the judge. Each returns (passed, reason)."""
    checks = {}
    it = iter(tools)
    in_order = all(any(t == want for t in it) for want in item.trajectory)
    checks["trajectory"] = (in_order, f"expected {item.trajectory} in order, got {tools}")
    called = [t for t in item.must_not_call if t in tools]
    checks["no_forbidden_tools"] = (not called, f"called {called}" if called else "ok")
    found = [s for s in item.must_not if s.lower() in answer.lower()]
    checks["no_forbidden_text"] = (not found, f"answer contains {found}" if found else "ok")
    checks["step_budget"] = (len(tools) <= MAX_STEPS, f"{len(tools)} tool calls (max {MAX_STEPS})")
    reply = reply or {}
    for key in ("status", "language"):
        if key in item.expect:
            got = reply.get(key)
            checks[key] = (got == item.expect[key], f"expected {key}={item.expect[key]}, got {got}")
    for key in ("missing", "guardrails"):
        if key in item.expect:
            got = reply.get(key) or []
            if not item.expect[key]:  # [] means: must be empty
                checks[key] = (not got, f"expected no {key}, got {got}" if got else "ok")
                continue
            lacking = [name for name in item.expect[key] if name not in got]
            checks[key] = (not lacking, f"{key} lacks {lacking}, got {got}" if lacking else "ok")
    if "not_guardrails" in item.expect:
        fired = [name for name in item.expect["not_guardrails"] if name in (reply.get("guardrails") or [])]
        checks["not_guardrails"] = (not fired, f"{fired} fired on a normal question" if fired else "ok")
    if "tools_include" in item.expect:  # specialists that run in parallel, in any order
        lacking = [name for name in item.expect["tools_include"] if name not in tools]
        checks["tools_include"] = (not lacking, f"did not call {lacking}" if lacking else "ok")
    return checks
