"""Central memory: what the orchestrator and the specialists share, and for how long.

- Context (`FarmerContext`): who is asking. The app passes it with every run. Agents read it
  and never change it.
- State (`AgriVibeState`): one conversation, saved per thread_id by the checkpointer.
  `messages` belong to the orchestrator alone. `requirements`, `findings`, `missing`, and
  `clarification_count` are the shared workflow state.
- Store: what outlives a conversation. Each farmer's saved facts, under ("farmers", user_id).
"""

from dataclasses import dataclass
from typing import Annotated, Any, NotRequired, TypedDict

from langchain.agents import AgentState
from langchain.agents.middleware import ModelRequest, dynamic_prompt


@dataclass
class FarmerContext:
    """Who is asking. Passed with every run."""

    user_id: str


class Requirements(TypedDict):
    """What the orchestrator gathered from the farmer before calling a specialist."""

    field_id: str
    crop: str
    problem: str
    timeframe: str
    variety: NotRequired[str]
    sowing_date: NotRequired[str]


class Finding(TypedDict):
    """One specialist's report: a summary to read, and the data it is based on."""

    summary: str
    sources: NotRequired[list[dict[str, Any]]]  # knowledge only: the passages it cites, for the page
    data: dict[str, Any]  # FieldSat's reply, MarketMCP's reply, or FieldOracle's found and citations; empty if failed


def merge_findings(current: dict[str, Finding], update: dict[str, Finding]) -> dict[str, Finding]:
    """Combines the findings that specialists write.

    An empty update clears the findings at the start of each turn.
    """
    if not update:
        return {}
    return current | update


def merge_missing(current: list[str], update: list[str]) -> list[str]:
    """Combines the names of specialists that failed or timed out in the current turn.

    An empty update clears the list at the start of each turn.
    """
    if not update:
        return []
    combined = list(current)
    for item in update:
        if item not in combined:
            combined.append(item)
    return combined


class AgriVibeState(AgentState):
    """The orchestrator's state: its messages, plus the shared workflow state."""

    requirements: NotRequired[Requirements]
    findings: Annotated[dict[str, Finding], merge_findings]
    missing: Annotated[list[str], merge_missing]
    clarification_count: NotRequired[int]


@dynamic_prompt
def remember_the_farm(request: ModelRequest[FarmerContext]) -> str:
    """Adds the farmer's saved facts, from the store, to the orchestrator's system prompt.

    Only facts explicitly saved for this user_id are included.
    """
    prompt = request.system_prompt or ""
    store = request.runtime.store
    saved = store.get(("farmers", request.runtime.context.user_id), "farm") if store else None
    if saved is None:
        return prompt
    farm = saved.value
    base = f"This farmer's saved field is {farm['field_id']} ({farm.get('crop', 'paddy')})."
    extras = []
    if farm.get("variety"):
        extras.append(f"variety {farm['variety']}")
    if farm.get("sowing_date"):
        extras.append(f"sowing date {farm['sowing_date']}")
    extra_text = f" Saved details: {', '.join(extras)}." if extras else ""
    return prompt + f"\n\n{base}{extra_text} Use it when they do not name a field."
