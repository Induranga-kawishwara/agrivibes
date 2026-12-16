from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer

from agrivibe.agents.orchestrator.memory import AgriVibeState, FarmerContext, remember_the_farm
from agrivibe.agents.orchestrator.prompts import SYSTEM_PROMPT
from agrivibe.agents.orchestrator.tools import (
    forget_my_memory,
    get_my_memory,
    make_specialist_tools,
    save_requirements,
)
from agrivibe.core.mcp import FieldSat, pick_tools


def build_orchestrator(
    model: BaseChatModel,
    fieldsat: FieldSat,
    weather_agent,
    farm_context_agent,
    knowledge_agent,
    advisory_agent,
    market_agent=None,
    specialist_timeout_s: float = 30.0,
    checkpointer: Checkpointer = None,
    store: BaseStore | None = None,
    guardrails=(),
):
    """Builds the orchestrator: the one agent the farmer talks to.

    It works out what the farmer needs and calls the specialists as tools. Only the
    orchestrator keeps the conversation; every specialist starts fresh on each call.
    """
    tools = [
        *pick_tools(fieldsat.tools, "list_fields"),
        save_requirements,
        get_my_memory,
        forget_my_memory,
        *make_specialist_tools(
            weather_agent,
            farm_context_agent,
            knowledge_agent,
            advisory_agent,
            market_agent=market_agent,
            specialist_timeout_s=specialist_timeout_s,
        ),
    ]
    return create_agent(
        model,
        tools=tools,
        system_prompt=fieldsat.prompt(SYSTEM_PROMPT),
        middleware=[*guardrails, remember_the_farm],
        state_schema=AgriVibeState,
        context_schema=FarmerContext,
        checkpointer=checkpointer,
        store=store,
        name="orchestrator",
    )
