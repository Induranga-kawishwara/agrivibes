"""Market Agent: looks up paddy prices and guaranteed prices via MarketMCP."""

from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import ToolMessage
from pydantic import BaseModel

from agrivibe.agents.market.prompts import SYSTEM_PROMPT
from agrivibe.core.mcp import MarketMCP


class MarketReport(BaseModel):
    """Structured report returned by the Market Agent."""

    summary: str
    data: dict[str, Any] | None


class MarketReportMiddleware(AgentMiddleware):
    """Collects MarketMCP tool outputs into MarketReport under structured_response."""

    def after_agent(self, state: AgentState, runtime) -> dict:
        replies = [m for m in state["messages"] if isinstance(m, ToolMessage) and m.artifact]
        data: dict[str, Any] | None = None
        if replies:
            merged: dict[str, Any] = {}
            for reply in replies:
                sc = (reply.artifact or {}).get("structured_content") if isinstance(reply.artifact, dict) else None
                if isinstance(sc, dict):
                    merged[reply.name or "market"] = sc
            data = merged if merged else (
                replies[-1].artifact.get("structured_content") if isinstance(replies[-1].artifact, dict) else None
            )
        report = MarketReport(
            summary=state["messages"][-1].text,
            data=data,
        )
        return {"structured_response": report}


def build_market_agent(model: BaseChatModel, market_mcp: MarketMCP, guardrails=()):
    """Builds the Market Agent using tools loaded from MarketMCP."""
    return create_agent(
        model,
        tools=market_mcp.tools,
        system_prompt=market_mcp.prompt(SYSTEM_PROMPT),
        middleware=[*guardrails, MarketReportMiddleware()],
        name="market_agent",
    )
