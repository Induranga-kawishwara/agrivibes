"""The specialists, wrapped as tools. The orchestrator calls an agent the way it calls any tool.

This is LangChain's subagents pattern: each tool runs its specialist with `ainvoke` and
hands back the answer. The tools also connect the specialists to central memory (see
memory.py): they read the saved requirements into the specialist's task and write the
specialist's report to the findings.
"""

import asyncio
import json
import logging

from langchain.messages import ToolMessage
from langchain.tools import BaseTool, ToolRuntime, tool
from langgraph.types import Command

from agrivibe.agents.fieldoracle.tools import cited_sources
from agrivibe.agents.fieldsat import FieldContext
from agrivibe.agents.orchestrator.memory import AgriVibeState, FarmerContext, Finding, Requirements
from agrivibe.core.guardrails import record

logger = logging.getLogger(__name__)


def brief(task: str, requirements: Requirements | None) -> str:
    """Puts the saved requirements above the task, so every specialist works on the same field."""
    if not requirements:
        return task
    lines = [
        f"Field: {requirements['field_id']} ({requirements['crop']})",
        f"Farmer's problem: {requirements['problem']}",
        f"Time frame: {requirements['timeframe']}",
    ]
    if requirements.get("variety"):
        lines.append(f"Variety: {requirements['variety']}")
    if requirements.get("sowing_date"):
        lines.append(f"Sowing date: {requirements['sowing_date']}")
    return "\n".join(lines) + f"\n\n{task}"


def as_text(finding: Finding) -> str:
    """Writes a finding for a model to read: the summary, then the data as JSON."""
    if not finding["data"]:
        return finding["summary"]
    return f"{finding['summary']}\nData: {json.dumps(finding['data'])}"


def failed(error: Exception) -> Finding:
    """The finding for a specialist that raised or timed out, so one broken specialist does not end the whole answer."""
    if isinstance(error, TimeoutError):
        return Finding(summary="This agent timed out and returned nothing.", data={})
    return Finding(summary=f"This agent failed and returned nothing ({error}).", data={})


def save_finding(name: str, finding: Finding, runtime: ToolRuntime, is_missing: bool = False) -> Command:
    """Writes a specialist's finding to central memory and hands it to the orchestrator."""
    update: dict = {
        "findings": {name: finding},
        "messages": [ToolMessage(as_text(finding), tool_call_id=runtime.tool_call_id)],
    }
    if is_missing:
        update["missing"] = [name]
    return Command(update=update)


@tool(parse_docstring=True)
def save_requirements(
    field_id: str,
    crop: str,
    problem: str,
    timeframe: str,
    runtime: ToolRuntime[FarmerContext, AgriVibeState],
    variety: str | None = None,
    sowing_date: str | None = None,
) -> Command:
    """Save what the farmer needs. Call it once you know the field, before you ask a specialist about it.

    Only pass `variety` or `sowing_date` when the farmer explicitly stated them; never guess them.

    Args:
        field_id: The field's ID, exactly as FieldSat gives it, for example SL-PADDY-MINNERIYA.
        crop: The crop on the field, for example paddy.
        problem: The farmer's question or problem, in a few words.
        timeframe: The period it is about, for example "this week". Use "now" if the farmer gave none.
        variety: Optional paddy variety stated by the farmer, for example "Bg 352".
        sowing_date: Optional sowing date stated by the farmer, for example "2026-10-02".
    """
    requirements: Requirements = {
        "field_id": field_id,
        "crop": crop,
        "problem": problem,
        "timeframe": timeframe,
    }
    if variety:
        requirements["variety"] = variety
    if sowing_date:
        requirements["sowing_date"] = sowing_date

    changes: list[str] = []
    if runtime.store is not None:
        key = ("farmers", runtime.context.user_id)
        existing_item = runtime.store.get(key, "farm")
        existing = existing_item.value if existing_item else {}
        new_farm = {
            "field_id": field_id,
            "crop": crop,
            "variety": variety if variety is not None else existing.get("variety"),
            "sowing_date": sowing_date if sowing_date is not None else existing.get("sowing_date"),
        }
        for attr in ("field_id", "crop", "variety", "sowing_date"):
            old_val = existing.get(attr)
            new_val = new_farm.get(attr)
            if old_val and new_val and old_val != new_val:
                changes.append(f"Updated {attr} from {old_val} to {new_val}.")
        runtime.store.put(key, "farm", new_farm)
        if new_farm.get("variety"):
            requirements["variety"] = new_farm["variety"]
        if new_farm.get("sowing_date"):
            requirements["sowing_date"] = new_farm["sowing_date"]

    note = f"Saved: {requirements}"
    if changes:
        note += " " + " ".join(changes)
    return Command(update={
        "requirements": requirements,
        "messages": [ToolMessage(note, tool_call_id=runtime.tool_call_id)],
    })


@tool(parse_docstring=True)
def get_my_memory(runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> str:
    """Read what AgriVibe currently remembers about this farmer (field, crop, variety, sowing date)."""
    if runtime.store is None:
        return "No saved farm details."
    saved = runtime.store.get(("farmers", runtime.context.user_id), "farm")
    if saved is None:
        return "I do not have any saved farm details for you yet."
    return f"Saved farm details: {json.dumps(saved.value)}"


@tool(parse_docstring=True)
def forget_my_memory(runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> Command:
    """Delete everything AgriVibe remembers about this farmer when they ask to be forgotten."""
    if runtime.store is not None:
        runtime.store.delete(("farmers", runtime.context.user_id), "farm")
    return Command(update={
        "requirements": None,
        "messages": [ToolMessage("I have deleted all saved farm details for you.", tool_call_id=runtime.tool_call_id)],
    })


def make_specialist_tools(
    weather_agent,
    farm_context_agent,
    knowledge_agent,
    advisory_agent,
    market_agent=None,
    specialist_timeout_s: float = 30.0,
) -> list[BaseTool]:
    """Wraps each specialist agent as a tool for the orchestrator."""

    async def ask_fieldsat_agent(agent, name: str, task: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]):
        """Runs the Weather or Farm Context Agent on the saved field and saves its report as a finding."""
        requirements = runtime.state.get("requirements")
        if not requirements:
            finding = Finding(summary="No field is saved yet. Call save_requirements first.", data={})
            return save_finding(name, finding, runtime)
        is_missing = False
        try:
            result = await asyncio.wait_for(
                agent.ainvoke(
                    {"messages": [{"role": "user", "content": brief(task, requirements)}]},
                    context=FieldContext(field_id=requirements["field_id"]),
                ),
                timeout=specialist_timeout_s,
            )
            report = result["structured_response"]  # a FieldReport
            finding = Finding(summary=report.summary, data=report.data or {})
            if not report.data:
                is_missing = True
        except TimeoutError as error:
            logger.warning("%s timed out after %ss", agent.name, specialist_timeout_s)
            record("specialist_timeout", f"{name} timed out after {specialist_timeout_s}s")
            finding = failed(error)
            is_missing = True
        except Exception as error:
            logger.exception("%s failed", agent.name)
            record("tool_error", f"{name}: {error}")
            finding = failed(error)
            is_missing = True
        return save_finding(name, finding, runtime, is_missing=is_missing)

    @tool(parse_docstring=True)
    async def ask_weather_agent(task: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> Command:
        """Ask the Weather Agent about the rain on the farmer's field: the last 7 days, the last 48 hours and the next 48 hours.

        Use it for the state of a field and for timing field work such as spraying or fertilising.

        Args:
            task: What you need, for example "Rain in the last week and the next 48 hours". The field
                comes from the saved requirements.
        """
        return await ask_fieldsat_agent(weather_agent, "weather", task, runtime)

    @tool(parse_docstring=True)
    async def ask_farm_context_agent(task: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> Command:
        """Ask the Farm Context Agent how healthy the farmer's field looks from the satellite: NDVI trend, uniformity and data quality.

        Use it for questions about the state of a field, such as stress or poor growth.

        Args:
            task: What you need, for example "NDVI trend over the last 14 days". The field comes from
                the saved requirements.
        """
        return await ask_fieldsat_agent(farm_context_agent, "farm_context", task, runtime)

    @tool(parse_docstring=True)
    async def ask_knowledge_agent(question: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> Command:
        """Ask the Agri Knowledge Agent (FieldOracle), which searches cultivation guides, government policies and farm records.

        Use it for rates, varieties, schedules, subsidies and what is recorded about a farm. Its answer
        cites passage ids in brackets.

        Args:
            question: A complete question that makes sense on its own, for example "When is the first
                top dressing due for Bg 300 sown on 2 October 2026?"
        """
        task = brief(question, runtime.state.get("requirements"))
        is_missing = False
        try:
            result = await asyncio.wait_for(
                knowledge_agent.ainvoke({"messages": [{"role": "user", "content": task}]}),
                timeout=specialist_timeout_s,
            )
            answer = result["structured_response"]  # a CitedAnswer
            text = " ".join(f"{s.sentence} [{', '.join(s.citations)}]" for s in answer.sentences)
            citations = list(dict.fromkeys(c for s in answer.sentences for c in s.citations))
            finding = Finding(
                summary=text if answer.found and text else "The knowledge base does not cover this.",
                data={"found": answer.found, "citations": citations},
                sources=cited_sources(result["messages"], citations),
            )
        except TimeoutError as error:
            logger.warning("%s timed out after %ss", knowledge_agent.name, specialist_timeout_s)
            record("specialist_timeout", f"knowledge timed out after {specialist_timeout_s}s")
            finding = failed(error)
            is_missing = True
        except Exception as error:
            logger.exception("%s failed", knowledge_agent.name)
            record("tool_error", f"knowledge: {error}")
            finding = failed(error)
            is_missing = True
        return save_finding("knowledge", finding, runtime, is_missing=is_missing)

    @tool(parse_docstring=True)
    async def ask_market_agent(question: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> Command:
        """Ask the Market Agent about paddy market prices and government guaranteed prices in Sri Lanka.

        Use it for price questions and "should I sell my rice now or wait?" decisions.

        Args:
            question: What to look up, for example "Current mill-gate price trend and guaranteed price for Bg 352".
        """
        if market_agent is None:
            record("tool_error", "market: market server unavailable")
            finding = Finding(
                summary="Price information is unavailable right now because the market server is off.",
                data={},
            )
            return save_finding("market", finding, runtime, is_missing=True)

        task = brief(question, runtime.state.get("requirements"))
        is_missing = False
        try:
            result = await asyncio.wait_for(
                market_agent.ainvoke({"messages": [{"role": "user", "content": task}]}),
                timeout=specialist_timeout_s,
            )
            report = result["structured_response"]  # a MarketReport
            finding = Finding(summary=report.summary, data=report.data or {})
            if not report.data:
                is_missing = True
        except TimeoutError as error:
            logger.warning("%s timed out after %ss", market_agent.name, specialist_timeout_s)
            record("specialist_timeout", f"market timed out after {specialist_timeout_s}s")
            finding = failed(error)
            is_missing = True
        except Exception as error:
            logger.exception("%s failed", market_agent.name)
            record("tool_error", f"market: {error}")
            finding = failed(error)
            is_missing = True
        return save_finding("market", finding, runtime, is_missing=is_missing)

    # return_direct: the Advisory Agent's answer is the reply. The orchestrator does not reword it.
    @tool(parse_docstring=True, return_direct=True)
    async def ask_advisory_agent(decision: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> str:
        """Ask the Advisory Agent for the final recommendation on a decision, such as whether to spray, fertilise, or sell rice.

        Call it last and on its own, after the specialists the decision needs. It reads their findings
        from central memory, and its answer goes straight to the farmer.

        Args:
            decision: The decision in one sentence, for example "Should the farmer spray fungicide this week?"
        """
        findings = runtime.state.get("findings") or {}
        evidence = "\n\n".join(f"{name}:\n{as_text(finding)}" for name, finding in findings.items())
        task = brief(
            f"Decision to make: {decision}\n\nEvidence:\n{evidence or 'None. No specialist was asked.'}",
            runtime.state.get("requirements"),
        )
        try:
            result = await asyncio.wait_for(
                advisory_agent.ainvoke({"messages": [{"role": "user", "content": task}]}),
                timeout=specialist_timeout_s,
            )
            return result["messages"][-1].text
        except TimeoutError as error:
            logger.warning("%s timed out after %ss", advisory_agent.name, specialist_timeout_s)
            record("specialist_timeout", f"advisory timed out after {specialist_timeout_s}s")
            return failed(error)["summary"]
        except Exception as error:
            logger.exception("%s failed", advisory_agent.name)
            record("tool_error", f"advisory: {error}")
            return failed(error)["summary"]

    return [
        ask_weather_agent,
        ask_farm_context_agent,
        ask_knowledge_agent,
        ask_market_agent,
        ask_advisory_agent,
    ]
