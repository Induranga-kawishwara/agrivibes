"""Read-only tool result cache with TTL and single-retry for transient failures (Case 2)."""

import asyncio
import json
import logging
import time
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

logger = logging.getLogger(__name__)

READ_ONLY_TOOLS = frozenset({
    "list_fields",
    "get_satellite_analysis",
    "get_weather_context",
    "get_paddy_prices",
    "get_guaranteed_price",
    "search_knowledge",
})

TRANSIENT_MARKERS = ("503", "timeout", "timed out", "temporarily", "connection", "502", "504")


def _cache_key(tool_name: str, args: dict[str, Any]) -> str:
    return f"{tool_name}:{json.dumps(args, sort_keys=True, default=str)}"


def _is_transient_message(msg: ToolMessage) -> bool:
    if msg.status != "error":
        return False
    lower = msg.text.lower()
    return any(marker in lower for marker in TRANSIENT_MARKERS)


class TTLCache:
    """In-memory TTL cache for read-only tool results. Failed calls are never cached."""

    def __init__(self, ttl_s: float = 300.0):
        if ttl_s < 0:
            raise ValueError("TOOL_CACHE_TTL_S must be >= 0.")
        self.ttl_s = ttl_s
        self._entries: dict[str, tuple[float, dict[str, Any]]] = {}
        self.hits = 0
        self.misses = 0

    def get(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any] | None:
        if self.ttl_s <= 0:
            return None
        key = _cache_key(tool_name, args)
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        expires_at, payload = entry
        if time.monotonic() >= expires_at:
            del self._entries[key]
            self.misses += 1
            return None
        self.hits += 1
        return payload

    def set(self, tool_name: str, args: dict[str, Any], message: ToolMessage) -> None:
        if self.ttl_s <= 0 or message.status == "error":
            return
        key = _cache_key(tool_name, args)
        self._entries[key] = (
            time.monotonic() + self.ttl_s,
            {
                "content": message.content,
                "name": message.name,
                "status": message.status,
                "artifact": message.artifact,
            },
        )

    def clear(self) -> None:
        self._entries.clear()


class ToolCacheMiddleware(AgentMiddleware):
    """Caches successful read-only tool calls and retries transient failures once."""

    def __init__(self, cache: TTLCache, retry_transient: bool = True):
        super().__init__()
        self.cache = cache
        self.retry_transient = retry_transient

    async def awrap_tool_call(self, request, handler):
        tool_name = request.tool_call["name"]
        args = request.tool_call.get("args") or {}
        if tool_name not in READ_ONLY_TOOLS:
            return await handler(request)

        cached = self.cache.get(tool_name, args)
        if cached is not None:
            return ToolMessage(
                content=cached["content"],
                tool_call_id=request.tool_call["id"],
                name=cached["name"],
                status=cached["status"],
                artifact=cached["artifact"],
            )

        try:
            result = await handler(request)
        except (TimeoutError, ConnectionError, OSError) as err:
            if not self.retry_transient:
                raise
            logger.warning("Transient error in %s (%s); retrying once", tool_name, err)
            await asyncio.sleep(0.05)
            result = await handler(request)

        if isinstance(result, ToolMessage) and self.retry_transient and _is_transient_message(result):
            logger.warning("Transient tool error in %s; retrying once", tool_name)
            await asyncio.sleep(0.05)
            result = await handler(request)

        if isinstance(result, ToolMessage) and result.status != "error":
            self.cache.set(tool_name, args, result)
        return result
