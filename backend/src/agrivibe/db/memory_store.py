"""Persistent store and checkpointer factory (Case 4: Memory with Manners).

Uses Postgres (PostgresStore + AsyncPostgresSaver) when DATABASE_URL is configured, and falls
back to LangGraph's InMemoryStore + InMemorySaver when DATABASE_URL is unset (e.g., unit tests).
"""

import logging
from contextlib import AsyncExitStack
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Checkpointer

logger = logging.getLogger(__name__)


async def create_store_and_checkpointer(
    database_url: str | None,
) -> tuple[BaseStore, Checkpointer, AsyncExitStack | None]:
    """Creates the LangGraph store and checkpointer.

    Returns:
        (store, checkpointer, exit_stack) where exit_stack should be closed on app shutdown
        if Postgres connections were opened.
    """
    if not database_url:
        return InMemoryStore(), InMemorySaver(), None

    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from langgraph.store.postgres import PostgresStore
    except ImportError as err:
        raise RuntimeError(
            "DATABASE_URL is set, but langgraph-checkpoint-postgres / psycopg is not installed."
        ) from err

    stack = AsyncExitStack()
    store: Any = stack.enter_context(PostgresStore.from_conn_string(database_url))
    checkpointer: Any = await stack.enter_async_context(
        AsyncPostgresSaver.from_conn_string(database_url)
    )
    store.setup()
    await checkpointer.setup()
    logger.info("Connected to Postgres store and async checkpointer.")
    return store, checkpointer, stack
