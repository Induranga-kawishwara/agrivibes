import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agrivibe.api import ask, chat, feedback, knowledge, memory
from agrivibe.core.mcp import load_fieldsat, load_market_mcp
from agrivibe.db.memory_store import create_store_and_checkpointer
from agrivibe.dependencies import build_chat_service, get_settings

# Print our own INFO lines, such as how long each rerank took. Libraries stay at WARNING.
logging.basicConfig(format="%(levelname)s:     %(name)s: %(message)s")
logging.getLogger("agrivibe").setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once when the app starts, before the first request."""
    settings = get_settings()
    fieldsat = await load_fieldsat(settings.fieldsat_url)
    print("FieldSat tools:", ", ".join(tool.name for tool in fieldsat.tools))
    market_mcp = await load_market_mcp(settings.market_mcp_url, required=False)
    if market_mcp.available:
        print("MarketMCP tools:", ", ".join(tool.name for tool in market_mcp.tools))
    store, checkpointer, exit_stack = await create_store_and_checkpointer(settings.database_url)
    app.state.store = store
    app.state.chat_service = build_chat_service(
        settings, fieldsat, market_mcp=market_mcp, store=store, checkpointer=checkpointer
    )
    try:
        yield
    finally:
        if exit_stack is not None:
            await exit_stack.aclose()


app = FastAPI(
    title="AgriVibe",
    description="The AgriVibe backend: FieldOracle's cited answers, and the agents that read FieldSat and MarketMCP.",
    version="0.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(knowledge.router)
app.include_router(ask.router)
app.include_router(chat.router)
app.include_router(feedback.router)
app.include_router(memory.router)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Reports that the service is up."""
    return {"status": "ok"}
