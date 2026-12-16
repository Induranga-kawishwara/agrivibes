"""ASGI entrypoint for running MarketMCP with uvicorn."""

from market_mcp.server import create_server

app = create_server().http_app(path="/mcp")
