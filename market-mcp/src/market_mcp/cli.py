"""CLI entrypoint for MarketMCP."""

import argparse

from market_mcp.server import create_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MarketMCP server.")
    parser.add_argument("--transport", default="http", choices=["stdio", "http", "streamable-http"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()

    server = create_server()
    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport="streamable-http", host=args.host, port=args.port, path="/mcp")
