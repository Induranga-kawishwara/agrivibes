# MarketMCP

A FastMCP server with **made-up** Sri Lankan paddy prices, for AgriVibe's Market Agent (Case 1).
Every number in `src/market_mcp/data.py` is invented and labelled `MADE_UP_SYNTHETIC_DATA`.

## Data

12 rows: 2 market varieties (Nadu, Samba) × 6 ISO weeks (2026-W41 to 2026-W46), plus a guaranteed price per
variety. The latest week in the data is "this week", so "last week" is 2026-W45.

## Tools

| Tool | Arguments | Returns |
|---|---|---|
| `get_paddy_prices` | `variety` (Nadu or Samba; "Nadu rice" works too), optional `week` (e.g. `2026-W45`) | weekly mill-gate prices in LKR/kg, latest week, trend |
| `get_guaranteed_price` | optional `variety` | the government guaranteed price in LKR/kg |

An unknown variety or week raises a tool error that names what is available. The server never guesses a price.

## Run and test

```bash
uv sync
uv run market-mcp --transport http --port 8002   # AgriVibe's MARKET_MCP_URL is http://127.0.0.1:8002/mcp
uv run pytest
```

In Compose it runs as the `market-mcp` service, reachable only inside the Compose network.
