# MarketMCP

Synthetic Sri Lankan paddy market price MCP server for AgriVibe (Case 1: The Fifth Specialist).

> **Note:** All prices in `src/market_mcp/data.py` are **made up (synthetic)** for demonstration and testing.

## Tools
- `get_paddy_prices(variety, week=None)`: weekly mill-gate prices (LKR/kg) across 6 weeks for `Bg 352` and `Bg 300`.
- `get_guaranteed_price(variety=None)`: government guaranteed minimum paddy price (LKR/kg).

## Run locally
```bash
uv run market-mcp --transport http --port 8002
```

## Test
```bash
uv run pytest
```
