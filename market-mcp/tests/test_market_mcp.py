import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from market_mcp.data import DATA_LABEL, PADDY_PRICES
from market_mcp.server import create_server


def test_dataset_has_12_rows_labelled_synthetic():
    assert len(PADDY_PRICES) == 12
    assert {row["variety"] for row in PADDY_PRICES} == {"Bg 352", "Bg 300"}
    assert all(row["data_label"] == DATA_LABEL for row in PADDY_PRICES)


async def test_get_paddy_prices_returns_variety_trend():
    server = create_server()
    async with Client(server) as client:
        result = await client.call_tool("get_paddy_prices", {"variety": "Bg 352"})
    data = result.structured_content
    assert data["variety"] == "Bg 352"
    assert len(data["prices"]) == 6
    assert data["latest_price_lkr_per_kg"] == 118.5
    assert data["data_label"] == DATA_LABEL


async def test_get_paddy_prices_specific_week():
    server = create_server()
    async with Client(server) as client:
        result = await client.call_tool("get_paddy_prices", {"variety": "Bg 300", "week": "2026-W44"})
    data = result.structured_content
    assert len(data["prices"]) == 1
    assert data["prices"][0]["mill_gate_lkr_per_kg"] == 101.5


async def test_get_paddy_prices_unknown_variety_raises():
    server = create_server()
    async with Client(server) as client:
        with pytest.raises(ToolError):
            await client.call_tool("get_paddy_prices", {"variety": "Unknown-99"})


async def test_get_guaranteed_price():
    server = create_server()
    async with Client(server) as client:
        result = await client.call_tool("get_guaranteed_price", {"variety": "Bg 352"})
    data = result.structured_content
    assert data["guaranteed_price_lkr_per_kg"] == 105.0
    assert data["data_label"] == DATA_LABEL
