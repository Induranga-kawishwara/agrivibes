import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from market_mcp.data import DATA_LABEL, GUARANTEED_PRICES, PADDY_PRICES
from market_mcp.server import INSTRUCTIONS, create_server


async def call(tool: str, args: dict) -> dict:
    async with Client(create_server()) as client:
        return (await client.call_tool(tool, args)).structured_content


def test_dataset_is_12_rows_2_varieties_6_weeks_labelled_made_up():
    assert len(PADDY_PRICES) == 12
    assert {row["variety"] for row in PADDY_PRICES} == {"Nadu", "Samba"}
    assert len({row["week"] for row in PADDY_PRICES}) == 6
    assert all(row["data_label"] == DATA_LABEL for row in (*PADDY_PRICES, *GUARANTEED_PRICES))
    assert "MADE UP" in INSTRUCTIONS


async def test_prices_for_a_variety_return_all_weeks_with_unit_and_trend():
    data = await call("get_paddy_prices", {"variety": "Nadu"})
    assert data["variety"] == "Nadu"
    assert data["unit"] == "LKR/kg"
    assert len(data["prices"]) == 6
    assert data["latest_week"] == "2026-W46"
    assert data["latest_price_lkr_per_kg"] == 118.5


@pytest.mark.parametrize("spelling", ["Nadu rice", "nadu paddy", "NADU", " nadu "])
async def test_variety_lookup_tolerates_how_farmers_write_it(spelling):
    data = await call("get_paddy_prices", {"variety": spelling})
    assert data["variety"] == "Nadu"


async def test_prices_for_one_week():
    data = await call("get_paddy_prices", {"variety": "Samba", "week": "2026-W44"})
    assert len(data["prices"]) == 1
    assert data["prices"][0]["mill_gate_lkr_per_kg"] == 101.5


async def test_unknown_variety_or_week_raises_instead_of_inventing_a_price():
    async with Client(create_server()) as client:
        with pytest.raises(ToolError, match="Nadu, Samba"):
            await client.call_tool("get_paddy_prices", {"variety": "Keeri Samba"})
        with pytest.raises(ToolError, match="Weeks available"):
            await client.call_tool("get_paddy_prices", {"variety": "Nadu", "week": "2025-W01"})


async def test_guaranteed_price_for_one_and_for_all():
    one = await call("get_guaranteed_price", {"variety": "Nadu"})
    assert one["guaranteed_price_lkr_per_kg"] == 105.0
    assert one["data_label"] == DATA_LABEL
    both = await call("get_guaranteed_price", {})
    assert len(both["guaranteed_prices"]) == 2
