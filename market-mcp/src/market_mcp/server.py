"""MarketMCP: a FastMCP server with made-up Sri Lankan paddy prices (Case 1)."""

import re

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from market_mcp import __version__
from market_mcp.data import DATA_LABEL, GUARANTEED_PRICES, PADDY_PRICES

LATEST_WEEK = PADDY_PRICES[-1]["week"]

INSTRUCTIONS = (
    "Read-only paddy market prices for Sri Lanka. All figures are MADE UP (data_label "
    f"{DATA_LABEL}). Prices are quoted per market variety: Nadu or Samba. Weeks are ISO weeks; "
    f"the latest week in the data is {LATEST_WEEK}, so 'this week' means {LATEST_WEEK} and 'last week' "
    "means the week before it. Use get_paddy_prices for weekly mill-gate prices and get_guaranteed_price "
    "for the government guaranteed minimum price."
)

# Words a farmer adds around the variety name: "Nadu rice", "samba paddy", "nadu variety".
FILLER = re.compile(r"\b(?:rice|paddy|variety|vee|wee|type)\b", re.IGNORECASE)


def _norm_variety(variety: str) -> str:
    return " ".join(FILLER.sub(" ", variety).replace("-", " ").lower().split())


def _find(rows, variety: str) -> list:
    target = _norm_variety(variety)
    return [row for row in rows if _norm_variety(row["variety"]) == target]


def _unknown(variety: str) -> ToolError:
    available = ", ".join(sorted({r["variety"] for r in PADDY_PRICES}))
    return ToolError(f"No price data for '{variety}'. Prices exist only for: {available}.")


def create_server() -> FastMCP:
    mcp = FastMCP(
        name="MarketMCP",
        instructions=INSTRUCTIONS,
        version=__version__,
        mask_error_details=True,
    )

    @mcp.tool
    def get_paddy_prices(variety: str, week: str | None = None) -> dict:
        """Weekly mill-gate paddy prices (LKR per kg) for one variety. Made-up data.

        Args:
            variety: The market variety: 'Nadu' or 'Samba'.
            week: Optional ISO week such as '2026-W45'. Omit to get all 6 weeks, latest last.
        """
        rows = _find(PADDY_PRICES, variety)
        if not rows:
            raise _unknown(variety)
        if week is not None:
            rows = [row for row in rows if row["week"].lower() == week.strip().lower()]
            if not rows:
                weeks = ", ".join(r["week"] for r in _find(PADDY_PRICES, variety))
                raise ToolError(f"No price data for '{variety}' in week '{week}'. Weeks available: {weeks}.")
        latest = rows[-1]
        return {
            "variety": latest["variety"],
            "unit": "LKR/kg",
            "latest_week": latest["week"],
            "latest_price_lkr_per_kg": latest["mill_gate_lkr_per_kg"],
            "trend": latest["trend"],
            "prices": rows,
            "data_label": DATA_LABEL,
        }

    @mcp.tool
    def get_guaranteed_price(variety: str | None = None) -> dict:
        """The government guaranteed minimum paddy price (LKR per kg). Made-up data.

        Args:
            variety: Optional market variety: 'Nadu' or 'Samba'. Omit for both.
        """
        if variety is None:
            return {"guaranteed_prices": list(GUARANTEED_PRICES), "unit": "LKR/kg", "data_label": DATA_LABEL}
        matched = _find(GUARANTEED_PRICES, variety)
        if not matched:
            raise _unknown(variety)
        return {**matched[0], "unit": "LKR/kg"}

    return mcp
