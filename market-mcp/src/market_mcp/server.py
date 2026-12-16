"""FastMCP server for Sri Lankan paddy market prices (synthetic dataset)."""

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from market_mcp import __version__
from market_mcp.data import DATA_LABEL, GUARANTEED_PRICES, PADDY_PRICES

INSTRUCTIONS = (
    "Read-only synthetic paddy market prices for Sri Lanka (labelled MADE_UP_SYNTHETIC_DATA). "
    "Use get_paddy_prices for weekly mill-gate prices by variety and get_guaranteed_price for the "
    "government guaranteed minimum price."
)


def _norm_variety(variety: str) -> str:
    return variety.strip().lower().replace("-", " ")


def create_server() -> FastMCP:
    mcp = FastMCP(
        name="MarketMCP",
        instructions=INSTRUCTIONS,
        version=__version__,
        mask_error_details=True,
    )

    @mcp.tool
    def get_paddy_prices(variety: str, week: str | None = None) -> dict:
        """Look up synthetic weekly mill-gate paddy prices (LKR/kg) by variety and optional ISO week.

        Args:
            variety: Paddy variety, e.g. 'Bg 352' or 'Bg 300'.
            week: Optional ISO week such as '2026-W46'. Omit to get all 6 weeks for the variety.
        """
        target = _norm_variety(variety)
        rows = [row for row in PADDY_PRICES if _norm_variety(row["variety"]) == target]
        if not rows:
            available = sorted({r["variety"] for r in PADDY_PRICES})
            raise ToolError(f"Unknown paddy variety '{variety}'. Available varieties: {', '.join(available)}.")
        if week is not None:
            matched = [row for row in rows if row["week"].lower() == week.strip().lower()]
            if not matched:
                available_weeks = [r["week"] for r in rows]
                raise ToolError(
                    f"No price data for '{variety}' in week '{week}'. Available weeks: {', '.join(available_weeks)}."
                )
            rows = matched
        latest = rows[-1]
        return {
            "variety": latest["variety"],
            "latest_week": latest["week"],
            "latest_price_lkr_per_kg": latest["mill_gate_lkr_per_kg"],
            "trend": latest["trend"],
            "prices": rows,
            "data_label": DATA_LABEL,
        }

    @mcp.tool
    def get_guaranteed_price(variety: str | None = None) -> dict:
        """Look up the synthetic government guaranteed paddy price (LKR/kg).

        Args:
            variety: Optional paddy variety, e.g. 'Bg 352' or 'Bg 300'. Omit for all varieties.
        """
        if variety is None:
            return {"guaranteed_prices": list(GUARANTEED_PRICES), "data_label": DATA_LABEL}
        target = _norm_variety(variety)
        matched = [row for row in GUARANTEED_PRICES if _norm_variety(row["variety"]) == target]
        if not matched:
            available = sorted({r["variety"] for r in GUARANTEED_PRICES})
            raise ToolError(f"Unknown paddy variety '{variety}'. Available varieties: {', '.join(available)}.")
        return {**matched[0]}

    return mcp
