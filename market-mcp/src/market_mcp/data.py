"""Synthetic paddy market price dataset (12 rows: 2 varieties x 6 weeks) + guaranteed prices.

NOTE: All prices and figures in this file are made up (synthetic) for demonstration and evaluation.
"""

from typing import TypedDict


class PriceRow(TypedDict):
    variety: str
    week: str
    mill_gate_lkr_per_kg: float
    trend: str
    data_label: str


class GuaranteedPriceRow(TypedDict):
    variety: str
    guaranteed_price_lkr_per_kg: float
    effective_season: str
    data_label: str


DATA_LABEL = "MADE_UP_SYNTHETIC_DATA"

# 12 rows: 2 varieties (Bg 352, Bg 300) x 6 weeks (2026-W41 .. 2026-W46)
PADDY_PRICES: tuple[PriceRow, ...] = (
    {"variety": "Bg 352", "week": "2026-W41", "mill_gate_lkr_per_kg": 108.0, "trend": "stable", "data_label": DATA_LABEL},
    {"variety": "Bg 352", "week": "2026-W42", "mill_gate_lkr_per_kg": 110.0, "trend": "rising", "data_label": DATA_LABEL},
    {"variety": "Bg 352", "week": "2026-W43", "mill_gate_lkr_per_kg": 112.5, "trend": "rising", "data_label": DATA_LABEL},
    {"variety": "Bg 352", "week": "2026-W44", "mill_gate_lkr_per_kg": 114.0, "trend": "rising", "data_label": DATA_LABEL},
    {"variety": "Bg 352", "week": "2026-W45", "mill_gate_lkr_per_kg": 116.0, "trend": "rising", "data_label": DATA_LABEL},
    {"variety": "Bg 352", "week": "2026-W46", "mill_gate_lkr_per_kg": 118.5, "trend": "rising", "data_label": DATA_LABEL},
    {"variety": "Bg 300", "week": "2026-W41", "mill_gate_lkr_per_kg": 104.0, "trend": "stable", "data_label": DATA_LABEL},
    {"variety": "Bg 300", "week": "2026-W42", "mill_gate_lkr_per_kg": 103.5, "trend": "softening", "data_label": DATA_LABEL},
    {"variety": "Bg 300", "week": "2026-W43", "mill_gate_lkr_per_kg": 102.0, "trend": "falling", "data_label": DATA_LABEL},
    {"variety": "Bg 300", "week": "2026-W44", "mill_gate_lkr_per_kg": 101.5, "trend": "falling", "data_label": DATA_LABEL},
    {"variety": "Bg 300", "week": "2026-W45", "mill_gate_lkr_per_kg": 101.0, "trend": "falling", "data_label": DATA_LABEL},
    {"variety": "Bg 300", "week": "2026-W46", "mill_gate_lkr_per_kg": 100.5, "trend": "falling", "data_label": DATA_LABEL},
)

GUARANTEED_PRICES: tuple[GuaranteedPriceRow, ...] = (
    {
        "variety": "Bg 352",
        "guaranteed_price_lkr_per_kg": 105.0,
        "effective_season": "2026/27 Maha",
        "data_label": DATA_LABEL,
    },
    {
        "variety": "Bg 300",
        "guaranteed_price_lkr_per_kg": 102.0,
        "effective_season": "2026/27 Maha",
        "data_label": DATA_LABEL,
    },
)
