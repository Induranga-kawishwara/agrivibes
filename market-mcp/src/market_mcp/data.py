"""Paddy market prices: 12 rows (2 varieties x 6 weeks) plus a guaranteed price per variety.

MADE UP. Every number in this file is invented for AgriVibe's Case 1. None of it is a real
Sri Lankan market price. Varieties are the market names prices are quoted under (Nadu, Samba).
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

# 12 rows: 2 varieties (Nadu, Samba) x 6 weeks (2026-W41 .. 2026-W46). Made up.
PADDY_PRICES: tuple[PriceRow, ...] = (
    {"variety": "Nadu", "week": "2026-W41", "mill_gate_lkr_per_kg": 108.0, "trend": "stable", "data_label": DATA_LABEL},
    {"variety": "Nadu", "week": "2026-W42", "mill_gate_lkr_per_kg": 110.0, "trend": "rising", "data_label": DATA_LABEL},
    {"variety": "Nadu", "week": "2026-W43", "mill_gate_lkr_per_kg": 112.5, "trend": "rising", "data_label": DATA_LABEL},
    {"variety": "Nadu", "week": "2026-W44", "mill_gate_lkr_per_kg": 114.0, "trend": "rising", "data_label": DATA_LABEL},
    {"variety": "Nadu", "week": "2026-W45", "mill_gate_lkr_per_kg": 116.0, "trend": "rising", "data_label": DATA_LABEL},
    {"variety": "Nadu", "week": "2026-W46", "mill_gate_lkr_per_kg": 118.5, "trend": "rising", "data_label": DATA_LABEL},
    {"variety": "Samba", "week": "2026-W41", "mill_gate_lkr_per_kg": 104.0, "trend": "stable", "data_label": DATA_LABEL},
    {"variety": "Samba", "week": "2026-W42", "mill_gate_lkr_per_kg": 103.5, "trend": "softening", "data_label": DATA_LABEL},
    {"variety": "Samba", "week": "2026-W43", "mill_gate_lkr_per_kg": 102.0, "trend": "falling", "data_label": DATA_LABEL},
    {"variety": "Samba", "week": "2026-W44", "mill_gate_lkr_per_kg": 101.5, "trend": "falling", "data_label": DATA_LABEL},
    {"variety": "Samba", "week": "2026-W45", "mill_gate_lkr_per_kg": 101.0, "trend": "falling", "data_label": DATA_LABEL},
    {"variety": "Samba", "week": "2026-W46", "mill_gate_lkr_per_kg": 100.5, "trend": "falling", "data_label": DATA_LABEL},
)

GUARANTEED_PRICES: tuple[GuaranteedPriceRow, ...] = (
    {
        "variety": "Nadu",
        "guaranteed_price_lkr_per_kg": 105.0,
        "effective_season": "2026/27 Maha",
        "data_label": DATA_LABEL,
    },
    {
        "variety": "Samba",
        "guaranteed_price_lkr_per_kg": 102.0,
        "effective_season": "2026/27 Maha",
        "data_label": DATA_LABEL,
    },
)
