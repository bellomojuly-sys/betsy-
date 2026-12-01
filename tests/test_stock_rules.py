"""Below-reorder flags (FR-STK-03): 100% of low products flagged, 0 false flags.

Stock values are the ones expected from the mock messages in data/scenarios.json:
SC-01 (SM-V01, Bistro Vonk) and SC-08 (SM-K01, Café Kiem).
"""

from pathlib import Path

from betsy.profile import load_profile
from betsy.stock_rules import below_reorder

PROFILES = Path(__file__).resolve().parent.parent / "data" / "profiles"
VONK = load_profile(PROFILES / "bistro-vonk.json")
KIEM = load_profile(PROFILES / "cafe-kiem.json")

# SM-V01 read correctly (onions and milk are "enough", so not in stock).
SM_V01_STOCK = {
    "P-001": 1, "P-004": 1, "P-006": 2, "P-007": 4, "P-008": 6, "P-009": 3,
    "P-010": 2, "P-011": 1, "P-013": 2, "P-016": 1,
}
# SC-01 proposes orders for exactly these products; chicken (6 > 5) needs nothing.
SC01_FLAGGED = {"P-001", "P-004", "P-006", "P-007", "P-009", "P-010", "P-011", "P-013", "P-016"}

# SM-K01 read correctly.
SM_K01_STOCK = {"C-003": 10, "C-004": 6, "C-001": 5, "C-002": 1, "C-011": 3, "C-009": 0}
# SC-08: milk, oat milk, decaf, cups, mint; beans (5 > 4) need nothing.
SC08_FLAGGED = {"C-003", "C-004", "C-002", "C-011", "C-009"}


def ids(flags):
    return {f.product_id for f in flags}


def test_sm_v01_flags_exactly_the_sc01_products():
    assert ids(below_reorder(VONK, SM_V01_STOCK)) == SC01_FLAGGED


def test_sm_k01_flags_exactly_the_sc08_products():
    assert ids(below_reorder(KIEM, SM_K01_STOCK)) == SC08_FLAGGED


def test_exactly_at_reorder_level_is_flagged():
    # Salad mix: stock 1, reorder_at 1 -> flagged ("at or below").
    assert ids(below_reorder(VONK, {"P-004": 1})) == {"P-004"}


def test_above_reorder_level_is_not_flagged():
    # Chicken thighs: stock 6, reorder_at 5.
    assert below_reorder(VONK, {"P-008": 6}) == []


def test_products_not_counted_are_never_flagged():
    # Nothing counted -> no flags, even though Betsy knows nothing about these products.
    assert below_reorder(VONK, {}) == []


def test_daily_forecast_products_are_not_flagged():
    # Croissants are ordered every day from daily_need, not from a reorder level.
    assert below_reorder(KIEM, {"C-005": 0}) == []


def test_flag_carries_what_the_order_needs():
    (flag,) = below_reorder(VONK, {"P-001": 1})
    assert (flag.name, flag.supplier, flag.stock, flag.reorder_at, flag.par) == (
        "Tomatoes", "SUP-VANBEEK", 1, 2, 4,
    )
