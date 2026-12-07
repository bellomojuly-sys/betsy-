"""Agent tools (G01 task 5): every tool has a test."""

from pathlib import Path

import pytest

from betsy.profile import load_profile
from betsy.tools import make_tools

PROFILES = Path(__file__).resolve().parent.parent / "data" / "profiles"
VONK = load_profile(PROFILES / "bistro-vonk.json")
KIEM = load_profile(PROFILES / "cafe-kiem.json")


def tool(profile, name):
    """Pick one tool by name from the tools of this restaurant."""
    return next(t for t in make_tools(profile) if t.name == name)


# --- order_quantity ------------------------------------------------------------


def test_order_quantity_brings_cream_to_par():
    # SC-01: cream par 8, stock 2 -> order 6 litres from Zuivel.
    result = tool(VONK, "order_quantity").invoke({"product_id": "P-013", "stock": 2})
    assert result == 6


def test_order_quantity_cafe_kiem_milk():
    # SC-08: milk par 30, stock 10 -> 20 litres. Same tool, other restaurant.
    result = tool(KIEM, "order_quantity").invoke({"product_id": "C-003", "stock": 10})
    assert result == 20


def test_order_quantity_rounds_up_to_a_whole_pack():
    # Rib-eye par 12, stock 4.5 -> 7.5 -> 8 (owner decision: round up).
    result = tool(VONK, "order_quantity").invoke({"product_id": "P-007", "stock": 4.5})
    assert result == 8


def test_order_quantity_is_never_negative():
    # Cream par 8, stock 9 -> 0 (owner decision).
    result = tool(VONK, "order_quantity").invoke({"product_id": "P-013", "stock": 9})
    assert result == 0


@pytest.mark.parametrize(
    "profile,product_id,stock,expected",
    [
        # Every order line of SC-01 (Bistro Vonk) and SC-08 (Café Kiem).
        (VONK, "P-001", 1, 3), (VONK, "P-004", 1, 2), (VONK, "P-006", 2, 4),
        (VONK, "P-007", 4, 8), (VONK, "P-009", 3, 5), (VONK, "P-010", 2, 4),
        (VONK, "P-011", 1, 4), (VONK, "P-013", 2, 6), (VONK, "P-016", 1, 2),
        (KIEM, "C-003", 10, 20), (KIEM, "C-004", 6, 12), (KIEM, "C-002", 1, 1),
        (KIEM, "C-011", 3, 7), (KIEM, "C-009", 0, 6),
    ],
)
def test_order_quantity_matches_every_scenario_line(profile, product_id, stock, expected):
    assert tool(profile, "order_quantity").invoke({"product_id": product_id, "stock": stock}) == expected


def test_daily_forecast_product_has_no_order_quantity():
    # Croissants are ordered from the daily forecast, not from a par level.
    with pytest.raises(ValueError, match="daily forecast"):
        tool(KIEM, "order_quantity").invoke({"product_id": "C-005", "stock": 0})


# --- product_info ----------------------------------------------------------------


def test_product_info_cream():
    info = tool(VONK, "product_info").invoke({"product_id": "P-013"})
    assert (info["name"], info["unit"], info["supplier"], info["par"], info["reorder_at"]) == (
        "Cream 35%", "litre", "SUP-ZUIVEL", 8, 4,
    )


def test_a_tool_only_sees_its_own_restaurant():
    # Café Kiem's milk is not a Bistro Vonk product.
    with pytest.raises(ValueError, match="Unknown product"):
        tool(VONK, "product_info").invoke({"product_id": "C-003"})


# --- supplier_info ---------------------------------------------------------------


def test_supplier_info_zuivel_differs_per_restaurant():
    vonk = tool(VONK, "supplier_info").invoke({"supplier_id": "SUP-ZUIVEL"})
    kiem = tool(KIEM, "supplier_info").invoke({"supplier_id": "SUP-ZUIVEL"})
    assert vonk["delivery_days"] == ["Tue", "Thu", "Sat"]
    assert kiem["delivery_days"] == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    assert (vonk["min_order_eur"], kiem["min_order_eur"]) == (50, 30)
    assert vonk["cutoff"] == "18:00, 1 day(s) before delivery"


def test_unknown_supplier():
    with pytest.raises(ValueError, match="Unknown supplier"):
        tool(KIEM, "supplier_info").invoke({"supplier_id": "SUP-HENDRIKS"})


# --- what the model sees: name, description, JSON schema --------------------------


def test_every_tool_has_a_description_and_a_json_schema():
    schemas = {t.name: t.tool_call_schema.model_json_schema() for t in make_tools(VONK)}
    assert set(schemas) == {"product_info", "order_quantity", "supplier_info"}
    for t in make_tools(VONK):
        assert t.description
    assert schemas["order_quantity"]["required"] == ["product_id", "stock"]
    assert schemas["order_quantity"]["properties"]["stock"]["type"] == "number"
    # Every parameter is explained to the model, not only named.
    for schema in schemas.values():
        for name, prop in schema["properties"].items():
            assert prop.get("description"), f"{schema['title']}.{name} has no description"
