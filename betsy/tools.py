"""Order tools (G01 task 5): small functions the model can ask to call.

The model never runs a tool itself. It sees each tool's name, description and JSON schema,
answers "call order_quantity with product_id=P-013, stock=2", and our code runs the function
and gives back the result. Calculations live here, in plain Python, never in the model.

Since G02 these functions run inside the MCP server (`betsy/mcp_server.py`), which is the only
place that holds the profiles. Here they are plain functions on one restaurant's profile, so the
logic can be tested without a server; the server adds the description the model sees and picks
the profile of the restaurant that is connected (FR-PRF-05).

The tools return only what an order needs: no people, no autonomy rules (G02 decision 8).
"""

import math

from betsy.profile import Product, Profile


def find_product(profile: Profile, product_id: str) -> Product:
    for p in profile.products:
        if p.id == product_id:
            return p
    raise ValueError(f"Unknown product {product_id!r} for {profile.name}.")


def product_info(profile: Profile, product_id: str) -> dict:
    """Name, unit, supplier, par level and reorder level of one product."""
    p = find_product(profile, product_id)
    return {
        "product_id": p.id,
        "name": p.name,
        "unit": p.unit,
        "supplier": p.supplier,
        "par": p.par,
        "reorder_at": p.reorder_at,
        "price_eur": p.price_eur,
    }


def order_quantity(profile: Profile, product_id: str, stock: float) -> int:
    """Par minus stock, rounded up to a whole unit (pack), never below 0."""
    p = find_product(profile, product_id)
    if p.order_mode != "par":
        raise ValueError(f"{p.id} is ordered by daily forecast, not by par level.")
    # Owner decisions 7 Dec 2026: round up (better one pack too many than a stockout);
    # stock already at or above par means order nothing.
    return max(0, math.ceil(p.par - stock))


def supplier_info(profile: Profile, supplier_id: str) -> dict:
    """Delivery days, cut-off, minimum order and relationship of one supplier."""
    try:
        s = profile.supplier(supplier_id)
    except KeyError:
        raise ValueError(f"Unknown supplier {supplier_id!r} for {profile.name}.") from None
    return {
        "supplier_id": s.id,
        "name": s.name,
        "delivery_days": s.delivery_days,
        "cutoff": f"{s.cutoff.time}, {s.cutoff.days_before} day(s) before delivery",
        "min_order_eur": s.min_order_eur,
        "relationship": s.relationship,
    }
