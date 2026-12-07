"""Agent tools (G01 task 5): small functions the model can ask to call.

The model never runs a tool itself. It sees each tool's name, description and JSON schema,
answers "call order_quantity with product_id=P-013, stock=2", and our code runs the function
and gives back the result. Calculations live here, in plain Python, never in the model.

`make_tools(profile)` builds the tools for one restaurant: the same code serves every
profile (FR-PRF-04), and a tool only sees the products and suppliers of its own restaurant.
"""

import math

from langchain_core.tools import BaseTool, tool

from betsy.profile import Product, Profile


def make_tools(profile: Profile) -> list[BaseTool]:
    """The three tools of the single agent, bound to one restaurant profile."""
    products = {p.id: p for p in profile.products}

    def find_product(product_id: str) -> Product:
        if product_id not in products:
            raise ValueError(f"Unknown product {product_id!r} for {profile.name}.")
        return products[product_id]

    @tool(parse_docstring=True)
    def product_info(product_id: str) -> dict:
        """Look up a product of this restaurant: name, unit, supplier, par level and reorder level.

        Args:
            product_id: Product ID from the catalog, for example "P-013".
        """
        p = find_product(product_id)
        return {
            "product_id": p.id,
            "name": p.name,
            "unit": p.unit,
            "supplier": p.supplier,
            "par": p.par,
            "reorder_at": p.reorder_at,
            "price_eur": p.price_eur,
        }

    @tool(parse_docstring=True)
    def order_quantity(product_id: str, stock: float) -> int:
        """How many units to order to bring a product back to its par level.

        Returns par minus stock, rounded up to a whole unit (pack), and never below 0.

        Args:
            product_id: Product ID from the catalog, for example "P-013".
            stock: Amount left now, in the product's unit.
        """
        p = find_product(product_id)
        if p.order_mode != "par":
            raise ValueError(f"{p.id} is ordered by daily forecast, not by par level.")
        # Owner decisions 7 Dec 2026: round up (better one pack too many than a stockout);
        # stock already at or above par means order nothing.
        return max(0, math.ceil(p.par - stock))

    @tool(parse_docstring=True)
    def supplier_info(supplier_id: str) -> dict:
        """Look up a supplier of this restaurant: delivery days, cut-off and minimum order.

        Args:
            supplier_id: Supplier ID from the profile, for example "SUP-ZUIVEL".
        """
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

    return [product_info, order_quantity, supplier_info]
