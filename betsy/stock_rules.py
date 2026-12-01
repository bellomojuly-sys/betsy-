"""Stock rules: plain Python, no model (FR-STK-03).

Compares the stock read from a message with the thresholds in the restaurant profile.
"""

from pydantic import BaseModel

from betsy.profile import Profile


class LowStockFlag(BaseModel):
    """A product at or below its reorder level: Betsy will propose an order for it."""

    product_id: str
    name: str
    supplier: str
    stock: float
    reorder_at: int
    par: int


def below_reorder(profile: Profile, stock: dict[str, float]) -> list[LowStockFlag]:
    """Flag every counted product whose stock is at or below `reorder_at`.

    Only products with a number in the message are checked: a product that was not counted,
    or reported as "enough", is never flagged (0 false flags). Products ordered by daily
    forecast have no reorder level and are handled elsewhere.
    """
    flags = []
    for product in profile.products:
        if product.order_mode != "par" or product.id not in stock:
            continue
        if stock[product.id] <= product.reorder_at:
            flags.append(
                LowStockFlag(
                    product_id=product.id,
                    name=product.name,
                    supplier=product.supplier,
                    stock=stock[product.id],
                    reorder_at=product.reorder_at,
                    par=product.par,
                )
            )
    return flags
