"""Cut-off reminder (FR-STK-04): plain Python, no model.

Finds a supplier's next delivery whose cut-off has not passed yet, and reminds the owner to
order from every supplier that has a product at or below its reorder level.
"""

from datetime import date, datetime, time, timedelta

from pydantic import BaseModel

from betsy.profile import Profile, Supplier
from betsy.stock_rules import LowStockFlag, below_reorder

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def next_cutoff(supplier: Supplier, now: datetime) -> tuple[date, datetime]:
    """Return (delivery day, cut-off moment) of the next delivery that can still be ordered."""
    cutoff_time = time.fromisoformat(supplier.cutoff.time)

    # Look at today and the next days, one at a time.
    for offset in range(8 + supplier.cutoff.days_before):
        day = now.date() + timedelta(days=offset)

        # 1. Does the supplier deliver on this day?
        if WEEKDAYS[day.weekday()] not in supplier.delivery_days:
            continue

        # 2. Its cut-off: `days_before` days earlier, at the cut-off time.
        cutoff_day = day - timedelta(days=supplier.cutoff.days_before)
        cutoff = datetime.combine(cutoff_day, cutoff_time)

        # 3. Not passed yet? Then this is the answer (at 18:00 sharp it is closed).
        if now < cutoff:
            return day, cutoff

    raise ValueError(f"{supplier.id} has no delivery day")


class Reminder(BaseModel):
    """Order from this supplier before the cut-off: these products are low."""

    supplier: str
    supplier_name: str
    delivery: date
    cutoff: datetime
    products: list[LowStockFlag]


def cutoff_reminders(
    profile: Profile, stock: dict[str, float], now: datetime, ordered: frozenset[str] = frozenset()
) -> list[Reminder]:
    """One reminder per supplier with a low product and no order yet for its next delivery.

    `ordered` holds the IDs of suppliers already ordered from for that delivery.
    Owner decision (7 Dec 2026): Betsy also reminds when less than 2 hours are left, until the
    cut-off; never after it, because `next_cutoff` only returns cut-offs that have not passed.
    """
    by_supplier: dict[str, list[LowStockFlag]] = {}
    for flag in below_reorder(profile, stock):
        by_supplier.setdefault(flag.supplier, []).append(flag)

    reminders = []
    for supplier_id, flags in by_supplier.items():
        if supplier_id in ordered:
            continue
        supplier = profile.supplier(supplier_id)
        delivery, cutoff = next_cutoff(supplier, now)
        reminders.append(
            Reminder(
                supplier=supplier.id,
                supplier_name=supplier.name,
                delivery=delivery,
                cutoff=cutoff,
                products=flags,
            )
        )
    return sorted(reminders, key=lambda r: r.cutoff)
