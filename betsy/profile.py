"""The restaurant profile: configuration as data.

Every restaurant is described by one JSON file in data/profiles/. The agent code never
mentions a restaurant by name; it only reads a Profile (FR-PRF-04).

pydantic checks the JSON when it is loaded. If a field is missing or has the wrong type,
loading fails with a message that names the field (FR-PRF-01).
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, model_validator

Weekday = Literal["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
Mode = Literal["alone", "approval", "never"]


class Cutoff(BaseModel):
    """Last moment to order: `days_before` the delivery day, at `time` (HH:MM)."""

    days_before: int
    time: str


class Supplier(BaseModel):
    id: str
    name: str
    category: str
    channel: str
    delivery_days: list[Weekday]
    cutoff: Cutoff
    min_order_eur: float
    relationship: Literal["preferred", "contracted", "standard"]
    agreement_doc: str
    note: str = ""

    @model_validator(mode="after")
    def has_order_day(self) -> "Supplier":
        # FR-PRF-02: every supplier has at least one order (delivery) day.
        if not self.delivery_days:
            raise ValueError(f"supplier {self.id} has no delivery_days")
        return self


class Product(BaseModel):
    """A product the restaurant buys, with exactly one supplier (FR-PRF-03).

    Two ways of ordering:
    - "par": order when stock is at or below `reorder_at`, back up to `par`.
    - "daily_forecast": order every day the amount in `daily_need` for that weekday.
    """

    id: str
    name: str
    unit: str
    supplier: str
    price_eur: float
    order_mode: Literal["par", "daily_forecast"] = "par"
    par: int | None = None
    reorder_at: int | None = None
    daily_need: dict[Weekday, int] | None = None

    @model_validator(mode="after")
    def fields_match_order_mode(self) -> "Product":
        if self.order_mode == "par":
            missing = [f for f in ("par", "reorder_at") if getattr(self, f) is None]
        else:
            missing = ["daily_need"] if self.daily_need is None else []
        if missing:
            raise ValueError(f"product {self.id} is missing {', '.join(missing)}")
        return self


class Person(BaseModel):
    id: str
    name: str
    role: str
    can_approve: bool
    channel: str


class Autonomy(BaseModel):
    """What Betsy may do alone, only with approval, or never (NFR-CTL-01)."""

    suggest_order: Mode
    send_order: Mode
    check_delivery: Mode
    check_invoice: Mode
    dispute_invoice: Mode
    compare_prices: Mode
    switch_supplier: Mode


class AlternativeOffer(BaseModel):
    """A cheaper offer from another supplier. Information only, never a switch (FR-ORD-04)."""

    product: str
    supplier: str
    price_eur: float
    source_doc: str


class Profile(BaseModel):
    id: str
    name: str
    type: str
    language: str
    people: list[Person]
    autonomy: Autonomy
    suppliers: list[Supplier]
    products: list[Product]
    alternative_offers: list[AlternativeOffer] = []

    @model_validator(mode="after")
    def products_point_to_known_suppliers(self) -> "Profile":
        known = {s.id for s in self.suppliers}
        for p in self.products:
            if p.supplier not in known:
                raise ValueError(f"product {p.id} has unknown supplier {p.supplier}")
        return self

    def supplier(self, supplier_id: str) -> Supplier:
        for s in self.suppliers:
            if s.id == supplier_id:
                return s
        raise KeyError(supplier_id)


def load_profile(path: str | Path) -> Profile:
    """Read a profile JSON file and validate it."""
    return Profile.model_validate_json(Path(path).read_text(encoding="utf-8"))
