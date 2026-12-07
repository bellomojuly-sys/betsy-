"""Cut-off reminder (FR-STK-04)."""

from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from betsy.cutoff import WEEKDAYS, cutoff_reminders, next_cutoff
from betsy.profile import load_profile

PROFILES = Path(__file__).resolve().parent.parent / "data" / "profiles"
VONK = load_profile(PROFILES / "bistro-vonk.json")
KIEM = load_profile(PROFILES / "cafe-kiem.json")


def at(iso: str) -> datetime:
    return datetime.fromisoformat(iso)


# --- next_cutoff -------------------------------------------------------------


def test_sc13_wednesday_afternoon_gives_thursday_delivery():
    # SC-13: Wed 9 Dec 2026, 16:00. Zuivel delivers Tue, Thu, Sat; cut-off 18:00 the day before.
    zuivel = VONK.supplier("SUP-ZUIVEL")
    now = datetime.fromisoformat("2026-12-09T16:00")

    delivery, cutoff = next_cutoff(zuivel, now)

    assert delivery == date.fromisoformat("2026-12-10")
    assert cutoff == datetime.fromisoformat("2026-12-09T18:00")


def test_at_the_cutoff_the_next_delivery_is_used():
    # Wed 18:00 sharp: Thursday is closed (owner decision), so Saturday, cut-off Fri 18:00.
    assert next_cutoff(VONK.supplier("SUP-ZUIVEL"), at("2026-12-09T18:00")) == (
        date(2026, 12, 12), at("2026-12-11T18:00"),
    )


def test_sc02_hendriks_same_code_other_supplier():
    # SC-02: Wed 2 Dec 14:00 -> Thursday delivery, cut-off Wed 16:00.
    assert next_cutoff(VONK.supplier("SUP-HENDRIKS"), at("2026-12-02T14:00")) == (
        date(2026, 12, 3), at("2026-12-02T16:00"),
    )


def test_cafe_kiem_zuivel_skips_sunday():
    # Café Kiem: Zuivel delivers Mon-Sat. Sat 19:00 -> Monday, cut-off Sunday 18:00.
    assert next_cutoff(KIEM.supplier("SUP-ZUIVEL"), at("2026-12-12T19:00")) == (
        date(2026, 12, 14), at("2026-12-13T18:00"),
    )


def test_cafe_kiem_brandhuis_three_days_before():
    # Brandhuis delivers Monday, cut-off Friday 12:00. Fri 13:00 is too late -> Monday a week later.
    assert next_cutoff(KIEM.supplier("SUP-BRANDHUIS"), at("2026-12-11T13:00")) == (
        date(2026, 12, 21), at("2026-12-18T12:00"),
    )


ALL_SUPPLIERS = [(p, s) for p in (VONK, KIEM) for s in p.suppliers]
A_WEEK_HOURLY = [at("2026-12-07T00:00") + timedelta(hours=h) for h in range(7 * 24)]


@pytest.mark.parametrize("profile,supplier", ALL_SUPPLIERS, ids=lambda x: getattr(x, "id", ""))
def test_every_supplier_every_hour_of_a_week(profile, supplier):
    # Same code for every supplier of both restaurants (FR-PRF-04): the answer is always a real
    # delivery day, its cut-off has not passed, and no earlier delivery could still be ordered.
    for now in A_WEEK_HOURLY:
        delivery, cutoff = next_cutoff(supplier, now)
        assert WEEKDAYS[delivery.weekday()] in supplier.delivery_days
        assert cutoff.date() == delivery - timedelta(days=supplier.cutoff.days_before)
        assert cutoff.strftime("%H:%M") == supplier.cutoff.time
        assert now < cutoff
        # One delivery earlier would have a cut-off that is already past.
        earlier = [
            delivery - timedelta(days=d)
            for d in range(1, 8)
            if WEEKDAYS[(delivery - timedelta(days=d)).weekday()] in supplier.delivery_days
        ]
        if earlier:
            earlier_cutoff = datetime.combine(
                earlier[0] - timedelta(days=supplier.cutoff.days_before), cutoff.time()
            )
            assert earlier_cutoff <= now


# --- cutoff_reminders ----------------------------------------------------------

LOW_CREAM = {"P-013": 2}  # SM-V04: cream 2 L, reorder level 4


def test_sc13_reminds_mark_for_zuivel_with_the_dairy_stock():
    (reminder,) = cutoff_reminders(VONK, LOW_CREAM, at("2026-12-09T16:00"))
    assert reminder.supplier == "SUP-ZUIVEL"
    assert (reminder.delivery, reminder.cutoff) == (date(2026, 12, 10), at("2026-12-09T18:00"))
    assert [p.product_id for p in reminder.products] == ["P-013"]


def test_less_than_two_hours_left_still_reminds():
    # Owner decision 7 Dec: better late than never, until the cut-off.
    (reminder,) = cutoff_reminders(VONK, LOW_CREAM, at("2026-12-09T17:30"))
    assert reminder.cutoff == at("2026-12-09T18:00")


def test_never_a_reminder_for_a_cutoff_that_has_passed():
    for now in A_WEEK_HOURLY:
        for reminder in cutoff_reminders(VONK, LOW_CREAM, now):
            assert reminder.cutoff > now


def test_no_reminder_when_already_ordered():
    assert cutoff_reminders(VONK, LOW_CREAM, at("2026-12-09T16:00"), ordered=frozenset({"SUP-ZUIVEL"})) == []


def test_no_reminder_when_nothing_is_low():
    assert cutoff_reminders(VONK, {"P-013": 6}, at("2026-12-09T16:00")) == []


def test_cafe_kiem_one_reminder_per_supplier_with_a_low_product():
    # SC-08 stock (SM-K01): milk, oat milk, decaf, cups and mint are low; beans are not.
    stock = {"C-003": 10, "C-004": 6, "C-001": 5, "C-002": 1, "C-011": 3, "C-009": 0}
    reminders = cutoff_reminders(KIEM, stock, at("2026-12-09T10:00"))
    expected = {p.supplier for p in KIEM.products if p.id in {"C-003", "C-004", "C-002", "C-011", "C-009"}}
    assert {r.supplier for r in reminders} == expected
    assert [r.cutoff for r in reminders] == sorted(r.cutoff for r in reminders)
