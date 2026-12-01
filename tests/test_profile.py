"""Tests for the restaurant profile (FR-PRF-01, 02, 03)."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from betsy.profile import Profile, load_profile

PROFILES = Path(__file__).resolve().parent.parent / "data" / "profiles"
ALL_PROFILES = sorted(PROFILES.glob("*.json"))


def raw(name: str) -> dict:
    return json.loads((PROFILES / name).read_text(encoding="utf-8"))


def test_there_are_two_profiles():
    assert [p.name for p in ALL_PROFILES] == ["bistro-vonk.json", "cafe-kiem.json"]


@pytest.mark.parametrize("path", ALL_PROFILES, ids=lambda p: p.stem)
def test_profile_loads(path):
    # FR-PRF-01: both profiles load with every product complete.
    profile = load_profile(path)
    assert profile.products
    assert profile.suppliers


@pytest.mark.parametrize("path", ALL_PROFILES, ids=lambda p: p.stem)
def test_every_supplier_has_order_day_and_cutoff(path):
    # FR-PRF-02
    for s in load_profile(path).suppliers:
        assert len(s.delivery_days) >= 1
        assert s.cutoff.time


@pytest.mark.parametrize("path", ALL_PROFILES, ids=lambda p: p.stem)
def test_every_product_has_exactly_one_known_supplier(path):
    # FR-PRF-03: `supplier` is a single id, and it must exist in the profile.
    profile = load_profile(path)
    known = {s.id for s in profile.suppliers}
    for p in profile.products:
        assert isinstance(p.supplier, str)
        assert p.supplier in known


@pytest.mark.parametrize(
    ("file", "supplier_id", "days_before", "time"),
    [
        ("bistro-vonk.json", "SUP-HENDRIKS", 1, "16:00"),
        ("bistro-vonk.json", "SUP-BRABANT", 2, "17:00"),
        ("cafe-kiem.json", "SUP-BRANDHUIS", 3, "12:00"),
    ],
)
def test_reads_correct_cutoff(file, supplier_id, days_before, time):
    # FR-PRF-02: a test reads the correct cut-off for 3 suppliers.
    cutoff = load_profile(PROFILES / file).supplier(supplier_id).cutoff
    assert (cutoff.days_before, cutoff.time) == (days_before, time)


def test_missing_field_names_the_field():
    # FR-PRF-01: a missing field fails validation with a message naming the field.
    data = raw("bistro-vonk.json")
    del data["products"][0]["unit"]
    with pytest.raises(ValidationError) as err:
        Profile.model_validate(data)
    assert "unit" in str(err.value)


def test_par_product_without_par_fails():
    data = raw("bistro-vonk.json")
    del data["products"][0]["par"]
    with pytest.raises(ValidationError, match="missing par"):
        Profile.model_validate(data)


def test_unknown_supplier_fails():
    data = raw("bistro-vonk.json")
    data["products"][0]["supplier"] = "SUP-NOBODY"
    with pytest.raises(ValidationError, match="unknown supplier"):
        Profile.model_validate(data)
