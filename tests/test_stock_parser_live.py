"""Stock parser with the real model (FR-STK-01, FR-STK-02).

These tests call the local Ollama model, so they run only when BETSY_MODEL is set in .env
and Ollama is running. Otherwise they are skipped.

Expected values come from the mock scenarios in data/scenarios.json (SC-01, SC-03, SC-08).
"""

import json
from pathlib import Path

import pytest

from betsy.llm import model_name
from betsy.profile import load_profile
from betsy.stock_parser import ParsedMessage, build_parser

ROOT = Path(__file__).resolve().parent.parent

try:
    model_name()
    import ollama

    ollama.list()
    LIVE = True
except Exception:
    LIVE = False

pytestmark = pytest.mark.skipif(not LIVE, reason="no local model: set BETSY_MODEL in .env and start Ollama")


def parse(restaurant: str, message_id: str) -> dict:
    from betsy.llm import structured_model

    profile = load_profile(ROOT / "data" / "profiles" / f"{restaurant}.json")
    events = json.loads((ROOT / "data" / "events" / f"{restaurant}-events.json").read_text(encoding="utf-8"))
    text = next(m["text"] for m in events["stock_messages"] if m["id"] == message_id)
    return build_parser(profile, structured_model(ParsedMessage)).invoke({"message": text})


# SC-01: 12 items; onions and milk are "enough"; chicken is counted.
SM_V01_STOCK = {
    "P-001": 1, "P-004": 1, "P-006": 2, "P-007": 4, "P-008": 6, "P-009": 3,
    "P-010": 2, "P-011": 1, "P-013": 2, "P-016": 1,
}
SM_V01_ENOUGH = {"P-002", "P-012"}

# SC-08 (Dutch): milk 10, oat milk 6, beans 5, decaf 1, cups 3, mint out.
SM_K01_STOCK = {"C-003": 10, "C-004": 6, "C-001": 5, "C-002": 1, "C-011": 3, "C-009": 0}


def correct_items(result: dict, stock: dict, enough: set = frozenset()) -> int:
    ok = sum(1 for pid, qty in stock.items() if result["stock"].get(pid) == qty)
    return ok + len(enough & set(result["enough"]))


def test_items_read_correctly():
    # FR-STK-01: >= 90% of items have the correct product, quantity and unit.
    vonk = parse("bistro-vonk", "SM-V01")
    kiem = parse("cafe-kiem", "SM-K01")
    total = len(SM_V01_STOCK) + len(SM_V01_ENOUGH) + len(SM_K01_STOCK)
    correct = correct_items(vonk, SM_V01_STOCK, SM_V01_ENOUGH) + correct_items(kiem, SM_K01_STOCK)
    print(f"\ncorrect items: {correct}/{total}")
    print("SM-V01:", vonk["stock"], vonk["enough"], vonk["questions"])
    print("SM-K01:", kiem["stock"], kiem["enough"], kiem["questions"])
    assert correct / total >= 0.9


def test_green_stuff_gets_a_question():
    # SC-03 / FR-STK-02: "the green stuff" is ambiguous -> a question, no stock for salad or herbs.
    result = parse("bistro-vonk", "SM-V03")
    assert result["questions"]
    assert "P-004" not in result["stock"] and "P-006" not in result["stock"]


def test_missing_amount_gets_a_question():
    # SC-10 / FR-STK-02: "melk bijna op" has no amount -> ask, write no stock.
    result = parse("cafe-kiem", "SM-K03")
    assert result["questions"]
    assert "C-003" not in result["stock"]
