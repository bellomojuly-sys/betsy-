"""Order agent with the real model (G01 task 6: FR-ORD-01, 02, 04).

Runs only when BETSY_MODEL is set in .env and Ollama is running; otherwise skipped.
Stock values are the expected ones from the scenarios, so this tests the agent, not the parser.
"""

from datetime import datetime
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from betsy.agent import build_agent, flags_by_supplier
from betsy.llm import model_name
from betsy.profile import load_profile
from betsy.stock_rules import below_reorder

ROOT = Path(__file__).resolve().parent.parent

try:
    model_name()
    import ollama

    ollama.list()
    LIVE = True
except Exception:
    LIVE = False

pytestmark = pytest.mark.skipif(not LIVE, reason="no local model: set BETSY_MODEL in .env and start Ollama")

SC13_NOW = datetime(2026, 12, 9, 16, 0)


def propose(restaurant: str, stock: dict, supplier_id: str) -> dict:
    from betsy.llm import chat_model

    profile = load_profile(ROOT / "data" / "profiles" / f"{restaurant}.json")
    flags = flags_by_supplier(below_reorder(profile, stock))[supplier_id]
    result = build_agent(profile, chat_model()).invoke(
        {"supplier_id": supplier_id, "flags": flags, "now": SC13_NOW}, {"configurable": {"thread_id": "live"}}
    )
    print(f"\n{restaurant} {supplier_id}: {result['status']} in {result['steps']} model calls")
    for m in result["messages"]:
        if isinstance(m, AIMessage):
            for c in m.tool_calls:
                print(f"  model -> {c['name']}({c['args']})")
    for e in result.get("errors", []):
        print(f"  error: {e}")
    return result


def test_sc01_zuivel_cream():
    # SC-01: cream stock 2 -> Zuivel, 6 L, reason <= 25 words with stock and par.
    result = propose("bistro-vonk", {"P-013": 2}, "SUP-ZUIVEL")
    assert result["status"] == "ready", result.get("errors")
    assert [(l.product_id, l.quantity) for l in result["proposal"].lines] == [("P-013", 6)]


def test_sc08_zuivel_milk():
    # SC-08: milk stock 10 -> Zuivel, 20 L. Same code, other restaurant.
    result = propose("cafe-kiem", {"C-003": 10}, "SUP-ZUIVEL")
    assert result["status"] == "ready", result.get("errors")
    assert [(l.product_id, l.quantity) for l in result["proposal"].lines] == [("C-003", 20)]
