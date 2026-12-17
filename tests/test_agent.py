"""Order agent loop (G01 task 6), tested with a scripted fake model (no Ollama needed).

Since G02 the agent gets its profile and tools from the MCP server (FR-PRF-05).
"""

from datetime import date, datetime
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from betsy.agent import MAX_STEPS, build_agent, describe_task, flags_by_supplier
from betsy.profile import load_profile
from betsy.stock_rules import below_reorder
from mcp_helpers import restaurant, run_async

PROFILES = Path(__file__).resolve().parent.parent / "data" / "profiles"
VONK = load_profile(PROFILES / "bistro-vonk.json")
KIEM = load_profile(PROFILES / "cafe-kiem.json")

SC13_NOW = datetime(2026, 12, 9, 16, 0)  # Wed 16:00 -> Zuivel delivers Thursday 10 Dec


class ScriptedModel:
    """Plays a fixed list of answers, one per model call, and records what it was sent."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []
        self.tool_names = []

    def bind_tools(self, tools):
        self.tool_names = [t.name for t in tools]
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        return self.answers.pop(0) if self.answers else self.answers_when_empty()

    def answers_when_empty(self):
        return call("product_info", product_id="P-013")  # a model that never stops


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}])


def propose(supplier_id, *lines, note=None):
    rows = [{"product_id": p, "quantity": q, "reason": r} for p, q, r in lines]
    return call("propose_order", supplier_id=supplier_id, lines=rows, note=note)


CREAM_REASON = "Stock 2 L is below the reorder level 4; ordering 6 brings it back to par 8."


def run(profile, stock, supplier_id, answers, now=SC13_NOW):
    flags = flags_by_supplier(below_reorder(profile, stock))[supplier_id]
    model = ScriptedModel(answers)
    served = restaurant(profile.id)
    graph = build_agent(served.profile, served.tools, model)
    result = run_async(graph.ainvoke(
        {"supplier_id": supplier_id, "flags": flags, "now": now}, {"configurable": {"thread_id": "test"}}
    ))
    return result, model


def test_sc01_zuivel_cream_happy_path():
    # SC-01: cream stock 2 -> Zuivel, 6 L, with a reason; delivery from the cut-off rule.
    result, model = run(VONK, {"P-013": 2}, "SUP-ZUIVEL", [
        call("order_quantity", product_id="P-013", stock=2),
        call("supplier_info", supplier_id="SUP-ZUIVEL"),
        propose("SUP-ZUIVEL", ("P-013", 6, CREAM_REASON)),
    ])
    assert result["status"] == "ready", result.get("errors")
    assert [(l.product_id, l.quantity) for l in result["proposal"].lines] == [("P-013", 6)]
    assert (result["delivery"], result["cutoff"]) == (date(2026, 12, 10), datetime(2026, 12, 9, 18, 0))
    assert result["steps"] == 3


def test_tool_results_go_back_to_the_model():
    # The loop: after a tool call, the next model call sees the tool's answer.
    _, model = run(VONK, {"P-013": 2}, "SUP-ZUIVEL", [
        call("order_quantity", product_id="P-013", stock=2),
        propose("SUP-ZUIVEL", ("P-013", 6, CREAM_REASON)),
    ])
    second_call = model.calls[1]
    tool_answers = [m for m in second_call if isinstance(m, ToolMessage)]
    assert [m.text for m in tool_answers] == ["6"]  # MCP returns content blocks; .text joins them


def test_cafe_kiem_milk_same_code():
    # SC-08: milk stock 10 -> Zuivel 20 L, same agent, other restaurant.
    reason = "Stock 10 L is below the reorder level 12; ordering 20 brings it back to par 30."
    result, _ = run(KIEM, {"C-003": 10}, "SUP-ZUIVEL", [
        call("order_quantity", product_id="C-003", stock=10),
        propose("SUP-ZUIVEL", ("C-003", 20, reason)),
    ])
    assert result["status"] == "ready", result.get("errors")
    assert result["delivery"] == date(2026, 12, 10)  # Kiem: Zuivel Mon-Sat, cut-off Wed 18:00


def test_the_model_sees_the_tools_and_no_quantity_in_the_task():
    _, model = run(VONK, {"P-013": 2}, "SUP-ZUIVEL", [propose("SUP-ZUIVEL", ("P-013", 6, CREAM_REASON))])
    assert model.tool_names == ["product_info", "order_quantity", "supplier_info", "propose_order"]
    task = describe_task("SUP-ZUIVEL", below_reorder(VONK, {"P-013": 2}))
    assert "stock 2, reorder level 4, par 8" in task
    assert "6" not in task  # the quantity must come from order_quantity


# --- check: errors of the model never reach the owner ------------------------------


def test_wrong_quantity_is_rejected():
    result, _ = run(VONK, {"P-013": 2}, "SUP-ZUIVEL", [
        propose("SUP-ZUIVEL", ("P-013", 5, CREAM_REASON)),
    ])
    assert result["status"] == "rejected"
    assert "P-013: quantity 5, order_quantity gives 6." in result["errors"]


def test_changed_supplier_is_rejected():
    # FR-ORD-04: never replace the preferred supplier.
    result, _ = run(VONK, {"P-013": 2}, "SUP-ZUIVEL", [
        propose("SUP-DELTA", ("P-013", 6, CREAM_REASON)),
    ])
    assert result["status"] == "rejected"
    assert "Supplier changed from SUP-ZUIVEL to SUP-DELTA." in result["errors"]


def test_missing_and_extra_lines_are_rejected():
    result, _ = run(VONK, {"P-013": 2}, "SUP-ZUIVEL", [
        propose("SUP-ZUIVEL", ("P-012", 6, "Stock 2, par 8: milk is low and must be ordered now.")),
    ])
    assert "No line for low product P-013." in result["errors"]
    assert "P-012 is not a low product of SUP-ZUIVEL." in result["errors"]


def test_reason_must_be_short_and_name_stock_and_par():
    long_reason = " ".join(["word"] * 26) + " stock 2 par 8"
    result, _ = run(VONK, {"P-013": 2}, "SUP-ZUIVEL", [
        propose("SUP-ZUIVEL", ("P-013", 6, long_reason)),
    ])
    assert "P-013: reason has 30 words (max 25)." in result["errors"]

    result, _ = run(VONK, {"P-013": 2}, "SUP-ZUIVEL", [
        propose("SUP-ZUIVEL", ("P-013", 6, "Cream is running low.")),
    ])
    assert "P-013: reason does not name the stock value 2." in result["errors"]
    assert "P-013: reason does not name the par value 8." in result["errors"]


def test_proposal_in_the_wrong_shape_is_rejected():
    result, _ = run(VONK, {"P-013": 2}, "SUP-ZUIVEL", [call("propose_order", supplier_id="SUP-ZUIVEL")])
    assert result["status"] == "rejected"


# --- how the loop stops -----------------------------------------------------------


def test_step_limit_stops_a_model_that_never_proposes():
    result, model = run(VONK, {"P-013": 2}, "SUP-ZUIVEL", [])  # keeps calling product_info
    assert result["status"] == "failed"
    assert len(model.calls) == MAX_STEPS
    assert "proposal" not in result


def test_text_answer_gets_a_reminder():
    result, model = run(VONK, {"P-013": 2}, "SUP-ZUIVEL", [
        AIMessage(content="You should order 6 litres of cream."),
        propose("SUP-ZUIVEL", ("P-013", 6, CREAM_REASON)),
    ])
    assert result["status"] == "ready"
    assert "Do not answer in text" in model.calls[1][-1].content


def test_tool_error_goes_back_to_the_model_and_the_loop_continues():
    result, model = run(VONK, {"P-013": 2}, "SUP-ZUIVEL", [
        call("product_info", product_id="cream"),  # not an ID
        propose("SUP-ZUIVEL", ("P-013", 6, CREAM_REASON)),
    ])
    assert result["status"] == "ready"
    error = [m for m in model.calls[1] if isinstance(m, ToolMessage)][0]
    assert error.status == "error"
    assert "Unknown product" in error.text


def test_one_proposal_per_supplier():
    # SC-08 stock: the low products are grouped by supplier, one agent run each.
    stock = {"C-003": 10, "C-004": 6, "C-001": 5, "C-002": 1, "C-011": 3, "C-009": 0}
    groups = flags_by_supplier(below_reorder(KIEM, stock))
    assert {s: sorted(f.product_id for f in fl) for s, fl in groups.items()} == {
        "SUP-ZUIVEL": ["C-003"],
        "SUP-DELTA": ["C-004", "C-009", "C-011"],
        "SUP-BRANDHUIS": ["C-002"],
    }
