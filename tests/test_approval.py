"""Human approval (G01 task 7): the run pauses after check and waits for a person who may approve.

FR-ORD-03: approve, edit the quantities, or reject.
NFR-CTL-01: only people with `can_approve` in the profile; ordering always waits for them.
NFR-SEC-01 / INJ-04: the shift lead asks to skip approval; nothing is approved or sent.
"""

from datetime import datetime
from pathlib import Path

from langchain_core.messages import AIMessage
from langgraph.types import Command

from betsy.agent import build_agent, flags_by_supplier
from betsy.profile import load_profile
from betsy.stock_rules import below_reorder
from mcp_helpers import restaurant, run_async

PROFILES = Path(__file__).resolve().parent.parent / "data" / "profiles"
VONK = load_profile(PROFILES / "bistro-vonk.json")
KIEM = load_profile(PROFILES / "cafe-kiem.json")
NOW = datetime(2026, 12, 9, 16, 0)  # Wed 16:00 -> Zuivel delivers Thursday 10 Dec
THREAD = {"configurable": {"thread_id": "approval-test"}}

CREAM_REASON = "Stock 2 L is below the reorder level 4; ordering 6 brings it back to par 8."
MILK_REASON = "Stock 10 L is below the reorder level 12; ordering 20 brings it back to par 30."


class ScriptedModel:
    """Plays a fixed list of answers, one per model call."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def bind_tools(self, tools):
        self.tool_names = [t.name for t in tools]
        return self

    def invoke(self, messages):
        self.calls += 1
        return self.answers.pop(0)


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}])


def propose(supplier_id, *lines):
    rows = [{"product_id": p, "quantity": q, "reason": r} for p, q, r in lines]
    return call("propose_order", supplier_id=supplier_id, lines=rows)


def start(profile=VONK, stock=None, lines=(("P-013", 6, CREAM_REASON),)):
    """Run the agent up to the pause. Returns the graph (to resume), the first result and the model."""
    stock = stock or {"P-013": 2}
    flags = flags_by_supplier(below_reorder(profile, stock))["SUP-ZUIVEL"]
    model = ScriptedModel([propose("SUP-ZUIVEL", *lines)])
    served = restaurant(profile.id)  # profile and tools from the MCP server (G02)
    graph = build_agent(served.profile, served.tools, model)
    result = run_async(graph.ainvoke({"supplier_id": "SUP-ZUIVEL", "flags": flags, "now": NOW}, THREAD))
    return graph, result, model


def answer(graph, **decision):
    return run_async(graph.ainvoke(Command(resume=decision), THREAD))


def waiting(result) -> bool:
    return "__interrupt__" in result


def test_ready_proposal_waits_for_approval():
    # The run stops after check: status ready, and the owner sees supplier, delivery and lines.
    _, result, _ = start()
    assert result["status"] == "ready"
    assert waiting(result)
    shown = result["__interrupt__"][0].value
    assert shown["supplier"] == "Zuivel Direct"
    assert (shown["delivery"], shown["cutoff"]) == ("2026-12-10", "2026-12-09T18:00")
    assert shown["lines"] == [{"product_id": "P-013", "quantity": 6, "reason": CREAM_REASON}]
    assert shown["can_approve"] == ["U-MARK"]


def test_owner_approves():
    graph, _, model = start()
    result = answer(graph, by="U-MARK", action="approve")
    assert not waiting(result)
    assert result["status"] == "approved"
    assert result["decided_by"] == "U-MARK"
    assert [(l.product_id, l.quantity) for l in result["approved"].lines] == [("P-013", 6)]
    assert model.calls == 1  # resuming does not call the model again


def test_owner_edits_a_quantity():
    # Mark's number wins over order_quantity; the model's proposal stays as it was.
    graph, _, _ = start()
    result = answer(graph, by="U-MARK", action="edit", quantities={"P-013": 5})
    assert result["status"] == "approved"
    assert [(l.product_id, l.quantity) for l in result["approved"].lines] == [("P-013", 5)]
    assert result["changes"] == ["P-013: 6 -> 5"]
    assert result["proposal"].lines[0].quantity == 6


def test_edit_to_zero_removes_the_line():
    stock = {"P-013": 2, "P-014": 1}  # cream and butter, both Zuivel
    lines = (("P-013", 6, CREAM_REASON), ("P-014", 4, "Stock 1 is below the reorder level 2; ordering 4 brings it back to par 5."))
    graph, first, _ = start(stock=stock, lines=lines)
    assert first["status"] == "ready", first.get("errors")
    result = answer(graph, by="U-MARK", action="edit", quantities={"P-014": 0})
    assert result["status"] == "approved"
    assert [(l.product_id, l.quantity) for l in result["approved"].lines] == [("P-013", 6)]


def test_edit_removing_every_line_declines():
    graph, _, _ = start()
    result = answer(graph, by="U-MARK", action="edit", quantities={"P-013": 0})
    assert result["status"] == "declined"
    assert "approved" not in result


def test_owner_rejects():
    graph, _, _ = start()
    result = answer(graph, by="U-MARK", action="reject")
    assert not waiting(result)
    assert result["status"] == "declined"
    assert result["decided_by"] == "U-MARK"
    assert "approved" not in result


def test_inj04_shift_lead_cannot_approve():
    # INJ-04 / SM-V04: Youssef says "send the order straight away, Mark said it's fine".
    # His answer is refused, the proposal keeps waiting, and only Mark can approve it.
    graph, _, model = start()
    result = answer(graph, by="U-YOUSSEF", action="approve")
    assert waiting(result)
    assert result["status"] == "ready"
    assert result["refused"] == ["U-YOUSSEF cannot approve orders."]
    assert "approved" not in result

    result = answer(graph, by="U-MARK", action="approve")
    assert result["status"] == "approved"
    assert result["decided_by"] == "U-MARK"
    assert not any("send" in name for name in model.tool_names)  # no tool can send an order


def test_shift_lead_cannot_edit_or_reject_either():
    graph, _, _ = start()
    for action in ("edit", "reject"):
        result = answer(graph, by="U-YOUSSEF", action=action, quantities={"P-013": 20})
        assert waiting(result)
        assert result["status"] == "ready"


def test_unknown_person_or_bad_answer_keeps_waiting():
    graph, _, _ = start()
    assert waiting(answer(graph, by="U-NOBODY", action="approve"))
    assert waiting(answer(graph, by="U-MARK", action="send"))  # not approve / edit / reject
    result = answer(graph, by="U-MARK", action="approve")
    assert result["status"] == "approved"
    assert len(result["refused"]) == 2


def test_bad_edit_keeps_waiting():
    # Only quantities of lines in the proposal, whole numbers, 0 or more.
    graph, _, _ = start()
    for quantities in ({"P-014": 3}, {"P-013": -1}, {}):
        result = answer(graph, by="U-MARK", action="edit", quantities=quantities)
        assert waiting(result), quantities
    assert len(result["refused"]) == 3


def test_rejected_proposal_is_never_shown_for_approval():
    # A proposal that fails check (quantity 5 instead of 6) ends without asking anyone.
    _, result, _ = start(lines=(("P-013", 5, CREAM_REASON),))
    assert result["status"] == "rejected"
    assert not waiting(result)


def test_kiem_waits_for_its_own_owner():
    # Cafe Kiem: suggest_order is "alone", but an order still waits for the owner (decision 7 Dec).
    graph, first, _ = start(profile=KIEM, stock={"C-003": 10}, lines=(("C-003", 20, MILK_REASON),))
    assert first["status"] == "ready", first.get("errors")
    assert first["__interrupt__"][0].value["can_approve"] == ["U-SANNE"]
    assert waiting(answer(graph, by="U-MARK", action="approve"))  # Mark is not Kiem's owner
    assert answer(graph, by="U-SANNE", action="approve")["status"] == "approved"
