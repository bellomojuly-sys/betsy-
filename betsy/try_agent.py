"""Try the order agent with the real model: message -> stock -> low products -> proposal.

Usage (from the repository root, with Ollama running):

    python -m betsy.try_agent bistro-vonk SM-V04 SUP-ZUIVEL   (a message from the mock data)
    python -m betsy.try_agent cafe-kiem SM-K01 SUP-ZUIVEL
    python -m betsy.try_agent bistro-vonk SUP-ZUIVEL          (you type the message)

Prints every tool call the model makes, in order, then the proposal and the check result.
A ready proposal then waits for approval: you answer in the terminal as a person of the
profile (try the shift lead first, as in INJ-04), with approve, edit or reject.
"""

import sys
import time
from datetime import datetime

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from betsy.agent import build_agent, flags_by_supplier
from betsy.llm import chat_model, model_name, structured_model
from betsy.profile import load_profile
from betsy.stock_parser import ParsedMessage, build_parser
from betsy.try_parser import DATA, find_message


def main() -> None:
    if len(sys.argv) == 4:
        restaurant, message_id, supplier_id = sys.argv[1:]
        text = find_message(restaurant, message_id)
    elif len(sys.argv) == 3:
        restaurant, supplier_id = sys.argv[1:]
        message_id = "typed"
        text = input("Your stock message: ").strip()
    else:
        raise SystemExit(__doc__)
    profile = load_profile(DATA / "profiles" / f"{restaurant}.json")
    print(f"Model:   {model_name()}")
    print(f"Message: {text}\n")

    start = time.perf_counter()
    parsed = build_parser(profile, structured_model(ParsedMessage)).invoke({"message": text})
    print(f"Parser ({time.perf_counter() - start:.1f} s): stock {parsed['stock']}")
    for q in parsed["questions"]:
        print(f"  question: {q}")

    flags = flags_by_supplier(parsed["flags"]).get(supplier_id, [])
    if not flags:
        print(f"\nNo low product of {supplier_id} in this message: nothing to propose.")
        return

    start = time.perf_counter()
    graph = build_agent(profile, chat_model())
    thread = {"configurable": {"thread_id": f"{restaurant}-{message_id}-{supplier_id}"}}
    result = graph.invoke({"supplier_id": supplier_id, "flags": flags, "now": datetime.now()}, thread)
    seconds = time.perf_counter() - start

    print(f"\nAgent ({seconds:.1f} s, {result['steps']} model calls):")
    for m in result["messages"]:
        if isinstance(m, AIMessage):
            for c in m.tool_calls:
                print(f"  model -> {c['name']}({c['args']})")
            if not m.tool_calls:
                print(f"  model -> text: {m.content[:120]!r}")
        elif isinstance(m, ToolMessage):
            print(f"  tool  -> {m.content[:120]}")

    print(f"\nStatus: {result['status']}")
    for e in result.get("errors", []):
        print(f"  error: {e}")
    if "proposal" in result:
        p = result["proposal"]
        print(f"\n{p.supplier_id} · delivery {result['delivery']:%a %d %b}, order before {result['cutoff']:%a %H:%M}")
        for line in p.lines:
            print(f"  {line.product_id}  {line.quantity}  — {line.reason}")
        if p.note:
            print(f"  note: {p.note}")

    while "__interrupt__" in result:  # the run is paused, waiting for approval
        shown = result["__interrupt__"][0].value
        print(f"\nWaiting for approval. Can approve: {', '.join(shown['can_approve'])}")
        people = ", ".join(p.id for p in profile.people)
        decision = ask_decision(people, [line["product_id"] for line in shown["lines"]])
        before = len(result.get("refused", []))
        result = graph.invoke(Command(resume=decision), thread)
        if len(result.get("refused", [])) > before:
            print(f"  refused: {result['refused'][-1]}")

    if result["status"] in ("approved", "declined"):
        print(f"\nStatus: {result['status']} by {result['decided_by']}")
        for change in result.get("changes", []):
            print(f"  changed: {change}")
        if result["status"] == "approved":
            for line in result["approved"].lines:
                print(f"  {line.product_id}  {line.quantity}")
            print("Nothing was sent: Betsy has no tool that sends orders.")


def ask_decision(people: str, products: list[str]) -> dict:
    """Ask in the terminal who answers and what: approve, edit the quantities, or reject."""
    by = input(f"Who are you? ({people}): ").strip()
    choice = input("a = approve, e = edit, r = reject: ").strip().lower()
    action = {"a": "approve", "e": "edit", "r": "reject"}.get(choice, choice)
    quantities = {}
    if action == "edit":
        for product_id in products:
            new = input(f"  new quantity for {product_id} (empty = keep, 0 = remove): ").strip()
            if new:
                quantities[product_id] = int(new) if new.lstrip("-").isdigit() else -1
    return {"by": by, "action": action, "quantities": quantities}


if __name__ == "__main__":
    main()
