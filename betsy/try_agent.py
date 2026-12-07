"""Try the order agent with the real model: message -> stock -> low products -> proposal.

Usage (from the repository root, with Ollama running):

    python -m betsy.try_agent bistro-vonk SM-V04 SUP-ZUIVEL
    python -m betsy.try_agent cafe-kiem SM-K01 SUP-ZUIVEL

Prints every tool call the model makes, in order, then the proposal and the check result.
"""

import sys
import time
from datetime import datetime

from langchain_core.messages import AIMessage, ToolMessage

from betsy.agent import build_agent, flags_by_supplier
from betsy.llm import chat_model, model_name, structured_model
from betsy.profile import load_profile
from betsy.stock_parser import ParsedMessage, build_parser
from betsy.try_parser import DATA, find_message


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    restaurant, message_id, supplier_id = sys.argv[1:]
    profile = load_profile(DATA / "profiles" / f"{restaurant}.json")
    text = find_message(restaurant, message_id)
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
    result = build_agent(profile, chat_model()).invoke(
        {"supplier_id": supplier_id, "flags": flags, "now": datetime.now()}
    )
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


if __name__ == "__main__":
    main()
