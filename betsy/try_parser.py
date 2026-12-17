"""Try the stock parser on a mock message with the real model.

Usage (from the repository root, with Ollama running):

    python -m betsy.try_parser bistro-vonk SM-V01

The profile comes from the MCP server (started here as a separate process, G02); the message
comes from the mock data, as if it arrived on WhatsApp.
"""

import json
import logging
import sys
import time
from pathlib import Path

from betsy.llm import model_name, structured_model
from betsy.mcp_client import connect_sync, running_server
from betsy.stock_parser import ParsedMessage, build_parser

DATA = Path(__file__).resolve().parent.parent / "data"


def events(restaurant: str) -> dict:
    return json.loads((DATA / "events" / f"{restaurant}-events.json").read_text(encoding="utf-8"))


def restaurant_id(restaurant: str) -> str:
    """"bistro-vonk" -> "R-VONK", from the mock data of that restaurant."""
    return events(restaurant)["restaurant"]


def find_message(restaurant: str, message_id: str) -> str:
    for m in events(restaurant)["stock_messages"]:
        if m["id"] == message_id:
            return m["text"]
    raise SystemExit(f"Message {message_id} not found for {restaurant}")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    restaurant, message_id = sys.argv[1], sys.argv[2]
    text = find_message(restaurant, message_id)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    with running_server() as url:
        profile = connect_sync(restaurant_id(restaurant), url).profile
    names = {p.id: f"{p.name} ({p.unit})" for p in profile.products}

    parser = build_parser(profile, structured_model(ParsedMessage))
    start = time.perf_counter()
    result = parser.invoke({"message": text})
    seconds = time.perf_counter() - start

    print(f"Model:   {model_name()}  ({seconds:.1f} s)")
    print(f"Message: {text}\n")
    print("What the model answered (before check):")
    for it in result["parsed"].items:
        print(f"  '{it.said}' -> {it.product_id}, quantity {it.quantity}, {it.status}")
    print("\nAfter check:")
    print("Stock:")
    for pid, qty in result["stock"].items():
        print(f"  {pid}  {names[pid]}: {qty:g}")
    print("Enough:")
    for pid in result["enough"]:
        print(f"  {pid}  {names[pid]}")
    print("Questions:")
    for q in result["questions"]:
        print(f"  - {q}")
    print("\nBelow reorder level:")
    for f in result["flags"]:
        print(f"  {f.product_id}  {f.name}: stock {f.stock:g} <= reorder at {f.reorder_at} (par {f.par}, {f.supplier})")


if __name__ == "__main__":
    main()
