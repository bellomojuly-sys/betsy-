"""Ask a question about the suppliers of one restaurant, with the real models.

Usage (from the repository root, with Ollama running and `python -m betsy.ingest` done once):

    python -m betsy.try_supplier_qa bistro-vonk "What is the minimum order at Zuivel Direct?"

Prints the passages found (with their scores, to tune BETSY_RAG_MIN_SCORE), then the answer
with its citations, or "not found" and why.
"""

import asyncio
import logging
import sys
import time

from betsy.llm import model_name, structured_model
from betsy.mcp_client import SUPPLIER_QA_TOOLS, connect, running_server
from betsy.supplier_qa import SupplierAnswer, answer_question, mcp_search, min_score
from betsy.try_parser import restaurant_id


async def run(url: str, restaurant: str, question: str) -> None:
    served = await connect(restaurant_id(restaurant), url, allowed=SUPPLIER_QA_TOOLS)
    print(f"MCP:      {url}, tools {[t.name for t in served.tools]}")
    print(f"Model:    {model_name()}, threshold {min_score()}")
    print(f"Question: {question}\n")
    start = time.perf_counter()
    result = await answer_question(question, mcp_search(served.tools[0]), structured_model(SupplierAnswer))
    seconds = time.perf_counter() - start

    print("Passages found:")
    for p in result.passages:
        print(f"  {p['score']:.3f}  {p['chunk_id']}  {p['text'][:110]}")
    print(f"\nAnswer ({seconds:.1f} s): {result.answer}")
    if result.found:
        print(f"Citations: {', '.join(result.citations)}")
    else:
        print(f"Why: {result.why_not}")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    with running_server() as url:
        asyncio.run(run(url, sys.argv[1], sys.argv[2]))


if __name__ == "__main__":
    main()
