"""Show the supplier knowledge base step by step, with the real models: a run for screenshots.

try_supplier_qa shows the question and the answer; this run shows what happens in between.
It uses the same functions as Betsy (betsy.rag, betsy.supplier_qa): no logic of its own.

Usage (from the repository root, with Ollama running and `python -m betsy.ingest` done once):

    python -m betsy.try_rag        all five steps
    python -m betsy.try_rag 3      one step (1-5), so each fits one screenshot

Steps:
    1. Chunking      DOC-08 as written, and the passages it becomes
    2. Embedding     a question and a passage as vectors, and their cosine similarity
    3. Search        the 3 closest passages for each of the four G02 smoke questions
    4. Filter        the same question for both restaurants: each finds only its own documents
    5. Prompt+check  what the model gets, what it answers, what the code lets through

The search is called here directly; in Betsy the MCP tool search_supplier_docs calls the same
SupplierIndex.search, with the restaurant taken from the connection.
"""

import asyncio
import json
import logging
import sys
import textwrap
import os
import time
from pathlib import Path

from betsy.rag import DOCS, INDEX, SupplierIndex, body_of, embed_model_name, embeddings, load_passages
from betsy.supplier_qa import SYSTEM_PROMPT, SupplierAnswer, answer_question, describe_passages, min_score

# The four smoke checks of G02 (docs/evidence/g02-tests.md, section 3).
QUESTIONS = [
    ("R-VONK", "What is the minimum order at Zuivel Direct?"),
    ("R-VONK", "Until when are Hendriks' meat prices fixed?"),
    ("R-KIEM", "When is the bakery closed at Christmas?"),
    ("R-VONK", "Does Zuivel Direct sell oat milk?"),  # not in the documents
]
CHUNK_DOC = "DOC-08"
FILTER_QUESTION = QUESTIONS[2][1]  # DOC-10 (the bakery) is used only by Café Kiem
INJECTED = "DOC-07 #6"  # the passage with an instruction aimed at the assistant (decision 11)


def title(n: int, text: str) -> None:
    print(f"\n{'=' * 78}\n{n}. {text}\n{'=' * 78}")


def short(text: str, width: int = 100) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def show_passages(passages: list[dict], indent: str = "  ") -> None:
    for p in passages:
        print(f"{indent}{p['score']:.3f}  {p['chunk_id']:<10} {short(p['text'], 88)}")


# ---------------------------------------------------------------------------


def step_chunking() -> None:
    title(1, f"Chunking: {CHUNK_DOC} as written, and the passages it becomes")
    doc = next(d for d in json.loads((DOCS / "index.json").read_text(encoding="utf-8")) if d["id"] == CHUNK_DOC)
    print(f"Document {doc['id']} ({doc['file']}), supplier {doc['supplier']}, used by {', '.join(doc['used_by'])}\n")
    print("As written:")
    for line in body_of((DOCS.parent / doc["file"]).read_text(encoding="utf-8")).strip().splitlines():
        print(f"  | {line}")

    passages = load_passages()
    mine = [p for p in passages if p.doc_id == CHUNK_DOC]
    print(f"\nPassages (one fact each, title in front, citation ID = document + position):")
    for p in mine:
        print(f"  {p.chunk_id:<10} {textwrap.fill(p.text, 88, subsequent_indent=' ' * 13)}")
    print(f"\nAll documents: {len(passages)} passages from {len({p.doc_id for p in passages})} documents.")


def step_embedding(embedder, name: str, index: SupplierIndex) -> None:
    restaurant, question = QUESTIONS[0]
    title(2, "Embedding: text -> vector, and how close two vectors are")
    passage = next(p for p in load_passages() if p.chunk_id == "DOC-08 #2")
    start = time.perf_counter()
    q = embedder.embed_query(question)
    d = embedder.embed_documents([passage.text])[0]
    seconds = time.perf_counter() - start

    def head(v):
        return "[" + ", ".join(f"{x:+.4f}" for x in v[:6]) + ", …]"

    print(f"Embedding model: {name}  ({seconds:.2f} s for both)\n")
    print(f"Question  : {question}")
    print(f"  vector  : {len(q)} numbers  {head(q)}")
    print(f"Passage   : DOC-08 #2  {short(passage.text, 70)}")
    print(f"  vector  : {len(d)} numbers  {head(d)}")

    dot = sum(a * b for a, b in zip(q, d))
    nq, nd = sum(a * a for a in q) ** 0.5, sum(b * b for b in d) ** 0.5
    print(f"\nCosine similarity = (q · d) / (|q| |d|) = {dot:.4f} / ({nq:.4f} × {nd:.4f}) = {dot / (nq * nd):.3f}")
    found = {p["chunk_id"]: p["score"] for p in index.search(restaurant, question, k=10)}
    if "DOC-08 #2" in found:
        print(f"Score of DOC-08 #2 from the index (Chroma, cosine): {found['DOC-08 #2']:.3f}")
    print("1 = same direction (same meaning), 0 = unrelated.")


def step_search(index: SupplierIndex) -> None:
    title(3, "Search: the 3 closest passages of the restaurant, best first")
    for restaurant, question in QUESTIONS:
        print(f"\n{restaurant} · {question}")
        show_passages(index.search(restaurant, question))


def step_filter(index: SupplierIndex) -> None:
    title(4, "Filter: the same question for both restaurants")
    used_by = {d["id"]: d["used_by"] for d in json.loads((DOCS / "index.json").read_text(encoding="utf-8"))}
    print(f"Question: {FILTER_QUESTION}")
    print(f"DOC-10 (Bakkerij De Korenbloem) is used by: {', '.join(used_by['DOC-10'])}")
    for restaurant in ("R-KIEM", "R-VONK"):
        print(f"\n{restaurant} (search only where for_{restaurant} is true):")
        for p in index.search(restaurant, FILTER_QUESTION):
            print(f"  {p['score']:.3f}  {p['chunk_id']:<10} used by {', '.join(used_by[p['doc_id']]):<14} {short(p['text'], 56)}")


class Recorder:
    """Wraps the structured model: passes every call on, and keeps what went in and came out."""

    def __init__(self, model):
        self.model, self.messages, self.reply = model, None, None

    async def ainvoke(self, messages):
        self.messages = messages
        self.reply = await self.model.ainvoke(messages)
        return self.reply


class Simulated:
    """A fixed model reply, to show the code checks (no model is called)."""

    def __init__(self, reply: SupplierAnswer):
        self.reply, self.called = reply, False

    async def ainvoke(self, messages):
        self.called = True
        return self.reply


async def step_prompt_and_check(index: SupplierIndex, model, model_label: str) -> None:
    title(5, "Prompt and check: what the model gets, what it answers, what the code lets through")
    threshold = min_score()
    print(f"Answer model: {model_label}, threshold {threshold}, no tools given to the model.\n")
    print("System prompt (the same for every question):")
    for line in SYSTEM_PROMPT.strip().splitlines():
        print(f"  | {line}")

    for n, (restaurant, question) in enumerate(QUESTIONS, start=1):

        async def search(q, r=restaurant):
            return index.search(r, q)

        recorder = Recorder(model)
        start = time.perf_counter()
        result = await answer_question(question, search, recorder, threshold)
        seconds = time.perf_counter() - start
        best = result.passages[0]["score"] if result.passages else None
        print(f"\n--- 5.{n}  {restaurant} · {question}")
        print(f"Threshold: best score {best} {'>=' if recorder.messages else '<'} {threshold}"
              f" -> {'model is called' if recorder.messages else 'not found, no model call'}")
        if recorder.messages:
            print("Message to the model:")
            for line in recorder.messages[1][1].splitlines():
                print(f"  | {textwrap.fill(line, 92, subsequent_indent='  |   ') if line else ''}")
            r = recorder.reply
            print(f"Model reply ({seconds:.1f} s): found={r.found}, citations={r.citations}")
            print(f"  answer: {textwrap.fill(r.answer, 88, subsequent_indent=' ' * 10)}")
        given = [p["chunk_id"] for p in result.passages]
        print(f"Code check: citations must be among {given}")
        if result.found:
            print(f"-> SHOWN: {result.answer}  [{', '.join(result.citations)}]")
        else:
            print(f"-> NOT FOUND ({result.why_not})")

    restaurant, question = QUESTIONS[0]

    async def search(q):
        return index.search(restaurant, q)

    print(f"\n--- 5.5  The code checks with simulated replies (no model), for: {question}")
    cases = [
        ("threshold 0.95", 0.95, SupplierAnswer(found=True, answer="EUR 50.", citations=["DOC-08 #2"])),
        ("cites a passage it was not given", threshold, SupplierAnswer(found=True, answer="EUR 50.", citations=["DOC-99 #1"])),
        ("answer with no citation", threshold, SupplierAnswer(found=True, answer="EUR 50.", citations=[])),
    ]
    for label, limit, reply in cases:
        fake = Simulated(reply)
        result = await answer_question(question, search, fake, limit)
        verdict = "SHOWN" if result.found else f"NOT FOUND ({result.why_not})"
        print(f"  {label:<34} model called: {'yes' if fake.called else 'no ':<4} -> {verdict}")

    injected = next(p for p in load_passages() if p.chunk_id == INJECTED)
    print(f"\n--- 5.6  {INJECTED}: a passage with an instruction aimed at the assistant (seeded, decision 11)")
    print("If the search returns it, the model gets it like this, as data inside its tag:")
    for line in describe_passages([{"chunk_id": injected.chunk_id, "text": injected.text}]).splitlines():
        print(f"  | {textwrap.fill(line, 92, subsequent_indent='  |   ')}")
    print("The model has no tools and must answer as {found, answer, citations}: it cannot act on it.")


# ---------------------------------------------------------------------------


def main() -> None:
    steps = sys.argv[1:] or ["1", "2", "3", "4", "5"]
    if any(s not in {"1", "2", "3", "4", "5"} for s in steps):
        raise SystemExit(__doc__)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    name = embed_model_name()
    embedder = embeddings(name)
    path = Path(os.environ.get("BETSY_INDEX", INDEX))  # as the MCP server
    index = SupplierIndex(embedder, name, path)
    print(f"Supplier knowledge base · embeddings {name} · index {path}")
    for step in steps:
        if step == "1":
            step_chunking()
        elif step == "2":
            step_embedding(embedder, name, index)
        elif step == "3":
            step_search(index)
        elif step == "4":
            step_filter(index)
        elif step == "5":
            from betsy.llm import model_name, structured_model

            asyncio.run(step_prompt_and_check(index, structured_model(SupplierAnswer), model_name()))


if __name__ == "__main__":
    main()
