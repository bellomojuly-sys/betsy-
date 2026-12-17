"""Build the supplier knowledge base: chunk the documents, embed them, store them in Chroma.

Usage (from the repository root, with Ollama running and the embedding model pulled):

    ollama pull nomic-embed-text
    python -m betsy.ingest

Run it again when a document in data/docs/ changes. The index goes to .chroma/ (not committed).
"""

import time
from collections import Counter

from betsy.rag import INDEX, build_index, embed_model_name, embeddings, load_passages


def main() -> None:
    name = embed_model_name()
    passages = load_passages()
    start = time.perf_counter()
    count = build_index(passages, embeddings(name), name, INDEX)
    seconds = time.perf_counter() - start
    print(f"Indexed {count} passages with {name} in {seconds:.1f} s -> {INDEX}")
    for doc_id, n in sorted(Counter(p.doc_id for p in passages).items()):
        print(f"  {doc_id}: {n} passages")


if __name__ == "__main__":
    main()
