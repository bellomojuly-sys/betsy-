"""Supplier knowledge base (G02 block B): chunking, embeddings, Chroma index, search.

    data/docs/*.md --chunk--> passages --embed--> vectors --> Chroma (.chroma/, on disk)
    question --embed--> vector --> the 3 closest passages of this restaurant (cosine)

Chunking (G02 decision 1): one passage per unit of structure, so every passage holds one fact.
- a bullet point, or a line of text, is one passage;
- a table row is one passage, written as "Column: value; ...", and it carries the text that
  introduces the table (for a price list: when it is valid, decision 12).
Every passage starts with the document title, so a single line keeps its context:
"Zuivel Direct — price list and ordering rules. Minimum order EUR 50." Its citation ID is the
document and its position: "DOC-08 #2".

The index is built once with `python -m betsy.ingest` and read by the MCP server. Each passage
carries which restaurants use its document, so a restaurant only finds its own (decision 3).
"""

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "data" / "docs"
INDEX = ROOT / ".chroma"
COLLECTION = "supplier-docs"
TOP_K = 3  # decision 8
DEFAULT_EMBED_MODEL = "nomic-embed-text"  # decision 4


@dataclass(frozen=True)
class Passage:
    chunk_id: str  # citation ID, e.g. "DOC-08 #2"
    doc_id: str
    supplier: str
    title: str
    used_by: tuple[str, ...]  # restaurant IDs that use this document
    position: int  # 1, 2, ... in the order of the document
    text: str  # what is embedded and shown to the model: title + the fact


# ---------------------------------------------------------------------------
# 1. Chunking
# ---------------------------------------------------------------------------


def body_of(markdown: str) -> str:
    """The document without its front matter (the metadata comes from index.json)."""
    if markdown.startswith("---"):
        end = markdown.find("\n---", 3)
        if end != -1:
            return markdown[end + 4 :]
    return markdown


def table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def chunk_document(doc: dict, markdown: str) -> list[Passage]:
    """Split one document into passages: bullets, lines of text, table rows."""
    facts: list[str] = []
    intro: list[str] = []  # lines of text since the last bullet or table: they introduce a table
    columns: list[str] | None = None
    for raw in body_of(markdown).splitlines():
        line = raw.strip()
        if not line or line.startswith("# "):  # empty, or the title (already in every passage)
            columns = None if not line else columns
            continue
        if line.startswith("|"):
            cells = table_cells(line)
            if columns is None:
                columns = cells  # header row
            elif not all(set(c) <= set("-: ") for c in cells):  # skip the |---| separator
                row = "; ".join(f"{c}: {v}" for c, v in zip(columns, cells))
                facts.append(" ".join([*intro, row]))
            continue
        if columns is not None:  # the line after a table: the table has ended
            columns, intro = None, []
        if line.startswith("- "):
            facts.append(line[2:])
            intro = []
        else:
            facts.append(line)
            intro.append(line)
    return [
        Passage(
            chunk_id=f"{doc['id']} #{n}",
            doc_id=doc["id"],
            supplier=doc["supplier"],
            title=doc["title"],
            used_by=tuple(doc["used_by"]),
            position=n,
            text=f"{doc['title']}. {fact}",
        )
        for n, fact in enumerate(facts, start=1)
    ]


def load_passages(folder: Path = DOCS) -> list[Passage]:
    """Every passage of every document listed in index.json."""
    import json

    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    passages = []
    for doc in index:
        markdown = (folder.parent / doc["file"]).read_text(encoding="utf-8")
        passages.extend(chunk_document(doc, markdown))
    return passages


# ---------------------------------------------------------------------------
# 2. Embeddings
# ---------------------------------------------------------------------------


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class HashEmbeddings:
    """Offline embeddings for tests: each word adds to one of `dims` positions (no meaning, only words).

    Two texts that share words point in a similar direction. Good enough to test the plumbing
    without Ollama; the real model (nomic-embed-text) also matches meaning, not only words.
    """

    STOP = {"the", "a", "an", "of", "for", "and", "to", "in", "is", "are", "what", "which", "on", "at", "by", "per", "do", "does", "how", "with"}

    def __init__(self, dims: int = 4096):
        self.dims = dims

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dims
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word not in self.STOP:
                bucket = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "big")
                vector[bucket % self.dims] += 1.0
        norm = sum(v * v for v in vector) ** 0.5 or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class NomicPrefixes:
    """nomic-embed-text expects to be told what a text is: a document to find, or a question."""

    def __init__(self, base: Embedder):
        self.base = base

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.base.embed_documents([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.base.embed_query(f"search_query: {text}")


def embed_model_name() -> str:
    """Set BETSY_EMBED_MODEL in .env to change it; "hash" means the offline test embeddings."""
    from betsy.llm import _load_dotenv

    _load_dotenv()
    return os.environ.get("BETSY_EMBED_MODEL", DEFAULT_EMBED_MODEL)


def embeddings(name: str | None = None) -> Embedder:
    name = name or embed_model_name()
    if name == "hash":
        return HashEmbeddings()
    from langchain_ollama import OllamaEmbeddings

    model = OllamaEmbeddings(model=name)
    return NomicPrefixes(model) if name.startswith("nomic") else model


# ---------------------------------------------------------------------------
# 3. Index (Chroma) and search
# ---------------------------------------------------------------------------


def _client(path: Path):
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def restaurant_key(restaurant_id: str) -> str:
    return f"for_{restaurant_id}"  # metadata flag: this passage belongs to that restaurant


def build_index(passages: list[Passage], embedder: Embedder, model_name: str, path: Path = INDEX) -> int:
    """(Re)build the index from scratch. Returns the number of passages stored."""
    client = _client(path)
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},  # decision 5: cosine similarity
        metadata={"embed_model": model_name},
        embedding_function=None,  # we give the vectors ourselves
    )
    collection.add(
        ids=[p.chunk_id for p in passages],
        documents=[p.text for p in passages],
        embeddings=embedder.embed_documents([p.text for p in passages]),
        metadatas=[
            {
                "doc_id": p.doc_id,
                "supplier": p.supplier,
                "title": p.title,
                "position": p.position,
                **{restaurant_key(r): True for r in p.used_by},
            }
            for p in passages
        ],
    )
    return len(passages)


class SupplierIndex:
    """The built index, opened for search."""

    def __init__(self, embedder: Embedder, model_name: str, path: Path = INDEX):
        self.embedder, self.model_name, self.path = embedder, model_name, path

    def search(self, restaurant_id: str, question: str, k: int = TOP_K) -> list[dict]:
        """The k passages of this restaurant closest to the question, best first.

        score = cosine similarity, 1 = same direction, 0 = unrelated.
        """
        client = _client(self.path)
        if COLLECTION not in [c.name for c in client.list_collections()]:
            raise ValueError("The supplier documents are not indexed yet: run python -m betsy.ingest.")
        collection = client.get_collection(COLLECTION, embedding_function=None)
        built_with = (collection.metadata or {}).get("embed_model")
        if built_with != self.model_name:
            raise ValueError(
                f"The index was built with {built_with!r} but questions use {self.model_name!r}: "
                "run python -m betsy.ingest again."
            )
        found = collection.query(
            query_embeddings=[self.embedder.embed_query(question)],
            n_results=k,
            where={restaurant_key(restaurant_id): True},
        )
        return [
            {
                "chunk_id": chunk_id,
                "doc_id": meta["doc_id"],
                "supplier": meta["supplier"],
                "text": text,
                "score": round(1 - distance, 3),
            }
            for chunk_id, meta, text, distance in zip(
                found["ids"][0], found["metadatas"][0], found["documents"][0], found["distances"][0]
            )
        ]
