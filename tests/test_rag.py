"""Supplier knowledge base (G02 block B): chunking and the index, with the offline hash embeddings."""

import re
from pathlib import Path

import pytest

from betsy.rag import HashEmbeddings, SupplierIndex, build_index, chunk_document, load_passages

ROOT = Path(__file__).resolve().parent.parent
PASSAGES = load_passages()


def of(doc_id):
    return [p for p in PASSAGES if p.doc_id == doc_id]


# --- chunking (decision 1: one passage per bullet, line of text or table row) -----------------


def test_every_document_is_chunked_and_ids_are_citations():
    assert {p.doc_id for p in PASSAGES} == {f"DOC-{n:02d}" for n in range(1, 11)}
    ids = [p.chunk_id for p in PASSAGES]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"DOC-\d\d #\d+", i) for i in ids)


def test_one_passage_per_bullet():
    # DOC-08: four bullets, no other text -> four passages, in order.
    zuivel = of("DOC-08")
    assert [p.position for p in zuivel] == [1, 2, 3, 4]
    assert zuivel[2].text.endswith("Cafés (volume price): whole milk EUR 1.10/L. Minimum order EUR 30.")


def test_every_passage_starts_with_its_title():
    assert all(p.text.startswith(p.title + ". ") for p in PASSAGES)


def test_table_rows_carry_column_names_and_validity():
    # Decision 12: a price is never shown without the period it is valid for.
    rows = [p for p in of("DOC-02") if "Product:" in p.text]
    assert len(rows) == 7  # seven products in the table
    tomatoes = rows[0].text
    assert "Valid 23–29 November 2026" in tomatoes
    assert "Product: Tomatoes; Unit: box 6 kg; Price (EUR): 14.50" in tomatoes


def test_text_after_a_table_is_its_own_passage_without_the_table_intro():
    last = of("DOC-02")[-1].text
    assert "Expected next week" in last and "Valid 23–29" not in last


def test_every_line_of_every_document_is_in_some_passage():
    # Nothing is lost: each bullet, line of text and table cell appears in a passage.
    index = {p.doc_id: p for p in PASSAGES}
    for path in sorted((ROOT / "data" / "docs").glob("doc-*.md")):
        doc_id = path.stem.upper()
        text = " ".join(p.text for p in of(doc_id))
        body = path.read_text(encoding="utf-8").split("\n---", 1)[1]
        for line in body.splitlines():
            line = line.strip().removeprefix("- ")
            if not line or line.startswith("#") or set(line) <= set("|-: "):
                continue
            pieces = [c.strip() for c in line.strip("|").split("|")] if line.startswith("|") else [line]
            for piece in pieces:
                assert piece in text, f"{doc_id}: {piece!r}"
        assert doc_id in index


def test_chunking_works_on_any_document_of_the_same_shape():
    doc = {"id": "DOC-99", "supplier": "SUP-X", "title": "X — terms", "used_by": ["R-A"]}
    markdown = "---\nid: DOC-99\n---\n\n# X — terms\n\nIntro line.\n\n- One.\n- Two.\n"
    texts = [p.text for p in chunk_document(doc, markdown)]
    assert texts == ["X — terms. Intro line.", "X — terms. One.", "X — terms. Two."]


# --- index and search (decisions 3, 5, 8) --------------------------------------------------


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    path = tmp_path_factory.mktemp("chroma")
    assert build_index(PASSAGES, HashEmbeddings(), "hash", path) == len(PASSAGES)
    return SupplierIndex(HashEmbeddings(), "hash", path)


def test_search_gives_three_passages_best_first(index):
    found = index.search("R-VONK", "Hendriks rib-eye fixed price")
    assert len(found) == 3
    assert found[0]["doc_id"] == "DOC-03"
    scores = [p["score"] for p in found]
    assert scores == sorted(scores, reverse=True) and all(0 <= s <= 1 for s in scores)


def test_a_restaurant_never_finds_another_restaurants_documents(index):
    kiem_docs = {p.doc_id for p in PASSAGES if "R-KIEM" in p.used_by}
    for question in ["Hendriks rib-eye fixed price", "Van Beek tomatoes", "fish auction cod"]:
        assert {p["doc_id"] for p in index.search("R-KIEM", question)} <= kiem_docs


def test_an_unrelated_question_scores_low(index):
    found = index.search("R-VONK", "capital of France")
    assert found[0]["score"] < 0.2


def test_index_built_with_another_model_is_refused(index):
    other = SupplierIndex(HashEmbeddings(), "nomic-embed-text", index.path)
    with pytest.raises(ValueError, match="run python -m betsy.ingest again"):
        other.search("R-VONK", "minimum order")


def test_missing_index_says_how_to_build_it(tmp_path):
    with pytest.raises(ValueError, match="not indexed yet"):
        SupplierIndex(HashEmbeddings(), "hash", tmp_path).search("R-VONK", "minimum order")
