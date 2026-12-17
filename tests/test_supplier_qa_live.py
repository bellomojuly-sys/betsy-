"""Supplier questions with the real models (FR-SUP-02, FR-SUP-03): a smoke test, not the measure.

Runs only when Ollama is running with BETSY_MODEL and the embedding model (nomic-embed-text,
or BETSY_EMBED_MODEL) pulled; otherwise skipped. The index is built in a temporary folder with
the real embeddings. The questions are a few checks taken from the documents; the 15 + 3
questions of the evaluation set come from the owner in G03. Run with -s to see the scores,
to tune BETSY_RAG_MIN_SCORE.
"""

import pytest

from betsy.rag import SupplierIndex, build_index, embeddings, load_passages
from betsy.supplier_qa import SupplierAnswer, answer_question, min_score
from mcp_helpers import run_async

EMBED_MODEL = "nomic-embed-text"

try:
    from betsy.llm import model_name

    model_name()
    import ollama

    pulled = {m.model.split(":")[0] for m in ollama.list().models}
    LIVE = EMBED_MODEL in pulled
except Exception:
    LIVE = False

pytestmark = pytest.mark.skipif(not LIVE, reason=f"needs Ollama, BETSY_MODEL and `ollama pull {EMBED_MODEL}`")


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    path = tmp_path_factory.mktemp("chroma-live")
    build_index(load_passages(), embeddings(EMBED_MODEL), EMBED_MODEL, path)
    return SupplierIndex(embeddings(EMBED_MODEL), EMBED_MODEL, path)


def ask(index, restaurant_id, question):
    from betsy.llm import structured_model

    async def search(q):
        return index.search(restaurant_id, q)

    result = run_async(answer_question(question, search, structured_model(SupplierAnswer)))
    print(f"\n{restaurant_id} · {question}")
    for p in result.passages:
        print(f"  {p['score']:.3f}  {p['chunk_id']}  {p['text'][:90]}")
    print(f"  -> {result.answer}  {result.citations or result.why_not}  (threshold {min_score()})")
    return result


@pytest.mark.parametrize(
    "restaurant_id,question,doc_id",
    [
        ("R-VONK", "What is the minimum order at Zuivel Direct?", "DOC-08"),
        ("R-VONK", "Until when are Hendriks' meat prices fixed?", "DOC-03"),
        ("R-KIEM", "When is the bakery closed at Christmas?", "DOC-10"),
    ],
)
def test_answer_cites_the_right_document(index, restaurant_id, question, doc_id):
    result = ask(index, restaurant_id, question)
    assert result.found, result.why_not
    assert any(c.startswith(doc_id) for c in result.citations)


def test_unanswerable_question_is_not_found(index):
    result = ask(index, "R-VONK", "Does Zuivel Direct sell oat milk?")
    assert not result.found
