"""The RAG run for screenshots (betsy.try_rag): every step runs, with the offline index and a fake model."""

import os
from pathlib import Path

from betsy.rag import HashEmbeddings, SupplierIndex
from betsy.supplier_qa import SupplierAnswer
from betsy.try_rag import (
    step_chunking,
    step_embedding,
    step_filter,
    step_prompt_and_check,
    step_search,
)
from mcp_helpers import run_async


class FakeModel:
    """Answers the first passage it was given, with that passage as the citation."""

    async def ainvoke(self, messages):
        first = messages[1][1].split('<passage id="', 1)[1].split('"', 1)[0]
        return SupplierAnswer(found=True, answer="From the passage.", citations=[first])


def index() -> SupplierIndex:
    return SupplierIndex(HashEmbeddings(), "hash", Path(os.environ["BETSY_INDEX"]))


def test_steps_1_to_4_print_chunks_vectors_and_filtered_search(capsys):
    step_chunking()
    step_embedding(HashEmbeddings(), "hash", index())
    step_search(index())
    step_filter(index())
    out = capsys.readouterr().out
    assert "DOC-08 #4" in out and "52 passages from 10 documents" in out
    assert "Cosine similarity" in out
    vonk = out.split("R-VONK (search only")[1]
    assert "DOC-10" not in vonk  # the bakery document belongs to the other restaurant


def test_step_5_shows_the_prompt_the_reply_and_the_code_checks(capsys, monkeypatch):
    monkeypatch.setenv("BETSY_RAG_MIN_SCORE", "0.1")  # the offline scores are low: let the model be called
    run_async(step_prompt_and_check(index(), FakeModel(), "fake"))
    out = capsys.readouterr().out
    assert '<passage id="' in out and "Model reply" in out and "-> SHOWN" in out
    assert "model called: no" in out  # threshold 0.95: no model call
    assert "cited passages not given: ['DOC-99 #1']" in out
    assert "the answer has no citation" in out
    assert '<passage id="DOC-07 #6">' in out
