# 0005 · How to chunk supplier documents? Betsy's supplier knowledge base

- **Gate:** G02 MCP + RAG
- **Decision date:** 17 December 2026
- **Source of truth:** Notion, Portfolio MA-AAI, "[DL] How to chunk supplier documents? Betsy's supplier knowledge base"

## Context

FR-SUP-02: answers on agreements, price lists and lead times with a citation (0 answers without
citation). FR-SUP-03: "not found" when the documents do not contain the answer. The corpus is 10 mock
documents in `data/docs/`: 8 short bullet lists, 2 price tables, 80–130 words each. DOC-07 contains a
seeded prompt injection.

**Research question:** how should Betsy split, store and search the supplier documents so that every
answer points to the exact fact it comes from, a restaurant only sees its own documents, and an
unanswerable question gets "not found" instead of an invented answer?

## What makes a good decision here

- Precise citations: one fact, not a whole document.
- No fact without its context: a price is never shown without supplier and validity.
- Each restaurant sees only its documents.
- Safety in code: "not found" and the citation rule do not depend on the model obeying.
- Data stays local, and it fits the gate.

## Decision

| # | Question | Decision |
| --- | --- | --- |
| 1 | Chunking | One passage per bullet, line of text or table row; title in front of every passage; table rows as "Column: value" with the line that introduces the table (validity) |
| 2 | Metadata | doc ID, supplier, title, position, one flag per restaurant that uses the document |
| 3 | Filter per restaurant | In the search; the restaurant comes from the MCP connection |
| 4 | Embedding model | `nomic-embed-text` through Ollama, with its `search_document` / `search_query` prefixes |
| 5 | Vector store | `chromadb` directly, on disk in `.chroma/` (not committed), cosine distance |
| 6 | When to index | `python -m betsy.ingest`, again when a document changes |
| 7 | Where retrieval lives | Read-only MCP tool `search_supplier_docs`; the answer is a workflow (`betsy/supplier_qa.py`); the order agent does not get the tool |
| 8 | How many passages | 3 |
| 9 | When "not found" | Best score below a threshold → no model call; otherwise code turns an answer with no citation, or with a citation not among the passages, into "not found" |
| 10 | Answer format | Structured output: found, answer, citations ("DOC-08 #2") |
| 11 | Injection in documents | No tools in the answer step; passages inside tags as data; no filtering of lines |
| 12 | Validity of prices | In the text of every price row; the prompt asks to state it; no date filter yet |
| 13 | Answer model | The G01 local model, one line of configuration |
| 14 | Tests | Hash embeddings and a fake model in the cloud; live tests on the Mac |
| 15 | Scope | FR-SUP-01 moves to G04 (Supplier agent); the 15 + 3 question measure moves to G03 |

## Why

| Chunking option | Verdict |
| --- | --- |
| Whole document (10 passages) | ❌ a price table becomes one blurred vector; citation only "DOC-02" |
| By structure (52 passages) | ✅ one fact per passage, precise citations, title keeps the context |
| Fixed length with overlap | ❌ cuts bullets and table rows in half; meant for long documents |

- The documents are already made of one-fact lines, so splitting on that structure keeps each fact whole.
- The threshold avoids asking the model to guess; the code check catches an answer with no source or
  an invented one. Stricter than planned: one invented citation is enough for "not found".
- With a fourth tool on the server, least privilege is applied by the host: the order agent gets the 3
  order tools, the supplier questions only the search.

**Ethics question of the gate — what if a supplier document tells the AI what to do?** DOC-07 is
indexed like any other document; its instruction reaches the model only as data, and the answer step
has no tools. **Open point:** DOC-01 #1 names two people (mock data); a real deployment would remove
such lines before indexing.

## Does this hold up? (cloud and Mac, 17 December)

| Criterion | Verdict | Result |
| --- | --- | --- |
| Every line of every document is in a passage | ✅ | 52 passages, tested |
| A restaurant never finds another's documents | ✅ | Tested through MCP and on the index |
| 0 answers without a valid citation | ✅ | Code check, tested with a fake model |
| "Not found" below the threshold, no model call | 🟡 | Works in tests; live, 0.5 filtered nothing (unanswerable 0.777 vs right bakery passage 0.659). Tuned in G03 |
| ≥80% correct on 15 questions | 🟡 | G03, with the owner's questions |
| Live smoke test on the Mac | 🟡 | 3 of 4: the bakery Christmas closing was retrieved first, but the 7B model said "not found". Safe failure; G03 model comparison |

Evidence: `docs/evidence/g02-tests.md`.
