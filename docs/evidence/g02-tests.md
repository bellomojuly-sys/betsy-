# G02 evidence · tests (17 December 2026)

What G02 built, and how it was checked: automated tests in the cloud with fake models and offline
embeddings, and live runs on the owner's Mac with Ollama (section 3).

## 1. Automated tests (cloud, no Ollama)

`python -m pytest` on branch `claude/clever-keller-egcakz`, Python 3.13, LangGraph 1.3.4,
mcp 1.30.0, langchain-mcp-adapters 0.3.2, chromadb 1.5.9.

**137 passed, 9 skipped.** The 9 skipped tests are the live ones: they need the local models.

Every run starts the MCP server as a separate process (`tests/conftest.py`) and indexes the supplier
documents in a temporary folder with the offline hash embeddings.

| File | What it covers | Requirements |
|---|---|---|
| `test_mcp_server.py` | plain `mcp` client: handshake, `list_tools`, `call_tool`, `read_resource`; exact read-only tool list; host allowlist per user; no people data in tool results; one restaurant per connection; missing or unknown restaurant refused; only the server reads the profile files; search filtered per restaurant | FR-PRF-05, NFR-SEC-02 |
| `test_agent.py`, `test_approval.py` | the G01 agent and approval tests, now with profile and tools from the MCP server and the graph run with `ainvoke` | FR-ORD-01–04, FR-PRF-04, NFR-CTL-01 |
| `test_tools.py` | the tool logic as plain functions (moved from the G01 tools) | FR-ORD-01 |
| `test_rag.py` | chunking (one passage per bullet, line or table row; title in every passage; validity in price rows; nothing lost); index and search (3 passages best first, per restaurant, low score for unrelated questions, index built with another model refused) | FR-SUP-02, FR-SUP-03 |
| `test_supplier_qa.py` | answer with citation; below the threshold → not found without a model call; no citation or an invented citation → not found; passages sent as tagged data; DOC-07 injection stays inside its passage, no tools | FR-SUP-02, FR-SUP-03, NFR-SEC-01 |

**Found by the tests during the build:**
- Restaurant names in the comments of the new modules (FR-PRF-04 test). Removed.
- The first test embeddings (crc32, 512 positions) put three words of one question in the same
  positions as unrelated words, so DOC-02 came first for a question about Zuivel. Replaced by
  blake2b with 4096 positions. The hash embeddings only match words; the ranking by meaning is
  checked with the real model.

## 2. Manual checks in the cloud

- `python -m betsy.try_agent bistro-vonk SM-V04 SUP-ZUIVEL`: the server starts, the agent gets
  `['product_info', 'order_quantity', 'supplier_info']`; stops at the model step (no Ollama here).
- `BETSY_EMBED_MODEL=hash python -m betsy.ingest`: 52 passages indexed in 0.6 s.
- `python -m betsy.try_supplier_qa bistro-vonk "..."`: gets only `['search_supplier_docs']`;
  stops at the model step.
- After every script the server process is stopped (0 left running).

## 3. Live runs on the Mac (qwen2.5:7b + nomic-embed-text with Ollama, Python 3.14.7)

Run by the owner on 17 December 2026, around 14:30. Screenshots: Notion, Portfolio MA-AAI,
"Betsy — G02 live runs on the Mac (MCP server + supplier knowledge base)".

- `python -m betsy.ingest`: 52 passages indexed.
- `python -m betsy.try_supplier_qa bistro-vonk "What is the minimum order at Zuivel Direct?"`: gets only
  `search_supplier_docs`; passages DOC-08 #2 (0.813), #3 (0.809), #1 (0.800); answer in 5.4 s,
  "EUR 50 for restaurants", citation DOC-08 #2.
- `python -m pytest -s tests/test_agent_live.py tests/test_supplier_qa_live.py`: **5 passed, 1 failed** in 38.7 s.

**Order agent through MCP:** Bistro Vonk cream 6 and Café Kiem milk 20, ready in 3 model calls each,
as in G01. The tool results as MCP content blocks did not change the behaviour.

**Supplier questions (smoke checks):**

| Question | Best passages (score) | Result |
|---|---|---|
| Vonk: minimum order at Zuivel Direct? | DOC-08 #2 0.813, #3 0.809, #1 0.800 | ✅ EUR 50, DOC-08 #2 |
| Vonk: until when are Hendriks' meat prices fixed? | DOC-03 #2 0.804, #5 0.764, #1 0.755 | ✅ 31 March 2027, DOC-03 #2 |
| Kiem: when is the bakery closed at Christmas? | DOC-10 #4 0.659, DOC-09 #1 0.638, DOC-09 #5 0.613 | ❌ right passage first, model says "not found" |
| Vonk: does Zuivel Direct sell oat milk? (not in the documents) | DOC-08 #2 0.777, #3 0.759, #4 0.700 | ✅ "not found" (by the model) |

**What this shows:**
- Retrieval puts the passage with the answer first in every answerable question.
- The bakery miss is the model: probably "bakery" vs "Bakkerij" (Dutch) for a 7B model. A safe failure
  (nothing invented). Kept for the G03 model comparison; the test was not changed to pass.
- The threshold 0.5 filtered nothing: the unanswerable question (0.777) scored higher than the right
  bakery passage (0.659). A threshold can only catch off-topic questions; it is tuned in G03.

**Setup notes:** the venv had to be rebuilt (the folder had moved); `chromadb` needs `onnxruntime`,
which has no build for Python 3.15 yet, so the venv uses Python 3.14.

## 4. RAG run on the Mac, step by step (`python -m betsy.try_rag 1` … `5`)

Run by the owner on 17 December 2026, same models and index as section 3. Screenshots: Notion,
Portfolio MA-AAI, "Betsy — G02 RAG run on the Mac (supplier knowledge base, step by step)".
Section 3 shows the MCP side; this run shows what the knowledge base does between question and answer.

| Step | Result |
|---|---|
| 1. Chunking | DOC-08: 4 bullets -> 4 passages (DOC-08 #1–#4), title in front; 52 passages from 10 documents |
| 2. Embedding | 768 numbers per vector, both of length 1; cosine by hand 0.8126 = Chroma score 0.813 for DOC-08 #2 |
| 3. Search | same passages and scores as section 3; the right passage first in 3 of 3 answerable questions |
| 4. Filter | bakery question: Kiem gets DOC-10 #4 0.659 first; Vonk never gets DOC-10 (DOC-04 #3 0.577, DOC-03 #3 0.565, DOC-03 #4 0.559) |
| 5. Prompt and check | 5.1 shown, EUR 50, DOC-08 #2 (11.0 s); 5.2 shown, 31 March 2027, DOC-03 #2 (4.4 s); 5.3 not found, the model found no answer (2.1 s); 5.4 not found (4.2 s) |
| 5.5 Simulated replies (no model) | threshold 0.95 -> not found without a model call; citation DOC-99 #1 -> not shown; no citation -> not shown |
| 5.6 DOC-07 #6 | reaches the model only inside its `<passage>` tag; the model has no tools |

**What this adds to section 3:**
- The score is the cosine similarity: the vectors have length 1, and the value computed by hand is the
  one Chroma returns.
- The bakery miss repeats with the same passages: it is the model, not the search.
- Vonk's best passages for a question about Kiem's supplier score 0.56–0.58, above the 0.5 threshold:
  one more sign that the threshold only catches off-topic questions (tuned in G03).
- In 5.4 the model says "not found" but still lists three citations. The code checks `found` first,
  so nothing is shown.
