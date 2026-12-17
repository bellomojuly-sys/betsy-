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
