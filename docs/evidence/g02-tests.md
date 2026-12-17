# G02 evidence · tests (17 December 2026)

What G02 built, and how it was checked: automated tests in the cloud with fake models and offline
embeddings. Live runs on the owner's Mac with Ollama are still to do (section 3).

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

## 3. Live runs on the Mac (to do)

```bash
pip install -e ".[dev]"
ollama pull nomic-embed-text
python -m betsy.try_agent bistro-vonk SM-V04 SUP-ZUIVEL
python -m betsy.ingest
python -m betsy.try_supplier_qa bistro-vonk "What is the minimum order at Zuivel Direct?"
python -m pytest -s tests/test_agent_live.py tests/test_supplier_qa_live.py
```

To record: whether the order agent still proposes cream 6 with tool results as MCP content blocks;
the scores of the passages (to tune `BETSY_RAG_MIN_SCORE`, first guess 0.5); whether the three
smoke questions cite the right document and the unanswerable one gets "not found".
