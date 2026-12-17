# betsy-
Multi-agent procurement system for restaurants (Fontys MA-AAI personal project)

Betsy is an AI procurement team for small independent restaurants: it helps decide what to buy,
from whom and when, and checks the invoices afterwards.

The project is built one gate at a time. See [docs/ROADMAP.md](docs/ROADMAP.md) for the gates and
their progress.

## Current gate: G02 MCP + RAG

G01 built one agent, written in Python with LangGraph, that reads a stock message, proposes an
order per supplier with a reason, and waits for the owner to approve, edit or reject it.

G02 puts the restaurant profiles behind an MCP server (`betsy/mcp_server.py`): the agent gets
the profile and its tools from the server and never reads the files itself. It also adds a
supplier knowledge base: the documents in `data/docs/` are chunked, embedded with a local model
and stored in Chroma; questions about suppliers are answered with a citation, or "not found".

```
betsy/           the agent code
tests/           pytest tests
docs/
  ROADMAP.md     gates and sub-phases (checklist)
  decisions/     Decision Log entries
data/            mock restaurant profiles, events, supplier documents, scenarios
```

## Setup (once)

Needs Python 3.11 to 3.14 (Chroma needs `onnxruntime`, which has no build for 3.15 yet).

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Run the tests

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pytest
```

Tests that need the real model are skipped until a model is configured (see below).

## Local model (Ollama)

1. Install Ollama from ollama.com and start it.
2. Download a model: `ollama pull <model>`.
3. Create a file `.env` in the repository root (it is not committed) with one line:

   ```
   BETSY_MODEL=<model>
   ```

4. Try the stock parser or the order agent on a mock message. Both start the MCP server as a
   separate process and stop it at the end:

   ```bash
   python -m betsy.try_parser bistro-vonk SM-V01
   python -m betsy.try_agent bistro-vonk SM-V04 SUP-ZUIVEL
   ```

5. Supplier questions: pull the embedding model, build the index once, then ask.

   ```bash
   ollama pull nomic-embed-text
   python -m betsy.ingest
   python -m betsy.try_supplier_qa bistro-vonk "What is the minimum order at Zuivel Direct?"
   ```

   The answer comes with its citations (`DOC-08 #2`), or "not found". The scores printed help
   tune the threshold: `BETSY_RAG_MIN_SCORE=0.5` in `.env` (0.5 is a first guess).

   To see every step of the knowledge base (chunking, embedding, search, restaurant filter,
   prompt and code checks) on the four G02 smoke questions, one step per screen:

   ```bash
   python -m betsy.try_rag 1
   python -m betsy.try_rag 2
   python -m betsy.try_rag 3
   python -m betsy.try_rag 4
   python -m betsy.try_rag 5
   ```

6. Run all tests, including the ones with the real model (`-s` prints the results):

   ```bash
   python -m pytest -s
   ```

## MCP server

The scripts and the tests start the server themselves. To run it on its own (one server for
every restaurant):

```bash
python -m betsy.mcp_server                 # http://127.0.0.1:8765/mcp
BETSY_MCP_URL=http://127.0.0.1:8765/mcp python -m betsy.try_agent bistro-vonk SM-V04 SUP-ZUIVEL
```

With `BETSY_MCP_URL` set, Betsy uses that server instead of starting one.
