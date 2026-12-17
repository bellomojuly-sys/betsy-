# 0002 · Which stack does Betsy start with?

- **Gate:** G00 Foundations
- **Decision date:** 30 November 2026
- **Source of truth:** Notion, Portfolio MA-AAI, "[DL] Which stack does Betsy start with?"

## Context

G01 (1–5 Dec) builds the first agent. Without a stack nothing can be written, and the stack also decides
how fair the G04 comparison "team vs single agent" will be. Constraints: one developer, at most 12 hours
a week. Lesson from Dani: an 11-agent architecture I could not control.

**Research question:** which language and agent framework let me build one agent in G01 and a team of
agents in G04, with human approval, tracing and MCP, inside 12 hours a week, while still letting me see
how the orchestration works?

## What makes a good decision here

- **Same framework for the single agent and the team**, so the G04 comparison changes one variable only.
- **Human approval is built in:** the run can pause, wait for approve / edit / reject and resume.
- **Every step is visible in a trace.**
- **The model is one line of configuration** (G03 model comparison).
- **MCP tools can be plugged in** (G02).
- **Learning cost fits the plan:** the G01 build fits in its 4.5 build hours.

## Options

| Option | Same framework 1 → team | Approval built in | Trace per step | Model as config | MCP | Learning cost |
| --- | --- | --- | --- | --- | --- | --- |
| Plain Python, own loop | ✅ | ❌ own state machine | 🟡 own trace | ✅ | 🟡 own adapter | Low for one agent, high for a team |
| LangGraph | ✅ | ✅ interrupt + resume | ✅ nodes and state | ✅ | ✅ adapters exist | Medium–high |
| CrewAI | ✅ | 🟡 less control over the pause | 🟡 roles hide hand-offs | ✅ | ✅ | Low |
| Hybrid LangGraph + CrewAI | ❌ two ways of handling state | 🟡 | 🟡 | ✅ | ✅ | Highest |

## Decision

Betsy is written in **Python** with **LangGraph** as the only orchestration framework, from the single
agent in G01 to the team in G04. CrewAI is tested in a 2–3 hour spike in G04 that confirms or revises
this decision.

**Rest of the stack** (follows from the criteria): pydantic for structured output and the restaurant
profile model; pytest; restaurant profiles as JSON in `data/profiles/` (configuration as data);
`.env` for keys; no database, no deploy, no container in G00–G03. The model per agent is decided in G03.

## Why

- A hand-written agent loop was already built in Dani 2.0; a framework is the part not yet learned.
- The hybrid fails the first criterion; CrewAI is a reason to test, not to put in the stack.
- LangGraph shows the orchestration explicitly (nodes, edges, shared state), which is the learning goal.
- The strongest argument is fairness of measurement: the framework must stay the same so the
  team-vs-single-agent result means something.

**Ethics question of the gate:** personal data of staff and supplier contacts, bank details on invoices
and anything about guests never go to an external model. Products, quantities, prices and agreement
rules can. Betsy runs on mock data only; where the model runs becomes a criterion in the G03 model choice.

**Risk:** LangGraph may be too verbose for simple steps. Mitigation: simple steps stay plain Python
functions inside a node. If the G01 build overruns by more than 2 hours, build the small version (one
supplier) and record it here.

## Consequences

- G01 starts with a fixed stack.
- To verify: approval without custom state code (G01), trace per step (G01/G03), model as configuration
  (G03), MCP (G02), G01 build within 4.5 h.

## Update · 1 December 2026 (start of G01)

- **Package manager: pip** with a virtual environment and `pyproject.toml`, because it is already
  installed. Trade-off accepted: no lockfile, so versions are pinned with lower bounds only.
- **Model for G01: a local model through Ollama** (free, runs on the owner's computer, no restaurant data
  leaves the machine). The model stays one line of configuration; the comparison between models is done
  in G03 as planned, and decides whether Ollama stays.

## Update · 8 December 2026 (end of G01)

- **G01 build time: about 6 hours**, against the 4.5 planned (1.5 hours over).
- **Small version:** on 7 December the owner chose to build for one supplier only (Zuivel Direct),
  as foreseen in the risk above.
- **Verified in G01:** approval without hand-written state code (`interrupt()` + checkpointer).
  Still to verify: trace per step (G03), model as configuration (G03), MCP (G02).

## Update · 17 December 2026 (G02 design)

- **MCP library:** the official Python SDK `mcp` (FastMCP) for the server, `langchain-mcp-adapters`
  to give the MCP tools to the LangGraph agent. A test uses the plain `mcp` client so the protocol
  (initialize, list tools, call tool, read resource) stays visible.
- **MCP transport:** HTTP on localhost, no deploy. One shared server for all restaurants only makes
  sense over HTTP.
- **Embeddings and vector store (RAG):** a local embedding model through Ollama, vectors in Chroma.
  Data stays on the Mac, as with the G01 model.
- **Database:** still none for stock or history. The original "no database in G00–G03" now has one
  exception, Chroma, a vector store on disk used only for the supplier documents.
- Details of the MCP server: [0004](0004-mcp-server.md).
- **Python version (17 December):** `chromadb` needs `onnxruntime`, which has no build for Python 3.15
  yet. The venv on the Mac uses Python 3.14; the cloud uses 3.13.
