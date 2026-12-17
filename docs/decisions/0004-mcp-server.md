# 0004 · MCP or plain tools? How is Betsy's MCP server built?

- **Gate:** G02 MCP + RAG
- **Decision date:** 17 December 2026
- **Source of truth:** Notion, Portfolio MA-AAI, "[DL] MCP or plain tools? How is Betsy's MCP server built?"

## Context

FR-PRF-05 says agents read the profile only through MCP, with 0 direct file reads in agent code;
NFR-SEC-02 says each agent has only the tools it needs. In G01 the agent received the profile
already loaded from the JSON file, and its three tools were Python functions in the same program.

**Research question:** how should the MCP server that serves the restaurant profile be built, so
that the agent never reads the data files itself, the model only sees what it needs, and the design
still makes sense if Betsy serves many restaurants?

## What makes a good decision here

- **One owner of the data:** only the server opens `data/profiles/`.
- **Least privilege:** the model gets only the tools and fields it needs for an order.
- **The G01 behaviour does not change:** G02 changes where the tools live, not what they do.
- **It would scale:** no process per restaurant in production.
- **It fits the gate:** nothing for future gates.

## Decision

| # | Question | Decision |
| --- | --- | --- |
| 1 | Which tools for the model? | Move the 3 G01 tools to the server as they are: `product_info`, `order_quantity`, `supplier_info` |
| 2 | Which resource for the graph code? | One resource with the whole profile, `profile://{restaurant_id}`, read by the plain Python nodes (check, cut-off, approvers) |
| 3 | What does "stock" mean on the server? | The server does not store stock: the count arrives in the message and is passed to the tools, as in G01. No database and no forecasting for now |
| 4 | One server per restaurant or one for all? | One shared server; the restaurant is fixed by the host when it connects (`X-Restaurant-Id` header), never chosen by the model |
| 5 | Transport | HTTP (streamable HTTP, on localhost, no deploy) |
| 6 | Sync or async agent? | Async: the graph runs with `ainvoke`; the check calls the MCP tool with `await` |
| 7 | Tool allowlist | The server exposes read-only tools only; a test asserts the exact list |
| 8 | What do tools return? | Only the fields an order needs; no names or contacts of people |

## Why

- **MCP or plain tools?** MCP is not needed to reuse tools: inside one Python program a module that
  every agent imports already does that (G01 had `make_tools`). MCP separates the owner of the data
  and tools from whoever uses them: one place that reads the profiles and checks access (restaurant
  header, read-only, other restaurant's data refused), open to any host that speaks MCP (Betsy,
  Claude Desktop, n8n in G05), and tools that hosts discover with `list_tools`. The cost is an extra
  process, network calls and async code. The server offers tools; which tools each agent gets is
  decided by the host, so least privilege still has to be applied per agent in G04 (NFR-SEC-02).
- **Tool vs resource (1, 2).** A tool is called by the model when it decides; a resource is read by
  the application when the code decides. The graph code needs the whole profile on every run, so for
  the code it is a resource. The model only needs pieces, so it gets small tools: it never sees people
  or autonomy rules, the quantity is still computed in code, and other suppliers are not noise.
- **No stock storage, no forecasting (3).** Betsy orders by par level from the last count, which is in
  the message. 12 of 14 respondents have no sales data, and "forecasting from till data" is out of
  scope. A database would also go against 0002 (no database in G00–G03). Kept as an idea for after V2.
- **One shared server over HTTP (4, 5).** One process per restaurant does not scale. With stdio each
  host starts its own server, so a shared server only makes sense over HTTP. The tool code does not
  depend on the transport.
- **Async (6).** MCP calls wait for another process, so the client is async.
- **Read-only and only order fields (7, 8).** Nothing on the server needs to write. The ethics rule of
  0002 says personal data never goes to the model.

**Ethics question of the gate — what may the model see?** Products, quantities, units, par levels and
supplier terms. Not the names, roles or channels of people, and not the autonomy settings: those stay
in the resource read by code.

**Limit:** the restaurant header is trusted, with no login. Acceptable on localhost with mock data;
in production it would be a verified token that maps to one restaurant.

## Does this hold up? (cloud and Mac, 17 December)

| Criterion | Verdict | Result |
| --- | --- | --- |
| 0 direct file reads in agent code (FR-PRF-05) | ✅ | Code scan test; it fails on the G01 code |
| Read-only tools, exact list (NFR-SEC-02) | ✅ | 4 tools, all read-only; host gives the order agent only its 3 |
| G01 tests still green | ✅ | Agent and approval tests run through MCP; 137 passed |
| No access to another restaurant's data | ✅ | Product, profile and documents refused, plain MCP client |
| Same behaviour with the real model | ✅ | Mac, qwen2.5:7b: cream 6 and milk 20, as in G01 |

**Changed during the build:** decision 7 became host + server: with the document search as a fourth
tool, the host hands out tools per user. **Cost seen:** the whole graph became async, and the tests
start the server as a separate process.

## Consequences

- `betsy/mcp_server.py` is the only module that reads the profiles; `betsy/mcp_client.py` is the host side.
- The agent and the scripts are async; the scripts and the tests start the server as a separate process.
- Next: the RAG decisions for the supplier documents (G02 block B).
