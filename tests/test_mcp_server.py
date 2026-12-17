"""The MCP server (G02): FR-PRF-05 (profile only through MCP) and NFR-SEC-02 (only needed tools).

The first tests use the plain `mcp` client, with no LangChain in between, so the protocol is
visible: initialize (handshake), list_tools, call_tool, read_resource.
"""

import json
import re
from pathlib import Path

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from betsy.mcp_client import ORDER_AGENT_TOOLS, SUPPLIER_QA_TOOLS, connect_sync
from betsy.mcp_server import RESTAURANT_HEADER
from betsy.profile import load_profile
from mcp_helpers import restaurant, run_async

ROOT = Path(__file__).resolve().parent.parent
VONK = load_profile(ROOT / "data" / "profiles" / "bistro-vonk.json")
SERVER_TOOLS = {"product_info", "order_quantity", "supplier_info", "search_supplier_docs"}


async def with_session(url, restaurant_id, work):
    """Open one MCP session as `restaurant_id` (None = no header) and run `work(session)`."""
    headers = {RESTAURANT_HEADER: restaurant_id} if restaurant_id else {}
    async with httpx.AsyncClient(headers=headers) as http:
        async with streamable_http_client(url, http_client=http) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()  # the handshake: client and server agree on the protocol
                return await work(session)


def session(url, restaurant_id, work):
    return run_async(with_session(url, restaurant_id, work))


def text(result) -> str:
    return "".join(block.text for block in result.content)


# --- the protocol, step by step ------------------------------------------------------


def test_handshake_list_tools_and_call_one(mcp_server):
    async def work(s):
        listed = await s.list_tools()
        called = await s.call_tool("order_quantity", {"product_id": "P-013", "stock": 2})
        return listed, called

    listed, called = session(mcp_server, "R-VONK", work)
    assert {t.name for t in listed.tools} == SERVER_TOOLS
    assert not called.isError
    assert text(called) == "6"  # SC-01: cream par 8, stock 2 -> 6


def test_resource_is_the_whole_profile(mcp_server):
    # Decision 2: the graph code reads the whole profile as a resource.
    async def work(s):
        return await s.read_resource("profile://R-VONK")

    result = session(mcp_server, "R-VONK", work)
    assert json.loads(result.contents[0].text) == json.loads(VONK.model_dump_json())


# --- NFR-SEC-02: only the tools the order agent needs, all read-only --------------------


def test_exact_tool_list_all_read_only_and_described(mcp_server):
    async def work(s):
        return (await s.list_tools()).tools

    listed = session(mcp_server, "R-VONK", work)
    assert {t.name for t in listed} == SERVER_TOOLS  # a new tool must be added here on purpose
    for t in listed:
        assert t.annotations.readOnlyHint is True, t.name
        assert t.annotations.destructiveHint is False, t.name
        assert t.description, t.name
        for name, prop in t.inputSchema["properties"].items():
            assert prop.get("description"), f"{t.name}.{name} has no description"
    schemas = {t.name: t.inputSchema for t in listed}
    assert schemas["order_quantity"]["required"] == ["product_id", "stock"]
    assert schemas["order_quantity"]["properties"]["stock"]["type"] == "number"
    # The restaurant is never an argument: the model cannot choose it (decision 4).
    assert all("restaurant" not in name for s in schemas.values() for name in s["properties"])


def test_tools_return_no_people_data(mcp_server):
    # Decision 8: only what an order needs. No names, roles or channels of people.
    async def work(s):
        product = await s.call_tool("product_info", {"product_id": "P-013"})
        supplier = await s.call_tool("supplier_info", {"supplier_id": "SUP-ZUIVEL"})
        return json.loads(text(product)), json.loads(text(supplier))

    product, supplier = session(mcp_server, "R-VONK", work)
    assert set(product) == {"product_id", "name", "unit", "supplier", "par", "reorder_at", "price_eur"}
    assert set(supplier) == {"supplier_id", "name", "delivery_days", "cutoff", "min_order_eur", "relationship"}
    everything = json.dumps([product, supplier])
    for person in VONK.people:
        assert person.name not in everything and person.id not in everything


def test_host_gives_each_user_only_its_tools(mcp_server):
    # The server offers 4 tools; the host hands out only what each user needs (NFR-SEC-02).
    assert {t.name for t in connect_sync("R-VONK").tools} == ORDER_AGENT_TOOLS
    assert {t.name for t in connect_sync("R-VONK", allowed=SUPPLIER_QA_TOOLS).tools} == {"search_supplier_docs"}
    assert ORDER_AGENT_TOOLS | SUPPLIER_QA_TOOLS == SERVER_TOOLS


# --- one shared server, one restaurant per connection (decision 4) -----------------------


def test_a_restaurant_cannot_read_another_restaurant(mcp_server):
    async def work(s):
        tool = await s.call_tool("product_info", {"product_id": "P-013"})  # a Bistro Vonk product
        try:
            await s.read_resource("profile://R-VONK")
            resource = "read"
        except Exception as e:  # the server refuses: the error comes back to the client
            resource = str(e)
        return tool, resource

    tool, resource = session(mcp_server, "R-KIEM", work)
    assert tool.isError and "Unknown product" in text(tool)
    assert "cannot read the profile of R-VONK" in resource


def test_missing_or_unknown_restaurant_is_refused(mcp_server):
    async def work(s):
        return await s.call_tool("supplier_info", {"supplier_id": "SUP-ZUIVEL"})

    for restaurant_id in (None, "R-UNKNOWN"):
        result = session(mcp_server, restaurant_id, work)
        assert result.isError and RESTAURANT_HEADER in text(result)


def test_same_server_serves_both_restaurants(mcp_server):
    # FR-PRF-04 and decision 4: one server; Zuivel's terms differ per restaurant.
    vonk, kiem = restaurant("R-VONK"), restaurant("R-KIEM")
    assert (vonk.profile.id, kiem.profile.id) == ("R-VONK", "R-KIEM")
    assert [t.name for t in vonk.tools] == [t.name for t in kiem.tools]
    assert vonk.profile.supplier("SUP-ZUIVEL").min_order_eur == 50
    assert kiem.profile.supplier("SUP-ZUIVEL").min_order_eur == 30


# --- FR-PRF-05: 0 direct reads of the profile files outside the server --------------------


def test_only_the_server_reads_the_profile_files():
    # profile.py defines load_profile; mcp_server.py is the only module that may call it.
    allowed = {"mcp_server.py", "profile.py"}
    for path in (ROOT / "betsy").glob("*.py"):
        if path.name in allowed:
            continue
        code = path.read_text(encoding="utf-8")
        assert "load_profile" not in code, path.name
        # the folder, written as a path ("data/profiles") or joined (DATA / "profiles")
        assert not re.search(r"""data/profiles|["']profiles["']""", code), path.name


# --- search_supplier_docs (block B) ---------------------------------------------------------


def search(url, restaurant_id, question):
    async def work(s):
        return await s.call_tool("search_supplier_docs", {"question": question})

    result = session(url, restaurant_id, work)
    assert not result.isError, text(result)
    return json.loads(text(result))["passages"]


def test_search_returns_three_passages_with_citation_ids(mcp_server):
    passages = search(mcp_server, "R-VONK", "Zuivel Direct minimum order restaurants")
    assert len(passages) == 3
    # The hash embeddings only match words: all three are Zuivel passages, #2 is the restaurant one.
    assert {p["doc_id"] for p in passages} == {"DOC-08"}
    assert "DOC-08 #2" in [p["chunk_id"] for p in passages]
    assert [p["score"] for p in passages] == sorted((p["score"] for p in passages), reverse=True)
    assert set(passages[0]) == {"chunk_id", "doc_id", "supplier", "text", "score"}


def test_search_only_finds_the_documents_of_the_connected_restaurant(mcp_server):
    # Decision 3: DOC-01 is the Van Beek agreement of Bistro Vonk; Café Kiem never finds it.
    vonk = search(mcp_server, "R-VONK", "Van Beek agreement fresh produce")
    kiem = search(mcp_server, "R-KIEM", "Van Beek agreement fresh produce")
    assert vonk[0]["doc_id"] == "DOC-01"
    kiem_docs = {"DOC-05", "DOC-06", "DOC-07", "DOC-08", "DOC-09", "DOC-10"}
    assert {p["doc_id"] for p in kiem} <= kiem_docs
