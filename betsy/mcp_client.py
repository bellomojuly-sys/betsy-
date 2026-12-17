"""Host side of MCP (G02): how Betsy's code reaches the MCP server.

    connect(restaurant_id) -> Restaurant(profile, tools)

- profile: read from the resource profile://{restaurant_id}, for the plain Python code of the graph.
- tools: the server's tools as LangChain tools (langchain-mcp-adapters), for the model.
  Only the tools on the allowlist of who is connecting: the order agent never gets the
  document search, the supplier questions get nothing else (least privilege, NFR-SEC-02).

The restaurant is fixed here, in the X-Restaurant-Id header of the connection, never by the
model (G02 decision 4). MCP tools are async: they wait for another process, so the agent is
run with `ainvoke` (decision 6). Calling them with plain `invoke` raises NotImplementedError.

`running_server()` starts the server as a separate process, for scripts and tests. If
BETSY_MCP_URL is set, Betsy uses the server already running at that address instead.
"""

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from betsy.mcp_server import DEFAULT_PORT, RESTAURANT_HEADER
from betsy.profile import Profile


ORDER_AGENT_TOOLS = frozenset({"product_info", "order_quantity", "supplier_info"})
SUPPLIER_QA_TOOLS = frozenset({"search_supplier_docs"})


def server_url() -> str:
    return os.environ.get("BETSY_MCP_URL", f"http://127.0.0.1:{DEFAULT_PORT}/mcp")


@dataclass
class Restaurant:
    profile: Profile
    tools: list[BaseTool]


def client_for(restaurant_id: str, url: str | None = None) -> MultiServerMCPClient:
    return MultiServerMCPClient(
        {
            "betsy": {
                "transport": "streamable_http",
                "url": url or server_url(),
                "headers": {RESTAURANT_HEADER: restaurant_id},
            }
        }
    )


async def connect(
    restaurant_id: str, url: str | None = None, allowed: frozenset[str] = ORDER_AGENT_TOOLS
) -> Restaurant:
    """The profile and the allowed tools of one restaurant, both through the MCP server."""
    client = client_for(restaurant_id, url)
    tools = [t for t in await client.get_tools(server_name="betsy") if t.name in allowed]
    async with client.session("betsy") as session:
        result = await session.read_resource(f"profile://{restaurant_id}")
    profile = Profile.model_validate_json(result.contents[0].text)
    return Restaurant(profile, tools)


def connect_sync(
    restaurant_id: str, url: str | None = None, allowed: frozenset[str] = ORDER_AGENT_TOOLS
) -> Restaurant:
    """`connect` for code that is not async (tests, scripts)."""
    return asyncio.run(connect(restaurant_id, url, allowed))


def tool_value(output):
    """The value an MCP tool returned, from the content blocks the adapter gives back.

    order_quantity -> 6, product_info -> {"name": ..., ...}.
    """
    if isinstance(output, list):
        output = "".join(block.get("text", "") for block in output if isinstance(block, dict))
    try:
        return json.loads(output)
    except (TypeError, ValueError):
        return output


@contextmanager
def running_server(port: int | None = None, timeout: float = 20.0):
    """Start the MCP server as a separate process, yield its URL, stop it at the end.

    If BETSY_MCP_URL is set, nothing is started: that server is used.
    """
    if "BETSY_MCP_URL" in os.environ:
        yield os.environ["BETSY_MCP_URL"]
        return
    port = port or free_port()
    process = subprocess.Popen([sys.executable, "-m", "betsy.mcp_server", "--port", str(port)])
    try:
        deadline = time.monotonic() + timeout
        while not port_open(port):
            if process.poll() is not None:
                raise RuntimeError(f"The MCP server stopped at start (exit code {process.returncode}).")
            if time.monotonic() > deadline:
                raise RuntimeError(f"The MCP server did not start within {timeout:.0f} s.")
            time.sleep(0.1)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0
