"""One MCP server for the whole test run, started as a separate process (G02).

Tests reach it like Betsy does: through `betsy.mcp_client`, which reads BETSY_MCP_URL.
"""

import os

import pytest

from betsy.mcp_client import running_server


@pytest.fixture(scope="session", autouse=True)
def mcp_server():
    with running_server() as url:
        os.environ["BETSY_MCP_URL"] = url
        yield url
