"""One MCP server for the whole test run, started as a separate process (G02).

Tests reach it like Betsy does: through `betsy.mcp_client`, which reads BETSY_MCP_URL.
The supplier documents are indexed in a temporary folder with the offline hash embeddings,
so no test needs Ollama (the live tests use the real model).
"""

import os

import pytest

from betsy.mcp_client import running_server
from betsy.rag import HashEmbeddings, build_index, load_passages


@pytest.fixture(scope="session", autouse=True)
def mcp_server(tmp_path_factory):
    index = tmp_path_factory.mktemp("chroma")
    build_index(load_passages(), HashEmbeddings(), "hash", index)
    os.environ["BETSY_EMBED_MODEL"] = "hash"
    os.environ["BETSY_INDEX"] = str(index)
    with running_server() as url:
        os.environ["BETSY_MCP_URL"] = url
        yield url
