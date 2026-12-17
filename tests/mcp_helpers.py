"""Helpers for tests that run the agent through the MCP server."""

import asyncio
from functools import cache

from betsy.mcp_client import Restaurant, connect_sync


@cache
def restaurant(restaurant_id: str) -> Restaurant:
    """Profile and tools of one restaurant, from the MCP server (once per test run)."""
    return connect_sync(restaurant_id)


def run_async(coroutine):
    return asyncio.run(coroutine)
