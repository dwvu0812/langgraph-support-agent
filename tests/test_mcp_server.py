"""Tests for the MCP server (mcp_server.py).

The three tools are the same deterministic lookups the LangGraph
agent uses, so every assertion is against the real Cotopaxi data —
no LLM, no API key. The stdio test is the real proof: it spawns the
server as a subprocess and talks to it over the MCP protocol, the
same transport Claude Desktop and the MCP Inspector use.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

import mcp_server
from mcp_server import get_product_info, lookup_order, mcp, search_policy

ROOT = Path(__file__).resolve().parent.parent


def test_server_exposes_exactly_three_tools():
    tools = asyncio.run(mcp.list_tools())
    assert sorted(t.name for t in tools) == [
        "get_product_info",
        "lookup_order",
        "search_policy",
    ]


def test_lookup_order_returns_real_order():
    result = lookup_order("1002")
    assert "Tasra 26L" in result
    assert "161.25" not in result  # total stays private, see public_order_view
    assert "784512369014" in result  # FedEx tracking


def test_lookup_order_not_found():
    assert "was not found" in lookup_order("9999")


def test_search_policy_returns_real_policy():
    result = search_policy("returns")
    assert "returns.md" in result
    assert "$6" in result  # the real return shipping fee


def test_get_product_info_returns_real_product():
    # find_products matches when the query *contains* the product name.
    result = get_product_info("How much is the Allpa 35L Travel Pack?")
    assert "Allpa 35L Travel Pack" in result
    assert "$" in result


def test_get_product_info_not_found():
    assert "No product matching" in get_product_info("zzz-no-such-product")


def test_stdio_end_to_end():
    """Spawn the server over stdio and call a tool via MCP protocol."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def _run() -> str:
        params = StdioServerParameters(
            command=sys.executable,
            args=["mcp_server.py"],
            cwd=str(ROOT),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                assert sorted(t.name for t in listed.tools) == [
                    "get_product_info",
                    "lookup_order",
                    "search_policy",
                ]
                result = await session.call_tool(
                    "lookup_order", {"order_id": "1002"}
                )
                assert result.content, "tool returned no content"
                return result.content[0].text

    text = asyncio.run(_run())
    assert "Tasra 26L" in text
    assert "161.25" not in text
