"""MCP server for the Cotopaxi support agent.

Exposes the agent's three deterministic tools over the Model Context
Protocol (stdio transport), so any MCP client — Claude Desktop, the
MCP Inspector, another agent — can look up real Cotopaxi orders,
products and policies without going through the FastAPI service:

- ``lookup_order`` — order status, items, total, tracking (from
  ``data/orders.json``).
- ``search_policy`` — BM25 over the shop docs (returns, shipping, FAQ,
  products).
- ``get_product_info`` — price / availability / description from the
  real catalog (``data/products.json``).

No LLM is involved and no API key is needed: the facts come from the
same shop data the LangGraph agent uses, so the answers are identical
to the agent's tool calls.

Run it
-------
::

    pip install -r requirements.txt
    python mcp_server.py            # stdio, for Claude Desktop / Inspector
    mcp dev mcp_server.py           # opens the MCP Inspector in a browser

Claude Desktop config (``claude_desktop_config.json``)::

    {
      "mcpServers": {
        "cotopaxi-support": {
          "command": "<path to venv>/bin/python",
          "args": ["/absolute/path/to/mcp_server.py"]
        }
      }
    }

``DATA_DIR`` / ``DOCS_DIR`` env vars point at the data and docs
folders, same as the FastAPI service (defaults ``./data``, ``./docs``).
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from app.retriever import BM25Retriever, chunk_documents, load_documents
from app.shopdata import ShopData, order_summary_text, product_summary_text

load_dotenv()

mcp = FastMCP("cotopaxi-support")

# Defaults resolve against this file, not the cwd — Claude Desktop
# spawns the server from an arbitrary working directory.
_ROOT = Path(__file__).resolve().parent
_shop = ShopData(os.getenv("DATA_DIR", str(_ROOT / "data")))
_retriever = BM25Retriever(
    chunk_documents(load_documents(os.getenv("DOCS_DIR", str(_ROOT / "docs"))))
)


@mcp.tool()
def lookup_order(order_id: str) -> str:
    """Look up a customer order by its number, e.g. '1002'.

    Returns the order status, items, total, tracking number and
    estimated delivery — or that the order was not found.
    """
    order = _shop.get_order(order_id.strip().lstrip("#"))
    if order is None:
        return (
            f"Order #{order_id} was not found in the shop records. "
            "Ask the customer to double-check the order number from "
            "their confirmation email."
        )
    return order_summary_text(order)


@mcp.tool()
def search_policy(query: str) -> str:
    """Search the shop's policy documents (returns, shipping, FAQ,
    product catalog) for a question.

    Returns the most relevant passages with their source file.
    Use this for returns, refunds, shipping times, warranties and
    product questions. Quote the passage, do not paraphrase numbers.
    """
    snippets = _retriever.search(query, top_k=3)
    if not snippets:
        return (
            "No policy document covers this question. Say so plainly "
            "and point the customer to the contact form on cotopaxi.com."
        )
    return "\n\n".join(
        f"[{s['source']} chunk {s['chunk']}]\n{s['text']}" for s in snippets
    )


@mcp.tool()
def get_product_info(query: str) -> str:
    """Look up a product by name (or part of it) in the shop catalog.

    Returns price, availability and description.
    """
    found = _shop.find_products(query)
    if not found:
        return (
            f"No product matching {query!r} was found in the catalog. "
            "Say so and offer to help with something else."
        )
    return "\n\n".join(product_summary_text(p) for p in found)


if __name__ == "__main__":
    mcp.run()
