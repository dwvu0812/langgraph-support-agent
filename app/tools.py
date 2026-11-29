"""Tools the agent can call.

Three tools, all deterministic — the LLM decides *when* to call them,
but the *facts* they return come from the shop data, never from the
model:

- ``lookup_order`` — the order record, straight from ``data/orders.json``.
- ``search_policy`` — BM25 over the shop docs (returns, shipping, FAQ,
  products). This is the retrieval leg of the agent.
- ``get_product_info`` — price / availability / description from the catalog.

The graph calls the first two *deterministically* from the triage
result (fast, reliable), and the draft LLM can call any of the three
again through the standard LangGraph ReAct loop when it needs a fact
the pre-fetch did not cover.
"""

from __future__ import annotations

from langchain_core.tools import tool

from .retriever import BM25Retriever
from .shopdata import ShopData, order_summary_text, product_summary_text


def make_tools(shop: ShopData, retriever: BM25Retriever) -> list:
    """Build the tool functions bound to this shop's data."""

    @tool
    def lookup_order(order_id: str) -> str:
        """Look up a customer order by its number, e.g. '1002'.

        Returns the order status, items, total, tracking number and
        estimated delivery — or that the order was not found.
        Use this whenever the customer asks where their order is.
        """
        order = shop.get_order(order_id.strip().lstrip("#"))
        if order is None:
            return (
                f"Order #{order_id} was not found in the shop records. "
                "Ask the customer to double-check the order number from "
                "their confirmation email."
            )
        return order_summary_text(order)

    @tool
    def search_policy(query: str) -> str:
        """Search the shop's policy documents (returns, shipping, FAQ,
        product catalog) for the customer's question.

        Returns the most relevant passages with their source file.
        Use this for returns, refunds, shipping times, warranties and
        product questions. Quote the passage, do not paraphrase numbers.
        """
        snippets = retriever.search(query, top_k=3)
        if not snippets:
            return (
                "No policy document covers this question. Say so plainly "
                "and point the customer to the contact form on "
                "cotopaxi.com."
            )
        return "\n\n".join(
            f"[{s['source']} chunk {s['chunk']}]\n{s['text']}" for s in snippets
        )

    @tool
    def get_product_info(query: str) -> str:
        """Look up a product by name (or part of it) in the shop catalog.

        Returns price, availability and description. Use this when the
        customer asks about a specific product's price, availability
        or details.
        """
        found = shop.find_products(query)
        if not found:
            return (
                f"No product matching {query!r} was found in the catalog. "
                "Say so and offer to help with something else."
            )
        return "\n\n".join(product_summary_text(p) for p in found)

    return [lookup_order, search_policy, get_product_info]
