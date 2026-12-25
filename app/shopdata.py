"""Shop data: the source of truth for orders and products.

The product catalog and policy docs are REAL Cotopaxi data, fetched
2026-11-28 from the public storefront (https://www.cotopaxi.com —
see ``data/real-source/SOURCE.md`` for the fetch). The orders in
``data/orders.json`` are TEST orders only: real Cotopaxi products at
real prices, but fictional customers, dates, carriers and tracking
numbers (every order carries ``"test_order": true``). In a real
Shopify install these records come from the Shopify Admin API — this
repo never claims a live Shopify connection. The LLM never invents an
order status, a tracking number, or a price: every one of those facts
comes from here.

Stock: Shopify's public catalog does not publish inventory counts,
so products carry only ``in_stock`` (bool), never an invented
quantity.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_ORDER_PATTERNS = [
    re.compile(r"#(\d{3,})"),
    re.compile(r"\border\s*#?\s*(\d{3,})", re.IGNORECASE),
]


def extract_order_id(text: str) -> str | None:
    """Return the order id mentioned in the text, if any."""
    for pattern in _ORDER_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1)
    return None


class ShopData:
    """Orders + products loaded from ``data/*.json`` (cached in memory)."""

    def __init__(self, data_dir: str | Path) -> None:
        base = Path(data_dir)
        products = self._load_json(base / "products.json")
        orders = self._load_json(base / "orders.json")
        self.shop: dict[str, Any] = products.get("shop", {})
        self.products: list[dict[str, Any]] = products.get("products", [])
        self.orders: dict[str, dict[str, Any]] = {
            o["id"]: o for o in orders.get("orders", [])
        }

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def get_order(self, order_id: str | None) -> dict[str, Any] | None:
        if order_id is None:
            return None
        return self.orders.get(str(order_id))

    def find_products(self, text: str) -> list[dict[str, Any]]:
        """Products whose name (or its first three words) appears in text.

        Exact full-name matches rank before short-name matches: two
        products can share a three-word prefix ("Coraza Suitcase -"
        is the start of both the Carry On and the Medium Checked), and
        without this the earlier catalog entry wins even when the
        question names the other product exactly.
        """
        haystack = text.lower()
        exact: list[dict[str, Any]] = []
        short: list[dict[str, Any]] = []
        for product in self.products:
            name = product["name"].lower()
            if name in haystack:
                exact.append(product)
            elif " ".join(name.split()[:3]) in haystack:
                short.append(product)
        return (exact + short)[:3]


_STATUS_TEXT = {
    "processing": "is being prepared",
    "shipped": "has shipped",
    "out_for_delivery": "is out for delivery today",
    "delivered": "was delivered",
    "cancelled": "was cancelled",
}


def order_summary_text(order: dict[str, Any]) -> str:
    """Deterministic order summary, built from the record only.

    Used both by the lookup tool and by the draft prompt, so the model
    repeats these facts instead of inventing its own.
    """
    items = ", ".join(
        f"{i['qty']}x {i['name']}" for i in order.get("items", [])
    )
    status = order.get("status", "unknown")
    parts = [f"Order #{order['id']} ({items}) {_STATUS_TEXT.get(status, status)}."]
    if status == "delivered" and order.get("delivered_date"):
        parts.append(f"It was delivered on {order['delivered_date']}.")
    if status in ("shipped", "out_for_delivery", "processing") and order.get(
        "estimated_delivery"
    ):
        parts.append(f"Estimated delivery: {order['estimated_delivery']}.")
    if order.get("tracking_number") and order.get("carrier"):
        parts.append(
            f"Tracking: {order['carrier']} {order['tracking_number']}."
        )
    if status == "cancelled":
        parts.append(
            "If this was a mistake, contact Cotopaxi through the "
            "contact form on cotopaxi.com and we will help you place "
            "the order again."
        )
    # No total (and no customer name): order ids are sequential and
    # nothing here verifies the caller owns the order, so the summary
    # carries only what "where is my order?" needs. Same rule the
    # sibling shopify-support-agent public order view follows.
    return " ".join(parts)


_PRIVATE_ORDER_FIELDS = ("customer", "total", "test_order")


def public_order_view(order: dict[str, Any]) -> dict[str, Any]:
    """The unauthenticated view of an order record.

    ``GET /orders/{id}`` and ``TicketResponse.order`` used to return
    the raw record — customer name and order total included. Order
    ids are sequential and neither path verifies the caller owns the
    order, so walking #1001, #1002, ... harvested who bought what
    for how much. The public view keeps id, status, items, dates,
    carrier and tracking — what "where is my order?" needs — and
    drops the customer name, the total, and the internal
    ``test_order`` marker. The stored record is unchanged.
    """
    return {k: v for k, v in order.items() if k not in _PRIVATE_ORDER_FIELDS}


def product_summary_text(product: dict[str, Any]) -> str:
    """Price / availability / description. No stock quantity: the
    public catalog only says whether a product is in stock."""
    in_stock = product.get("in_stock", False)
    stock_text = "in stock" if in_stock else "out of stock"
    text = (
        f"{product['name']} ({product['id']}): ${product.get('price')} — "
        f"{stock_text}. {product.get('description', '')}"
    )
    options = product.get("options") or []
    if options:
        text += f" Options: {', '.join(str(o) for o in options)}."
    return text
