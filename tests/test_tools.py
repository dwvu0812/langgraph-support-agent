"""Tools: deterministic facts, never invented by the LLM."""

import json


def test_lookup_order_found(tools):
    lookup = {t.name: t for t in tools}["lookup_order"]
    result = lookup.invoke({"order_id": "1002"})
    assert "1002" in result
    assert "shipped" in result
    assert "784512369014" in result  # tracking number from the test order
    # No order total: ids are sequential and the caller is not
    # verified as the owner (see public_order_view).
    assert "161.25" not in result


def test_lookup_order_not_found(tools):
    lookup = {t.name: t for t in tools}["lookup_order"]
    result = lookup.invoke({"order_id": "9999"})
    assert "not found" in result.lower()


def test_lookup_order_accepts_hash_prefix(tools):
    lookup = {t.name: t for t in tools}["lookup_order"]
    assert "shipped" in lookup.invoke({"order_id": "#1002"})


def test_search_policy_returns_returns_doc(tools):
    search = {t.name: t for t in tools}["search_policy"]
    # The raw tool ranks by BM25 alone. A return question that names
    # a product ("Can I return a jacket...?") is dominated by the
    # product noun — the catalog outranks the policy (the graph node
    # fixes this with intent-aware query expansion; see
    # test_returns_question_cites_policy). Asked directly, the
    # returns policy ranks first and carries the 60-day fact.
    result = search.invoke({"query": "What is the return window?"})
    assert "docs/returns.md" in result
    assert "60 days" in result


def test_search_policy_returns_shipping_doc(tools):
    search = {t.name: t for t in tools}["search_policy"]
    result = search.invoke({"query": "How long does standard shipping take?"})
    assert "2-6 business days" in result


def test_search_policy_no_match(tools):
    search = {t.name: t for t in tools}["search_policy"]
    # Surfboards are not in any policy document. (The old query here,
    # "gift cards", no longer works: the real returns policy mentions
    # gift-card refunds, so BM25 legitimately matches it.)
    result = search.invoke({"query": "Do you sell surfboards?"})
    assert "No policy document covers" in result


def test_get_product_info_found(tools):
    info = {t.name: t for t in tools}["get_product_info"]
    result = info.invoke({"query": "Tasra 26L Travel Pack"})
    assert "Tasra 26L Travel Pack" in result
    assert "123.75" in result
    assert "in stock" in result


def test_get_product_info_out_of_stock(tools):
    info = {t.name: t for t in tools}["get_product_info"]
    result = info.invoke({"query": "Allpa 35L Travel Pack"})
    assert "out of stock" in result
    # No invented quantity: the public catalog publishes no stock counts.
    assert "left" not in result


def test_get_product_info_not_found(tools):
    info = {t.name: t for t in tools}["get_product_info"]
    result = info.invoke({"query": "Jet Ski"})
    assert "No product matching" in result


def test_all_three_tools_registered(tools):
    assert {t.name for t in tools} == {
        "lookup_order",
        "search_policy",
        "get_product_info",
    }
    # Tool schemas must be valid for LLM function calling.
    for tool in tools:
        schema = json.dumps(tool.args)
        assert "order_id" in schema or "query" in schema
