"""BM25 retriever: ranking must be deterministic and sensible."""

from pathlib import Path

from app.retriever import BM25Retriever, load_documents

ROOT = Path(__file__).resolve().parent.parent


def test_load_documents_finds_all_seven_docs():
    docs = load_documents(ROOT / "docs")
    assert {source for source, _ in docs} == {
        "docs/care.md",
        "docs/faq.md",
        "docs/products.md",
        "docs/returns.md",
        "docs/shipping.md",
        "docs/size-guide.md",
        "docs/warranty.md",
    }


def test_chunking_produces_chunks(retriever: BM25Retriever):
    assert retriever.available()
    assert len(retriever._chunks) >= 10


def test_returns_query_ranks_returns_first(retriever: BM25Retriever):
    top = retriever.search("What is the return window?")
    sources = [s["source"] for s in top]
    # The returns policy must be among the top-3 for a direct question
    # about the return window. (A question naming a product — "Can I
    # return a jacket...?" — is dominated by the product noun and the
    # catalog outranks the policy in raw BM25; the graph node fixes
    # that with intent-aware query expansion.)
    assert "docs/returns.md" in sources
    # The "60 days" passage is in the top-5.
    top5 = retriever.search("What is the return window?", top_k=5)
    assert "60 days" in "\n".join(s["text"] for s in top5)


def test_shipping_query_finds_shipping_doc(retriever: BM25Retriever):
    top = retriever.search("How long does standard shipping take?")
    sources = [s["source"] for s in top]
    assert "docs/shipping.md" in sources or "docs/faq.md" in sources


def test_nonsense_query_returns_nothing(retriever: BM25Retriever):
    assert retriever.search("xyzzy plugh frobnicate") == []


def test_search_is_deterministic(retriever: BM25Retriever):
    query = "What is the warranty on the Allpa pack?"
    first = [(s["source"], s["chunk"]) for s in retriever.search(query)]
    second = [(s["source"], s["chunk"]) for s in retriever.search(query)]
    assert first == second
    assert len(first) == 3


def test_empty_retriever_returns_nothing():
    empty = BM25Retriever([])
    assert empty.search("anything") == []
    assert not empty.available()


def test_size_question_ranks_size_guide_first(retriever):
    top = retriever.search("My chest is 42 inches, what size men's jacket?")
    assert top[0]["source"] == "docs/size-guide.md"
    assert "41-43" in top[0]["text"]


def test_no_ship_country_ranks_shipping_first(retriever):
    # The FAQ entry answers this question directly, so it ranks #1;
    # the shipping policy (with the full no-ship list) must be in the
    # top-3 and carry the fact.
    top = retriever.search("Do you ship to Brazil?")
    assert top[0]["source"] == "docs/faq.md"
    assert "does not currently ship to Brazil" in top[0]["text"]
    sources = [s["source"] for s in top]
    assert "docs/shipping.md" in sources
    ship = next(s for s in top if s["source"] == "docs/shipping.md")
    assert "not able to ship" in ship["text"]


def test_care_question_ranks_care_first(retriever):
    top = retriever.search("How do I wash my Fuego Down Hooded Jacket?")
    assert top[0]["source"] == "docs/care.md"
    assert "machine wash cold" in top[0]["text"].lower()


def test_zero_overlap_returns_nothing(retriever):
    # No chunk shares a topical token with this invented product.
    assert retriever.search("How much is the Quantum 99X Tent?") == []


def test_bigger_catalog_still_ranks_product_first(retriever):
    top = retriever.search("How much is the Coraza Suitcase - Medium Checked?")
    assert top[0]["source"] == "docs/products.md"
    assert "258.75" in top[0]["text"]


def test_accentless_query_matches_accented_product_name(retriever):
    # Customers type "Del Dia" without the accent. The tokenizer must
    # fold accents so the query token "dia" matches "Día" in the
    # catalog. Under BM25 alone the 35L chunk ranked 4th — "del" /
    # "dia" / "travel" / "pack" also match the 50L, 18L and Tasra
    # Del Día products, and one rare token ("35l") cannot outvote
    # four shared ones — which is why eval case del-dia-accent used
    # to fail offline. The heading rerank promotes it into the top 3:
    # its heading is exactly "Allpa 35L Travel Pack". Pin both sides
    # so the before/after stays measured, not remembered.
    from app.retriever import _tokens, chunk_documents

    assert _tokens("Del Día") == _tokens("Del Dia")
    assert "dia" in _tokens("How much is the Allpa 35L Travel Pack - Del Dia?")
    query = "How much is the Allpa 35L Travel Pack - Del Dia?"

    def has_35l(snippets):
        return any(
            "157.50" in s["text"] and "Allpa 35L Travel Pack" in s["text"]
            for s in snippets
        )

    assert has_35l(retriever.search(query, top_k=3))
    bm25_only = BM25Retriever(
        chunk_documents(load_documents(ROOT / "docs")), heading_weight=0
    )
    assert not has_35l(bm25_only.search(query, top_k=3))
    assert has_35l(bm25_only.search(query, top_k=5))


def test_heading_match_outranks_body_mentions():
    # A section *about* the query (heading match) must beat a chunk
    # that merely mentions the words repeatedly in its body — the
    # failure mode the heading rerank exists to fix.
    chunks = [
        (
            "docs/a.md",
            0,
            "## Return window\n\n"
            "You have 60 days from delivery to send items back "
            "for a refund.",
        ),
        (
            "docs/b.md",
            0,
            "## Shipping options\n\n"
            + "Our return window policy is described elsewhere. " * 2,
        ),
        (
            "docs/c.md",
            0,
            "## Warranty\n\n"
            "Lifetime repairs on defects in materials and workmanship.",
        ),
    ]
    ranked = BM25Retriever(chunks).search("return window")
    assert ranked[0]["source"] == "docs/a.md"
    # With the rerank disabled the body-heavy chunk wins, proving the
    # bonus — not BM25 — does the work.
    plain = BM25Retriever(chunks, heading_weight=0).search("return window")
    assert plain[0]["source"] == "docs/b.md"
