"""ShopData over the expanded 30-product catalog (2026-11-28)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_catalog_has_30_products_3_out_of_stock(shop):
    assert len(shop.products) == 30
    assert sum(1 for p in shop.products if p["in_stock"]) == 27
    assert sorted(p["name"] for p in shop.products if not p["in_stock"]) == [
        "Allpa 35L Travel Pack",
        "Allpa X 1.5L Hip Pack",
        "Fuego Down Hooded Jacket - Men's",
    ]
    # No invented stock quantity anywhere in the catalog.
    assert all("stock" not in p for p in shop.products)


def test_find_products_finds_new_products(shop):
    # Normalized, the three-word prefix carries the distinguishing
    # word ("coraza suitcase medium" vs "coraza suitcase carry"), so
    # naming one suitcase exactly no longer drags its sibling along.
    found = shop.find_products("How much is the Coraza Suitcase - Medium Checked?")
    assert [p["name"] for p in found] == ["Coraza Suitcase - Medium Checked"]
    assert found[0]["price"] == 258.75
    # Short-name matching is still fuzzy where the prefix really is
    # shared: both Encima pullovers answer to the bare prefix.
    found = shop.find_products("How much is the Encima Fleece Pullover?")
    assert {p["name"] for p in found} == {
        "Encima Fleece Pullover - Men's",
        "Encima Fleece Pullover - Women's",
    }
    found = shop.find_products("Is the Allpa X 1.5L Hip Pack in stock?")
    assert found[0]["name"] == "Allpa X 1.5L Hip Pack"
    assert found[0]["in_stock"] is False


def test_get_order_accepts_the_id_as_customers_and_the_llm_write_it(shop):
    # "#1002" is how the confirmation shows it and how the triage
    # prompt exemplifies it; the graph lookup used that value raw
    # and reported a real order as not found. Padding, a space
    # after '#', leading zeros and the "order 1002" phrasing are
    # the same order.
    for written in ("1002", "#1002", "# 1002", " 1002 ", "01002", "order 1002"):
        order = shop.get_order(written)
        assert order is not None and order["id"] == "1002", written


def test_get_order_unknown_or_unusable_id_is_none(shop):
    assert shop.get_order("9999") is None
    assert shop.get_order("#9999") is None
    assert shop.get_order(None) is None
    assert shop.get_order("") is None
    assert shop.get_order("   ") is None
    assert shop.get_order("not-an-order") is None


def test_triage_order_id_is_canonicalized_at_the_schema():
    # State, the handoff packet and the not-found draft all read
    # this value; a raw '#1002' rendered there as '##1002'.
    from app.state import TriageResult

    base = {"intent": "order_status", "urgency": "normal", "reason": "x"}
    assert TriageResult(**base, order_id="#1002").order_id == "1002"
    assert TriageResult(**base, order_id=" 01002 ").order_id == "1002"
    assert TriageResult(**base, order_id="").order_id is None
    assert TriageResult(**base, order_id=None).order_id is None


def test_find_products_returns_nothing_for_invented_product(shop):
    assert shop.find_products("How much is the Quantum 99X Tent?") == []


def test_product_summary_never_invents_quantity(shop):
    from app.shopdata import product_summary_text

    allpa = next(p for p in shop.products if p["name"] == "Allpa 35L Travel Pack")
    text = product_summary_text(allpa)
    assert "out of stock" in text
    assert "left" not in text


def test_find_products_matches_names_typed_without_dashes(shop):
    # Customers drop the catalog's punctuation: "Coraza Suitcase -
    # Carry On" is typed without the dash, "T-Shirt" as "T Shirt".
    # Raw substring matching found no product at all for these, so
    # the tool told the customer the product does not exist.
    found = shop.find_products("How much is the Coraza Suitcase Carry On?")
    assert found[0]["name"] == "Coraza Suitcase - Carry On"
    found = shop.find_products("How much is the Coraza Suitcase Medium Checked?")
    assert found[0]["name"] == "Coraza Suitcase - Medium Checked"
    found = shop.find_products("Pulso Tech T Shirt Mens price?")
    assert found[0]["name"] == "Pulso Tech T-Shirt - Men's"
    found = shop.find_products("Solta Long Sleeve Sun Shirt Mens price?")
    assert found[0]["name"] == "Solta Long-Sleeve Sun Shirt - Men's"


def test_find_products_apostropheless_womens_ranks_before_mens(shop):
    # The sharp case: "Encima Fleece Pullover Womens" used to miss
    # the exact match for both Encima pullovers and fall back to the
    # shared three-word prefix, so the Men's came first in catalog
    # order and the tool quoted the wrong product first.
    found = shop.find_products("Encima Fleece Pullover Womens price?")
    assert found[0]["name"] == "Encima Fleece Pullover - Women's"


def test_find_products_matches_accentless_and_periodless_names(shop):
    found = shop.find_products("Is the Tasra 26L Travel Pack Del Dia in stock?")
    assert found[0]["name"] == "Tasra 26L Travel Pack - Del Día"
    found = shop.find_products("Mt Cotopaxi T Shirt Womens price?")
    assert found[0]["name"] == "Mt. Cotopaxi T-Shirt - Women's"
    # The decimal in a size is punctuation on both sides, so the
    # exact typed form still matches.
    found = shop.find_products("Is the Allpa X 1.5L Hip Pack in stock?")
    assert found[0]["name"] == "Allpa X 1.5L Hip Pack"


def test_find_products_every_catalog_name_typed_plainly_ranks_first(shop):
    # Whole-catalog sweep: strip accents, apostrophes and periods,
    # turn hyphens into spaces — the way the name gets typed into a
    # chat box — and the named product must still rank first.
    # Before normalization 7 of 30 names failed the hyphen variant
    # alone.
    import unicodedata

    for product in shop.products:
        typed = (
            unicodedata.normalize("NFKD", product["name"])
            .encode("ascii", "ignore")
            .decode("ascii")
            .replace("'", "")
            .replace("-", " ")
        )
        # "Mt." -> "Mt", but keep the decimal in "1.5L" as typed.
        typed = typed.replace("Mt.", "Mt")
        found = shop.find_products(f"How much is the {typed}?")
        assert found and found[0]["name"] == product["name"], typed
