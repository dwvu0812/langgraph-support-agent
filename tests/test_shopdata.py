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
    # Short-name matching is intentionally fuzzy: "Coraza Suitcase -"
    # is the first three words of both Coraza suitcases, so both
    # match and the exact one must rank first.
    found = shop.find_products("How much is the Coraza Suitcase - Medium Checked?")
    assert found[0]["name"] == "Coraza Suitcase - Medium Checked"
    assert found[0]["price"] == 258.75
    assert "Coraza Suitcase - Carry On" in [p["name"] for p in found]
    found = shop.find_products("Is the Allpa X 1.5L Hip Pack in stock?")
    assert found[0]["name"] == "Allpa X 1.5L Hip Pack"
    assert found[0]["in_stock"] is False


def test_find_products_returns_nothing_for_invented_product(shop):
    assert shop.find_products("How much is the Quantum 99X Tent?") == []


def test_product_summary_never_invents_quantity(shop):
    from app.shopdata import product_summary_text

    allpa = next(p for p in shop.products if p["name"] == "Allpa 35L Travel Pack")
    text = product_summary_text(allpa)
    assert "out of stock" in text
    assert "left" not in text
