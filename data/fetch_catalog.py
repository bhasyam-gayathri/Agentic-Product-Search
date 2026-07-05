"""
Fetches product catalog from BestBuy Products API and saves to products.jsonl.

Usage:
    BESTBUY_API_KEY=<key> python data/fetch_catalog.py

Output: data/products.jsonl  (~50K products across 5 categories)
"""

import os
import json
import time
import asyncio
import httpx
from pathlib import Path

BESTBUY_API_KEY = os.environ["BESTBUY_API_KEY"]
BASE_URL = "https://api.bestbuy.com/v1/products"

# Categories: (BBY category id, label)
CATEGORIES = [
    ("abcat0101001", "televisions"),
    ("abcat0502000", "laptops"),
    ("abcat0800000", "cell-phones"),
    ("abcat0401000", "appliances"),
    ("abcat0204000", "audio"),
]

FIELDS = (
    "sku,name,description,shortDescription,regularPrice,salePrice,"
    "categoryPath,manufacturer,modelNumber,features,color,weight,"
    "longDescription,onlineAvailability,customerReviewAverage,customerReviewCount"
)

OUTPUT_PATH = Path(__file__).parent / "products.jsonl"
PAGE_SIZE = 100
RATE_LIMIT_SLEEP = 0.25  # 4 req/s to stay under 5/s limit


def fetch_page(client: httpx.Client, category_id: str, page: int) -> dict:
    params = {
        "apiKey": BESTBUY_API_KEY,
        "format": "json",
        "show": FIELDS,
        "pageSize": PAGE_SIZE,
        "page": page,
    }
    url = f"{BASE_URL}(categoryPath.id={category_id}&onlineAvailability=true)"
    resp = client.get(url, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_category(client: httpx.Client, category_id: str, label: str) -> list[dict]:
    products = []
    page = 1

    first = fetch_page(client, category_id, 1)
    total_pages = first.get("totalPages", 1)
    total_products = first.get("total", 0)
    print(f"  {label}: {total_products} products, {total_pages} pages")

    for item in first.get("products", []):
        item["_category_label"] = label
        products.append(item)

    for page in range(2, min(total_pages + 1, 501)):  # cap at 500 pages = 50K products
        time.sleep(RATE_LIMIT_SLEEP)
        try:
            data = fetch_page(client, category_id, page)
            for item in data.get("products", []):
                item["_category_label"] = label
                products.append(item)
            if page % 10 == 0:
                print(f"    page {page}/{min(total_pages, 500)} ({len(products)} products)")
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                print(f"    Rate limited on page {page}, sleeping 10s")
                time.sleep(10)
                continue
            raise

    return products


def main():
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    all_products = []
    skus_seen = set()

    with httpx.Client() as client:
        for cat_id, label in CATEGORIES:
            print(f"Fetching {label}...")
            products = fetch_category(client, cat_id, label)
            for p in products:
                sku = str(p.get("sku", ""))
                if sku and sku not in skus_seen:
                    skus_seen.add(sku)
                    all_products.append(p)
            print(f"  Done: {len(products)} fetched, {len(all_products)} unique total")

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for product in all_products:
            f.write(json.dumps(product) + "\n")

    print(f"\nSaved {len(all_products)} products to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
