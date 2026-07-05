"""
Downloads Amazon product metadata from HuggingFace (McAuley-Lab/Amazon-Reviews-2023)
and converts to the BestBuy-schema JSONL used by build_index.py.

No API key or Kaggle account needed — uses the HuggingFace datasets library.

Usage (HuggingFace, recommended):
    pip install datasets
    python data/load_amazon_data.py [--max-per-category 10000]

Usage (local Kaggle CSV):
    python data/load_amazon_data.py --from-csv path/to/amazon_products.csv

Output: data/products.jsonl
Next:   python data/build_index.py
"""

import argparse
import json
import re
from pathlib import Path

OUTPUT_PATH = Path(__file__).parent / "products.jsonl"

# HuggingFace dataset category slug → BestBuy category label
HF_CATEGORIES = [
    ("Electronics",                 "televisions"),   # TVs, monitors, audio all land here
    ("Cell_Phones_and_Accessories", "cell-phones"),
    ("Computers",                   "laptops"),
    ("Appliances",                  "appliances"),
    ("Musical_Instruments",         "audio"),
]


def _parse_price(raw) -> float | None:
    if not raw:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    m = re.search(r"[\d]+\.?\d*", str(raw).replace(",", ""))
    return float(m.group()) if m else None


def _flatten_str(value) -> str:
    """Ensure a value is a plain string — flattens nested lists from the Amazon dataset."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " > ".join(_flatten_str(v) for v in value)
    return str(value) if value is not None else ""


def _to_schema(item: dict, label: str) -> dict:
    """Map an Amazon metadata record to the BestBuy product schema."""
    desc_list = item.get("description") or []
    short_desc = _flatten_str(desc_list[0])[:500] if desc_list else ""
    price = _parse_price(item.get("price"))

    # Amazon `features` can be list[str] or list[list[str]] — flatten to list[str]
    raw_features = item.get("features") or []
    features = [_flatten_str(f) for f in raw_features[:10] if f]

    # Amazon `categories` is list[list[str]] — flatten each path to a single string
    raw_cats = item.get("categories") or []
    cat_path = [{"name": _flatten_str(c)} for c in raw_cats[:3] if c]

    return {
        "sku": item.get("parent_asin", ""),
        "name": _flatten_str(item.get("title", "")),
        "manufacturer": _flatten_str(item.get("store", "") or ""),
        "salePrice": price,
        "regularPrice": price,
        "shortDescription": short_desc,
        "description": " ".join(_flatten_str(d) for d in desc_list)[:1000],
        "features": features,
        "categoryPath": cat_path,
        "_category_label": label,
        "customerReviewAverage": item.get("average_rating"),
        "customerReviewCount": item.get("rating_number") or 0,
        "onlineAvailability": True,
    }


def load_from_huggingface(max_per_category: int) -> list[dict]:
    from datasets import load_dataset  # noqa: PLC0415

    all_products: list[dict] = []
    skus_seen: set[str] = set()

    for hf_cat, label in HF_CATEGORIES:
        print(f"Fetching {hf_cat} → {label}  (up to {max_per_category:,} products)...")
        try:
            ds = load_dataset(
                "McAuley-Lab/Amazon-Reviews-2023",
                f"raw_meta_{hf_cat}",
                split="full",
                trust_remote_code=True,
                streaming=True,
            )
            count = 0
            for item in ds:
                sku = item.get("parent_asin", "")
                if not sku or sku in skus_seen:
                    continue
                converted = _to_schema(item, label)
                if not converted["name"]:
                    continue
                skus_seen.add(sku)
                all_products.append(converted)
                count += 1
                if count >= max_per_category:
                    break
            print(f"  Done: {count:,} products")
        except Exception as exc:
            print(f"  Skipping {hf_cat}: {exc}")

    return all_products


# Keyword patterns for inferring category from product name / category column
_CAT_KEYWORDS = {
    "television": "televisions", "tv ": "televisions", " tv": "televisions",
    "monitor": "televisions", "projector": "televisions",
    "laptop": "laptops", "notebook": "laptops", "chromebook": "laptops",
    "desktop": "laptops", "computer": "laptops", "macbook": "laptops",
    "phone": "cell-phones", "mobile": "cell-phones", "iphone": "cell-phones",
    "galaxy s": "cell-phones", "android": "cell-phones",
    "headphone": "audio", "earphone": "audio", "earbuds": "audio",
    "speaker": "audio", "soundbar": "audio", "subwoofer": "audio",
    "washer": "appliances", "dryer": "appliances", "refrigerator": "appliances",
    "dishwasher": "appliances", "microwave": "appliances", "vacuum": "appliances",
}


def _infer_label(name: str, category_col: str) -> str:
    text = (name + " " + category_col).lower()
    for kw, label in _CAT_KEYWORDS.items():
        if kw in text:
            return label
    return "electronics"


def load_from_csv(csv_path: str, max_products: int) -> list[dict]:
    import pandas as pd  # noqa: PLC0415

    print(f"Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path, nrows=max_products)
    print(f"  Loaded {len(df):,} rows, columns: {list(df.columns)}")

    # Auto-detect column names across the common Kaggle Amazon CSV schemas
    col: dict[str, str] = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ("asin", "parent_asin") and "sku" not in col:
            col["sku"] = c
        elif cl in ("title", "name", "product_name") and "name" not in col:
            col["name"] = c
        elif cl in ("price", "saleprice", "discounted_price", "selling_price") and "price" not in col:
            col["price"] = c
        elif cl in ("brand", "manufacturer", "store") and "mfr" not in col:
            col["mfr"] = c
        elif cl in ("stars", "rating", "average_rating", "customer_ratings") and "rating" not in col:
            col["rating"] = c
        elif cl in ("reviews", "rating_number", "no_of_ratings", "number_of_ratings") and "rcount" not in col:
            col["rcount"] = c
        elif cl in ("description", "about_product", "short_description") and "desc" not in col:
            col["desc"] = c
        elif "categor" in cl and "cat" not in col:
            col["cat"] = c

    products: list[dict] = []
    for _, row in df.iterrows():
        name = str(row.get(col.get("name", ""), "") or "").strip()
        if not name or name == "nan":
            continue
        price = _parse_price(row.get(col.get("price", ""), None))
        cat_col_val = str(row.get(col.get("cat", ""), "") or "")
        label = _infer_label(name, cat_col_val)
        desc = str(row.get(col.get("desc", ""), "") or "")
        products.append({
            "sku": str(row.get(col.get("sku", ""), len(products))),
            "name": name,
            "manufacturer": str(row.get(col.get("mfr", ""), "") or ""),
            "salePrice": price,
            "regularPrice": price,
            "shortDescription": desc[:500],
            "description": desc[:1000],
            "features": [],
            "categoryPath": [{"name": cat_col_val}],
            "_category_label": label,
            "customerReviewAverage": _parse_price(row.get(col.get("rating", ""), None)),
            "customerReviewCount": int(row.get(col.get("rcount", ""), 0) or 0),
            "onlineAvailability": True,
        })

    return products


def main():
    parser = argparse.ArgumentParser(description="Load Amazon product data into BestBuy schema")
    parser.add_argument(
        "--max-per-category", type=int, default=10000,
        help="Max products per category when downloading from HuggingFace (default: 10000)",
    )
    parser.add_argument(
        "--max-products", type=int, default=50000,
        help="Max total rows when loading from a CSV (default: 50000)",
    )
    parser.add_argument(
        "--from-csv", type=str, default=None,
        help="Path to a local Kaggle Amazon CSV (skips HuggingFace download)",
    )
    args = parser.parse_args()

    if args.from_csv:
        products = load_from_csv(args.from_csv, args.max_products)
    else:
        products = load_from_huggingface(args.max_per_category)

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for p in products:
            f.write(json.dumps(p) + "\n")

    print(f"\nSaved {len(products):,} products → {OUTPUT_PATH}")
    print("Next: python data/build_index.py")


if __name__ == "__main__":
    main()
