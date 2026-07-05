"""
Builds a FAISS index from products.jsonl using sentence-transformers embeddings.

Usage:
    python data/build_index.py [--input data/products.jsonl] [--out-dir data/]

Output:
    data/faiss.index   — FAISS IndexFlatIP index
    data/id_map.json   — {faiss_row_id: product_dict}
"""

import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 256


def product_to_text(p: dict) -> str:
    """Concatenate product fields into a single string for embedding."""
    parts = [
        p.get("name", ""),
        p.get("manufacturer", ""),
        f"${p.get('salePrice') or p.get('regularPrice', '')}",
        p.get("shortDescription", "") or p.get("description", ""),
        " ".join(p.get("features", []) or [])[:300],
    ]
    return " | ".join(x for x in parts if x).strip()


def load_products(path: Path) -> list[dict]:
    products = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                products.append(json.loads(line))
    return products


def build_index(products: list[dict], model: SentenceTransformer) -> tuple[faiss.Index, list[dict]]:
    texts = [product_to_text(p) for p in products]

    print(f"Encoding {len(texts)} products in batches of {BATCH_SIZE}...")
    t0 = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,  # needed for cosine similarity via IndexFlatIP
        convert_to_numpy=True,
    )
    print(f"Encoding done in {time.perf_counter() - t0:.1f}s")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product on normalized vecs = cosine sim
    index.add(embeddings.astype(np.float32))
    print(f"FAISS index built: {index.ntotal} vectors, dim={dim}")
    return index, products


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/products.jsonl")
    parser.add_argument("--out-dir", default="data/")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    print(f"Loading products from {input_path}...")
    products = load_products(input_path)
    print(f"Loaded {len(products)} products")

    print(f"Loading model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    index, products = build_index(products, model)

    index_path = out_dir / "faiss.index"
    id_map_path = out_dir / "id_map.json"

    faiss.write_index(index, str(index_path))
    print(f"FAISS index saved → {index_path}")

    # Save id_map: row index → product dict (strip heavy fields to reduce size)
    id_map = {}
    for i, p in enumerate(products):
        id_map[str(i)] = {
            "sku": p.get("sku"),
            "name": p.get("name", ""),
            "manufacturer": p.get("manufacturer", ""),
            "salePrice": p.get("salePrice"),
            "regularPrice": p.get("regularPrice"),
            "categoryPath": p.get("categoryPath", []),
            "_category_label": p.get("_category_label", ""),
            "customerReviewAverage": p.get("customerReviewAverage"),
            "customerReviewCount": p.get("customerReviewCount"),
            "shortDescription": p.get("shortDescription", ""),
            "features": (p.get("features", []) or [])[:5],
            "onlineAvailability": p.get("onlineAvailability"),
        }

    with id_map_path.open("w", encoding="utf-8") as f:
        json.dump(id_map, f)
    print(f"ID map saved → {id_map_path}")

    print("\nDone. Quick sanity check:")
    print(f"  Index size: {index.ntotal}")
    print(f"  Sample product: {products[0].get('name', '')}")


if __name__ == "__main__":
    main()
