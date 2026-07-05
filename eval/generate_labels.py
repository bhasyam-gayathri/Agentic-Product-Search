"""
Generates relevance labels for evaluation using Gemini Flash.

For each query, fetches:
  1. BM25 keyword search baseline results (top-20) from local products.jsonl
  2. Custom pipeline results (top-20)

Then asks Gemini to score each (query, product) pair on 0-3 scale.

Output: eval/labels.json
    {
      "q01": {
        "baseline": {"sku1": 3, "sku2": 1, ...},
        "pipeline": {"sku3": 3, "sku4": 2, ...}
      },
      ...
    }

Usage:
    GEMINI_API_KEY=<key> python eval/generate_labels.py
"""

import argparse
import json
import os
import time
from pathlib import Path

import google.generativeai as genai

from src.pipeline import search as pipeline_search

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
PRODUCTS_PATH = Path(os.environ.get("PRODUCTS_PATH", "data/products.jsonl"))

RESULTS_PER_QUERY = 20

# ── BM25 baseline ────────────────────────────────────────────────────────────

_bm25 = None          # BM25Okapi instance, lazily built
_bm25_products: list[dict] = []


def _build_bm25():
    global _bm25, _bm25_products
    if _bm25 is not None:
        return

    from rank_bm25 import BM25Okapi  # noqa: PLC0415

    print("Building BM25 index from products.jsonl ...")
    _bm25_products = []
    with PRODUCTS_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                _bm25_products.append(json.loads(line))

    corpus = []
    for p in _bm25_products:
        text = " ".join([
            p.get("name", ""),
            p.get("manufacturer", ""),
            p.get("shortDescription", "") or p.get("description", ""),
            " ".join(p.get("features", []) or []),
        ]).lower()
        corpus.append(text.split())

    _bm25 = BM25Okapi(corpus)
    print(f"  BM25 index ready ({len(_bm25_products):,} products)")


def keyword_baseline(query: str, n: int = RESULTS_PER_QUERY) -> list[dict]:
    """Return top-n products via BM25 keyword search over local products.jsonl."""
    _build_bm25()
    scores = _bm25.get_scores(query.lower().split())
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
    return [_bm25_products[i] for i in top_indices]


# ── Gemini scoring ───────────────────────────────────────────────────────────

def score_product_relevance(model, query: str, product: dict) -> int:
    """Ask Gemini to rate relevance of a product to the query on 0-3 scale."""
    price = product.get("salePrice") or product.get("regularPrice")
    product_text = (
        f"{product.get('name', '')} | "
        f"{product.get('manufacturer', '')} | "
        f"${price} | "
        f"{product.get('shortDescription', '')}"
    )

    prompt = f"""Rate the relevance of this product to the customer's search query.
Score: 0=Not relevant, 1=Slightly relevant, 2=Relevant, 3=Highly relevant

Query: "{query}"
Product: {product_text}

Respond with ONLY a single integer (0, 1, 2, or 3)."""

    try:
        resp = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(temperature=0.0, max_output_tokens=5),
        )
        score = int(resp.text.strip()[0])
        return max(0, min(3, score))
    except Exception:
        return 0


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate Gemini relevance labels for eval queries.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only the first N queries (smoke test).")
    parser.add_argument("--queries", default="eval/queries.jsonl",
                        help="Path to queries JSONL file.")
    parser.add_argument("--labels", default="eval/labels.json",
                        help="Output path for labels JSON.")
    args = parser.parse_args()

    output_path = Path(args.labels)
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-2.0-flash")

    # Resume support: load existing labels and skip already-processed queries
    output_path.parent.mkdir(exist_ok=True)
    labels = {}
    if output_path.exists():
        with output_path.open() as f:
            labels = json.load(f)
        print(f"Resuming — {len(labels)} queries already labeled.")

    queries = []
    with Path(args.queries).open() as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line.strip()))
    if args.limit is not None:
        queries = queries[:args.limit]
        print(f"--limit {args.limit}: processing first {args.limit} queries.")

    for q in queries:
        qid = q["id"]
        query = q["query"]

        if qid in labels:
            print(f"[{qid}] already labeled, skipping.")
            continue

        print(f"\n[{qid}] {query}")

        # Baseline: BM25 keyword search over local products
        print("  Fetching BM25 baseline...")
        baseline_products = keyword_baseline(query, RESULTS_PER_QUERY)

        # Pipeline: full agentic search
        print("  Running pipeline...")
        try:
            result = pipeline_search(query, top_k=RESULTS_PER_QUERY, retrieval_candidates=100)
            pipeline_products = result.products
        except Exception as e:
            print(f"  Pipeline error: {e}")
            pipeline_products = []

        # Score all unique products with Gemini
        all_skus: dict[str, dict] = {}
        for p in baseline_products + pipeline_products:
            sku = str(p.get("sku", ""))
            if sku and sku not in all_skus:
                all_skus[sku] = p

        print(f"  Scoring {len(all_skus)} unique products...")
        sku_scores: dict[str, int] = {}
        for sku, product in all_skus.items():
            sku_scores[sku] = score_product_relevance(model, query, product)
            time.sleep(0.1)  # stay under Gemini rate limit

        baseline_labels = {
            str(p.get("sku", i)): sku_scores.get(str(p.get("sku", "")), 0)
            for i, p in enumerate(baseline_products)
        }
        pipeline_labels = {
            str(p.get("sku", i)): sku_scores.get(str(p.get("sku", "")), 0)
            for i, p in enumerate(pipeline_products)
        }

        labels[qid] = {
            "query": query,
            "baseline": baseline_labels,
            "pipeline": pipeline_labels,
        }

        # Incremental write — crash-safe
        with output_path.open("w") as f:
            json.dump(labels, f, indent=2)

        print(
            f"  Done. avg baseline={sum(baseline_labels.values())/(len(baseline_labels) or 1):.2f}  "
            f"avg pipeline={sum(pipeline_labels.values())/(len(pipeline_labels) or 1):.2f}"
        )

    print(f"\nLabels saved → {output_path}  ({len(labels)} queries total)")


if __name__ == "__main__":
    main()
