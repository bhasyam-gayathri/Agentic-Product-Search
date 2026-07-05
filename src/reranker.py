"""
Cross-encoder reranker using ms-marco-MiniLM-L-6-v2.

Takes a query string and a list of candidate product dicts, returns the
top-k products sorted by cross-encoder relevance score.
"""

import time
from typing import Optional

from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_cross_encoder: Optional[CrossEncoder] = None


def _load():
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(MODEL_NAME, max_length=512)


def _product_to_passage(p: dict) -> str:
    """Convert product dict to a passage string for the cross-encoder."""
    price = p.get("salePrice") or p.get("regularPrice")
    price_str = f"${price}" if price else ""
    features = " ".join((p.get("features", []) or [])[:3])
    return " ".join(
        x for x in [
            p.get("name", ""),
            p.get("manufacturer", ""),
            price_str,
            p.get("shortDescription", ""),
            features,
        ]
        if x
    ).strip()


def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 10,
) -> tuple[list[dict], float]:
    """
    Returns (reranked_products[:top_k], rerank_ms).
    Each product has '_rerank_score' added.
    """
    _load()

    if not candidates:
        return [], 0.0

    t0 = time.perf_counter()
    passages = [_product_to_passage(p) for p in candidates]
    pairs = [(query, passage) for passage in passages]

    scores = _cross_encoder.predict(pairs, show_progress_bar=False)
    rerank_ms = (time.perf_counter() - t0) * 1000

    scored = sorted(
        zip(scores, candidates),
        key=lambda x: x[0],
        reverse=True,
    )

    results = []
    for score, product in scored[:top_k]:
        p = dict(product)
        p["_rerank_score"] = float(score)
        results.append(p)

    return results, rerank_ms
