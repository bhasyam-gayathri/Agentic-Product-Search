"""
End-to-end search pipeline: query → intent → retrieve → rerank → results.

Orchestrates intent_parser, retriever, and reranker with per-stage timing.
"""

import time
from dataclasses import dataclass, field, asdict
from typing import Optional

from src.intent_parser import SearchIntent, parse_intent
from src.retriever import retrieve
from src.reranker import rerank


@dataclass
class SearchResult:
    products: list[dict]
    intent: dict
    latency: dict  # {"intent_ms", "retrieval_ms", "rerank_ms", "total_ms"}
    query: str


def search(
    query: str,
    top_k: int = 10,
    retrieval_candidates: int = 50,
    index_path: str = "data/faiss.index",
    id_map_path: str = "data/id_map.json",
    budget_filter: bool = True,
) -> SearchResult:
    """
    Full pipeline search.

    Args:
        query: Raw user query string.
        top_k: Number of final results to return.
        retrieval_candidates: How many candidates FAISS fetches before reranking.
        budget_filter: If True, remove products over intent.budget_max (±10% tolerance).
    """
    wall_start = time.perf_counter()

    # Stage 1: Intent parsing
    t0 = time.perf_counter()
    intent: SearchIntent = parse_intent(query)
    intent_ms = (time.perf_counter() - t0) * 1000

    # Stage 2: Dense retrieval
    augmented_query = intent.to_augmented_query()
    candidates, retrieval_ms = retrieve(
        augmented_query,
        top_k=retrieval_candidates,
        index_path=index_path,
        id_map_path=id_map_path,
    )

    # Optional hard budget filter (keeps results within +10% of stated max)
    if budget_filter and intent.budget_max is not None:
        cutoff = intent.budget_max * 1.10
        candidates = [
            p for p in candidates
            if (p.get("salePrice") or p.get("regularPrice") or 0) <= cutoff
        ] or candidates  # fall back to unfiltered if all are removed

    # Stage 3: Cross-encoder reranking
    reranked, rerank_ms = rerank(augmented_query, candidates, top_k=top_k)

    total_ms = (time.perf_counter() - wall_start) * 1000

    return SearchResult(
        products=reranked,
        intent=intent.to_dict(),
        latency={
            "intent_ms": round(intent_ms, 1),
            "retrieval_ms": round(retrieval_ms, 1),
            "rerank_ms": round(rerank_ms, 1),
            "total_ms": round(total_ms, 1),
        },
        query=query,
    )
