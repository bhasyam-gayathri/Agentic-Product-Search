"""
Dense retrieval using FAISS + sentence-transformers.

Loads the FAISS index and id_map once at startup, then serves top-k
candidate products for a given augmented query string.
"""

import json
import time
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_model: Optional[SentenceTransformer] = None
_index: Optional[faiss.Index] = None
_id_map: Optional[dict] = None


def _load(index_path: str = "data/faiss.index", id_map_path: str = "data/id_map.json"):
    global _model, _index, _id_map
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    if _index is None:
        _index = faiss.read_index(index_path)
    if _id_map is None:
        with open(id_map_path, "r", encoding="utf-8") as f:
            _id_map = json.load(f)


def retrieve(
    augmented_query: str,
    top_k: int = 50,
    index_path: str = "data/faiss.index",
    id_map_path: str = "data/id_map.json",
) -> tuple[list[dict], float]:
    """
    Returns (candidates, retrieval_ms).
    candidates: list of product dicts, ordered by cosine similarity descending.
    """
    _load(index_path, id_map_path)

    t0 = time.perf_counter()
    embedding = _model.encode(
        [augmented_query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    scores, indices = _index.search(embedding, top_k)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    candidates = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        product = dict(_id_map[str(idx)])
        product["_retrieval_score"] = float(score)
        candidates.append(product)

    return candidates, retrieval_ms
