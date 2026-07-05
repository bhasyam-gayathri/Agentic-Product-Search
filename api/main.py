"""
FastAPI service exposing the Agentic Product Search pipeline.

Endpoints:
    POST /search  — run full pipeline, return ranked products + latency breakdown
    GET  /health  — Cloud Run health check
"""

import os
import traceback
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.pipeline import search, SearchResult
from src.retriever import _load as preload_retriever

INDEX_PATH = os.environ.get("INDEX_PATH", "data/faiss.index")
ID_MAP_PATH = os.environ.get("ID_MAP_PATH", "data/id_map.json")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-load FAISS index + models at startup so first request isn't slow
    preload_retriever(INDEX_PATH, ID_MAP_PATH)
    yield


app = FastAPI(
    title="Agentic Product Search",
    description="LLM intent parsing + dense retrieval + cross-encoder reranking",
    version="1.0.0",
    lifespan=lifespan,
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, example="best 65-inch TV under $800 for a bright room")
    top_k: int = Field(default=10, ge=1, le=50)
    retrieval_candidates: int = Field(default=50, ge=10, le=200)
    budget_filter: bool = Field(default=True)


class SearchResponse(BaseModel):
    query: str
    intent: dict
    products: list[dict]
    latency: dict
    result_count: int


@app.post("/search", response_model=SearchResponse)
def search_endpoint(req: SearchRequest) -> SearchResponse:
    try:
        result: SearchResult = search(
            query=req.query,
            top_k=req.top_k,
            retrieval_candidates=req.retrieval_candidates,
            index_path=INDEX_PATH,
            id_map_path=ID_MAP_PATH,
            budget_filter=req.budget_filter,
        )
    except Exception as e:
        traceback.print_exc()   # prints full stack trace to uvicorn terminal
        raise HTTPException(status_code=500, detail=str(e))

    return SearchResponse(
        query=result.query,
        intent=result.intent,
        products=result.products,
        latency=result.latency,
        result_count=len(result.products),
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    return {
        "service": "Agentic Product Search",
        "docs": "/docs",
        "search": "POST /search",
    }
