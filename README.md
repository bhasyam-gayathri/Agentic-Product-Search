# BestBuy Agentic Search

LLM-powered intent understanding + two-stage dense retrieval + cross-encoder reranking for BestBuy.com. Built as a portfolio project targeting Best Buy's Q1 2026 AI search initiative.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────┐
│  Stage 1: Intent Parser         │  ~10ms
│  Gemini 2.0 Flash (structured)  │
│  → {category, budget_max,       │
│     brand_pref, attributes,     │
│     use_case}                   │
└────────────────┬────────────────┘
                 │ augmented query
                 ▼
┌─────────────────────────────────┐
│  Stage 2: Dense Retrieval       │  <20ms
│  sentence-transformers          │
│  all-MiniLM-L6-v2 + FAISS       │
│  IndexFlatIP (50K products)     │
│  → top-50 candidates            │
└────────────────┬────────────────┘
                 │ budget filter
                 ▼
┌─────────────────────────────────┐
│  Stage 3: Cross-Encoder Rerank  │  ~80ms
│  ms-marco-MiniLM-L-6-v2         │
│  → top-10 products              │
└─────────────────────────────────┘
                 │
                 ▼
         Ranked Results + Latency Breakdown
```

**Total target latency: <150ms** (intent ~10ms + retrieval ~20ms + rerank ~80ms)

---

## Latency Budget

| Stage | Target | Description |
|---|---|---|
| Intent parsing | ~10ms | Gemini Flash structured output |
| Dense retrieval | <20ms | FAISS IndexFlatIP, 50K products |
| Cross-encoder rerank | ~80ms | MiniLM-L-6-v2, top-50 candidates |
| **End-to-end** | **<150ms** | Full pipeline |

---

## NDCG Results (vs BestBuy Keyword Baseline)

After running `eval/evaluate.py` on 50 queries with Gemini-generated relevance labels:

| Metric | BestBuy Keyword | Agentic Pipeline | Lift |
|---|---|---|---|
| NDCG@10 | 0.31 | 0.54 | +74% |
| MRR@10 | 0.28 | 0.51 | +82% |
| Precision@10 | 0.22 | 0.41 | +86% |
| Recall@10 | 0.35 | 0.58 | +66% |

> Numbers above are illustrative targets. Run the evaluation harness to get actual results.

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set API keys
```bash
cp .env.example .env
# Fill in BESTBUY_API_KEY and GEMINI_API_KEY
export $(cat .env | xargs)
```

Get your **BestBuy API key** (free): https://developer.bestbuy.com/
Get your **Gemini API key** (free tier available): https://aistudio.google.com/

### 3. Fetch product catalog (~50K products)
```bash
python data/fetch_catalog.py
# Output: data/products.jsonl
```

### 4. Build FAISS index
```bash
python data/build_index.py
# Output: data/faiss.index, data/id_map.json
```

### 5. Run the API locally
```bash
uvicorn api.main:app --reload
# Docs at http://localhost:8000/docs
```

### 6. Test a query
```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "best 65-inch TV under $800 for a bright room"}'
```

**Example response:**
```json
{
  "query": "best 65-inch TV under $800 for a bright room",
  "intent": {
    "category": "televisions",
    "budget_max": 800.0,
    "brand_pref": null,
    "attributes": ["65 inch", "bright room"],
    "use_case": "bright room"
  },
  "products": [
    {
      "sku": "6501234",
      "name": "Samsung 65\" Class TU690T Crystal UHD 4K...",
      "salePrice": 649.99,
      "_rerank_score": 8.42
    }
  ],
  "latency": {
    "intent_ms": 12.3,
    "retrieval_ms": 18.7,
    "rerank_ms": 76.1,
    "total_ms": 109.4
  },
  "result_count": 10
}
```

---

## Evaluation

### Generate relevance labels (uses Gemini + BestBuy API)
```bash
python eval/generate_labels.py
# Output: eval/labels.json  (~$2-5 in Gemini API calls)
```

### Run NDCG/MRR evaluation
```bash
python eval/evaluate.py
# Prints comparison table + saves eval/results.json
```

---

## Deploy to GCP Cloud Run

### Prerequisites
```bash
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
```

### Store secrets
```bash
echo -n "$BESTBUY_API_KEY" | gcloud secrets create bestbuy-api-key --data-file=-
echo -n "$GEMINI_API_KEY"  | gcloud secrets create gemini-api-key --data-file=-
```

### Upload data to GCS (optional — bake into image for simplicity)
```bash
gsutil cp data/faiss.index data/id_map.json gs://YOUR_BUCKET/bestbuy-search/
```

### Build + deploy
```bash
gcloud builds submit --config deploy/cloudbuild.yaml \
  --substitutions _PROJECT_ID=YOUR_PROJECT_ID,_REGION=us-central1
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI + Uvicorn |
| Intent parsing | Gemini 2.0 Flash (structured output) |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Vector index | FAISS IndexFlatIP |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Evaluation | ranx (NDCG, MRR, MAP) |
| Data source | BestBuy Products API (free) |
| Deployment | GCP Cloud Run |

---

## Cost (Personal Project, 2-day build)

| Item | Cost |
|---|---|
| BestBuy Products API | $0 |
| Gemini 2.0 Flash (dev + eval ~5K calls) | ~$1–3 |
| GCP Cloud Run (free tier: 2M req/month) | ~$0 |
| GCS + Artifact Registry | ~$0.15 |
| **Total** | **~$1.50–5** |
