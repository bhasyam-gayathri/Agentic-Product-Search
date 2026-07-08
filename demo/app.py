"""
BestBuy Agentic Search — Streamlit demo frontend.
Calls the Cloud Run REST API; no ML dependencies required here.
"""

import requests
import streamlit as st

CLOUD_RUN_URL = "https://agentic-product-search-q2zpwa3yuq-uc.a.run.app"

EXAMPLES = [
    "Sony noise cancelling headphones under $300 for travel",
    "best 65-inch 4K TV under $800 for a bright living room",
    "gaming laptop with RTX 4060 under $1200",
    "Samsung refrigerator under $1500",
]

st.set_page_config(
    page_title="Intent based product Search",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 🛒 Intent based product Search")
st.markdown(
    "Natural language product search powered by **Claude Haiku** intent parsing, "
    "**FAISS** dense retrieval, and **cross-encoder** reranking — deployed on **GCP Cloud Run**."
)
st.divider()

# ── Search bar ────────────────────────────────────────────────────────────────
query = st.text_input(
    "Search",
    placeholder="e.g. Sony noise cancelling headphones under $300 for travel",
    label_visibility="collapsed",
)

example_cols = st.columns(len(EXAMPLES))
for col, example in zip(example_cols, EXAMPLES):
    if col.button(example, use_container_width=True):
        query = example

# ── Results ───────────────────────────────────────────────────────────────────
if query:
    with st.spinner("Searching…"):
        try:
            resp = requests.post(
                f"{CLOUD_RUN_URL}/search",
                json={"query": query, "top_k": 10},
                timeout=40,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.Timeout:
            st.error("Request timed out — the service may be cold-starting. Try again in a few seconds.")
            st.stop()
        except Exception as exc:
            st.error(f"Search failed: {exc}")
            st.stop()

    intent = data["intent"]
    latency = data["latency"]
    products = data["products"]

    # ── Intent card ───────────────────────────────────────────────────────────
    with st.container(border=True):
        st.markdown("**🧠 Claude parsed your query as:**")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Category", intent["category"].replace("-", " ").title())
        c2.metric(
            "Max Budget",
            f"${intent['budget_max']:,.0f}" if intent["budget_max"] else "—",
        )
        c3.metric("Brand", (intent["brand_pref"] or "—").title())
        c4.metric("Use Case", (intent["use_case"] or "—").title())
        c5.metric(
            "Attributes",
            ", ".join(intent["attributes"]) if intent["attributes"] else "—",
        )

    st.caption(
        f"⚡ Intent (Claude): **{latency['intent_ms']:.0f} ms** · "
        f"Retrieval (FAISS): **{latency['retrieval_ms']:.0f} ms** · "
        f"Rerank (cross-encoder): **{latency['rerank_ms']:.0f} ms** · "
        f"Total: **{latency['total_ms']:.0f} ms**"
    )

    st.markdown(f"#### {len(products)} result{'s' if len(products) != 1 else ''}")
    st.divider()

    # ── Product cards ─────────────────────────────────────────────────────────
    for product in products:
        with st.container():
            left, right = st.columns([3, 1])

            with left:
                st.markdown(f"**{product['name']}**")

                desc = product.get("shortDescription", "")
                if desc:
                    st.caption(desc[:220] + ("…" if len(desc) > 220 else ""))

                features = (product.get("features") or [])[:3]
                if features:
                    for f in features:
                        st.markdown(f"• {f}")

            with right:
                price = product.get("salePrice") or product.get("regularPrice")
                if price:
                    st.metric("Price", f"${price:,.2f}")
                else:
                    st.metric("Price", "—")

                rating = product.get("customerReviewAverage")
                count = product.get("customerReviewCount") or 0
                if rating:
                    stars = "⭐" * round(rating)
                    st.caption(f"{stars}  {rating}/5 · {count:,} reviews")

                if product.get("onlineAvailability"):
                    st.success("Available online", icon="✅")
                else:
                    st.warning("Unavailable", icon="⚠️")

            st.divider()

    # ── Architecture sidebar ──────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### Pipeline")
        st.markdown("""
1. **Claude Haiku** parses raw query → structured intent (category, budget, brand, attributes, use case)
2. Intent fields are appended to the raw query to form a rich embedding input
3. **FAISS** (IndexFlatIP) retrieves top-50 candidates from 50 K product embeddings (`all-MiniLM-L6-v2`)
4. Hard budget filter removes products > budget × 1.1
5. **Cross-encoder** (`ms-marco-MiniLM-L-6-v2`) reranks candidates and returns top-10
        """)
        st.markdown("### Stack")
        st.markdown("""
- **LLM:** Anthropic Claude Haiku 4.5
- **Embeddings:** sentence-transformers
- **Index:** FAISS IndexFlatIP
- **Reranker:** cross-encoder ms-marco
- **API:** FastAPI on GCP Cloud Run
- **Data:** ~50 K BestBuy products
        """)
