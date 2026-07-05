"""
Parses a natural language search query into structured SearchIntent using Claude Haiku.

Example:
    "best 65-inch TV under $800 for a bright room"
    → SearchIntent(category="televisions", budget_max=800.0,
                   attributes=["65 inch", "bright room"], use_case="bright room")
"""

import os
import json
import re
from typing import Optional
import anthropic

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MODEL_ID = "claude-haiku-4-5-20251001"

SYSTEM_PROMPT = """You are a query understanding engine for BestBuy.com.
Parse the user's search query into structured JSON with these fields:
- category: one of [televisions, laptops, cell-phones, appliances, audio, other]
- budget_max: maximum price in USD as a float, or null if not specified
- brand_pref: preferred brand name, or null
- attributes: list of product attributes mentioned (e.g. ["65 inch", "4K", "OLED", "RTX 4060"])
- use_case: the usage context if mentioned (e.g. "bright room", "gaming", "video editing"), or null

Return ONLY valid JSON, no markdown, no explanation."""


class SearchIntent:
    __slots__ = ("category", "budget_max", "brand_pref", "attributes", "use_case", "raw_query")

    def __init__(
        self,
        raw_query: str,
        category: str = "other",
        budget_max: Optional[float] = None,
        brand_pref: Optional[str] = None,
        attributes: Optional[list[str]] = None,
        use_case: Optional[str] = None,
    ):
        self.raw_query = raw_query
        self.category = category
        self.budget_max = budget_max
        self.brand_pref = brand_pref
        self.attributes = attributes or []
        self.use_case = use_case

    def to_augmented_query(self) -> str:
        """Build a rich query string for embedding — combines raw query + parsed fields."""
        parts = [self.raw_query]
        if self.category != "other":
            parts.append(self.category)
        if self.brand_pref:
            parts.append(self.brand_pref)
        parts.extend(self.attributes)
        if self.use_case:
            parts.append(self.use_case)
        if self.budget_max:
            parts.append(f"under ${self.budget_max:.0f}")
        return " ".join(parts)

    def to_dict(self) -> dict:
        return {
            "raw_query": self.raw_query,
            "category": self.category,
            "budget_max": self.budget_max,
            "brand_pref": self.brand_pref,
            "attributes": self.attributes,
            "use_case": self.use_case,
        }

    def __repr__(self) -> str:
        return f"SearchIntent({self.to_dict()})"


_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "televisions": ["tv", "television", "oled", "qled", "4k tv", "smart tv", "roku", "fire tv"],
    "laptops": ["laptop", "notebook", "macbook", "chromebook", "ultrabook"],
    "cell-phones": ["phone", "iphone", "android", "smartphone", "galaxy", "pixel"],
    "appliances": ["refrigerator", "fridge", "washer", "dryer", "dishwasher", "microwave", "oven"],
    "audio": ["headphone", "earphone", "earbud", "speaker", "soundbar", "airpods", "subwoofer"],
}

_BRANDS = [
    "samsung", "lg", "sony", "apple", "dell", "hp", "lenovo", "asus", "acer",
    "microsoft", "google", "bose", "jbl", "logitech", "razer", "tcl", "hisense",
    "whirlpool", "ge", "maytag", "motorola", "oneplus",
]

_USE_CASES = [
    "gaming", "video editing", "work from home", "streaming", "bright room", "dark room",
    "travel", "office", "home theater", "music production", "photography", "coding",
]


def _rule_based_parse(query: str) -> SearchIntent:
    """Fallback intent parser using regex rules — no external API needed."""
    q = query.lower()

    # Category
    category = "other"
    for cat, kws in _CATEGORY_KEYWORDS.items():
        if any(kw in q for kw in kws):
            category = cat
            break

    # Budget — match "under $800", "below 1000", "$500 budget", "less than $1200"
    budget_max: Optional[float] = None
    m = re.search(r"(?:under|below|less than|max|budget[:\s]+)\s*\$?([\d,]+)", q)
    if m:
        budget_max = float(m.group(1).replace(",", ""))
    else:
        m = re.search(r"\$\s*([\d,]+)", q)
        if m:
            budget_max = float(m.group(1).replace(",", ""))

    # Brand
    brand_pref: Optional[str] = next((b for b in _BRANDS if b in q), None)
    if brand_pref:
        brand_pref = brand_pref.title()

    # Attributes — size (e.g. "65 inch", "13.3\""), resolution, tech keywords
    attributes: list[str] = []
    for m in re.finditer(r'(\d+\.?\d*)\s*(?:inch|"|-inch|in\b)', q):
        attributes.append(f"{m.group(1)} inch")
    for kw in ["4k", "8k", "oled", "qled", "amoled", "ips", "rtx", "gtx", "ssd",
               "touchscreen", "backlit", "mechanical", "wireless", "bluetooth",
               "noise cancelling", "water resistant", "fast charge"]:
        if kw in q:
            attributes.append(kw)

    # Use case
    use_case: Optional[str] = next((uc for uc in _USE_CASES if uc in q), None)

    return SearchIntent(
        raw_query=query,
        category=category,
        budget_max=budget_max,
        brand_pref=brand_pref,
        attributes=attributes,
        use_case=use_case,
    )


def parse_intent(query: str, max_retries: int = 2) -> SearchIntent:
    """Parse a natural language query into SearchIntent.

    Tries Claude Haiku first; falls back to rule-based parsing if the API is
    unavailable or rate-limited.
    """
    if not ANTHROPIC_API_KEY:
        print("No ANTHROPIC_API_KEY set — using rule-based intent parser.")
        return _rule_based_parse(query)

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=MODEL_ID,
                max_tokens=256,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": query}],
            )
            break
        except anthropic.RateLimitError:
            if attempt < max_retries - 1:
                print(f"Claude rate limit hit (attempt {attempt + 1}/{max_retries}) — retrying...")
                import time
                time.sleep(5)
            else:
                print("Claude rate limit — falling back to rule-based intent parser.")
                return _rule_based_parse(query)
        except anthropic.APIError as exc:
            print(f"Claude API error ({exc}) — falling back to rule-based intent parser.")
            return _rule_based_parse(query)

    raw = response.content[0].text.strip()

    # Strip any accidental markdown fences
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        print(f"Claude returned non-JSON ({raw[:80]!r}) — falling back to rule-based.")
        return _rule_based_parse(query)

    return SearchIntent(
        raw_query=query,
        category=data.get("category", "other"),
        budget_max=data.get("budget_max"),
        brand_pref=data.get("brand_pref"),
        attributes=data.get("attributes", []),
        use_case=data.get("use_case"),
    )
