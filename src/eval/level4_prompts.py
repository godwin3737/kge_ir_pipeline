REWRITE_SYSTEM = (
    "You rewrite short retrieval queries. "
    "Return ONLY the rewritten query text. No explanation, no bullets."
)

REWRITE_TEMPLATE_BASE = """Rewrite this query to improve entity retrieval accuracy.
Query: {query}
Rewritten query:"""

REWRITE_TEMPLATE_WITH_NEIGHBORS = """Rewrite this query to improve entity retrieval accuracy.
You may use the provided related entities as expansion hints, but do not hallucinate entities not in the list.

Query: {query}
Related entities: {neighbors}
Rewritten query:"""
