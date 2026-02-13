ENTITY_EXTRACT_PROMPT = """Extract the entity identifier from the query.
Rules:
- Return ONLY one token (the entity id).
- If multiple candidates exist, return the most likely entity id.
- If none found, return NONE.

Query: {query}
Entity:"""

REWRITE_WITH_NEIGHBORS_PROMPT = """Rewrite the query to improve entity retrieval accuracy.
Rules:
- Preserve the identified entity id token exactly as given.
- You may add terms from the neighbor list to improve retrieval.
- Return ONLY the rewritten query.

Original query: {query}
Identified entity: {entity}
Neighbors: {neighbors}
Rewritten query:"""
