from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from langchain_core.tools import tool

from src.eval.llm_client import HFLocalRewriter
from src.eval.level4_prompts import ENTITY_EXTRACT_PROMPT, REWRITE_WITH_NEIGHBORS_PROMPT


@dataclass
class AgentContext:
    llm: HFLocalRewriter
    id_to_ent: Dict[int, str]          # id -> label (e.g., 0->Q100)
    ent_to_id: Dict[str, int]          # label -> id
    Xnorm: np.ndarray                  # normalized entity embeddings
    topk: int


def _topk_neighbors_for_entity(Xnorm: np.ndarray, ent_id: int, topk: int) -> List[int]:
    v = Xnorm[ent_id:ent_id+1]              # (1, d)
    sims = (v @ Xnorm.T).reshape(-1)        # (N,)
    k = topk + 1
    idx = np.argpartition(-sims, kth=range(k))[:k]
    idx = idx[np.argsort(-sims[idx])]
    # remove self
    out = [int(i) for i in idx if int(i) != int(ent_id)]
    return out[:topk]


def build_tools(ctx: AgentContext):
    @tool("extract_entity_id")
    def extract_entity_id(query: str) -> str:
        """Extract a KG entity identifier token from a query (e.g., Q100). Returns 'NONE' if not found."""
        prompt = ENTITY_EXTRACT_PROMPT.format(query=query)
        ent = ctx.llm.generate(prompt, stop=["\n"]).strip()
        ent = ent.split()[0] if ent else "NONE"
        return ent

    @tool("ground_entity")
    def ground_entity(entity_token: str) -> str:
        """Ground entity token to KG entity id. Returns 'NONE' if unknown."""
        if not entity_token or entity_token.upper() == "NONE":
            return "NONE"
        token = entity_token.strip()
        if token in ctx.ent_to_id:
            return str(ctx.ent_to_id[token])
        return "NONE"

    @tool("get_neighbors")
    def get_neighbors(entity_id: str) -> str:
        """Get top-K neighbor entity labels from embeddings for a grounded entity_id."""
        if not entity_id or entity_id == "NONE":
            return ""
        eid = int(entity_id)
        nbr_ids = _topk_neighbors_for_entity(ctx.Xnorm, eid, ctx.topk)
        labels = [ctx.id_to_ent[i] for i in nbr_ids if i in ctx.id_to_ent]
        return ", ".join(labels)

    @tool("rewrite_query")
    def rewrite_query(query: str, entity_token: str, neighbors: str) -> str:
        """Rewrite query using identified entity token + neighbor hints."""
        prompt = REWRITE_WITH_NEIGHBORS_PROMPT.format(
            query=query, entity=entity_token, neighbors=neighbors
        )
        out = ctx.llm.generate(prompt).strip()
        return out

    return extract_entity_id, ground_entity, get_neighbors, rewrite_query
