import csv
import argparse
import gzip
import json
import logging
import math
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    EXPORTS_PATH, LEVEL3_OUT_PATH, MODELS, RANDOM_SEED,
    LEVEL4_NUM_QUERIES, LEVEL4_EXPANSION_TOPK, LEVEL4_RETRIEVAL_TOPN,
    LEVEL4_MODEL_NAME, LEVEL4_MAX_NEW_TOKENS, LEVEL4_TEMPERATURE, LEVEL4_TOP_P,
    LEVEL4_CACHE_DIR,
)

from src.eval.llm_client import HFLocalRewriter
from src.eval.level4_agent_tools import AgentContext, build_tools


# -------------------------
# CLI
# -------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Level 4 Agent Evaluation (Embedding Similarity Retrieval)")
    p.add_argument(
        "--dataset",
        type=str,
        default="both",
        choices=["fb15k237", "codexmedium", "both"],
        help="Which dataset to run. 'both' runs FB15k237 + CoDExMedium.",
    )
    return p.parse_args()


def get_datasets_to_run(dataset_arg: str):
    all_sets = [("fb15k237", "FB15k237"), ("codexmedium", "CoDExMedium")]
    if dataset_arg == "both":
        return all_sets
    return [d for d in all_sets if d[0] == dataset_arg]


# -------------------------
# Run context
# -------------------------
RUN_TS = datetime.now().strftime("%Y%m%d_%H%M%S")
PROJECT_ROOT = Path(".").resolve()
OUT_DIR = (PROJECT_ROOT / LEVEL3_OUT_PATH / f"level4_agent_{RUN_TS}").resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT_DIR / "level4_agent.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")],
)
logger = logging.getLogger("level4_agent")

CACHE_DIR = (PROJECT_ROOT / LEVEL4_CACHE_DIR / f"agent_{RUN_TS}").resolve()
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------
# Metrics (same definitions as Level 3)
# -------------------------
def ndcg_at_10(ranked: List[int], truth: int) -> float:
    try:
        idx = ranked.index(truth)
    except ValueError:
        return 0.0
    if idx >= 10:
        return 0.0
    return 1.0 / math.log2(idx + 2)


def compute_metrics(runs: List[List[int]], truths: List[int]) -> Dict[str, float]:
    n = len(truths)
    hits1 = sum(t in r[:1] for r, t in zip(runs, truths)) / n
    hits3 = sum(t in r[:3] for r, t in zip(runs, truths)) / n
    hits10 = sum(t in r[:10] for r, t in zip(runs, truths)) / n
    rr = 0.0
    nd = 0.0
    for r, t in zip(runs, truths):
        try:
            pos = r.index(t)
            rr += 1.0 / (pos + 1)
        except ValueError:
            pass
        nd += ndcg_at_10(r, t)
    return {"MRR": rr / n, "Hits@1": hits1, "Hits@3": hits3, "Hits@10": hits10, "NDCG@10": nd / n}


# -------------------------
# IO helpers
# -------------------------
def read_tsv_gz(path: Path) -> List[List[str]]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for r in reader:
            rows.append(r)
    return rows


def load_mapping(tt_dir: Path) -> Tuple[Dict[int, str], Dict[int, str]]:
    ent_rows = read_tsv_gz(tt_dir / "entity_to_id.tsv.gz")
    rel_rows = read_tsv_gz(tt_dir / "relation_to_id.tsv.gz")

    def parse(rows):
        id_to_label = {}
        for row in rows:
            if len(row) < 2:
                continue
            if row[0].strip().lower() == "id":
                continue
            try:
                i = int(row[0])
                label = row[1]
                id_to_label[i] = label
            except ValueError:
                continue
        return id_to_label

    return parse(ent_rows), parse(rel_rows)


def load_numeric_triples(tt_dir: Path) -> List[Tuple[int, int, int]]:
    rows = read_tsv_gz(tt_dir / "numeric_triples.tsv.gz")
    triples = []
    for r in rows:
        if len(r) < 3:
            continue
        try:
            triples.append((int(r[0]), int(r[1]), int(r[2])))
        except ValueError:
            continue
    return triples


def normalize_rows(E: np.ndarray) -> np.ndarray:
    X = E.astype(np.float32, copy=True)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms


def discover_runs(exports_dir: Path):
    runs = {}
    for p in exports_dir.iterdir():
        if not p.is_dir():
            continue
        name = p.name.lower()
        if name.startswith("fb15k237_"):
            ds = "fb15k237"
        elif name.startswith("codexmedium_"):
            ds = "codexmedium"
        else:
            continue
        parts = name.split("_")
        if len(parts) < 2:
            continue
        mk = parts[1]
        if mk not in ("transe", "complex", "rotate"):
            continue
        runs.setdefault(ds, {})[mk] = p
    return runs


def cache_get(cache_file: Path, key: str) -> str | None:
    if not cache_file.exists():
        return None
    with cache_file.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("key") == key:
                return obj.get("value")
    return None


def cache_put(cache_file: Path, key: str, value: str) -> None:
    with cache_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


# -------------------------
# Embedding retrieval
# -------------------------
def rank_entities_cosine(Xnorm: np.ndarray, qvec: np.ndarray, topn: int) -> List[int]:
    # qvec shape (d,)
    sims = (qvec.reshape(1, -1) @ Xnorm.T).reshape(-1)
    idx = np.argpartition(-sims, kth=min(topn, sims.shape[0]-1))[:topn]
    idx = idx[np.argsort(-sims[idx])]
    return [int(i) for i in idx]


def parse_neighbor_labels_to_ids(neighbors_str: str, ent_to_id: Dict[str, int], max_k: int) -> List[int]:
    if not neighbors_str:
        return []
    labels = [x.strip() for x in neighbors_str.split(",") if x.strip()]
    out = []
    for lab in labels:
        if lab in ent_to_id:
            out.append(ent_to_id[lab])
        if len(out) >= max_k:
            break
    return out


def build_query_vector(
    Xnorm: np.ndarray,
    head_id: int,
    grounded_id: str,
    neighbors_str: str,
    ent_to_id: Dict[str, int],
    topk: int,
) -> Tuple[np.ndarray, bool]:
    """
    Returns (qvec, used_kg).
    Strategy (minimal + consistent with KGE space):
      - If grounded_id valid: qvec = mean([grounded] + neighbor_ids)
      - Else: qvec = head embedding (fallback)
    """
    used_kg = False

    # default fallback
    qvec = Xnorm[int(head_id)]

    if grounded_id and grounded_id != "NONE":
        try:
            gid = int(grounded_id)
            vecs = [Xnorm[gid]]
            nbr_ids = parse_neighbor_labels_to_ids(neighbors_str, ent_to_id, topk)
            for nid in nbr_ids:
                vecs.append(Xnorm[nid])
            qvec = np.mean(np.stack(vecs, axis=0), axis=0)
            used_kg = True
        except Exception:
            # fallback to head
            qvec = Xnorm[int(head_id)]
            used_kg = False

    return qvec.astype(np.float32), used_kg


# -------------------------
# Eval (dataset is a parameter)
# -------------------------
def eval_one_dataset(
    ds_key: str,
    ds_pretty: str,
    runs: dict,
    llm: HFLocalRewriter,
    summary_rows: list,
    per_query_rows: list,
    actions_rows: list,
):
    logger.info(f"--- Dataset: {ds_pretty} ---")

    model_map = {"TransE": "transe", "ComplEx": "complex", "RotatE": "rotate"}

    base_run = runs[ds_key]["rotate"]
    tt_dir = base_run / "training_triples"
    id_to_ent, id_to_rel = load_mapping(tt_dir)
    ent_to_id = {v: k for k, v in id_to_ent.items()}
    triples = load_numeric_triples(tt_dir)

    rng = random.Random(RANDOM_SEED)
    idxs = list(range(len(triples)))
    rng.shuffle(idxs)
    n_q = min(LEVEL4_NUM_QUERIES, len(triples))
    test_triples = [triples[i] for i in idxs[:n_q]]

    qids, heads, truths, base_queries = [], [], [], []
    for qi, (h, r, t) in enumerate(test_triples):
        qid = f"{ds_pretty}_{qi}"
        qids.append(qid)
        heads.append(h)
        truths.append(t)
        base_queries.append(f"{id_to_ent[h]} {id_to_rel[r].replace('_', ' ')}")

    # We will compute a baseline per model too (optional), but keep one S0:
    # S0 = embedding retrieval using head embedding only (no LLM, no neighbors)
    # Use RotatE embedding space for S0 so it’s fixed.
    E0 = np.load(runs[ds_key]["rotate"] / "entity_embeddings.npy")
    X0 = normalize_rows(E0)

    runs_s0 = [rank_entities_cosine(X0, X0[int(h)], LEVEL4_RETRIEVAL_TOPN) for h in heads]
    mets0 = compute_metrics(runs_s0, truths)
    summary_rows.append([
        ds_pretty, "S0_HEAD_EMB", "none", n_q,
        mets0["MRR"], mets0["Hits@1"], mets0["Hits@3"], mets0["Hits@10"], mets0["NDCG@10"],
    ])

    # Agent variants per KGE model
    for pretty in MODELS:
        mk = model_map[pretty]
        E = np.load(runs[ds_key][mk] / "entity_embeddings.npy")
        Xnorm = normalize_rows(E)

        ctx = AgentContext(
            llm=llm,
            id_to_ent=id_to_ent,
            ent_to_id=ent_to_id,
            Xnorm=Xnorm,
            topk=LEVEL4_EXPANSION_TOPK,
        )
        extract_entity_id, ground_entity, get_neighbors, rewrite_query = build_tools(ctx)

        # caches
        c_ent = CACHE_DIR / f"{ds_pretty}_{pretty}_entity.jsonl"
        c_gid = CACHE_DIR / f"{ds_pretty}_{pretty}_ground.jsonl"
        c_nbr = CACHE_DIR / f"{ds_pretty}_{pretty}_nbr.jsonl"
        c_rw  = CACHE_DIR / f"{ds_pretty}_{pretty}_rewrite.jsonl"

        ranks = []

        for qid, head_id, base_q, truth in zip(qids, heads, base_queries, truths):
            # 1) entity extraction (LLM)
            ent = cache_get(c_ent, qid)
            if ent is None:
                ent = extract_entity_id.invoke({"query": base_q}).strip()
                cache_put(c_ent, qid, ent)

            # 2) grounding (deterministic)
            gid = cache_get(c_gid, qid)
            if gid is None:
                gid = ground_entity.invoke({"entity_token": ent}).strip()
                cache_put(c_gid, qid, gid)

            # 3) neighbors (deterministic)
            nbrs = cache_get(c_nbr, qid)
            if nbrs is None:
                if gid != "NONE":
                    nbrs = get_neighbors.invoke({"entity_id": gid}).strip()
                else:
                    nbrs = ""
                cache_put(c_nbr, qid, nbrs)

            # 4) rewrite (LLM) — kept for audit trail (doesn't drive embedding ranking directly)
            rw = cache_get(c_rw, qid)
            if rw is None:
                if gid != "NONE" and nbrs:
                    rw = rewrite_query.invoke({"query": base_q, "entity_token": ent, "neighbors": nbrs}).strip()
                else:
                    rw = base_q
                cache_put(c_rw, qid, rw)

            # Embedding retrieval query vector (KGE space)
            qvec, used_kg = build_query_vector(
                Xnorm=Xnorm,
                head_id=int(head_id),
                grounded_id=gid,
                neighbors_str=nbrs,
                ent_to_id=ent_to_id,
                topk=LEVEL4_EXPANSION_TOPK,
            )

            ranked = rank_entities_cosine(Xnorm, qvec, LEVEL4_RETRIEVAL_TOPN)
            ranks.append(ranked)

            # actions log
            actions_rows.append([ds_pretty, qid, pretty, base_q, ent, gid, used_kg, nbrs, rw])

            # per-query metrics
            try:
                pos = ranked.index(truth) + 1
                rr = 1.0 / pos
            except ValueError:
                pos = ""
                rr = 0.0

            per_query_rows.append([
                ds_pretty, qid, "S4_AGENT_KGE_EMB", pretty,
                base_q, rw, truth, pos, rr,
                int(pos != "" and int(pos) <= 1),
                int(pos != "" and int(pos) <= 3),
                int(pos != "" and int(pos) <= 10),
                ndcg_at_10(ranked, truth)
            ])

        mets = compute_metrics(ranks, truths)
        summary_rows.append([
            ds_pretty, "S4_AGENT_KGE_EMB", pretty, n_q,
            mets["MRR"], mets["Hits@1"], mets["Hits@3"], mets["Hits@10"], mets["NDCG@10"],
        ])


def main():
    args = parse_args()

    logger.info("===== Level 4 Agent Evaluation START =====")
    logger.info(f"Run: {RUN_TS}")
    logger.info(f"Dataset arg: {args.dataset}")
    logger.info(f"Output dir: {OUT_DIR}")
    logger.info(f"Cache dir : {CACHE_DIR}")
    logger.info(f"HF model  : {LEVEL4_MODEL_NAME}")

    llm = HFLocalRewriter(
        model_name=LEVEL4_MODEL_NAME,
        max_new_tokens=LEVEL4_MAX_NEW_TOKENS,
        temperature=LEVEL4_TEMPERATURE,
        top_p=LEVEL4_TOP_P,
    )

    exports_dir = (PROJECT_ROOT / EXPORTS_PATH).resolve()
    runs = discover_runs(exports_dir)

    summary_rows = []
    per_query_rows = []
    actions_rows = []

    datasets_to_run = get_datasets_to_run(args.dataset)
    logger.info(f"Datasets to run: {datasets_to_run}")

    for ds_key, ds_pretty in datasets_to_run:
        eval_one_dataset(ds_key, ds_pretty, runs, llm, summary_rows, per_query_rows, actions_rows)

    # outputs
    summary_df = pd.DataFrame(
        summary_rows,
        columns=["Dataset", "System", "KGE_Model", "NumQueries", "MRR", "Hits@1", "Hits@3", "Hits@10", "NDCG@10"]
    )
    perq_df = pd.DataFrame(
        per_query_rows,
        columns=[
            "Dataset","QID","System","KGE_Model","BaseQuery","FinalQuery","Truth_Tail_ID",
            "Rank","RR","Hit@1","Hit@3","Hit@10","NDCG@10"
        ]
    )
    actions_df = pd.DataFrame(
        actions_rows,
        columns=["Dataset","QID","KGE_Model","BaseQuery","ExtractedEntity","GroundedEntityID","UsedKG","Neighbors","FinalQuery"]
    )

    p1 = OUT_DIR / f"Level4_Agent_Summary_{RUN_TS}.csv"
    p2 = OUT_DIR / f"Level4_Agent_PerQuery_{RUN_TS}.csv"
    p3 = OUT_DIR / f"Level4_Agent_Actions_{RUN_TS}.csv"

    summary_df.to_csv(p1, index=False)
    perq_df.to_csv(p2, index=False)
    actions_df.to_csv(p3, index=False)

    logger.info(f"Wrote: {p1}")
    logger.info(f"Wrote: {p2}")
    logger.info(f"Wrote: {p3}")
    logger.info("===== Level 4 Agent Evaluation END =====")


if __name__ == "__main__":
    main()
