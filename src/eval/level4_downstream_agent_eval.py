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
from src.eval.level4_prompts import ENTITY_EXTRACT_PROMPT, REWRITE_WITH_NEIGHBORS_PROMPT


# -------------------------
# CLI
# -------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Level 4 Agent Evaluation (choose dataset)")
    p.add_argument(
        "--dataset",
        type=str,
        default="both",
        choices=["fb15k237", "codexmedium", "both"],
        help="Which dataset to run. 'both' runs FB15k237 + CoDExMedium.",
    )
    p.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for HF pipeline generation (entity extraction + rewrite).",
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
# BM25 + utils (same as Level 3)
# -------------------------
class SimpleBM25:
    def __init__(self, corpus_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.N = len(corpus_tokens)
        self.k1 = k1
        self.b = b
        self.avgdl = sum(len(doc) for doc in corpus_tokens) / max(1, self.N)
        df = {}
        for doc in corpus_tokens:
            for t in set(doc):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + (self.N - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tfs, self.dlens = [], []
        for doc in corpus_tokens:
            tf = {}
            for t in doc:
                tf[t] = tf.get(t, 0) + 1
            self.tfs.append(tf)
            self.dlens.append(len(doc))

    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float32)
        for i, tf in enumerate(self.tfs):
            dl = self.dlens[i]
            denom_const = self.k1 * (1 - self.b + self.b * (dl / self.avgdl))
            s = 0.0
            for t in query_tokens:
                f = tf.get(t)
                if not f:
                    continue
                idf = self.idf.get(t, 0.0)
                s += idf * (f * (self.k1 + 1)) / (f + denom_const)
            scores[i] = s
        return scores


def tokenize(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9_/\-]+", text.lower())


def rank_entities_bm25(bm25: SimpleBM25, query: str, topn: int) -> List[int]:
    scores = bm25.get_scores(tokenize(query))
    return [int(i) for i in np.argsort(-scores)[:topn]]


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


def _batch_extract_entities(
    llm: HFLocalRewriter,
    batch_size: int,
    c_ent: Path,
    qids: List[str],
    base_queries: List[str],
):
    missing_qids = []
    prompts = []
    for qid, q in zip(qids, base_queries):
        if cache_get(c_ent, qid) is None:
            prompts.append(ENTITY_EXTRACT_PROMPT.format(query=q))
            missing_qids.append(qid)

    if not prompts:
        return

    logger.info(f"Batch entity extraction: {len(prompts)} prompts (batch_size={batch_size})")
    outs = llm.generate(prompts, stop=["\n"], batch_size=batch_size)

    for qid, out in zip(missing_qids, outs):
        out = (out or "").strip()
        ent = out.split()[0] if out else "NONE"
        cache_put(c_ent, qid, ent)


def _batch_rewrite_queries(
    llm: HFLocalRewriter,
    batch_size: int,
    c_rw: Path,
    rewrite_items: List[Tuple[str, str, str, str]],  # (qid, base_q, ent, nbrs)
):
    missing_qids = []
    prompts = []

    for (qid, base_q, ent, nbrs) in rewrite_items:
        if cache_get(c_rw, qid) is not None:
            continue
        # If no KG neighbors, we keep base query deterministically
        if (not ent) or ent == "NONE" or (not nbrs):
            cache_put(c_rw, qid, base_q)
            continue

        prompts.append(REWRITE_WITH_NEIGHBORS_PROMPT.format(query=base_q, entity=ent, neighbors=nbrs))
        missing_qids.append(qid)

    if not prompts:
        return

    logger.info(f"Batch query rewrite: {len(prompts)} prompts (batch_size={batch_size})")
    outs = llm.generate(prompts, stop=["\n"], batch_size=batch_size)

    for qid, out in zip(missing_qids, outs):
        out = (out or "").strip()
        cache_put(c_rw, qid, out)


def eval_one_dataset(
    ds_key: str,
    ds_pretty: str,
    runs: dict,
    llm: HFLocalRewriter,
    batch_size: int,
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
    num_entities = len(id_to_ent)

    docs = [f"Entity: {id_to_ent[i]}" for i in range(num_entities)]
    bm25 = SimpleBM25([tokenize(d) for d in docs])

    rng = random.Random(RANDOM_SEED)
    idxs = list(range(len(triples)))
    rng.shuffle(idxs)
    n_q = min(LEVEL4_NUM_QUERIES, len(triples))
    test_triples = [triples[i] for i in idxs[:n_q]]

    qids, truths, base_queries = [], [], []
    for qi, (h, r, t) in enumerate(test_triples):
        qid = f"{ds_pretty}_{qi}"
        qids.append(qid)
        truths.append(t)
        base_queries.append(f"{id_to_ent[h]} {id_to_rel[r].replace('_', ' ')}")

    # S0 baseline (Level 3 comparable)
    runs_s0 = [rank_entities_bm25(bm25, q, LEVEL4_RETRIEVAL_TOPN) for q in base_queries]
    mets = compute_metrics(runs_s0, truths)
    summary_rows.append([
        ds_pretty, "S0_BM25", "none", n_q,
        mets["MRR"], mets["Hits@1"], mets["Hits@3"], mets["Hits@10"], mets["NDCG@10"],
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
        # We will use deterministic tools only (grounding + neighbors)
        _, ground_entity, get_neighbors, _ = build_tools(ctx)

        # caches
        c_ent = CACHE_DIR / f"{ds_pretty}_{pretty}_entity.jsonl"
        c_gid = CACHE_DIR / f"{ds_pretty}_{pretty}_ground.jsonl"
        c_nbr = CACHE_DIR / f"{ds_pretty}_{pretty}_nbr.jsonl"
        c_rw  = CACHE_DIR / f"{ds_pretty}_{pretty}_rewrite.jsonl"

        # 1) Batch entity extraction (LLM) for missing items
        _batch_extract_entities(llm, batch_size, c_ent, qids, base_queries)

        # 2) Ground + neighbors (deterministic) and prep rewrite items
        rewrite_items = []
        for qid, base_q in zip(qids, base_queries):
            ent = cache_get(c_ent, qid) or "NONE"

            gid = cache_get(c_gid, qid)
            if gid is None:
                gid = ground_entity.invoke({"entity_token": ent}).strip()
                cache_put(c_gid, qid, gid)

            used_kg = (gid != "NONE")

            nbrs = cache_get(c_nbr, qid)
            if nbrs is None:
                nbrs = get_neighbors.invoke({"entity_id": gid}).strip() if used_kg else ""
                cache_put(c_nbr, qid, nbrs)

            rewrite_items.append((qid, base_q, ent, nbrs))

        # 3) Batch rewrite for missing items
        _batch_rewrite_queries(llm, batch_size, c_rw, rewrite_items)

        # 4) Rank and score
        ranks = []
        for (qid, base_q, ent, nbrs), truth in zip(rewrite_items, truths):
            rw = cache_get(c_rw, qid) or base_q
            ranked = rank_entities_bm25(bm25, rw, LEVEL4_RETRIEVAL_TOPN)
            ranks.append(ranked)

            gid = cache_get(c_gid, qid) or "NONE"
            used_kg = (gid != "NONE")

            actions_rows.append([ds_pretty, qid, pretty, base_q, ent, gid, used_kg, nbrs, rw])

            try:
                pos = ranked.index(truth) + 1
                rr = 1.0 / pos
            except ValueError:
                pos = ""
                rr = 0.0

            per_query_rows.append([
                ds_pretty, qid, "S4_AGENT_KGE_LLM", pretty,
                base_q, rw, truth, pos, rr,
                int(pos != "" and int(pos) <= 1),
                int(pos != "" and int(pos) <= 3),
                int(pos != "" and int(pos) <= 10),
                ndcg_at_10(ranked, truth)
            ])

        mets = compute_metrics(ranks, truths)
        summary_rows.append([
            ds_pretty, "S4_AGENT_KGE_LLM", pretty, n_q,
            mets["MRR"], mets["Hits@1"], mets["Hits@3"], mets["Hits@10"], mets["NDCG@10"],
        ])


def main():
    args = parse_args()

    logger.info("===== Level 4 Agent Evaluation START =====")
    logger.info(f"Run: {RUN_TS}")
    logger.info(f"Dataset arg: {args.dataset}")
    logger.info(f"Batch size : {args.batch_size}")
    logger.info(f"Output dir: {OUT_DIR}")
    logger.info(f"Cache dir : {CACHE_DIR}")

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
        eval_one_dataset(
            ds_key=ds_key,
            ds_pretty=ds_pretty,
            runs=runs,
            llm=llm,
            batch_size=args.batch_size,
            summary_rows=summary_rows,
            per_query_rows=per_query_rows,
            actions_rows=actions_rows,
        )

    summary_df = pd.DataFrame(
        summary_rows,
        columns=["Dataset", "System", "KGE_Model", "NumQueries", "MRR", "Hits@1", "Hits@3", "Hits@10", "NDCG@10"]
    )
    perq_df = pd.DataFrame(
        per_query_rows,
        columns=["Dataset","QID","System","KGE_Model","BaseQuery","FinalQuery","Truth_Tail_ID","Rank","RR","Hit@1","Hit@3","Hit@10","NDCG@10"]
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
