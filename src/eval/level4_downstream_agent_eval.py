import csv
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
    EXPORTS_PATH,
    LEVEL3_OUT_PATH,
    MODELS,
    RANDOM_SEED,
    LEVEL4_NUM_QUERIES,
    LEVEL4_EXPANSION_TOPK,
    LEVEL4_RETRIEVAL_TOPN,
    LEVEL4_MODEL_NAME,
    LEVEL4_MAX_NEW_TOKENS,
    LEVEL4_TEMPERATURE,
    LEVEL4_TOP_P,
    LEVEL4_CACHE_DIR,
)

from src.eval.level4_prompts import (
    REWRITE_TEMPLATE_BASE,
    REWRITE_TEMPLATE_WITH_NEIGHBORS,
)
from src.eval.llm_client import HFLocalRewriter


# -------------------------
# Timestamped run folder + logging
# -------------------------
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
PROJECT_ROOT = Path(".").resolve()
OUT_DIR = (PROJECT_ROOT / LEVEL3_OUT_PATH / f"level4_{RUN_TIMESTAMP}").resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = OUT_DIR / "level4_eval.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")],
)
logger = logging.getLogger("level4")

CACHE_DIR = (PROJECT_ROOT / LEVEL4_CACHE_DIR / f"{RUN_TIMESTAMP}").resolve()
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------
# Minimal BM25 implementation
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

        self.tfs = []
        self.dlens = []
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


# -------------------------
# Helpers
# -------------------------
def tokenize(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9_/\-]+", text.lower())


def read_tsv_gz(path: Path) -> List[List[str]]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for r in reader:
            rows.append(r)
    return rows


def load_mapping(tt_dir: Path) -> Tuple[Dict[int, str], Dict[int, str]]:
    # format: id \t label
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
                id_to_label[i] = row[1]
            except ValueError:
                continue
        return id_to_label

    id_to_ent = parse(ent_rows)
    id_to_rel = parse(rel_rows)
    logger.info(f"Loaded mappings | entities={len(id_to_ent)} relations={len(id_to_rel)}")
    return id_to_ent, id_to_rel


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
    logger.info(f"Loaded triples | triples={len(triples)}")
    return triples


def normalize_rows(E: np.ndarray) -> np.ndarray:
    X = E.astype(np.float32, copy=True)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms


def topk_neighbors(Xnorm: np.ndarray, head_ids: List[int], topk: int) -> np.ndarray:
    H = Xnorm[np.array(head_ids)]
    sims = H @ Xnorm.T
    k = topk + 1
    idx_part = np.argpartition(-sims, kth=range(k), axis=1)[:, :k]
    selected = np.take_along_axis(sims, idx_part, axis=1)
    order = np.argsort(-selected, axis=1)
    return np.take_along_axis(idx_part, order, axis=1)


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
    logger.info(f"Discovered run folders: {runs}")
    return runs


def rewrite_cached(llm: HFLocalRewriter, cache_file: Path, key: str, prompt: str) -> str:
    if cache_file.exists():
        with cache_file.open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                if obj.get("key") == key:
                    return obj.get("rewrite", "").strip()

    rewrite = llm.rewrite(prompt).strip()
    with cache_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "rewrite": rewrite}, ensure_ascii=False) + "\n")
    return rewrite


def main():
    logger.info("===== Level 4 (LLM Agent) START =====")
    logger.info(f"Model: {LEVEL4_MODEL_NAME}")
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

    model_map = {"TransE": "transe", "ComplEx": "complex", "RotatE": "rotate"}

    summary_rows = []
    rewrites_rows = []

    for ds_key, ds_pretty in [("fb15k237", "FB15k237"), ("codexmedium", "CoDExMedium")]:
        logger.info(f"--- Dataset: {ds_pretty} ---")

        base_run = runs[ds_key]["rotate"]
        tt_dir = base_run / "training_triples"

        id_to_ent, id_to_rel = load_mapping(tt_dir)
        triples = load_numeric_triples(tt_dir)
        num_entities = len(id_to_ent)

        docs = [f"Entity: {id_to_ent[i]}" for i in range(num_entities)]
        bm25 = SimpleBM25([tokenize(d) for d in docs])

        rng = random.Random(RANDOM_SEED)
        idxs = list(range(len(triples)))
        rng.shuffle(idxs)
        n_q = min(LEVEL4_NUM_QUERIES, len(triples))
        test_triples = [triples[i] for i in idxs[:n_q]]
        logger.info(f"Using {n_q} queries (seed={RANDOM_SEED})")

        qids, heads, truths, base_queries = [], [], [], []
        for qi, (h, r, t) in enumerate(test_triples):
            qids.append(f"{ds_pretty}_{qi}")
            heads.append(h)
            truths.append(t)
            base_queries.append(f"{id_to_ent[h]} {id_to_rel[r].replace('_', ' ')}")

        # Load normalized embeddings for each KGE model
        embeddings = {}
        for pretty in MODELS:
            mk = model_map[pretty]
            E = np.load(runs[ds_key][mk] / "entity_embeddings.npy")
            embeddings[mk] = normalize_rows(E)

        # S0: BM25 baseline
        logger.info("Running S0_BM25...")
        runs_s0 = [rank_entities_bm25(bm25, q, LEVEL4_RETRIEVAL_TOPN) for q in base_queries]
        mets = compute_metrics(runs_s0, truths)
        summary_rows.append([ds_pretty, "S0_BM25", "none", n_q, mets["MRR"], mets["Hits@1"], mets["Hits@3"], mets["Hits@10"], mets["NDCG@10"]])

        # S2: BM25 + LLM rewrite
        logger.info("Running S2_BM25_LLM...")
        cache_s2 = CACHE_DIR / f"{ds_pretty}_S2_rewrites.jsonl"
        rew_s2 = []
        for qid, q in zip(qids, base_queries):
            prompt = REWRITE_TEMPLATE_BASE.format(query=q)
            rq = rewrite_cached(llm, cache_s2, key=qid, prompt=prompt)
            rew_s2.append(rq)
            rewrites_rows.append([ds_pretty, qid, "S2_BM25_LLM", "none", q, rq, ""])
        runs_s2 = [rank_entities_bm25(bm25, q, LEVEL4_RETRIEVAL_TOPN) for q in rew_s2]
        mets = compute_metrics(runs_s2, truths)
        summary_rows.append([ds_pretty, "S2_BM25_LLM", "none", n_q, mets["MRR"], mets["Hits@1"], mets["Hits@3"], mets["Hits@10"], mets["NDCG@10"]])

        # S1 and S3 per KGE model
        for pretty in MODELS:
            mk = model_map[pretty]
            X = embeddings[mk]
            neigh = topk_neighbors(X, heads, LEVEL4_EXPANSION_TOPK)

            neighbors_text = []
            expanded = []
            for q, h, row in zip(base_queries, heads, neigh):
                labels = []
                for nid in row.tolist():
                    nid = int(nid)
                    if nid == int(h):
                        continue
                    labels.append(id_to_ent[nid])
                    if len(labels) >= LEVEL4_EXPANSION_TOPK:
                        break
                neighbors_text.append(", ".join(labels))
                expanded.append(q if not labels else q + " " + " ".join(labels))

            # S1: BM25 + KGE
            logger.info(f"Running S1_BM25_KGE ({pretty})...")
            runs_s1 = [rank_entities_bm25(bm25, q, LEVEL4_RETRIEVAL_TOPN) for q in expanded]
            mets = compute_metrics(runs_s1, truths)
            summary_rows.append([ds_pretty, "S1_BM25_KGE", pretty, n_q, mets["MRR"], mets["Hits@1"], mets["Hits@3"], mets["Hits@10"], mets["NDCG@10"]])

            # S3: BM25 + KGE + LLM rewrite
            logger.info(f"Running S3_BM25_KGE_LLM ({pretty})...")
            cache_s3 = CACHE_DIR / f"{ds_pretty}_S3_{pretty}_rewrites.jsonl"
            rew_s3 = []
            for qid, q, neigh_txt in zip(qids, base_queries, neighbors_text):
                prompt = REWRITE_TEMPLATE_WITH_NEIGHBORS.format(query=q, neighbors=neigh_txt)
                rq = rewrite_cached(llm, cache_s3, key=qid, prompt=prompt)
                rew_s3.append(rq)
                rewrites_rows.append([ds_pretty, qid, "S3_BM25_KGE_LLM", pretty, q, rq, neigh_txt])
            runs_s3 = [rank_entities_bm25(bm25, q, LEVEL4_RETRIEVAL_TOPN) for q in rew_s3]
            mets = compute_metrics(runs_s3, truths)
            summary_rows.append([ds_pretty, "S3_BM25_KGE_LLM", pretty, n_q, mets["MRR"], mets["Hits@1"], mets["Hits@3"], mets["Hits@10"], mets["NDCG@10"]])

    # Save outputs
    summary_df = pd.DataFrame(
        summary_rows,
        columns=["Dataset", "System", "KGE_Model", "NumQueries", "MRR", "Hits@1", "Hits@3", "Hits@10", "NDCG@10"],
    )
    rewrites_df = pd.DataFrame(
        rewrites_rows,
        columns=["Dataset", "QID", "System", "KGE_Model", "BaseQuery", "RewrittenQuery", "NeighborsUsed"],
    )

    summary_path = OUT_DIR / f"Level4_Summary_{RUN_TIMESTAMP}.csv"
    rewrites_path = OUT_DIR / f"Level4_Rewrites_{RUN_TIMESTAMP}.csv"

    summary_df.to_csv(summary_path, index=False)
    rewrites_df.to_csv(rewrites_path, index=False)

    logger.info(f"Wrote: {summary_path}")
    logger.info(f"Wrote: {rewrites_path}")
    logger.info("===== Level 4 (LLM Agent) END =====")


if __name__ == "__main__":
    main()
