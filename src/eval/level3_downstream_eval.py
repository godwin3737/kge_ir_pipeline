import csv
import gzip
import math
import random
import re
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Import from your existing src/config.py
from src.config import (
    EXPORTS_PATH,
    LEVEL3_OUT_PATH,
    MODELS,
    RANDOM_SEED,
    LEVEL3_NUM_QUERIES,
    LEVEL3_EXPANSION_TOPK,
    LEVEL3_RETRIEVAL_TOPN,
)

# -------------------------
# Timestamped run folder + logging (console + file)
# -------------------------
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
PROJECT_ROOT = Path(".").resolve()
OUT_DIR = (PROJECT_ROOT / LEVEL3_OUT_PATH / RUN_TIMESTAMP).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = OUT_DIR / "level3_eval.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")],
)
logger = logging.getLogger("level3")


# -------------------------
# Minimal BM25 implementation (no external deps)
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
    """
    Robust: skips header lines if present.
    Expected files:
      entity_to_id.tsv.gz: label \t id
      relation_to_id.tsv.gz: label \t id
    """
    ent_rows = read_tsv_gz(tt_dir / "entity_to_id.tsv.gz")
    rel_rows = read_tsv_gz(tt_dir / "relation_to_id.tsv.gz")

    def parse(rows):
        out = {}
        for row in rows:
            if len(row) < 2:
                continue
            # skip header-like rows
            a = row[0].strip().lower()
            b = row[1].strip().lower()
            if a in ("label", "entity", "relation") or b in ("id", "index"):
                continue
            try:
                out[row[0]] = int(row[1])
            except ValueError:
                continue
        return out

    ent = parse(ent_rows)
    rel = parse(rel_rows)

    id_to_ent = {i: s for s, i in ent.items()}
    id_to_rel = {i: s for s, i in rel.items()}

    logger.info(f"Loaded mappings from {tt_dir} | entities={len(id_to_ent)} relations={len(id_to_rel)}")
    return id_to_ent, id_to_rel


def load_numeric_triples(tt_dir: Path) -> List[Tuple[int, int, int]]:
    """
    Robust: skips header line if present.
    """
    rows = read_tsv_gz(tt_dir / "numeric_triples.tsv.gz")
    triples = []
    for r in rows:
        if len(r) < 3:
            continue
        try:
            triples.append((int(r[0]), int(r[1]), int(r[2])))
        except ValueError:
            continue
    logger.info(f"Loaded triples from {tt_dir} | triples={len(triples)}")
    return triples


def normalize_rows(E: np.ndarray) -> np.ndarray:
    X = E.astype(np.float32, copy=True)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X /= norms
    return X


def topk_neighbors(Xnorm: np.ndarray, head_ids: List[int], topk: int) -> np.ndarray:
    H = Xnorm[np.array(head_ids)]
    sims = H @ Xnorm.T
    k = topk + 1
    idx_part = np.argpartition(-sims, kth=range(k), axis=1)[:, :k]
    selected_sims = np.take_along_axis(sims, idx_part, axis=1)
    order = np.argsort(-selected_sims, axis=1)
    return np.take_along_axis(idx_part, order, axis=1)


def rank_entities_bm25(bm25: SimpleBM25, query: str, topn: int) -> List[int]:
    scores = bm25.get_scores(tokenize(query))
    idxs = np.argsort(-scores)[:topn]
    return [int(i) for i in idxs]


def ndcg_at_10(ranked_ids: List[int], truth_id: int) -> float:
    try:
        idx = ranked_ids.index(truth_id)
    except ValueError:
        return 0.0
    if idx >= 10:
        return 0.0
    return 1.0 / math.log2(idx + 2)


def compute_metrics(runs: List[List[int]], truths: List[int]) -> Dict[str, float]:
    n = len(truths)
    hits1 = sum(1 for r, t in zip(runs, truths) if t in r[:1]) / n
    hits3 = sum(1 for r, t in zip(runs, truths) if t in r[:3]) / n
    hits10 = sum(1 for r, t in zip(runs, truths) if t in r[:10]) / n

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
# Discover run folders under exports/
# -------------------------
def discover_runs(exports_dir: Path):
    """
    exports/<dataset>_<model>_<timestamp>/
      entity_embeddings.npy
      training_triples/...
    """
    runs = {}
    exports_dir = exports_dir.resolve()

    if not exports_dir.exists():
        raise FileNotFoundError(f"EXPORTS_PATH not found: {exports_dir}")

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

        model_key = parts[1]
        if model_key not in ("transe", "complex", "rotate"):
            continue

        runs.setdefault(ds, {})[model_key] = p

    logger.info(f"Discovered run folders under {exports_dir}: {runs}")
    return runs


def main():
    logger.info("===== Level 3 Downstream Evaluation START =====")
    logger.info(f"Run timestamp: {RUN_TIMESTAMP}")
    logger.info(f"Output dir: {OUT_DIR}")
    logger.info(f"Log file: {LOG_PATH}")

    exports_dir = (PROJECT_ROOT / EXPORTS_PATH).resolve()
    runs = discover_runs(exports_dir)

    # Validate required datasets/models
    for ds in ["fb15k237", "codexmedium"]:
        if ds not in runs:
            raise FileNotFoundError(f"Missing dataset under exports/: {ds}")
        for mk in ["transe", "complex", "rotate"]:
            if mk not in runs[ds]:
                raise FileNotFoundError(f"Missing {ds}_{mk}_* folder under exports/")

    model_map = {"TransE": "transe", "ComplEx": "complex", "RotatE": "rotate"}

    summary_rows = []
    per_query_rows = []

    for ds_key, ds_pretty in [("fb15k237", "FB15k237"), ("codexmedium", "CoDExMedium")]:
        logger.info(f"--- Dataset: {ds_pretty} ---")

        base_run = runs[ds_key]["rotate"]
        tt_dir = base_run / "training_triples"

        id_to_ent, id_to_rel = load_mapping(tt_dir)
        triples = load_numeric_triples(tt_dir)
        num_entities = len(id_to_ent)

        # Load embeddings for each model
        embeddings = {}
        for pretty in MODELS:
            if pretty not in model_map:
                raise ValueError(f"MODELS contains unexpected value: {pretty}. Expected one of {list(model_map.keys())}")
            mk = model_map[pretty]
            emb_path = runs[ds_key][mk] / "entity_embeddings.npy"
            if not emb_path.exists():
                raise FileNotFoundError(f"Embedding file missing: {emb_path}")
            E = np.load(emb_path)
            if E.shape[0] != num_entities:
                raise ValueError(f"{ds_pretty}-{pretty}: embeddings rows {E.shape[0]} != entities {num_entities}")
            embeddings[mk] = E
            logger.info(f"Loaded embeddings: {ds_pretty}-{pretty} shape={E.shape}")

        # BM25 corpus
        docs = [f"Entity: {id_to_ent[i]}" for i in range(num_entities)]
        corpus_tokens = [tokenize(d) for d in docs]
        bm25 = SimpleBM25(corpus_tokens)

        rng = random.Random(RANDOM_SEED)
        idxs = list(range(len(triples)))
        rng.shuffle(idxs)

        n_q = min(LEVEL3_NUM_QUERIES, len(triples))
        test_triples = [triples[i] for i in idxs[:n_q]]
        logger.info(f"Using {n_q} queries (seed={RANDOM_SEED})")

        qids, base_queries, truths, heads = [], [], [], []
        for qi, (h, r, t) in enumerate(test_triples):
            qids.append(f"{ds_pretty}_{qi}")
            base_queries.append(f"{id_to_ent[h]} {id_to_rel[r].replace('_',' ')}")
            truths.append(t)
            heads.append(h)

        # ---- Baseline BM25
        logger.info("Running BM25 baseline...")
        baseline_runs = [rank_entities_bm25(bm25, q, LEVEL3_RETRIEVAL_TOPN) for q in base_queries]
        mets = compute_metrics(baseline_runs, truths)

        summary_rows.append([
            ds_pretty, "BM25", "baseline",
            LEVEL3_EXPANSION_TOPK, n_q,
            mets["MRR"], mets["Hits@1"], mets["Hits@3"], mets["Hits@10"], mets["NDCG@10"]
        ])

        for qid, q, t, ranked in zip(qids, base_queries, truths, baseline_runs):
            try:
                pos = ranked.index(t) + 1
                rr = 1.0 / pos
            except ValueError:
                pos = ""
                rr = 0.0
            per_query_rows.append([
                ds_pretty, qid, "BM25", "baseline", q, t, pos, rr,
                int(pos != "" and int(pos) <= 1),
                int(pos != "" and int(pos) <= 3),
                int(pos != "" and int(pos) <= 10),
                ndcg_at_10(ranked, t)
            ])

        # ---- BM25 + KGE for each model
        for pretty in MODELS:
            mk = model_map[pretty]
            logger.info(f"Running BM25+KGE ({pretty})...")

            Xnorm = normalize_rows(embeddings[mk])
            neigh = topk_neighbors(Xnorm, heads, LEVEL3_EXPANSION_TOPK)

            expanded_queries = []
            for q, h, row in zip(base_queries, heads, neigh):
                exp_labels = []
                for nid in row.tolist():
                    nid = int(nid)
                    if nid == int(h):
                        continue
                    exp_labels.append(id_to_ent[nid])
                    if len(exp_labels) >= LEVEL3_EXPANSION_TOPK:
                        break
                expanded_queries.append(q if not exp_labels else q + " " + " ".join(exp_labels))

            runs_kge = [rank_entities_bm25(bm25, qx, LEVEL3_RETRIEVAL_TOPN) for qx in expanded_queries]
            mets = compute_metrics(runs_kge, truths)

            summary_rows.append([
                ds_pretty, "BM25+KGE", pretty,
                LEVEL3_EXPANSION_TOPK, n_q,
                mets["MRR"], mets["Hits@1"], mets["Hits@3"], mets["Hits@10"], mets["NDCG@10"]
            ])

            for qid, qx, t, ranked in zip(qids, expanded_queries, truths, runs_kge):
                try:
                    pos = ranked.index(t) + 1
                    rr = 1.0 / pos
                except ValueError:
                    pos = ""
                    rr = 0.0
                per_query_rows.append([
                    ds_pretty, qid, "BM25+KGE", pretty, qx, t, pos, rr,
                    int(pos != "" and int(pos) <= 1),
                    int(pos != "" and int(pos) <= 3),
                    int(pos != "" and int(pos) <= 10),
                    ndcg_at_10(ranked, t)
                ])

    # Save outputs
    summary_df = pd.DataFrame(
        summary_rows,
        columns=["Dataset", "System", "KGE_Model", "ExpansionTopK", "NumQueries",
                 "MRR", "Hits@1", "Hits@3", "Hits@10", "NDCG@10"]
    )
    per_query_df = pd.DataFrame(
        per_query_rows,
        columns=["Dataset", "QID", "System", "KGE_Model", "Query", "Truth_Tail_ID",
                 "Rank", "RR", "Hit@1", "Hit@3", "Hit@10", "NDCG@10"]
    )

    summary_path = OUT_DIR / f"Level3_Downstream_Summary_{RUN_TIMESTAMP}.csv"
    per_query_path = OUT_DIR / f"Level3_Downstream_PerQuery_{RUN_TIMESTAMP}.csv"

    summary_df.to_csv(summary_path, index=False)
    per_query_df.to_csv(per_query_path, index=False)

    logger.info(f"✅ Wrote: {summary_path}")
    logger.info(f"✅ Wrote: {per_query_path}")
    logger.info("===== Level 3 Downstream Evaluation END =====")


if __name__ == "__main__":
    main()
