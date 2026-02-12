# extract_embeddings_all.py
import os
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from config import RESULTS_PATH


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def load_trained_model(model_path: Path):
    """
    Many PyKEEN runs store the trained model with torch/pickle internals.
    torch.load properly handles persistent IDs.
    """
    return torch.load(model_path, map_location="cpu", weights_only=False)


def export_one_run(run_dir: Path, out_root: Path) -> bool:
    model_dir = run_dir / "model"
    model_path = model_dir / "trained_model.pkl"
    triples_dir = model_dir / "training_triples"

    if not model_path.exists():
        return False

    out_dir = out_root / safe_name(run_dir.name)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load model safely
    model = load_trained_model(model_path)

    # 2) Extract entity embeddings
    rep = model.entity_representations[0]
    with torch.no_grad():
        E = rep().detach().cpu().numpy().astype("float32")

    emb_path = out_dir / "entity_embeddings.npy"
    np.save(emb_path, E)

    # 3) Copy mappings/triples (recommended)
    if triples_dir.exists():
        dst_triples = out_dir / "training_triples"
        dst_triples.mkdir(exist_ok=True)
        for fname in ["entity_to_id.tsv.gz", "relation_to_id.tsv.gz", "numeric_triples.tsv.gz", "base.pth"]:
            src = triples_dir / fname
            if src.exists():
                shutil.copy2(src, dst_triples / fname)

    print(f"[OK] {run_dir.name} -> {emb_path}  shape={E.shape}")
    return True


def export_all(results_path: str, out_root: str = "exports") -> None:
    results_path = Path(results_path).resolve()
    out_root = Path(out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    run_dirs = sorted([p for p in results_path.iterdir() if p.is_dir()])

    exported, skipped = 0, 0
    for run_dir in run_dirs:
        try:
            ok = export_one_run(run_dir, out_root)
            if ok:
                exported += 1
            else:
                skipped += 1
        except Exception as e:
            skipped += 1
            print(f"[SKIP] {run_dir.name}  reason: {type(e).__name__}: {e}")

    print("\n=== Summary ===")
    print("Results path :", results_path)
    print("Export root  :", out_root)
    print("Exported     :", exported)
    print("Skipped      :", skipped)


if __name__ == "__main__":
    export_all(RESULTS_PATH, out_root=os.path.join(RESULTS_PATH, "..", "exports"))
