# export_embeddings_all.py
import os
import re
import pickle
import shutil
from pathlib import Path

import numpy as np
import torch

from config import RESULTS_PATH  # RESULTS_PATH points to the folder containing run folders


def safe_name(s: str) -> str:
    """Make a filesystem-safe name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def export_one_run(run_dir: Path, out_root: Path) -> bool:
    """
    Export entity embeddings from one PyKEEN run folder.
    Expected structure:
      run_dir/
        model/
          trained_model.pkl
          training_triples/
            entity_to_id.tsv.gz
            relation_to_id.tsv.gz
            numeric_triples.tsv.gz
    """
    model_dir = run_dir / "model"
    model_path = model_dir / "trained_model.pkl"
    triples_dir = model_dir / "training_triples"

    if not model_path.exists():
        return False

    # Use run folder name to build output dir
    out_dir = out_root / safe_name(run_dir.name)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load model and export entity embeddings
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    rep = model.entity_representations[0]
    with torch.no_grad():
        E = rep().detach().cpu().numpy().astype("float32")

    emb_path = out_dir / "entity_embeddings.npy"
    np.save(emb_path, E)

    # 2) Copy triples/mappings for consistency (optional but recommended)
    if triples_dir.exists():
        dst_triples = out_dir / "training_triples"
        dst_triples.mkdir(exist_ok=True)

        for fname in ["entity_to_id.tsv.gz", "relation_to_id.tsv.gz", "numeric_triples.tsv.gz", "base.pth"]:
            src = triples_dir / fname
            if src.exists():
                shutil.copy2(src, dst_triples / fname)

    print(f"[OK] {run_dir.name}")
    print(f"     saved: {emb_path}  shape={E.shape}")
    return True


def export_all(results_path: str, out_root: str = "exports") -> None:
    results_path = Path(results_path).expanduser().resolve()
    out_root = Path(out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if not results_path.exists():
        raise FileNotFoundError(f"RESULTS_PATH not found: {results_path}")

    # Iterate through subfolders (each is a run folder)
    run_dirs = [p for p in results_path.iterdir() if p.is_dir()]
    run_dirs.sort()

    exported = 0
    skipped = 0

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
    print("\nNext: upload the exports/ folder (or the entity_embeddings.npy files) for Level 3 evaluation.")


if __name__ == "__main__":
    export_all(RESULTS_PATH, out_root="exports")
