import torch
import os
from pykeen.pipeline import pipeline
from config import MODELS

def extract_embeddings():
    for model in MODELS:
        path = f"models/{model.lower()}/"
        if not os.path.exists(path):
            continue
        entity_emb = torch.load(path + "trained_model.pkl").entity_representations[0]().cpu().detach()
        torch.save(entity_emb, f"data/embeddings/{model}_entity_embeddings.pt")

if __name__ == "__main__":
    extract_embeddings()
