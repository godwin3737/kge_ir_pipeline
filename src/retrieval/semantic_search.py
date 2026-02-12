import faiss
import torch
import os
from config import MODELS, TOP_K

def build_faiss_index(model_name, metric='l2'):
    emb_path = f"data/embeddings/{model_name}_entity_embeddings.pt"
    if not os.path.exists(emb_path):
        raise FileNotFoundError(f"{emb_path} not found")
    embeddings = torch.load(emb_path).numpy()
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim) if metric == 'l2' else faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, f"models/faiss_index/{model_name}_{metric}.index")

if __name__ == "__main__":
    for model in MODELS:
        build_faiss_index(model, metric='l2')
        build_faiss_index(model, metric='cosine')
