# Final KGE IR Pipeline

## End-to-End Flow

1. Configure `config.py` for dataset/model parameters.
2. Run `src/train_kge.py` to train TransE, ComplEx, RotatE.
3. Run `src/extract_embeddings.py` to save entity vectors.
4. Run `src/retrieval/semantic_search.py` to create FAISS indices.
5. (Optional) Run `src/eval/ir_pipeline.py` to simulate IR retrieval from queries.

Data format and evaluation matches:
- FB15k-237 and CoDEx-M statistics
- Use of FAISS for semantic indexing
- KGE model training with PyKEEN

Make sure to install dependencies via `requirements.txt`.
