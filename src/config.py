# Configuration for dataset, training parameters, and paths

DATASET_NAME =  'CoDExMedium' # or 'FB15k237' 
MODELS = ['TransE', 'ComplEx', 'RotatE']    

# Training hyperparameters
EMBEDDING_DIM = 100
NUM_EPOCHS = 10
LEARNING_RATE = 1e-3
RANDOM_SEED = 42

# Directory paths
RAW_PATH = 'data/raw/'               # Local dataset folder
PROCESSED_PATH = 'data/processed/'
EMBEDDING_PATH = 'data/embeddings/'
FAISS_PATH = 'models/faiss_index/'
RESULTS_PATH = 'results/'

USE_LOCAL_DATA = False

TOP_K = 10


# ---- Level 3 (Downstream) Evaluation ----
EXPORTS_PATH = 'exports/'                 # where entity_embeddings.npy + training_triples live
LEVEL3_OUT_PATH = 'results/ir_results/'  # output CSVs here

LEVEL3_NUM_QUERIES = 500                  # increase to 1000/2000 if time permits
LEVEL3_EXPANSION_TOPK = 5                 # number of nearest-neighbor entities to append
LEVEL3_RETRIEVAL_TOPN = 100               # evaluate rank within top-N results


# ---- Level 4 (LLM Agent) ----
LEVEL4_NUM_QUERIES = 500
LEVEL4_EXPANSION_TOPK = 5
LEVEL4_RETRIEVAL_TOPN = 100

LEVEL4_MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
LEVEL4_MAX_NEW_TOKENS = 24
LEVEL4_TEMPERATURE = 0.0
LEVEL4_TOP_P = 1.0

LEVEL4_CACHE_DIR = "results/ir_results/level4_cache/"

