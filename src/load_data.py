import os
import random
import numpy as np
import torch
from pykeen.triples import TriplesFactory
from pykeen.datasets import get_dataset
from config import DATASET_NAME, RAW_PATH, RANDOM_SEED, USE_LOCAL_DATA

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_kg_dataset():
    set_seed(RANDOM_SEED)

    if not USE_LOCAL_DATA:
        print(f" Loading dataset from PyKEEN registry: {DATASET_NAME}")
        dataset = get_dataset(dataset=DATASET_NAME)
        return dataset.training, dataset.testing, dataset.validation

    print(f" Loading dataset from local path: data/raw/{DATASET_NAME}/")
    base_path = os.path.join(RAW_PATH, DATASET_NAME)
    train_path = os.path.join(base_path, "train.txt")
    valid_path = os.path.join(base_path, "valid.txt")
    test_path = os.path.join(base_path, "test.txt")

    if not all(os.path.exists(p) for p in [train_path, valid_path, test_path]):
        raise FileNotFoundError("One or more dataset files are missing in: " + base_path)

    training = TriplesFactory.from_path(train_path)
    validation = TriplesFactory.from_path(valid_path)
    testing = TriplesFactory.from_path(test_path)

    return training, testing, validation
