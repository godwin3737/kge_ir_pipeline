from pykeen.pipeline import pipeline
from sklearn import metrics
from config import DATASET_NAME, MODELS, NUM_EPOCHS, EMBEDDING_DIM, USE_LOCAL_DATA
import logging
import os
from datetime import datetime
from config import RESULTS_PATH
from load_data import load_kg_dataset

if USE_LOCAL_DATA:
    training, testing, validation = load_kg_dataset()


def setup_logger_for_model(model_name):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(RESULTS_PATH, f"{DATASET_NAME}_{model_name}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    log_path = os.path.join(run_dir, 'training.log')
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
    )

    logging.info(f"Starting training for model: {model_name} on dataset: {DATASET_NAME}")
    return run_dir

def train_all_models():
    for model in MODELS:
        run_dir = setup_logger_for_model(model.lower())
        if USE_LOCAL_DATA:
            result = pipeline(
                training=training,
                validation=validation,
                testing=testing,
                model=model,
                training_kwargs=dict(num_epochs=NUM_EPOCHS),
                model_kwargs=dict(embedding_dim=EMBEDDING_DIM),
            )
        else:
            result = pipeline(
                dataset=DATASET_NAME,
                model=model,
                training_kwargs=dict(num_epochs=NUM_EPOCHS),
                model_kwargs=dict(embedding_dim=EMBEDDING_DIM),
            )
            metrics = result.get_metric_results()
            logging.info(f"Evaluation Metrics:\n{metrics}")
            result.save_to_directory(os.path.join(run_dir, 'model'))

if __name__ == "__main__":
    train_all_models()
