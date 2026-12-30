from pathlib import Path

import mlflow
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion

from football_agent.predictor.config import TrainingConfig
from football_agent.predictor.prepare import PROCESSED_DATA_DIR, load_dataset
from football_agent.predictor.registry import (
    CHAMPION_ALIAS,
    MODEL_NAME,
    PRODUCTION_ALIAS,
    load_registered_model,
    promote_run,
)
from football_agent.predictor.train import (
    EXPERIMENT_NAME,
    TRAINING_CONFIG_FILE,
    train_and_record,
)


def retrain_champion(processed_dir: Path) -> ModelVersion:
    """Train the champion's recipe on every season of its dataset, test ones included, and make
    the result the production model. The champion keeps its alias and its test score."""
    champion = MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    config_yaml = mlflow.artifacts.load_text(f"runs:/{champion.run_id}/{TRAINING_CONFIG_FILE}")
    config = TrainingConfig.model_validate(yaml.safe_load(config_yaml))
    _, dataset_config = load_registered_model(CHAMPION_ALIAS)
    _, parts = load_dataset(processed_dir / dataset_config.name)
    rows = pd.concat(parts.values(), ignore_index=True)

    run_name = f"{config.run.name}-production"
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("champion_version", champion.version)
        train_and_record(rows, dataset_config.split.test.last + 1, config, dataset_config)
    return promote_run(run_name, PRODUCTION_ALIAS)


if __name__ == "__main__":
    version = retrain_champion(PROCESSED_DATA_DIR)
    print(f"{MODEL_NAME} version {version.version} is now '{PRODUCTION_ALIAS}'.")
