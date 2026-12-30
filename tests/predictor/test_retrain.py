from pathlib import Path

import mlflow
import yaml
from mlflow import MlflowClient

from football_agent.predictor.config import TrainingConfig
from football_agent.predictor.registry import (
    CHAMPION_ALIAS,
    MODEL_NAME,
    PRODUCTION_ALIAS,
    promote_run,
)
from football_agent.predictor.retrain import retrain_champion
from football_agent.predictor.train import run_experiment


def test_retrain_champion_learns_the_test_seasons_without_moving_the_champion(
    tracking: None, dataset_dir: Path, training_config: TrainingConfig
) -> None:
    run_experiment(dataset_dir, training_config)
    champion = promote_run("test-run", CHAMPION_ALIAS)

    production = retrain_champion(dataset_dir.parent)

    client = MlflowClient()
    aliases = client.get_registered_model(MODEL_NAME).aliases
    assert aliases == {CHAMPION_ALIAS: champion.version, PRODUCTION_ALIAS: production.version}
    assert champion.version != production.version
    # The synthetic dataset tests on 2019-20, which only the production model may learn from.
    assert client.get_run(champion.run_id).data.params["fit_seasons"] == "2016-2018"
    assert client.get_run(production.run_id).data.params["fit_seasons"] == "2016-2019"


def test_retrain_champion_keeps_the_recipe_and_stops_on_the_last_season(
    tracking: None, dataset_dir: Path, training_config: TrainingConfig
) -> None:
    training_config.training.early_stopping_rounds = 10
    run_experiment(dataset_dir, training_config)
    champion = promote_run("test-run", CHAMPION_ALIAS)

    production = retrain_champion(dataset_dir.parent)

    params = MlflowClient().get_run(production.run_id).data.params
    assert params["fit_seasons"] == "2016-2018"
    configs = [
        yaml.safe_load(mlflow.artifacts.load_text(f"runs:/{version.run_id}/training_config.yaml"))
        for version in (champion, production)
    ]
    assert configs[0] == configs[1]
