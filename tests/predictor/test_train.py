import io
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import yaml

from football_agent.predictor.config import TrainingConfig, TrainingOptions
from football_agent.predictor.evaluation import OUTCOMES
from football_agent.predictor.features import FEATURE_COLUMNS, build_features
from football_agent.predictor.prepare import load_dataset
from football_agent.predictor.train import (
    EXPERIMENT_NAME,
    MATCH_COLUMNS,
    cross_validate,
    feature_importance,
    fold_parts,
    no_fans_weights,
    recency_weights,
    run_experiment,
    train_model,
    training_weights,
)


def test_train_model_gives_one_probability_column_per_outcome(
    dataset_dir: Path, training_config: TrainingConfig
) -> None:
    _, parts = load_dataset(dataset_dir)

    model = train_model(parts["train"], parts["validation"], training_config)

    assert list(model.classes_) == list(range(len(OUTCOMES)))
    assert model.predict_proba(parts["validation"][FEATURE_COLUMNS]).shape == (
        len(parts["validation"]),
        3,
    )


def test_train_model_with_early_stopping_stops_before_the_iteration_limit(
    dataset_dir: Path, training_config: TrainingConfig
) -> None:
    _, parts = load_dataset(dataset_dir)
    config = training_config.model_copy(deep=True)
    config.model.n_estimators = 500
    config.training.early_stopping_rounds = 5

    model = train_model(parts["train"], parts["validation"], config)

    assert 0 < model.best_iteration_ < 500


def test_recency_weights_halve_every_half_life_before_the_last_season() -> None:
    weights = recency_weights(pd.Series([2016, 2018, 2019, 2020, 2020]), half_life=2)

    assert weights == pytest.approx([0.25, 0.5, 2**-0.5, 1, 1])


def test_recency_weights_count_the_age_from_the_last_season_given() -> None:
    weights = recency_weights(pd.Series([2016, 2017]), half_life=1)

    assert weights == pytest.approx([0.5, 1])


def test_no_fans_weights_cover_2020_03_08_to_2021_06_30_both_included() -> None:
    dates = pd.Series(pd.to_datetime(["2020-03-07", "2020-03-08", "2021-06-30", "2021-07-01"]))

    assert no_fans_weights(dates, weight=0.5).tolist() == [1, 0.5, 0.5, 1]


def test_training_weights_multiply_the_no_fans_and_recency_weights() -> None:
    train = pd.DataFrame(
        {
            "date": pd.to_datetime(["2019-01-05", "2020-10-03", "2021-09-11"]),
            "season": [2018, 2020, 2021],
        }
    )
    options = TrainingOptions(early_stopping_rounds=None, half_life_seasons=1, no_fans_weight=0.5)

    assert training_weights(train, options).tolist() == [0.125, 0.25, 1]


def test_training_weights_are_all_one_by_default() -> None:
    train = pd.DataFrame({"date": pd.to_datetime(["2020-10-03"]), "season": [2020]})

    assert training_weights(train, TrainingOptions(early_stopping_rounds=None)).tolist() == [1]


def test_train_model_with_a_half_life_learns_differently(
    dataset_dir: Path, training_config: TrainingConfig
) -> None:
    _, parts = load_dataset(dataset_dir)
    weighted = training_config.model_copy(deep=True)
    weighted.training.half_life_seasons = 1
    features = parts["validation"][FEATURE_COLUMNS]

    equal_model = train_model(parts["train"], parts["validation"], training_config)
    weighted_model = train_model(parts["train"], parts["validation"], weighted)

    assert not np.allclose(
        equal_model.predict_proba(features), weighted_model.predict_proba(features)
    )


def test_fold_parts_keep_the_season_before_the_scored_one_to_stop_the_training() -> None:
    rows = pd.DataFrame({"season": [2016, 2017, 2018, 2019]})

    fit, stopping, scored = fold_parts(rows, 2019, early_stopping=True)

    assert list(fit["season"]) == [2016, 2017]
    assert list(stopping["season"]) == [2018]
    assert list(scored["season"]) == [2019]


def test_fold_parts_without_early_stopping_fit_on_every_earlier_season() -> None:
    rows = pd.DataFrame({"season": [2016, 2017, 2018, 2019]})

    fit, stopping, scored = fold_parts(rows, 2019, early_stopping=False)

    assert list(fit["season"]) == [2016, 2017, 2018]
    assert stopping.empty
    assert list(scored["season"]) == [2019]


def test_cross_validate_scores_every_match_of_the_validation_seasons(
    league: pd.DataFrame, training_config: TrainingConfig
) -> None:
    rows = build_features(league, window=5)

    scores = cross_validate(rows, range(2018, 2020), training_config)

    assert len(scores) == (rows["season"] >= 2018).sum()
    assert list(scores.columns) == [*MATCH_COLUMNS, "log_loss", "naive_log_loss", "market_log_loss"]
    assert (scores[["log_loss", "naive_log_loss", "market_log_loss"]] > 0).all().all()


@pytest.mark.parametrize(
    ("early_stopping_rounds", "half_life_seasons"),
    [(5, None), (None, 1)],
    ids=["early-stopping", "recency-weights"],
)
def test_cross_validate_never_learns_from_a_later_season(
    league: pd.DataFrame,
    training_config: TrainingConfig,
    early_stopping_rounds: int | None,
    half_life_seasons: float | None,
) -> None:
    config = training_config.model_copy(deep=True)
    config.model.n_estimators = 500
    config.training.early_stopping_rounds = early_stopping_rounds
    config.training.half_life_seasons = half_life_seasons
    rows = build_features(league, window=5)
    later_changed = rows.copy()
    later_changed.loc[later_changed["season"] == 2019, "result"] = "H"

    scores = cross_validate(rows, range(2018, 2020), config)
    scores_with_later_changed = cross_validate(later_changed, range(2018, 2020), config)

    pd.testing.assert_frame_equal(
        scores[scores["season"] == 2018],
        scores_with_later_changed[scores_with_later_changed["season"] == 2018],
    )


def test_feature_importance_gives_split_and_gain_for_every_feature(
    dataset_dir: Path, training_config: TrainingConfig
) -> None:
    _, parts = load_dataset(dataset_dir)
    model = train_model(parts["train"], parts["validation"], training_config)

    importance = feature_importance(model)

    assert set(importance) == {"split", "gain"}
    for values in importance.values():
        assert list(values) == FEATURE_COLUMNS
        assert all(value >= 0 for value in values.values())
    assert sum(importance["split"].values()) > 0


def test_run_experiment_records_data_configs_metrics_and_model(
    dataset_dir: Path,
    training_config: TrainingConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # MLflow writes its database and artifacts relative to the working directory.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")

    metrics = run_experiment(dataset_dir, training_config)

    run = mlflow.search_runs(experiment_names=[EXPERIMENT_NAME], output_format="list")[0]
    assert run.info.run_name == "test-run"
    assert run.data.metrics == pytest.approx({**metrics, "iterations": 100})
    assert set(metrics) == {
        "cv_log_loss_2018",
        "cv_log_loss",
        "cv_naive_log_loss",
        "cv_market_log_loss",
        "cv_gap_closed",
    }
    params = run.data.params
    assert (params["dataset"], params["train_seasons"], params["fit_seasons"]) == (
        "synthetic",
        "2016-2017",
        "2016-2018",
    )
    assert sorted(item.dataset.name for item in run.inputs.dataset_inputs) == [
        "synthetic-training",
        "synthetic-validation",
    ]
    artifacts = run.info.artifact_uri
    match_scores_csv = mlflow.artifacts.load_text(f"{artifacts}/match_scores.csv")
    match_scores = pd.read_csv(io.StringIO(match_scores_csv))
    assert list(match_scores["season"].unique()) == [2018]
    assert match_scores["log_loss"].mean() == pytest.approx(metrics["cv_log_loss"])
    training_yaml = mlflow.artifacts.load_text(f"{artifacts}/training_config.yaml")
    assert yaml.safe_load(training_yaml) == training_config.model_dump()
    assert set(mlflow.artifacts.load_dict(f"{artifacts}/feature_importance.json")) == {
        "split",
        "gain",
    }
    model = mlflow.lightgbm.load_model(f"runs:/{run.info.run_id}/model")
    assert list(model.classes_) == list(range(len(OUTCOMES)))


def test_run_experiment_refuses_a_dataset_without_the_requested_features(
    dataset_dir: Path, training_config: TrainingConfig
) -> None:
    train = pd.read_parquet(dataset_dir / "train.parquet").drop(columns="away_points_avg")
    train.to_parquet(dataset_dir / "train.parquet", index=False)

    with pytest.raises(ValueError, match="away_points_avg"):
        run_experiment(dataset_dir, training_config)
