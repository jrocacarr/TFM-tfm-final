
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from epipred.monthly_training import (
    build_model,
    regression_metrics,
    country_bootstrap_ci,
)


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path) -> dict:
    path = Path(config_path)
    if not path.is_absolute():
        path = repository_root() / path

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def prepare_weekly_splits(
    df: pd.DataFrame,
    config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    validation = config["validation"]
    target_col = config["target"]["column"]
    time_col = validation["time_column"]
    group_col = validation["group_column"]

    required = [
        target_col,
        time_col,
        group_col,
        "year",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = df.copy()
    data[time_col] = pd.to_datetime(data[time_col])

    target = pd.to_numeric(data[target_col], errors="coerce")
    valid_target = target.notna() & np.isfinite(target)

    train_end = pd.Timestamp(validation["train_end_inclusive"])

    train = data.loc[
        valid_target
        & data["year"].isin(validation["train_years"])
        & (data[time_col] <= train_end)
    ].copy()

    test = data.loc[
        valid_target
        & data["year"].isin(validation["test_years"])
    ].copy()

    if train.empty or test.empty:
        raise ValueError(
            f"Empty split: train={len(train)}, test={len(test)}"
        )

    first_test_date = test[time_col].min()
    purge_weeks = int(validation["purge_weeks"])
    purge_boundary = (
        first_test_date - pd.Timedelta(weeks=purge_weeks)
    )

    if train[time_col].max() > purge_boundary:
        raise ValueError(
            "Temporal leakage risk: training labels may overlap "
            "the first test target period."
        )

    return train, test


def run_weekly_experiment(
    config_path: str | Path = "configs/weekly_model.yaml",
) -> pd.DataFrame:

    config = load_config(config_path)
    root = repository_root()

    target_config_path = config.get(
        "target_config",
        "configs/weekly_target.yaml",
    )
    target_config = load_config(target_config_path)
    config["target"] = target_config["target"]

    dataset_path = root / config["experiment"]["dataset"]
    output_dir = root / config["experiment"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    time_col = config["validation"]["time_column"]
    group_col = config["validation"]["group_column"]
    target_col = config["target"]["column"]

    df = pd.read_csv(dataset_path, parse_dates=[time_col])

    feature_sets = {
        "epidemiological": config["features"]["epidemiological"],
        "epidemiological_contextual": (
            config["features"]["epidemiological"]
            + config["features"]["contextual"]
        ),
    }

    for name, features in feature_sets.items():
        missing = [c for c in features if c not in df.columns]
        if missing:
            raise ValueError(
                f"Feature set '{name}' has missing columns: {missing}"
            )

    train, test = prepare_weekly_splits(df, config)

    print("WEEKLY EXPERIMENT")
    print("Train rows:", len(train))
    print("Test rows:", len(test))
    print("Train countries:", train[group_col].nunique())
    print("Test countries:", test[group_col].nunique())
    print("Train last week:", train[time_col].max())
    print("Test first week:", test[time_col].min())

    y_train = train[target_col].astype(float)
    y_test = test[target_col].astype(float)

    results = []
    prediction_frames = []

    # Median baseline
    dummy = DummyRegressor(strategy="median")
    dummy.fit(np.zeros((len(train), 1)), y_train)
    dummy_pred = dummy.predict(np.zeros((len(test), 1)))

    dummy_metrics = regression_metrics(y_test, dummy_pred)
    dummy_ci = country_bootstrap_ci(
        y_test,
        dummy_pred,
        test[group_col],
        repetitions=config["evaluation"]["bootstrap_repetitions"],
        random_state=config["experiment"]["random_state"],
    )

    results.append({
        "feature_set": "median_baseline",
        "model": "dummy_median",
        **dummy_metrics,
        **dummy_ci,
    })

    prediction_frames.append(pd.DataFrame({
        "iso3": test[group_col].to_numpy(),
        "week_start": test[time_col].to_numpy(),
        "year": test["year"].to_numpy(),
        "y_true": y_test.to_numpy(),
        "y_pred": dummy_pred,
        "feature_set": "median_baseline",
        "model": "dummy_median",
    }))

    for feature_set_name, features in feature_sets.items():

        X_train = (
            train[features]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )

        X_test = (
            test[features]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )

        for model_name in config["models"]:

            print(
                f"\nTraining {model_name} | {feature_set_name} "
                f"({len(features)} predictors)"
            )

            pipeline = build_model(
                model_name,
                random_state=config["experiment"]["random_state"],
            )

            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

            metrics = regression_metrics(y_test, predictions)
            ci = country_bootstrap_ci(
                y_test,
                predictions,
                test[group_col],
                repetitions=config["evaluation"]["bootstrap_repetitions"],
                random_state=config["experiment"]["random_state"],
            )

            results.append({
                "feature_set": feature_set_name,
                "model": model_name,
                **metrics,
                **ci,
            })

            prediction_frames.append(pd.DataFrame({
                "iso3": test[group_col].to_numpy(),
                "week_start": test[time_col].to_numpy(),
                "year": test["year"].to_numpy(),
                "y_true": y_test.to_numpy(),
                "y_pred": predictions,
                "feature_set": feature_set_name,
                "model": model_name,
            }))

            pipeline_path = output_dir / (
                f"{model_name}_{feature_set_name}.joblib"
            )

            import joblib
            joblib.dump(pipeline, pipeline_path)

    metrics_df = pd.DataFrame(results)
    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    metrics_df.to_csv(
        output_dir / "weekly_metrics.csv",
        index=False,
    )

    predictions_df.to_csv(
        output_dir / "weekly_predictions.csv",
        index=False,
    )

    print("\nWEEKLY RESULTS")
    print(
        metrics_df[
            [
                "feature_set",
                "model",
                "n",
                "mae",
                "rmse",
                "r2",
                "spearman",
                "kendall",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nSaved outputs to:", output_dir)

    return metrics_df
