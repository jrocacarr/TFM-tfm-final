from __future__ import annotations

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import yaml

from scipy.stats import spearmanr, kendalltau
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path) -> dict:
    path = Path(config_path)
    if not path.is_absolute():
        path = repository_root() / path

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def prepare_monthly_splits(
    df: pd.DataFrame,
    config: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a purged temporal train/test split."""

    validation = config["validation"]
    target_col = config["target"]["column"]

    required = [
        target_col,
        validation["time_column"],
        validation["group_column"],
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = df.copy()
    time_col = validation["time_column"]
    data[time_col] = pd.to_datetime(data[time_col])

    valid_target = (
        pd.to_numeric(data[target_col], errors="coerce").notna()
        & np.isfinite(pd.to_numeric(data[target_col], errors="coerce"))
    )

    train_end_exclusive = pd.Timestamp(
        validation["train_end_exclusive"]
    )

    train = data.loc[
        valid_target
        & data["year"].isin(validation["train_years"])
        & (data[time_col] < train_end_exclusive)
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
    purge_months = int(validation["purge_months"])
    purge_boundary = first_test_date - pd.DateOffset(
        months=purge_months
    )

    if train[time_col].max() >= purge_boundary:
        raise ValueError(
            "Temporal leakage risk: training labels may overlap "
            "the first test target period."
        )

    return train, test


def build_model(model_name: str, random_state: int = 42) -> Pipeline:
    """Create a preprocessing + estimator pipeline."""

    imputer = SimpleImputer(
        strategy="median",
        add_indicator=True,
        keep_empty_features=True,
    )

    if model_name == "ridge":
        estimator = Ridge(alpha=10.0)
        return Pipeline([
            ("imputer", clone(imputer)),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])

    if model_name == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=3,
            max_features=0.8,
            random_state=random_state,
            n_jobs=-1,
        )
        return Pipeline([
            ("imputer", clone(imputer)),
            ("model", estimator),
        ])

    if model_name == "xgboost":
        estimator = XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            n_estimators=300,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=random_state,
            n_jobs=-1,
            tree_method="hist",
        )
        return Pipeline([
            ("imputer", clone(imputer)),
            ("model", estimator),
        ])

    raise ValueError(f"Unknown model: {model_name}")


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]

    if len(y_true) == 0:
        raise ValueError("No valid observations for evaluation.")

    if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1:
        spearman = float(spearmanr(y_true, y_pred).statistic)
        kendall = float(kendalltau(y_true, y_pred).statistic)
    else:
        spearman = np.nan
        kendall = np.nan

    return {
        "n": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "spearman": spearman,
        "kendall": kendall,
    }


def country_bootstrap_ci(
    y_true,
    y_pred,
    groups,
    repetitions: int = 500,
    random_state: int = 42,
) -> dict:
    """Cluster bootstrap: sample countries, retaining their observations."""

    frame = pd.DataFrame({
        "y": np.asarray(y_true, dtype=float),
        "pred": np.asarray(y_pred, dtype=float),
        "group": np.asarray(groups),
    }).dropna()

    countries = frame["group"].unique()
    if len(countries) < 2:
        return {
            "mae_ci_low": np.nan,
            "mae_ci_high": np.nan,
            "rmse_ci_low": np.nan,
            "rmse_ci_high": np.nan,
        }

    grouped_indices = {
        country: np.flatnonzero(frame["group"].to_numpy() == country)
        for country in countries
    }

    rng = np.random.default_rng(random_state)
    mae_values = []
    rmse_values = []

    for _ in range(repetitions):
        sampled_countries = rng.choice(
            countries,
            size=len(countries),
            replace=True,
        )

        sampled_indices = np.concatenate([
            grouped_indices[country]
            for country in sampled_countries
        ])

        y = frame["y"].to_numpy()[sampled_indices]
        pred = frame["pred"].to_numpy()[sampled_indices]

        mae_values.append(mean_absolute_error(y, pred))
        rmse_values.append(
            np.sqrt(mean_squared_error(y, pred))
        )

    return {
        "mae_ci_low": float(np.percentile(mae_values, 2.5)),
        "mae_ci_high": float(np.percentile(mae_values, 97.5)),
        "rmse_ci_low": float(np.percentile(rmse_values, 2.5)),
        "rmse_ci_high": float(np.percentile(rmse_values, 97.5)),
    }


def run_monthly_experiment(
    config_path: str | Path = "configs/monthly_model.yaml",
) -> pd.DataFrame:
    config = load_config(config_path)
    root = repository_root()
    
    target_config_path = config.get(
        "target_config",
        "configs/monthly_target.yaml"
    )
    target_config = load_config(target_config_path)
    config["target"] = target_config["target"]

    dataset_path = root / config["experiment"]["dataset"]
    output_dir = root / config["experiment"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path, parse_dates=["date"])

    target_col = config["target"]["column"]
    group_col = config["validation"]["group_column"]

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

    train, test = prepare_monthly_splits(df, config)

    print("MONTHLY EXPERIMENT")
    print("Train rows:", len(train))
    print("Test rows:", len(test))
    print("Train countries:", train[group_col].nunique())
    print("Test countries:", test[group_col].nunique())
    print("Train last date:", train["date"].max())
    print("Test first date:", test["date"].min())

    # Identical target-valid rows for both feature sets.
    y_train = train[target_col].astype(float)
    y_test = test[target_col].astype(float)

    results = []
    prediction_frames = []

    # Reference baseline: predicts the training median.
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
        "date": test["date"].to_numpy(),
        "year": test["year"].to_numpy(),
        "y_true": y_test.to_numpy(),
        "y_pred": dummy_pred,
        "feature_set": "median_baseline",
        "model": "dummy_median",
    }))

    for feature_set_name, features in feature_sets.items():
        X_train = train[features].apply(
            pd.to_numeric, errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        X_test = test[features].apply(
            pd.to_numeric, errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        for model_name in config["models"]:
            print(
                f"\nTraining {model_name} | {feature_set_name} "
                f"({len(features)} predictors)"
            )

            pipeline = build_model(
                model_name,
                random_state=config["experiment"]["random_state"],
            )

            with warnings.catch_warnings():
                warnings.simplefilter("default")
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
                "date": test["date"].to_numpy(),
                "year": test["year"].to_numpy(),
                "y_true": y_test.to_numpy(),
                "y_pred": predictions,
                "feature_set": feature_set_name,
                "model": model_name,
            }))

            model_path = output_dir / (
                f"{model_name}_{feature_set_name}.joblib"
            )
            joblib.dump(pipeline, model_path)

    metrics_df = pd.DataFrame(results)
    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    metrics_df.to_csv(output_dir / "monthly_metrics.csv", index=False)
    predictions_df.to_csv(
        output_dir / "monthly_predictions.csv",
        index=False,
    )

    summary = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_countries": int(train[group_col].nunique()),
        "test_countries": int(test[group_col].nunique()),
        "train_last_date": str(train["date"].max().date()),
        "test_first_date": str(test["date"].min().date()),
        "target": target_col,
        "feature_sets": {
            name: len(features)
            for name, features in feature_sets.items()
        },
    }

    with (output_dir / "monthly_run_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)

    print("\nMONTHLY RESULTS")
    print(
        metrics_df[
            ["feature_set", "model", "n", "mae", "rmse", "r2",
             "spearman", "kendall"]
        ].round(4).to_string(index=False)
    )
    print("\nSaved outputs to:", output_dir)

    return metrics_df
