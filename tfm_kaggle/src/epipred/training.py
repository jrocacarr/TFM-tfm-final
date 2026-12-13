"""Experiment orchestration for the Random Forest and XGBoost baselines."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from .config import ROOT, ensure_dirs, load_yaml
from .evaluation import (
    bootstrap_ci, loro_splits, regression_metrics,
    temporal_cv_splits, temporal_holdout_masks,
)
from .features import make_xy
from .models import get_models, tune_model


def _json_safe(value: Any):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value) if not isinstance(value, (dict, list, tuple)) else False:
        return None
    return value


def _metrics_row(model_name, protocol, y_true, y_pred, *, region=None, fold=None):
    row = {"model": model_name, "protocol": protocol, **regression_metrics(y_true, y_pred)}
    if region is not None:
        row["held_out_region"] = region
    if fold is not None:
        row["fold"] = int(fold)
    return row


def _save_feature_importance(model, feature_names: list[str], output: Path) -> None:
    estimator = model.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return
    importances = np.asarray(estimator.feature_importances_, dtype=float)
    names = list(feature_names)
    if len(importances) > len(names):
        names += [f"missing_indicator_{index + 1}" for index in range(len(importances) - len(names))]
    frame = pd.DataFrame({"feature": names[:len(importances)], "importance": importances})
    frame.sort_values("importance", ascending=False).to_csv(output, index=False)


def run_baseline_experiments(
    dataset_path: str | Path | None = None,
    *,
    run_loro: bool = True,
) -> dict[str, Any]:
    """Run temporal holdout, temporal CV and optional WHO-region LORO experiments.

    Temporal holdout models are tuned exclusively inside the training period. The
    independent holdout remains untouched by hyperparameter selection. LORO trains
    on non-held-out WHO regions during configured train years and tests on the
    held-out region during configured test years.
    """
    ensure_dirs()
    cfg = load_yaml("configs/model.yaml")
    target_cfg = load_yaml("configs/target.yaml")["target"]
    data_path = Path(dataset_path) if dataset_path else ROOT / "data/processed/country_weekly.csv"
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    if not data_path.exists():
        raise FileNotFoundError(f"No s'ha trobat el conjunt preprocessat: {data_path}")

    raw = pd.read_csv(data_path, parse_dates=["week_start"])
    data, X, y, feature_names = make_xy(raw)
    data = data.reset_index(drop=True)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    horizon = int(target_cfg.get("horizon_weeks", 4))
    train_mask, test_mask = temporal_holdout_masks(
        data, cfg["train_years"], cfg["test_years"], horizon_weeks=horizon,
    )
    if not train_mask.any() or not test_mask.any():
        raise ValueError("La separació temporal no ha produït mostres train i test.")

    train_data = data.loc[train_mask].reset_index(drop=True)
    X_train = X.loc[train_mask].reset_index(drop=True)
    y_train = y.loc[train_mask].reset_index(drop=True)
    test_data = data.loc[test_mask].reset_index(drop=True)
    X_test = X.loc[test_mask].reset_index(drop=True)
    y_test = y.loc[test_mask].reset_index(drop=True)

    n_splits = int(cfg.get("n_splits", 5))
    cv_splits = temporal_cv_splits(train_data, n_splits=n_splits, horizon_weeks=horizon)
    bootstrap_repetitions = int(cfg.get("bootstrap_repetitions", 1000))
    random_state = int(cfg.get("random_state", 42))

    metrics_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    summary: dict[str, Any] = {
        "target": target_cfg,
        "train_years": cfg["train_years"],
        "test_years": cfg["test_years"],
        "purge_gap_weeks": horizon,
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "n_features": len(feature_names),
        "features": feature_names,
        "models": {},
    }

    for model_name, estimator in get_models(random_state).items():
        # Temporal CV uses default hyperparameters to provide a separate assessment
        # of the modelling approach; tuning is performed afterwards on train only.
        fold_scores = []
        for fold_number, (fold_train, fold_valid) in enumerate(cv_splits, start=1):
            fold_model = clone(estimator)
            fold_model.fit(X_train.iloc[fold_train], y_train.iloc[fold_train])
            fold_prediction = fold_model.predict(X_train.iloc[fold_valid])
            fold_data = train_data.iloc[fold_valid]
            row = _metrics_row(
                model_name, "temporal_cv", y_train.iloc[fold_valid], fold_prediction,
                fold=fold_number,
            )
            metrics_rows.append(row)
            fold_scores.append(row)
            prediction_frames.append(pd.DataFrame({
                "model": model_name,
                "protocol": "temporal_cv",
                "fold": fold_number,
                "iso3": fold_data["iso3"].to_numpy() if "iso3" in fold_data else None,
                "country": fold_data["country"].to_numpy() if "country" in fold_data else None,
                "who_region": fold_data["who_region"].to_numpy() if "who_region" in fold_data else None,
                "week_start": fold_data["week_start"].to_numpy() if "week_start" in fold_data else None,
                "y_true": y_train.iloc[fold_valid].to_numpy(),
                "y_pred": fold_prediction,
            }))

        search = tune_model(
            estimator, X_train, y_train, cv_splits,
            n_jobs=int(cfg.get("n_jobs", -1)),
            n_iter=int(cfg.get("random_search_iterations", 12)),
            random_state=random_state,
        )
        best_model = search.best_estimator_
        test_prediction = best_model.predict(X_test)
        holdout_metrics = _metrics_row(model_name, "temporal_holdout", y_test, test_prediction)
        holdout_metrics["bootstrap_95ci"] = bootstrap_ci(
            y_test, test_prediction,
            repetitions=bootstrap_repetitions,
            seed=random_state,
            groups=test_data["iso3"].to_numpy() if "iso3" in test_data else None,
        )
        holdout_metrics["best_params"] = search.best_params_
        metrics_rows.append(holdout_metrics)
        prediction_frames.append(pd.DataFrame({
            "model": model_name,
            "protocol": "temporal_holdout",
            "fold": np.nan,
            "iso3": test_data.get("iso3"),
            "country": test_data.get("country"),
            "who_region": test_data.get("who_region"),
            "week_start": test_data.get("week_start"),
            "y_true": y_test.to_numpy(),
            "y_pred": test_prediction,
        }))

        model_path = ROOT / f"models/{model_name}.joblib"
        joblib.dump(best_model, model_path)
        _save_feature_importance(best_model, feature_names, ROOT / f"results/metrics/{model_name}_feature_importance.csv")
        summary["models"][model_name] = {
            "best_params": search.best_params_,
            "best_cv_rmse": float(-search.best_score_),
            "temporal_holdout": holdout_metrics,
            "temporal_cv_default": fold_scores,
            "model_path": str(model_path.relative_to(ROOT)),
        }

        if run_loro:
            for region, region_train_idx, region_test_idx in loro_splits(
                data, train_mask=train_mask, test_mask=test_mask,
            ):
                region_model = clone(estimator)
                region_model.fit(X.iloc[region_train_idx], y.iloc[region_train_idx])
                region_prediction = region_model.predict(X.iloc[region_test_idx])
                region_data = data.iloc[region_test_idx]
                region_y = y.iloc[region_test_idx]
                row = _metrics_row(
                    model_name, "loro", region_y, region_prediction, region=region,
                )
                metrics_rows.append(row)
                prediction_frames.append(pd.DataFrame({
                    "model": model_name,
                    "protocol": "loro",
                    "fold": np.nan,
                    "iso3": region_data["iso3"].to_numpy() if "iso3" in region_data else None,
                    "country": region_data["country"].to_numpy() if "country" in region_data else None,
                    "who_region": region_data["who_region"].to_numpy() if "who_region" in region_data else None,
                    "week_start": region_data["week_start"].to_numpy() if "week_start" in region_data else None,
                    "y_true": region_y.to_numpy(),
                    "y_pred": region_prediction,
                }))

    metrics_frame = pd.DataFrame(metrics_rows)
    metrics_dir = ROOT / "results/metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_frame.to_csv(metrics_dir / "baseline_metrics.csv", index=False)
    (metrics_dir / "baseline_metrics.json").write_text(
        json.dumps(_json_safe(summary), indent=2, ensure_ascii=False), encoding="utf-8",
    )
    if prediction_frames:
        pd.concat(prediction_frames, ignore_index=True).to_csv(
            metrics_dir / "baseline_predictions.csv", index=False,
        )
    return summary
