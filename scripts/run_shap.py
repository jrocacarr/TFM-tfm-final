"""Run Tree SHAP for weekly baselines and Gradient SHAP for deep models."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import torch

from epipred.config import ROOT, load_yaml
from epipred.deep_models import build_deep_model
from epipred.deep_training import _make_sequences
from epipred.interpretability import explain_deep_model
from scripts.run_weekly_shap import main as run_weekly_tree_shap


def run_deep_shap():
    config = load_yaml("configs/weekly_model.yaml")
    target_config = load_yaml("configs/weekly_target.yaml")["target"]

    panel_path = ROOT / config["experiment"]["dataset"]
    if not panel_path.exists():
        raise FileNotFoundError(f"No existeix el panell: {panel_path}")

    data = pd.read_csv(
        panel_path,
        parse_dates=[config["validation"]["time_column"]],
    )

    feature_names = config["features"]["epidemiological"]
    target_name = target_config["column"]

    missing = [
        column for column in feature_names + [target_name]
        if column not in data.columns
    ]
    if missing:
        raise ValueError(f"Falten columnes al panell: {missing}")

    data = data.sort_values(
        ["iso3", "week_start"]
    ).reset_index(drop=True)

    X = (
        data[feature_names]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )

    validation = config["validation"]
    train_years = set(validation["train_years"])
    test_years = set(validation["test_years"])

    rng = np.random.default_rng(
        int(config["experiment"]["random_state"])
    )

    for architecture in ("mlp", "gru", "lstm", "transformer"):
        checkpoint_path = ROOT / f"models/deep_{architecture}.pt"
        preprocessing_path = (
            ROOT / f"models/deep_{architecture}_preprocessing.joblib"
        )

        if not checkpoint_path.exists() or not preprocessing_path.exists():
            print(
                f"S'omet Gradient SHAP per {architecture}: "
                "falta el checkpoint o el preprocessament."
            )
            continue

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        preprocessing = joblib.load(preprocessing_path)

        if checkpoint["feature_names"] != feature_names:
            print(
                f"S'omet {architecture}: els predictors del checkpoint "
                "no coincideixen amb weekly_model.yaml."
            )
            continue

        if preprocessing["feature_names"] != feature_names:
            print(
                f"S'omet {architecture}: els predictors del preprocessament "
                "no coincideixen amb la configuració."
            )
            continue

        transformed = preprocessing["scaler"].transform(
            preprocessing["imputer"].transform(X)
        )

        sequence_x, _, sequence_meta = _make_sequences(
            data,
            transformed,
            feature_names,
            int(checkpoint["sequence_length"]),
            target_name,
        )

        years = (
            pd.to_datetime(sequence_meta["week_start"])
            .dt.isocalendar().year.astype(int)
        )

        background_indices = np.flatnonzero(years.isin(train_years))
        explained_indices = np.flatnonzero(years.isin(test_years))

        if not len(background_indices) or not len(explained_indices):
            print(
                f"S'omet {architecture}: no hi ha seqüències "
                "suficients per a train/test."
            )
            continue

        background_indices = rng.choice(
            background_indices,
            size=min(50, len(background_indices)),
            replace=False,
        )
        explained_indices = rng.choice(
            explained_indices,
            size=min(200, len(explained_indices)),
            replace=False,
        )

        model = build_deep_model(
            architecture,
            n_features=transformed.shape[1],
            config=checkpoint["learning_config"],
            sequence_length=int(checkpoint["sequence_length"]),
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()

        output_dir = ROOT / "results/weekly_shap" / f"deep_{architecture}"

        print(f"\nGradient SHAP: {architecture}")

        explain_deep_model(
            model,
            sequence_x[background_indices],
            sequence_x[explained_indices],
            feature_names,
            output_dir,
            model_name=f"deep_{architecture}",
        )

        print(f"Resultats desats a: {output_dir}")


def main():
    print("=== TREE SHAP: MODELS SETMANALS ===")
    run_weekly_tree_shap()

    print("\n=== GRADIENT SHAP: XARXES NEURONALS ===")
    run_deep_shap()


if __name__ == "__main__":
    main()