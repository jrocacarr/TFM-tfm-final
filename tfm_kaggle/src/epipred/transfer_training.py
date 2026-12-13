"""Transfer learning from the weekly COVID-19 source domain."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import torch

from .config import ROOT, ensure_dirs, load_yaml
from .deep_training import fit_deep_model


def _temporal_masks(
    data: pd.DataFrame,
    target_col: str,
    train_years: list[int],
    test_years: list[int],
    horizon_weeks: int,
    train_end_inclusive: str | None = None,
):
    dates = pd.to_datetime(data["week_start"])
    years = pd.to_numeric(data["year"], errors="coerce")
    target = pd.to_numeric(data[target_col], errors="coerce")

    valid = target.notna() & np.isfinite(target)
    test_mask = valid & years.isin(test_years)

    if not test_mask.any():
        raise ValueError("No hi ha objectius vàlids en els anys de test.")

    first_test = dates.loc[test_mask].min()
    purge_boundary = first_test - pd.Timedelta(weeks=horizon_weeks)

    train_mask = (
        valid
        & years.isin(train_years)
        & (dates <= purge_boundary)
    )

    if train_end_inclusive:
        train_mask &= dates <= pd.Timestamp(train_end_inclusive)

    if not train_mask.any():
        raise ValueError("No hi ha objectius vàlids en el període de train.")

    if dates.loc[train_mask].max() > purge_boundary:
        raise ValueError("El train supera el límit de purga.")

    return train_mask.to_numpy(), test_mask.to_numpy()


def run_transfer_experiments() -> dict[str, Any]:
    ensure_dirs()

    transfer_cfg = load_yaml("configs/transfer.yaml")
    weekly_cfg = load_yaml("configs/weekly_model.yaml")
    target_cfg = load_yaml("configs/weekly_target.yaml")["target"]
    model_cfg = load_yaml("configs/model.yaml")

    feature_set = transfer_cfg.get(
        "feature_set", "epidemiological"
    )
    feature_names = weekly_cfg["features"][feature_set]
    horizon = int(target_cfg["horizon"])
    target_default = target_cfg["column"]

    default_learning_cfg = model_cfg.get("learning", {})
    random_state = int(
        weekly_cfg["experiment"].get("random_state", 42)
    )

    results: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for disease, disease_cfg in transfer_cfg.get("targets", {}).items():
        if not disease_cfg.get("enabled", True):
            continue

        dataset_relative = disease_cfg["dataset"]
        dataset_path = ROOT / dataset_relative

        if not dataset_path.exists():
            skipped.append({
                "target": disease,
                "reason": f"No existeix el fitxer {dataset_relative}.",
            })
            continue

        train_years = disease_cfg.get("train_years", [])
        test_years = disease_cfg.get("test_years", [])

        if not train_years or not test_years:
            skipped.append({
                "target": disease,
                "reason": (
                    "Cal configurar train_years i test_years "
                    "amb anys presents al CSV."
                ),
            })
            continue

        target_name = disease_cfg.get(
            "target_column", target_default
        )

        data = pd.read_csv(
            dataset_path,
            parse_dates=["week_start"],
        )

        if "year" not in data:
            data["year"] = (
                pd.to_datetime(data["week_start"])
                .dt.isocalendar().year.astype(int)
            )

        required = {
            "iso3", "week_start", "year", target_name,
            *feature_names,
        }
        missing = required - set(data.columns)

        if missing:
            skipped.append({
                "target": disease,
                "reason": (
                    "Falten columnes requerides: "
                    + ", ".join(sorted(missing))
                ),
            })
            continue

        data["week_start"] = pd.to_datetime(data["week_start"])
        data["year"] = pd.to_numeric(data["year"], errors="coerce")
        data[target_name] = pd.to_numeric(
            data[target_name], errors="coerce"
        )

        data = data.sort_values(
            ["iso3", "week_start"]
        ).reset_index(drop=True)

        if data.duplicated(["iso3", "week_start"]).any():
            skipped.append({
                "target": disease,
                "reason": "Hi ha duplicats país-setmana al CSV.",
            })
            continue

        X = (
            data[feature_names]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )

        try:
            train_mask, test_mask = _temporal_masks(
                data,
                target_name,
                train_years,
                test_years,
                horizon,
                disease_cfg.get("train_end_inclusive"),
            )
        except ValueError as exc:
            skipped.append({
                "target": disease,
                "reason": str(exc),
            })
            continue

        print(
            f"\nTRANSFER: {disease} | "
            f"train={int(train_mask.sum())} | "
            f"test={int(test_mask.sum())}"
        )

        for architecture in transfer_cfg.get(
            "architectures", ["lstm", "transformer"]
        ):
            checkpoint_relative = transfer_cfg[
                "source_checkpoints"
            ][architecture]
            checkpoint_path = ROOT / checkpoint_relative

            checkpoint = None
            if checkpoint_path.exists():
                try:
                    checkpoint = torch.load(
                        checkpoint_path,
                        map_location="cpu",
                        weights_only=False,
                    )
                except TypeError:
                    checkpoint = torch.load(
                        checkpoint_path,
                        map_location="cpu",
                    )

            source_features = (
                checkpoint.get("feature_names", [])
                if checkpoint is not None else []
            )

            compatible = (
                checkpoint is not None
                and checkpoint.get("architecture") == architecture
                and source_features == feature_names
            )

            if checkpoint is not None and not compatible:
                skipped.append({
                    "target": f"{disease}/{architecture}",
                    "reason": (
                        "El checkpoint no coincide en arquitectura "
                        "o en noms/ordre dels predictors."
                    ),
                })

            strategies = transfer_cfg.get(
                "strategies",
                ["scratch", "frozen_encoder", "full_finetuning"],
            )

            for strategy in strategies:
                if strategy != "scratch" and not compatible:
                    skipped.append({
                        "target": f"{disease}/{architecture}/{strategy}",
                        "reason": (
                            "No es pot executar la transferència "
                            "sense un checkpoint font compatible."
                        ),
                    })
                    continue

                if strategy == "scratch":
                    initial_state = None
                    learning_cfg = default_learning_cfg
                    source_feature_names = None
                else:
                    initial_state = checkpoint["state_dict"]
                    learning_cfg = checkpoint.get(
                        "learning_config",
                        default_learning_cfg,
                    )
                    source_feature_names = source_features

                prefix = (
                    f"transfer_{disease}_{architecture}_{strategy}"
                )

                try:
                    fitted = fit_deep_model(
                        data,
                        X,
                        feature_names,
                        model_name=architecture,
                        train_mask=train_mask,
                        test_mask=test_mask,
                        target_name=target_name,
                        output_prefix=prefix,
                        learning_cfg=learning_cfg,
                        horizon_weeks=horizon,
                        random_state=random_state,
                        initial_state=initial_state,
                        transfer_strategy=strategy,
                        source_feature_names=source_feature_names,
                    )
                except (ValueError, RuntimeError) as exc:
                    skipped.append({
                        "target": f"{disease}/{architecture}/{strategy}",
                        "reason": str(exc),
                    })
                    continue

                results.append({
                    "target": disease,
                    "architecture": architecture,
                    "strategy": strategy,
                    **fitted["metrics"],
                    "best_epoch": fitted["best_epoch"],
                })

    metrics_dir = ROOT / "results/metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(
        metrics_dir / "transfer_metrics.csv",
        index=False,
    )

    report = {
        "feature_set": feature_set,
        "results": results,
        "skipped": skipped,
    }

    (metrics_dir / "transfer_metrics.json").write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    print("\nRESULTATS DE TRANSFER LEARNING")
    print(pd.DataFrame(results).round(4).to_string(index=False))
    print("\nExperiments omesos:", len(skipped))

    return report