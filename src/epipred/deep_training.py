"""Leakage-aware weekly MLP, GRU, LSTM and Transformer experiments."""
from __future__ import annotations

import json
import random
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import ROOT, ensure_dirs, load_yaml
from .deep_models import build_deep_model
from .evaluation import loro_splits
from .monthly_training import country_bootstrap_ci, regression_metrics
from .transfer import adapt_encoder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except AttributeError:
        pass


def _device(config: dict) -> torch.device:
    requested = str(config.get("device", "auto")).lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "S'ha sol·licitat CUDA però PyTorch no detecta cap GPU."
        )
    return torch.device(requested)


def _make_sequences(
    data: pd.DataFrame,
    transformed: np.ndarray,
    feature_names: list[str],
    sequence_length: int,
    target_name: str,
):
    """Create uninterrupted country-week sequences.

    Rows with a missing target remain available as historical predictors.
    Only the target at the end of a sequence must be observed.
    """
    required = {"iso3", "week_start", target_name}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Falten columnes per crear seqüències: {sorted(missing)}")

    if len(data) != len(transformed):
        raise ValueError("data i transformed han de tenir la mateixa longitud.")

    if transformed.ndim != 2 or transformed.shape[1] != len(feature_names):
        raise ValueError("Les dimensions dels predictors no coincideixen.")

    frame = data[["iso3", "week_start", target_name]].copy()
    frame["_row"] = np.arange(len(frame))
    frame["week_start"] = pd.to_datetime(frame["week_start"])

    if frame.duplicated(["iso3", "week_start"]).any():
        raise ValueError("Hi ha més d'una fila per país i setmana.")

    values = []
    targets = []
    metadata = []

    for iso3, group in frame.groupby("iso3", sort=True):
        group = group.sort_values("week_start")
        row_ids = group["_row"].to_numpy(dtype=int)
        dates = pd.to_datetime(group["week_start"]).to_numpy()
        target_values = pd.to_numeric(
            group[target_name], errors="coerce"
        ).to_numpy(dtype=float)

        for end in range(sequence_length - 1, len(group)):
            start = end - sequence_length + 1
            window_dates = dates[start:end + 1]

            consecutive = (
                np.diff(window_dates).astype("timedelta64[D]")
                == np.timedelta64(7, "D")
            )
            if not consecutive.all():
                continue

            target = target_values[end]
            if not np.isfinite(target):
                continue

            selected_rows = row_ids[start:end + 1]
            values.append(transformed[selected_rows])
            targets.append(float(target))
            metadata.append({
                "iso3": iso3,
                "week_start": pd.Timestamp(dates[end]),
                "row_index": int(row_ids[end]),
            })

    if not values:
        raise ValueError(
            "No s'han pogut generar seqüències vàlides. "
            "Revisa la continuïtat setmanal i sequence_length."
        )

    return (
        np.stack(values).astype(np.float32),
        np.asarray(targets, dtype=np.float32),
        pd.DataFrame(metadata),
    )


def _fit_model(
    model,
    train_x: np.ndarray,
    train_y: np.ndarray,
    valid_x: np.ndarray,
    valid_y: np.ndarray,
    learning_cfg: dict,
    device: torch.device,
):
    if not len(train_x) or not len(valid_x):
        raise ValueError("Entrenament o validació sense seqüències.")

    batch_size = int(learning_cfg.get("batch_size", 64))
    epochs = int(learning_cfg.get("epochs", 30))
    patience = int(learning_cfg.get("patience", 6))

    train_dataset = TensorDataset(
        torch.tensor(train_x, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.float32),
    )

    generator = torch.Generator().manual_seed(
        int(learning_cfg.get("random_state", 42))
    )

    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(learning_cfg.get("num_workers", 0)),
        generator=generator,
    )

    valid_inputs = torch.tensor(
        valid_x, dtype=torch.float32, device=device
    )
    valid_targets = torch.tensor(
        valid_y, dtype=torch.float32, device=device
    )

    trainable = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad
    ]
    if not trainable:
        raise ValueError("El model no té cap paràmetre entrenable.")

    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(learning_cfg.get("learning_rate", 0.001)),
        weight_decay=float(learning_cfg.get("weight_decay", 1e-5)),
    )
    loss_function = nn.MSELoss()

    history = []
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    min_delta = float(learning_cfg.get("min_delta", 1e-6))

    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses = []

        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_x)
            loss = loss_function(prediction, batch_y)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            validation_prediction = model(valid_inputs)
            validation_loss = float(
                loss_function(
                    validation_prediction, valid_targets
                ).cpu()
            )

        train_loss = float(np.mean(batch_losses))
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
        })

        if validation_loss < best_loss - min_delta:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError("No s'ha pogut obtenir un estat de model vàlid.")

    model.load_state_dict(best_state)
    return model, history, best_epoch


def fit_deep_model(
    data: pd.DataFrame,
    X: pd.DataFrame,
    feature_names: list[str],
    *,
    model_name: str,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    target_name: str,
    output_prefix: str,
    learning_cfg: dict | None = None,
    horizon_weeks: int = 4,
    random_state: int = 42,
    initial_state: dict | None = None,
    transfer_strategy: str = "scratch",
    source_feature_names: list[str] | None = None,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Fit one sequence model using a purged internal validation period."""
    model_cfg = load_yaml("configs/model.yaml")
    learning_cfg = dict(
        learning_cfg or model_cfg.get("learning", {})
    )
    learning_cfg["random_state"] = int(random_state)

    data = data.reset_index(drop=True).copy()
    X = X.reset_index(drop=True).copy()
    train_mask = np.asarray(train_mask, dtype=bool)
    test_mask = np.asarray(test_mask, dtype=bool)

    if len(data) != len(X):
        raise ValueError("data i X han de tenir la mateixa longitud.")
    if len(train_mask) != len(data) or len(test_mask) != len(data):
        raise ValueError("Les màscares train/test no coincideixen amb data.")
    if target_name not in data:
        raise ValueError(f"No existeix l'objectiu {target_name!r}.")

    sequence_length = int(learning_cfg.get("sequence_length", 8))
    if train_mask.sum() < sequence_length + horizon_weeks:
        raise ValueError("Mostres insuficients per entrenar el model.")
    if not test_mask.any():
        raise ValueError("No hi ha observacions de test.")

    set_seed(random_state)
    device = _device(learning_cfg)

    dates = pd.to_datetime(data["week_start"])
    training_dates = pd.DatetimeIndex(
        sorted(dates.loc[train_mask].dropna().unique())
    )

    if len(training_dates) < 3:
        raise ValueError("No hi ha prou dates per crear train i validació.")

    valid_position = min(
        max(int(np.floor(len(training_dates) * 0.8)), 1),
        len(training_dates) - 1,
    )
    valid_start = pd.Timestamp(training_dates[valid_position])
    train_cutoff = valid_start - pd.Timedelta(weeks=horizon_weeks)
    train_start = pd.Timestamp(training_dates.min())

    # Inclou setmanes amb predictors disponibles encara que no tinguin
    # etiqueta observada, però només de països presents al train.
    train_countries = set(data.loc[train_mask, "iso3"].dropna())
    fit_row_mask = (
        data["iso3"].isin(train_countries)
        & dates.ge(train_start)
        & dates.lt(train_cutoff)
    )

    if fit_row_mask.sum() < sequence_length:
        raise ValueError(
            "No hi ha prou files per ajustar el preprocessament."
        )

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True,
    )
    scaler = StandardScaler()

    imputed_fit = imputer.fit_transform(X.loc[fit_row_mask])
    scaler.fit(imputed_fit)
    transformed = scaler.transform(imputer.transform(X))

    sequence_x, sequence_y, sequence_meta = _make_sequences(
        data,
        transformed,
        feature_names,
        sequence_length,
        target_name,
    )

    row_indices = sequence_meta["row_index"].to_numpy(dtype=int)
    sample_dates = pd.to_datetime(sequence_meta["week_start"])

    train_samples = train_mask[row_indices]
    test_samples = test_mask[row_indices]

    fit_samples = (
        train_samples
        & sample_dates.lt(train_cutoff).to_numpy()
    )
    valid_samples = (
        train_samples
        & sample_dates.ge(valid_start).to_numpy()
    )

    if not fit_samples.any() or not valid_samples.any():
        raise ValueError(
            "No hi ha prou seqüències després de la purga interna."
        )
    if not test_samples.any():
        raise ValueError("No s'han generat seqüències de test.")

    model = build_deep_model(
        model_name,
        n_features=transformed.shape[1],
        config=learning_cfg,
        sequence_length=sequence_length,
    )

    if initial_state is not None:
        if source_feature_names != feature_names:
            raise ValueError(
                "Transferència bloquejada: els predictors del domini "
                "font i del domini objectiu no coincideixen."
            )

        source_model = build_deep_model(
            model_name,
            n_features=transformed.shape[1],
            config=learning_cfg,
            sequence_length=sequence_length,
        )
        source_model.load_state_dict(initial_state, strict=True)

        model = adapt_encoder(
            source_model,
            model,
            strategy=transfer_strategy,
        )
    elif transfer_strategy != "scratch":
        raise ValueError(
            "Cal proporcionar initial_state per a una estratègia "
            "de transfer learning."
        )

    model = model.to(device)

    target_scaler = StandardScaler()
    scaled_train_y = target_scaler.fit_transform(
        sequence_y[fit_samples].reshape(-1, 1)
    ).ravel()
    scaled_valid_y = target_scaler.transform(
        sequence_y[valid_samples].reshape(-1, 1)
    ).ravel()

    model, history, best_epoch = _fit_model(
        model,
        sequence_x[fit_samples],
        scaled_train_y,
        sequence_x[valid_samples],
        scaled_valid_y,
        learning_cfg,
        device,
    )

    model.eval()
    test_tensor = torch.tensor(
        sequence_x[test_samples],
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        scaled_predictions = model(test_tensor).detach().cpu().numpy()
        predictions = target_scaler.inverse_transform(
            scaled_predictions.reshape(-1, 1)
        ).ravel()

        attention_array = None
        if model_name == "transformer":
            _, attention = model(
                test_tensor[:1], return_attention=True
            )
            if attention is not None:
                attention_array = attention[0].detach().cpu().numpy()

    test_y = sequence_y[test_samples]
    test_meta = sequence_meta.loc[test_samples].reset_index(drop=True)

    prediction_frame = test_meta.copy()
    prediction_frame["y_true"] = test_y
    prediction_frame["y_pred"] = predictions

    metrics = regression_metrics(test_y, predictions)
    metrics.update(
        country_bootstrap_ci(
            test_y,
            predictions,
            prediction_frame["iso3"].to_numpy(),
            repetitions=500,
            random_state=random_state,
        )
    )

    history_frame = pd.DataFrame(history)

    if save_artifacts:
        metrics_dir = ROOT / "results/metrics"
        model_dir = ROOT / "models"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)

        history_frame.to_csv(
            metrics_dir / f"{output_prefix}_history.csv",
            index=False,
        )
        prediction_frame.to_csv(
            metrics_dir / f"{output_prefix}_predictions.csv",
            index=False,
        )

        joblib.dump(
            {
                "imputer": imputer,
                "scaler": scaler,
                "target_scaler": target_scaler,
                "feature_names": feature_names,
            },
            model_dir / f"{output_prefix}_preprocessing.joblib",
        )

        torch.save(
            {
                "state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "architecture": model_name,
                "n_features": len(feature_names),
                "feature_names": feature_names,
                "sequence_length": sequence_length,
                "learning_config": learning_cfg,
                "target_name": target_name,
                "horizon_weeks": horizon_weeks,
            },
            model_dir / f"{output_prefix}.pt",
        )

        if attention_array is not None:
            pd.DataFrame(attention_array).to_csv(
                metrics_dir / f"{output_prefix}_attention.csv",
                index=False,
            )

    return {
        "model": model,
        "metrics": metrics,
        "history": history_frame,
        "predictions": prediction_frame,
        "best_epoch": best_epoch,
        "feature_names": feature_names,
        "sequence_length": sequence_length,
        "attention": attention_array,
    }


def run_deep_experiments(
    *,
    run_loro: bool = False,
    run_temporal: bool = True,
    feature_sets: list[str] | None = None,
    config_path: str = "configs/weekly_model.yaml",
) -> dict[str, Any]:
    """Train MLP, GRU, LSTM and Transformer on the weekly panel."""
    ensure_dirs()

    config = load_yaml(config_path)
    target_config = load_yaml(
        config.get("target_config", "configs/weekly_target.yaml")
    )["target"]
    learning_cfg = load_yaml("configs/model.yaml").get("learning", {})

    dataset_path = ROOT / config["experiment"]["dataset"]
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"No existeix el panell setmanal: {dataset_path}"
        )

    time_col = config["validation"]["time_column"]
    group_col = config["validation"]["group_column"]
    target_col = target_config["column"]

    data = pd.read_csv(dataset_path, parse_dates=[time_col])
    required = {group_col, time_col, "year", target_col, "who_region"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Falten columnes al panell: {sorted(missing)}")

    data[time_col] = pd.to_datetime(data[time_col])
    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    data[target_col] = pd.to_numeric(data[target_col], errors="coerce")

    data = data.sort_values(
        [group_col, time_col]
    ).reset_index(drop=True)

    if data.duplicated([group_col, time_col]).any():
        raise ValueError("El panell conté duplicats país-setmana.")

    validation = config["validation"]
    target_valid = (
        data[target_col].notna()
        & np.isfinite(data[target_col])
    )

    train_end = pd.Timestamp(validation["train_end_inclusive"])
    test_years = validation["test_years"]
    train_years = validation["train_years"]
    horizon = int(validation["purge_weeks"])

    train_mask = (
        target_valid
        & data["year"].isin(train_years)
        & (data[time_col] <= train_end)
    ).to_numpy()

    test_mask = (
        target_valid
        & data["year"].isin(test_years)
    ).to_numpy()

    if not train_mask.any() or not test_mask.any():
        raise ValueError("La partició temporal no té mostres suficients.")

    first_test = data.loc[test_mask, time_col].min()
    purge_boundary = first_test - pd.Timedelta(weeks=horizon)
    last_train = data.loc[train_mask, time_col].max()

    if last_train > purge_boundary:
        raise ValueError(
            "El train supera el límit de purga de l'horitzó predictiu."
        )

    available_feature_sets = {
        "epidemiological": config["features"]["epidemiological"],
        "epidemiological_contextual": (
            config["features"]["epidemiological"]
            + config["features"]["contextual"]
        ),
    }
    
    feature_sets = feature_sets or list(available_feature_sets)

    metrics_rows = []
    loro_prediction_frames = []
    summaries = {}

    for feature_set in feature_sets:
        if feature_set not in available_feature_sets:
            raise ValueError(f"Feature set desconegut: {feature_set}")
        
        features = available_feature_sets[feature_set]
        missing_features = [c for c in features if c not in data.columns]
        if missing_features:
            raise ValueError(
                f"Falten predictors de {feature_set}: {missing_features}"
            )

        X = (
            data[features]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )

        for architecture in ("mlp", "gru", "lstm", "transformer"):
            prefix = (
                f"deep_{architecture}_epidemiological"
                if feature_set == "epidemiological"
                else f"deep_{architecture}_epidemiological_contextual"
            )

            if run_temporal:
                print(
                    f"\nEntrenant {architecture} | {feature_set} "
                    f"({len(features)} predictors)"
                )

                fitted = fit_deep_model(
                    data,
                    X,
                    features,
                    model_name=architecture,
                    train_mask=train_mask,
                    test_mask=test_mask,
                    target_name=target_col,
                    output_prefix=prefix,
                    learning_cfg=learning_cfg,
                    horizon_weeks=horizon,
                    random_state=int(
                        config["experiment"]["random_state"]
                    ),
                )

                row = {
                    "feature_set": feature_set,
                    "model": architecture,
                    "protocol": "temporal_holdout",
                    **fitted["metrics"],
                    "best_epoch": fitted["best_epoch"],
                }
                metrics_rows.append(row)
                summaries[f"{architecture}_{feature_set}"] = row

            if run_loro:
                for region, region_train, region_test in loro_splits(
                    data,
                    train_mask=train_mask,
                    test_mask=test_mask,
                ):
                    loro_train = np.zeros(len(data), dtype=bool)
                    loro_test = np.zeros(len(data), dtype=bool)
                    loro_train[region_train] = True
                    loro_test[region_test] = True

                    result = fit_deep_model(
                        data,
                        X,
                        features,
                        model_name=architecture,
                        train_mask=loro_train,
                        test_mask=loro_test,
                        target_name=target_col,
                        output_prefix=(
                            f"{prefix}_loro_{region.lower()}"
                        ),
                        learning_cfg=learning_cfg,
                        horizon_weeks=horizon,
                        random_state=int(
                            config["experiment"]["random_state"]
                        ),
                        save_artifacts=False,
                    )

                    metrics_rows.append({
                        "feature_set": feature_set,
                        "model": architecture,
                        "protocol": "loro",
                        "held_out_region": region,
                        **result["metrics"],
                        "best_epoch": result["best_epoch"],
                    })
                    loro_predictions = result["predictions"].copy()
                    loro_predictions["who_region"] = region
                    loro_predictions["feature_set"] = feature_set
                    loro_predictions["model"] = architecture
                    loro_predictions["protocol"] = "loro"
                    loro_predictions["held_out_region"] = region

                    loro_prediction_frames.append(loro_predictions)

        metrics_frame = pd.DataFrame(metrics_rows)
    metrics_dir = ROOT / "results/metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # No sobrescribir las métricas completas si solo ejecutamos LORO
    metrics_filename = (
        "deep_metrics.csv"
        if run_temporal
        else "deep_loro_metrics.csv"
    )

    metrics_frame.to_csv(
        metrics_dir / metrics_filename,
        index=False,
    )

    if run_temporal:
        (metrics_dir / "deep_metrics.json").write_text(
            json.dumps(
                summaries,
                indent=2,
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )

    if loro_prediction_frames:
        loro_predictions = pd.concat(
            loro_prediction_frames,
            ignore_index=True,
        )

        loro_predictions.to_csv(
            metrics_dir / "deep_loro_predictions.csv",
            index=False,
        )

        print(
            "\nPredicciones LORO guardadas:",
            len(loro_predictions),
        )

    print("\nRESULTATS DEEP LEARNING")
    print(metrics_frame.round(4).to_string(index=False))

    return {
        "summary": summaries,
        "all_metrics": metrics_rows,
    }

    return {
        "summary": summaries,
        "all_metrics": metrics_rows,
    }