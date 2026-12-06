
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from epipred.evaluation import loro_splits, regression_metrics
from epipred.weekly_training import build_model, country_bootstrap_ci


def main():
    root = Path(__file__).resolve().parents[1]

    config_path = root / "configs" / "weekly_model.yaml"
    target_config_path = root / "configs" / "weekly_target.yaml"

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    with open(target_config_path, encoding="utf-8") as f:
        target_config = yaml.safe_load(f)

    target_col = target_config["target"]["column"]
    time_col = config["validation"]["time_column"]
    group_col = config["validation"]["group_column"]
    region_col = config["validation"]["region_column"]

    dataset_path = root / config["experiment"]["dataset"]
    output_dir = root / "results" / "weekly_loro"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Cargando panel semanal...")
    df = pd.read_csv(dataset_path, parse_dates=[time_col])

    # ---------------------------------------------------------
    # 1. Reconstruir un mapa único ISO3 -> región OMS.
    #    Esto evita que las filas NaN del panel oculten regiones
    #    válidas de un mismo país.
    # ---------------------------------------------------------
    region_map = (
        df.loc[df[region_col].notna(), [group_col, region_col]]
        .drop_duplicates()
    )

    conflicts = (
        region_map.groupby(group_col)[region_col]
        .nunique()
    )
    conflicts = conflicts[conflicts > 1]

    if len(conflicts):
        raise ValueError(
            "Hay países asignados a más de una región: "
            f"{conflicts.index.tolist()}"
        )

    region_map = region_map.drop_duplicates(group_col)

    df = df.drop(columns=[region_col]).merge(
        region_map,
        on=group_col,
        how="left",
        validate="many_to_one",
    )

    print("Filas del panel:", len(df))
    print("Países del panel:", df[group_col].nunique())
    print("Países con región:", df.loc[
        df[region_col].notna(), group_col
    ].nunique())
    print("Países sin región:", df.loc[
        df[region_col].isna(), group_col
    ].nunique())

    # Solo se incluyen países con región OMS conocida.
    df = df.loc[df[region_col].notna()].copy()
    df[region_col] = df[region_col].astype(str)

    # ---------------------------------------------------------
    # 2. Definir los periodos de entrenamiento y test.
    # ---------------------------------------------------------
    validation = config["validation"]

    df[time_col] = pd.to_datetime(df[time_col])
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df[target_col] = pd.to_numeric(
        df[target_col], errors="coerce"
    )

    valid_target = (
        df[target_col].notna()
        & np.isfinite(df[target_col])
    )

    train_end = pd.Timestamp(
        validation["train_end_inclusive"]
    )
    test_years = validation["test_years"]
    train_years = validation["train_years"]
    purge_weeks = int(validation["purge_weeks"])

    train_mask = (
        valid_target
        & df["year"].isin(train_years)
        & (df[time_col] <= train_end)
    ).to_numpy()

    test_mask = (
        valid_target
        & df["year"].isin(test_years)
    ).to_numpy()

    if not train_mask.any() or not test_mask.any():
        raise ValueError("El conjunto de entrenamiento o test está vacío.")

    first_test_date = df.loc[test_mask, time_col].min()
    purge_boundary = (
        first_test_date - pd.Timedelta(weeks=purge_weeks)
    )
    last_train_date = df.loc[train_mask, time_col].max()

    print("\nCONTROL TEMPORAL")
    print("Última semana de entrenamiento:", last_train_date)
    print("Primera semana de test:", first_test_date)
    print("Límite temporal por purga:", purge_boundary)

    if last_train_date > purge_boundary:
        raise ValueError(
            "Posible solapamiento temporal entre entrenamiento y test."
        )

    # ---------------------------------------------------------
    # 3. Definir los modelos candidatos.
    # ---------------------------------------------------------
    epi_features = config["features"]["epidemiological"]
    context_features = config["features"]["contextual"]

    candidates = [
        {
            "feature_set": "epidemiological",
            "model": "ridge",
            "features": epi_features,
        },
        {
            "feature_set": "epidemiological_contextual",
            "model": "random_forest",
            "features": epi_features + context_features,
        },
        {
            "feature_set": "epidemiological_contextual",
            "model": "xgboost",
            "features": epi_features + context_features,
        },
    ]

    all_features = sorted({
        feature
        for candidate in candidates
        for feature in candidate["features"]
    })

    missing = [c for c in all_features if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan variables predictoras: {missing}")

    for feature in all_features:
        df[feature] = (
            pd.to_numeric(df[feature], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )

    # ---------------------------------------------------------
    # 4. Ejecutar Leave-One-WHO-Region-Out.
    # ---------------------------------------------------------
    random_state = config["experiment"]["random_state"]
    repetitions = config["evaluation"]["bootstrap_repetitions"]

    metric_rows = []
    prediction_frames = []

    splits = list(
        loro_splits(
            df,
            train_mask=train_mask,
            test_mask=test_mask,
        )
    )

    print("\nREGIONES QUE SE EVALUARÁN:")
    print([region for region, _, _ in splits])

    if len(splits) < 2:
        raise ValueError("No hay suficientes particiones LORO.")

    for region, train_idx, test_idx in splits:
        train = df.iloc[train_idx].copy()
        test = df.iloc[test_idx].copy()

        if train.empty or test.empty:
            continue

        # Comprobaciones de la partición geográfica.
        train_regions = set(train[region_col].unique())
        test_regions = set(test[region_col].unique())

        if region in train_regions:
            raise AssertionError(
                f"La región {region} aparece en entrenamiento."
            )

        if test_regions != {region}:
            raise AssertionError(
                f"El test no contiene exclusivamente {region}: "
                f"{test_regions}"
            )

        if train[time_col].max() > purge_boundary:
            raise AssertionError(
                f"Solapamiento temporal en región {region}."
            )

        y_train = train[target_col].to_numpy(dtype=float)
        y_test = test[target_col].to_numpy(dtype=float)

        print("\n" + "=" * 70)
        print(f"REGIÓN EXCLUIDA DEL ENTRENAMIENTO: {region}")
        print("Filas train:", len(train))
        print("Países train:", train[group_col].nunique())
        print("Filas test:", len(test))
        print("Países test:", test[group_col].nunique())

        # Referencia: mediana calculada solo en entrenamiento.
        baseline_pred = np.full(
            len(test),
            np.median(y_train),
            dtype=float,
        )

        baseline_metrics = regression_metrics(
            y_test, baseline_pred
        )
        baseline_ci = country_bootstrap_ci(
            y_test,
            baseline_pred,
            test[group_col].to_numpy(),
            repetitions=repetitions,
            random_state=random_state,
        )

        metric_rows.append({
            "region": region,
            "feature_set": "median_baseline",
            "model": "dummy_median",
            "n_train": len(train),
            "n_test": len(test),
            "train_countries": train[group_col].nunique(),
            "test_countries": test[group_col].nunique(),
            **baseline_metrics,
            **baseline_ci,
        })

        prediction_frames.append(pd.DataFrame({
            "iso3": test[group_col].to_numpy(),
            "who_region": region,
            "week_start": test[time_col].to_numpy(),
            "y_true": y_test,
            "y_pred": baseline_pred,
            "feature_set": "median_baseline",
            "model": "dummy_median",
        }))

        # Modelos candidatos.
        for candidate in candidates:
            features = candidate["features"]

            X_train = train[features]
            X_test = test[features]

            model = build_model(
                candidate["model"],
                random_state=random_state,
            )

            print(
                f"Entrenando {candidate['model']} | "
                f"{candidate['feature_set']}"
            )

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            metrics = regression_metrics(y_test, y_pred)
            ci = country_bootstrap_ci(
                y_test,
                y_pred,
                test[group_col].to_numpy(),
                repetitions=repetitions,
                random_state=random_state,
            )

            metric_rows.append({
                "region": region,
                "feature_set": candidate["feature_set"],
                "model": candidate["model"],
                "n_train": len(train),
                "n_test": len(test),
                "train_countries": train[group_col].nunique(),
                "test_countries": test[group_col].nunique(),
                **metrics,
                **ci,
            })

            prediction_frames.append(pd.DataFrame({
                "iso3": test[group_col].to_numpy(),
                "who_region": region,
                "week_start": test[time_col].to_numpy(),
                "y_true": y_test,
                "y_pred": y_pred,
                "feature_set": candidate["feature_set"],
                "model": candidate["model"],
            }))

    # ---------------------------------------------------------
    # 5. Guardar resultados.
    # ---------------------------------------------------------
    metrics_df = pd.DataFrame(metric_rows)
    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    metrics_path = output_dir / "weekly_loro_metrics.csv"
    predictions_path = output_dir / "weekly_loro_predictions.csv"

    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    print("\n" + "=" * 70)
    print("RESULTADOS LORO POR REGIÓN")
    display_cols = [
        "region",
        "feature_set",
        "model",
        "n_train",
        "n_test",
        "train_countries",
        "test_countries",
        "mae",
        "rmse",
        "r2",
        "spearman",
        "kendall",
    ]

    print(
        metrics_df[display_cols]
        .round(4)
        .to_string(index=False)
    )

    print("\nRESUMEN MEDIO POR MODELO")
    print(
        metrics_df.groupby(
            ["feature_set", "model"]
        )[["mae", "rmse", "r2", "spearman", "kendall"]]
        .mean()
        .round(4)
        .to_string()
    )

    print("\nArchivos guardados:")
    print(metrics_path)
    print(predictions_path)


if __name__ == "__main__":
    main()
