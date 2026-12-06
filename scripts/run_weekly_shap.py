
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

PANEL_PATH = ROOT / "data" / "processed" / "weekly_model_panel_candidate.csv"
MODEL_DIR = ROOT / "results" / "weekly"
OUTPUT_DIR = ROOT / "results" / "weekly_shap"

# Nombre REAL de la columna del objetivo en el panel.
TARGET = "target_future_deaths_per_100k_4w"

TEST_YEAR = 2023
MAX_SAMPLES = 1000
RANDOM_STATE = 42


MODEL_SPECS = {
    "xgboost_epidemiological": "xgboost_epidemiological.joblib",
    "random_forest_epidemiological_contextual":
        "random_forest_epidemiological_contextual.joblib",
    "xgboost_epidemiological_contextual":
        "xgboost_epidemiological_contextual.joblib",
}


def get_original_features(model):
    """Recupera los predictores originales en el orden de entrenamiento."""

    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    if "imputer" in model.named_steps:
        imputer = model.named_steps["imputer"]

        if hasattr(imputer, "feature_names_in_"):
            return list(imputer.feature_names_in_)

    raise ValueError(
        "No se pueden recuperar los nombres de las variables originales."
    )


def transform_features(model, X):
    """Aplica el imputador del pipeline y recupera nombres transformados."""

    if "imputer" not in model.named_steps:
        raise ValueError("El modelo no contiene una etapa 'imputer'.")

    imputer = model.named_steps["imputer"]
    transformed = imputer.transform(X)

    try:
        feature_names = list(imputer.get_feature_names_out(X.columns))
    except (AttributeError, TypeError):
        feature_names = [
            f"feature_{i}" for i in range(transformed.shape[1])
        ]

    if len(feature_names) != transformed.shape[1]:
        feature_names = [
            f"feature_{i}" for i in range(transformed.shape[1])
        ]

    return transformed, feature_names


def normalize_shap_values(values):
    """Convierte la salida SHAP en una matriz bidimensional."""

    if isinstance(values, list):
        values = values[0]

    values = np.asarray(values)

    if values.ndim == 3:
        values = values[:, :, 0]

    if values.ndim != 2:
        raise ValueError(
            f"Dimensiones SHAP inesperadas: {values.shape}"
        )

    return values


def explain_weekly_model(model, X, model_name):
    """Calcula SHAP y guarda resultados numéricos y gráficos."""

    model_output = OUTPUT_DIR / model_name
    model_output.mkdir(parents=True, exist_ok=True)

    estimator = model.named_steps["model"]

    transformed, feature_names = transform_features(model, X)

    expected_features = getattr(estimator, "n_features_in_", None)

    if (
        expected_features is not None
        and expected_features != transformed.shape[1]
    ):
        raise ValueError(
            f"{model_name}: el estimador espera {expected_features} "
            f"variables transformadas, pero el imputador genera "
            f"{transformed.shape[1]}."
        )

    print("Variables originales:", X.shape[1])
    print("Variables transformadas:", transformed.shape[1])

    print("Calculando valores SHAP...")

    explainer = shap.TreeExplainer(estimator)
    raw_values = explainer.shap_values(transformed)
    shap_values = normalize_shap_values(raw_values)

    if shap_values.shape[1] != len(feature_names):
        raise ValueError(
            "El número de valores SHAP no coincide con los nombres "
            f"de variables: {shap_values.shape[1]} frente a "
            f"{len(feature_names)}."
        )

    explanation = shap.Explanation(
        values=shap_values,
        data=transformed,
        feature_names=feature_names,
    )

    # Importancia global
    summary = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        "mean_shap": shap_values.mean(axis=0),
    })

    summary = summary.sort_values(
        "mean_abs_shap",
        ascending=False,
    )

    summary.to_csv(
        model_output / "shap_importance.csv",
        index=False,
    )

    # Valores SHAP individuales
    pd.DataFrame(
        shap_values,
        columns=feature_names,
    ).to_csv(
        model_output / "shap_values.csv",
        index=False,
    )

    # Variables transformadas
    pd.DataFrame(
        transformed,
        columns=feature_names,
    ).to_csv(
        model_output / "transformed_features.csv",
        index=False,
    )

    # Predicciones
    pd.DataFrame({
        "prediction": model.predict(X),
    }).to_csv(
        model_output / "predictions.csv",
        index=False,
    )

    # Gráfico beeswarm
    shap.plots.beeswarm(
        explanation,
        max_display=min(20, len(feature_names)),
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        model_output / "shap_beeswarm.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    # Gráfico de importancia
    shap.plots.bar(
        explanation,
        max_display=min(20, len(feature_names)),
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        model_output / "shap_bar.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    print("\nDiez variables con mayor importancia:")
    print(summary.head(10).to_string(index=False))

    print("\nResultados guardados en:", model_output)

    return summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Cargando panel semanal...")
    data = pd.read_csv(PANEL_PATH)

    if TARGET not in data.columns:
        raise ValueError(
            f"No se encuentra el objetivo '{TARGET}'. "
            f"Columnas disponibles: {data.columns.tolist()}"
        )

    data["week_start"] = pd.to_datetime(
        data["week_start"],
        errors="coerce",
    )

    data["year"] = pd.to_numeric(
        data["year"],
        errors="coerce",
    )

    data[TARGET] = pd.to_numeric(
        data[TARGET],
        errors="coerce",
    )

    test = data.loc[
        (data["year"] == TEST_YEAR)
        & data[TARGET].notna()
    ].copy()

    print("Panel completo:", data.shape)
    print(f"Muestras de test {TEST_YEAR}:", len(test))
    print("Países de test:", test["iso3"].nunique())

    if test.empty:
        raise ValueError(
            f"No hay observaciones válidas de test para {TEST_YEAR}."
        )

    # Muestra reproducible del conjunto de test.
    if len(test) > MAX_SAMPLES:
        sample = test.sample(
            n=MAX_SAMPLES,
            random_state=RANDOM_STATE,
        )
    else:
        sample = test.copy()

    sample = sample.sort_values(
        ["iso3", "week_start"]
    ).reset_index(drop=True)

    all_summaries = []

    for model_name, filename in MODEL_SPECS.items():

        print("\n" + "=" * 65)
        print("SHAP:", model_name)

        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"No se encuentra el modelo: {model_path}"
            )

        model = joblib.load(model_path)

        features = get_original_features(model)

        missing = [
            feature for feature in features
            if feature not in sample.columns
        ]

        if missing:
            raise ValueError(
                f"{model_name}: faltan columnas en el panel: {missing}"
            )

        X = sample[features].copy()

        print("Predictores originales:", len(features))
        print("Orden de predictores:", features)

        summary = explain_weekly_model(
            model=model,
            X=X,
            model_name=model_name,
        )

        summary["model"] = model_name
        all_summaries.append(summary)

    # Comparación conjunta
    combined = pd.concat(
        all_summaries,
        ignore_index=True,
    )

    combined.to_csv(
        OUTPUT_DIR / "weekly_shap_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("ANÁLISIS SHAP COMPLETADO")
    print("Resultados guardados en:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
