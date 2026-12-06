"""SHAP explanations for fitted tree-based regression pipelines."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def explain_tree_model(model, X: pd.DataFrame, output_dir, model_name="model", max_samples=1000):
    try:
        import shap
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("Instal·la shap per executar l'anàlisi d'interpretabilitat.") from exc
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not hasattr(model, "named_steps") or "model" not in model.named_steps:
        raise TypeError("S'espera un Pipeline amb una etapa 'model'.")

    preprocessing_step = (
        "prep" if "prep" in model.named_steps
        else "imputer" if "imputer" in model.named_steps
        else None
    )

    if preprocessing_step is None:
        raise TypeError(
            "El Pipeline necesita una etapa 'prep' o 'imputer'."
        )
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X ha de ser un DataFrame per conservar els noms de les variables.")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sample = X.iloc[:max_samples].copy()
    prep = model.named_steps[preprocessing_step]
    estimator = model.named_steps["model"]
    transformed = prep.transform(sample)
    try:
        feature_names = list(prep.get_feature_names_out(sample.columns))
    except Exception:
        feature_names = list(sample.columns)
        if transformed.shape[1] > len(feature_names):
            feature_names += [f"missing_indicator_{i + 1}" for i in range(transformed.shape[1] - len(feature_names))]
    feature_names = feature_names[:transformed.shape[1]]

    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 0]
    explanation = shap.Explanation(
        values=shap_values,
        data=transformed,
        feature_names=feature_names,
    )

    plt.figure()
    shap.plots.beeswarm(explanation, max_display=min(20, len(feature_names)), show=False)
    plt.tight_layout()
    plt.savefig(output / f"{model_name}_beeswarm.png", dpi=180, bbox_inches="tight")
    plt.close("all")

    plt.figure()
    shap.plots.bar(explanation, max_display=min(20, len(feature_names)), show=False)
    plt.tight_layout()
    plt.savefig(output / f"{model_name}_bar.png", dpi=180, bbox_inches="tight")
    plt.close("all")

    summary = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        "mean_shap": shap_values.mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    summary.to_csv(output / f"{model_name}_importance.csv", index=False)
    pd.DataFrame(shap_values, columns=feature_names).to_csv(
        output / f"{model_name}_shap_values.csv", index=False,
    )
    pd.DataFrame(transformed, columns=feature_names).to_csv(
        output / f"{model_name}_transformed_features.csv", index=False,
    )
    pd.DataFrame({"prediction": model.predict(sample)}).to_csv(
        output / f"{model_name}_predictions.csv", index=False,
    )
    return explanation


def explain_deep_model(model, background_sequences, explained_sequences, feature_names, output_dir, model_name="deep_model", max_display=15):
    """Compute gradient-based SHAP values for a sequence model.

    Contributions are summed over the input time axis to obtain one attribution
    per predictor for each forecast. This aggregation is documented in the output.
    """
    try:
        import shap
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("Cal instal·lar shap i torch per explicar models profunds.") from exc
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = next(model.parameters()).device
    background = torch.as_tensor(background_sequences, dtype=torch.float32, device=device)
    explained = torch.as_tensor(explained_sequences, dtype=torch.float32, device=device)
    if background.ndim != 3 or explained.ndim != 3:
        raise ValueError("Les seqüències han de tenir forma (mostres, temps, predictors).")
    if background.shape[-1] != len(feature_names) or explained.shape[-1] != len(feature_names):
        raise ValueError("El nombre de predictors no coincideix amb feature_names.")
    if len(background) > 50:
        background = background[:50]
    if len(explained) > 200:
        explained = explained[:200]

    model.eval()
    explainer = shap.GradientExplainer(model, background)
    raw_values = explainer.shap_values(explained)
    if isinstance(raw_values, list):
        raw_values = raw_values[0]
    raw_values = np.asarray(raw_values)
    if raw_values.ndim == 4 and raw_values.shape[-1] == 1:
        raw_values = raw_values[..., 0]
    # Summing over lags preserves the additive contribution of each variable.
    contributions = raw_values.sum(axis=1)
    mean_values = explained.detach().cpu().numpy().mean(axis=1)
    prediction = model(explained).detach().cpu().numpy()

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(contributions).mean(axis=0),
        "mean_shap": contributions.mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    summary.to_csv(output / f"{model_name}_importance.csv", index=False)
    pd.DataFrame(contributions, columns=feature_names).to_csv(
        output / f"{model_name}_shap_values.csv", index=False,
    )
    pd.DataFrame(mean_values, columns=feature_names).to_csv(
        output / f"{model_name}_feature_values.csv", index=False,
    )
    pd.DataFrame({"prediction": prediction}).to_csv(
        output / f"{model_name}_predictions.csv", index=False,
    )

    plt.figure()
    shap.summary_plot(
        contributions,
        features=mean_values,
        feature_names=feature_names,
        max_display=min(max_display, len(feature_names)),
        show=False,
    )
    plt.tight_layout()
    plt.savefig(output / f"{model_name}_beeswarm.png", dpi=180, bbox_inches="tight")
    plt.close("all")

    # Export feature-level data for TikZ dependence and waterfall plots.
    combined = pd.concat([
        pd.DataFrame(mean_values, columns=feature_names).add_prefix("value__"),
        pd.DataFrame(contributions, columns=feature_names).add_prefix("shap__"),
        pd.DataFrame({"prediction": prediction}),
    ], axis=1)
    combined.to_csv(output / f"{model_name}_dependence_data.csv", index=False)
    return summary
