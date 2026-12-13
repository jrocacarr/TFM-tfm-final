"""Predictor construction with explicit leakage exclusions."""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

from .config import load_yaml

META = {"iso3", "country", "who_region", "date", "week_start", "year", "week"}


def make_xy(df: pd.DataFrame, target_name: str | None = None):
    """Return modelling rows, predictors, target and ordered feature names.

    ``target_name`` is useful for externally supplied disease datasets. The default
    remains the provisional target declared in ``configs/target.yaml``.
    """
    target_cfg = load_yaml("configs/target.yaml")["target"]
    ycol = target_name or target_cfg["name"]
    if ycol not in df.columns:
        raise ValueError(f"No existeix la variable objectiu {ycol!r}. Revisa preprocessing i target.yaml.")
    exclude = META | {ycol}
    patterns = [re.compile(pattern, re.I) for pattern in target_cfg.get("exclude_predictor_patterns", [])]
    columns = [
        column for column in df.select_dtypes(include=[np.number]).columns
        if column not in exclude and not any(pattern.search(column) for pattern in patterns)
    ]
    if not columns:
        raise ValueError("No hi ha predictors numèrics disponibles després d'aplicar les exclusions.")
    data = df.copy()
    data[ycol] = pd.to_numeric(data[ycol], errors="coerce")
    data = data.loc[np.isfinite(data[ycol])].copy()
    X = data[columns].replace([np.inf, -np.inf], np.nan)
    X = X.dropna(axis=1, how="all")
    if X.shape[1] == 0:
        raise ValueError("Tots els predictors són buits; revisa la font climàtica i els fitxers WDI.")
    return data, X.astype(float), data[ycol].astype(float), X.columns.tolist()
