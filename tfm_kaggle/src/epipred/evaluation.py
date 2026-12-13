"""Metrics and leakage-aware temporal/geographical validation utilities."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(prediction)
    y, prediction = y[mask], prediction[mask]
    if not len(y):
        raise ValueError("No hi ha observacions vàlides per calcular mètriques.")
    return {
        "n": int(len(y)),
        "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
        "mae": float(mean_absolute_error(y, prediction)),
        "r2": float(r2_score(y, prediction)) if len(y) > 1 else float("nan"),
    }


def bootstrap_ci(y_true, y_pred, repetitions=1000, seed=42, groups=None):
    """Percentile CI; optionally resample countries as clusters instead of rows."""
    y = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    if len(y) != len(prediction) or len(y) == 0:
        raise ValueError("y_true i y_pred han de tenir la mateixa longitud no nul·la.")
    rng = np.random.default_rng(seed)
    values = {"rmse": [], "mae": [], "r2": []}
    if groups is not None:
        group_array = np.asarray(groups)
        if len(group_array) != len(y):
            raise ValueError("groups ha de tenir la mateixa longitud que y_true.")
        unique_groups = pd.unique(group_array)
        group_indices = {group: np.flatnonzero(group_array == group) for group in unique_groups}
    else:
        unique_groups = None

    for _ in range(int(repetitions)):
        if unique_groups is None:
            index = rng.integers(0, len(y), len(y))
        else:
            sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            index = np.concatenate([group_indices[group] for group in sampled])
        if len(index) < 2:
            continue
        metrics = regression_metrics(y[index], prediction[index])
        for key in values:
            if np.isfinite(metrics[key]):
                values[key].append(metrics[key])
    return {
        key: [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]
        if samples else [float("nan"), float("nan")]
        for key, samples in values.items()
    }


def temporal_holdout_masks(df: pd.DataFrame, train_years, test_years, horizon_weeks=4):
    """Create a temporal holdout and purge training labels that overlap test time."""
    if "week_start" in df:
        dates = pd.to_datetime(df["week_start"])
    else:
        dates = pd.to_datetime(
            df["year"].astype(str) + "-W" + df["week"].astype(str).str.zfill(2) + "-1",
            format="%G-W%V-%u", errors="coerce",
        )
    years = pd.to_numeric(df["year"], errors="coerce")
    train_years = set(int(year) for year in train_years)
    test_years = set(int(year) for year in test_years)
    test_mask = years.isin(test_years) & dates.notna()
    if not test_mask.any():
        raise ValueError(f"No hi ha observacions de test als anys configurats: {sorted(test_years)}")
    first_test_date = dates.loc[test_mask].min()
    purge_boundary = first_test_date - pd.Timedelta(weeks=int(horizon_weeks))
    train_mask = years.isin(train_years) & dates.notna() & (dates < purge_boundary)
    return train_mask.to_numpy(), test_mask.to_numpy()


def temporal_cv_splits(df: pd.DataFrame, n_splits=5, horizon_weeks=4):
    """Return positional CV folds split by unique week, with a label-overlap purge gap."""
    dates = pd.to_datetime(df["week_start"])
    unique_dates = np.array(sorted(dates.dropna().unique()))
    if len(unique_dates) <= n_splits:
        raise ValueError(f"No hi ha prou setmanes ({len(unique_dates)}) per a {n_splits} particions.")
    splitter = TimeSeriesSplit(n_splits=int(n_splits))
    splits = []
    for train_date_idx, valid_date_idx in splitter.split(unique_dates):
        valid_dates = unique_dates[valid_date_idx]
        first_valid = pd.Timestamp(valid_dates.min())
        last_train_allowed = first_valid - pd.Timedelta(weeks=int(horizon_weeks))
        train_dates = unique_dates[train_date_idx]
        train_dates = train_dates[train_dates < np.datetime64(last_train_allowed)]
        if not len(train_dates) or not len(valid_dates):
            continue
        train_indices = np.flatnonzero(dates.isin(train_dates).to_numpy())
        valid_indices = np.flatnonzero(dates.isin(valid_dates).to_numpy())
        if len(train_indices) and len(valid_indices):
            splits.append((train_indices, valid_indices))
    if not splits:
        raise ValueError("No s'han pogut crear folds temporals després d'aplicar el purge gap.")
    return splits


def loro_splits(df: pd.DataFrame, *, train_mask=None, test_mask=None):
    """Yield leave-one-WHO-region-out splits using positional indices."""
    if "who_region" not in df:
        raise ValueError("Falta la columna who_region per a la validació geogràfica LORO.")
    regions = sorted(df["who_region"].dropna().astype(str).unique())
    if len(regions) < 2:
        raise ValueError(f"Calen almenys dues regions OMS; se n'han trobat {regions}.")
    all_train = np.ones(len(df), dtype=bool) if train_mask is None else np.asarray(train_mask, dtype=bool)
    all_test = np.ones(len(df), dtype=bool) if test_mask is None else np.asarray(test_mask, dtype=bool)
    region_values = df["who_region"].fillna("__MISSING__").astype(str).to_numpy()
    for region in regions:
        train_idx = np.flatnonzero(all_train & (region_values != region))
        test_idx = np.flatnonzero(all_test & (region_values == region))
        if len(train_idx) and len(test_idx):
            yield region, train_idx, test_idx


def kruskal_by_region(metric_values: pd.DataFrame):
    groups = [group.dropna().to_numpy() for _, group in metric_values.groupby("who_region")]
    groups = [group for group in groups if len(group)]
    if len(groups) < 2:
        return {"statistic": None, "pvalue": None, "groups": len(groups)}
    statistic, pvalue = kruskal(*groups)
    return {"statistic": float(statistic), "pvalue": float(pvalue), "groups": len(groups)}
