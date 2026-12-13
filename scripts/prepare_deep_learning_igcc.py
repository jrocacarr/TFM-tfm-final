#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Prepare country-week sequences from dataset_epidemiologic_igcc_v1.csv.
Run from the repository root:
python scripts/prepare_deep_learning_igcc.py \
  --input data/dataset_epidemiologic_igcc_v1.csv \
  --output data/deep_learning_igcc_kaggle
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

TARGET = "igc_c_future_4w"
GROUP = "iso3"
TIME = "week_start"
FORBIDDEN = (
    "future", "ahead", "next_", "lead", "forecast", "target_valid",
    "expected", "outcome", "label",
)
STRUCTURAL = {
    "iso3", "country", "week_start", "date", "year", "month", "day",
    "week", "weekofyear", "iso_week", "who_region", "continent",
    "target", TARGET,
}

def select_features(df: pd.DataFrame, explicit: list[str] | None = None):
    if explicit:
        missing = [c for c in explicit if c not in df.columns]
        if missing:
            raise ValueError(f"Predictors configurats absents del CSV: {missing}")
        chosen = explicit
        audit = pd.DataFrame({"feature": chosen, "selected": True,
                              "reason": "explicit_whitelist"})
        return chosen, audit

    candidates, audit_rows = [], []
    for col in df.columns:
        name = str(col).lower()
        reason = "eligible_numeric"
        if col in STRUCTURAL or name in STRUCTURAL:
            reason = "identifier_or_target"
        elif (name.startswith("_") or name.startswith("target_") or name.startswith("label_")
              or name.endswith("_target") or any(token in name for token in FORBIDDEN)):
            reason = "possible_leakage_or_helper"
        else:
            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().sum() == 0:
                reason = "not_numeric_or_all_missing"
            elif values.nunique(dropna=True) <= 1:
                reason = "constant"
            else:
                candidates.append(col)
        audit_rows.append({"feature": col, "selected": col in candidates,
                           "reason": reason})
    if not candidates:
        raise ValueError("No s'han detectat predictors numèrics elegibles.")
    return candidates, pd.DataFrame(audit_rows)

def make_sequences(df, transformed, features, seq_len, target):
    Xs, ys, meta = [], [], []
    for iso3, g in df.groupby(GROUP, sort=True):
        g = g.sort_values(TIME)
        ids = g["_row"].to_numpy(dtype=int)
        dates = pd.to_datetime(g[TIME]).to_numpy()
        targets = pd.to_numeric(g[target], errors="coerce").to_numpy(float)
        for end in range(seq_len - 1, len(g)):
            start = end - seq_len + 1
            d = dates[start:end+1]
            if not np.all(np.diff(d).astype("timedelta64[D]") == np.timedelta64(7, "D")):
                continue
            y = targets[end]
            if not np.isfinite(y):
                continue
            Xs.append(transformed[ids[start:end+1]])
            ys.append(float(y))
            meta.append({
                "iso3": str(iso3),
                "week_start": pd.Timestamp(dates[end]).strftime("%Y-%m-%d"),
                "row_index": int(ids[end]),
            })
    if not Xs:
        raise ValueError("No s'han creat seqüències: revisa continuïtat i longitud.")
    return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), pd.DataFrame(meta)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/dataset_epidemiologic_igcc_v1.csv")
    p.add_argument("--output", default="data/deep_learning_igcc_kaggle")
    p.add_argument("--sequence-length", type=int, default=8)
    p.add_argument("--horizon-weeks", type=int, default=4)
    p.add_argument("--train-years", type=int, nargs="+", default=[2020, 2021, 2022, 2023])
    p.add_argument("--validation-year", type=int, default=2024)
    p.add_argument("--test-year", type=int, default=2025)
    p.add_argument("--features", nargs="*", default=None,
                   help="Whitelist explícita opcional. Si s'omet, es genera una selecció numèrica conservadora.")
    args = p.parse_args()

    src, out = Path(args.input), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise FileNotFoundError(f"No existeix el dataset definitiu: {src}")

    df = pd.read_csv(src, low_memory=False)
    required = {GROUP, TIME, TARGET}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Falten columnes obligatòries: {sorted(missing)}")
    df[TIME] = pd.to_datetime(df[TIME], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[GROUP, TIME]).copy()
    df = df.sort_values([GROUP, TIME]).reset_index(drop=True)
    if df.duplicated([GROUP, TIME]).any():
        raise ValueError("Duplicats país-setmana: s'atura la preparació.")
    if not df[TIME].dt.dayofweek.eq(df[TIME].dt.dayofweek.mode().iloc[0]).all():
        print("AVÍS: els week_start no comparteixen el mateix dia de setmana.")
    chosen, audit = select_features(df, args.features)
    audit.to_csv(out / "feature_audit.csv", index=False)

    # Convert selected predictors to numeric; add cyclical week-of-year features.
    Xdf = df[chosen].apply(pd.to_numeric, errors="coerce")
    Xdf = Xdf.replace([np.inf, -np.inf], np.nan)
    iso_week = df[TIME].dt.isocalendar().week.astype(float)
    Xdf["calendar_week_sin"] = np.sin(2 * np.pi * iso_week / 52.1775)
    Xdf["calendar_week_cos"] = np.cos(2 * np.pi * iso_week / 52.1775)
    features = list(Xdf.columns)

    val_dates = df.loc[df[TIME].dt.year.eq(args.validation_year), TIME]
    if val_dates.empty:
        raise ValueError(f"No hi ha observacions de validació de {args.validation_year}.")
    val_start = val_dates.min()
    train_cutoff = val_start - pd.Timedelta(weeks=args.horizon_weeks)

    # Fit preprocessing only on predictor rows belonging to the training era.
    fit_mask = df[TIME].dt.year.isin(args.train_years) & df[TIME].lt(train_cutoff)
    if fit_mask.sum() == 0:
        raise ValueError("No hi ha files per ajustar imputació/escalat amb train.")
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    fit_imputed = imputer.fit_transform(Xdf.loc[fit_mask])
    scaler.fit(fit_imputed)
    transformed = scaler.transform(imputer.transform(Xdf)).astype(np.float32)

    seq_x, seq_y, meta = make_sequences(
        df.assign(_row=np.arange(len(df))), transformed, features,
        args.sequence_length, TARGET
    )
    meta["week_start"] = pd.to_datetime(meta["week_start"])
    years = meta["week_start"].dt.year
    train_mask = years.isin(args.train_years) & meta["week_start"].lt(train_cutoff)
    val_mask = years.eq(args.validation_year)
    test_mask = years.eq(args.test_year)
    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise ValueError(
            f"Particions buides: train={train_mask.sum()}, "
            f"validation={val_mask.sum()}, test={test_mask.sum()}."
        )

    # Save arrays separately: Kaggle can load them without access to the source CSV.
    np.savez_compressed(
        out / "sequences_igcc.npz",
        X_train=seq_x[train_mask.to_numpy()], y_train=seq_y[train_mask.to_numpy()],
        X_valid=seq_x[val_mask.to_numpy()], y_valid=seq_y[val_mask.to_numpy()],
        X_test=seq_x[test_mask.to_numpy()], y_test=seq_y[test_mask.to_numpy()],
    )
    meta_out = meta.copy()
    meta_out["split"] = np.select(
        [train_mask, val_mask, test_mask], ["train", "validation", "test"], default="excluded"
    )
    meta_out.to_csv(out / "sequence_metadata.csv", index=False)
    joblib.dump(
        {"imputer": imputer, "scaler": scaler, "feature_names": features},
        out / "input_preprocessing.joblib"
    )
    info = {
        "dataset": src.name, "target": TARGET, "group_column": GROUP,
        "time_column": TIME, "sequence_length": args.sequence_length,
        "horizon_weeks": args.horizon_weeks, "train_years": args.train_years,
        "validation_year": args.validation_year, "test_year": args.test_year,
        "validation_start": str(val_start.date()),
        "train_label_cutoff_exclusive": str(train_cutoff.date()),
        "features": features, "n_features": len(features),
        "n_sequences": {"train": int(train_mask.sum()), "validation": int(val_mask.sum()),
                        "test": int(test_mask.sum())},
        "preprocessing_fit_rows": int(fit_mask.sum()),
        "note": "Imputer/scaler fitted only on training-era predictor rows; target scaler fitted later on y_train in Kaggle."
    }
    (out / "metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print(f"\nFitxers preparats a: {out.resolve()}")

if __name__ == "__main__":
    main()
