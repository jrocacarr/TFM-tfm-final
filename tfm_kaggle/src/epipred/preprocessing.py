"""Harmonise WHO, World Bank and optional country-week climate data."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ROOT, ensure_dirs, load_yaml

WHO_RENAME = {
    "Date_reported": "date",
    "Country_code": "iso2",
    "Country": "country",
    "WHO_region": "who_region",
    "New_cases": "new_cases",
    "Cumulative_cases": "cumulative_cases",
    "New_deaths": "new_deaths",
    "Cumulative_deaths": "cumulative_deaths",
}


def _iso2_to_iso3(series: pd.Series) -> pd.Series:
    """Map ISO-3166 alpha-2 codes to alpha-3, preserving unknowns as NA."""
    try:
        import pycountry
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise RuntimeError("Instal·la pycountry: pip install pycountry") from exc
    mapping = {country.alpha_2: country.alpha_3 for country in pycountry.countries}
    # Kosovo is not an officially assigned ISO-3166 code but appears in some datasets.
    mapping["XK"] = "XKX"
    return series.astype("string").str.upper().map(mapping)


def _read_who(path: Path) -> tuple[pd.DataFrame, int]:
    if not path.exists():
        raise FileNotFoundError(
            f"No s'ha trobat {path}. Executa python scripts/download_who.py abans del preprocessament."
        )
    frame = pd.read_csv(path, low_memory=False).rename(columns=WHO_RENAME)
    required = {"date", "new_cases", "new_deaths"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Falten columnes OMS {sorted(missing)}. Columnes disponibles: {frame.columns.tolist()}"
        )
    if "iso2" not in frame:
        if "iso3" not in frame:
            raise ValueError("El fitxer OMS ha de contenir Country_code o una columna iso3 normalitzada.")
        frame["iso3"] = frame["iso3"].astype("string").str.upper()
    else:
        frame["iso3"] = _iso2_to_iso3(frame["iso2"])
    if "country" not in frame:
        frame["country"] = frame["iso3"]
    if "who_region" not in frame:
        frame["who_region"] = pd.NA

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True).dt.tz_convert(None)
    unknown_iso = int(frame["iso3"].isna().sum())
    frame = frame.dropna(subset=["date", "iso3"]).copy()
    for column in ("new_cases", "new_deaths", "cumulative_cases", "cumulative_deaths"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    # Date is converted to the Monday of its ISO week; this handles both daily and weekly releases.
    frame["week_start"] = frame["date"].dt.to_period("W-SUN").dt.start_time
    return frame, unknown_iso


def _aggregate_who(who: pd.DataFrame) -> pd.DataFrame:
    aggregations: dict[str, Any] = {
        "country": "last",
        "who_region": "last",
        "new_cases": lambda values: values.sum(min_count=1),
        "new_deaths": lambda values: values.sum(min_count=1),
    }
    # Cumulative counters can be revised down by WHO; keep the final reported value in the week.
    for column in ("cumulative_cases", "cumulative_deaths"):
        if column in who.columns:
            aggregations[column] = "last"
    grouped = who.groupby(["iso3", "week_start"], as_index=False).agg(aggregations)

    # Build a complete weekly calendar per country. Missing source weeks stay NA, never zero-filled.
    panels = []
    for iso3, country_frame in grouped.groupby("iso3", sort=False):
        country_frame = country_frame.sort_values("week_start").set_index("week_start")
        calendar = pd.date_range(country_frame.index.min(), country_frame.index.max(), freq="W-MON")
        country_frame = country_frame.reindex(calendar)
        country_frame.index.name = "week_start"
        country_frame["iso3"] = iso3
        for column in ("country", "who_region"):
            if column in country_frame:
                country_frame[column] = country_frame[column].ffill().bfill()
        panels.append(country_frame.reset_index())
    weekly = pd.concat(panels, ignore_index=True)
    iso = weekly["week_start"].dt.isocalendar()
    weekly["year"] = iso.year.astype(int)
    weekly["week"] = iso.week.astype(int)
    return weekly


def _merge_world_bank(weekly: pd.DataFrame) -> pd.DataFrame:
    world_bank_dir = ROOT / "data/raw/worldbank"
    for path in sorted(world_bank_dir.glob("*.csv")):
        indicator = pd.read_csv(path)
        required = {"iso3", "year"}
        if not required.issubset(indicator.columns):
            raise ValueError(f"El fitxer WDI {path.name} ha de contenir iso3 i year.")
        indicator["iso3"] = indicator["iso3"].astype("string").str.upper()
        indicator["year"] = pd.to_numeric(indicator["year"], errors="coerce")
        indicator = indicator.dropna(subset=["iso3", "year"]).copy()
        indicator["year"] = indicator["year"].astype(int)
        # WDI values are annual and may only be published after the reference year.
        # A configurable conservative lag prevents using an indicator that would not
        # yet have been available at the beginning of the weekly prediction year.
        release_lag = int(load_yaml("configs/sources.yaml")["world_bank"].get("release_lag_years", 1))
        if release_lag < 0:
            raise ValueError("world_bank.release_lag_years no pot ser negatiu.")
        indicator["year"] = indicator["year"] + release_lag
        values = [c for c in indicator.columns if c not in {"iso3", "year", "country"}]
        if not values:
            continue
        if indicator.duplicated(["iso3", "year"]).any():
            raise ValueError(f"Clau iso3-year duplicada a {path.name}.")
        weekly = weekly.merge(
            indicator[["iso3", "year", *values]],
            on=["iso3", "year"], how="left", validate="many_to_one",
        )
    return weekly


def _merge_climate(weekly: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    cfg = load_yaml("configs/sources.yaml")["climate"]
    path = ROOT / cfg["input"]
    expected = list(cfg.get("required_columns", ["iso3", "year", "week", "temperature_mean", "humidity_mean"]))
    if not path.exists():
        for column in ("temperature_mean", "humidity_mean"):
            if column not in weekly:
                weekly[column] = np.nan
        return weekly, False

    climate = pd.read_csv(path)
    missing = set(expected) - set(climate.columns)
    if missing:
        raise ValueError(f"Al fitxer climàtic li falten columnes: {sorted(missing)}")
    climate["iso3"] = climate["iso3"].astype("string").str.upper()
    climate["year"] = pd.to_numeric(climate["year"], errors="coerce")
    climate["week"] = pd.to_numeric(climate["week"], errors="coerce")
    climate = climate.dropna(subset=["iso3", "year", "week"]).copy()
    climate["year"] = climate["year"].astype(int)
    climate["week"] = climate["week"].astype(int)
    if not climate["week"].between(1, 53).all():
        raise ValueError("La columna climate.week ha de contenir setmanes ISO entre 1 i 53.")
    value_columns = [c for c in climate.columns if c not in {"iso3", "year", "week", "country"}]
    for column in value_columns:
        climate[column] = pd.to_numeric(climate[column], errors="coerce")
    if climate.duplicated(["iso3", "year", "week"]).any():
        raise ValueError("El fitxer climàtic té més d'una fila per país i setmana ISO.")
    weekly = weekly.merge(
        climate.drop(columns=["country"], errors="ignore"),
        on=["iso3", "year", "week"], how="left", validate="one_to_one",
    )
    return weekly, True


def _engineer_features(weekly: pd.DataFrame) -> pd.DataFrame:
    weekly = weekly.sort_values(["iso3", "week_start"]).reset_index(drop=True)
    for column in ("new_cases", "new_deaths", "temperature_mean", "humidity_mean"):
        if column not in weekly:
            weekly[column] = np.nan
        grouped = weekly.groupby("iso3", sort=False)[column]
        weekly[f"{column}_ma4"] = grouped.transform(
            lambda values: values.rolling(window=4, min_periods=1).mean()
        )
        for lag in (1, 2, 3):
            weekly[f"{column}_lag{lag}"] = grouped.shift(lag)
    return weekly


def _create_target(weekly: pd.DataFrame, target_cfg: dict[str, Any]) -> pd.DataFrame:
    name = target_cfg["name"]
    if target_cfg.get("type") != "regression":
        raise ValueError("Aquesta implementació només admet objectius de tipus regression.")
    if name != "future_deaths_per_100k_4w":
        raise ValueError(
            f"No hi ha una fórmula implementada per a {name!r}. Documenta-la abans d'utilitzar-la."
        )
    horizon = int(target_cfg.get("horizon_weeks", 4))
    if horizon < 1:
        raise ValueError("horizon_weeks ha de ser un enter positiu.")
    population_column = target_cfg.get("population_column", "population")
    if population_column not in weekly:
        weekly[population_column] = np.nan

    # Label at week t uses t+1 ... t+horizon. Every future week must be observed.
    death_group = weekly.groupby("iso3", sort=False)["new_deaths"]
    future_components = [death_group.shift(-offset) for offset in range(1, horizon + 1)]
    future_matrix = pd.concat(future_components, axis=1)
    future_total = future_matrix.sum(axis=1, min_count=horizon)
    denominator = pd.to_numeric(weekly[population_column], errors="coerce")
    valid_population = denominator.where(denominator > 0)
    weekly[name] = future_total / valid_population * 100000.0
    return weekly


def build_weekly_dataset() -> Path:
    """Build the canonical country-week panel and a data-quality report."""
    ensure_dirs()
    who_path = ROOT / "data/raw/who/who_covid19.csv"
    who, unknown_iso = _read_who(who_path)
    weekly = _aggregate_who(who)
    weekly = _merge_world_bank(weekly)
    weekly, climate_found = _merge_climate(weekly)
    weekly = _engineer_features(weekly)
    target_cfg = load_yaml("configs/target.yaml")["target"]
    weekly = _create_target(weekly, target_cfg)

    weekly = weekly.sort_values(["iso3", "week_start"]).reset_index(drop=True)
    out = ROOT / "data/processed/country_weekly.csv"
    weekly.to_csv(out, index=False, date_format="%Y-%m-%d")

    negative_cases = int((weekly["new_cases"] < 0).sum())
    negative_deaths = int((weekly["new_deaths"] < 0).sum())
    report = {
        "rows": int(len(weekly)),
        "countries": int(weekly["iso3"].nunique()),
        "period": {
            "start": weekly["week_start"].min().date().isoformat(),
            "end": weekly["week_start"].max().date().isoformat(),
        },
        "who_regions": sorted(weekly["who_region"].dropna().astype(str).unique().tolist()),
        "unknown_iso_codes_removed": unknown_iso,
        "missing_fraction": weekly.isna().mean().round(4).to_dict(),
        "negative_new_cases_rows": negative_cases,
        "negative_new_deaths_rows": negative_deaths,
        "climate_file_found": climate_found,
        "target_definition": target_cfg,
        "warnings": [
            "Les setmanes sense notificació s'han conservat com a valors absents, no com a zeros.",
            "Les xifres OMS poden contenir revisions retrospectivament i depenen de les pràctiques de notificació.",
            *([] if climate_found else ["No s'ha trobat un fitxer climàtic; els predictors climàtics són absents."]),
            *(["S'han detectat correccions negatives en casos o morts; no s'han truncat."]
              if negative_cases or negative_deaths else []),
        ],
    }
    report_path = ROOT / "data/processed/data_quality_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
