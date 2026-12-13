# -*- coding: utf-8 -*-
"""Construeix un únic dataset epidemiològic país-setmana.

Execució des de la carpeta arrel del projecte:
    %run build_dataset_unic.py

Només escriu el fitxer final data/dataset_epidemiologic.csv.
No modifica ni mou cap dada d'origen i no desa taules intermèdies.
"""
from __future__ import annotations

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd

try:
    import pycountry
except ImportError as exc:
    raise RuntimeError("Cal instal·lar pycountry: pip install pycountry") from exc


# ---------------------------------------------------------------------
# CONFIGURACIÓ
# ---------------------------------------------------------------------
ROOT = Path.cwd()
while not (ROOT / "data" / "raw").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
if not (ROOT / "data" / "raw").exists():
    raise FileNotFoundError("Executa el codi des de la carpeta arrel del TFM.")

DATA = ROOT / "data"
RAW = DATA / "raw"
OUTPUT = DATA / "dataset_epidemiologic_v2.csv"

# Es prefereix la còpia rebuild_v1 per a la font WHO si té millor cobertura.
WHO_COVID_CANDIDATES = [
    RAW / "rebuild_v1" / "who_covid" / "WHO-COVID-19-global-data.csv",
    RAW / "who" / "WHO-COVID-19-global-data.csv",
]
WHO_HOSP_CANDIDATES = [
    RAW / "rebuild_v1" / "who_covid" / "WHO-COVID-19-global-hosp-icu-data.csv",
    RAW / "who" / "WHO-COVID-19-global-hosp-icu-data.csv",
]
WB_DIR = RAW / "rebuild_v1" / "world_bank"
WB_METADATA_CANDIDATES = [
    RAW / "rebuild_v1" / "world_bank" / "world_bank_country_metadata.csv",
    RAW / "world_bank" / "world_bank_country_metadata.csv",
]
JMP_DIR = RAW / "rebuild_v1" / "jmp"
CRU_DIR = RAW / "cru_cy_4.10"  # còpia completa, inclòs Ascension.tmn.per

MIN_VALID_OBSERVATIONS_PER_WEEK = 1
ANNUAL_RELEASE_LAG_YEARS = 2
CLIMATE_LAG_MONTHS = 1

# Referència epidemiològica i socioeconòmica.
# No és una normal climàtica.
INDEX_REFERENCE_START = 2020
INDEX_REFERENCE_END = 2022

# Criteris de disponibilitat dels components.
IES_MIN_COMPONENTS = 1
VSE_MIN_COMPONENTS = 2
HORIZON_WEEKS = 4
ALLOW_OVERWRITE = False

WB_FILES = {
    "gdp_growth_pct": "gdp_growth_pct.csv",
    "gdp_per_capita_ppp": "gdp_per_capita_ppp.csv",
    "health_expenditure_pct_gdp": "health_expenditure_pct_gdp.csv",
    "hospital_beds_per_1000": "hospital_beds.csv",
    "life_expectancy": "life_expectancy.csv",
    "nurses_midwives_per_1000": "nurses_midwives_per_1000.csv",
    "physicians_per_1000": "physicians_per_1000.csv",
    "population_65_plus_pct": "population_65_plus_pct.csv",
    "population_density": "population_density.csv",
    "population_total": "population_total.csv",
    "unemployment_pct": "unemployment_pct.csv",
    "urban_population_pct": "urban_population_pct.csv",
}

JMP_FILES = {
    "jmp_drinking_water_basic_pct":
        "household_estimates-country_service_type-Drinking-water_service_level-Basic-service.csv",
    "jmp_sanitation_basic_pct":
        "household_estimates-country_service_type-Sanitation_service_level-Basic-service.csv",
}

CRU_VARIABLES = {"cld", "dtr", "frs", "pet", "pre", "tmn", "tmp", "tmx", "vap", "wet"}
CRU_MISSING = {-999.0, -9999.0, -999.9}


# ---------------------------------------------------------------------
# UTILITATS I CODIS DE PAÍS
# ---------------------------------------------------------------------
def first_existing(paths: list[Path], required: bool = True) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    if required:
        raise FileNotFoundError("No s'ha trobat cap d'aquests fitxers:\n" +
                                "\n".join(str(p) for p in paths))
    return None


def clean_code(x):
    if pd.isna(x):
        return None
    value = str(x).strip().upper()
    return value or None


def load_country_metadata():
    path = first_existing(WB_METADATA_CANDIDATES, required=False)
    metadata = None
    if path:
        metadata = pd.read_csv(path, dtype="string", low_memory=False)
        metadata.columns = [str(c).strip().lower() for c in metadata.columns]
        if not {"iso2", "iso3"}.issubset(metadata.columns):
            raise ValueError(
                f"El metadata {path} ha de contenir iso2 i iso3. "
                f"Columnes trobades: {metadata.columns.tolist()}"
            )
        metadata["iso2"] = metadata["iso2"].map(clean_code)
        metadata["iso3"] = metadata["iso3"].map(clean_code)
        metadata = metadata.dropna(subset=["iso2", "iso3"])
        if metadata["iso2"].duplicated().any() or metadata["iso3"].duplicated().any():
            raise ValueError(...)

        iso2_to_iso3 = dict(zip(metadata["iso2"],metadata["iso3"]))

# Acceptem els codis ISO3 del metadata i els codis ISO3
# reconeguts per pycountry.
        valid_iso3 = set(metadata["iso3"]) | {
            country.alpha_3 for country in pycountry.countries
        }
    else:
        iso2_to_iso3 = {c.alpha_2: c.alpha_3 for c in pycountry.countries}
        valid_iso3 = {c.alpha_3 for c in pycountry.countries}

    iso2_to_iso3["XK"] = "XKX"  # convenció no oficial present en algunes fonts
    valid_iso3.add("XKX")

    name_to_iso3 = {}
    for country in pycountry.countries:
        for attr in ("name", "official_name", "common_name"):
            value = getattr(country, attr, None)
            if value:
                name_to_iso3[value.casefold()] = country.alpha_3

    # Àlies explícits per a denominacions habituals dels fitxers climàtics.
    aliases = {
        "russia": "RUS", "south korea": "KOR", "north korea": "PRK",
        "iran": "IRN", "syria": "SYR", "vietnam": "VNM",
        "central african rep": "CAF",
        "dr congo": "COD",
        "bosnia-herzegovinia": "BIH",
        "cape verde isl": "CPV",
        "bolivia": "BOL", "tanzania": "TZA", "venezuela": "VEN",
        "laos": "LAO", "moldova": "MDA", "brunei": "BRN",
        "cape verde": "CPV", "swaziland": "SWZ", "micronesia": "FSM",
        "czech republic": "CZE", "ivory coast": "CIV",
        "cote d'ivoire": "CIV", "côte d'ivoire": "CIV",
        "democratic republic of the congo": "COD", "congo, dem. rep.": "COD",
        "republic of the congo": "COG", "congo": "COG",
        "macedonia": "MKD", "north macedonia": "MKD",
        "palestine": "PSE", "kosovo": "XKX",
        "united states of america": "USA", "united states": "USA", "usa": "USA",
        "south sudan": "SSD", "east timor": "TLS", "timor-leste": "TLS",
        "eswatini": "SWZ", "turkey": "TUR", "türkiye": "TUR",
        "taiwan": "TWN", "burma": "MMR",
        "Cook Isl": "COK",
        "Curacao Isl": "CUW",
        "Faeroes": "FRO",
        "Falkland Isl": "FLK",
        "Northern Marianas": "MNP",
        "Puerto Rica": "PRI",
        "Sao Tome + Principe": "STP",
        "Solomon Isl": "SLB",
        "St Kitts and Nevis": "KNA",
        "St Lucia": "LCA",
        "St Vincent": "VCT",
        "Vanatu": "VUT",
        "Cook Isl": "COK",
        "Curacao Isl": "CUW",
        "Faeroes": "FRO",
        "Falkland Isl": "FLK",
        "Northern Marianas": "MNP",
        "Puerto Rica": "PRI",
        "Sao Tome + Principe": "STP",
        "Solomon Isl": "SLB",
        "St Kitts and Nevis": "KNA",
        "St Lucia": "LCA",
        "St Vincent": "VCT",
        "Vanatu": "VUT",
    }
    name_to_iso3.update({k.casefold(): v for k, v in aliases.items()})

    # Si el metadata conté el nom del país, s'afegeix com a correspondència exacta.
    if metadata is not None:
        name_col = next((c for c in ("country", "name", "country_name") if c in metadata.columns), None)
        if name_col:
            for _, row in metadata.iterrows():
                if pd.notna(row[name_col]) and pd.notna(row["iso3"]):
                    name_to_iso3[str(row[name_col]).strip().casefold()] = row["iso3"]

    return iso2_to_iso3, valid_iso3, name_to_iso3


ISO2_TO_ISO3, VALID_ISO3, NAME_TO_ISO3 = load_country_metadata()

def map_iso2(value):
    return ISO2_TO_ISO3.get(clean_code(value))


def map_country_name(value):
    if pd.isna(value):
        return None
    return NAME_TO_ISO3.get(str(value).strip().casefold())

def iso_week_start(series: pd.Series) -> pd.Series:
    dates = pd.to_datetime(series, errors="coerce")
    return dates.dt.to_period("W-SUN").dt.start_time


def latest_non_missing(series: pd.Series):
    values = series.dropna()
    return values.iloc[-1] if len(values) else np.nan


def robust_normalize(series: pd.Series, reference_mask: pd.Series, higher_is_more: bool = True):
    ref = pd.to_numeric(series.loc[reference_mask], errors="coerce").dropna()
    if len(ref) < 20:
        raise ValueError("Mostres insuficients per calcular els percentils de normalització.")
    p1, p99 = ref.quantile([0.01, 0.99])
    if not np.isfinite(p1) or not np.isfinite(p99) or p99 <= p1:
        raise ValueError("Rang P1-P99 invàlid en la normalització de l'índex.")
    z = ((pd.to_numeric(series, errors="coerce") - p1) / (p99 - p1)).clip(0, 1)
    return z if higher_is_more else 1 - z


# ---------------------------------------------------------------------
# 1. OMS COVID-19: comparar versions i seleccionar-ne una sense barrejar-les
# ---------------------------------------------------------------------
def read_and_score_who(path: Path):
    df = pd.read_csv(path, low_memory=False)

    required = {
        "Date_reported",
        "Country_code",
        "Country",
        "WHO_region",
        "New_cases",
        "New_deaths",
        "Cumulative_cases",
        "Cumulative_deaths",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"A {path.name} falten columnes: {sorted(missing)}"
        )

    df["Date_reported"] = pd.to_datetime(
        df["Date_reported"], errors="coerce"
    )

    # Primer s'utilitza el codi ISO2; si falta o no es reconeix,
    # s'intenta harmonitzar el nom del país.
    iso3_from_code = df["Country_code"].map(map_iso2)
    iso3_from_name = df["Country"].map(map_country_name)
    df["iso3"] = iso3_from_code.fillna(iso3_from_name)

    df["New_cases"] = pd.to_numeric(
        df["New_cases"], errors="coerce"
    )
    df["New_deaths"] = pd.to_numeric(
        df["New_deaths"], errors="coerce"
    )

    valid = df.dropna(
        subset=["Date_reported", "iso3"]
    ).copy()

    key_duplicates = int(
        valid.duplicated(["iso3", "Date_reported"]).sum()
    )

    missing_rate = float(
        valid[["New_cases", "New_deaths"]].isna().mean().mean()
    )

    latest_date = valid["Date_reported"].max()

    # Prioritza la data més recent; després, més registres,
    # menys absència i menys duplicats.
    score = (
        latest_date,
        len(valid),
        -missing_rate,
        -key_duplicates,
    )

    return df, valid, score, key_duplicates, missing_rate


who_path_candidates = [p for p in WHO_COVID_CANDIDATES if p.exists()]
if not who_path_candidates:
    raise FileNotFoundError("No s'ha trobat cap fitxer WHO COVID-19 Global Data.")
who_versions = []
for path in who_path_candidates:
    raw, valid, score, dup, miss = read_and_score_who(path)
    who_versions.append((score, path, raw, valid, dup, miss))
    print(f"WHO candidata: {path.relative_to(ROOT)} | files ISO3={len(valid):,} | "
          f"absència mitjana={miss:.1%} | duplicats={dup}")
if len(who_versions) > 1:
    left = who_versions[0][3][["iso3", "Date_reported", "New_cases", "New_deaths"]]
    right = who_versions[1][3][["iso3", "Date_reported", "New_cases", "New_deaths"]]
    comparison = left.merge(right, on=["iso3", "Date_reported"], how="inner", suffixes=("_a", "_b"))
    conflicts = 0
    for col in ("New_cases", "New_deaths"):
        a, b = comparison[f"{col}_a"], comparison[f"{col}_b"]
        conflicts += int((a.notna() & b.notna() & ~np.isclose(a, b, equal_nan=True)).sum())
    print(f"Registres coincidents entre còpies WHO: {len(comparison):,} | "
          f"valors contradictoris casos/defuncions: {conflicts:,}")
who_versions.sort(key=lambda x: x[0], reverse=True)
_, WHO_COVID_PATH, who_raw, who, who_dup, who_missing = who_versions[0]
print(f"\nVersió WHO seleccionada (sense barrejar còpies): {WHO_COVID_PATH.relative_to(ROOT)}")
if who_dup:
    raise ValueError("La versió WHO seleccionada té duplicats país-data; cal revisar-los abans de continuar.")

# Correccions retrospectives negatives: absència, no zero.
for col in ("New_cases", "New_deaths"):
    who.loc[who[col] < 0, col] = np.nan

who["week_start"] = iso_week_start(who["Date_reported"])
who = who.sort_values("Date_reported")
who_weekly = (
    who.groupby(["iso3", "week_start"], as_index=False)
       .agg(
           country=("Country", latest_non_missing),
           who_region=("WHO_region", latest_non_missing),
           who_new_cases=("New_cases", lambda x: x.sum(min_count=MIN_VALID_OBSERVATIONS_PER_WEEK)),
           who_new_deaths=("New_deaths", lambda x: x.sum(min_count=MIN_VALID_OBSERVATIONS_PER_WEEK)),
           who_cases_valid_observations=("New_cases", "count"),
           who_deaths_valid_observations=("New_deaths", "count"),
           who_cumulative_cases=("Cumulative_cases", latest_non_missing),
           who_cumulative_deaths=("Cumulative_deaths", latest_non_missing),
       )
)

# ---------------------------------------------------------------------
# 2. Completar calendari setmanal sense convertir absències en zeros
# ---------------------------------------------------------------------
calendar_parts = []
for iso3, part in who_weekly.groupby("iso3", sort=False):
    part = part.sort_values("week_start").set_index("week_start")
    calendar = pd.date_range(part.index.min(), part.index.max(), freq="W-MON")
    part = part.reindex(calendar)
    part.index.name = "week_start"
    part["iso3"] = iso3
    part["country"] = part["country"].ffill().bfill().fillna(iso3)
    part["who_region"] = part["who_region"].ffill().bfill()
    calendar_parts.append(part.reset_index())
panel = pd.concat(calendar_parts, ignore_index=True)
iso = panel["week_start"].dt.isocalendar()
panel["iso_year"] = iso.year.astype(int)
panel["iso_week"] = iso.week.astype(int)
panel = panel.sort_values(["iso3", "week_start"]).reset_index(drop=True)

# ---------------------------------------------------------------------
# 3. OMS hospitalitzacions/UCI: última observació setmanal, no suma
# ---------------------------------------------------------------------
hosp_path = first_existing(WHO_HOSP_CANDIDATES, required=False)
if hosp_path:
    hosp = pd.read_csv(hosp_path, low_memory=False)
    hosp["iso3"] = hosp["Country_code"].map(clean_code)
    hosp["Date_reported"] = pd.to_datetime(hosp["Date_reported"], errors="coerce")
    hosp = hosp[hosp["iso3"].isin(VALID_ISO3)].dropna(subset=["Date_reported"]).copy()
    hosp["week_start"] = iso_week_start(hosp["Date_reported"])
    hosp_cols = [
        "Covid_new_hospitalizations_last_7days",
        "Covid_new_icu_admissions_last_7days",
        "Covid_new_hospitalizations_last_28days",
        "Covid_new_icu_admissions_last_28days",
    ]
    for col in hosp_cols:
        hosp[col] = pd.to_numeric(hosp[col], errors="coerce")
    hosp = hosp.sort_values("Date_reported")
    hosp_weekly = hosp.groupby(["iso3", "week_start"], as_index=False).agg(
        **{col.lower(): (col, latest_non_missing) for col in hosp_cols}
    )
    if hosp_weekly.duplicated(["iso3", "week_start"]).any():
        raise ValueError("Duplicats després de l'agregació setmanal OMS hospital/UCI.")
    panel = panel.merge(hosp_weekly, on=["iso3", "week_start"], how="left", validate="one_to_one")
else:
    warnings.warn("No s'ha trobat el fitxer OMS d'hospitalitzacions/UCI; s'afegeixen columnes absents.")
    for col in ["covid_new_hospitalizations_last_7days", "covid_new_icu_admissions_last_7days",
                "covid_new_hospitalizations_last_28days", "covid_new_icu_admissions_last_28days"]:
        panel[col] = np.nan

# ---------------------------------------------------------------------
# 4. World Bank: filtrar codis país, validar unicitat i retardar 2 anys
# ---------------------------------------------------------------------
if not WB_DIR.exists():
    raise FileNotFoundError(f"No existeix {WB_DIR}")
wb_parts = []
for variable, filename in WB_FILES.items():
    path = WB_DIR / filename
    if not path.exists():
        warnings.warn(f"Indicador WDI absent: {path.name}")
        continue
    frame = pd.read_csv(path, low_memory=False)
    required = {"iso3", "year", "value"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{filename}: s'esperaven les columnes {sorted(required)}")
    frame["iso3"] = frame["iso3"].map(clean_code)
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame[frame["iso3"].isin(VALID_ISO3)].dropna(subset=["year"]).copy()
    frame["year"] = frame["year"].astype(int)
    if frame.duplicated(["iso3", "year"]).any():
        duplicate_rows = frame[frame.duplicated(["iso3", "year"], keep=False)]
        conflicts = duplicate_rows.groupby(["iso3", "year"])["value"].nunique(dropna=False)
        if (conflicts > 1).any():
            bad_keys = conflicts[conflicts > 1].head(10)
            raise ValueError(
                f"Clau WDI duplicada amb valors contradictoris a {filename}:\n{bad_keys}"
            )
        frame = frame.drop_duplicates(["iso3", "year"], keep="first")
    frame = frame[["iso3", "year", "value"]].rename(columns={"value": variable})
    frame["iso_year_join"] = frame["year"] + ANNUAL_RELEASE_LAG_YEARS
    wb_parts.append(frame[["iso3", "iso_year_join", variable]])
if wb_parts:
    wb_wide = wb_parts[0]
    for frame in wb_parts[1:]:
        wb_wide = wb_wide.merge(frame, on=["iso3", "iso_year_join"], how="outer", validate="one_to_one")
    panel = panel.merge(wb_wide, left_on=["iso3", "iso_year"], right_on=["iso3", "iso_year_join"],
                        how="left", validate="many_to_one").drop(columns=["iso_year_join"])
    required_wb = {"population_total", "population_65_plus_pct", "gdp_per_capita_ppp"}
    absent_wb = required_wb - set(panel.columns)
    if absent_wb:
        raise ValueError(f"Falten indicadors WDI imprescindibles per a taxes/índex: {sorted(absent_wb)}")
else:
    raise RuntimeError("No s'ha pogut integrar cap indicador WDI.")

# ---------------------------------------------------------------------
# 5. JMP: només residència total i servei bàsic; retard de 2 anys
# ---------------------------------------------------------------------
if not JMP_DIR.exists():
    raise FileNotFoundError(f"No existeix {JMP_DIR}")
jmp_parts = []
for variable, filename in JMP_FILES.items():
    path = JMP_DIR / filename
    if not path.exists():
        warnings.warn(f"Fitxer JMP absent: {path.name}")
        continue
    frame = pd.read_csv(path, low_memory=False)
    required = {"country", "year", "residence_type", "service_level", "value"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{filename}: columnes esperades {sorted(required)}")
    frame["iso3"] = frame["country"].map(clean_code)
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame[
        frame["iso3"].isin(VALID_ISO3)
        & frame["residence_type"].astype(str).str.casefold().eq("total")
        & frame["service_level"].astype(str).str.casefold().eq("basic service")
    ].dropna(subset=["year"]).copy()
    frame["year"] = frame["year"].astype(int)
    if frame.duplicated(["iso3", "year"]).any():
        raise ValueError(f"Clau JMP país-any duplicada a {filename} després dels filtres.")
    frame["iso_year_join"] = frame["year"] + ANNUAL_RELEASE_LAG_YEARS
    jmp_parts.append(frame[["iso3", "iso_year_join", "value"]].rename(columns={"value": variable}))
if jmp_parts:
    jmp_wide = jmp_parts[0]
    for frame in jmp_parts[1:]:
        jmp_wide = jmp_wide.merge(frame, on=["iso3", "iso_year_join"], how="outer", validate="one_to_one")
    panel = panel.merge(jmp_wide, left_on=["iso3", "iso_year"], right_on=["iso3", "iso_year_join"],
                        how="left", validate="many_to_one").drop(columns=["iso_year_join"])

# ---------------------------------------------------------------------
# 6. CRU-CY: parse .per i unir el mes completament anterior
# ---------------------------------------------------------------------
if not CRU_DIR.exists():
    raise FileNotFoundError(f"No existeix la còpia CRU-CY original: {CRU_DIR}")
pattern = re.compile(r"^crucy\.v4\.10\.\d{4}\.\d{4}\.(.+)\.([a-z]{3})\.per$", re.I)
climate_records = {}
cru_unmapped = set()
cru_files = sorted(CRU_DIR.rglob("*.per"))
for path in cru_files:
    match = pattern.match(path.name)
    if not match:
        continue
    country_name = match.group(1).replace("_", " ").strip()
    variable = match.group(2).lower()
    if variable not in CRU_VARIABLES or country_name.casefold() == "all":
        continue
    iso3 = map_country_name(country_name)
    if iso3 not in VALID_ISO3:
        cru_unmapped.add(country_name)
        continue
    try:
        with path.open("r", encoding="latin-1") as handle:
            for line in handle:
                tokens = line.split()
                if len(tokens) < 13 or not re.fullmatch(r"\d{4}", tokens[0]):
                    continue
                year = int(tokens[0])
                if not 1901 <= year <= 2025:
                    continue
                try:
                    vals = [float(v.replace("D", "E").replace("d", "e")) for v in tokens[1:13]]
                except ValueError:
                    continue
                for month, value in enumerate(vals, start=1):
                    if value in CRU_MISSING:
                        value = np.nan
                    key = (iso3, pd.Timestamp(year=year, month=month, day=1))
                    record = climate_records.setdefault(key, {})
                    if variable in record:
                        raise ValueError(
                            f"CRU-CY duplicat per {iso3}, {year}-{month:02d}, {variable}; "
                            "cal revisar les còpies de fitxers."
                        )
                    record[variable] = value
    except Exception as exc:
        raise RuntimeError(f"Error llegint {path.name}: {exc}") from exc

# ============================================================
# AUDITORIA DE FITXERS CRU-CY PER PAÍS
# ============================================================

files_by_iso3 = {}

for path in cru_files:
    match = pattern.match(path.name)
    if not match:
        continue

    country_name = match.group(1).replace("_", " ").strip()
    variable = match.group(2).lower()

    if variable not in CRU_VARIABLES or country_name.casefold() == "all":
        continue

    iso3 = map_country_name(country_name)

    if iso3:
        files_by_iso3.setdefault(iso3, set()).add(variable)

panel_countries = set(panel["iso3"].dropna().unique())

audit_cru = pd.DataFrame([
    {
        "iso3": iso,
        "files_found": iso in files_by_iso3,
        "n_variables": len(files_by_iso3.get(iso, set())),
        "variables_found": sorted(files_by_iso3.get(iso, set()))
    }
    for iso in sorted(panel_countries)
])

print("\nAUDITORIA CRU-CY: PAÏSOS DEL PANEL")
print("Països al panell:", len(panel_countries))
print("Països amb fitxers CRU:", audit_cru["files_found"].sum())
print("Països sense fitxers CRU:", (~audit_cru["files_found"]).sum())

print("\nPAÏSOS SENSE CAP FITXER CRU:")
print(audit_cru.loc[~audit_cru["files_found"]].to_string(index=False))

print("\nPAÏSOS AMB FITXERS PERÒ MENYS DE 10 VARIABLES:")
print(audit_cru.loc[
    audit_cru["files_found"] & (audit_cru["n_variables"] < 10)
].to_string(index=False))

print("\nNOMS CRU NO MAPEJATS:")
print(sorted(cru_unmapped))

if not climate_records:
    raise RuntimeError("No s'ha pogut llegir cap fitxer CRU-CY. Revisa l'estructura dels .per.")
climate = pd.DataFrame([
    {"iso3": iso3, "climate_month": month, **values}
    for (iso3, month), values in climate_records.items()
])
for variable in sorted(CRU_VARIABLES):
    if variable not in climate.columns:
        climate[variable] = np.nan
if climate.duplicated(["iso3", "climate_month"]).any():
    raise ValueError("CRU-CY ha generat claus país-mes duplicades.")


# ============================================================
# AUDITORIA DE COBERTURA CLIMÀTICA REAL ABANS DE LA FUSIÓ
# ============================================================

climate_cols = sorted(CRU_VARIABLES)

# Mesos que realment necessita el panell epidemiològic.
requested_climate = (
    panel[["iso3", "week_start"]]
    .assign(
        climate_month=lambda x: (
            x["week_start"].dt.to_period("M") - CLIMATE_LAG_MONTHS
        ).dt.to_timestamp()
    )[["iso3", "climate_month"]]
    .drop_duplicates()
)

# Comprovar si existeix la clau i quants valors climàtics són vàlids.
climate_check = requested_climate.merge(
    climate,
    on=["iso3", "climate_month"],
    how="left",
    indicator=True,
    validate="one_to_one"
)

climate_check["n_valid_climate_vars"] = (
    climate_check[climate_cols].notna().sum(axis=1)
)

climate_check["has_any_climate"] = (
    climate_check["n_valid_climate_vars"] > 0
)

climate_check["has_all_climate"] = (
    climate_check["n_valid_climate_vars"] == len(climate_cols)
)

# Resum per país.
climate_country_audit = (
    climate_check.groupby("iso3")
    .agg(
        requested_months=("climate_month", "size"),
        matched_months=("_merge", lambda x: (x == "both").sum()),
        months_with_any_climate=("has_any_climate", "sum"),
        months_with_all_10=("has_all_climate", "sum"),
    )
)

climate_country_audit["coverage_any_pct"] = (
    climate_country_audit["months_with_any_climate"]
    / climate_country_audit["requested_months"] * 100
)

climate_country_audit["coverage_all10_pct"] = (
    climate_country_audit["months_with_all_10"]
    / climate_country_audit["requested_months"] * 100
)

print("\n========== AUDITORIA CLIMÀTICA REAL ==========")
print("Països al panell:", climate_country_audit.shape[0])
print("Combinacions país-mes requerides:", len(climate_check))
print("Claus amb fitxer/registres CRU:", (climate_check["_merge"] == "both").sum())
print("Mesos amb almenys una variable climàtica:", climate_check["has_any_climate"].sum())
print("Mesos amb les 10 variables climàtiques:", climate_check["has_all_climate"].sum())

print("\nVALORS VÀLIDS PER VARIABLE:")
print(climate_check[climate_cols].notna().sum().to_string())

print("\nPAÏSOS SENSE CAP MES AMB CLIMA VÀLID:")
print(
    climate_country_audit.loc[
        climate_country_audit["months_with_any_climate"] == 0
    ].to_string()
)

print("\nPAÏSOS AMB COBERTURA CLIMÀTICA INFERIOR AL 50%:")
print(
    climate_country_audit.loc[
        climate_country_audit["coverage_any_pct"] < 50
    ].sort_values("coverage_any_pct").round(2).to_string()
)

print("\nDISTRIBUCIÓ DE COBERTURA PER PAÍS:")
print(
    climate_country_audit[
        ["coverage_any_pct", "coverage_all10_pct"]
    ].describe().round(2).to_string()
)

# Mostrar alguns mesos sense cap valor climàtic.
print("\nEXEMPLES DE MESOS SENSE CAP VARIABLE CLIMÀTICA:")
print(
    climate_check.loc[
        ~climate_check["has_any_climate"],
        ["iso3", "climate_month", "n_valid_climate_vars"]
    ].head(30).to_string(index=False)
)


# El dilluns de la setmana determina el mes de referència; s'uneix el mes anterior.
month_period = panel["week_start"].dt.to_period("M") - CLIMATE_LAG_MONTHS
panel["climate_month"] = month_period.dt.to_timestamp()
panel = panel.merge(climate, on=["iso3", "climate_month"], how="left", validate="many_to_one")
panel = panel.drop(columns=["climate_month"])


# ---------------------------------------------------------------------
# 7. TAXES, ÍNDEX IES, VSE I IGC
# ---------------------------------------------------------------------

# ============================================================
# 7.1. TAXES EPIDEMIOLÒGIQUES PER MILIÓ D'HABITANTS
# ============================================================

pop = pd.to_numeric(
    panel.get("population_total", np.nan),
    errors="coerce"
)

pop = pop.where(pop > 0)

panel["who_cases_per_million"] = (
    pd.to_numeric(panel["who_new_cases"], errors="coerce")
    / pop * 1_000_000
)

panel["who_deaths_per_million"] = (
    pd.to_numeric(panel["who_new_deaths"], errors="coerce")
    / pop * 1_000_000
)

panel.loc[
    panel["who_cases_per_million"] < 0,
    "who_cases_per_million"
] = np.nan

panel.loc[
    panel["who_deaths_per_million"] < 0,
    "who_deaths_per_million"
] = np.nan

panel["log_cases_per_million"] = np.log1p(
    panel["who_cases_per_million"]
)

panel["log_deaths_per_million"] = np.log1p(
    panel["who_deaths_per_million"]
)


# ============================================================
# 7.2. PERÍODE DE REFERÈNCIA
# ============================================================

reference_mask = panel["iso_year"].between(
    INDEX_REFERENCE_START,
    INDEX_REFERENCE_END
)


# ============================================================
# 7.3. IES: ÍNDEX EPIDEMIOLÒGIC-SANITARI
# ============================================================

panel["ies_incidence_component"] = robust_normalize(
    panel["log_cases_per_million"],
    reference_mask
)

panel["ies_mortality_component"] = robust_normalize(
    panel["log_deaths_per_million"],
    reference_mask
)

IES_COMPONENTS = [
    "ies_incidence_component",
    "ies_mortality_component"
]

# Conservar la versió estricta original.
panel["ies_original"] = (
    panel[IES_COMPONENTS].mean(axis=1, skipna=False)
)

# Nombre de components disponibles.
panel["ies_n_components"] = (
    panel[IES_COMPONENTS].notna().sum(axis=1)
)

# Reconstrucció amb els components disponibles.
panel["ies"] = (
    panel[IES_COMPONENTS].mean(axis=1, skipna=True)
)

panel.loc[
    panel["ies_n_components"] < IES_MIN_COMPONENTS,
    "ies"
] = np.nan

panel["ies_partial"] = (
    (
        panel["ies_n_components"] < len(IES_COMPONENTS)
    )
    & panel["ies"].notna()
).astype("int8")


# ============================================================
# 7.4. VSE: ÍNDEX DE VULNERABILITAT SOCIOECONÒMICA
# ============================================================

# Envelliment demogràfic.
panel["vse_age65_component"] = robust_normalize(
    panel["population_65_plus_pct"],
    reference_mask
)

# Menor PIB per càpita implica més vulnerabilitat.
panel["vse_gdp_component"] = robust_normalize(
    np.log1p(
        pd.to_numeric(
            panel["gdp_per_capita_ppp"],
            errors="coerce"
        )
    ),
    reference_mask,
    higher_is_more=False
)

# Serveis bàsics: menor cobertura implica més vulnerabilitat.
panel["vse_water_component"] = robust_normalize(
    panel["jmp_drinking_water_basic_pct"],
    reference_mask,
    higher_is_more=False
)

panel["vse_sanitation_component"] = robust_normalize(
    panel["jmp_sanitation_basic_pct"],
    reference_mask,
    higher_is_more=False
)

# Nombre de serveis disponibles.
SERVICE_COMPONENTS = [
    "vse_water_component",
    "vse_sanitation_component"
]

panel["vse_services_n_components"] = (
    panel[SERVICE_COMPONENTS].notna().sum(axis=1)
)

# Mitjana dels serveis disponibles.
panel["vse_basic_services_component"] = (
    panel[SERVICE_COMPONENTS].mean(
        axis=1,
        skipna=True
    )
)

# No es calcula el component de serveis si no n'hi ha cap.
panel.loc[
    panel["vse_services_n_components"] == 0,
    "vse_basic_services_component"
] = np.nan


# ============================================================
# 7.5. VSE: AGREGACIÓ DELS COMPONENTS
# ============================================================

VSE_COMPONENTS = [
    "vse_age65_component",
    "vse_gdp_component",
    "vse_basic_services_component"
]

# Conservar la versió estricta original.
panel["vse_original"] = (
    panel[VSE_COMPONENTS].mean(axis=1, skipna=False)
)

panel["vse_n_components"] = (
    panel[VSE_COMPONENTS].notna().sum(axis=1)
)

# Mitjana dels components disponibles.
panel["vse"] = (
    panel[VSE_COMPONENTS].mean(
        axis=1,
        skipna=True
    )
)

# Exigim almenys dos dels tres components.
panel.loc[
    panel["vse_n_components"] < VSE_MIN_COMPONENTS,
    "vse"
] = np.nan

panel["vse_partial"] = (
    (
        panel["vse_n_components"] < len(VSE_COMPONENTS)
    )
    & panel["vse"].notna()
).astype("int8")


# ============================================================
# 7.6. IGC: ÍNDEX GLOBAL ORIGINAL
# ============================================================

# Es manté la ponderació original:
# IES = 75%
# VSE = 25%

panel["igc_original"] = (
    0.75 * panel["ies_original"]
    + 0.25 * panel["vse_original"]
)

# Índex global reconstruït.
# Es calcula únicament quan IES i VSE estan disponibles.

valid_igc = panel[
    ["ies", "vse"]
].notna().all(axis=1)

panel["igc"] = (
    0.75 * panel["ies"]
    + 0.25 * panel["vse"]
)

panel.loc[
    ~valid_igc,
    "igc"
] = np.nan

panel["igc_partial"] = (
    (
        panel["ies_partial"].astype(bool)
        | panel["vse_partial"].astype(bool)
    )
    & valid_igc
).astype("int8")


# ============================================================
# 7.7. VALIDACIONS
# ============================================================

for col in [
    "ies_incidence_component",
    "ies_mortality_component",
    "vse_age65_component",
    "vse_gdp_component",
    "vse_water_component",
    "vse_sanitation_component",
    "vse_basic_services_component",
    "ies",
    "vse",
    "igc",
]:
    values = panel[col].dropna()

    if not values.between(0, 1).all():
        raise ValueError(
            f"{col} conté valors fora del rang [0, 1]."
        )

# Comprovar que no existeixen índexs sense components.
if (
    (panel["ies_n_components"] == 0)
    & panel["ies"].notna()
).any():
    raise ValueError("IES disponible sense cap component.")

if (
    (panel["vse_n_components"] < VSE_MIN_COMPONENTS)
    & panel["vse"].notna()
).any():
    raise ValueError("VSE disponible amb menys de dos components.")

if (
    valid_igc
    != panel["igc"].notna()
).any():
    raise ValueError("Inconsistència en la disponibilitat de l'IGC.")


# ============================================================
# 7.8. RESUM DE COBERTURA
# ============================================================

print("\n========== COBERTURA DELS ÍNDEXS ==========")

for col in [
    "ies_original",
    "ies",
    "vse_original",
    "vse",
    "igc_original",
    "igc",
]:
    print(
        f"{col:20s}",
        f"vàlids={panel[col].notna().sum():7,}",
        f"cobertura={panel[col].notna().mean()*100:6.2f}%"
    )

print("\nComponents IES:")
print(
    panel["ies_n_components"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nComponents VSE:")
print(
    panel["vse_n_components"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nServeis bàsics disponibles:")
print(
    panel["vse_services_n_components"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nÍndexs parcials:")
print("IES parcial:", panel["ies_partial"].sum())
print("VSE parcial:", panel["vse_partial"].sum())
print("IGC parcial:", panel["igc_partial"].sum())


# Retards i mitjanes mòbils: només valors presents i anteriors.
panel = panel.sort_values(["iso3", "week_start"]).reset_index(drop=True)
for col in ["who_cases_per_million", "who_deaths_per_million", "ies"]:
    grp = panel.groupby("iso3", sort=False)[col]
    for lag in (1, 2, 4):
        panel[f"{col}_lag{lag}"] = grp.shift(lag)
    panel[f"{col}_previous_4w_mean"] = grp.transform(
        lambda s: s.shift(1).rolling(4, min_periods=4).mean()
    )

# Cicle anual de setmana.
panel["week_sin"] = np.sin(2 * np.pi * panel["iso_week"] / 52.1775)
panel["week_cos"] = np.cos(2 * np.pi * panel["iso_week"] / 52.1775)

# Etiqueta: mitjana IES de les quatre setmanes futures; exigeix les quatre.
ies_group = panel.groupby("iso3", sort=False)["ies"]
future = pd.concat([ies_group.shift(-h) for h in range(1, HORIZON_WEEKS + 1)], axis=1)
panel["ies_future_4w"] = future.mean(axis=1, skipna=False)
panel["target_valid_future_weeks"] = future.notna().sum(axis=1)
panel.loc[panel["target_valid_future_weeks"] != HORIZON_WEEKS, "ies_future_4w"] = np.nan

# Indicadors d'absència per als predictors originals (no per a les etiquetes).
source_columns = [c for c in panel.columns if c.startswith(("who_", "covid_", "gdp_", "health_", "hospital_",
    "life_", "nurses_", "physicians_", "population_", "unemployment_", "urban_", "jmp_", "tmp", "tmn", "tmx",
    "pre", "dtr", "vap", "cld", "wet", "frs", "pet"))]
for col in source_columns:
    if pd.api.types.is_numeric_dtype(panel[col]):
        panel[f"{col}_missing"] = panel[col].isna().astype("int8")

# ---------------------------------------------------------------------
# 8. Validació final i EDA resumida
# ---------------------------------------------------------------------
panel = panel.sort_values(["iso3", "week_start"]).reset_index(drop=True)
if panel.duplicated(["iso3", "week_start"]).any():
    raise ValueError("La clau final (iso3, week_start) no és única.")
if panel[["iso3", "week_start"]].isna().any().any():
    raise ValueError("Hi ha claus finals absents.")

# Ordre estable de columnes: identificadors primer.
key_cols = ["iso3", "country", "who_region", "week_start", "iso_year", "iso_week"]
other_cols = [c for c in panel.columns if c not in key_cols]
panel = panel[key_cols + other_cols]

print("\n================ RESUM DEL DATASET ================")
print(f"Fitxer final: {OUTPUT.relative_to(ROOT)}")
print(f"Files: {len(panel):,}")
print(f"Països: {panel['iso3'].nunique():,}")
print(f"Període: {panel['week_start'].min().date()} → {panel['week_start'].max().date()}")
print(f"Columnes: {panel.shape[1]:,}")
print(f"Duplicats país-setmana: {panel.duplicated(['iso3','week_start']).sum()}")
print(f"Codis CRU no harmonitzats (exemples): {sorted(cru_unmapped)[:30]}")

print("\nCOBERTURA PER BLOC")
coverage = []
blocks = {
    "OMS epidemiologia": ["who_new_cases", "who_new_deaths"],
    "OMS clínica": [c for c in panel.columns if c.startswith("covid_new_")],
    "World Bank": list(WB_FILES.keys()),
    "JMP": list(JMP_FILES.keys()),
    "CRU-CY": sorted(CRU_VARIABLES),
}
for block, cols in blocks.items():
    present = [c for c in cols if c in panel.columns]
    if present:
        coverage.append({"bloc": block, "variables": len(present),
                         "absencia_mitjana_pct": round(panel[present].isna().mean().mean() * 100, 2)})
print(pd.DataFrame(coverage).to_string(index=False))

print("\nDISTRIBUCIÓ ANUAL DE L'OBJECTIU IES FUTUR 4 SETMANES")
annual = panel.groupby("iso_year")["ies_future_4w"].agg(
    n="count", mitjana="mean", mediana="median", p90=lambda x: x.quantile(.90),
    absencia=lambda x: x.isna().mean() * 100
)
print(annual.round(4).to_string())

print("\nESTADÍSTICS DE LES VARIABLES PRINCIPALS")
main_stats = [c for c in ["who_cases_per_million", "who_deaths_per_million", "ies", "ies_future_4w", "vse", "igc"] if c in panel]
print(panel[main_stats].describe(percentiles=[.01, .25, .5, .75, .90, .95, .99]).T.round(4).to_string())

print("\nCOBERTURA DE L'OBJECTIU PER REGIÓ OMS")
if "who_region" in panel:
    regional = panel.groupby("who_region", dropna=False).agg(
        països=("iso3", "nunique"), files=("iso3", "size"),
        objectius_valids=("ies_future_4w", "count")
    )
    regional["cobertura_pct"] = regional["objectius_valids"] / regional["files"] * 100
    print(regional.round(2).to_string())

# No sobreescriure una versió existent accidentalment.
if OUTPUT.exists() and not ALLOW_OVERWRITE:
    raise FileExistsError(
        f"Ja existeix {OUTPUT}. No s'ha sobreescrit. Si realment vols reemplaçar-la, "
        "revisa el fitxer existent i canvia ALLOW_OVERWRITE=True manualment."
    )
panel.to_csv(OUTPUT, index=False, date_format="%Y-%m-%d", encoding="utf-8-sig")
print(f"\nDATASET CREAT CORRECTAMENT: {OUTPUT}")
print("Només s'ha creat el fitxer final; les fonts originals no s'han modificat.")
