
# ============================================================
# TFM - DESCÀRREGA AUTOMÀTICA DE DADES SOCIOECONÒMIQUES
# I CLIMÀTIQUES
#
# Fonts:
#   - World Bank Indicators API
#   - Open-Meteo Historical Weather API (ERA5)
#   - NOAA GHCN-Daily
#
# Sortides:
#   data/raw/world_bank/
#   data/raw/open_meteo/
#   data/raw/noaa_ghcn/
#   data/processed/context/
#
# Executar des de l'arrel del projecte.
# ============================================================

from pathlib import Path
from datetime import datetime
import re
import time
import json
import math
import hashlib
import requests
import pandas as pd
import numpy as np


# ------------------------------------------------------------
# 1. CONFIGURACIÓ
# ------------------------------------------------------------

ROOT = Path(
    r"C:\Users\Joan\Desktop\TFM-prediccio-epidemiologica"
)

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed" / "context"

WB_DIR = RAW / "world_bank"
METEO_DIR = RAW / "open_meteo"
NOAA_DIR = RAW / "noaa_ghcn"

for folder in [WB_DIR, METEO_DIR, NOAA_DIR, PROCESSED]:
    folder.mkdir(parents=True, exist_ok=True)

INFLUENZA_FILE = (
    RAW / "influenza_a" /
    "weekly-confirmed-cases-of-influenza-a.csv"
)

HANTAVIRUS_FILE = (
    RAW / "hantavirus" /
    "hantavirus_eu_2010_2024.csv"
)

CHICAGO_LAT = 41.8781
CHICAGO_LON = -87.6298

START_DATE = "2010-01-01"
END_DATE = "2024-12-31"

WB_START_YEAR = 2010
WB_END_YEAR = 2024

HEADERS = {
    "User-Agent": "TFM-epidemiological-research/1.0"
}

SESSION = requests.Session()
SESSION.headers.update(HEADERS)

ERRORS = []


# ------------------------------------------------------------
# 2. FUNCIONS GENERALS
# ------------------------------------------------------------

def log(message):
    print(f"\n[{datetime.now():%H:%M:%S}] {message}")


def download_file(url, destination, timeout=180):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0:
        log(f"Ja existeix: {destination.name}")
        return destination

    log(f"Descarregant: {url}")

    response = SESSION.get(url, timeout=timeout)
    response.raise_for_status()

    destination.write_bytes(response.content)

    log(
        f"Desat: {destination.name} "
        f"({destination.stat().st_size / 1024:.1f} KB)"
    )

    return destination


def read_csv_auto(path):
    path = Path(path)

    if not path.exists():
        log(f"No trobat: {path}")
        return None

    try:
        return pd.read_csv(
            path,
            sep=None,
            engine="python",
            encoding="utf-8-sig"
        )
    except UnicodeDecodeError:
        return pd.read_csv(
            path,
            sep=None,
            engine="python",
            encoding="latin1"
        )


def normalize_name(value):
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]", "", value)
    return value


# ------------------------------------------------------------
# 3. IDENTIFICACIÓ DELS PAÏSOS
# ------------------------------------------------------------

def get_world_bank_countries():
    url = (
        "https://api.worldbank.org/v2/country/all"
        "?format=json&per_page=400"
    )

    response = SESSION.get(url, timeout=90)
    response.raise_for_status()

    data = response.json()

    if not isinstance(data, list) or len(data) < 2:
        raise RuntimeError(
            "Resposta inesperada de l'API del World Bank."
        )

    records = []

    for item in data[1]:
        iso3 = str(item.get("id", "")).upper()
        region = item.get("region", {}).get("id", "")

        if not re.fullmatch(r"[A-Z]{3}", iso3):
            continue

        if region == "NA":
            continue

        lat = pd.to_numeric(item.get("latitude"), errors="coerce")
        lon = pd.to_numeric(item.get("longitude"), errors="coerce")

        records.append({
            "iso3": iso3,
            "iso2": item.get("iso2Code"),
            "country": item.get("name"),
            "capital": item.get("capitalCity"),
            "latitude": lat,
            "longitude": lon,
            "region": region
        })

    countries = pd.DataFrame(records).drop_duplicates("iso3")

    countries.to_csv(
        WB_DIR / "world_bank_country_metadata.csv",
        index=False
    )

    return countries


def extract_country_codes(df, countries):
    if df is None or df.empty:
        return set()

    valid_codes = set(countries["iso3"].astype(str))
    found = set()

    # Columnes habituals amb codis ISO3
    code_names = {
        "code", "iso3", "iso3code", "iso_code",
        "country_code", "countrycode",
        "alpha3", "alpha_3"
    }

    for col in df.columns:
        normalized = normalize_name(col)

        if normalized in code_names:
            values = (
                df[col]
                .dropna()
                .astype(str)
                .str.upper()
                .str.strip()
            )

            found.update(
                value for value in values
                if value in valid_codes
            )

    # També busquem columnes amb noms de països
    name_map = {
        normalize_name(row["country"]): row["iso3"]
        for _, row in countries.iterrows()
    }

    name_columns = {
        "country", "countryname", "entity",
        "location", "nation", "area"
    }

    for col in df.columns:
        if normalize_name(col) not in name_columns:
            continue

        values = df[col].dropna().astype(str)

        for value in values.unique():
            code = name_map.get(normalize_name(value))

            if code:
                found.add(code)

    return found


# ------------------------------------------------------------
# 4. WORLD BANK: INDICADORS SOCIOECONÒMICS
# ------------------------------------------------------------

def download_world_bank(countries):
    log("WORLD BANK: descàrrega d'indicadors")

    indicators = {
        "SP.POP.TOTL": "population_total",
        "EN.POP.DNST": "population_density",
        "NY.GDP.PCAP.CD": "gdp_per_capita_usd",
        "SP.URB.TOTL.IN.ZS": "urban_population_pct",
        "SL.UEM.TOTL.ZS": "unemployment_pct",
        "SH.XPD.CHEX.GD.ZS": "health_expenditure_pct_gdp"
    }

    indicator_string = ";".join(indicators.keys())

    url = (
        "https://api.worldbank.org/v2/country/all/indicator/"
        f"{indicator_string}"
    )

    params = {
        "format": "json",
        "date": f"{WB_START_YEAR}:{WB_END_YEAR}",
        "per_page": 20000,
        "page": 1
    }

    records = []

    while True:
        response = SESSION.get(
            url,
            params=params,
            timeout=120
        )
        response.raise_for_status()

        data = response.json()

        if not isinstance(data, list) or len(data) < 2:
            break

        metadata = data[0]
        observations = data[1] or []

        for obs in observations:
            country = obs.get("country", {})
            iso3 = country.get("id")

            if not iso3:
                continue

            indicator_code = obs.get("indicator", {}).get("id")

            records.append({
                "iso3": iso3,
                "country": country.get("value"),
                "year": int(obs["date"]),
                "indicator": indicator_code,
                "value": obs.get("value")
            })

        total_pages = metadata.get("pages", 1)

        if params["page"] >= total_pages:
            break

        params["page"] += 1

    df = pd.DataFrame(records)

    if df.empty:
        raise RuntimeError(
            "World Bank no ha retornat cap observació."
        )

    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    df.to_csv(
        WB_DIR / "world_bank_indicators_long.csv",
        index=False
    )

    wide = (
        df.pivot_table(
            index=["iso3", "country", "year"],
            columns="indicator",
            values="value",
            aggfunc="first"
        )
        .reset_index()
    )

    wide = wide.rename(columns=indicators)

    wide.to_csv(
        PROCESSED / "world_bank_socioeconomic_annual.csv",
        index=False
    )

    # Versió restringida als països del nostre estudi
    relevant = wide[
        wide["iso3"].isin(countries["iso3"])
    ].copy()

    relevant.to_csv(
        PROCESSED / "world_bank_socioeconomic_targets.csv",
        index=False
    )

    log(
        f"World Bank: {len(df):,} observacions; "
        f"{len(relevant):,} files de països objectiu."
    )

    return wide


# ------------------------------------------------------------
# 5. OPEN-METEO: ERA5 PER ALS PAÏSOS MODERNS
# ------------------------------------------------------------

def download_open_meteo(countries):
    log("OPEN-METEO: descàrrega de clima ERA5")

    variables = [
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "relative_humidity_2m_mean",
        "precipitation_sum",
        "wind_speed_10m_mean"
    ]

    base_url = "https://archive-api.open-meteo.com/v1/archive"

    records = []
    failed = []

    selected = countries.merge(
        get_world_bank_countries()[[
            "iso3", "country", "latitude", "longitude"
        ]],
        on="iso3",
        how="left",
        suffixes=("", "_wb")
    )

    # Coordenades del World Bank: capital del país.
    selected["latitude"] = pd.to_numeric(
        selected["latitude"], errors="coerce"
    )
    selected["longitude"] = pd.to_numeric(
        selected["longitude"], errors="coerce"
    )

    selected = selected.drop_duplicates("iso3")

    for i, row in enumerate(
        selected.itertuples(index=False), start=1
    ):
        iso3 = row.iso3
        country = row.country
        lat = row.latitude
        lon = row.longitude

        if pd.isna(lat) or pd.isna(lon):
            failed.append({
                "iso3": iso3,
                "reason": "No hi ha coordenades disponibles"
            })
            continue

        params = {
            "latitude": float(lat),
            "longitude": float(lon),
            "start_date": START_DATE,
            "end_date": END_DATE,
            "daily": ",".join(variables),
            "timezone": "UTC",
            "models": "era5"
        }

        try:
            response = SESSION.get(
                base_url,
                params=params,
                timeout=120
            )
            response.raise_for_status()

            data = response.json()

            if "daily" not in data:
                raise RuntimeError(
                    data.get("reason", "Sense dades diàries")
                )

            daily = pd.DataFrame(data["daily"])

            if daily.empty:
                raise RuntimeError("Resposta climàtica buida")

            daily["iso3"] = iso3
            daily["country"] = country
            daily["latitude"] = lat
            daily["longitude"] = lon

            records.append(daily)

            print(
                f"  [{i}/{len(selected)}] "
                f"{country} ({iso3}): {len(daily)} dies"
            )

        except Exception as exc:
            failed.append({
                "iso3": iso3,
                "reason": str(exc)
            })
            print(f"  ERROR {iso3}: {exc}")

        # Petita pausa per evitar peticions massa seguides.
        time.sleep(0.15)

    if not records:
        raise RuntimeError(
            "No s'ha pogut descarregar cap sèrie climàtica."
        )

    climate = pd.concat(records, ignore_index=True)

    climate = climate.rename(columns={
        "time": "date"
    })

    climate["date"] = pd.to_datetime(
        climate["date"], errors="coerce"
    )

    climate.to_csv(
        METEO_DIR / "era5_daily_country_capitals.csv",
        index=False
    )

    # Agregació setmanal: dilluns com a inici de setmana.
    climate["week_start"] = (
        climate["date"]
        .dt.to_period("W-SUN")
        .dt.start_time
    )

    climate_variables = [
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "relative_humidity_2m_mean",
        "precipitation_sum",
        "wind_speed_10m_mean"
    ]

    climate_variables = [
        col for col in climate_variables
        if col in climate.columns
    ]

    weekly = (
        climate.groupby(
            ["iso3", "country", "week_start"],
            as_index=False
        )[climate_variables]
        .agg({
            "temperature_2m_mean": "mean",
            "temperature_2m_max": "mean",
            "temperature_2m_min": "mean",
            "relative_humidity_2m_mean": "mean",
            "precipitation_sum": "sum",
            "wind_speed_10m_mean": "mean"
        })
    )

    weekly.to_csv(
        PROCESSED / "era5_weekly_country.csv",
        index=False
    )

    if failed:
        pd.DataFrame(failed).to_csv(
            METEO_DIR / "failed_country_downloads.csv",
            index=False
        )

    log(
        f"ERA5: {len(climate):,} registres diaris, "
        f"{len(weekly):,} registres setmanals, "
        f"{len(failed)} països amb errors."
    )

    return climate, weekly


# ------------------------------------------------------------
# 6. NOAA: INVENTARIS I ESTACIONS DE CHICAGO
# ------------------------------------------------------------

def download_noaa_metadata():
    log("NOAA: descarregant inventaris")

    base = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/"

    stations_path = download_file(
        base + "ghcnd-stations.txt",
        NOAA_DIR / "ghcnd-stations.txt"
    )

    inventory_path = download_file(
        base + "ghcnd-inventory.txt",
        NOAA_DIR / "ghcnd-inventory.txt"
    )

    download_file(
        base + "readme.txt",
        NOAA_DIR / "readme.txt"
    )

    return stations_path, inventory_path


def haversine_km(lat1, lon1, lat2, lon2):
    radius = 6371.0

    lat1, lon1, lat2, lon2 = map(
        math.radians,
        [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    return 2 * radius * math.asin(math.sqrt(a))


def select_chicago_stations(stations_path, inventory_path):
    station_records = []

    with open(
        stations_path, "r", encoding="latin1"
    ) as f:
        for line in f:
            try:
                station_records.append({
                    "station_id": line[0:11].strip(),
                    "latitude": float(line[12:20]),
                    "longitude": float(line[21:30]),
                    "elevation": line[31:37].strip(),
                    "state": line[38:40].strip(),
                    "station_name": line[41:71].strip()
                })
            except Exception:
                continue

    stations = pd.DataFrame(station_records)

    inventory_records = []

    with open(
        inventory_path, "r", encoding="latin1"
    ) as f:
        for line in f:
            try:
                station_id = line[0:11].strip()
                lat = float(line[12:20])
                lon = float(line[21:30])
                element = line[31:35].strip()
                first_year = int(line[36:40])
                last_year = int(line[41:45])

                if not (
                    first_year <= 1918 <= last_year
                ):
                    continue

                if element not in [
                    "TMAX", "TMIN", "PRCP", "SNOW"
                ]:
                    continue

                distance = haversine_km(
                    CHICAGO_LAT,
                    CHICAGO_LON,
                    lat,
                    lon
                )

                if distance <= 100:
                    inventory_records.append({
                        "station_id": station_id,
                        "element": element,
                        "first_year": first_year,
                        "last_year": last_year,
                        "distance_km": distance
                    })

            except Exception:
                continue

    inventory = pd.DataFrame(inventory_records)

    if inventory.empty:
        raise RuntimeError(
            "No s'han trobat estacions a prop de Chicago "
            "amb inventari que inclogui 1918."
        )

    availability = (
        inventory.groupby("station_id")
        .agg(
            n_variables=("element", "nunique"),
            elements=(
                "element",
                lambda x: ",".join(sorted(set(x)))
            ),
            distance_km=("distance_km", "min")
        )
        .reset_index()
    )

    availability = availability.sort_values(
        ["n_variables", "distance_km"],
        ascending=[False, True]
    )

    availability = availability.merge(
        stations,
        on="station_id",
        how="left"
    )

    availability.to_csv(
        NOAA_DIR / "chicago_candidate_stations_1918.csv",
        index=False
    )

    print("\nEstacions candidates:")
    print(availability.head(10).to_string(index=False))

    return availability


# ------------------------------------------------------------
# 7. NOAA: DESCÀRREGA I LECTURA DEL FITXER DLY
# ------------------------------------------------------------

def parse_ghcn_dly(path):
    records = []

    with open(path, "r", encoding="latin1") as f:
        for line in f:
            if len(line) < 269:
                continue

            station_id = line[0:11].strip()

            try:
                year = int(line[11:15])
                month = int(line[15:17])
            except Exception:
                continue

            element = line[17:21].strip()

            if element not in [
                "TMAX", "TMIN", "PRCP", "SNOW"
            ]:
                continue

            for day in range(1, 32):
                start = 21 + (day - 1) * 8
                field = line[start:start + 8]

                if len(field) < 8:
                    continue

                try:
                    value = int(field[0:5])
                except Exception:
                    continue

                # -9999 = dada absent
                if value == -9999:
                    continue

                # S'ignoren observacions amb bandera QC.
                qflag = field[6:7]

                if qflag.strip():
                    continue

                try:
                    date = pd.Timestamp(
                        year=year,
                        month=month,
                        day=day
                    )
                except Exception:
                    continue

                if date.year != 1918:
                    continue

                if element in ["TMAX", "TMIN"]:
                    value = value / 10.0
                else:
                    value = value / 10.0

                records.append({
                    "station_id": station_id,
                    "date": date,
                    "element": element,
                    "value": value
                })

    if not records:
        return pd.DataFrame()

    long = pd.DataFrame(records)

    wide = (
        long.pivot_table(
            index=["station_id", "date"],
            columns="element",
            values="value",
            aggfunc="first"
        )
        .reset_index()
    )

    wide.columns.name = None

    wide = wide.rename(columns={
        "TMAX": "tmax_c",
        "TMIN": "tmin_c",
        "PRCP": "prcp_mm",
        "SNOW": "snow_mm"
    })

    return wide


def download_chicago_noaa(stations):
    log("NOAA: descarregant dades de Chicago de 1918")

    base = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/"

    candidates = stations.head(5)

    chosen_data = None
    chosen_station = None

    for row in candidates.itertuples(index=False):
        station_id = row.station_id

        url = f"{base}{station_id}.dly"
        destination = NOAA_DIR / "stations" / f"{station_id}.dly"

        try:
            download_file(url, destination)

            parsed = parse_ghcn_dly(destination)

            if parsed.empty:
                print(
                    f"  {station_id}: cap observació vàlida de 1918."
                )
                continue

            available_elements = [
                col for col in [
                    "tmax_c", "tmin_c", "prcp_mm", "snow_mm"
                ]
                if col in parsed.columns
            ]

            if chosen_data is None:
                chosen_data = parsed
                chosen_station = row

            # Preferim una estació amb les tres variables bàsiques.
            if all(
                col in parsed.columns
                for col in ["tmax_c", "tmin_c", "prcp_mm"]
            ):
                chosen_data = parsed
                chosen_station = row
                break

            print(
                f"  {station_id}: variables disponibles "
                f"{available_elements}"
            )

        except Exception as exc:
            ERRORS.append({
                "source": "NOAA",
                "station": station_id,
                "error": str(exc)
            })

    if chosen_data is None:
        raise RuntimeError(
            "No s'han pogut recuperar observacions NOAA "
            "vàlides per a Chicago."
        )

    chosen_data = chosen_data.sort_values("date")

    chosen_data.to_csv(
        PROCESSED / "chicago_1918_climate_daily.csv",
        index=False
    )

    chosen_data["week_start"] = (
        chosen_data["date"]
        .dt.to_period("W-SUN")
        .dt.start_time
    )

    aggregation = {}

    for col in [
        "tmax_c", "tmin_c", "prcp_mm", "snow_mm"
    ]:
        if col in chosen_data.columns:
            aggregation[col] = (
                "sum" if col in ["prcp_mm", "snow_mm"]
                else "mean"
            )

    weekly = (
        chosen_data.groupby("week_start", as_index=False)
        .agg(aggregation)
    )

    weekly.to_csv(
        PROCESSED / "chicago_1918_climate_weekly.csv",
        index=False
    )

    metadata = {
        "station_id": chosen_station.station_id,
        "station_name": chosen_station.station_name,
        "distance_km": float(chosen_station.distance_km),
        "elements_in_inventory": chosen_station.elements,
        "n_daily_records": len(chosen_data),
        "source": "NOAA GHCN-Daily",
        "period": "1918"
    }

    with open(
        PROCESSED / "chicago_1918_climate_station.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    log(
        f"Chicago: estació {chosen_station.station_id}; "
        f"{len(chosen_data)} observacions diàries."
    )

    return chosen_data, weekly


# ------------------------------------------------------------
# 8. EXECUCIÓ PRINCIPAL
# ------------------------------------------------------------

def main():
    print("=" * 70)
    print("TFM - DESCÀRREGA DE DADES SOCIOECONÒMIQUES I CLIMÀTIQUES")
    print("=" * 70)

    if not ROOT.exists():
        raise FileNotFoundError(
            f"No existeix la carpeta del projecte: {ROOT}"
        )

    # A. Metadades de països
    countries = get_world_bank_countries()

    # B. Llegim els fitxers epidemiològics existents
    influenza = read_csv_auto(INFLUENZA_FILE)
    hantavirus = read_csv_auto(HANTAVIRUS_FILE)

    # C. Detectem països objectiu
    codes = set()

    codes.update(
        extract_country_codes(influenza, countries)
    )

    codes.update(
        extract_country_codes(hantavirus, countries)
    )

    # Si el fitxer d'hantavirus no té ISO3 però té noms
    # de països, la funció anterior intenta identificar-los.
    selected = countries[
        countries["iso3"].isin(codes)
    ].copy()

    if selected.empty:
        raise RuntimeError(
            "No s'han pogut identificar països als CSV "
            "d'influenza i hantavirus. Cal revisar-ne les columnes."
        )

    selected.to_csv(
        PROCESSED / "target_countries.csv",
        index=False
    )

    print("\nPaïsos identificats:")
    print(
        selected[["iso3", "country"]]
        .sort_values("country")
        .to_string(index=False)
    )

    # D. World Bank
    try:
        download_world_bank(selected)
    except Exception as exc:
        ERRORS.append({
            "source": "World Bank",
            "error": str(exc)
        })
        print(f"ERROR World Bank: {exc}")

    # E. ERA5 / Open-Meteo
    try:
        download_open_meteo(selected)
    except Exception as exc:
        ERRORS.append({
            "source": "Open-Meteo",
            "error": str(exc)
        })
        print(f"ERROR Open-Meteo: {exc}")

    # F. NOAA
    try:
        stations_path, inventory_path = download_noaa_metadata()

        candidates = select_chicago_stations(
            stations_path,
            inventory_path
        )

        download_chicago_noaa(candidates)

    except Exception as exc:
        ERRORS.append({
            "source": "NOAA",
            "error": str(exc)
        })
        print(f"ERROR NOAA: {exc}")

    # G. Registre d'errors
    if ERRORS:
        pd.DataFrame(ERRORS).to_csv(
            PROCESSED / "download_errors.csv",
            index=False
        )

    # H. Resum final
    print("\n" + "=" * 70)
    print("DESCÀRREGA FINALITZADA")
    print("=" * 70)

    print("\nCarpetes generades:")
    print(f"World Bank: {WB_DIR}")
    print(f"Open-Meteo: {METEO_DIR}")
    print(f"NOAA: {NOAA_DIR}")
    print(f"Processades: {PROCESSED}")

    print("\nFitxers processats:")

    for path in sorted(PROCESSED.glob("*")):
        if path.is_file():
            print(
                f"  {path.name:48s} "
                f"{path.stat().st_size / 1024:10.1f} KB"
            )

    if ERRORS:
        print(
            f"\nATENCIÓ: s'han produït {len(ERRORS)} errors. "
            "Consulta download_errors.csv."
        )
    else:
        print("\nTotes les descàrregues han acabat sense errors.")

    print("\nNo s'han modificat els CSV epidemiològics originals.")


if __name__ == "__main__":
    main()
