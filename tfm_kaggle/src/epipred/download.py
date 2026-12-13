"""Download source data and store a minimal provenance manifest."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import ROOT, ensure_dirs, load_yaml

USER_AGENT = "epipred-tfm/1.0 (reproducible academic research)"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(name: str, path: Path, url: str, extra: dict[str, Any] | None = None) -> None:
    manifest_path = ROOT / "data/raw/metadata/source_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest[name] = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "url": url,
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        **(extra or {}),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def _download_csv(url: str, output: Path, *, timeout: int = 120) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "text/csv,application/octet-stream,*/*"},
        timeout=timeout,
    )
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "").lower()
    if "text/html" in content_type:
        raise ValueError(f"El servidor ha retornat HTML en lloc d'un CSV: {url}")
    if not response.content:
        raise ValueError(f"La descàrrega és buida: {url}")
    output.write_bytes(response.content)
    try:
        pd.read_csv(output, nrows=5)
    except Exception as exc:
        output.unlink(missing_ok=True)
        raise ValueError(f"El fitxer descarregat no és un CSV llegible: {url}") from exc
    return output


def download_who() -> Path:
    """Download the weekly WHO COVID-19 country time series."""
    ensure_dirs()
    cfg = load_yaml("configs/sources.yaml")["who"]
    url = cfg["csv_url"]
    output = ROOT / cfg.get("output", "data/raw/who/who_covid19.csv")
    path = _download_csv(url, output, timeout=int(cfg.get("timeout_seconds", 180)))
    preview = pd.read_csv(path, nrows=10)
    _write_manifest(
        "who_covid19",
        path,
        url,
        {
            "columns": preview.columns.tolist(),
            "frequency_expected": cfg.get("frequency", "weekly"),
            "source_page": cfg.get("source_page"),
        },
    )
    return path


def _world_bank_request(session: requests.Session, url: str, params: dict[str, str]) -> list[dict[str, Any]]:
    """Read every API page, respecting pagination metadata."""
    rows: list[dict[str, Any]] = []
    page = 1
    while True:
        query = {**params, "page": str(page)}
        response = session.get(url, params=query, timeout=90)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or len(payload) < 2:
            raise ValueError(f"Respuesta inesperada de World Bank: {response.url}")
        metadata, page_rows = payload[0], payload[1]
        if page_rows:
            rows.extend(page_rows)
        pages = int(metadata.get("pages", 1)) if isinstance(metadata, dict) else 1
        if page >= pages:
            break
        page += 1
    return rows


def download_world_bank() -> list[Path]:
    """Download the configured World Development Indicators for all countries."""
    ensure_dirs()
    cfg = load_yaml("configs/sources.yaml")["world_bank"]
    outdir = ROOT / "data/raw/worldbank"
    outdir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

    for indicator, short_name in cfg["indicators"].items():
        url = cfg["api_url"].format(indicator=indicator)
        params = {
            "format": "json",
            "per_page": str(cfg.get("per_page", 20000)),
            "date": f'{cfg["start_year"]}:{cfg["end_year"]}',
        }
        items = _world_bank_request(session, url, params)
        rows: list[dict[str, Any]] = []
        for item in items:
            iso3 = item.get("countryiso3code")
            value = item.get("value")
            if not iso3 or value is None:
                continue  # Exclude aggregate regions and null indicator values.
            rows.append({
                "iso3": str(iso3).upper(),
                "country": item.get("country", {}).get("value"),
                "year": int(item["date"]),
                short_name: float(value),
            })
        if not rows:
            raise ValueError(f"World Bank no ha retornat valors per a l'indicador {indicator}.")
        frame = pd.DataFrame(rows).drop_duplicates(["iso3", "year"], keep="last")
        path = outdir / f"{short_name}.csv"
        frame.sort_values(["iso3", "year"]).to_csv(path, index=False)
        _write_manifest(f"worldbank_{short_name}", path, url, {"indicator_code": indicator})
        outputs.append(path)
    return outputs
