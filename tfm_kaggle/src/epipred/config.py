"""Configuration helpers for the epidemiological prediction project."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(relative_path: str | Path) -> dict[str, Any]:
    """Load a YAML file located relative to the repository root."""
    path = (ROOT / relative_path).resolve()
    if ROOT not in path.parents and path != ROOT:
        raise ValueError(f"La ruta de configuración debe estar dentro del repositorio: {relative_path}")
    if not path.exists():
        raise FileNotFoundError(f"No existe el fichero de configuración: {path}")
    with path.open("r", encoding="utf-8") as handle:
        result = yaml.safe_load(handle) or {}
    if not isinstance(result, dict):
        raise TypeError(f"La raíz de {path.name} debe ser un mapping YAML.")
    return result


def ensure_dirs() -> None:
    """Create the project directories used by the pipeline."""
    directories = (
        "data/raw/who", "data/raw/worldbank", "data/raw/climate",
        "data/raw/metadata", "data/interim", "data/processed",
        "results/metrics", "results/figures", "results/figures/tikz",
        "models",
    )
    for relative in directories:
        (ROOT / relative).mkdir(parents=True, exist_ok=True)
