"""Paths and shared constants for the data pipeline."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
DATA_ROOT = Path(os.getenv("DATA_ROOT", REPO_ROOT / "data"))

CLUSTERING_DIR = PACKAGE_DIR / "clustering"
CLUSTERS = (1, 5, 25)

TIMEZONE = "Europe/Berlin"
ENTSOE_AREA = "DE_LU"

# Weather variable names follow Eiser et al. (wind in m/s, irradiance in W/m2).
WIND_FIELDS = ("u10", "v10")

WEATHER_DIR = DATA_ROOT / "weather"
MARKET_DIR = DATA_ROOT / "market"


def icon_dir(n_clusters: int) -> Path:
    return WEATHER_DIR / "icon_d2" / f"c{n_clusters}"


def mosmix_dir(n_clusters: int) -> Path:
    return WEATHER_DIR / "mosmix_s" / f"c{n_clusters}"


def ecmwf_dir(n_clusters: int) -> Path:
    return WEATHER_DIR / "ecmwf_ifs" / f"c{n_clusters}"


def env_value(name: str) -> str | None:
    """Read a setting from the environment or the repository ``.env``."""
    value = os.getenv(name)
    if value:
        return value
    env_file = REPO_ROOT / ".env"
    if not env_file.is_file():
        return None
    for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, raw = text.split("=", 1)
        if key.strip() == name:
            return raw.strip().strip('"').strip("'") or None
    return None
