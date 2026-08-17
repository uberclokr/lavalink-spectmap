"""Configuration loading with sane defaults and environment-variable overrides."""

import os
from pathlib import Path

import yaml

DEFAULTS = {
    "uisp": {
        "url": "",
        "api_key": "",
        "verify_ssl": True,
        "cache_ttl": 300,
    },
    "data": {
        # "uisp" pulls live from the UISP API; "file" reads a device snapshot.
        # "auto" uses UISP when credentials are present, otherwise the snapshot.
        "source": "auto",
        "snapshot_file": "data/devices.json",
        "cache_dir": "data/cache",
    },
    "map": {
        # Leave center/zoom null to auto-fit to the network.
        "center_lat": None,
        "center_lon": None,
        "zoom": None,
    },
    "terrain": {
        "enabled": "auto",  # auto | true | false
        "dem_file": "maps/merged/merged.tif",
        # Optional high-resolution DEM (e.g. 1 m lidar-derived DTM) used ONLY
        # for point-serviceability rays; sampled lazily from disk, never
        # loaded into RAM. Viewsheds/profiles keep using dem_file.
        "dem_hires_file": "",
        "receiver_height_m": 6.0,
        "max_viewshed_range_m": 15000,
    },
    "defaults": {
        "antenna_height_m": 10.0,
        "min_height_m": 2.0,
        "max_height_m": 120.0,
    },
    "server": {
        "host": "127.0.0.1",
        "port": 8000,
        "debug": False,
        # Shared-secret token for /api/serviceable (X-Api-Token header).
        # Unset -> the endpoint only answers loopback callers (dev mode).
        "api_token": "",
    },
    "serviceability": {
        "max_rpm": 120,        # global ceiling; the website API rate-limits per client
        "snap_decimals": 4,    # ~10 m coordinate quantization
        "max_range_m": 15000,
        # Optional lookup log (JSONL, written by the website API) rendered as
        # the demand heat layer in the UI via /api/lookup-heat.
        "lookup_log": "",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        elif value is not None:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None = None) -> dict:
    """Load config.yaml if present, apply defaults, then env overrides.

    Environment variables UISP_URL and UISP_API_KEY always win, so secrets
    never need to live in a file.
    """
    config = dict(DEFAULTS)
    path = Path(config_path) if config_path else Path("config/config.yaml")
    if config_path and not path.exists():
        # An explicitly requested config that is missing is an error;
        # only the default path may silently fall back to defaults.
        raise SystemExit(f"Config file not found: {path}")
    if path.exists():
        with open(path) as f:
            file_config = yaml.safe_load(f) or {}
        config = _deep_merge(config, file_config)

    if os.environ.get("UISP_URL"):
        config["uisp"]["url"] = os.environ["UISP_URL"]
    if os.environ.get("UISP_API_KEY"):
        config["uisp"]["api_key"] = os.environ["UISP_API_KEY"]
    if os.environ.get("SPECTMAP_TOKEN"):
        config["server"]["api_token"] = os.environ["SPECTMAP_TOKEN"]

    return config
