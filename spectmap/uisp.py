"""UISP (UNMS) data access: live API client, file snapshot source, and the
logic that turns raw device records into AccessPoint models."""

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests

from .geometry import bearing_deg, circular_mean_bearing
from .models import AccessPoint

log = logging.getLogger(__name__)

AP_MODES = {"ap-ptmp", "ap-ptp", "ap"}
STATION_MODES = {"sta-ptmp", "sta-ptp", "sta"}
INFRA_TYPES = {"airMax", "airFiber", "wave"}


class UispClient:
    """Thin client for the UISP v2.1 API with simple time-based caching."""

    def __init__(self, base_url: str, api_key: str, verify_ssl: bool = True,
                 cache_ttl: int = 300):
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/api"):
            # Accept both https://uisp.example.com and .../nms/api forms
            self.base_url = f"{self.base_url}/nms/api"
        self.session = requests.Session()
        self.session.headers.update({"x-auth-token": api_key})
        self.session.verify = verify_ssl
        self.cache_ttl = cache_ttl
        self._cache: Dict[str, tuple] = {}

    def _get(self, path: str):
        now = time.monotonic()
        if path in self._cache:
            expires, data = self._cache[path]
            if now < expires:
                return data
        response = self.session.get(f"{self.base_url}{path}", timeout=30)
        response.raise_for_status()
        data = response.json()
        self._cache[path] = (now + self.cache_ttl, data)
        return data

    def get_devices(self) -> List[Dict]:
        return self._get("/v2.1/devices")

    def clear_cache(self):
        self._cache.clear()


class FileSource:
    """Reads a devices.json snapshot (the raw /v2.1/devices response)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def get_devices(self) -> List[Dict]:
        with open(self.path) as f:
            return json.load(f)


def _wireless_mode(device: Dict) -> str:
    return ((device.get("overview") or {}).get("wirelessMode") or "").lower()


def _is_infrastructure_ap(device: Dict) -> bool:
    ident = device.get("identification") or {}
    if ident.get("type") not in INFRA_TYPES:
        return False
    mode = _wireless_mode(device)
    return mode in {"ap-ptmp", "ap-ptp"}


def _note_overrides(device: Dict) -> Dict:
    """Parse the UISP device note as JSON for per-device overrides.

    Supported keys: azimuth, downtilt, height, beamwidth. Example note:
    {"azimuth": 270, "downtilt": 3, "height": 20}
    """
    note = (device.get("meta") or {}).get("note")
    if not note:
        return {}
    try:
        data = json.loads(note)
        return data if isinstance(data, dict) else {}
    except (ValueError, TypeError):
        return {}


def _height_agl(location: Dict, defaults: Dict) -> float:
    """Best-effort height above ground.

    UISP's location.altitude is inconsistent: sometimes meters AGL (small
    numbers), sometimes meters MSL (compare against location.elevation).
    """
    default = float(defaults.get("antenna_height_m", 10.0))
    lo = float(defaults.get("min_height_m", 2.0))
    hi = float(defaults.get("max_height_m", 120.0))

    altitude = location.get("altitude")
    elevation = location.get("elevation")
    if altitude is None:
        return default
    agl = float(altitude)
    if elevation is not None and altitude > 150:
        agl = float(altitude) - float(elevation)
    if not (lo <= agl <= hi):
        return default
    return agl


def _stations_by_ap(devices: List[Dict]) -> Dict[str, list]:
    """Map AP device id -> list of (lat, lon, signal_dbm) of its stations.

    Prefers the station's attributes.apDevice.id link; falls back to SSID
    matching for firmware that doesn't report apDevice. signal_dbm is the
    CPE's received signal (None when unreported).
    """
    ssid_to_ap_id = {}
    for device in devices:
        if _is_infrastructure_ap(device):
            ssid = (device.get("attributes") or {}).get("ssid")
            if ssid:
                ssid_to_ap_id[ssid] = device["identification"]["id"]

    by_ap: Dict[str, list] = {}
    for device in devices:
        if _wireless_mode(device) not in STATION_MODES:
            continue
        attrs = device.get("attributes") or {}
        ap_id = (attrs.get("apDevice") or {}).get("id") or ssid_to_ap_id.get(attrs.get("ssid"))
        if not ap_id:
            continue
        location = device.get("location") or {}
        lat, lon = location.get("latitude"), location.get("longitude")
        if lat is not None and lon is not None:
            signal = (device.get("overview") or {}).get("signal")
            by_ap.setdefault(ap_id, []).append((lat, lon, signal))
    return by_ap


def _resolve_azimuth(device: Dict, station_coords: list) -> tuple:
    """Azimuth resolution order: note override > compass heading > estimate
    from station bearings > 0 (default). Returns (azimuth, source)."""
    overrides = _note_overrides(device)
    if isinstance(overrides.get("azimuth"), (int, float)):
        return float(overrides["azimuth"]) % 360.0, "note"

    heading = (device.get("location") or {}).get("heading")
    if heading is not None:
        return float(heading) % 360.0, "compass"

    location = device.get("location") or {}
    lat, lon = location.get("latitude"), location.get("longitude")
    if station_coords and lat is not None:
        bearings = [
            bearing_deg(lat, lon, s_lat, s_lon)
            for s_lat, s_lon in station_coords
            if (s_lat, s_lon) != (lat, lon)
        ]
        if bearings:
            return circular_mean_bearing(bearings), "stations"

    return 0.0, "default"


def extract_access_points(devices: List[Dict], defaults: Optional[Dict] = None) -> List[AccessPoint]:
    """Convert raw UISP device records into AccessPoint models.

    Includes every active-infrastructure AP radio: airMax (AC/M), airFiber
    (LTU and AF60), and Wave — both PtMP sectors and PtP masters.
    """
    defaults = defaults or {}
    stations_by_ap = _stations_by_ap(devices)
    access_points = []

    for device in devices:
        if not _is_infrastructure_ap(device):
            continue
        ident = device.get("identification") or {}
        location = device.get("location") or {}
        overview = device.get("overview") or {}
        attrs = device.get("attributes") or {}

        lat, lon = location.get("latitude"), location.get("longitude")
        if lat is None or lon is None:
            log.warning("Skipping %s: no GPS coordinates", ident.get("name"))
            continue

        stations = stations_by_ap.get(ident.get("id"), [])
        coords = [(s_lat, s_lon) for s_lat, s_lon, _ in stations]
        signals = [signal for _, _, signal in stations]
        azimuth, azimuth_source = _resolve_azimuth(device, coords)
        overrides = _note_overrides(device)

        antenna = overview.get("antenna") or {}
        site = ident.get("site") or {}

        height = _height_agl(location, defaults)
        if isinstance(overrides.get("height"), (int, float)):
            height = float(overrides["height"])

        tilt_known = location.get("tilt") is not None
        downtilt = location.get("tilt") or 0.0
        if isinstance(overrides.get("downtilt"), (int, float)):
            downtilt = float(overrides["downtilt"])
            tilt_known = True

        access_points.append(AccessPoint(
            id=ident.get("id"),
            name=ident.get("name") or ident.get("hostname") or "Unnamed AP",
            model=ident.get("model") or "",
            model_name=ident.get("modelName") or ident.get("model") or "",
            device_type=ident.get("type") or "",
            site_id=site.get("id"),
            site_name=site.get("name"),
            latitude=lat,
            longitude=lon,
            azimuth=azimuth,
            azimuth_source=azimuth_source,
            downtilt=abs(float(downtilt)),
            tilt_known=tilt_known,
            frequency=overview.get("frequency"),
            channel_width=overview.get("channelWidth"),
            height_agl=height,
            wireless_mode=_wireless_mode(device),
            ssid=attrs.get("ssid"),
            tx_power=overview.get("transmitPower"),
            antenna_name=antenna.get("name"),
            antenna_gain=antenna.get("gain"),
            stations_count=overview.get("stationsCount") or 0,
            status=overview.get("status") or "unknown",
            station_coords=coords,
            station_signals=signals,
            beamwidth_h=float(overrides["beamwidth"]) if isinstance(overrides.get("beamwidth"), (int, float)) else None,
        ))

    return access_points
