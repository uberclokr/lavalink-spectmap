"""Point serviceability: single-ray Fresnel-cleared LOS from every candidate AP.

Built to back a public "check your address" page (the `/api/serviceable`
endpoint). Deliberately does NOT reuse the viewshed rasters:
those are display overlays, morphologically closed (dilated) to look smooth —
an optimistic bias that must never back a promise to a customer. Here each
candidate AP gets one exact terrain ray to the query point, evaluated with
0.6-first-Fresnel-zone clearance like the PtP path profiles.

Verdicts:
  clear        >= 0.6 x F1 clear along the whole path
  marginal     bare line-of-sight, but inside 0.6 x F1
  obstructed   terrain (incl. earth bulge) rises above the sightline
  out_of_range no candidate AP covers the point (distance, sector, or beam)
  unknown      the DEM cannot answer (query point outside coverage)

"unknown" is deliberately distinct from any denial: "our data doesn't reach
there" must never render as "we can't serve you" (R11).
"""

import hashlib
import json
import math
import threading
import time
from collections import OrderedDict

import numpy as np

EARTH_RADIUS_M = 6371008.8
EFFECTIVE_EARTH_K = 4.0 / 3.0

# Verdict severity order: lower is better. Aggregation returns the best AP.
_VERDICT_RANK = {"clear": 0, "marginal": 1, "obstructed": 2, "out_of_range": 3}


def service_category(ap) -> str:
    """Which advertised service family an AP delivers: 60 GHz gear is Wave,
    everything else (airMax/LTU 5 GHz) is Baseline-class."""
    if ap.device_type == "wave" or ap.band == "60":
        return "wave"
    return "baseline"

# Allow candidates modestly beyond the drawn sector length: range_m is already
# evidence-based (farthest subscriber +15%) or a model default, and a prospect
# a bit past the farthest current customer is exactly who is asking.
RANGE_HEADROOM = 1.25

# Horizontal sidelobe pad, matching the viewshed's +-5 degrees.
SECTOR_PAD_DEG = 5.0

FRESNEL_CLEAR_RATIO = 0.6
DEFAULT_FREQ_MHZ = 5700.0

# Wave (60 GHz) is judged strictly: no range headroom beyond the AP's actual
# reach, full first-Fresnel clearance required, and an absolute bare-earth
# clearance floor as an interim canopy guard — the DTM cannot see trees, and
# 60 GHz does not forgive them. No "marginal" tier for Wave.
WAVE_FRESNEL_RATIO = 1.0
WAVE_MIN_CLEARANCE_M = 5.0


def config_hash(aps, dem_name: str) -> str:
    """Stable hash of everything a verdict depends on (R10, R15): the DEM
    identity plus each AP's geometry parameters. Lets clients reproduce or
    explain a past verdict and keys the cache."""
    key = json.dumps(
        [dem_name] + sorted(
            [ap.id, round(ap.latitude, 6), round(ap.longitude, 6),
             round(ap.azimuth, 1), round(ap.height_agl, 1), round(ap.downtilt, 1),
             ap.horizontal_beamwidth, ap.vertical_beamwidth,
             round(ap.range_m), ap.frequency or 0]
            for ap in aps
        ),
        sort_keys=True,
    )
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def snap_coord(value: float, decimals: int = 4) -> float:
    """Quantize a coordinate to ~10 m so probing can't extract sub-parcel
    resolution and nearby queries share cache entries (R9)."""
    return round(value, decimals)


def _ray_clearance(terrain, ap, lat: float, lon: float, rx_height_m: float,
                   distance_m: float) -> dict | None:
    """March one terrain ray AP -> point and measure worst-case clearance.

    Returns None when the DEM cannot answer (either endpoint unsampleable).
    Otherwise a dict with min clearance (meters above terrain+bulge), the
    worst first-Fresnel ratio, and the angular margin over the horizon.
    """
    from .geometry import bearing_deg  # local import mirrors models.py style

    tx_ground = terrain.elevation(ap.latitude, ap.longitude)
    rx_ground = terrain.elevation(lat, lon)
    if tx_ground is None or rx_ground is None:
        return None
    tx_elev = tx_ground + ap.height_agl
    rx_elev = rx_ground + rx_height_m

    # Vertical beam gate, same convention as the viewshed: target angle at the
    # AP must fall inside the (padded) vertical beam around the downtilt.
    curv_total = distance_m ** 2 / (2 * EFFECTIVE_EARTH_K * EARTH_RADIUS_M)
    target_tan = (rx_elev - curv_total - tx_elev) / max(distance_m, 1.0)
    v_half = ap.vertical_beamwidth / 2.0 + 2.0
    in_beam = (math.tan(math.radians(-ap.downtilt - v_half)) <= target_tan
               <= math.tan(math.radians(-ap.downtilt + v_half)))

    step_m = terrain.res_m / 2.0
    samples = max(int(distance_m / step_m), 16)
    t = np.linspace(0.0, 1.0, samples)
    lats = ap.latitude + (lat - ap.latitude) * t
    lons = ap.longitude + (lon - ap.longitude) * t
    ground = terrain._sample(lats, lons)

    d1 = t * distance_m
    d2 = distance_m - d1
    bulge = d1 * d2 / (2 * EFFECTIVE_EARTH_K * EARTH_RADIUS_M)
    line = tx_elev + (rx_elev - tx_elev) * t

    # Interior samples only: within one DEM cell of either mast, the "terrain"
    # is the structure itself.
    interior = (d1 > terrain.res_m) & (d2 > terrain.res_m) & ~np.isnan(ground)
    if not interior.any():
        # Point is essentially at the tower's feet; nothing can obstruct.
        return {
            "clearance_m": rx_height_m, "mid_clearance_m": rx_height_m,
            "fresnel_ratio": 1.0,
            "clearance_deg": 90.0, "in_beam": in_beam,
            "bearing_deg": bearing_deg(ap.latitude, ap.longitude, lat, lon),
        }

    clearance = (line - ground - bulge)[interior]

    # Mid-path clearance: min over the middle of the hop only (both ends
    # > 20% of the path away). Near the masts the sightline is at antenna
    # height by construction; the canopy guard should not trip there.
    mid = interior & (d1 > 0.2 * distance_m) & (d2 > 0.2 * distance_m)
    if mid.any():
        mid_clearance = float(np.min((line - ground - bulge)[mid]))
    else:
        mid_clearance = float(np.min(clearance))

    freq_mhz = ap.frequency or DEFAULT_FREQ_MHZ
    d1_km, d2_km = d1[interior] / 1000.0, d2[interior] / 1000.0
    total_km = max(distance_m / 1000.0, 1e-6)
    fresnel = 17.32 * np.sqrt(d1_km * d2_km / total_km / (freq_mhz / 1000.0))
    ratio = float(np.min(clearance / np.maximum(fresnel, 1e-3)))

    # Angular margin: receiver angle above the highest terrain horizon.
    terrain_tan = ((ground - bulge - tx_elev) / np.maximum(d1, 1.0))[interior]
    clearance_deg = math.degrees(math.atan(target_tan)
                                 - math.atan(float(np.max(terrain_tan))))

    return {
        "clearance_m": float(np.min(clearance)),
        "mid_clearance_m": round(mid_clearance, 1),
        "fresnel_ratio": round(ratio, 3),
        "clearance_deg": round(clearance_deg, 2),
        "in_beam": in_beam,
        "bearing_deg": bearing_deg(ap.latitude, ap.longitude, lat, lon),
    }


def evaluate_point(terrain, aps, lat: float, lon: float, rx_height_m: float,
                   max_range_m: float = 15000.0) -> dict:
    """Evaluate one ground point against every candidate AP (R1-R5).

    Returns the aggregate verdict plus a per-AP breakdown. The caller decides
    how much of the breakdown to expose (R8) — this function is trusted-side.
    """
    from .geometry import angle_diff, bearing_deg, haversine_m

    started = time.monotonic()

    if terrain is None or not terrain.contains(lat, lon):
        return {"verdict": "unknown",
                "reason": "no_dem" if terrain is None else "outside_dem",
                "aps": [], "computed_ms": 0}

    results = []
    for ap in aps:
        # PtP backhauls serve exactly one endpoint — they must never vouch
        # for customer coverage (their long thin beams would otherwise paint
        # phantom service corridors along every site-to-site link).
        if ap.wireless_mode == "ap-ptp":
            continue
        # R19: an AP whose azimuth is a blind default points nowhere we can
        # trust — exclude it from public answers rather than guess north.
        if ap.azimuth_source == "default" and ap.horizontal_beamwidth < 360:
            continue

        cat = service_category(ap)
        headroom = 1.0 if cat == "wave" else RANGE_HEADROOM
        dist = haversine_m(ap.latitude, ap.longitude, lat, lon)
        reach = min(ap.range_m * headroom, max_range_m)
        if dist > reach:
            continue

        if ap.horizontal_beamwidth < 360:
            brg = bearing_deg(ap.latitude, ap.longitude, lat, lon)
            if angle_diff(brg, ap.azimuth) > ap.horizontal_beamwidth / 2 + SECTOR_PAD_DEG:
                continue

        ray = _ray_clearance(terrain, ap, lat, lon, rx_height_m, dist)
        if ray is None:
            continue  # AP outside DEM — cannot vouch either way
        if not ray.pop("in_beam"):
            continue  # vertically outside the antenna's beam

        if cat == "wave":
            verdict = ("clear" if ray["fresnel_ratio"] >= WAVE_FRESNEL_RATIO
                       and ray["mid_clearance_m"] >= WAVE_MIN_CLEARANCE_M
                       else "obstructed")
        elif ray["fresnel_ratio"] >= FRESNEL_CLEAR_RATIO:
            verdict = "clear"
        elif ray["clearance_m"] > 0:
            verdict = "marginal"
        else:
            verdict = "obstructed"
        results.append({"ap_id": ap.id, "name": ap.name,
                        "site_name": ap.site_name, "distance_m": round(dist),
                        "service": cat,
                        "verdict": verdict, **ray})

    computed_ms = round((time.monotonic() - started) * 1000, 1)

    # Per-service-family verdicts (public info: which advertised products can
    # reach this point — carries no infrastructure detail).
    services: dict = {}
    for r in results:
        cur = services.get(r["service"])
        if cur is None or _VERDICT_RANK[r["verdict"]] < _VERDICT_RANK[cur]:
            services[r["service"]] = r["verdict"]
    for cat in ("baseline", "wave"):
        services.setdefault(cat, "out_of_range")

    if not results:
        return {"verdict": "out_of_range", "services": services,
                "aps": [], "computed_ms": computed_ms}

    results.sort(key=lambda r: (_VERDICT_RANK[r["verdict"]], -r["fresnel_ratio"]))
    best = results[0]
    return {
        "verdict": best["verdict"],
        "services": services,
        "clearance_m": round(best["clearance_m"], 1),
        "clearance_deg": best["clearance_deg"],
        "fresnel_ratio": best["fresnel_ratio"],
        "aps": results,
        "computed_ms": computed_ms,
    }


class VerdictCache:
    """Tiny in-memory LRU keyed on (snapped coords, rx height, config hash).

    The config hash makes invalidation automatic: any AP or DEM change starts
    a fresh key space (R10)."""

    def __init__(self, max_entries: int = 50_000):
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self.max_entries = max_entries

    def get(self, key):
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return self._data[key]
        return None

    def put(self, key, value):
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)


class RateLimiter:
    """Global sliding-window ceiling (R9 backstop — the website's API enforces
    the real per-client limits; this stops a runaway even from a trusted peer)."""

    def __init__(self, max_per_minute: int = 120):
        self.max_per_minute = max_per_minute
        self._stamps: list = []
        self._lock = threading.Lock()

    def allow(self) -> bool:
        now = time.monotonic()
        with self._lock:
            cutoff = now - 60.0
            self._stamps = [s for s in self._stamps if s > cutoff]
            if len(self._stamps) >= self.max_per_minute:
                return False
            self._stamps.append(now)
            return True
