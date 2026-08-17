"""Filing-grade coverage footprints (SPECTMAP-REQS R14).

The display viewsheds (`terrain.viewshed_png`) are optimistic by design:
sidelobe-padded, morphologically closed rasters meant to look smooth on a map.
These footprints are the opposite: every grid cell is judged with the exact
serviceability criteria from `evaluate_point` — 0.6-first-Fresnel clearance
for baseline 5 GHz, full-Fresnel plus the 5 m bare-earth canopy guard for
Wave, vertical-beam and sector gates, PtP masters and blind-azimuth sectors
excluded — so a cell is claimed only where the point lookup would answer
"clear". The result backs regulatory availability filings (FCC BDC), where an
over-claimed cell is a challengeable assertion.

Rays march outward like the viewshed, but instead of horizon tracking each
ray evaluates *all* of its target cells at once: an (obstacle x target)
matrix of clearances against the per-target sightline, earth bulge, and
Fresnel radius. One 3x3 morphological closing fills the single-cell gaps
between adjacent rays (an angular-sampling artifact, not a coverage claim —
gaps filled are surrounded by claimed cells on all sides).

Everything is cached on disk keyed by the same config hash that keys
serviceability verdicts, so a footprint is exactly reproducible from its
`config_hash` and regenerates automatically when the network or DEM changes.
"""

import hashlib
import json
import logging
import math
import time
from pathlib import Path

import numpy as np

from .serviceability import (EARTH_RADIUS_M, EFFECTIVE_EARTH_K,
                             DEFAULT_FREQ_MHZ, FRESNEL_CLEAR_RATIO,
                             RANGE_HEADROOM, SECTOR_PAD_DEG,
                             WAVE_FRESNEL_RATIO, WAVE_MIN_CLEARANCE_M,
                             config_hash, service_category)
from .terrain import _binary_close

log = logging.getLogger(__name__)

TIERS = ("baseline", "wave")


def tier_candidates(aps, tier: str) -> list:
    """The APs allowed to vouch for coverage in a tier — same exclusions as
    `evaluate_point`: no PtP masters, no sectors pointing at a guessed
    default azimuth."""
    out = []
    for ap in aps:
        if ap.wireless_mode == "ap-ptp":
            continue
        if ap.azimuth_source == "default" and ap.horizontal_beamwidth < 360:
            continue
        if service_category(ap) == tier:
            out.append(ap)
    return out


def _ray_clear_targets(distances, ground, tx_elev, rx_height_m, res_m,
                       freq_mhz, tier, downtilt, vertical_beamwidth):
    """Verdicts for every target cell along one ray, vectorized.

    Row i = potential obstacle sample, column j = target cell. A target is
    clear when the sightline tower->target clears terrain + earth bulge by
    the tier's Fresnel criterion at every interior obstacle before it.
    """
    n = len(distances)
    valid = ~np.isnan(ground)
    if not valid.any():
        return np.zeros(n, dtype=bool)
    g = np.where(valid, ground, -1e9).astype(np.float32)

    d = distances.astype(np.float32)
    di = d[:, None]
    dj = d[None, :]
    dd = dj - di

    rx_elev = g + rx_height_m
    curv = d ** 2 / (2 * EFFECTIVE_EARTH_K * EARTH_RADIUS_M)

    # Sightline elevation at obstacle i for target j, plus bulge under it.
    frac = di / dj
    line = tx_elev + (rx_elev[None, :] - tx_elev) * frac
    bulge = di * dd / (2 * EFFECTIVE_EARTH_K * EARTH_RADIUS_M)
    clearance = line - g[:, None] - bulge

    interior = (di > res_m) & (dd > res_m) & valid[:, None]

    # First Fresnel radius; km/GHz form reduces to sqrt(di*dd/dj/1000/f_GHz).
    with np.errstate(divide="ignore", invalid="ignore"):
        fresnel = 17.32 * np.sqrt(
            np.clip(di * dd, 0, None) / dj / 1000.0 / (freq_mhz / 1000.0))
    ratio = np.where(interior, clearance / np.maximum(fresnel, 1e-3), np.inf)
    worst_ratio = ratio.min(axis=0)  # +inf when no interior samples: at the
    # tower's feet nothing can obstruct, matching evaluate_point.

    # Vertical beam gate, identical convention to the point query.
    target_tan = (rx_elev - curv - tx_elev) / np.maximum(d, 1.0)
    v_half = vertical_beamwidth / 2.0 + 2.0
    in_beam = ((target_tan >= math.tan(math.radians(-downtilt - v_half)))
               & (target_tan <= math.tan(math.radians(-downtilt + v_half))))

    if tier == "wave":
        mid = interior & (di > 0.2 * dj) & (di < 0.8 * dj)
        mid_clear = np.where(mid, clearance, np.inf).min(axis=0)
        no_mid = ~mid.any(axis=0)
        # Fall back to the interior minimum where the mid-window is empty,
        # exactly like _ray_clearance does for short hops.
        interior_min = np.where(interior, clearance, np.inf).min(axis=0)
        mid_clear = np.where(no_mid, interior_min, mid_clear)
        clear = ((worst_ratio >= WAVE_FRESNEL_RATIO)
                 & (mid_clear >= WAVE_MIN_CLEARANCE_M))
    else:
        clear = worst_ratio >= FRESNEL_CLEAR_RATIO

    return clear & in_beam & valid


def coverage_grid(terrain, aps, tier: str, max_range_m: float = 15000.0):
    """Boolean coverage raster for a tier over the candidate APs' reach.

    Returns (grid, west, north, res_deg) with grid[0, 0] at the northwest
    corner, or None when no candidate AP sits inside the DEM.
    """
    candidates = [ap for ap in tier_candidates(aps, tier)
                  if terrain.contains(ap.latitude, ap.longitude)]
    if not candidates:
        return None

    headroom = 1.0 if tier == "wave" else RANGE_HEADROOM
    deg_per_m_lat = 180.0 / (math.pi * EARTH_RADIUS_M)

    # Global grid over every candidate's reach, clipped to the DEM.
    px = terrain.res_deg
    south, north = terrain.bounds.top, terrain.bounds.bottom  # start inverted
    west, east = terrain.bounds.right, terrain.bounds.left
    reaches = {}
    for ap in candidates:
        reach = min(ap.range_m * headroom, max_range_m)
        reaches[ap.id] = reach
        cos_lat = max(math.cos(math.radians(ap.latitude)), 1e-6)
        lat_span = reach * deg_per_m_lat + 2 * px
        lon_span = reach * deg_per_m_lat / cos_lat + 2 * px
        south = min(south, ap.latitude - lat_span)
        north = max(north, ap.latitude + lat_span)
        west = min(west, ap.longitude - lon_span)
        east = max(east, ap.longitude + lon_span)
    south, north = max(south, terrain.bounds.bottom), min(north, terrain.bounds.top)
    west, east = max(west, terrain.bounds.left), min(east, terrain.bounds.right)
    height = int((north - south) / px)
    width = int((east - west) / px)
    if height <= 0 or width <= 0:
        return None
    if height * width > 40_000_000:
        raise ValueError(f"coverage grid too large: {height}x{width}")
    grid = np.zeros((height, width), dtype=bool)

    for ap in candidates:
        started = time.monotonic()
        ground0 = terrain.elevation(ap.latitude, ap.longitude)
        if ground0 is None:
            continue
        tx_elev = ground0 + ap.height_agl
        reach = reaches[ap.id]
        freq = ap.frequency or DEFAULT_FREQ_MHZ

        step_m = terrain.res_m / 2.0
        distances = np.arange(step_m, reach + step_m, step_m)
        beam = ap.horizontal_beamwidth
        if beam >= 360:
            span, start = 360.0, 0.0
        else:
            span = beam + 2 * SECTOR_PAD_DEG
            start = ap.azimuth - span / 2.0
        arc_step_deg = math.degrees(terrain.res_m / reach) * 0.8
        n_rays = max(int(span / arc_step_deg), 8)
        bearings = start + np.arange(n_rays + 1) * (span / n_rays)

        cos_lat = max(math.cos(math.radians(ap.latitude)), 1e-6)
        deg_lat = deg_per_m_lat
        deg_lon = deg_per_m_lat / cos_lat

        for bearing in bearings:
            theta = math.radians(bearing)
            lats = ap.latitude + distances * math.cos(theta) * deg_lat
            lons = ap.longitude + distances * math.sin(theta) * deg_lon
            ground = terrain._sample(lats, lons)
            clear = _ray_clear_targets(
                distances, ground, tx_elev, terrain.receiver_height_m,
                terrain.res_m, freq, tier, ap.downtilt, ap.vertical_beamwidth)
            if not clear.any():
                continue
            rows = ((north - lats[clear]) / px).astype(np.int64)
            cols = ((lons[clear] - west) / px).astype(np.int64)
            keep = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
            grid[rows[keep], cols[keep]] = True
        log.info("coverage: %s (%s) evaluated in %.1fs",
                 ap.name, tier, time.monotonic() - started)

    return _binary_close(grid), west, north, px


def _polygonize(grid, west, north, px, simplify_m: float) -> tuple:
    """Raster -> MultiPolygon coordinates (GeoJSON convention, lon/lat)."""
    import rasterio
    from rasterio.features import shapes as raster_shapes
    from rasterio.transform import from_origin

    transform = from_origin(west, north, px, px)
    polys = []
    for geom, value in raster_shapes(grid.astype(np.uint8),
                                     mask=grid, transform=transform):
        if value:
            polys.append(geom["coordinates"])

    simplified = False
    if simplify_m > 0:
        try:
            from shapely.geometry import MultiPolygon, Polygon
            tol = simplify_m / 111320.0
            out = []
            for rings in polys:
                shp = Polygon(rings[0], rings[1:]).simplify(
                    tol, preserve_topology=True)
                geoms = shp.geoms if shp.geom_type == "MultiPolygon" else [shp]
                for g in geoms:
                    if not g.is_empty:
                        out.append([list(g.exterior.coords)]
                                   + [list(r.coords) for r in g.interiors])
            polys, simplified = out, True
        except ImportError:
            log.warning("shapely not installed; returning unsimplified polygons")

    # Lists, not tuples: geometry must be identical before and after a JSON
    # cache roundtrip.
    rounded = [[[[round(x, 6), round(y, 6)] for x, y in ring]
                for ring in rings] for rings in polys]
    return rounded, simplified


def coverage_geojson(terrain, aps, tier: str, simplify_m: float = 0.0,
                     max_range_m: float = 15000.0, refresh: bool = False) -> dict:
    """FeatureCollection with one MultiPolygon feature for a tier's clear
    footprint, disk-cached by the serviceability config hash."""
    if tier not in TIERS:
        raise ValueError(f"unknown tier: {tier}")

    candidates = tier_candidates(aps, tier)
    cfg_hash = config_hash(candidates, terrain.dem_name)
    key_src = json.dumps([cfg_hash, tier, "clear", terrain.receiver_height_m,
                          max_range_m, simplify_m])
    key = hashlib.sha1(key_src.encode()).hexdigest()[:16]
    cache_path = Path(terrain.cache_dir) / f"coverage_{tier}_{key}.geojson"
    if cache_path.exists() and not refresh:
        try:
            body = json.loads(cache_path.read_text())
            body["features"][0]["properties"]["cached"] = True
            return body
        except (ValueError, OSError, KeyError, IndexError):
            pass

    started = time.monotonic()
    result = coverage_grid(terrain, aps, tier, max_range_m=max_range_m)
    if result is None:
        polys, simplified = [], False
        cell_count = 0
        mean_lat = 0.0
    else:
        grid, west, north, px = result
        cell_count = int(grid.sum())
        mean_lat = north - grid.shape[0] * px / 2.0
        polys, simplified = _polygonize(grid, west, north, px, simplify_m)

    cell_area_km2 = (terrain.res_deg * 110540.0) * \
        (terrain.res_deg * 111320.0 * max(math.cos(math.radians(mean_lat)), 1e-6)) / 1e6

    body = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {"type": "MultiPolygon", "coordinates": polys},
            "properties": {
                "tier": tier,
                "grade": "clear",
                "rx_height_m": terrain.receiver_height_m,
                "dem": terrain.dem_name,
                "res_m": round(terrain.res_m, 1),
                "config_hash": cfg_hash,
                "ap_count": len(candidates),
                "area_km2": round(cell_count * cell_area_km2, 3),
                "simplify_m": simplify_m if simplified else 0,
                "computed_s": round(time.monotonic() - started, 1),
                "cached": False,
            },
        }],
    }
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(body))
    except OSError as exc:
        log.warning("coverage cache write failed: %s", exc)
    return body
