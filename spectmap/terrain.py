"""Terrain services: elevation lookup and a fast polar-ray viewshed.

The viewshed marches rays outward from the AP across the DEM, tracking the
horizon angle with a cumulative max — fully vectorized per ray, so a 15 km
sector completes in well under a second instead of the minutes the old
per-pixel implementation took.
"""

import hashlib
import io
import json
import logging
import math
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

EARTH_RADIUS_M = 6371008.8
EFFECTIVE_EARTH_K = 4.0 / 3.0  # standard atmospheric refraction factor


def _binary_close(grid: np.ndarray) -> np.ndarray:
    """3x3 morphological closing (dilate then erode) to fill the single-cell
    gaps left between adjacent rays. Pure numpy — avoids a scipy dependency."""
    shifts = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
    dilated = np.zeros_like(grid)
    for dr, dc in shifts:
        dilated |= np.roll(np.roll(grid, dr, axis=0), dc, axis=1)
    closed = np.ones_like(grid)
    for dr, dc in shifts:
        closed &= np.roll(np.roll(dilated, dr, axis=0), dc, axis=1)
    return grid | closed


class TerrainHiRes:
    """Lazy, windowed access to a high-resolution DEM (e.g. the 1 m
    lidar-derived DTM) for point-serviceability rays only. Unlike Terrain,
    nothing is loaded into RAM up front — the multi-gigabyte raster stays on
    disk and rays sample it through rasterio/GDAL's block cache. Exposes the
    same `_sample`/`elevation`/`contains`/`res_m` surface the serviceability
    ray code uses. Sampling honors the raster's own CRS (UTM for 3DEP 1 m
    tiles) by transforming query lon/lat on the fly."""

    def __init__(self, dem_path: str | Path):
        import rasterio
        from rasterio.warp import transform as warp_transform

        self._warp = warp_transform
        self.dem_name = Path(dem_path).name
        self._src = rasterio.open(dem_path)
        self._nodata = self._src.nodata
        # meters per cell: native for projected CRS, approximated for geographic
        self.res_m = (abs(self._src.transform.a)
                      if self._src.crs and self._src.crs.is_projected
                      else abs(self._src.transform.a) * 111320.0)
        b = self._src.bounds
        if self._src.crs and self._src.crs.to_epsg() != 4326:
            xs, ys = self._warp(self._src.crs, "EPSG:4326",
                                [b.left, b.right], [b.bottom, b.top])
            self._lon_min, self._lon_max = min(xs), max(xs)
            self._lat_min, self._lat_max = min(ys), max(ys)
        else:
            self._lon_min, self._lon_max = b.left, b.right
            self._lat_min, self._lat_max = b.bottom, b.top
        log.info("HiRes DEM %s: %sx%s cells, %.1fm resolution",
                 self.dem_name, self._src.width, self._src.height, self.res_m)

    def contains(self, lat: float, lon: float) -> bool:
        return (self._lon_min <= lon <= self._lon_max
                and self._lat_min <= lat <= self._lat_max)

    def _sample(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        """Chunked windowed sampling: consecutive points (serviceability rays
        are monotonic paths) are grouped and served from one block read per
        ~2 km segment — tens of reads per ray instead of one per point."""
        from rasterio.windows import Window

        if self._src.crs and self._src.crs.to_epsg() != 4326:
            xs, ys = self._warp("EPSG:4326", self._src.crs,
                                list(map(float, lons)), list(map(float, lats)))
            xs, ys = np.asarray(xs), np.asarray(ys)
        else:
            xs, ys = np.asarray(lons), np.asarray(lats)

        inv = ~self._src.transform
        cols, rows = inv * (xs, ys)
        cols = np.floor(cols).astype(np.int64)
        rows = np.floor(rows).astype(np.int64)
        out = np.full(len(lats), np.nan, dtype=np.float32)

        chunk = 2048
        for s in range(0, len(lats), chunk):
            e = min(s + chunk, len(lats))
            r0, r1 = rows[s:e].min(), rows[s:e].max()
            c0, c1 = cols[s:e].min(), cols[s:e].max()
            r0c, c0c = max(r0, 0), max(c0, 0)
            r1c = min(r1, self._src.height - 1)
            c1c = min(c1, self._src.width - 1)
            if r1c < r0c or c1c < c0c:
                continue
            block = self._src.read(
                1, window=Window(c0c, r0c, c1c - c0c + 1, r1c - r0c + 1))
            rr, cc = rows[s:e] - r0c, cols[s:e] - c0c
            ok = (rr >= 0) & (rr < block.shape[0]) & (cc >= 0) & (cc < block.shape[1])
            vals = np.full(e - s, np.nan, dtype=np.float32)
            vals[ok] = block[rr[ok], cc[ok]]
            out[s:e] = vals
        if self._nodata is not None:
            out[out == self._nodata] = np.nan
        out[out < -1000] = np.nan  # common nodata sentinels
        return out

    def elevation(self, lat: float, lon: float):
        if not self.contains(lat, lon):
            return None
        v = self._sample(np.array([lat]), np.array([lon]))[0]
        return None if np.isnan(v) else float(v)


class Terrain:
    def __init__(self, dem_path: str | Path, cache_dir: str | Path,
                 receiver_height_m: float = 6.0, max_range_m: float = 15000):
        import rasterio  # imported lazily so the app runs without a DEM

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.receiver_height_m = receiver_height_m
        self.max_range_m = max_range_m
        self.dem_name = Path(dem_path).name  # verdict provenance (serviceability)

        with rasterio.open(dem_path) as src:
            if src.crs and src.crs.is_projected:
                # Terrain math (contains/sample/viewshed) is lat/lon-based; a
                # projected DEM would make every containment check silently
                # false. Fail loudly — reproject to EPSG:4326 instead.
                raise ValueError(
                    f"{dem_path}: projected CRS {src.crs} — Terrain needs a "
                    f"geographic (lat/lon) DEM; reproject with gdalwarp or "
                    f"rasterio.warp first")
            self.elevations = src.read(1).astype(np.float32)
            self.transform = src.transform
            self.bounds = src.bounds
            self.res_deg = abs(src.transform.a)
        self.res_m = self.res_deg * 111320.0  # approx meters per cell at equator scale
        log.info("Loaded DEM %s: %s cells, %.0fm resolution",
                 dem_path, self.elevations.shape, self.res_m)

    def contains(self, lat: float, lon: float) -> bool:
        return (self.bounds.left <= lon <= self.bounds.right
                and self.bounds.bottom <= lat <= self.bounds.top)

    def _sample(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        """Nearest-neighbor elevation sampling; out-of-bounds returns NaN."""
        rows = ((self.bounds.top - lats) / self.res_deg).astype(np.int64)
        cols = ((lons - self.bounds.left) / self.res_deg).astype(np.int64)
        valid = ((rows >= 0) & (rows < self.elevations.shape[0])
                 & (cols >= 0) & (cols < self.elevations.shape[1]))
        out = np.full(lats.shape, np.nan, dtype=np.float32)
        out[valid] = self.elevations[rows[valid], cols[valid]]
        return out

    def elevation(self, lat: float, lon: float) -> Optional[float]:
        if not self.contains(lat, lon):
            return None
        value = self._sample(np.array([lat]), np.array([lon]))[0]
        return None if np.isnan(value) else float(value)

    def path_profile(self, lat1: float, lon1: float, lat2: float, lon2: float,
                     freq_mhz: float = 5700, samples: int = 200) -> Optional[dict]:
        """Terrain profile between two points with first-Fresnel-zone radii
        and effective-earth curvature bulge, for PtP link evaluation."""
        if not (self.contains(lat1, lon1) and self.contains(lat2, lon2)):
            return None
        t = np.linspace(0.0, 1.0, samples)
        lats = lat1 + (lat2 - lat1) * t
        lons = lon1 + (lon2 - lon1) * t
        elevations = self._sample(lats, lons)
        if np.isnan(elevations).all():
            return None
        elevations = np.nan_to_num(elevations, nan=float(np.nanmin(elevations)))

        # Total geodesic length via haversine
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        dphi = phi2 - phi1
        dlmb = math.radians(lon2 - lon1)
        a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
        total_m = 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))

        d1 = t * total_m
        d2 = total_m - d1
        # First Fresnel zone radius in meters: r = 17.32 * sqrt(d1*d2/(d*f))
        # with d1, d2, d in KILOMETERS and f in GHz. (Feeding meters inflates
        # the radius by sqrt(1000) ~ 31.6x — at 60 GHz the true mid-path F1
        # over 1.4 km is ~1.3 m, not ~40 m.)
        d1_km, d2_km = d1 / 1000.0, d2 / 1000.0
        total_km = max(total_m / 1000.0, 1e-6)
        with np.errstate(divide="ignore", invalid="ignore"):
            fresnel = 17.32 * np.sqrt(
                np.clip(d1_km * d2_km, 0, None) / total_km / (freq_mhz / 1000.0))
        fresnel = np.nan_to_num(fresnel)
        # Earth bulge under the straight sightline (4/3 effective radius).
        bulge = d1 * d2 / (2 * EFFECTIVE_EARTH_K * EARTH_RADIUS_M)

        return {
            "distance_m": [round(float(x), 1) for x in d1],
            "total_m": round(total_m, 1),
            "elevation_m": [round(float(x), 1) for x in elevations],
            "fresnel_m": [round(float(x), 1) for x in fresnel],
            "bulge_m": [round(float(x), 2) for x in bulge],
            "freq_mhz": freq_mhz,
        }

    def viewshed_png(self, ap) -> Optional[tuple]:
        """Compute (png_bytes, [[south, west], [north, east]]) for an AP's
        sector viewshed, cached on disk by AP parameters."""
        if not self.contains(ap.latitude, ap.longitude):
            return None

        key_src = json.dumps([
            round(ap.latitude, 6), round(ap.longitude, 6), round(ap.azimuth, 1),
            ap.horizontal_beamwidth, ap.vertical_beamwidth, round(ap.height_agl, 1),
            round(ap.downtilt, 1), round(min(ap.range_m, self.max_range_m)),
            self.receiver_height_m,
        ], sort_keys=True)
        key = hashlib.sha1(key_src.encode()).hexdigest()[:16]
        png_path = self.cache_dir / f"viewshed_{key}.png"
        meta_path = self.cache_dir / f"viewshed_{key}.json"
        if png_path.exists() and meta_path.exists():
            with open(meta_path) as f:
                bounds = json.load(f)
            return png_path.read_bytes(), bounds

        result = self._compute_viewshed(ap)
        if result is None:
            return None
        png_bytes, bounds = result
        png_path.write_bytes(png_bytes)
        with open(meta_path, "w") as f:
            json.dump(bounds, f)
        return png_bytes, bounds

    def _compute_viewshed(self, ap) -> Optional[tuple]:
        from PIL import Image

        lat0, lon0 = ap.latitude, ap.longitude
        range_m = min(ap.range_m, self.max_range_m)
        beamwidth = min(ap.horizontal_beamwidth + 10.0, 360.0)  # sidelobe pad

        ground = self.elevation(lat0, lon0)
        if ground is None:
            return None
        tx_elev = ground + ap.height_agl

        # Ray geometry: bearing step chosen so arc spacing at max range is
        # finer than a DEM cell; distance step at half-cell resolution.
        step_m = self.res_m / 2.0
        distances = np.arange(step_m, range_m + step_m, step_m)
        arc_step_deg = math.degrees(self.res_m / range_m) * 0.8
        n_rays = max(int(beamwidth / arc_step_deg), 8)
        bearings = (ap.azimuth - beamwidth / 2
                    + np.arange(n_rays + 1) * (beamwidth / n_rays))

        cos_lat = math.cos(math.radians(lat0))
        deg_per_m_lat = 180.0 / (math.pi * EARTH_RADIUS_M)
        deg_per_m_lon = deg_per_m_lat / max(cos_lat, 1e-6)

        # Output grid over the sector bounding box, at DEM resolution.
        pad = self.res_deg * 2
        lat_span = range_m * deg_per_m_lat + pad
        lon_span = range_m * deg_per_m_lon + pad
        south, north = lat0 - lat_span, lat0 + lat_span
        west, east = lon0 - lon_span, lon0 + lon_span
        px = self.res_deg
        height = int((north - south) / px)
        width = int((east - west) / px)
        if height <= 0 or width <= 0 or height * width > 4_000_000:
            return None
        grid = np.zeros((height, width), dtype=bool)

        # Earth curvature drop (with 4/3 effective radius) grows with distance.
        curvature = distances ** 2 / (2 * EFFECTIVE_EARTH_K * EARTH_RADIUS_M)

        # Vertical beam limits relative to horizontal, padded for sidelobes.
        v_half = ap.vertical_beamwidth / 2.0 + 2.0
        min_tan = math.tan(math.radians(-ap.downtilt - v_half))
        max_tan = math.tan(math.radians(-ap.downtilt + v_half))

        for bearing in bearings:
            theta = math.radians(bearing)
            lats = lat0 + distances * math.cos(theta) * deg_per_m_lat
            lons = lon0 + distances * math.sin(theta) * deg_per_m_lon
            terrain = self._sample(lats, lons)
            valid = ~np.isnan(terrain)
            if not valid.any():
                continue
            terrain = np.where(valid, terrain, -1e9)

            # Horizon tracking: a point is visible if the sightline to the
            # receiver height clears the max terrain angle seen before it.
            terrain_tan = (terrain - curvature - tx_elev) / distances
            horizon = np.concatenate(([-np.inf], np.maximum.accumulate(terrain_tan)[:-1]))
            target_tan = (terrain + self.receiver_height_m - curvature - tx_elev) / distances
            visible = valid & (target_tan >= horizon)

            # Constrain to the antenna's vertical beam.
            visible &= (target_tan >= min_tan) & (target_tan <= max_tan)

            if not visible.any():
                continue
            rows = ((north - lats[visible]) / px).astype(np.int64)
            cols = ((lons[visible] - west) / px).astype(np.int64)
            keep = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
            grid[rows[keep], cols[keep]] = True

        grid = _binary_close(grid)

        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[grid] = (34, 197, 94, 110)  # translucent green
        image = Image.fromarray(rgba, "RGBA")
        buf = io.BytesIO()
        image.save(buf, "PNG", optimize=True)
        return buf.getvalue(), [[south, west], [north, east]]
