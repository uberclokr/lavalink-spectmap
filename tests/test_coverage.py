"""Filing-grade coverage footprint tests (SPECTMAP-REQS R14). Run with: pytest

The footprint must agree with the point-serviceability verdicts: a cell is
claimed only where evaluate_point would answer "clear" for the same tier.
Synthetic DEMs make the geometry exact by construction.
"""

import numpy as np
import pytest

from spectmap.coverage import coverage_geojson, coverage_grid, tier_candidates
from spectmap.geometry import destination, haversine_m
from spectmap.models import AccessPoint
from spectmap.serviceability import evaluate_point

ORIGIN = (39.50, -117.00)
RES_DEG = 0.0003
GRID = 300
WEST, SOUTH = ORIGIN[1] - GRID / 2 * RES_DEG, ORIGIN[0] - GRID / 2 * RES_DEG


def make_ap(**kw):
    base = dict(
        id="cov", name="Sector", model="LAP-GPS", model_name="LiteAP GPS",
        device_type="airMax", site_id=None, site_name="TEST",
        latitude=ORIGIN[0], longitude=ORIGIN[1], azimuth=90.0,
        azimuth_source="note", downtilt=0.0, frequency=5700.0,
        channel_width=40.0, height_agl=20.0, wireless_mode="ap-ptmp",
        tilt_known=True,
    )
    base.update(kw)
    return AccessPoint(**base)


def write_dem(path, elevations: np.ndarray):
    import rasterio
    from rasterio.transform import from_origin

    north = SOUTH + elevations.shape[0] * RES_DEG
    with rasterio.open(
        path, "w", driver="GTiff", height=elevations.shape[0],
        width=elevations.shape[1], count=1, dtype="float32",
        transform=from_origin(WEST, north, RES_DEG, RES_DEG),
    ) as dst:
        dst.write(elevations.astype(np.float32), 1)
    return path


def make_terrain(tmp_path, elevations: np.ndarray, name="cov.tif"):
    from spectmap.terrain import Terrain
    return Terrain(write_dem(tmp_path / name, elevations),
                   cache_dir=tmp_path / "cache")


def grid_lookup(result, lat, lon):
    grid, west, north, px = result
    row, col = int((north - lat) / px), int((lon - west) / px)
    if 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]:
        return bool(grid[row, col])
    return False


@pytest.fixture()
def flat_terrain(tmp_path):
    return make_terrain(tmp_path, np.full((GRID, GRID), 1000.0))


class TestCandidates:
    def test_exclusions_match_serviceability(self):
        aps = [
            make_ap(id="ok"),
            make_ap(id="ptp", wireless_mode="ap-ptp"),
            make_ap(id="blind", azimuth_source="default"),
            make_ap(id="wave", model="wave-ap", model_name="Wave AP",
                    device_type="wave", frequency=60480.0),
        ]
        assert [a.id for a in tier_candidates(aps, "baseline")] == ["ok"]
        assert [a.id for a in tier_candidates(aps, "wave")] == ["wave"]


class TestFootprint:
    def test_flat_terrain_covers_sector(self, flat_terrain):
        result = coverage_grid(flat_terrain, [make_ap()], "baseline")
        assert result is not None
        # In-sector, in-range points are covered...
        lat, lon = destination(*ORIGIN, 90.0, 2000)
        assert grid_lookup(result, lat, lon)
        # ...behind the sector (LAP-GPS is a 90 degree sector aimed east) is not
        lat, lon = destination(*ORIGIN, 270.0, 2000)
        assert not grid_lookup(result, lat, lon)

    def test_wall_shadows_footprint(self, tmp_path):
        elev = np.full((GRID, GRID), 1000.0)
        col = int((ORIGIN[1] + 0.01 - WEST) / RES_DEG)  # ~860 m east
        elev[:, col] += 60.0
        terrain = make_terrain(tmp_path, elev, "wall.tif")
        result = coverage_grid(terrain, [make_ap()], "baseline")
        # In front of the wall: covered; behind it: shadowed.
        lat, lon = destination(*ORIGIN, 90.0, 500)
        assert grid_lookup(result, lat, lon)
        lat, lon = destination(*ORIGIN, 90.0, 1500)
        assert not grid_lookup(result, lat, lon)

    def test_agrees_with_evaluate_point(self, tmp_path):
        # Rolling terrain: verdicts vary across the sector.
        rng = np.random.default_rng(7)
        bumps = rng.normal(0.0, 12.0, (GRID // 10, GRID // 10))
        elev = 1000.0 + np.kron(bumps, np.ones((10, 10)))
        terrain = make_terrain(tmp_path, elev, "rolling.tif")
        ap = make_ap()
        result = coverage_grid(terrain, [ap], "baseline")
        grid, west, north, px = result

        agree = total = 0
        for distance in range(600, 3000, 240):
            for bearing in range(55, 126, 7):
                lat, lon = destination(*ORIGIN, bearing, distance)
                verdict = evaluate_point(terrain, [ap], lat, lon,
                                         terrain.receiver_height_m)["verdict"]
                claimed = grid_lookup(result, lat, lon)
                total += 1
                # Claimed cells must be clear; unclaimed must not be (modulo
                # the one-cell morphological closing at ray boundaries).
                if claimed == (verdict == "clear"):
                    agree += 1
        assert total > 50
        assert agree / total >= 0.9

    def test_wave_criteria_stricter(self, flat_terrain):
        wave = make_ap(id="w", model="wave-ap", model_name="Wave AP",
                       device_type="wave", frequency=60480.0,
                       beamwidth_h=90.0, beamwidth_v=30.0)
        result = coverage_grid(flat_terrain, [wave], "wave")
        lat, lon = destination(*ORIGIN, 90.0, 1500)
        assert grid_lookup(result, lat, lon)
        # Beyond the AP's own reach (wave has no range headroom): not claimed.
        reach = wave.range_m
        lat, lon = destination(*ORIGIN, 90.0, reach * 1.1)
        assert not grid_lookup(result, lat, lon)

    def test_no_candidates_returns_none(self, flat_terrain):
        assert coverage_grid(flat_terrain, [], "baseline") is None
        ptp_only = [make_ap(wireless_mode="ap-ptp")]
        assert coverage_grid(flat_terrain, ptp_only, "baseline") is None


class TestGeoJson:
    def test_feature_collection_shape(self, flat_terrain):
        body = coverage_geojson(flat_terrain, [make_ap()], "baseline")
        assert body["type"] == "FeatureCollection"
        feat = body["features"][0]
        assert feat["geometry"]["type"] == "MultiPolygon"
        assert len(feat["geometry"]["coordinates"]) >= 1
        props = feat["properties"]
        assert props["tier"] == "baseline"
        assert props["grade"] == "clear"
        assert props["area_km2"] > 0
        assert props["cached"] is False

    def test_cache_roundtrip(self, flat_terrain):
        aps = [make_ap()]
        first = coverage_geojson(flat_terrain, aps, "baseline")
        second = coverage_geojson(flat_terrain, aps, "baseline")
        assert second["features"][0]["properties"]["cached"] is True
        assert (first["features"][0]["geometry"]
                == second["features"][0]["geometry"])

    def test_simplify_reduces_vertices(self, flat_terrain):
        pytest.importorskip("shapely")
        aps = [make_ap()]
        full = coverage_geojson(flat_terrain, aps, "baseline")
        slim = coverage_geojson(flat_terrain, aps, "baseline", simplify_m=60.0)

        def vertices(body):
            return sum(len(ring)
                       for poly in body["features"][0]["geometry"]["coordinates"]
                       for ring in poly)
        assert vertices(slim) < vertices(full)
        assert slim["features"][0]["properties"]["simplify_m"] == 60.0

    def test_unknown_tier_rejected(self, flat_terrain):
        with pytest.raises(ValueError):
            coverage_geojson(flat_terrain, [make_ap()], "fiber")
