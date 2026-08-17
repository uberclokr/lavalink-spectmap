"""Serviceability point-query tests (SPECTMAP-REQS R1-R12). Run with: pytest

Uses tiny synthetic GeoTIFF DEMs so clear / marginal / obstructed geometry is
exact by construction rather than inferred from the demo terrain.
"""

import numpy as np
import pytest

from spectmap.geometry import destination
from spectmap.models import AccessPoint
from spectmap.serviceability import (RateLimiter, VerdictCache, config_hash,
                                     evaluate_point, snap_coord)

# Flat plain at 1000 m, ~33 m cells, centered near the demo network's area.
ORIGIN = (39.50, -117.00)
RES_DEG = 0.0003
GRID = 300  # ~10 km on a side (half-extent ~5.0 km N-S, ~3.9 km E-W)
WEST, SOUTH = ORIGIN[1] - GRID / 2 * RES_DEG, ORIGIN[0] - GRID / 2 * RES_DEG


def make_ap(**kw):
    base = dict(
        id="svc", name="Sector", model="LAP-GPS", model_name="LiteAP GPS",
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


def wall_between(elev: np.ndarray, lon_offset_deg: float, height: float):
    """Raise a north-south wall at ORIGIN.lon + offset (one cell thick)."""
    col = int((ORIGIN[1] + lon_offset_deg - WEST) / RES_DEG)
    elev[:, col] += height
    return elev


@pytest.fixture()
def flat_terrain(tmp_path):
    from spectmap.terrain import Terrain
    dem = write_dem(tmp_path / "flat.tif", np.full((GRID, GRID), 1000.0))
    return Terrain(dem, cache_dir=tmp_path / "cache")


def terrain_with_wall(tmp_path, height: float):
    from spectmap.terrain import Terrain
    elev = wall_between(np.full((GRID, GRID), 1000.0), 0.01, height)  # ~860 m east
    dem = write_dem(tmp_path / f"wall{height}.tif", elev)
    return Terrain(dem, cache_dir=tmp_path / "cache")


def east_point(distance_m: float):
    return destination(*ORIGIN, 90.0, distance_m)


class TestVerdicts:
    def test_flat_terrain_is_clear(self, flat_terrain):
        lat, lon = east_point(2000)
        result = evaluate_point(flat_terrain, [make_ap()], lat, lon, 6.0)
        assert result["verdict"] == "clear"
        assert result["fresnel_ratio"] >= 0.6
        assert result["clearance_m"] > 0
        assert result["clearance_deg"] > 0
        assert result["aps"][0]["distance_m"] == pytest.approx(2000, rel=0.01)

    def test_tall_wall_obstructs(self, tmp_path):
        # 60 m wall vs a sightline ~14 m up at the crossing -> blocked.
        terrain = terrain_with_wall(tmp_path, 60.0)
        lat, lon = east_point(2000)
        result = evaluate_point(terrain, [make_ap()], lat, lon, 6.0)
        assert result["verdict"] == "obstructed"
        assert result["clearance_m"] < 0
        assert result["clearance_deg"] < 0

    def test_grazing_wall_is_marginal(self, tmp_path):
        # Sightline 1020 m -> 1006 m crosses x=860 m at ~1014 m. A wall to
        # 1012 m leaves ~2 m of clearance: LOS holds but 0.6xF1 (~3 m) fails.
        terrain = terrain_with_wall(tmp_path, 12.0)
        lat, lon = east_point(2000)
        result = evaluate_point(terrain, [make_ap()], lat, lon, 6.0)
        assert result["verdict"] == "marginal"
        assert result["clearance_m"] > 0
        assert 0 < result["fresnel_ratio"] < 0.6

    def test_taller_receiver_upgrades_marginal_to_clear(self, tmp_path):
        # Same wall; a 10 m mast lifts the sightline ~2.3 m at the wall.
        terrain = terrain_with_wall(tmp_path, 12.0)
        lat, lon = east_point(2000)
        low = evaluate_point(terrain, [make_ap()], lat, lon, 6.0)
        high = evaluate_point(terrain, [make_ap()], lat, lon, 10.0)
        assert low["verdict"] == "marginal"
        assert high["verdict"] == "clear"

    def test_out_of_range(self, flat_terrain):
        # LAP-GPS models 3000 m; headroom 1.25 -> 3750. A point 4.4 km out
        # (inside the DEM, inside the sector) is beyond reach.
        lat, lon = destination(*ORIGIN, 0.0, 4400)
        result = evaluate_point(flat_terrain, [make_ap(azimuth=0.0)], lat, lon, 6.0)
        assert result["verdict"] == "out_of_range"
        assert result["aps"] == []

    def test_outside_sector_is_out_of_range(self, flat_terrain):
        # AP faces east (90 +-45 +5 pad); a point due west can't be served.
        lat, lon = destination(*ORIGIN, 270.0, 2000)
        result = evaluate_point(flat_terrain, [make_ap()], lat, lon, 6.0)
        assert result["verdict"] == "out_of_range"

    def test_outside_dem_is_unknown_not_denial(self, flat_terrain):
        result = evaluate_point(flat_terrain, [make_ap()], 41.0, -118.0, 6.0)
        assert result["verdict"] == "unknown"
        assert result["reason"] == "outside_dem"

    def test_no_terrain_is_unknown(self):
        result = evaluate_point(None, [make_ap()], *ORIGIN, 6.0)
        assert result["verdict"] == "unknown"
        assert result["reason"] == "no_dem"

    def test_default_azimuth_ap_excluded(self, flat_terrain):
        # R19: an AP with a guessed azimuth must not vouch for anyone.
        ap = make_ap(azimuth=0.0, azimuth_source="default")
        lat, lon = east_point(2000)
        result = evaluate_point(flat_terrain, [ap], lat, lon, 6.0)
        assert result["verdict"] == "out_of_range"

    def test_omni_default_azimuth_still_serves(self, flat_terrain):
        # Omnis have no azimuth to distrust.
        ap = make_ap(model="R5AC-Lite", antenna_name="AMO-5G13",
                     azimuth_source="default")
        lat, lon = east_point(2000)
        result = evaluate_point(flat_terrain, [ap], lat, lon, 6.0)
        assert result["verdict"] == "clear"

    def test_best_ap_wins(self, tmp_path):
        # One blocked sector + one clear omni: aggregate verdict is clear,
        # and the per-AP list is ranked best-first.
        terrain = terrain_with_wall(tmp_path, 60.0)
        blocked = make_ap(id="blocked")  # west of the wall, staring into it
        omni_site = destination(*ORIGIN, 90.0, 1500)  # east of the wall
        clear = make_ap(id="clear", model="R5AC-Lite", antenna_name="AMO-5G13",
                        latitude=omni_site[0], longitude=omni_site[1])
        lat, lon = east_point(2000)  # also east of the wall
        result = evaluate_point(terrain, [blocked, clear], lat, lon, 6.0)
        assert result["verdict"] == "clear"
        assert result["aps"][0]["ap_id"] == "clear"


class TestHelpers:
    def test_snap_is_10m_scale(self):
        assert snap_coord(39.5191234) == 39.5191
        assert snap_coord(39.51914) == snap_coord(39.51906)

    def test_config_hash_changes_with_ap_geometry(self):
        a, b = make_ap(), make_ap(azimuth=180.0)
        assert config_hash([a], "d.tif") != config_hash([b], "d.tif")
        assert config_hash([a], "d.tif") != config_hash([a], "other.tif")
        assert config_hash([a], "d.tif") == config_hash([make_ap()], "d.tif")

    def test_cache_lru_evicts_oldest(self):
        cache = VerdictCache(max_entries=2)
        cache.put("a", 1), cache.put("b", 2), cache.put("c", 3)
        assert cache.get("a") is None
        assert cache.get("b") == 2 and cache.get("c") == 3

    def test_rate_limiter_ceiling(self):
        limiter = RateLimiter(max_per_minute=3)
        assert [limiter.allow() for _ in range(4)] == [True, True, True, False]


class TestEndpoint:
    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        # Force the bundled demo network + demo DEM regardless of local env.
        monkeypatch.delenv("UISP_URL", raising=False)
        monkeypatch.delenv("UISP_API_KEY", raising=False)
        monkeypatch.delenv("SPECTMAP_TOKEN", raising=False)
        monkeypatch.chdir(tmp_path)  # keep data/cache writes out of the repo
        from spectmap.server import create_app
        return create_app().test_client()

    def test_requires_lat_lon(self, client):
        assert client.get("/api/serviceable").status_code == 400

    def test_loopback_allowed_without_token(self, client):
        r = client.get("/api/serviceable?lat=39.505&lon=-117.02")
        assert r.status_code == 200
        body = r.get_json()
        assert body["verdict"] in ("clear", "marginal", "obstructed",
                                   "out_of_range", "unknown")
        assert "config_hash" in body and "dem" in body

    def test_default_response_hides_infrastructure(self, client):
        body = client.get("/api/serviceable?lat=39.505&lon=-117.02").get_json()
        assert "aps" not in body  # R8

    def test_detail_exposes_per_ap(self, client):
        body = client.get(
            "/api/serviceable?lat=39.505&lon=-117.02&detail=1").get_json()
        assert isinstance(body.get("aps"), list)

    def test_cache_hit_on_snapped_neighbor(self, client):
        first = client.get("/api/serviceable?lat=39.50501&lon=-117.02001").get_json()
        second = client.get("/api/serviceable?lat=39.50504&lon=-117.02004").get_json()
        assert first["cached"] is False
        assert second["cached"] is True  # same 10 m cell

    def test_out_of_dem_returns_200_unknown(self, client):
        r = client.get("/api/serviceable?lat=10.0&lon=10.0")
        assert r.status_code == 200  # R11: never a denial
        assert r.get_json()["verdict"] == "unknown"

    def test_token_required_when_configured(self, tmp_path, monkeypatch):
        monkeypatch.delenv("UISP_URL", raising=False)
        monkeypatch.delenv("UISP_API_KEY", raising=False)
        monkeypatch.setenv("SPECTMAP_TOKEN", "sekrit")
        monkeypatch.chdir(tmp_path)
        from spectmap.server import create_app
        client = create_app().test_client()
        assert client.get(
            "/api/serviceable?lat=39.505&lon=-117.02").status_code == 401
        r = client.get("/api/serviceable?lat=39.505&lon=-117.02",
                       headers={"X-Api-Token": "sekrit"})
        assert r.status_code == 200


class TestServiceCategories:
    def test_wave_vs_baseline_classification(self):
        from spectmap.serviceability import service_category
        assert service_category(make_ap(model="LAP-GPS", frequency=5680)) == "baseline"
        assert service_category(make_ap(model="Wave-AP", device_type="wave",
                                        frequency=64800, channel_width=2160)) == "wave"
        assert service_category(make_ap(model="LTU-Rocket", device_type="airFiber",
                                        frequency=5700)) == "baseline"

    def test_services_summary_per_category(self, flat_terrain):
        base = make_ap(id="b")
        wave = make_ap(id="w", model="Wave-AP", device_type="wave",
                       frequency=64800, channel_width=2160,
                       latitude=ORIGIN[0] + 0.001)
        lat, lon = east_point(2000)
        result = evaluate_point(flat_terrain, [base, wave], lat, lon, 6.0)
        assert result["services"]["baseline"] == "clear"
        assert result["services"]["wave"] == "clear"
        # a point only the baseline sector reaches
        far = destination(*ORIGIN, 90.0, 3400)  # beyond Wave-AP 5km? no—wave range 5000*1.25
        only_base = evaluate_point(flat_terrain, [base], lat, lon, 6.0)
        assert only_base["services"]["wave"] == "out_of_range"

    def test_ptp_backhaul_never_vouches(self, flat_terrain):
        # A PtP dish pointed straight at the query point must not grant service.
        ptp = make_ap(id="bh", model="Wave-Pro", device_type="wave",
                      wireless_mode="ap-ptp", frequency=64800, channel_width=2160)
        lat, lon = east_point(2000)
        result = evaluate_point(flat_terrain, [ptp], lat, lon, 6.0)
        assert result["verdict"] == "out_of_range"
        assert result["services"]["wave"] == "out_of_range"

    def test_wave_gets_no_range_headroom(self, flat_terrain):
        # Wave-AP-Micro range 3000: baseline logic would allow 3750 via
        # headroom; wave must refuse beyond 3000.
        wave = make_ap(id="w", model="Wave-AP-Micro", device_type="wave",
                       frequency=64800, channel_width=2160)
        lat, lon = east_point(3400)
        result = evaluate_point(flat_terrain, [wave], lat, lon, 6.0)
        assert result["services"]["wave"] == "out_of_range"
        inside = evaluate_point(flat_terrain, [wave], *east_point(2500), 6.0)
        assert inside["services"]["wave"] == "clear"

    def test_wave_has_no_marginal_tier(self, tmp_path):
        # A grazing path that is 'marginal' for baseline is a hard no for
        # wave (full F1 + clearance floor).
        terrain = terrain_with_wall(tmp_path, 12.0)
        base = make_ap(id="b")
        wave = make_ap(id="w", model="Wave-AP-Micro", device_type="wave",
                       frequency=64800, channel_width=2160)
        lat, lon = east_point(2000)
        result = evaluate_point(terrain, [base, wave], lat, lon, 6.0)
        assert result["services"]["baseline"] == "marginal"
        assert result["services"]["wave"] == "obstructed"
