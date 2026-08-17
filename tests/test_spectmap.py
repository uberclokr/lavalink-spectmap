"""Core behavior tests. Run with: pytest"""

import json
from pathlib import Path

import pytest

from spectmap.analysis import (ack_key, atmospheric_db_per_km, find_conflicts,
                               freq_overlap_mhz, is_dfs_center, plan_channels,
                               predict_rssi_change)
from spectmap.geometry import (angle_diff, beam_centers_meet, bearing_deg,
                               circular_mean_bearing, destination,
                               haversine_m, sector_polygon)
from spectmap.models import AccessPoint, band_group, channel_label
from spectmap.uisp import _height_agl, _resolve_azimuth, extract_access_points

DEMO_SNAPSHOT = Path(__file__).parent.parent / "data" / "demo_devices.json"


def make_ap(**kw):
    base = dict(
        id="x", name="AP", model="LAP-GPS", model_name="LiteAP GPS",
        device_type="airMax", site_id=None, site_name=None,
        latitude=39.5, longitude=-117.0, azimuth=0, azimuth_source="note",
        downtilt=0, frequency=5680, channel_width=40, height_agl=10,
        wireless_mode="ap-ptmp",
    )
    base.update(kw)
    return AccessPoint(**base)


class TestBandsAndChannels:
    def test_band_groups(self):
        assert band_group(2437) == "2.4"
        assert band_group(5680) == "5"
        assert band_group(6100) == "6"
        assert band_group(64800) == "60"

    def test_5ghz_channel(self):
        assert channel_label(5680, 40) == "136"
        assert channel_label(5180, 20) == "36"

    def test_60ghz_channel(self):
        assert channel_label(58320, 2160) == "1"
        assert channel_label(64800, 2160) == "4"

    def test_freq_range(self):
        ap = make_ap(frequency=5680, channel_width=40)
        assert ap.freq_range == (5660, 5700)


class TestGeometry:
    def test_haversine_known_distance(self):
        # ~111 km per degree of latitude
        d = haversine_m(39.0, -117.0, 40.0, -117.0)
        assert 110_000 < d < 112_000

    def test_destination_roundtrip(self):
        lat, lon = destination(39.5, -117.0, 45.0, 5000)
        assert haversine_m(39.5, -117.0, lat, lon) == pytest.approx(5000, rel=1e-3)
        assert bearing_deg(39.5, -117.0, lat, lon) == pytest.approx(45.0, abs=0.1)

    def test_circular_mean_wraps(self):
        assert circular_mean_bearing([350, 10]) == pytest.approx(0.0, abs=0.01)

    def test_angle_diff(self):
        assert angle_diff(350, 10) == 20
        assert angle_diff(90, 270) == 180

    def test_sector_polygon_closes(self):
        pts = sector_polygon(39.5, -117.0, 90, 60, 3000)
        assert pts[0] == pts[-1] == (39.5, -117.0)
        assert len(pts) > 10

    def test_omni_polygon_has_no_origin_spike(self):
        pts = sector_polygon(39.5, -117.0, 0, 360, 1000)
        assert (39.5, -117.0) not in pts


class TestModelDefaults:
    def test_known_models(self):
        assert make_ap(model="LAP-GPS").horizontal_beamwidth == 90.0
        assert make_ap(model="Wave-AP-Micro").horizontal_beamwidth == 90.0
        assert make_ap(model="AF60-LR").horizontal_beamwidth == 2.0
        assert make_ap(model="Loco5AC", antenna_name="NANO-G2").horizontal_beamwidth == 45.0

    def test_antenna_overrides_model(self):
        ap = make_ap(model="R5AC-Lite", antenna_name="AMO-5G10")
        assert ap.horizontal_beamwidth == 360.0

    def test_range_extends_to_farthest_station_with_tilt(self):
        ap = make_ap(model="LAP-GPS", tilt_known=True)  # base range 3000
        far = destination(ap.latitude, ap.longitude, 10, 5000)
        ap.station_coords = [far]
        assert ap.range_m > 5000

    def test_range_from_stations_when_no_tilt(self):
        # Without tilt data the farthest station defines the cone, even when
        # that's shorter than the model default.
        ap = make_ap(model="LAP-GPS", tilt_known=False)  # base range 3000
        near = destination(ap.latitude, ap.longitude, 10, 1200)
        ap.station_coords = [near]
        assert ap.range_m == pytest.approx(1200 * 1.15, rel=0.01)

    def test_range_keeps_model_default_with_tilt(self):
        ap = make_ap(model="LAP-GPS", tilt_known=True)
        near = destination(ap.latitude, ap.longitude, 10, 1200)
        ap.station_coords = [near]
        assert ap.range_m == 3000.0


class TestConflicts:
    def test_freq_overlap(self):
        a = make_ap(frequency=5680, channel_width=40)
        b = make_ap(frequency=5700, channel_width=40)
        assert freq_overlap_mhz(a, b) == 20.0

    def test_no_overlap_no_conflict(self):
        a = make_ap(id="a", frequency=5180, channel_width=20)
        b = make_ap(id="b", frequency=5800, channel_width=20)
        assert find_conflicts([a, b]) == []

    def test_colocated_cochannel_is_high(self):
        a = make_ap(id="a", azimuth=0)
        b = make_ap(id="b", azimuth=180, latitude=39.5001)
        conflicts = find_conflicts([a, b])
        assert len(conflicts) == 1
        assert conflicts[0]["severity"] == "high"

    def test_facing_away_at_distance_no_conflict(self):
        # 10 km apart, both pointing away from each other, short-range models
        b_lat, b_lon = destination(39.5, -117.0, 0, 10000)
        a = make_ap(id="a", azimuth=180, model="Loco5AC")          # points south
        b = make_ap(id="b", azimuth=0, model="Loco5AC",
                    latitude=b_lat, longitude=b_lon)               # points north
        assert find_conflicts([a, b]) == []

    def test_ptp_pair_exempt(self):
        a = make_ap(id="a", wireless_mode="ap-ptp")
        b = make_ap(id="b", wireless_mode="ap-ptp", latitude=42.7)
        assert find_conflicts([a, b]) == []


class TestBeamCenters:
    def test_facing_pair_is_high(self):
        # Two co-channel APs 2 km apart pointing straight at each other.
        b_lat, b_lon = destination(39.5, -117.0, 0, 2000)
        a = make_ap(id="a", azimuth=0)
        b = make_ap(id="b", azimuth=180, latitude=b_lat, longitude=b_lon)
        assert beam_centers_meet(a, b)
        conflicts = find_conflicts([a, b])
        assert conflicts[0]["severity"] == "high"
        assert conflicts[0]["centers_meet"] is True

    def test_parallel_offset_pair_is_not_high(self):
        # B sits at A's sector edge (55° off boresight) and both point the
        # same way: edges overlap but beam centers never meet -> co-channel
        # demotes to medium, not high.
        b_lat, b_lon = destination(39.5, -117.0, 55, 800)
        a = make_ap(id="a", azimuth=0)
        b = make_ap(id="b", azimuth=0, latitude=b_lat, longitude=b_lon)
        assert not beam_centers_meet(a, b)
        conflicts = find_conflicts([a, b])
        assert conflicts and conflicts[0]["severity"] == "medium"
        assert conflicts[0]["centers_meet"] is False

    def test_crossing_rays_meet(self):
        # B is northeast of A; A fires north, B fires west -> rays cross.
        b_lat, b_lon = destination(39.5, -117.0, 45, 2000)
        a = make_ap(id="a", azimuth=0)
        b = make_ap(id="b", azimuth=270, latitude=b_lat, longitude=b_lon)
        assert beam_centers_meet(a, b)


class TestRssiPrediction:
    def test_unii3_to_unii2_drops_eirp(self):
        ap = make_ap(frequency=5745, channel_width=20,
                     station_signals=[-60, -71])
        result = predict_rssi_change(ap, 5600)
        # 36 -> 30 dBm EIRP ceiling, slightly offset by lower path loss
        assert result["eirp_limit_current"] == 36.0
        assert result["eirp_limit_new"] == 30.0
        assert -6.5 < result["delta_db"] < -5.0
        assert result["weakest_predicted"] < -75
        assert result["at_risk"] is True

    def test_move_within_same_segment_is_flat(self):
        ap = make_ap(frequency=5745, channel_width=20, station_signals=[-60])
        result = predict_rssi_change(ap, 5785)
        assert abs(result["delta_db"]) < 0.5
        assert result["at_risk"] is False

    def test_no_predicted_gain_from_higher_ceiling(self):
        # U-NII-2 -> U-NII-3 raises the ceiling but the radio's conducted
        # setting is assumed unchanged: no optimistic gain is predicted.
        ap = make_ap(frequency=5600, channel_width=20, station_signals=[-70])
        result = predict_rssi_change(ap, 5745)
        assert result["delta_db"] <= 0.5

    def test_known_tx_below_ceiling_not_clipped(self):
        # Radio runs 20 dBm + 17 dBi = 37... clipped by 36. Use lower power:
        # 10+17=27 dBm EIRP is under both ceilings -> only path loss changes.
        ap = make_ap(frequency=5745, channel_width=20, tx_power=10,
                     antenna_gain=17, station_signals=[-60])
        result = predict_rssi_change(ap, 5600)
        assert abs(result["delta_db"]) < 0.5

    def test_planner_changes_carry_rssi(self):
        devices = json.loads(DEMO_SNAPSHOT.read_text())
        aps = extract_access_points(devices)
        plan = plan_channels(aps)
        assert all("rssi" in ch for ch in plan["changes"])


class TestPathProfileFresnel:
    @pytest.fixture(scope="class")
    def terrain(self, tmp_path_factory):
        from spectmap.terrain import Terrain
        dem = Path(__file__).parent.parent / "data" / "demo_dem.tif"
        return Terrain(dem, cache_dir=tmp_path_factory.mktemp("cache"))

    def test_fresnel_radius_matches_textbook_values(self, terrain):
        # Mid-path first Fresnel radius: r = 17.32*sqrt(d1*d2/(d*f_GHz)),
        # distances in km. 2 km hop at 5.7 GHz -> ~5.1 m; at 62.64 GHz -> ~1.5 m.
        a = (39.505, -117.02)
        b = destination(*a, 90, 2000)
        for freq, expected in ((5700, 5.13), (62640, 1.55)):
            profile = terrain.path_profile(a[0], a[1], b[0], b[1], freq_mhz=freq)
            mid = len(profile["fresnel_m"]) // 2
            assert profile["fresnel_m"][mid] == pytest.approx(expected, rel=0.05), freq

    def test_fresnel_scales_inversely_with_sqrt_frequency(self, terrain):
        a = (39.505, -117.02)
        b = destination(*a, 90, 2000)
        low = terrain.path_profile(a[0], a[1], b[0], b[1], freq_mhz=5700)
        high = terrain.path_profile(a[0], a[1], b[0], b[1], freq_mhz=62640)
        mid = len(low["fresnel_m"]) // 2
        ratio = low["fresnel_m"][mid] / high["fresnel_m"][mid]
        assert ratio == pytest.approx((62640 / 5700) ** 0.5, rel=0.05)

    def test_fresnel_zero_at_endpoints(self, terrain):
        a = (39.505, -117.02)
        b = destination(*a, 90, 2000)
        profile = terrain.path_profile(a[0], a[1], b[0], b[1], freq_mhz=5700)
        assert profile["fresnel_m"][0] == 0.0
        assert profile["fresnel_m"][-1] == 0.0


class TestAtmosphericAbsorption:
    def test_oxygen_peak_shape(self):
        # O2 absorption peaks near 60 GHz and falls steeply above 63 GHz.
        assert atmospheric_db_per_km(60480) > atmospheric_db_per_km(58320)
        assert atmospheric_db_per_km(58320) > atmospheric_db_per_km(64800)
        assert atmospheric_db_per_km(64800) > atmospheric_db_per_km(69120)
        assert atmospheric_db_per_km(5700) < 0.05  # negligible at 5 GHz

    def test_60ghz_downchannel_move_is_predicted_lethal(self):
        # A 2 km 60 GHz sector on ch4 moving to ch1 picks up ~9 dB/km of
        # extra O2 absorption — the model must show the link dying.
        s1 = destination(39.5, -117.0, 10, 2000)
        s2 = destination(39.5, -117.0, 30, 1500)
        ap = make_ap(frequency=64800, channel_width=2160,
                     model="Wave-AP-Micro",
                     station_coords=[s1, s2], station_signals=[-62, -58])
        result = predict_rssi_change(ap, 58320)
        assert result["atm_delta_db_per_km"] > 5
        assert result["weakest_predicted"] < -75
        assert result["at_risk"] is True

    def test_60ghz_upchannel_move_gains(self):
        # ch4 -> ch6 sheds ~4 dB/km of absorption: predicted improvement.
        s1 = destination(39.5, -117.0, 10, 2000)
        ap = make_ap(frequency=64800, channel_width=2160,
                     model="Wave-AP-Micro",
                     station_coords=[s1], station_signals=[-70])
        result = predict_rssi_change(ap, 69120)
        assert result["delta_db"] > 3

    def test_planner_never_suggests_lethal_60ghz_channel(self):
        devices = json.loads(DEMO_SNAPSHOT.read_text())
        aps = extract_access_points(devices)
        for plan in (plan_channels(aps), plan_channels(aps, avoid_dfs=True)):
            for ch in plan["changes"]:
                r = ch["rssi"]
                if r and r["weakest_predicted"] is not None and r["weakest_current"] is not None:
                    assert (r["weakest_predicted"] >= -75
                            or r["weakest_predicted"] >= r["weakest_current"]), ch


class TestUispExtraction:
    def test_height_agl_msl_vs_agl(self):
        defaults = {"antenna_height_m": 10, "min_height_m": 2, "max_height_m": 120}
        # MSL altitude with ground elevation -> difference
        assert _height_agl({"altitude": 1687, "elevation": 1677}, defaults) == 10
        # small altitude treated as AGL directly
        assert _height_agl({"altitude": 6, "elevation": 1540}, defaults) == 6
        # missing -> default
        assert _height_agl({}, defaults) == 10
        # implausible -> default
        assert _height_agl({"altitude": 1687, "elevation": None}, defaults) == 10

    def test_note_override_wins(self):
        device = {
            "meta": {"note": '{"azimuth": 270}'},
            "location": {"heading": 90, "latitude": 39.5, "longitude": -117.0},
        }
        azimuth, source = _resolve_azimuth(device, [(40.0, -117.0)])
        assert (azimuth, source) == (270.0, "note")

    def test_station_estimate(self):
        device = {"meta": {}, "location": {"latitude": 39.5, "longitude": -117.0}}
        north = destination(39.5, -117.0, 0, 2000)
        azimuth, source = _resolve_azimuth(device, [north])
        assert source == "stations"
        assert azimuth == pytest.approx(0.0, abs=1.0)

    def test_demo_snapshot_extraction(self):
        devices = json.loads(DEMO_SNAPSHOT.read_text())
        aps = extract_access_points(devices)
        assert len(aps) == 14
        assert all(ap.wireless_mode in ("ap-ptmp", "ap-ptp") for ap in aps)
        assert all(-90 <= ap.latitude <= 90 for ap in aps)
        # LTU sectors (airFiber type, 5 GHz) must be included
        assert any(ap.device_type == "airFiber" and ap.band == "5" for ap in aps)
        # both azimuth resolution paths are exercised by the demo data
        assert any(ap.azimuth_source == "note" for ap in aps)
        assert any(ap.azimuth_source == "stations" for ap in aps)


class TestDfs:
    def test_dfs_flag(self):
        assert make_ap(frequency=5300, channel_width=40).is_dfs
        assert make_ap(frequency=5600, channel_width=20).is_dfs
        assert not make_ap(frequency=5180, channel_width=40).is_dfs
        # channel 149 @ 40 MHz (5725-5765) touches but does not enter DFS
        assert not make_ap(frequency=5745, channel_width=40).is_dfs
        assert not make_ap(frequency=64800, channel_width=2160).is_dfs

    def test_is_dfs_center_matches_model(self):
        assert is_dfs_center(5300, 40)
        assert not is_dfs_center(5745, 40)


class TestAcks:
    def test_ack_key_order_independent(self):
        assert ack_key("b", "a") == ack_key("a", "b")

    def test_acked_conflicts_flagged_and_sorted_last(self):
        a = make_ap(id="a", azimuth=0)
        b = make_ap(id="b", azimuth=180, latitude=39.5001)
        c = make_ap(id="c", azimuth=90, longitude=-116.9995)
        conflicts = find_conflicts([a, b, c], acked={ack_key("a", "b")})
        acked = [x for x in conflicts if x["acknowledged"]]
        assert len(acked) == 1
        assert conflicts[-1]["acknowledged"] is True


class TestPlanner:
    def test_plan_resolves_demo_conflicts(self):
        devices = json.loads(DEMO_SNAPSHOT.read_text())
        aps = extract_access_points(devices)
        plan = plan_channels(aps)
        assert plan["conflicts_after"] < plan["conflicts_before"]
        assert plan["changes"]
        # suggestions must stay within each AP's band
        for ch in plan["changes"]:
            ap = next(a for a in aps if a.id == ch["id"])
            assert band_group(ch["suggested_freq"]) == ap.band

    def test_avoid_dfs_plan_has_no_dfs_suggestions(self):
        devices = json.loads(DEMO_SNAPSHOT.read_text())
        aps = extract_access_points(devices)
        plan = plan_channels(aps, avoid_dfs=True)
        assert all(not ch["suggested_is_dfs"] for ch in plan["changes"])
