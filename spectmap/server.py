"""Flask application: JSON API + static single-page frontend."""

import csv
import hmac
import io
import json
import logging
import threading
import time
from dataclasses import replace
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory, Response

from .analysis import ack_key, find_conflicts, plan_channels
from .config import load_config
from .coverage import TIERS, coverage_geojson
from .geometry import sector_polygon
from .serviceability import (RateLimiter, VerdictCache, config_hash,
                             evaluate_point, snap_coord)
from .uisp import FileSource, UispClient, extract_access_points

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "static"
DEMO_SNAPSHOT = ROOT / "data" / "demo_devices.json"
DEMO_DEM = ROOT / "data" / "demo_dem.tif"


def create_app(config_path: str | None = None) -> Flask:
    config = load_config(config_path)
    app = Flask(__name__, static_folder=None)

    state = {
        "source": None,
        "source_kind": None,
        "terrain": None,
        "lock": threading.Lock(),
        "cache": None,       # (timestamp, aps, conflicts)
    }

    # ---- data source -------------------------------------------------
    uisp_config = config["uisp"]
    data_config = config["data"]
    source_mode = data_config.get("source", "auto")
    use_uisp = (source_mode == "uisp"
                or (source_mode == "auto" and uisp_config.get("url") and uisp_config.get("api_key")))
    if use_uisp:
        state["source"] = UispClient(
            uisp_config["url"], uisp_config["api_key"],
            verify_ssl=uisp_config.get("verify_ssl", True),
            cache_ttl=uisp_config.get("cache_ttl", 300),
        )
        state["source_kind"] = "uisp"
        log.info("Data source: UISP API at %s", uisp_config["url"])
    else:
        snapshot = Path(data_config.get("snapshot_file", "data/devices.json"))
        if not snapshot.exists() and DEMO_SNAPSHOT.exists():
            snapshot = DEMO_SNAPSHOT  # bundled fictional demo network
        if not snapshot.exists():
            raise SystemExit(
                f"No data source available: UISP credentials not configured and "
                f"snapshot file {snapshot} not found. Set UISP_URL/UISP_API_KEY "
                f"or provide a devices.json snapshot."
            )
        state["source"] = FileSource(snapshot)
        state["source_kind"] = "demo" if snapshot == DEMO_SNAPSHOT else "file"
        log.info("Data source: snapshot file %s", snapshot)

    # ---- terrain (optional) -------------------------------------------
    terrain_config = config["terrain"]
    terrain_setting = str(terrain_config.get("enabled", "auto")).lower()
    dem_path = Path(terrain_config.get("dem_file", ""))
    if not dem_path.exists() and state["source_kind"] == "demo" and DEMO_DEM.exists():
        dem_path = DEMO_DEM  # bundled synthetic terrain for the demo network
    if terrain_setting in ("auto", "true") and dem_path.exists():
        try:
            from .terrain import Terrain
            state["terrain"] = Terrain(
                dem_path,
                cache_dir=data_config.get("cache_dir", "data/cache"),
                receiver_height_m=terrain_config.get("receiver_height_m", 6.0),
                max_range_m=terrain_config.get("max_viewshed_range_m", 15000),
            )
        except Exception as exc:  # DEM problems must not kill the app
            log.warning("Terrain disabled (failed to load %s): %s", dem_path, exc)
    elif terrain_setting == "true":
        log.warning("Terrain enabled in config but DEM file %s not found", dem_path)

    # High-resolution DEM for point serviceability (optional; lazy/windowed)
    state["terrain_hires"] = None
    hires_path = Path(terrain_config.get("dem_hires_file") or "")
    if str(hires_path) not in ("", ".") and hires_path.exists():
        try:
            from .terrain import TerrainHiRes
            state["terrain_hires"] = TerrainHiRes(hires_path)
            hi = state["terrain_hires"]
            hi.receiver_height_m = terrain_config.get("receiver_height_m", 6.0)
        except Exception as exc:
            log.warning("HiRes terrain disabled (failed to load %s): %s", hires_path, exc)

    # ---- acknowledged conflicts (persisted locally) --------------------
    acks_path = Path(data_config.get("cache_dir", "data/cache")).parent / "acks.json"

    def load_acks() -> set:
        if acks_path.exists():
            try:
                return set(json.loads(acks_path.read_text()))
            except (ValueError, OSError):
                pass
        return set()

    def save_acks(acked: set):
        acks_path.parent.mkdir(parents=True, exist_ok=True)
        acks_path.write_text(json.dumps(sorted(acked)))

    # ---- data assembly ------------------------------------------------
    def get_data(force: bool = False):
        with state["lock"]:
            cached = state["cache"]
            ttl = uisp_config.get("cache_ttl", 300)
            if cached and not force and time.monotonic() - cached[0] < ttl:
                return cached[1], cached[2]
            devices = state["source"].get_devices()
            aps = extract_access_points(devices, config["defaults"])
            conflicts = find_conflicts(aps, acked=load_acks())
            state["cache"] = (time.monotonic(), aps, conflicts)
            return aps, conflicts

    def invalidate_conflicts():
        """Recompute conflicts (e.g. after an ack change) without refetching."""
        with state["lock"]:
            if state["cache"]:
                ts, aps, _ = state["cache"]
                state["cache"] = (ts, aps, find_conflicts(aps, acked=load_acks()))

    # ---- routes ---------------------------------------------------------
    @app.route("/")
    def index():
        return send_from_directory(STATIC_DIR, "index.html")

    @app.route("/static/<path:filename>")
    def static_files(filename):
        return send_from_directory(STATIC_DIR, filename)

    @app.route("/api/status")
    def api_status():
        aps, conflicts = get_data()
        terrain = state["terrain"]
        return jsonify({
            "source": state["source_kind"],
            "uisp_url": uisp_config.get("url") or None,
            "terrain": terrain is not None,
            "dem": terrain.dem_name if terrain else None,
            "config_hash": config_hash(aps, terrain.dem_name if terrain else ""),
            "ap_count": len(aps),
            "conflict_count": sum(1 for c in conflicts if not c["acknowledged"]),
            "acked_count": sum(1 for c in conflicts if c["acknowledged"]),
            "map": config["map"],
        })

    # ---- serviceability (public-website backend; SPECTMAP-REQS R1-R13) ----
    svc_config = config["serviceability"]
    svc_cache = VerdictCache()
    svc_limiter = RateLimiter(svc_config.get("max_rpm", 120))

    def _authorized() -> bool:
        """Shared-secret check (R7). With no token configured, only loopback
        callers are served — safe for dev, useless to expose."""
        token = config["server"].get("api_token") or ""
        if token:
            supplied = request.headers.get("X-Api-Token", "")
            return hmac.compare_digest(supplied.encode(), token.encode())
        return (request.remote_addr or "") in ("127.0.0.1", "::1")

    @app.route("/api/serviceable")
    def api_serviceable():
        if not _authorized():
            return jsonify({"error": "authentication required"}), 401
        if not svc_limiter.allow():
            return jsonify({"error": "rate limit exceeded"}), 429
        try:
            lat = float(request.args["lat"])
            lon = float(request.args["lon"])
        except (KeyError, ValueError):
            return jsonify({"error": "lat and lon query params required"}), 400
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return jsonify({"error": "coordinates out of bounds"}), 400
        # Prefer the high-res DEM for point rays when available
        terrain = state["terrain_hires"] or state["terrain"]
        rx_default = getattr(terrain, "receiver_height_m", 6.0) if terrain else 6.0
        try:
            rx_height = float(request.args.get("rx_height_m", rx_default))
        except ValueError:
            return jsonify({"error": "rx_height_m must be a number"}), 400
        rx_height = min(max(rx_height, 1.0), 15.0)

        # Quantize BEFORE computing and caching (R9): probing cannot extract
        # sub-parcel resolution, and neighbors share cache entries (R10).
        decimals = svc_config.get("snap_decimals", 4)
        lat, lon = snap_coord(lat, decimals), snap_coord(lon, decimals)

        aps, _ = get_data()
        cfg_hash = config_hash(aps, terrain.dem_name if terrain else "")
        cache_key = (lat, lon, rx_height, cfg_hash)
        result = svc_cache.get(cache_key)
        cached = result is not None
        if not cached:
            result = evaluate_point(
                terrain, aps, lat, lon, rx_height,
                max_range_m=svc_config.get("max_range_m", 15000))
            svc_cache.put(cache_key, result)

        # Default response carries no infrastructure detail (R8): verdict and
        # margins only. detail=1 exposes the per-AP breakdown for internal
        # tooling; it must never be proxied to a browser.
        body = {k: v for k, v in result.items() if k != "aps"}
        body.update(rx_height_m=rx_height, dem=terrain.dem_name if terrain else None,
                    config_hash=cfg_hash, cached=cached)
        if request.args.get("detail") == "1":
            body["aps"] = result["aps"]
        return jsonify(body)

    @app.route("/api/coverage.geojson")
    def api_coverage():
        """Filing-grade clear-footprint polygons per service tier (R14).

        Serviceability-criteria rigor, not the display viewshed. First
        computation for a network state can take minutes; results are
        disk-cached by config hash, so repeats are instant. Internal /
        trusted callers only — same auth gate as /api/serviceable."""
        if not _authorized():
            return jsonify({"error": "authentication required"}), 401
        if not state["terrain"]:
            return jsonify({"error": "terrain not available"}), 404
        tier = request.args.get("tier", "")
        if tier not in TIERS:
            return jsonify({"error": f"tier must be one of {'|'.join(TIERS)}"}), 400
        try:
            simplify_m = float(request.args.get("simplify_m", 0) or 0)
        except ValueError:
            return jsonify({"error": "simplify_m must be a number"}), 400
        aps, _ = get_data()
        try:
            body = coverage_geojson(
                state["terrain"], aps, tier,
                simplify_m=max(simplify_m, 0.0),
                max_range_m=svc_config.get("max_range_m", 15000),
                refresh=request.args.get("refresh") == "1")
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(body)

    @app.route("/api/aps")
    def api_aps():
        aps, _ = get_data(force=request.args.get("refresh") == "1")
        features = []
        for ap in aps:
            props = ap.to_dict()
            polygon = sector_polygon(ap.latitude, ap.longitude, ap.azimuth,
                                     ap.horizontal_beamwidth, ap.range_m)
            features.append({
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[lon, lat] for lat, lon in polygon]],
                },
                "properties": props,
            })
        return jsonify({"type": "FeatureCollection", "features": features})

    @app.route("/api/conflicts")
    def api_conflicts():
        _, conflicts = get_data()
        return jsonify(conflicts)

    @app.route("/api/acks", methods=["GET", "POST", "DELETE"])
    def api_acks():
        acked = load_acks()
        if request.method == "GET":
            return jsonify(sorted(acked))
        body = request.get_json(silent=True) or {}
        id_a, id_b = body.get("ap_a"), body.get("ap_b")
        if not id_a or not id_b:
            return jsonify({"error": "ap_a and ap_b required"}), 400
        key = ack_key(id_a, id_b)
        if request.method == "POST":
            acked.add(key)
        else:
            acked.discard(key)
        save_acks(acked)
        invalidate_conflicts()
        return jsonify({"acknowledged": sorted(acked)})

    @app.route("/api/plan")
    def api_plan():
        aps, _ = get_data()
        avoid_dfs = request.args.get("avoid_dfs") == "1"
        return jsonify(plan_channels(aps, avoid_dfs=avoid_dfs))

    @app.route("/api/whatif", methods=["POST"])
    def api_whatif():
        """Evaluate conflicts with hypothetical per-AP overrides applied.

        Body: {"overrides": {"<ap_id>": {"frequency": .., "channel_width": ..,
        "azimuth": ..}, ...}} — nothing is written back to UISP.
        """
        body = request.get_json(silent=True) or {}
        overrides = body.get("overrides") or {}
        aps, _ = get_data()
        modified = []
        for ap in aps:
            override = overrides.get(ap.id)
            if override:
                fields = {}
                if isinstance(override.get("frequency"), (int, float)):
                    fields["frequency"] = float(override["frequency"])
                if isinstance(override.get("channel_width"), (int, float)):
                    fields["channel_width"] = float(override["channel_width"])
                if isinstance(override.get("azimuth"), (int, float)):
                    fields["azimuth"] = float(override["azimuth"]) % 360.0
                    fields["azimuth_source"] = "what-if"
                ap = replace(ap, **fields)
            modified.append(ap)
        conflicts = find_conflicts(modified, acked=load_acks())
        changed = {
            ap.id: {
                "frequency": ap.frequency, "channel_width": ap.channel_width,
                "azimuth": ap.azimuth, "channel": ap.channel,
                "freq_low": ap.freq_range[0] if ap.freq_range else None,
                "freq_high": ap.freq_range[1] if ap.freq_range else None,
                "is_dfs": ap.is_dfs,
                "polygon": [[lon, lat] for lat, lon in sector_polygon(
                    ap.latitude, ap.longitude, ap.azimuth,
                    ap.horizontal_beamwidth, ap.range_m)],
            }
            for ap in modified if ap.id in overrides
        }
        return jsonify({"conflicts": conflicts, "aps": changed})

    @app.route("/api/profile")
    def api_profile():
        if not state["terrain"]:
            return jsonify({"error": "terrain not available"}), 404
        try:
            lat1, lon1 = float(request.args["lat1"]), float(request.args["lon1"])
            lat2, lon2 = float(request.args["lat2"]), float(request.args["lon2"])
        except (KeyError, ValueError):
            return jsonify({"error": "lat1, lon1, lat2, lon2 required"}), 400
        freq = float(request.args.get("freq", 5700))
        profile = state["terrain"].path_profile(lat1, lon1, lat2, lon2, freq)
        if profile is None:
            return jsonify({"error": "path outside DEM coverage"}), 404
        return jsonify(profile)

    @app.route("/api/export/channels.csv")
    def api_export_channels():
        aps, conflicts = get_data()
        unacked = {}
        for c in conflicts:
            if c["acknowledged"]:
                continue
            for ap_id in (c["ap_a"]["id"], c["ap_b"]["id"]):
                unacked[ap_id] = max(unacked.get(ap_id, ""), c["severity"],
                                     key=["", "low", "medium", "high"].index)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["name", "site", "band", "frequency_mhz", "width_mhz",
                         "channel", "dfs", "azimuth_deg", "azimuth_source",
                         "height_m_agl", "model", "wireless_mode", "stations",
                         "status", "worst_conflict"])
        for ap in sorted(aps, key=lambda a: (a.site_name or "", a.name)):
            writer.writerow([
                ap.name, ap.site_name or "", ap.band or "",
                ap.frequency or "", ap.channel_width or "", ap.channel or "",
                "yes" if ap.is_dfs else "", round(ap.azimuth),
                ap.azimuth_source, round(ap.height_agl, 1), ap.model_name,
                ap.wireless_mode, ap.stations_count, ap.status,
                unacked.get(ap.id, ""),
            ])
        return Response(
            buf.getvalue(), mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=channel-plan.csv"})

    @app.route("/api/elevation")
    def api_elevation():
        if not state["terrain"]:
            return jsonify({"error": "terrain not available"}), 404
        try:
            lat = float(request.args["lat"])
            lon = float(request.args["lon"])
        except (KeyError, ValueError):
            return jsonify({"error": "lat and lon query params required"}), 400
        value = state["terrain"].elevation(lat, lon)
        if value is None:
            return jsonify({"error": "outside DEM coverage"}), 404
        return jsonify({"lat": lat, "lon": lon, "elevation_m": value})

    @app.route("/api/lookup-heat")
    def api_lookup_heat():
        """Website address-lookup demand, aggregated for the internal heat
        layer. Reads the JSONL the website API appends (serviceability
        R20); coordinates were snapped to ~10 m before logging."""
        log_path = Path(svc_config.get("lookup_log") or "")
        if str(log_path) in ("", ".") or not log_path.exists():
            return jsonify([])
        points: dict = {}
        try:
            lines = log_path.read_text().splitlines()[-20000:]
        except OSError:
            return jsonify([])
        for line in lines:
            try:
                e = json.loads(line)
                key = (e["lat"], e["lon"])
                p = points.setdefault(key, {"lat": e["lat"], "lon": e["lon"],
                                            "n": 0, "verdict": e.get("verdict", "unknown"),
                                            "last": e.get("ts", "")})
                p["n"] += 1
                if e.get("ts", "") >= p["last"]:
                    p["verdict"] = e.get("verdict", p["verdict"])
                    p["last"] = e.get("ts", "")
            except (ValueError, KeyError):
                continue
        return jsonify(sorted(points.values(), key=lambda p: -p["n"]))

    @app.route("/api/viewshed/<ap_id>")
    def api_viewshed(ap_id):
        if not state["terrain"]:
            return jsonify({"error": "terrain not available"}), 404
        aps, _ = get_data()
        ap = next((a for a in aps if a.id == ap_id), None)
        if ap is None:
            return jsonify({"error": "unknown AP id"}), 404
        result = state["terrain"].viewshed_png(ap)
        if result is None:
            return jsonify({"error": "AP outside DEM coverage"}), 404
        png_bytes, bounds = result
        if request.args.get("meta") == "1":
            return jsonify({"bounds": bounds, "url": f"/api/viewshed/{ap_id}"})
        return Response(png_bytes, mimetype="image/png",
                        headers={"Cache-Control": "max-age=3600"})

    app.config["SPECTMAP"] = config
    return app
