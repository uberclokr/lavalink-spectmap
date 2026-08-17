#!/usr/bin/env python3
"""Generate the fictional demo dataset: data/demo_devices.json (a fake UISP
/v2.1/devices response for "Ruby Valley Wireless") and data/demo_dem.tif
(a synthetic terrain model). Everything is deterministic and invented — no
real network, towers, or subscribers.

Run from the repo root:  python tools/make_demo_data.py
"""

import json
import math
import random
from pathlib import Path

import numpy as np

random.seed(42)
rng = np.random.default_rng(42)

OUT_DEVICES = Path("data/demo_devices.json")
OUT_DEM = Path("data/demo_dem.tif")

# Fictional service area: an empty stretch of central Nevada.
CENTER_LAT, CENTER_LON = 39.505, -117.025

# Canon sites (see the Ruby Valley Wireless canon): RBY Ruby Peak (core POP),
# JSP Jasper Butte, BRL Beryl Creek, OPL Opal Flats, GRT Garnet Ridge.
TOWERS = {
    "jasper-butte": {"name": "Jasper Butte", "lat": 39.5450, "lon": -117.0600, "bump": 150},
    "beryl-creek":  {"name": "Beryl Creek",  "lat": 39.5050, "lon": -117.0200, "bump": 40},
    "ruby-peak":    {"name": "Ruby Peak",    "lat": 39.4700, "lon": -117.0900, "bump": 180},
    "opal-flats":   {"name": "Opal Flats",   "lat": 39.4900, "lon": -116.9900, "bump": 30},
    "garnet-ridge": {"name": "Garnet Ridge", "lat": 39.5250, "lon": -116.9600, "bump": 90},
}

# (tower, ap_name, model, modelName, antenna, gain, mode, freq, width, azimuth°,
#  note_azimuth?, height_m, n_stations)
# Names follow the canon convention: APs `AP<n>.<SITE>.RVW`, backhaul PtP
# radios `<REMOTE>.<HOME>.RVW` (remote site first, from the home site).
ACCESS_POINTS = [
    ("jasper-butte", "AP1.JSP.RVW", "LAP-GPS", "LiteAP GPS", "17", 17, "ap-ptmp", 5680, 40,   10, True,  18, 6),
    ("jasper-butte", "AP2.JSP.RVW", "LAP-GPS", "LiteAP GPS", "17", 17, "ap-ptmp", 5745, 40,  135, False, 18, 5),
    ("jasper-butte", "AP3.JSP.RVW", "R5AC-PRISM", "Rocket 5AC Prism", "AM-5G19-120", 19, "ap-ptmp", 5560, 40, 240, True, 22, 7),
    ("jasper-butte", "RBY.JSP.RVW", "AF60-LR", "airFiber 60 LR", "AF60-LR-60G", 38, "ap-ptp", 62640, 2160, 197, True, 24, 1),
    ("beryl-creek",  "AP1.BRL.RVW", "R5AC-PRISM", "Rocket 5AC Prism", "AM-5G19-120", 19, "ap-ptmp", 5745, 40,  90, False, 30, 6),
    ("beryl-creek",  "AP2.BRL.RVW", "LAP-120", "LiteAP AC", "16", 16, "ap-ptmp", 5680, 40, 280, True, 30, 5),  # co-channel with AP1.JSP.RVW
    ("beryl-creek",  "AP3.BRL.RVW", "Wave-AP-Micro", "Wave AP Micro", "WAVE-AP-MICRO-60G", 20, "ap-ptmp", 64800, 2160, 60, True, 28, 3),
    ("ruby-peak",    "AP1.RBY.RVW", "LTU-Rocket", "LTU Rocket", "AM-5G19-120", 19, "ap-ptmp", 5530, 80, 45, True, 15, 8),
    ("ruby-peak",    "AP2.RBY.RVW", "LAP-120", "LiteAP AC", "16", 16, "ap-ptmp", 5805, 20, 180, False, 15, 4),
    ("ruby-peak",    "JSP.RBY.RVW", "AF60-LR", "airFiber 60 LR", "AF60-LR-60G", 38, "ap-ptp", 62640, 2160, 17, True, 20, 1),
    ("opal-flats",   "AP1.OPL.RVW", "PS-5AC", "PrismStation 5AC", "Horn-5-60", 19, "ap-ptmp", 5745, 40, 310, True, 35, 5),  # co-channel with AP1.BRL.RVW
    ("opal-flats",   "AP2.OPL.RVW", "Wave-AP-Micro", "Wave AP Micro", "WAVE-AP-MICRO-60G", 20, "ap-ptmp", 64800, 2160, 250, True, 33, 2),  # co-channel with AP3.BRL.RVW
    ("garnet-ridge", "AP1.GRT.RVW", "LAP-GPS", "LiteAP GPS", "17", 17, "ap-ptmp", 5300, 40, 210, False, 12, 6),  # DFS channel
    ("garnet-ridge", "AP2.GRT.RVW", "IS-5AC", "ISO Station 5AC", "Horn-5-45", 19, "ap-ptmp", 5180, 40, 350, True, 12, 3),
]

STATION_MODELS = [
    ("NBE-5AC-Gen2", "NanoBeam 5AC", "NBE-5AC-G2", 19),
    ("Loco5AC", "NanoStation 5AC loco", "NANO-G2", 13),
    ("LBE-5AC-Gen2", "LiteBeam 5AC", "LBE-5AC-G2", 23),
]
STATION_MODELS_60 = [("Wave-Nano", "Wave Nano", "WAVE-NANO-60G", 27)]
FIRST = ["Cedar", "Juniper", "Willow", "Aspen", "Sage", "Pinion", "Dusty",
         "Quartz", "Copper", "Silver", "Marble", "Granite", "Cactus", "Yucca"]
SECOND = ["Ranch", "Farm", "Homestead", "Cabin", "House", "Acres", "Creek", "Flats"]


def destination(lat, lon, bearing, dist_m):
    R = 6371008.8
    delta, theta = dist_m / R, math.radians(bearing)
    phi1, lmb1 = math.radians(lat), math.radians(lon)
    phi2 = math.asin(math.sin(phi1) * math.cos(delta) + math.cos(phi1) * math.sin(delta) * math.cos(theta))
    lmb2 = lmb1 + math.atan2(math.sin(theta) * math.sin(delta) * math.cos(phi1),
                             math.cos(delta) - math.sin(phi1) * math.sin(phi2))
    return math.degrees(phi2), math.degrees(lmb2)


def device_stub(dev_id, name, model, model_name, dev_type, site_id, site_name,
                lat, lon, mode, freq, width, antenna, gain, tx_power, height,
                stations, note=None, ssid=None, ap_device=None, status="active"):
    return {
        "identification": {
            "id": dev_id, "name": name, "hostname": name, "model": model,
            "modelName": model_name, "type": dev_type, "category": "wireless",
            "vendor": "Ubiquiti", "authorized": True, "displayName": name,
            "site": {"id": site_id, "name": site_name, "type": "site", "status": "active"},
        },
        "overview": {
            "wirelessMode": mode, "frequency": freq, "channelWidth": width,
            "transmitPower": tx_power, "status": status,
            "antenna": {"builtIn": True, "gain": gain, "id": "1", "name": antenna},
            "stationsCount": stations, "signal": -55 - random.randint(0, 15),
        },
        "location": {
            "latitude": round(lat, 6), "longitude": round(lon, 6),
            "altitude": height, "elevation": None, "heading": None,
            "magneticHeading": None, "roll": None, "tilt": None,
        },
        "attributes": {"ssid": ssid or name, "apDevice": ap_device,
                       "country": "United States", "countryCode": 840},
        "meta": {"note": note, "alias": None, "maintenance": False},
        "features": {}, "firmware": {}, "mode": "bridge",
    }


def build_devices():
    devices = []
    used_names = set()
    for tower_key, ap_name, model, model_name, antenna, gain, mode, freq, width, \
            azimuth, has_note, height, n_sta in ACCESS_POINTS:
        tower = TOWERS[tower_key]
        ap_id = f"demo-{ap_name.lower().replace('.', '-')}"
        dev_type = ("wave" if model.startswith("Wave")
                    else "airFiber" if model.startswith(("AF60", "LTU"))
                    else "airMax")
        note = json.dumps({"azimuth": azimuth}) if has_note else None
        devices.append(device_stub(
            ap_id, ap_name, model, model_name, dev_type,
            f"demo-site-{tower_key}", tower["name"],
            tower["lat"], tower["lon"], mode, freq, width, antenna, gain,
            tx_power=20 if freq > 20000 else 24, height=height, stations=n_sta,
            note=note,
        ))
        # Subscriber stations fanned around the AP's azimuth
        pool = STATION_MODELS_60 if freq > 20000 else STATION_MODELS
        beam = 2.0 if mode == "ap-ptp" else 80.0
        for i in range(n_sta):
            s_model, s_model_name, s_antenna, s_gain = pool[i % len(pool)]
            bearing = azimuth + rng.uniform(-beam / 2, beam / 2)
            dist = rng.uniform(700, 2200 if freq > 20000 else 3800)
            s_lat, s_lon = destination(tower["lat"], tower["lon"], bearing, dist)
            while True:
                s_name = f"{random.choice(FIRST)}-{random.choice(SECOND)}"
                if s_name not in used_names:
                    used_names.add(s_name)
                    break
            s_type = "wave" if freq > 20000 else ("airFiber" if model.startswith("LTU") else "airMax")
            devices.append(device_stub(
                f"demo-sta-{s_name.lower()}", s_name, s_model, s_model_name,
                s_type, f"demo-client-{s_name.lower()}", s_name,
                s_lat, s_lon, "sta-ptp" if mode == "ap-ptp" else "sta-ptmp",
                freq, width, s_antenna, s_gain, tx_power=20, height=6, stations=1,
                ssid=ap_name,
                ap_device={"id": ap_id, "name": ap_name, "type": dev_type},
            ))
    return devices


def build_dem():
    import rasterio
    from rasterio.transform import from_origin

    res = 2 / 3600  # 2 arc-seconds
    half = 0.18
    west, north = CENTER_LON - half, CENTER_LAT + half
    n = int(2 * half / res)
    lats = north - (np.arange(n) + 0.5) * res
    lons = west + (np.arange(n) + 0.5) * res
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    # Gentle valley floor with broad rolling ridges.
    elev = 1800.0 + 90 * np.sin(lat_grid * 220) * np.cos(lon_grid * 180) \
        + 60 * np.sin(lon_grid * 340 + 2) + 40 * np.cos(lat_grid * 410 + 1)
    # Low-frequency random undulation (FFT-filtered noise, no scipy needed).
    noise = rng.standard_normal((n, n))
    fft = np.fft.rfft2(noise)
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.rfftfreq(n)[None, :]
    fft *= np.exp(-((fx ** 2 + fy ** 2) / (2 * 0.004 ** 2)))
    elev += 260 * np.real(np.fft.irfft2(fft, s=(n, n)))
    # A hill under each tower so viewsheds are interesting.
    for tower in TOWERS.values():
        d2 = (lat_grid - tower["lat"]) ** 2 + (lon_grid - tower["lon"]) ** 2
        elev += tower["bump"] * np.exp(-d2 / (2 * 0.006 ** 2))

    transform = from_origin(west, north, res, res)
    with rasterio.open(
        OUT_DEM, "w", driver="GTiff", height=n, width=n, count=1,
        dtype=np.float32, crs="EPSG:4326", transform=transform,
        compress="deflate", predictor=3,
    ) as dst:
        dst.write(elev.astype(np.float32), 1)
    print(f"Wrote {OUT_DEM} ({n}x{n}, {OUT_DEM.stat().st_size / 1e6:.1f} MB)")


def main():
    OUT_DEVICES.parent.mkdir(exist_ok=True)
    devices = build_devices()
    OUT_DEVICES.write_text(json.dumps(devices, indent=1))
    aps = sum(1 for d in devices if d["overview"]["wirelessMode"].startswith("ap"))
    print(f"Wrote {OUT_DEVICES}: {len(devices)} devices ({aps} APs)")
    build_dem()


if __name__ == "__main__":
    main()
