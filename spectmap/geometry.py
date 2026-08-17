"""Geodesic helpers and sector polygon construction (pure numpy, no geopy)."""

import math

import numpy as np

EARTH_RADIUS_M = 6371008.8


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = phi2 - phi1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial bearing from point 1 to point 2, degrees 0-360."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlmb = math.radians(lon2 - lon1)
    x = math.sin(dlmb) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlmb)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def destination(lat: float, lon: float, bearing: float, distance_m: float) -> tuple:
    """Great-circle destination point."""
    delta = distance_m / EARTH_RADIUS_M
    theta = math.radians(bearing)
    phi1 = math.radians(lat)
    lmb1 = math.radians(lon)
    phi2 = math.asin(
        math.sin(phi1) * math.cos(delta) + math.cos(phi1) * math.sin(delta) * math.cos(theta)
    )
    lmb2 = lmb1 + math.atan2(
        math.sin(theta) * math.sin(delta) * math.cos(phi1),
        math.cos(delta) - math.sin(phi1) * math.sin(phi2),
    )
    return (math.degrees(phi2), (math.degrees(lmb2) + 540.0) % 360.0 - 180.0)


def sector_polygon(lat: float, lon: float, azimuth: float, beamwidth: float,
                   range_m: float, steps: int = 40) -> list:
    """Polygon [(lat, lon), ...] for a directional sector; a full ring for
    omnidirectional antennas (beamwidth >= 360)."""
    if beamwidth >= 360:
        return [destination(lat, lon, b, range_m) for b in np.linspace(0, 360, 73)]
    half = beamwidth / 2.0
    points = [(lat, lon)]
    for angle in np.linspace(azimuth - half, azimuth + half, steps + 1):
        points.append(destination(lat, lon, angle % 360.0, range_m))
    points.append((lat, lon))
    return points


def circular_mean_bearing(bearings_deg: list) -> float:
    """Mean of compass bearings, handling wraparound."""
    x = sum(math.sin(math.radians(b)) for b in bearings_deg)
    y = sum(math.cos(math.radians(b)) for b in bearings_deg)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def angle_diff(a: float, b: float) -> float:
    """Smallest absolute difference between two bearings (0-180)."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def beam_centers_meet(ap_a, ap_b) -> bool:
    """True when the two APs' main-beam center lines actually meet: either
    one AP sits in the core of the other's beam (boresight hit), or the two
    center rays cross within both radios' ranges. Co-located radios always
    meet. This is the gate for high-severity conflicts — sectors whose edges
    merely brush each other stay low-concern.
    """
    dist = haversine_m(ap_a.latitude, ap_a.longitude, ap_b.latitude, ap_b.longitude)
    if dist < 50:
        return True

    def boresight_hits(src, dst, d) -> bool:
        if d > src.range_m:
            return False
        brg = bearing_deg(src.latitude, src.longitude, dst.latitude, dst.longitude)
        core = max(src.horizontal_beamwidth / 4.0, 3.0)
        return angle_diff(brg, src.azimuth) <= core

    if boresight_hits(ap_a, ap_b, dist) or boresight_hits(ap_b, ap_a, dist):
        return True

    # Do the center rays cross? Work in a local ENU frame centered on A.
    cos_lat = math.cos(math.radians(ap_a.latitude))
    xb = (ap_b.longitude - ap_a.longitude) * 111320.0 * cos_lat
    yb = (ap_b.latitude - ap_a.latitude) * 110540.0
    dax, day = math.sin(math.radians(ap_a.azimuth)), math.cos(math.radians(ap_a.azimuth))
    dbx, dby = math.sin(math.radians(ap_b.azimuth)), math.cos(math.radians(ap_b.azimuth))
    det = dbx * day - dax * dby
    if abs(det) < 1e-9:
        return False  # parallel rays; boresight test above already ran
    t = (dbx * yb - dby * xb) / det   # distance along A's ray
    s = (dax * yb - day * xb) / det   # distance along B's ray
    return 0.0 <= t <= ap_a.range_m and 0.0 <= s <= ap_b.range_m


def sectors_interact(ap_a, ap_b) -> bool:
    """True when two APs' sectors can plausibly hear each other.

    Interaction requires proximity plus at least one of them radiating
    toward the other within its horizontal beamwidth (padded for sidelobes).
    """
    dist = haversine_m(ap_a.latitude, ap_a.longitude, ap_b.latitude, ap_b.longitude)
    if dist < 50:  # co-located (same tower) always interacts
        return True
    if dist > ap_a.range_m + ap_b.range_m:
        return False

    def faces(src, dst) -> bool:
        brg = bearing_deg(src.latitude, src.longitude, dst.latitude, dst.longitude)
        pad = 20.0  # sidelobe allowance in degrees
        return angle_diff(brg, src.azimuth) <= src.horizontal_beamwidth / 2 + pad

    return faces(ap_a, ap_b) or faces(ap_b, ap_a)
