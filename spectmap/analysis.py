"""Frequency coordination analysis: channel overlap, interference risk,
channel planning, and RSSI impact prediction."""

import math
from typing import Dict, List, Optional, Set, Tuple

from .geometry import beam_centers_meet, haversine_m, sectors_interact
from .models import AccessPoint, band_segment_name, channel_label

# Candidate channel centers per band and width (US regulatory, simplified).
CHANNEL_CENTERS = {
    ("2.4", 20): [2412, 2437, 2462],
    ("5", 20): ([5180, 5200, 5220, 5240]
                + list(range(5260, 5321, 20)) + list(range(5500, 5721, 20))
                + [5745, 5765, 5785, 5805, 5825]),
    ("5", 40): [5190, 5230, 5270, 5310, 5510, 5550, 5590, 5630, 5670, 5710,
                5755, 5795],
    ("5", 80): [5210, 5290, 5530, 5610, 5690, 5775],
    ("5", 160): [5250, 5570],
    ("60", 2160): [58320 + 2160 * ch for ch in range(6)],
}

DFS_LOW, DFS_HIGH = 5250, 5725

# FCC EIRP limits in dBm by band segment: (point-to-multipoint, point-to-point)
EIRP_LIMITS = {
    "ISM 2.4": (36.0, 36.0),
    "U-NII-1": (36.0, 53.0),
    "U-NII-2A": (30.0, 30.0),
    "U-NII-2B": (30.0, 30.0),
    "U-NII-2C": (30.0, 30.0),
    "U-NII-3": (36.0, 53.0),
    "U-NII-4": (30.0, 30.0),
    "60 GHz": (43.0, 43.0),
}

RSSI_RISK_DBM = -75.0  # predicted weakest-station RSSI below this is flagged

# Specific atmospheric attenuation (oxygen + water vapor) in dB/km at sea
# level, ~ITU-R P.676. Dominated by the 60 GHz O2 resonance complex: moving a
# link from channel 4 (64.8 GHz, ~5 dB/km) to channel 1 (58.3 GHz, ~14 dB/km)
# costs ~9 dB *per kilometer* — far more than the FSPL shift.
ATMOSPHERIC_DB_PER_KM = [
    (2_400, 0.006), (6_000, 0.01), (24_000, 0.2),
    (57_000, 12.0), (58_000, 13.5), (59_000, 14.8), (60_000, 15.5),
    (61_000, 15.3), (62_000, 13.8), (63_000, 10.5), (64_000, 7.2),
    (65_000, 4.8), (66_000, 3.2), (67_000, 2.2), (68_000, 1.6),
    (69_000, 1.2), (70_000, 0.9), (71_000, 0.7),
]


def atmospheric_db_per_km(freq_mhz: float) -> float:
    """Linear interpolation over the attenuation table."""
    points = ATMOSPHERIC_DB_PER_KM
    if freq_mhz <= points[0][0]:
        return points[0][1]
    for (f1, g1), (f2, g2) in zip(points, points[1:]):
        if f1 <= freq_mhz <= f2:
            t = (freq_mhz - f1) / (f2 - f1)
            return g1 + t * (g2 - g1)
    return points[-1][1]


def is_dfs_center(freq: float, width: float) -> bool:
    return freq + width / 2 > DFS_LOW and freq - width / 2 < DFS_HIGH


def eirp_limit_dbm(freq_mhz: float, wireless_mode: str) -> Optional[float]:
    segment = band_segment_name(freq_mhz)
    limits = EIRP_LIMITS.get(segment)
    if not limits:
        return None
    return limits[1] if wireless_mode == "ap-ptp" else limits[0]


def predict_rssi_change(ap: AccessPoint, new_freq: float) -> Optional[dict]:
    """Predict station RSSI impact of moving an AP to new_freq.

    Three effects are modeled: the regulatory EIRP ceiling of the destination
    band segment (e.g. U-NII-3 → U-NII-2 forces a drop from 36 to 30 dBm
    EIRP), the free-space-path-loss shift with frequency, and the change in
    atmospheric (O2/H2O) absorption over each station's actual path length —
    decisive in the 60 GHz band, where absorption varies ~14× across the six
    channels. The radio's conducted setting is assumed unchanged — moving to
    a *higher* ceiling never predicts a gain, which keeps the estimate
    conservative.
    """
    if not ap.frequency:
        return None
    lim_cur = eirp_limit_dbm(ap.frequency, ap.wireless_mode)
    lim_new = eirp_limit_dbm(new_freq, ap.wireless_mode)
    if lim_cur is None or lim_new is None:
        return None

    if ap.tx_power is not None and ap.antenna_gain:
        current_eirp = ap.tx_power + ap.antenna_gain
    else:
        current_eirp = lim_cur  # assume the radio runs at the legal ceiling

    delta_eirp = min(current_eirp, lim_new) - min(current_eirp, lim_cur)
    delta_fspl = -20.0 * math.log10(new_freq / ap.frequency)
    delta_gamma = atmospheric_db_per_km(new_freq) - atmospheric_db_per_km(ap.frequency)
    base_delta = delta_eirp + delta_fspl

    # Per-station prediction: atmospheric change scales with path length.
    distances_km = [
        haversine_m(ap.latitude, ap.longitude, lat, lon) / 1000.0
        for lat, lon in ap.station_coords
    ]
    pairs = [
        (signal, distances_km[i] if i < len(distances_km) else 0.0)
        for i, signal in enumerate(ap.station_signals)
        if signal is not None
    ]

    result = {
        "eirp_limit_current": lim_cur,
        "eirp_limit_new": lim_new,
        "atm_delta_db_per_km": round(delta_gamma, 2),
        "avg_current": ap.rssi_avg,
        "weakest_current": ap.rssi_min,
        "avg_predicted": None,
        "weakest_predicted": None,
    }
    if pairs:
        predicted = [s + base_delta - delta_gamma * d for s, d in pairs]
        current = [s for s, _ in pairs]
        result["avg_predicted"] = round(sum(predicted) / len(predicted), 1)
        result["weakest_predicted"] = round(min(predicted), 1)
        result["delta_db"] = round(
            sum(predicted) / len(predicted) - sum(current) / len(current), 1)
    else:
        result["delta_db"] = round(base_delta, 1)

    result["at_risk"] = (
        result["weakest_predicted"] is not None
        and result["weakest_predicted"] < RSSI_RISK_DBM
        and result["weakest_current"] is not None
        and result["weakest_predicted"] < result["weakest_current"]
    )
    return result


def _survives_move(ap: AccessPoint, new_freq: float) -> bool:
    """A candidate channel is survivable when it doesn't drag the AP's
    weakest station below the risk floor (stations already below the floor
    just must not get worse). No station data -> no veto."""
    prediction = predict_rssi_change(ap, new_freq)
    if not prediction or prediction["weakest_predicted"] is None:
        return True
    if prediction["weakest_predicted"] >= RSSI_RISK_DBM:
        return True
    weakest_current = prediction["weakest_current"]
    return weakest_current is not None and prediction["weakest_predicted"] >= weakest_current


def freq_overlap_mhz(ap_a: AccessPoint, ap_b: AccessPoint) -> float:
    """MHz of spectral overlap between two APs' occupied channels."""
    range_a, range_b = ap_a.freq_range, ap_b.freq_range
    if not range_a or not range_b:
        return 0.0
    return max(0.0, min(range_a[1], range_b[1]) - max(range_a[0], range_b[0]))


def ack_key(id_a: str, id_b: str) -> str:
    """Order-independent key identifying a conflict pair."""
    return "|".join(sorted([id_a, id_b]))


def find_conflicts(access_points: List[AccessPoint],
                   acked: Optional[Set[str]] = None) -> List[dict]:
    """Pairs of APs occupying overlapping spectrum whose sectors interact.

    Severity is gated on the beam-center geometry: sectors whose edges merely
    brush each other are a nuisance, not a crisis.
      high   — co-channel (>= 50% of the narrower channel overlaps) AND the
               main-beam center lines actually meet
      medium — centers meet with partial overlap, or co-channel at close
               range without center contact
      low    — everything else that still overlaps spectrally
    """
    conflicts = []
    for i, ap_a in enumerate(access_points):
        for ap_b in access_points[i + 1:]:
            if not ap_a.frequency or not ap_b.frequency:
                continue
            # Same PtP link's two ends legitimately share a channel.
            if ap_a.wireless_mode == "ap-ptp" and ap_b.wireless_mode == "ap-ptp":
                continue
            overlap = freq_overlap_mhz(ap_a, ap_b)
            if overlap <= 0:
                continue
            if not sectors_interact(ap_a, ap_b):
                continue

            distance = haversine_m(ap_a.latitude, ap_a.longitude,
                                   ap_b.latitude, ap_b.longitude)
            narrower = min(ap_a.channel_width or 20, ap_b.channel_width or 20)
            co_channel = overlap >= narrower * 0.5
            close = distance < min(ap_a.range_m, ap_b.range_m)
            centers_meet = beam_centers_meet(ap_a, ap_b)

            if centers_meet:
                severity = "high" if co_channel else "medium"
            elif co_channel and close:
                severity = "medium"
            else:
                severity = "low"

            conflicts.append({
                "ap_a": {"id": ap_a.id, "name": ap_a.name},
                "ap_b": {"id": ap_b.id, "name": ap_b.name},
                "overlap_mhz": round(overlap, 1),
                "distance_m": round(distance),
                "severity": severity,
                "band": ap_a.band,
                "freq_a": ap_a.frequency,
                "freq_b": ap_b.frequency,
                "width_a": ap_a.channel_width,
                "width_b": ap_b.channel_width,
                "centers_meet": centers_meet,
                "acknowledged": ack_key(ap_a.id, ap_b.id) in (acked or set()),
            })

    severity_rank = {"high": 0, "medium": 1, "low": 2}
    conflicts.sort(key=lambda c: (c["acknowledged"],
                                  severity_rank[c["severity"]], -c["overlap_mhz"]))
    return conflicts


def interference_graph(access_points: List[AccessPoint]) -> Dict[str, Set[str]]:
    """Adjacency: APs whose sectors interact geometrically (any frequency)."""
    graph: Dict[str, Set[str]] = {ap.id: set() for ap in access_points}
    for i, ap_a in enumerate(access_points):
        for ap_b in access_points[i + 1:]:
            if ap_a.band != ap_b.band:
                continue
            if ap_a.wireless_mode == "ap-ptp" and ap_b.wireless_mode == "ap-ptp":
                continue
            if sectors_interact(ap_a, ap_b):
                graph[ap_a.id].add(ap_b.id)
                graph[ap_b.id].add(ap_a.id)
    return graph


def _pair_penalty(freq_a: float, width_a: float, freq_b: float, width_b: float,
                  distance_m: float) -> float:
    """Cost of two interacting APs on the given channels: spectral overlap
    weighted up when the pair is close."""
    overlap = max(0.0, min(freq_a + width_a / 2, freq_b + width_b / 2)
                  - max(freq_a - width_a / 2, freq_b - width_b / 2))
    if overlap <= 0:
        return 0.0
    proximity = 2.0 if distance_m < 2000 else 1.0
    return overlap * proximity


def plan_channels(access_points: List[AccessPoint],
                  avoid_dfs: bool = False) -> dict:
    """Greedy channel plan over the interference graph.

    Visits APs in descending order of interference degree and, for each,
    picks the candidate center (at its current width) that minimizes total
    penalty against already-assigned neighbors — preferring the current
    channel on ties so the suggested diff stays minimal.
    """
    by_id = {ap.id: ap for ap in access_points}
    graph = interference_graph(access_points)
    order = sorted(
        (ap for ap in access_points if ap.frequency and ap.channel_width),
        key=lambda ap: (-len(graph[ap.id]), ap.name),
    )

    assigned: Dict[str, float] = {}
    changes = []
    penalty_before_total = 0.0
    penalty_after_total = 0.0

    for ap in order:
        candidates = CHANNEL_CENTERS.get((ap.band, ap.channel_width))
        if not candidates:
            assigned[ap.id] = ap.frequency
            continue
        if avoid_dfs and ap.band == "5":
            non_dfs = [c for c in candidates
                       if not is_dfs_center(c, ap.channel_width)]
            candidates = non_dfs or candidates
        # Never suggest a channel the AP's weakest station wouldn't survive
        # (EIRP ceiling + atmospheric absorption over its real path length).
        survivable = [c for c in candidates if _survives_move(ap, c)]
        candidates = survivable or [ap.frequency]

        def total_penalty(freq: float) -> float:
            cost = 0.0
            for other_id in graph[ap.id]:
                if other_id not in assigned:
                    continue
                other = by_id[other_id]
                cost += _pair_penalty(
                    freq, ap.channel_width, assigned[other_id],
                    other.channel_width or 20,
                    haversine_m(ap.latitude, ap.longitude,
                                other.latitude, other.longitude))
            return cost

        current_cost = total_penalty(ap.frequency)
        best = min(candidates, key=lambda c: (total_penalty(c), c != ap.frequency))
        best_cost = total_penalty(best)
        if best_cost >= current_cost and (not avoid_dfs or not ap.is_dfs):
            best, best_cost = ap.frequency, current_cost

        assigned[ap.id] = best
        penalty_before_total += current_cost
        penalty_after_total += best_cost
        if best != ap.frequency:
            changes.append({
                "id": ap.id,
                "name": ap.name,
                "band": ap.band,
                "width": ap.channel_width,
                "current_freq": ap.frequency,
                "current_channel": ap.channel,
                "suggested_freq": best,
                "suggested_channel": channel_label(best, ap.channel_width),
                "suggested_is_dfs": is_dfs_center(best, ap.channel_width),
                "penalty_delta": round(best_cost - current_cost, 1),
                "rssi": predict_rssi_change(ap, best),
            })

    # Evaluate resulting conflict count with the suggested plan applied.
    planned = []
    for ap in access_points:
        if ap.id in assigned and assigned[ap.id] != ap.frequency:
            from dataclasses import replace
            planned.append(replace(ap, frequency=assigned[ap.id]))
        else:
            planned.append(ap)
    conflicts_before = [c for c in find_conflicts(access_points) if not c["acknowledged"]]
    conflicts_after = [c for c in find_conflicts(planned) if not c["acknowledged"]]

    return {
        "changes": changes,
        "conflicts_before": len(conflicts_before),
        "conflicts_after": len(conflicts_after),
        "avoid_dfs": avoid_dfs,
    }
