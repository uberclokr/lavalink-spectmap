"""Domain model for an infrastructure access point radio."""

from dataclasses import dataclass, field, asdict
from typing import Optional

# (name, low MHz, high MHz) — regulatory band segments used for grouping/coloring
BAND_SEGMENTS = [
    ("ISM 2.4", 2400, 2500),
    ("U-NII-1", 5150, 5250),
    ("U-NII-2A", 5250, 5350),
    ("U-NII-2B", 5350, 5470),
    ("U-NII-2C", 5470, 5725),
    ("U-NII-3", 5725, 5850),
    ("U-NII-4", 5850, 5925),
    ("U-NII-5+", 5925, 7125),
    ("24 GHz", 24000, 24500),
    ("60 GHz", 57000, 71000),
]


def band_group(frequency_mhz: float) -> str:
    """Coarse band bucket used for map layers: '2.4', '5', '6', '24', '60'."""
    if frequency_mhz < 3000:
        return "2.4"
    if frequency_mhz < 5925:
        return "5"
    if frequency_mhz < 7200:
        return "6"
    if frequency_mhz < 30000:
        return "24"
    return "60"


def band_segment_name(frequency_mhz: float) -> Optional[str]:
    for name, low, high in BAND_SEGMENTS:
        if low <= frequency_mhz < high:
            return name
    return None


def channel_label(frequency_mhz: float, channel_width_mhz: float) -> Optional[str]:
    """Human channel identifier. 5 GHz channels follow (f-5000)/5; 60 GHz
    channels are numbered 1-6 at 2160 MHz spacing starting at 58320."""
    if 5000 < frequency_mhz < 6000:
        ch = (frequency_mhz - 5000) / 5
        return str(int(ch)) if ch == int(ch) else f"{ch:.1f}"
    if 2400 <= frequency_mhz <= 2500:
        ch = (frequency_mhz - 2407) / 5
        return str(int(ch)) if ch == int(ch) else None
    if 57000 <= frequency_mhz <= 71000:
        ch = (frequency_mhz - 58320) / 2160 + 1
        return str(int(ch)) if ch == int(ch) else None
    return None


# Default (horizontal°, vertical°) beamwidths matched by substring against
# "<model> <antenna>" lowercased — most specific fragments first.
MODEL_BEAMWIDTHS = [
    # antenna-specific (connectorized radios)
    ("amo-5g10", (360.0, 12.0)),
    ("amo-5g13", (360.0, 7.0)),
    ("am-5g19-120", (120.0, 7.0)),
    ("am-5g20-90", (90.0, 7.0)),
    ("am-m-v5g", (90.0, 7.0)),      # Titanium sector, adjustable 60-120°
    ("horn-5-30", (30.0, 30.0)),
    ("horn-5-45", (45.0, 45.0)),
    ("horn-5-60", (60.0, 60.0)),
    ("horn-5-90", (90.0, 90.0)),
    # model-specific
    ("lap-gps", (90.0, 20.0)),
    ("lap-120", (120.0, 6.0)),
    ("ltu-rocket", (90.0, 7.0)),
    ("ltu-lite", (60.0, 60.0)),
    ("wave-ap-micro", (90.0, 30.0)),
    ("wave-ap", (30.0, 30.0)),
    ("wave-lr", (30.0, 30.0)),
    ("wave-pro", (2.0, 2.0)),
    ("wave-nano", (2.0, 2.0)),
    ("af60", (2.0, 2.0)),
    ("gbe", (2.0, 2.0)),
    ("powerbeam", (8.0, 8.0)),
    ("pbe-", (8.0, 8.0)),
    ("nanobeam", (16.0, 16.0)),
    ("nbe-", (16.0, 16.0)),
    ("nanostation", (45.0, 45.0)),
    ("loco5ac", (45.0, 45.0)),
    ("ns-5ac", (45.0, 45.0)),
    ("litebeam", (10.0, 10.0)),
    ("lbe-", (10.0, 10.0)),
    ("is-5ac", (45.0, 45.0)),
    ("ps-5ac", (45.0, 45.0)),
    ("prismstation", (45.0, 45.0)),
    ("rocket", (90.0, 7.0)),
    ("r5ac", (90.0, 7.0)),
    ("rp-5ac", (90.0, 7.0)),
]

MODEL_RANGES_M = [
    ("amo-5g10", 1500.0),
    ("amo-5g13", 3000.0),
    ("am-5g19-120", 4000.0),
    ("am-m-v5g", 4000.0),
    ("lap-gps", 3000.0),
    ("lap-120", 5000.0),
    ("ltu-rocket", 8000.0),
    ("ltu-lite", 3000.0),
    ("wave-ap-micro", 3000.0),
    ("wave-ap", 5000.0),
    ("wave-lr", 8000.0),
    ("wave-pro", 15000.0),
    ("wave-nano", 8000.0),
    ("af60-lr", 12000.0),
    ("af60-xr", 12000.0),
    ("af60", 2000.0),
    ("gbe-plus", 1500.0),
    ("gbe", 800.0),
    ("is-5ac", 3000.0),
    ("ps-5ac", 5000.0),
    ("prismstation", 5000.0),
    ("nbe-", 5000.0),
    ("loco5ac", 2000.0),
    ("ns-5ac", 2000.0),
    ("rocket", 6000.0),
    ("r5ac", 6000.0),
    ("rp-5ac", 6000.0),
]


@dataclass
class AccessPoint:
    """An infrastructure AP (PtMP sector or PtP master) rendered on the map."""

    id: str
    name: str
    model: str
    model_name: str
    device_type: str            # airMax | airFiber | wave
    site_id: Optional[str]
    site_name: Optional[str]
    latitude: float
    longitude: float
    azimuth: float              # degrees true north
    azimuth_source: str         # compass | note | stations | default
    downtilt: float             # degrees below horizon
    frequency: Optional[float]  # center MHz
    channel_width: Optional[float]  # MHz
    height_agl: float           # meters above ground level
    wireless_mode: str          # ap-ptmp | ap-ptp
    ssid: Optional[str] = None
    tx_power: Optional[float] = None
    antenna_name: Optional[str] = None
    antenna_gain: Optional[float] = None
    stations_count: int = 0
    status: str = "unknown"
    station_coords: list = field(default_factory=list)   # [(lat, lon), ...]
    station_signals: list = field(default_factory=list)  # [dBm or None, ...]
    tilt_known: bool = False
    beamwidth_h: Optional[float] = None
    beamwidth_v: Optional[float] = None

    @property
    def band(self) -> Optional[str]:
        return band_group(self.frequency) if self.frequency else None

    @property
    def band_segment(self) -> Optional[str]:
        return band_segment_name(self.frequency) if self.frequency else None

    @property
    def channel(self) -> Optional[str]:
        if self.frequency and self.channel_width:
            return channel_label(self.frequency, self.channel_width)
        return None

    @property
    def freq_range(self) -> Optional[tuple]:
        """Occupied spectrum (low, high) in MHz."""
        if self.frequency and self.channel_width:
            half = self.channel_width / 2
            return (self.frequency - half, self.frequency + half)
        return None

    @property
    def is_dfs(self) -> bool:
        """True when any part of the channel sits in the U-NII-2 DFS range
        (5250-5725 MHz)."""
        r = self.freq_range
        return bool(r and r[1] > 5250 and r[0] < 5725)

    def _lookup(self, table, default):
        key = f"{self.model} {self.antenna_name or ''}".lower()
        for fragment, value in table:
            if fragment in key:
                return value
        return default

    @property
    def horizontal_beamwidth(self) -> float:
        if self.beamwidth_h:
            return self.beamwidth_h
        return self._lookup(MODEL_BEAMWIDTHS, (60.0, 15.0))[0]

    @property
    def vertical_beamwidth(self) -> float:
        if self.beamwidth_v:
            return self.beamwidth_v
        return self._lookup(MODEL_BEAMWIDTHS, (60.0, 15.0))[1]

    @property
    def range_m(self) -> float:
        base = self._lookup(MODEL_RANGES_M, 5000.0)
        if self.station_coords:
            from .geometry import haversine_m
            farthest = max(
                haversine_m(self.latitude, self.longitude, lat, lon)
                for lat, lon in self.station_coords
            )
            if not self.tilt_known:
                # No tilt data: the farthest known station is the best
                # evidence of real reach — trust it over the model default.
                return min(max(farthest * 1.15, 500.0), 20000.0)
            # With tilt data, keep the model reach but never draw a sector
            # shorter than the farthest real subscriber.
            return max(base, min(farthest * 1.15, 20000.0))
        return base

    @property
    def rssi_avg(self) -> Optional[float]:
        signals = [s for s in self.station_signals if s is not None]
        return round(sum(signals) / len(signals), 1) if signals else None

    @property
    def rssi_min(self) -> Optional[float]:
        signals = [s for s in self.station_signals if s is not None]
        return min(signals) if signals else None

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(
            band=self.band,
            band_segment=self.band_segment,
            channel=self.channel,
            freq_low=self.freq_range[0] if self.freq_range else None,
            freq_high=self.freq_range[1] if self.freq_range else None,
            beamwidth=self.horizontal_beamwidth,
            range_m=self.range_m,
            is_dfs=self.is_dfs,
            rssi_avg=self.rssi_avg,
            rssi_min=self.rssi_min,
        )
        return d
