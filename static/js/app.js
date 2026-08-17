/* SpectMap frontend — Leaflet map + spectrum coordination UI */
"use strict";

const state = {
  status: null,
  aps: [],            // feature properties, keyed access below
  features: [],       // raw GeoJSON features
  conflicts: [],
  conflictAPs: new Map(),   // ap id -> worst severity
  layers: {},         // band -> L.LayerGroup
  polygons: {},       // ap id -> L.Polygon
  markers: {},        // ap id -> L.CircleMarker (site dot)
  activeBands: new Set(),
  selected: null,
  viewsheds: {},      // ap id -> L.ImageOverlay
  stationLayer: null,
  conflictLine: null,
  spectrumBand: "5",
  search: "",
  whatif: {},          // ap id -> {frequency?, channel_width?, azimuth?}
  autoTimer: null,
};

const BAND_LABELS = { "2.4": "2.4 GHz", "5": "5 GHz", "6": "6 GHz", "24": "24 GHz", "60": "60 GHz" };
const BAND_CHIP_COLORS = { "2.4": "#3fb950", "5": "#58a6ff", "6": "#bc8cff", "24": "#d29922", "60": "#f778ba" };
const UNII_SEGMENTS = [
  ["U-NII-1", 5150, 5250], ["U-NII-2A", 5250, 5350], ["U-NII-2B", 5350, 5470],
  ["U-NII-2C", 5470, 5725], ["U-NII-3", 5725, 5850], ["U-NII-4", 5850, 5925],
];

/* ---------- color mapping ---------- */
function freqColor(props) {
  const f = props.frequency;
  if (!f) return "#6e7681";
  if (props.band === "5" || props.band === "6") {
    const t = Math.min(Math.max((f - 5150) / (5950 - 5150), 0), 1);
    return `hsl(${Math.round(280 - 280 * t)}, 75%, 55%)`;
  }
  if (props.band === "2.4") {
    const t = Math.min(Math.max((f - 2400) / 100, 0), 1);
    return `hsl(${Math.round(120 + 60 * t)}, 65%, 50%)`;
  }
  if (props.band === "60") {
    const palette = ["#e6194b", "#f58231", "#ffe119", "#3cb44b", "#42d4f4", "#911eb4"];
    const ch = Math.round((f - 58320) / 2160);
    return palette[((ch % 6) + 6) % 6];
  }
  return "#d29922";
}

/* ---------- map setup ---------- */
const map = L.map("map", { zoomControl: false, preferCanvas: false });
L.control.zoom({ position: "bottomright" }).addTo(map);

const basemaps = {
  Dark: L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", {
    attribution: "&copy; OpenStreetMap &copy; CARTO", maxZoom: 20 }),
  Light: L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", {
    attribution: "&copy; OpenStreetMap &copy; CARTO", maxZoom: 20 }),
  Topo: L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenTopoMap (CC-BY-SA)", maxZoom: 17 }),
  Satellite: L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
    attribution: "Tiles &copy; Esri", maxZoom: 19 }),
};
basemaps.Dark.addTo(map);

const BasemapControl = L.Control.extend({
  onAdd() {
    const div = L.DomUtil.create("div", "basemap-control leaflet-bar");
    Object.keys(basemaps).forEach((name) => {
      const btn = L.DomUtil.create("button", name === "Dark" ? "active" : "", div);
      btn.textContent = name;
      btn.onclick = () => {
        Object.values(basemaps).forEach((l) => map.removeLayer(l));
        basemaps[name].addTo(map);
        div.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
      };
    });
    L.DomEvent.disableClickPropagation(div);
    return div;
  },
});
new BasemapControl({ position: "bottomright" }).addTo(map);

/* ---------- data loading ---------- */
async function loadAll(refresh = false) {
  const btn = document.getElementById("refresh-btn");
  btn.classList.add("spinning");
  try {
    const [status, geo, conflicts] = await Promise.all([
      fetch("/api/status").then((r) => r.json()),
      fetch(`/api/aps${refresh ? "?refresh=1" : ""}`).then((r) => r.json()),
      fetch("/api/conflicts").then((r) => r.json()),
    ]);
    state.status = status;
    state.features = geo.features;
    state.aps = geo.features.map((f) => f.properties);
    state.conflicts = conflicts;
    state.whatif = {};
    updateWhatifBanner();
    rebuildConflictIndex();

    document.getElementById("subtitle").textContent =
      status.source === "uisp"
        ? `live · ${new URL(status.uisp_url).host}`
        : status.source === "demo"
          ? "demo network (fictional data)"
          : "snapshot mode";

    if (state.activeBands.size === 0) {
      const bands = new Set(state.aps.map((a) => a.band).filter(Boolean));
      bands.forEach((b) => state.activeBands.add(b));
    }

    renderAll();
    if (!refresh) fitToNetwork();
    if (refresh) toast("Data refreshed");
  } catch (err) {
    toast(`Failed to load data: ${err.message}`);
    console.error(err);
  } finally {
    btn.classList.remove("spinning");
  }
}

function fitToNetwork() {
  const mapCfg = state.status.map || {};
  if (mapCfg.center_lat != null && mapCfg.center_lon != null) {
    map.setView([mapCfg.center_lat, mapCfg.center_lon], mapCfg.zoom || 12);
    return;
  }
  // Fit to the main cluster: remote out-of-region sites (e.g. a single AP in
  // another state) shouldn't zoom the map out to the whole country.
  const pts = state.aps.map((a) => [a.latitude, a.longitude]);
  if (!pts.length) { map.setView([39, -98], 4); return; }
  const median = (arr) => arr.slice().sort((x, y) => x - y)[Math.floor(arr.length / 2)];
  const mLat = median(pts.map((p) => p[0]));
  const mLon = median(pts.map((p) => p[1]));
  const core = pts.filter(([lat, lon]) =>
    Math.abs(lat - mLat) < 2 && Math.abs(lon - mLon) < 2);
  map.fitBounds(L.latLngBounds(core.length ? core : pts).pad(0.15));
}

/* ---------- rendering ---------- */
function renderAll() {
  renderStats();
  renderBandChips();
  renderSectors();
  renderApList();
  renderConflictList();
  renderSpectrum();
}

function rebuildConflictIndex() {
  state.conflictAPs.clear();
  const rank = { high: 3, medium: 2, low: 1 };
  state.conflicts.forEach((c) => {
    if (c.acknowledged) return;
    [c.ap_a.id, c.ap_b.id].forEach((id) => {
      const prev = state.conflictAPs.get(id);
      if (!prev || rank[c.severity] > rank[prev]) state.conflictAPs.set(id, c.severity);
    });
  });
}

function renderStats() {
  const bySev = { high: 0, medium: 0, low: 0 };
  state.conflicts.forEach((c) => { if (!c.acknowledged) bySev[c.severity]++; });
  document.getElementById("stat-aps").textContent = state.aps.length;
  document.getElementById("stat-high").textContent = bySev.high;
  document.getElementById("stat-med").textContent = bySev.medium;
  document.getElementById("stat-low").textContent = bySev.low;
  const badge = document.getElementById("conflict-badge");
  badge.textContent = bySev.high + bySev.medium || "";
}

function renderBandChips() {
  const counts = {};
  state.aps.forEach((a) => { if (a.band) counts[a.band] = (counts[a.band] || 0) + 1; });
  const el = document.getElementById("band-chips");
  el.innerHTML = "";
  Object.keys(counts).sort((a, b) => parseFloat(a) - parseFloat(b)).forEach((band) => {
    const chip = document.createElement("div");
    chip.className = "chip" + (state.activeBands.has(band) ? " active" : "");
    if (state.activeBands.has(band)) chip.style.background = BAND_CHIP_COLORS[band] || "#555";
    chip.innerHTML = `${BAND_LABELS[band] || band}<span class="count">${counts[band]}</span>`;
    chip.onclick = () => {
      state.activeBands.has(band) ? state.activeBands.delete(band) : state.activeBands.add(band);
      renderAll();
    };
    el.appendChild(chip);
  });
}

function apVisible(props) {
  if (!state.activeBands.has(props.band)) return false;
  if (state.search) {
    const q = state.search.toLowerCase();
    const hay = `${props.name} ${props.site_name || ""} ${props.ssid || ""} ${props.channel || ""} ${props.frequency || ""} ${props.model_name}`.toLowerCase();
    if (!hay.includes(q)) return false;
  }
  return true;
}

function renderSectors() {
  Object.values(state.layers).forEach((g) => map.removeLayer(g));
  state.layers = {}; state.polygons = {}; state.markers = {};

  state.features.forEach((feature) => {
    const props = feature.properties;
    if (!apVisible(props)) return;
    const band = props.band || "other";
    if (!state.layers[band]) state.layers[band] = L.layerGroup().addTo(map);

    const color = freqColor(props);
    const inactive = props.status !== "active";
    const coords = feature.geometry.coordinates[0].map(([lon, lat]) => [lat, lon]);
    const poly = L.polygon(coords, {
      color,
      weight: state.conflictAPs.get(props.id) === "high" ? 2.5 : 1.5,
      fillColor: color,
      fillOpacity: inactive ? 0.06 : 0.18,
      opacity: inactive ? 0.4 : 0.9,
      dashArray: inactive ? "4 4" : null,
    });
    poly.on("click", () => selectAp(props.id));
    poly.bindPopup(() => popupHtml(props), { maxWidth: 320 });
    poly.addTo(state.layers[band]);
    state.polygons[props.id] = poly;

    const marker = L.circleMarker([props.latitude, props.longitude], {
      radius: 4.5, color: "#fff", weight: 1.5, fillColor: color, fillOpacity: 1,
    });
    marker.on("click", () => selectAp(props.id));
    marker.addTo(state.layers[band]);
    state.markers[props.id] = marker;
  });
}

function popupHtml(props) {
  const uisp = state.status.uisp_url;
  const nameHtml = uisp
    ? `<a href="${uisp}/nms/devices#id=${props.id}&panelType=device-panel" target="_blank" rel="noopener">${props.name}</a>`
    : props.name;
  const chan = props.channel ? ` (ch ${props.channel})` : "";
  const dfs = props.is_dfs ? `<span class="dfs-badge">DFS</span>` : "";
  const sev = state.conflictAPs.get(props.id);
  const rows = [
    ["Status", `<span class="dot ${props.status}"></span>${props.status}`],
    ["Frequency", props.frequency ? `${props.frequency} MHz${chan}${dfs}` : "—"],
    ["Width", props.channel_width ? `${props.channel_width} MHz` : "—"],
    ["Band", props.band_segment || "—"],
    ["Azimuth", `${Math.round(props.azimuth)}°<span class="azimuth-src">${props.azimuth_source}</span>`],
    ["Height", `${props.height_agl.toFixed(0)} m AGL`],
    ["TX power", props.tx_power != null ? `${props.tx_power} dBm` : "—"],
    ["Antenna", `${props.antenna_name || "—"}${props.antenna_gain ? ` · ${props.antenna_gain} dBi` : ""}`],
    ["Stations", props.stations_count],
    ["RSSI", props.rssi_avg != null
      ? `${props.rssi_avg} dBm avg · ${props.rssi_min} dBm weakest`
      : "—"],
    ["SSID", props.ssid || "—"],
  ];
  if (sev) rows.push(["Conflicts", `<span class="sev-badge ${sev}" style="float:none">${sev}</span>`]);
  const buttons = [];
  if (state.status.terrain) {
    buttons.push(`<button class="btn ${state.viewsheds[props.id] ? "on" : ""}"
      onclick="toggleViewshed('${props.id}', this)">
      ${state.viewsheds[props.id] ? "Hide viewshed" : "Show viewshed"}</button>`);
    if (props.wireless_mode === "ap-ptp" && (props.station_coords || []).length) {
      buttons.push(`<button class="btn" onclick="showProfile('${props.id}')">Path profile</button>`);
    }
  }
  const wi = state.whatif[props.id] || {};
  const whatifForm = `
    <div class="whatif-form">
      <div><label>Freq MHz</label>
        <input id="wi-freq-${props.id}" type="number" step="5" value="${wi.frequency ?? props.frequency ?? ""}"></div>
      <div><label>Width</label>
        <input id="wi-width-${props.id}" type="number" step="20" value="${wi.channel_width ?? props.channel_width ?? ""}"></div>
      <div><label>Azimuth °</label>
        <input id="wi-az-${props.id}" type="number" step="5" value="${wi.azimuth ?? Math.round(props.azimuth)}"></div>
      <button class="btn" onclick="applyWhatifFromPopup('${props.id}')">What-if</button>
    </div>`;
  return `<div class="popup">
    <h3>${nameHtml}</h3>
    <div class="model">${props.model_name} · ${props.wireless_mode.toUpperCase()}</div>
    <table>${rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("")}</table>
    ${buttons.join(" ")}
    ${whatifForm}
  </div>`;
}

function renderApList() {
  const el = document.getElementById("ap-list");
  el.innerHTML = "";
  const visible = state.aps.filter(apVisible)
    .sort((a, b) => (a.site_name || "").localeCompare(b.site_name || "") || a.name.localeCompare(b.name));
  if (!visible.length) {
    el.innerHTML = `<div class="empty-note">No access points match.</div>`;
    return;
  }
  let currentSite = null;
  visible.forEach((props) => {
    if (props.site_name !== currentSite) {
      currentSite = props.site_name;
      const h = document.createElement("div");
      h.className = "site-group-header";
      h.textContent = currentSite || "No site";
      el.appendChild(h);
    }
    const item = document.createElement("div");
    item.className = "ap-item" + (state.selected === props.id ? " selected" : "");
    item.dataset.apId = props.id;
    const chan = props.channel ? `ch ${props.channel}` : "";
    item.innerHTML = `
      <div class="ap-swatch" style="background:${freqColor(props)}"></div>
      <div class="info">
        <div class="name"><span class="dot ${props.status}"></span>${props.name}</div>
        <div class="meta">${props.model_name} · ${Math.round(props.azimuth)}° · ${chan}</div>
      </div>
      <div class="right">
        <div class="freq">${props.frequency ? props.frequency : "—"}</div>
        <div class="stations">${props.stations_count} sta</div>
      </div>`;
    item.onclick = () => selectAp(props.id, true);
    el.appendChild(item);
  });
}

function renderConflictList() {
  const el = document.getElementById("conflict-list");
  el.innerHTML = "";
  if (!state.conflicts.length) {
    el.innerHTML = `<div class="empty-note">🎉 No channel conflicts detected.<br>Your spectrum plan is clean.</div>`;
    return;
  }
  const active = state.conflicts.filter((c) => !c.acknowledged);
  const acked = state.conflicts.filter((c) => c.acknowledged);

  const addCard = (c) => {
    const card = document.createElement("div");
    card.className = `conflict-card ${c.severity}${c.acknowledged ? " acked" : ""}`;
    const km = (c.distance_m / 1000).toFixed(1);
    const centerTag = c.centers_meet
      ? `<span class="center-tag hit" title="The main-beam center lines of these APs meet">beam-center hit</span>`
      : `<span class="center-tag" title="Only the sector edges overlap — beam centers do not meet">edge overlap</span>`;
    card.innerHTML = `
      <span class="sev-badge ${c.severity}">${c.severity}</span>
      <button class="ack-btn">${c.acknowledged ? "unack" : "✓ ack"}</button>
      <div class="pair">${c.ap_a.name}<span class="vs">×</span>${c.ap_b.name}</div>
      <div class="details">${c.overlap_mhz} MHz overlap · ${c.freq_a}/${c.width_a} vs ${c.freq_b}/${c.width_b} · ${km} km apart · ${centerTag}</div>`;
    card.querySelector(".ack-btn").onclick = (e) => {
      e.stopPropagation();
      toggleAck(c);
    };
    card.onclick = () => showConflict(c);
    el.appendChild(card);
  };

  if (!active.length) {
    el.innerHTML = `<div class="empty-note">🎉 No unacknowledged conflicts.</div>`;
  }
  active.forEach(addCard);
  if (acked.length) {
    const header = document.createElement("div");
    header.className = "acked-header";
    header.textContent = `Acknowledged (${acked.length})`;
    el.appendChild(header);
    acked.forEach(addCard);
  }
}

async function toggleAck(conflict) {
  try {
    await fetch("/api/acks", {
      method: conflict.acknowledged ? "DELETE" : "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ap_a: conflict.ap_a.id, ap_b: conflict.ap_b.id }),
    });
    conflict.acknowledged = !conflict.acknowledged;
    rebuildConflictIndex();
    renderStats();
    renderConflictList();
    renderSectors();
    renderSpectrum();
    toast(conflict.acknowledged ? "Conflict acknowledged" : "Acknowledgment removed");
  } catch (err) {
    toast("Failed to update acknowledgment");
  }
}

function showConflict(c) {
  const a = state.aps.find((p) => p.id === c.ap_a.id);
  const b = state.aps.find((p) => p.id === c.ap_b.id);
  if (!a || !b) return;
  if (state.conflictLine) map.removeLayer(state.conflictLine);
  state.conflictLine = L.polyline(
    [[a.latitude, a.longitude], [b.latitude, b.longitude]],
    { color: "#f85149", weight: 2, dashArray: "6 6" }
  ).addTo(map);
  map.fitBounds(L.latLngBounds([[a.latitude, a.longitude], [b.latitude, b.longitude]]).pad(0.4));
  [c.ap_a.id, c.ap_b.id].forEach((id) => {
    const poly = state.polygons[id];
    if (poly) poly.setStyle({ weight: 3.5 });
  });
  setTimeout(() => {
    if (state.conflictLine) { map.removeLayer(state.conflictLine); state.conflictLine = null; }
    [c.ap_a.id, c.ap_b.id].forEach((id) => {
      const poly = state.polygons[id];
      if (poly) poly.setStyle({ weight: 1.5 });
    });
  }, 6000);
}

/* ---------- selection ---------- */
function selectAp(id, fly = false) {
  state.selected = id;
  const props = state.aps.find((p) => p.id === id);
  if (!props) return;

  document.querySelectorAll(".ap-item").forEach((el) =>
    el.classList.toggle("selected", el.dataset.apId === id));
  const listEl = document.querySelector(`.ap-item[data-ap-id="${id}"]`);
  if (listEl) listEl.scrollIntoView({ block: "nearest", behavior: "smooth" });

  document.querySelectorAll(".spec-block").forEach((el) =>
    el.classList.toggle("selected", el.dataset.apId === id));

  const poly = state.polygons[id];
  if (fly) {
    map.flyTo([props.latitude, props.longitude], Math.max(map.getZoom(), 14), { duration: 0.6 });
    if (poly) map.once("moveend", () => poly.openPopup());
  } else if (poly) {
    poly.openPopup();
  }

  // show this AP's subscriber stations
  if (state.stationLayer) map.removeLayer(state.stationLayer);
  state.stationLayer = L.layerGroup(
    (props.station_coords || []).map(([lat, lon]) =>
      L.circleMarker([lat, lon], { radius: 3, color: freqColor(props), weight: 1, fillOpacity: 0.9 }))
  ).addTo(map);
}

/* ---------- viewshed ---------- */
window.toggleViewshed = async function (id, btn) {
  if (state.viewsheds[id]) {
    map.removeLayer(state.viewsheds[id]);
    delete state.viewsheds[id];
    if (btn) { btn.textContent = "Show viewshed"; btn.classList.remove("on"); }
    return;
  }
  if (btn) btn.textContent = "Computing…";
  try {
    const meta = await fetch(`/api/viewshed/${id}?meta=1`).then((r) => {
      if (!r.ok) throw new Error("viewshed unavailable");
      return r.json();
    });
    const overlay = L.imageOverlay(meta.url, meta.bounds, { opacity: 0.85 });
    overlay.addTo(map);
    state.viewsheds[id] = overlay;
    if (btn) { btn.textContent = "Hide viewshed"; btn.classList.add("on"); }
  } catch (err) {
    toast("Viewshed unavailable for this AP");
    if (btn) btn.textContent = "Show viewshed";
  }
};

/* ---------- spectrum chart ---------- */
function renderSpectrum() {
  const el = document.getElementById("spectrum-chart");
  el.innerHTML = "";
  const band = state.spectrumBand;
  const aps = state.aps
    .filter((a) => a.band === band && a.freq_low != null && apVisible(a))
    .sort((a, b) => a.freq_low - b.freq_low);

  const ranges = { "2.4": [2400, 2500], "5": [5150, 5950], "60": [57000, 70500] };
  const [lo, hi] = ranges[band] || [0, 1];
  const pct = (f) => ((f - lo) / (hi - lo)) * 100;

  if (band === "5") {
    const strip = document.createElement("div");
    strip.className = "unii-strip";
    UNII_SEGMENTS.forEach(([name, s, e]) => {
      const seg = document.createElement("div");
      seg.className = "unii-seg";
      seg.style.left = `${pct(s)}%`;
      seg.style.width = `${pct(e) - pct(s)}%`;
      seg.textContent = name;
      strip.appendChild(seg);
    });
    el.appendChild(strip);
  }

  const axis = document.createElement("div");
  axis.className = "spec-axis";
  const tickStep = band === "60" ? 2160 : band === "5" ? 100 : 20;
  const tickStart = band === "60" ? 58320 : lo;
  for (let f = tickStart; f <= hi; f += tickStep) {
    const tick = document.createElement("div");
    tick.className = "tick";
    tick.style.left = `${pct(f)}%`;
    tick.textContent = band === "60" ? `ch${Math.round((f - 58320) / 2160) + 1}` : f;
    axis.appendChild(tick);
  }
  el.appendChild(axis);

  // lane assignment: greedy interval scheduling
  const lanes = [];
  const laneOf = new Map();
  aps.forEach((ap) => {
    let lane = lanes.findIndex((end) => ap.freq_low >= end - 0.01);
    if (lane === -1) { lane = lanes.length; lanes.push(0); }
    lanes[lane] = ap.freq_high;
    laneOf.set(ap.id, lane);
  });

  const laneWrap = document.createElement("div");
  laneWrap.className = "spec-lanes";
  laneWrap.style.height = `${lanes.length * 27 + 4}px`;
  if (band === "5") {
    const dfsRegion = document.createElement("div");
    dfsRegion.className = "dfs-region";
    dfsRegion.style.left = `${pct(5250)}%`;
    dfsRegion.style.width = `${pct(5725) - pct(5250)}%`;
    dfsRegion.title = "DFS — radar detection required (U-NII-2)";
    laneWrap.appendChild(dfsRegion);
  }
  aps.forEach((ap) => {
    const block = document.createElement("div");
    const sev = state.conflictAPs.get(ap.id);
    block.className = "spec-block" + (sev === "high" || sev === "medium" ? " conflict" : "")
      + (state.selected === ap.id ? " selected" : "");
    block.dataset.apId = ap.id;
    block.style.left = `${pct(ap.freq_low)}%`;
    block.style.width = `${Math.max(pct(ap.freq_high) - pct(ap.freq_low), 0.5)}%`;
    block.style.top = `${laneOf.get(ap.id) * 27}px`;
    block.style.background = freqColor(ap);
    block.textContent = ap.name;
    block.title = `${ap.name} — ${ap.frequency} MHz / ${ap.channel_width} MHz${ap.channel ? ` (ch ${ap.channel})` : ""}`;
    block.onclick = () => selectAp(ap.id, true);
    laneWrap.appendChild(block);
  });
  el.appendChild(laneWrap);

  if (!aps.length) {
    const note = document.createElement("div");
    note.className = "spec-band-note";
    note.textContent = "No access points in this band (or filtered out).";
    el.appendChild(note);
  }
}

/* ---------- UI wiring ---------- */
document.getElementById("refresh-btn").onclick = () => loadAll(true);

document.getElementById("search").addEventListener("input", (e) => {
  state.search = e.target.value.trim();
  renderSectors();
  renderApList();
  renderSpectrum();
});

document.querySelectorAll("#tabs .tab").forEach((tab) => {
  tab.onclick = () => {
    document.querySelectorAll("#tabs .tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    document.getElementById(tab.dataset.tab === "aps" ? "ap-list" : "conflict-list").classList.add("active");
  };
});

document.getElementById("spectrum-handle").onclick = (e) => {
  if (e.target.closest("#spectrum-band-tabs")) return;
  const drawer = document.getElementById("spectrum-drawer");
  drawer.classList.toggle("collapsed");
  const title = drawer.querySelector(".drawer-title");
  title.textContent = (drawer.classList.contains("collapsed") ? "▲" : "▼") + " Spectrum Occupancy";
};

document.querySelectorAll("#spectrum-band-tabs button").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll("#spectrum-band-tabs button").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.spectrumBand = btn.dataset.band;
    document.getElementById("spectrum-drawer").classList.remove("collapsed");
    renderSpectrum();
  };
});

let toastTimer = null;
function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
}

/* ---------- modal ---------- */
function openModal(title, bodyEl) {
  document.getElementById("modal-title").textContent = title;
  const body = document.getElementById("modal-body");
  body.innerHTML = "";
  body.appendChild(bodyEl);
  document.getElementById("modal-overlay").hidden = false;
}
function closeModal() { document.getElementById("modal-overlay").hidden = true; }
document.getElementById("modal-close").onclick = closeModal;
document.getElementById("modal-overlay").onclick = (e) => {
  if (e.target.id === "modal-overlay") closeModal();
};

/* ---------- what-if mode ---------- */
function updateWhatifBanner() {
  const n = Object.keys(state.whatif).length;
  document.getElementById("whatif-banner").hidden = n === 0;
  document.getElementById("whatif-count").textContent = n;
}

async function applyWhatif() {
  try {
    const res = await fetch("/api/whatif", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ overrides: state.whatif }),
    });
    const data = await res.json();
    state.conflicts = data.conflicts;
    for (const [id, patch] of Object.entries(data.aps)) {
      const feature = state.features.find((f) => f.properties.id === id);
      if (!feature) continue;
      Object.assign(feature.properties, {
        frequency: patch.frequency,
        channel_width: patch.channel_width,
        azimuth: patch.azimuth,
        channel: patch.channel,
        freq_low: patch.freq_low,
        freq_high: patch.freq_high,
        is_dfs: patch.is_dfs,
        azimuth_source: "what-if",
      });
      feature.geometry.coordinates = [patch.polygon];
    }
    rebuildConflictIndex();
    renderAll();
    updateWhatifBanner();
    const active = state.conflicts.filter((c) => !c.acknowledged).length;
    toast(`What-if applied — ${active} active conflict(s)`);
  } catch (err) {
    toast("What-if evaluation failed");
    console.error(err);
  }
}

window.applyWhatifFromPopup = function (id) {
  const freq = parseFloat(document.getElementById(`wi-freq-${id}`).value);
  const width = parseFloat(document.getElementById(`wi-width-${id}`).value);
  const azimuth = parseFloat(document.getElementById(`wi-az-${id}`).value);
  const override = {};
  if (!Number.isNaN(freq)) override.frequency = freq;
  if (!Number.isNaN(width)) override.channel_width = width;
  if (!Number.isNaN(azimuth)) override.azimuth = azimuth;
  state.whatif[id] = override;
  map.closePopup();
  applyWhatif();
};

document.getElementById("whatif-reset").onclick = () => {
  state.whatif = {};
  loadAll(true);
};

/* ---------- channel planner ---------- */
async function showPlanner(avoidDfs = false) {
  const wrap = document.createElement("div");
  wrap.innerHTML = `<div class="empty-note">Computing plan…</div>`;
  openModal("Channel planner", wrap);
  try {
    const plan = await fetch(`/api/plan${avoidDfs ? "?avoid_dfs=1" : ""}`).then((r) => r.json());
    wrap.innerHTML = "";

    const controls = document.createElement("div");
    controls.className = "plan-controls";
    controls.innerHTML = `
      <label><input type="checkbox" id="plan-dfs" ${avoidDfs ? "checked" : ""}> Avoid DFS channels</label>`;
    controls.querySelector("#plan-dfs").onchange = (e) => showPlanner(e.target.checked);
    wrap.appendChild(controls);

    const summary = document.createElement("div");
    summary.className = "plan-summary";
    const improved = plan.conflicts_after < plan.conflicts_before;
    summary.innerHTML = `
      <span>Active conflicts: <span class="delta">${plan.conflicts_before}</span>
      → <span class="delta ${improved ? "good" : ""}">${plan.conflicts_after}</span></span>
      <span>${plan.changes.length} channel change(s) suggested</span>`;
    wrap.appendChild(summary);

    if (!plan.changes.length) {
      const note = document.createElement("div");
      note.className = "empty-note";
      note.textContent = "No beneficial changes found — the current plan is already optimal under these constraints.";
      wrap.appendChild(note);
      return;
    }

    const table = document.createElement("table");
    table.className = "plan-table";
    table.innerHTML = `<thead><tr>
      <th>Access point</th><th>Current</th><th></th><th>Suggested</th><th>Width</th>
      <th title="Predicted station RSSI (avg / weakest) after the change, from EIRP limits, path loss, and atmospheric O2/H2O absorption over each station's path">Predicted RSSI</th>
    </tr></thead>`;
    const tbody = document.createElement("tbody");
    plan.changes.forEach((ch) => {
      const tr = document.createElement("tr");
      let rssiCell = `<span class="rssi-na">no station data</span>`;
      const r = ch.rssi;
      if (r && r.avg_current != null) {
        const cls = r.at_risk ? "rssi-risk" : r.delta_db < 0 ? "rssi-drop" : "rssi-ok";
        const delta = r.delta_db > 0 ? `+${r.delta_db}` : r.delta_db;
        rssiCell = `<span class="${cls}">
            avg ${r.avg_current} → ${r.avg_predicted} ·
            weakest ${r.weakest_current} → ${r.weakest_predicted} dBm
            (${delta} dB)${r.at_risk ? " ⚠" : ""}</span>`;
      } else if (r && r.delta_db !== 0) {
        const delta = r.delta_db > 0 ? `+${r.delta_db}` : r.delta_db;
        rssiCell = `<span class="${r.delta_db < 0 ? "rssi-drop" : "rssi-ok"}">${delta} dB (no station data)</span>`;
      }
      tr.innerHTML = `
        <td>${ch.name}</td>
        <td>${ch.current_freq} MHz${ch.current_channel ? ` (ch ${ch.current_channel})` : ""}</td>
        <td class="arrow">→</td>
        <td class="new-freq">${ch.suggested_freq} MHz${ch.suggested_channel ? ` (ch ${ch.suggested_channel})` : ""}
          ${ch.suggested_is_dfs ? '<span class="dfs-badge">DFS</span>' : ""}</td>
        <td>${ch.width} MHz</td>
        <td>${rssiCell}</td>`;
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    wrap.appendChild(table);

    if (plan.changes.some((ch) => ch.rssi && ch.rssi.at_risk)) {
      const warn = document.createElement("div");
      warn.className = "plan-warning";
      warn.textContent = "⚠ Some changes move APs into a band segment with a lower EIRP ceiling and are predicted to push their weakest station below -75 dBm. Review those APs before adopting.";
      wrap.appendChild(warn);
    }

    const actions = document.createElement("div");
    actions.style.marginTop = "16px";
    actions.style.display = "flex";
    actions.style.gap = "10px";
    const tryBtn = document.createElement("button");
    tryBtn.className = "btn-primary";
    tryBtn.textContent = "Preview in what-if mode";
    tryBtn.onclick = () => {
      plan.changes.forEach((ch) => {
        state.whatif[ch.id] = { ...(state.whatif[ch.id] || {}), frequency: ch.suggested_freq };
      });
      closeModal();
      applyWhatif();
    };
    const note = document.createElement("span");
    note.style.cssText = "font-size:11.5px;color:var(--text-dim);align-self:center";
    note.textContent = "Preview never writes to UISP — apply changes on your radios manually.";
    actions.append(tryBtn, note);
    wrap.appendChild(actions);
  } catch (err) {
    wrap.innerHTML = `<div class="empty-note">Planner failed: ${err.message}</div>`;
  }
}
document.getElementById("plan-btn").onclick = () => showPlanner();

/* ---------- PtP path profile ---------- */
window.showProfile = async function (id) {
  const props = state.aps.find((p) => p.id === id);
  if (!props || !(props.station_coords || []).length) return;
  const [sLat, sLon] = props.station_coords[0];
  const wrap = document.createElement("div");
  wrap.innerHTML = `<div class="empty-note">Loading terrain profile…</div>`;
  openModal(`Path profile — ${props.name}`, wrap);
  try {
    const q = new URLSearchParams({
      lat1: props.latitude, lon1: props.longitude,
      lat2: sLat, lon2: sLon, freq: props.frequency || 5700,
    });
    const profile = await fetch(`/api/profile?${q}`).then((r) => {
      if (!r.ok) throw new Error("outside DEM coverage");
      return r.json();
    });
    wrap.innerHTML = "";
    const canvas = document.createElement("canvas");
    canvas.id = "profile-canvas";
    wrap.appendChild(canvas);
    const meta = document.createElement("div");
    meta.className = "profile-meta";
    wrap.appendChild(meta);
    drawProfile(canvas, meta, profile, props.height_agl, 6.0);
  } catch (err) {
    wrap.innerHTML = `<div class="empty-note">Profile unavailable: ${err.message}</div>`;
  }
};

function drawProfile(canvas, metaEl, profile, txHeight, rxHeight) {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth || 700, H = 300;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const dist = profile.distance_m;
  const total = profile.total_m;
  // Effective terrain = ground + earth bulge (4/3 earth model)
  const terrain = profile.elevation_m.map((e, i) => e + profile.bulge_m[i]);
  const losStart = profile.elevation_m[0] + txHeight;
  const losEnd = profile.elevation_m[terrain.length - 1] + rxHeight;
  const los = dist.map((d) => losStart + (losEnd - losStart) * (d / total));
  const fresnelLow = los.map((y, i) => y - profile.fresnel_m[i]);

  const allY = terrain.concat(los, fresnelLow);
  const yMin = Math.min(...allY) - 15, yMax = Math.max(...allY) + 15;
  const px = (d) => 44 + (d / total) * (W - 56);
  const py = (y) => 8 + (1 - (y - yMin) / (yMax - yMin)) * (H - 40);

  ctx.clearRect(0, 0, W, H);
  // Fresnel zone (filled between los and fresnelLow, mirrored above)
  ctx.beginPath();
  dist.forEach((d, i) => i ? ctx.lineTo(px(d), py(los[i] + profile.fresnel_m[i])) : ctx.moveTo(px(d), py(los[i])));
  for (let i = dist.length - 1; i >= 0; i--) ctx.lineTo(px(dist[i]), py(fresnelLow[i]));
  ctx.closePath();
  ctx.fillStyle = "rgba(88, 166, 255, 0.12)";
  ctx.fill();
  // Terrain
  ctx.beginPath();
  ctx.moveTo(px(0), py(terrain[0]));
  dist.forEach((d, i) => ctx.lineTo(px(d), py(terrain[i])));
  ctx.lineTo(px(total), H - 32); ctx.lineTo(px(0), H - 32);
  ctx.closePath();
  ctx.fillStyle = "#2c3a2e";
  ctx.fill();
  ctx.strokeStyle = "#3fb950";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  dist.forEach((d, i) => i ? ctx.lineTo(px(d), py(terrain[i])) : ctx.moveTo(px(d), py(terrain[i])));
  ctx.stroke();
  // LOS line
  ctx.strokeStyle = "#58a6ff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(px(0), py(los[0]));
  ctx.lineTo(px(total), py(los[los.length - 1]));
  ctx.stroke();
  // Endpoints
  ctx.fillStyle = "#e6edf3";
  ctx.font = "11px sans-serif";
  ctx.fillText("AP", px(0) - 14, py(los[0]) - 6);
  ctx.fillText("CPE", px(total) - 8, py(los[los.length - 1]) - 6);
  // Axes labels
  ctx.fillStyle = "#8b949e";
  ctx.font = "10px sans-serif";
  for (let i = 0; i <= 4; i++) {
    const d = (total * i) / 4;
    ctx.fillText(`${(d / 1000).toFixed(1)} km`, px(d) - 12, H - 16);
  }
  ctx.fillText(`${Math.round(yMax)} m`, 4, 16);
  ctx.fillText(`${Math.round(yMin)} m`, 4, H - 36);

  // Clearance verdict: worst LOS margin vs 60% of first Fresnel zone
  let worst = Infinity, worstIdx = 0;
  dist.forEach((d, i) => {
    const margin = los[i] - terrain[i] - 0.6 * profile.fresnel_m[i];
    if (margin < worst) { worst = margin; worstIdx = i; }
  });
  const losClear = Math.min(...dist.map((d, i) => los[i] - terrain[i]));
  metaEl.innerHTML = `
    <span>Length <b>${(total / 1000).toFixed(2)} km</b></span>
    <span>Frequency <b>${profile.freq_mhz} MHz</b></span>
    <span>LOS ${losClear > 0 ? '<b class="good">clear</b>' : '<b class="bad">blocked</b>'}</span>
    <span>0.6×Fresnel ${worst > 0 ? '<b class="good">clear</b>' : `<b class="bad">intruded (${Math.abs(worst).toFixed(0)} m at ${(dist[worstIdx] / 1000).toFixed(1)} km)</b>`}</span>`;
  if (worst <= 0 || losClear <= 0) {
    ctx.fillStyle = "rgba(248,81,73,0.9)";
    ctx.beginPath();
    ctx.arc(px(dist[worstIdx]), py(terrain[worstIdx]), 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

/* ---------- export & auto-refresh ---------- */
document.getElementById("export-btn").onclick = () => {
  window.open("/api/export/channels.csv", "_blank");
};

document.getElementById("auto-btn").onclick = (e) => {
  const btn = e.currentTarget;
  if (state.autoTimer) {
    clearInterval(state.autoTimer);
    state.autoTimer = null;
    btn.classList.remove("on");
    toast("Auto-refresh off");
  } else {
    state.autoTimer = setInterval(() => loadAll(true), 60_000);
    btn.classList.add("on");
    toast("Auto-refresh every 60 s");
  }
};

/* ---------- lookup demand heat layer (website serviceability checks) ---------- */
const heatLayer = L.layerGroup();
const HEAT_COLORS = { clear: "#22c55e", marginal: "#3b82f6",
                      obstructed: "#ef4444", out_of_range: "#9ca3af",
                      unknown: "#eab308" };
document.getElementById("heat-btn").onclick = async (e) => {
  const btn = e.currentTarget;
  if (map.hasLayer(heatLayer)) {
    map.removeLayer(heatLayer);
    btn.classList.remove("on");
    return;
  }
  const points = await fetch("/api/lookup-heat").then((r) => r.json()).catch(() => []);
  heatLayer.clearLayers();
  for (const p of points) {
    L.circleMarker([p.lat, p.lon], {
      radius: Math.min(4 + Math.sqrt(p.n) * 2, 14),
      color: HEAT_COLORS[p.verdict] || HEAT_COLORS.unknown,
      weight: 1.5, fillOpacity: 0.45,
    }).bindTooltip(`${p.n} lookup${p.n > 1 ? "s" : ""} · last verdict: ${p.verdict}`)
      .addTo(heatLayer);
  }
  heatLayer.addTo(map);
  btn.classList.add("on");
  toast(points.length ? `${points.length} lookup locations` : "No lookups logged yet");
};

loadAll();
