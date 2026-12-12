"""
OV-GeoAI-v3 60 FPS Theme-Aware Leaflet.js Time-Lapse & What-If Simulator Map
=============================================================================
Replaces sluggish, dark-hardcoded Plotly scatter_map animations with a true
60 FPS HTML5 Canvas + Leaflet.js animator sharing the EXACT same 6 Free
Zero-API-Key Thailand Basemaps, Theme Styling (Medical Light / SOC Dark),
Location Search, Reset Zoom, and Calibrated 0-100 Public Risk Scale as the
Page 1 Live Risk Map (`zoom_map.py`).

Supports all 3 Simulation Modes:
  1. Operational Outbreak Wave (Day +1 -> Day +90, synced to active AI model)
  2. CMIP6 Climate Range-Shift Time-Lapse (2020 -> 2150, 3-GCM Ensemble)
  3. Interactive What-If Simulator (Baseline -> Shock with in-map Absolute vs
     Delta Risk toggle + animated Centroid Migration arrow)
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import streamlit.components.v1 as components


def render_timelapse_leaflet_map(
    keyframes: list[dict[str, Any]],
    mode_title: str,
    metric_label: str = "Composite OV Risk",
    dark_mode: bool = False,
    height: int = 620,
    lang: str = "en",
    enable_delta_toggle: bool = False,
    default_delta_mode: bool = False,
    show_centroid_vector: bool = True,
    autoplay: bool = False,
    duration_sec: float = 9.0,
) -> None:
    """
    Render a smooth 60 FPS interpolated Leaflet.js time-lapse map.

    `keyframes`: ordered list of dicts, each:
      {
        "label": "DAY +7" | "2050" | "Simulated Shock (100%)",
        "sublabel": "Optional short context",
        "is_extrap": False,
        "points": [
          {
            "id": "Khon Kaen", "name": "Khon Kaen", "region": "Northeast",
            "lat": 16.43, "lon": 102.82, "val": 0.542, "delta": 0.012,
            "temp": 29.1, "fish": 0.61, "human": 0.58, "bsg": 0.62, "bf": 0.21,
            "n_tam": 198, "dom": "Bsg"
          }, ...
        ]
      }
    """
    if not keyframes or not keyframes[0].get("points"):
        return

    pts0 = keyframes[0]["points"]
    init_lat = float(np.mean([p["lat"] for p in pts0]))
    init_lon = float(np.mean([p["lon"] for p in pts0]))

    # Theme palette (100% synchronized with Medical Clinical Light / SOC Bio-Defense Dark)
    default_layer_var = "esriDark" if dark_mode else "esriTopo"
    hud_bg = "rgba(15,23,42,0.93)" if dark_mode else "rgba(255,255,255,0.96)"
    hud_fg = "#f1f5f9" if dark_mode else "#0f172a"
    hud_muted = "#94a3b8" if dark_mode else "#475569"
    hud_border = "rgba(56,189,248,0.34)" if dark_mode else "#cbd5e1"
    ctrl_bg = "#0f172a" if dark_mode else "#ffffff"
    btn_bg = "#1e293b" if dark_mode else "#f8fafc"
    btn_hover = "#0284c7"
    accent = "#00e5ff" if dark_mode else "#0284c7"
    wrap_border = "rgba(56,189,248,0.28)" if dark_mode else "#cbd5e1"
    shadow = "0 6px 20px rgba(0,0,0,0.38)" if dark_mode else "0 4px 16px rgba(15,23,42,0.10)"

    kf_json = json.dumps(keyframes, ensure_ascii=False)
    total_h = height + 78  # Map + integrated sleek playback control deck

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8"/>
      <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
      <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
      <style>
        * {{ box-sizing: border-box; }}
        html, body {{
          margin:0; padding:0; width:100%; height:{total_h}px;
          font-family:'Segoe UI',Inter,system-ui,sans-serif;
          background:transparent; overflow:hidden;
        }}
        .shell {{
          width:100%; height:100%; border-radius:12px; overflow:hidden;
          border:1px solid {wrap_border}; box-shadow:{shadow};
          display:flex; flex-direction:column; background:{ctrl_bg};
        }}
        .map-stage {{ position:relative; flex:1; min-height:0; width:100%; }}
        #map {{ width:100%; height:100%; }}

        /* Search Bar (identical to Page 1 Live Risk Map) */
        .search-wrap {{
          position:absolute; top:12px; left:58px; z-index:1001;
          width:295px; max-width:calc(100vw - 440px);
        }}
        .search-row {{
          display:flex; background:{hud_bg}; border:1px solid {hud_border};
          border-radius:9px; box-shadow:0 4px 14px rgba(0,0,0,0.14); overflow:hidden;
        }}
        .search-input {{
          flex:1; border:none; outline:none; padding:7px 11px; font-size:12px;
          background:transparent; color:{hud_fg}; font-family:inherit;
        }}
        .search-go {{
          border:none; background:#0284c7; color:#ffffff; padding:0 12px;
          font-weight:700; font-size:12px; cursor:pointer;
        }}
        .search-go:hover {{ background:#0369a1; }}
        .search-results {{
          margin-top:4px; background:{hud_bg}; color:{hud_fg}; border:1px solid {hud_border};
          border-radius:9px; box-shadow:0 6px 18px rgba(0,0,0,0.18);
          max-height:200px; overflow-y:auto; display:none;
        }}
        .search-item {{
          padding:6px 11px; font-size:12px; cursor:pointer;
          border-bottom:1px solid rgba(148,163,184,0.18);
        }}
        .search-item:hover {{ background:rgba(2,132,199,0.14); }}
        .search-sub {{ font-size:10.5px; opacity:0.72; }}

        /* Live Telemetry HUD (Top-Right) */
        .hud-box {{
          position:absolute; top:12px; right:12px; z-index:1000;
          background:{hud_bg}; color:{hud_fg}; border:1px solid {hud_border};
          border-radius:10px; padding:10px 14px; font-size:12px;
          box-shadow:0 4px 14px rgba(0,0,0,0.14); min-width:270px; max-width:345px;
        }}
        .hud-top {{ display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:4px; }}
        .hud-badge {{
          display:inline-block; padding:3px 9px; border-radius:6px;
          background:#0284c7; color:#ffffff; font-weight:800; font-size:11.5px;
          letter-spacing:0.03em;
        }}
        .hud-badge.extrap {{ background:#d97706; }}
        .reset-btn {{
          padding:3px 9px; border-radius:6px; border:1px solid {hud_border};
          background:{btn_bg}; color:{hud_fg}; font-weight:700; font-size:11px;
          cursor:pointer; transition:all 0.15s ease;
        }}
        .reset-btn:hover {{ background:{btn_hover}; color:#ffffff; border-color:{btn_hover}; }}
        .hud-title {{ font-weight:700; font-size:12px; color:{hud_fg}; margin-bottom:3px; }}
        .hud-metrics {{
          display:grid; grid-template-columns:1fr 1fr; gap:4px 10px;
          font-size:11.5px; color:{hud_muted}; margin-top:4px; padding-top:5px;
          border-top:1px dashed {hud_border};
        }}
        .hud-metrics b {{ color:{hud_fg}; }}

        /* Legend Box (Bottom-Left of Map Stage) */
        .legend-box {{
          position:absolute; bottom:14px; left:12px; z-index:1000;
          background:{hud_bg}; color:{hud_fg}; border:1px solid {hud_border};
          border-radius:10px; padding:7px 12px; font-size:11.5px;
          box-shadow:0 4px 12px rgba(0,0,0,0.12); display:flex; gap:11px; align-items:center; flex-wrap:wrap;
        }}
        .dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; vertical-align:middle; }}

        /* Reset Control on Leaflet Top-Left */
        .leaflet-control-reset {{
          background:#ffffff; width:34px; height:34px; line-height:32px;
          text-align:center; font-size:17px; font-weight:700; color:#0f172a;
          cursor:pointer; border-radius:4px; box-shadow:0 1px 5px rgba(0,0,0,0.35);
          border:none; display:block;
        }}
        .leaflet-control-reset:hover {{ background:#f1f5f9; color:#0284c7; }}

        .leaflet-tooltip {{
          background:{hud_bg}; color:{hud_fg}; border:1px solid {hud_border};
          border-radius:10px; padding:9px 12px; font-size:12px; line-height:1.46;
          box-shadow:0 6px 20px rgba(0,0,0,0.18);
        }}
        .tt-sec {{ margin-top:5px; padding-top:4px; border-top:1px dashed {hud_border}; font-size:11.5px; }}

        /* Integrated 60 FPS Playback Control Deck */
        .deck {{
          height:74px; padding:10px 16px; background:{ctrl_bg}; color:{hud_fg};
          border-top:1px solid {hud_border};
          display:flex; align-items:center; gap:12px; flex-wrap:nowrap;
        }}
        .deck-btn {{
          border:1px solid {hud_border}; background:{btn_bg}; color:{hud_fg};
          border-radius:8px; padding:7px 13px; font-size:12.5px; font-weight:700;
          cursor:pointer; white-space:nowrap; transition:all 0.15s ease;
        }}
        .deck-btn:hover {{ background:{btn_hover}; color:#ffffff; border-color:{btn_hover}; }}
        .deck-btn.primary {{ background:#0284c7; color:#ffffff; border-color:#0284c7; }}
        .deck-btn.primary:hover {{ background:#0369a1; }}
        .deck-btn.active-mode {{ background:#e11d48; color:#ffffff; border-color:#e11d48; }}
        .speed-sel {{
          border:1px solid {hud_border}; background:{btn_bg}; color:{hud_fg};
          border-radius:8px; padding:6px 8px; font-size:12px; font-weight:700; cursor:pointer;
        }}
        .slider-col {{ flex:1; display:flex; flex-direction:column; gap:3px; min-width:140px; }}
        .slider-top {{ display:flex; justify-content:space-between; font-size:11.5px; color:{hud_muted}; font-weight:600; }}
        .slider-top b {{ color:{hud_fg}; }}
        input[type=range].tl-slider {{
          width:100%; accent-color:#0284c7; cursor:pointer; height:6px;
        }}
        .ticks-row {{ display:flex; justify-content:space-between; font-size:10px; color:{hud_muted}; }}
      </style>
    </head>
    <body>
      <div class="shell">
        <div class="map-stage">
          <div id="map"></div>
          <div class="search-wrap">
            <div class="search-row">
              <input id="loc-search" class="search-input" type="text" placeholder="🔍 Search Province, Dam/Wetland (TH/EN)..."/>
              <button id="loc-go" class="search-go" type="button">Go</button>
            </div>
            <div id="loc-results" class="search-results"></div>
          </div>

          <div class="hud-box">
            <div class="hud-top">
              <span class="hud-badge" id="frame-badge">FRAME</span>
              <button class="reset-btn" id="btn-reset-zoom" title="Reset Map View">↺ Reset Zoom</button>
            </div>
            <div class="hud-title">{mode_title}</div>
            <div style="font-size:11px; color:{hud_muted};" id="frame-sub">60 FPS Smooth Canvas · {metric_label}</div>
            <div class="hud-metrics">
              <div>Mean Risk: <b id="hud-mean">--</b></div>
              <div>Public Index: <b id="hud-pub">--/100</b></div>
              <div>Warning/Crit: <b id="hud-elev">--</b></div>
              <div>Centroid Shift: <b id="hud-shift">0.0 km</b></div>
            </div>
          </div>

          <div class="legend-box" id="legend-box"></div>
        </div>

        <div class="deck">
          <button class="deck-btn primary" id="btn-play" type="button">▶ Play</button>
          <button class="deck-btn" id="btn-restart" type="button" title="Jump to Start">⏮</button>
          <select class="speed-sel" id="speed-sel" title="Playback Speed">
            <option value="0.5">0.5×</option>
            <option value="1" selected>1×</option>
            <option value="2">2×</option>
            <option value="4">4×</option>
          </select>
          {('<button class="deck-btn" id="btn-delta-mode" type="button" title="Toggle Absolute Risk vs Delta Change">Δ View: Absolute</button>' if enable_delta_toggle else '')}
          <div class="slider-col">
            <div class="slider-top">
              <span id="slider-left">Start</span>
              <b id="slider-cur">--</b>
              <span id="slider-right">End</span>
            </div>
            <input class="tl-slider" id="tl-slider" type="range" min="0" max="1000" value="0" step="1"/>
            <div class="ticks-row" id="ticks-row"></div>
          </div>
        </div>
      </div>

      <script>
        const KEYFRAMES = {kf_json};
        const N_KF = KEYFRAMES.length;
        const METRIC_LABEL = {json.dumps(metric_label, ensure_ascii=False)};
        const SHOW_CENTROID = {json.dumps(bool(show_centroid_vector))};
        const ENABLE_DELTA = {json.dumps(bool(enable_delta_toggle))};
        let deltaMode = {json.dumps(bool(default_delta_mode))};
        let durationMs = {int(duration_sec * 1000)};

        const INIT_LAT = {init_lat:.4f};
        const INIT_LON = {init_lon:.4f};
        const INIT_ZOOM = 6;
        const map = L.map('map', {{ preferCanvas: true, zoomControl: true }}).setView([INIT_LAT, INIT_LON], INIT_ZOOM);

        // 100% Free Zero-API-Key Thailand Basemaps (IDENTICAL to Page 1 Live Risk Map)
        const esriTopo = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
          attribution: 'Tiles &copy; Esri Topographic · KKU-MD Bio-Surveillance', maxZoom: 18
        }});
        const esriLight = L.layerGroup([
          L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ attribution: 'Tiles &copy; Esri · KKU-MD Bio-Surveillance', maxZoom: 16 }}),
          L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ maxZoom: 16 }})
        ]);
        const esriDark = L.layerGroup([
          L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ attribution: 'Tiles &copy; Esri · KKU-MD Bio-Surveillance', maxZoom: 16 }}),
          L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ maxZoom: 16 }})
        ]);
        const osmThailand = L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
          attribution: '&copy; OpenStreetMap contributors · KKU-MD Bio-Surveillance', maxZoom: 18
        }});
        const esriStreet = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
          attribution: 'Tiles &copy; Esri · KKU-MD Bio-Surveillance', maxZoom: 18
        }});
        const esriSat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
          attribution: 'Tiles &copy; Esri Satellite · KKU-MD Bio-Surveillance', maxZoom: 18
        }});

        {default_layer_var}.addTo(map);
        L.control.layers({{
          "Esri Topographic / River Basins (Default · Free)": esriTopo,
          "Esri Light Clinical Canvas (Free)": esriLight,
          "OpenStreetMap Thailand TH/EN (Free)": osmThailand,
          "Esri Street Thailand (Free)": esriStreet,
          "Esri Satellite Imagery (Free)": esriSat,
          "Esri Dark Gray Canvas (Free)": esriDark
        }}, null, {{ position: 'topleft', collapsed: true }}).addTo(map);

        function resetMapView() {{
          map.flyTo([INIT_LAT, INIT_LON], INIT_ZOOM, {{ duration: 0.5 }});
        }}
        document.getElementById('btn-reset-zoom').addEventListener('click', resetMapView);

        const ResetControl = L.Control.extend({{
          options: {{ position: 'topleft' }},
          onAdd: function() {{
            const btn = L.DomUtil.create('button', 'leaflet-control-reset');
            btn.type = 'button';
            btn.title = 'Reset Zoom';
            btn.innerHTML = '↺';
            L.DomEvent.disableClickPropagation(btn);
            btn.onclick = resetMapView;
            return btn;
          }}
        }});
        map.addControl(new ResetControl());

        // Location Search (Provinces + Key Freshwater Landmarks + Nominatim Thailand)
        const LANDMARKS = [
          {{ label: "แก่งละว้า / Kaeng Lawa (Khon Kaen)", lat: 16.1210, lon: 102.6710, z: 11 }},
          {{ label: "เขื่อนอุบลรัตน์ / Ubolratana Dam (Khon Kaen)", lat: 16.7745, lon: 102.6195, z: 11 }},
          {{ label: "คณะแพทยศาสตร์ มข. / KKU Faculty of Medicine", lat: 16.4694, lon: 102.8303, z: 11 }},
          {{ label: "หนองหาน / Nong Han Lake (Sakon Nakhon)", lat: 17.2020, lon: 104.1850, z: 11 }},
          {{ label: "เขื่อนลำปาว / Lam Pao Dam (Kalasin)", lat: 16.6050, lon: 103.4450, z: 11 }},
          {{ label: "กว๊านพะเยา / Kwan Phayao (Phayao)", lat: 19.1680, lon: 99.8780, z: 11 }},
          {{ label: "บึงบอระเพ็ด / Bueng Boraphet (Nakhon Sawan)", lat: 15.7020, lon: 100.2420, z: 11 }}
        ];
        const sInput = document.getElementById('loc-search');
        const sRes = document.getElementById('loc-results');
        const sBtn = document.getElementById('loc-go');
        let searchPin = null;
        L.DomEvent.disableClickPropagation(document.querySelector('.search-wrap'));

        function jumpToPlace(lat, lon, z, title) {{
          if (searchPin) map.removeLayer(searchPin);
          searchPin = L.marker([lat, lon]).addTo(map).bindPopup(`<b>📍 ${{title}}</b>`).openPopup();
          map.flyTo([lat, lon], z, {{ duration: 0.55 }});
          sRes.style.display = 'none';
        }}
        function searchLocal(q) {{
          const ql = q.trim().toLowerCase();
          if (!ql) return [];
          const hits = [];
          LANDMARKS.forEach(lm => {{
            if (lm.label.toLowerCase().includes(ql)) hits.push({{ title: lm.label, sub: "Freshwater / Station Landmark", lat: lm.lat, lon: lm.lon, z: lm.z }});
          }});
          KEYFRAMES[0].points.forEach(p => {{
            if (p.name.toLowerCase().includes(ql) || (p.region || '').toLowerCase().includes(ql)) {{
              hits.push({{ title: p.name, sub: p.region + " · " + p.n_tam + " Tambons", lat: p.lat, lon: p.lon, z: 9 }});
            }}
          }});
          return hits.slice(0, 8);
        }}
        function renderSuggestions(items) {{
          if (!items.length) {{ sRes.style.display = 'none'; return; }}
          sRes.innerHTML = items.map((it, idx) =>
            `<div class="search-item" data-idx="${{idx}}"><div><b>${{it.title}}</b></div><div class="search-sub">${{it.sub}}</div></div>`
          ).join('');
          sRes.style.display = 'block';
          sRes.querySelectorAll('.search-item').forEach(el => {{
            el.onclick = () => {{
              const it = items[Number(el.dataset.idx)];
              sInput.value = it.title;
              jumpToPlace(it.lat, it.lon, it.z, it.title);
            }};
          }});
        }}
        async function runFullSearch() {{
          const q = sInput.value.trim();
          if (!q) return;
          const local = searchLocal(q);
          if (local.length) {{ jumpToPlace(local[0].lat, local[0].lon, local[0].z, local[0].title); return; }}
          try {{
            const resp = await fetch(`https://nominatim.openstreetmap.org/search?countrycodes=th&format=json&limit=4&q=${{encodeURIComponent(q)}}`);
            const data = await resp.json();
            if (data && data.length) {{
              const mapped = data.map(d => ({{ title: d.display_name.split(',').slice(0,2).join(', '), sub: d.display_name, lat: Number(d.lat), lon: Number(d.lon), z: 11 }}));
              renderSuggestions(mapped);
              jumpToPlace(mapped[0].lat, mapped[0].lon, 11, mapped[0].title);
            }}
          }} catch (e) {{}}
        }}
        sInput.addEventListener('input', () => renderSuggestions(searchLocal(sInput.value)));
        sInput.addEventListener('keydown', (e) => {{ if (e.key === 'Enter') {{ e.preventDefault(); runFullSearch(); }} }});
        sBtn.addEventListener('click', runFullSearch);

        // Calibrated 0-100 Public Risk Scale (100% identical to zoom_map.py & live_unified_engine.py)
        function rawToPub100(r) {{
          const v = Math.max(0, Math.min(1, Number(r)));
          if (v < 0.50) return Math.round((v / 0.50) * 25);
          if (v < 0.56) return Math.round(25 + ((v - 0.50) / 0.06) * 25);
          if (v < 0.61) return Math.round(50 + ((v - 0.56) / 0.05) * 25);
          return Math.min(100, Math.round(75 + ((v - 0.61) / 0.14) * 25));
        }}
        function absStyle(v) {{
          if (v >= 0.61) return {{ fill: '#dc2626', stroke: '#7f1d1d', label: 'Critical Alert' }};
          if (v >= 0.56) return {{ fill: '#ea580c', stroke: '#9a3412', label: 'Warning' }};
          if (v >= 0.50) return {{ fill: '#facc15', stroke: '#a16207', label: 'Watch' }};
          return {{ fill: '#10b981', stroke: '#047857', label: 'Low' }};
        }}
        function deltaStyle(d) {{
          if (d >= 0.03) return {{ fill: '#dc2626', stroke: '#7f1d1d', label: 'Emerging Hotspot (+)' }};
          if (d >= 0.008) return {{ fill: '#f97316', stroke: '#9a3412', label: 'Rising Risk (+)' }};
          if (d <= -0.03) return {{ fill: '#059669', stroke: '#064e3b', label: 'Strong Decline (−)' }};
          if (d <= -0.008) return {{ fill: '#0d9488', stroke: '#115e59', label: 'Mild Decline (−)' }};
          return {{ fill: '#94a3b8', stroke: '#475569', label: 'Stable (~0)' }};
        }}

        function updateLegend() {{
          const el = document.getElementById('legend-box');
          if (deltaMode) {{
            el.innerHTML =
              '<span><i class="dot" style="background:#dc2626;border:1.5px solid #7f1d1d;"></i>Emerging (+≥0.03)</span>' +
              '<span><i class="dot" style="background:#f97316;border:1.5px solid #9a3412;"></i>Rising (+)</span>' +
              '<span><i class="dot" style="background:#94a3b8;border:1.5px solid #475569;"></i>Stable</span>' +
              '<span><i class="dot" style="background:#0d9488;border:1.5px solid #115e59;"></i>Declining (−)</span>' +
              '<span><i class="dot" style="background:#059669;border:1.5px solid #064e3b;"></i>Protected (−≥0.03)</span>';
          }} else {{
            el.innerHTML =
              '<span><i class="dot" style="background:#dc2626;border:1.5px solid #7f1d1d;"></i>Critical (76–100)</span>' +
              '<span><i class="dot" style="background:#ea580c;border:1.5px solid #9a3412;"></i>Warning (51–75)</span>' +
              '<span><i class="dot" style="background:#facc15;border:1.5px solid #a16207;"></i>Watch (26–50)</span>' +
              '<span><i class="dot" style="background:#10b981;border:1.5px solid #047857;"></i>Low (0–25)</span>';
          }}
        }}
        updateLegend();

        // Haversine + Compass for live Risk-Weighted Centroid Migration
        function haversineKm(lat1, lon1, lat2, lon2) {{
          const R = 6371.0, r = Math.PI / 180;
          const dLat = (lat2 - lat1) * r, dLon = (lon2 - lon1) * r;
          const a = Math.sin(dLat/2)**2 + Math.cos(lat1*r)*Math.cos(lat2*r)*Math.sin(dLon/2)**2;
          return 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
        }}
        function compassDir(lat1, lon1, lat2, lon2) {{
          const r = Math.PI / 180;
          const y = Math.sin((lon2 - lon1)*r) * Math.cos(lat2*r);
          const x = Math.cos(lat1*r)*Math.sin(lat2*r) - Math.sin(lat1*r)*Math.cos(lat2*r)*Math.cos((lon2 - lon1)*r);
          const brng = (Math.atan2(y, x) * 180 / Math.PI + 360) % 360;
          const dirs = ['N','NE','E','SE','S','SW','W','NW'];
          return dirs[Math.round(brng / 45) % 8];
        }}
        function computeCentroid(pts, valGetter) {{
          let sw = 0, slat = 0, slon = 0;
          for (let i = 0; i < pts.length; i++) {{
            const w = Math.max(0.0001, valGetter(pts[i]));
            sw += w; slat += w * pts[i].lat; slon += w * pts[i].lon;
          }}
          return [slat / sw, slon / sw];
        }}

        // Build persistent Leaflet canvas markers ONCE (updating radius/color/tooltip at 60 FPS with zero flicker!)
        const basePts = KEYFRAMES[0].points;
        const baseCentroid = computeCentroid(basePts, p => p.val);
        const markers = [];
        const halos = [];
        const markerGroup = L.layerGroup().addTo(map);

        for (let i = 0; i < basePts.length; i++) {{
          const p = basePts[i];
          const halo = L.circleMarker([p.lat, p.lon], {{
            radius: 12, fillColor: '#10b981', color: '#10b981', weight: 1, fillOpacity: 0.16, interactive: false
          }}).addTo(markerGroup);
          const mk = L.circleMarker([p.lat, p.lon], {{
            radius: 9, fillColor: '#10b981', color: '#ffffff', weight: 1.8, fillOpacity: 0.90
          }}).addTo(markerGroup);
          mk.bindTooltip('', {{ sticky: true }});
          halos.push(halo);
          markers.push(mk);
        }}

        let centroidLine = null, centroidBasePin = null, centroidCurPin = null;
        if (SHOW_CENTROID) {{
          centroidLine = L.polyline([baseCentroid, baseCentroid], {{
            color: '#0284c7', weight: 3.2, dashArray: '6,5', opacity: 0.9
          }}).addTo(map);
          centroidBasePin = L.circleMarker(baseCentroid, {{
            radius: 5.5, fillColor: '#ffffff', color: '#0284c7', weight: 2.5, fillOpacity: 1.0
          }}).addTo(map).bindTooltip('<b>Start Risk Centroid</b>');
          centroidCurPin = L.circleMarker(baseCentroid, {{
            radius: 7.5, fillColor: '#0284c7', color: '#ffffff', weight: 2.2, fillOpacity: 0.95
          }}).addTo(map).bindTooltip('<b>Current Risk Centroid</b>');
        }}

        // Timeline UI labels
        document.getElementById('slider-left').textContent = KEYFRAMES[0].label;
        document.getElementById('slider-right').textContent = KEYFRAMES[N_KF - 1].label;
        const ticksEl = document.getElementById('ticks-row');
        const tickStep = Math.max(1, Math.floor((N_KF - 1) / 5));
        const tickLabels = [];
        for (let i = 0; i < N_KF; i += tickStep) tickLabels.push(KEYFRAMES[i].label);
        if (tickLabels[tickLabels.length - 1] !== KEYFRAMES[N_KF - 1].label) tickLabels.push(KEYFRAMES[N_KF - 1].label);
        ticksEl.innerHTML = tickLabels.map(t => `<span>${{t}}</span>`).join('');

        // Pre-index each keyframe points by id for O(1) lookup
        const kfMaps = KEYFRAMES.map(kf => {{
          const m = {{}};
          kf.points.forEach(p => {{ m[p.id] = p; }});
          return m;
        }});

        function lerp(a, b, f) {{ return a + (b - a) * f; }}

        let progress = 0.0; // 0.0 .. 1.0
        let playing = {json.dumps(bool(autoplay))};
        let speed = 1.0;
        let lastTs = null;

        const sliderEl = document.getElementById('tl-slider');
        const playBtn = document.getElementById('btn-play');
        const badgeEl = document.getElementById('frame-badge');
        const subEl = document.getElementById('frame-sub');
        const curLblEl = document.getElementById('slider-cur');
        const meanEl = document.getElementById('hud-mean');
        const pubEl = document.getElementById('hud-pub');
        const elevEl = document.getElementById('hud-elev');
        const shiftEl = document.getElementById('hud-shift');

        function renderAt(prog) {{
          const scaled = Math.max(0, Math.min(N_KF - 1, prog * (N_KF - 1)));
          const i0 = Math.floor(scaled);
          const i1 = Math.min(N_KF - 1, i0 + 1);
          const frac = scaled - i0;
          const kf0 = KEYFRAMES[i0];
          const kf1 = KEYFRAMES[i1];
          const m0 = kfMaps[i0];
          const m1 = kfMaps[i1];

          const nearKf = frac < 0.5 ? kf0 : kf1;
          badgeEl.textContent = nearKf.label;
          badgeEl.className = nearKf.is_extrap ? 'hud-badge extrap' : 'hud-badge';
          subEl.textContent = (nearKf.sublabel || METRIC_LABEL) + (nearKf.is_extrap ? ' · Parametric Extrapolation' : '');
          curLblEl.textContent = nearKf.label + (N_KF > 1 ? ` (${{Math.round(prog * 100)}}%)` : '');

          let sumVal = 0, elevCnt = 0, sw = 0, slat = 0, slon = 0;
          for (let i = 0; i < basePts.length; i++) {{
            const bp = basePts[i];
            const p0 = m0[bp.id] || bp;
            const p1 = m1[bp.id] || p0;
            const val = lerp(p0.val, p1.val, frac);
            const delta = lerp(p0.delta || 0, p1.delta || 0, frac);
            const temp = lerp(p0.temp || 27, p1.temp || 27, frac);
            const fish = lerp(p0.fish || 0, p1.fish || 0, frac);
            const human = lerp(p0.human || 0, p1.human || 0, frac);
            const bsg = lerp(p0.bsg || 0, p1.bsg || 0, frac);
            const bf = lerp(p0.bf || 0, p1.bf || 0, frac);

            sumVal += val;
            if (val >= 0.56) elevCnt++;
            const w = Math.max(0.0001, val);
            sw += w; slat += w * bp.lat; slon += w * bp.lon;

            const st = deltaMode ? deltaStyle(delta) : absStyle(val);
            const rad = deltaMode
              ? Math.max(6.5, Math.min(20, 7 + Math.abs(delta) * 140))
              : Math.max(6.5, Math.min(21, 5.5 + val * 18));

            markers[i].setStyle({{ fillColor: st.fill, color: st.stroke }});
            markers[i].setRadius(rad);

            const showHalo = deltaMode ? Math.abs(delta) >= 0.025 : val >= 0.56;
            halos[i].setStyle({{
              fillColor: st.fill, color: st.fill,
              fillOpacity: showHalo ? 0.22 : 0.0,
              opacity: showHalo ? 0.45 : 0.0
            }});
            halos[i].setRadius(rad + 5.5);

            const pub100 = rawToPub100(val);
            const dSign = delta >= 0 ? '+' : '';
            const txtClr = st.fill === '#facc15' ? '#a16207' : st.fill;
            markers[i].setTooltipContent(
              `<div style="min-width:215px;">
                <div style="font-weight:800;font-size:13px;">${{bp.name}}</div>
                <div style="opacity:0.75;font-size:11px;margin-bottom:4px;">${{bp.region}} · ${{bp.n_tam}} Tambons · ${{nearKf.label}}</div>
                <b>${{METRIC_LABEL}}:</b> <span style="color:${{txtClr}};font-weight:800;">${{val.toFixed(3)}} (${{pub100}}/100 · ${{st.label}})</span><br/>
                <b>Δ vs Baseline:</b> <b>${{dSign}}${{delta.toFixed(3)}}</b> · <b>Temp:</b> ${{temp.toFixed(1)}}°C
                <div class="tt-sec"><b>Multi-Host:</b> Bs.g. ${{bsg.toFixed(3)}} · B.f. ${{bf.toFixed(3)}}<br/>
                Cyprinid Fish ${{fish.toFixed(3)}} · Human ${{human.toFixed(3)}}</div>
              </div>`
            );
          }}

          const meanV = sumVal / Math.max(1, basePts.length);
          meanEl.textContent = meanV.toFixed(3);
          pubEl.textContent = rawToPub100(meanV) + '/100';
          elevEl.textContent = elevCnt + ' / ' + basePts.length + ' prov';

          const curC = [slat / sw, slon / sw];
          const km = haversineKm(baseCentroid[0], baseCentroid[1], curC[0], curC[1]);
          const dir = km >= 0.5 ? ' ' + compassDir(baseCentroid[0], baseCentroid[1], curC[0], curC[1]) : '';
          shiftEl.textContent = km.toFixed(1) + ' km' + dir;

          if (SHOW_CENTROID && centroidLine) {{
            centroidLine.setLatLngs([baseCentroid, curC]);
            centroidCurPin.setLatLng(curC);
          }}
        }}

        function syncPlayBtn() {{
          playBtn.textContent = playing ? '⏸ Pause' : '▶ Play';
          playBtn.className = playing ? 'deck-btn active-mode' : 'deck-btn primary';
        }}

        function tick(ts) {{
          if (playing) {{
            if (lastTs !== null) {{
              const dt = ts - lastTs;
              progress += (dt / durationMs) * speed;
              if (progress >= 1.0) {{
                progress = 1.0;
                playing = false;
                syncPlayBtn();
              }}
              sliderEl.value = Math.round(progress * 1000);
              renderAt(progress);
            }}
            lastTs = ts;
          }} else {{
            lastTs = null;
          }}
          requestAnimationFrame(tick);
        }}

        playBtn.addEventListener('click', () => {{
          if (progress >= 0.999) progress = 0.0;
          playing = !playing;
          syncPlayBtn();
        }});
        document.getElementById('btn-restart').addEventListener('click', () => {{
          playing = false;
          progress = 0.0;
          sliderEl.value = 0;
          syncPlayBtn();
          renderAt(0.0);
        }});
        document.getElementById('speed-sel').addEventListener('change', (e) => {{
          speed = Number(e.target.value) || 1.0;
        }});
        sliderEl.addEventListener('input', (e) => {{
          playing = false;
          syncPlayBtn();
          progress = Number(e.target.value) / 1000.0;
          renderAt(progress);
        }});

        if (ENABLE_DELTA) {{
          const dBtn = document.getElementById('btn-delta-mode');
          function syncDeltaBtn() {{
            dBtn.textContent = deltaMode ? 'Δ View: Change (ΔRisk)' : 'Δ View: Absolute (0–100)';
            dBtn.className = deltaMode ? 'deck-btn active-mode' : 'deck-btn';
            updateLegend();
            renderAt(progress);
          }}
          syncDeltaBtn();
          dBtn.addEventListener('click', () => {{
            deltaMode = !deltaMode;
            syncDeltaBtn();
          }});
        }}

        syncPlayBtn();
        renderAt(0.0);
        requestAnimationFrame(tick);
      </script>
    </body>
    </html>
    """
    components.html(html, height=total_h + 6, scrolling=False)
