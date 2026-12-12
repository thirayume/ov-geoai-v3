"""
OV-GeoAI-v3 Synchronized 3-Panel Multi-Zoom LOD Leaflet.js Species Map
======================================================================
Unifies Page 5 (3-Species Life Cycle) onto the EXACT SAME Leaflet.js Canvas
Engine, 6 Free Thailand Basemaps (Esri Topographic default in Light Mode,
Esri Dark Gray in Dark Mode), Theme Palette, Location Search, Reset Zoom,
and Multi-Zoom LOD (Province -> District -> Tambon) as Page 1 (`zoom_map.py`)
and Page 4 (`timelapse_map.py`).

Panning, zooming, searching a location, or changing basemaps on ANY panel
synchronizes all three panels (`Bs.g.`, `B.f.`, `Bs.s.`) simultaneously.
"""
from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit.components.v1 as components


def _prep_species_lod(df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    use = df.copy()
    for c in ["H_Bsg", "H_Bf", "H_Bss", "risk_Bsg", "risk_Bf", "risk_Bss", "risk_fish", "risk_human"]:
        if c not in use.columns:
            use[c] = 0.0
        use[c] = pd.to_numeric(use[c], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    tcol = "actual_temp_c" if "actual_temp_c" in use.columns else "tmean_c"
    use["temp_disp"] = pd.to_numeric(use.get(tcol, 27.0), errors="coerce").fillna(27.0)

    # 1. Province level
    p_agg = (
        use.groupby(["province_en", "region"], as_index=False)
        .agg(
            lat=("lat", "mean"), lon=("lon", "mean"),
            h_bsg=("H_Bsg", "mean"), h_bf=("H_Bf", "mean"), h_bss=("H_Bss", "mean"),
            r_bsg=("risk_Bsg", "mean"), r_bf=("risk_Bf", "mean"), r_bss=("risk_Bss", "mean"),
            fish=("risk_fish", "mean"), hum=("risk_human", "mean"), temp=("temp_disp", "mean"),
            n_tam=("tambon_id", "count"),
            dom=("dominant_species", lambda s: str(s.mode().iloc[0]) if len(s) else "Bsg"),
        )
    )
    provs = [
        {
            "n": str(r.province_en), "sub": f"{r.region} · {int(r.n_tam)} Tambons",
            "la": round(float(r.lat), 4), "lo": round(float(r.lon), 4),
            "h": [round(float(r.h_bsg), 3), round(float(r.h_bf), 3), round(float(r.h_bss), 3)],
            "r": [round(float(r.r_bsg), 3), round(float(r.r_bf), 3), round(float(r.r_bss), 3)],
            "f": round(float(r.fish), 3), "hm": round(float(r.hum), 3),
            "t": round(float(r.temp), 1), "dom": str(r.dom),
        }
        for r in p_agg.itertuples()
    ]

    # 2. District level
    d_agg = (
        use.groupby(["province_en", "district_en"], as_index=False)
        .agg(
            lat=("lat", "mean"), lon=("lon", "mean"),
            h_bsg=("H_Bsg", "mean"), h_bf=("H_Bf", "mean"), h_bss=("H_Bss", "mean"),
            r_bsg=("risk_Bsg", "mean"), r_bf=("risk_Bf", "mean"), r_bss=("risk_Bss", "mean"),
            fish=("risk_fish", "mean"), hum=("risk_human", "mean"), temp=("temp_disp", "mean"),
            n_tam=("tambon_id", "count"),
            dom=("dominant_species", lambda s: str(s.mode().iloc[0]) if len(s) else "Bsg"),
        )
    )
    dists = [
        {
            "n": f"Amphoe {r.district_en}", "sub": f"{r.province_en} ({int(r.n_tam)} Tambons)",
            "la": round(float(r.lat), 4), "lo": round(float(r.lon), 4),
            "h": [round(float(r.h_bsg), 3), round(float(r.h_bf), 3), round(float(r.h_bss), 3)],
            "r": [round(float(r.r_bsg), 3), round(float(r.r_bf), 3), round(float(r.r_bss), 3)],
            "f": round(float(r.fish), 3), "hm": round(float(r.hum), 3),
            "t": round(float(r.temp), 1), "dom": str(r.dom),
        }
        for r in d_agg.itertuples()
    ]

    # 3. Sub-district (Tambon) level
    tams = [
        {
            "n": str(r.tambon_en), "d": str(r.district_en), "p": str(r.province_en),
            "la": round(float(r.lat), 4), "lo": round(float(r.lon), 4),
            "h": [round(float(r.H_Bsg), 3), round(float(r.H_Bf), 3), round(float(r.H_Bss), 3)],
            "r": [round(float(r.risk_Bsg), 3), round(float(r.risk_Bf), 3), round(float(r.risk_Bss), 3)],
            "f": round(float(r.risk_fish), 3), "hm": round(float(r.risk_human), 3),
            "t": round(float(r.temp_disp), 1), "dom": str(r.dominant_species),
        }
        for r in use.itertuples()
    ]
    return provs, dists, tams


def render_three_species_synced_leaflet_map(
    sp_ew: pd.DataFrame,
    dark_mode: bool = False,
    height: int = 470,
    lang: str = "en",
) -> None:
    """Render 3 synchronized Multi-Zoom LOD Leaflet.js maps side by side (Bs.g. | B.f. | Bs.s.)."""
    if sp_ew.empty:
        return

    provs, dists, tams = _prep_species_lod(sp_ew)
    init_lat = float(sp_ew["lat"].mean())
    init_lon = float(sp_ew["lon"].mean())

    default_base_key = "esriDark" if dark_mode else "esriTopo"
    shell_bg = "#0f172a" if dark_mode else "#ffffff"
    hud_bg = "rgba(15,23,42,0.93)" if dark_mode else "rgba(255,255,255,0.96)"
    hud_fg = "#f1f5f9" if dark_mode else "#0f172a"
    hud_muted = "#94a3b8" if dark_mode else "#475569"
    border = "rgba(56,189,248,0.32)" if dark_mode else "#cbd5e1"
    btn_bg = "#1e293b" if dark_mode else "#f8fafc"
    shadow = "0 6px 20px rgba(0,0,0,0.35)" if dark_mode else "0 3px 14px rgba(15,23,42,0.08)"

    total_h = height + 64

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
          font-family:'Segoe UI',Inter,system-ui,sans-serif; background:transparent; overflow:hidden;
        }}
        .wrap {{
          width:100%; height:100%; display:flex; flex-direction:column;
          border:1px solid {border}; border-radius:12px; overflow:hidden;
          background:{shell_bg}; box-shadow:{shadow};
        }}
        .toolbar {{
          min-height:52px; padding:8px 12px; border-bottom:1px solid {border};
          display:flex; align-items:center; gap:10px; flex-wrap:wrap;
          background:{shell_bg}; color:{hud_fg}; position:relative; z-index:1200;
        }}
        .search-box {{ position:relative; width:260px; max-width:34vw; }}
        .search-row {{
          display:flex; border:1px solid {border}; border-radius:8px; overflow:hidden; background:{btn_bg};
        }}
        .search-in {{
          flex:1; border:none; outline:none; padding:6px 9px; font-size:12px;
          background:transparent; color:{hud_fg}; font-family:inherit;
        }}
        .search-go {{
          border:none; background:#0284c7; color:#ffffff; padding:0 10px; font-weight:700; font-size:11.5px; cursor:pointer;
        }}
        .search-res {{
          position:absolute; top:34px; left:0; right:0; background:{hud_bg}; color:{hud_fg};
          border:1px solid {border}; border-radius:8px; box-shadow:0 8px 20px rgba(0,0,0,0.2);
          max-height:200px; overflow-y:auto; display:none; z-index:2000;
        }}
        .s-item {{ padding:6px 10px; font-size:11.5px; cursor:pointer; border-bottom:1px solid rgba(148,163,184,0.18); }}
        .s-item:hover {{ background:rgba(2,132,199,0.15); }}
        .tb-sel, .tb-btn {{
          border:1px solid {border}; background:{btn_bg}; color:{hud_fg};
          border-radius:8px; padding:6px 10px; font-size:11.5px; font-weight:700; cursor:pointer;
        }}
        .tb-btn:hover {{ background:#0284c7; color:#fff; border-color:#0284c7; }}
        .tb-btn.active {{ background:#0284c7; color:#fff; border-color:#0284c7; }}
        .lod-pill {{
          margin-left:auto; padding:4px 10px; border-radius:999px; font-size:11px; font-weight:800;
          background:#0284c7; color:#fff; letter-spacing:0.03em; white-space:nowrap;
        }}
        .grid {{
          flex:1; min-height:0; display:grid; grid-template-columns:1fr 1fr 1fr; gap:0;
        }}
        .panel {{
          position:relative; height:100%; border-right:1px solid {border}; display:flex; flex-direction:column;
        }}
        .panel:last-child {{ border-right:none; }}
        .panel-hdr {{
          padding:6px 10px; font-size:12px; font-weight:800; color:{hud_fg};
          background:{hud_bg}; border-bottom:1px solid {border};
          display:flex; justify-content:space-between; align-items:center;
        }}
        .panel-sub {{ font-size:10.5px; font-weight:600; color:{hud_muted}; }}
        .map-div {{ flex:1; min-height:0; width:100%; }}
        .panel-leg {{
          position:absolute; bottom:10px; left:10px; z-index:900;
          background:{hud_bg}; color:{hud_fg}; border:1px solid {border};
          border-radius:8px; padding:5px 9px; font-size:10.5px; font-weight:700;
          display:flex; align-items:center; gap:6px; box-shadow:0 2px 8px rgba(0,0,0,0.12);
        }}
        .grad {{ width:86px; height:8px; border-radius:4px; display:inline-block; }}
        .leaflet-tooltip {{
          background:{hud_bg}; color:{hud_fg}; border:1px solid {border};
          border-radius:9px; padding:8px 10px; font-size:11.5px; line-height:1.45;
          box-shadow:0 6px 18px rgba(0,0,0,0.18);
        }}
      </style>
    </head>
    <body>
      <div class="wrap">
        <div class="toolbar">
          <div class="search-box">
            <div class="search-row">
              <input id="s-in" class="search-in" type="text" placeholder="🔍 Sync Search (Tambon / Province / Dam)..."/>
              <button id="s-go" class="search-go" type="button">Go</button>
            </div>
            <div id="s-res" class="search-res"></div>
          </div>
          <select id="base-sel" class="tb-sel" title="Synchronized Basemap (All 3 Panels)">
            <option value="esriTopo" {"selected" if default_base_key=="esriTopo" else ""}>🗺️ Esri Topographic / River Basins</option>
            <option value="esriLight">🗺️ Esri Light Clinical Canvas</option>
            <option value="osm">🗺️ OpenStreetMap Thailand TH/EN</option>
            <option value="esriStreet">🗺️ Esri Street Thailand</option>
            <option value="esriSat">🛰️ Esri Satellite Imagery</option>
            <option value="esriDark" {"selected" if default_base_key=="esriDark" else ""}>🌑 Esri Dark Gray Canvas</option>
          </select>
          <button id="btn-metric-h" class="tb-btn active" type="button">Habitat Suitability (H)</button>
          <button id="btn-metric-r" class="tb-btn" type="button">Infection Risk (I)</button>
          <button id="btn-reset" class="tb-btn" type="button">↺ Reset Zoom</button>
          <span id="lod-pill" class="lod-pill">ZOOM 5 · PROVINCE (SYNCED)</span>
        </div>

        <div class="grid">
          <div class="panel">
            <div class="panel-hdr"><span>🐌 <i>B. s. goniomphalos</i> (Bs.g.)</span><span class="panel-sub">Northeast / Mekong</span></div>
            <div id="map0" class="map-div"></div>
            <div class="panel-leg"><span>0.0</span><span class="grad" style="background:linear-gradient(90deg,#fef3c7,#f59e0b,#ea580c,#dc2626);"></span><span>1.0</span></div>
          </div>
          <div class="panel">
            <div class="panel-hdr"><span>🐌 <i>B. funiculata</i> (B.f.)</span><span class="panel-sub">Northern Highlands</span></div>
            <div id="map1" class="map-div"></div>
            <div class="panel-leg"><span>0.0</span><span class="grad" style="background:linear-gradient(90deg,#d1fae5,#10b981,#0284c7,#1e3a8a);"></span><span>1.0</span></div>
          </div>
          <div class="panel">
            <div class="panel-hdr"><span>🐌 <i>B. s. siamensis</i> (Bs.s.)</span><span class="panel-sub">Central Plains</span></div>
            <div id="map2" class="map-div"></div>
            <div class="panel-leg"><span>0.0</span><span class="grad" style="background:linear-gradient(90deg,#ede9fe,#a855f7,#db2777,#f59e0b);"></span><span>1.0</span></div>
          </div>
        </div>
      </div>

      <script>
        const PROVS = {json.dumps(provs, ensure_ascii=False)};
        const DISTS = {json.dumps(dists, ensure_ascii=False)};
        const TAMS  = {json.dumps(tams, ensure_ascii=False)};
        const INIT_LAT = {init_lat:.4f};
        const INIT_LON = {init_lon:.4f};
        const INIT_ZOOM = 5;

        function makeBaseLayer(key) {{
          if (key === 'esriLight') return L.layerGroup([
            L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ maxZoom: 16 }}),
            L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ maxZoom: 16 }})
          ]);
          if (key === 'esriDark') return L.layerGroup([
            L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ maxZoom: 16 }}),
            L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ maxZoom: 16 }})
          ]);
          if (key === 'osm') return L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{ maxZoom: 18 }});
          if (key === 'esriStreet') return L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ maxZoom: 18 }});
          if (key === 'esriSat') return L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ maxZoom: 18 }});
          return L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ maxZoom: 18 }});
        }}

        // Color ramps for [Bs.g., B.f., Bs.s.]
        const RAMPS = [
          [[254,243,199],[245,158,11],[234,88,12],[220,38,38]],    // Bs.g. (Amber -> Crimson)
          [[209,250,229],[16,185,129],[2,132,199],[30,58,138]],    // B.f.  (Mint -> Teal -> Deep Blue)
          [[237,233,254],[168,85,247],[219,39,119],[245,158,11]]   // Bs.s. (Lavender -> Magenta -> Gold)
        ];
        const SP_NAMES = ['B. s. goniomphalos (Bs.g.)', 'B. funiculata (B.f.)', 'B. s. siamensis (Bs.s.)'];

        function rampColor(spIdx, v) {{
          const stops = RAMPS[spIdx];
          const x = Math.max(0, Math.min(1, Number(v))) * (stops.length - 1);
          const i = Math.min(stops.length - 2, Math.floor(x));
          const f = x - i;
          const r = Math.round(stops[i][0] + (stops[i+1][0] - stops[i][0]) * f);
          const g = Math.round(stops[i][1] + (stops[i+1][1] - stops[i][1]) * f);
          const b = Math.round(stops[i][2] + (stops[i+1][2] - stops[i][2]) * f);
          return `rgb(${{r}},${{g}},${{b}})`;
        }}

        const maps = [];
        const baseLayers = [];
        const dataLayers = [];
        let curBaseKey = {json.dumps(default_base_key)};
        let metricKey = 'h'; // 'h' = Suitability, 'r' = Risk
        let syncing = false;
        let searchPins = [null, null, null];

        for (let idx = 0; idx < 3; idx++) {{
          const m = L.map('map' + idx, {{ preferCanvas: true, zoomControl: (idx === 0) }}).setView([INIT_LAT, INIT_LON], INIT_ZOOM);
          const bl = makeBaseLayer(curBaseKey).addTo(m);
          const dl = L.layerGroup().addTo(m);
          maps.push(m);
          baseLayers.push(bl);
          dataLayers.push(dl);
        }}

        function syncAllFrom(srcIdx) {{
          if (syncing) return;
          syncing = true;
          const c = maps[srcIdx].getCenter();
          const z = maps[srcIdx].getZoom();
          for (let j = 0; j < 3; j++) {{
            if (j !== srcIdx) maps[j].setView(c, z, {{ animate: false }});
          }}
          renderAllLOD();
          syncing = false;
        }}
        for (let idx = 0; idx < 3; idx++) {{
          maps[idx].on('moveend zoomend', () => syncAllFrom(idx));
        }}

        const lodPill = document.getElementById('lod-pill');
        function renderAllLOD() {{
          const z = maps[0].getZoom();
          const b = maps[0].getBounds().pad(0.12);
          const mLabel = metricKey === 'h' ? 'Suitability H' : 'Infection Risk';

          if (z <= 6) {{
            lodPill.textContent = `ZOOM ${{z}} · PROVINCE LEVEL (3× SYNCED)`;
            lodPill.style.background = '#0284c7';
          }} else if (z <= 8) {{
            lodPill.textContent = `ZOOM ${{z}} · DISTRICT / AMPHOE (3× SYNCED)`;
            lodPill.style.background = '#0d9488';
          }} else {{
            lodPill.textContent = `ZOOM ${{z}} · SUB-DISTRICT / TAMBON (3× SYNCED)`;
            lodPill.style.background = '#e11d48';
          }}

          for (let sp = 0; sp < 3; sp++) {{
            dataLayers[sp].clearLayers();
            if (z <= 6) {{
              PROVS.forEach(p => {{
                const v = p[metricKey][sp];
                const col = rampColor(sp, v);
                const rad = Math.max(5.5, Math.min(16, 4.5 + v * 12));
                const mk = L.circleMarker([p.la, p.lo], {{
                  radius: rad, fillColor: col, color: '#ffffff', weight: 1.4, fillOpacity: 0.90
                }});
                mk.bindTooltip(
                  `<b>${{p.n}}</b><br/><span style="opacity:0.75;font-size:10.5px;">${{p.sub}}</span><br/>` +
                  `<b>${{SP_NAMES[sp]}}:</b> ${{mLabel}} = <b>${{v.toFixed(3)}}</b><br/>` +
                  `H (Bs.g./B.f./Bs.s.): ${{p.h[0]}} / ${{p.h[1]}} / ${{p.h[2]}}<br/>` +
                  `Dominant: <b>${{p.dom}}</b> · Fish/Human: ${{p.f}} / ${{p.hm}} · ${{p.t}}°C`,
                  {{ sticky: true }}
                );
                mk.on('click', () => {{ maps[sp].setView([p.la, p.lo], 8); }});
                dataLayers[sp].addLayer(mk);
              }});
            }} else if (z <= 8) {{
              DISTS.forEach(d => {{
                if (!b.contains([d.la, d.lo])) return;
                const v = d[metricKey][sp];
                const col = rampColor(sp, v);
                const rad = Math.max(4.5, Math.min(12, 3.8 + v * 8.5));
                const mk = L.circleMarker([d.la, d.lo], {{
                  radius: rad, fillColor: col, color: '#ffffff', weight: 1.2, fillOpacity: 0.88
                }});
                mk.bindTooltip(
                  `<b>${{d.n}}</b><br/><span style="opacity:0.75;font-size:10.5px;">${{d.sub}}</span><br/>` +
                  `<b>${{SP_NAMES[sp]}}:</b> ${{mLabel}} = <b>${{v.toFixed(3)}}</b><br/>` +
                  `H (Bs.g./B.f./Bs.s.): ${{d.h[0]}} / ${{d.h[1]}} / ${{d.h[2]}}<br/>` +
                  `Dominant: <b>${{d.dom}}</b> · Fish/Human: ${{d.f}} / ${{d.hm}}`,
                  {{ sticky: true }}
                );
                mk.on('click', () => {{ maps[sp].setView([d.la, d.lo], 10); }});
                dataLayers[sp].addLayer(mk);
              }});
            }} else {{
              let shown = 0;
              for (let i = 0; i < TAMS.length; i++) {{
                const t = TAMS[i];
                if (!b.contains([t.la, t.lo])) continue;
                const v = t[metricKey][sp];
                const col = rampColor(sp, v);
                const rad = Math.max(4.5, Math.min(11, 3.8 + v * 7.5));
                const mk = L.circleMarker([t.la, t.lo], {{
                  radius: rad, fillColor: col, color: '#ffffff', weight: 1.2, fillOpacity: 0.90
                }});
                mk.bindTooltip(
                  `<b>Tambon ${{t.n}}</b><br/><span style="opacity:0.75;font-size:10.5px;">Amphoe ${{t.d}}, ${{t.p}}</span><br/>` +
                  `<b>${{SP_NAMES[sp]}}:</b> ${{mLabel}} = <b>${{v.toFixed(3)}}</b><br/>` +
                  `H (Bs.g./B.f./Bs.s.): ${{t.h[0]}} / ${{t.h[1]}} / ${{t.h[2]}}<br/>` +
                  `Dominant: <b>${{t.dom}}</b> · Fish/Human: ${{t.f}} / ${{t.hm}}`,
                  {{ sticky: true }}
                );
                dataLayers[sp].addLayer(mk);
                shown++;
                if (shown >= 700) break;
              }}
            }}
          }}
        }}

        // Synchronized Basemap Switcher
        document.getElementById('base-sel').addEventListener('change', (e) => {{
          curBaseKey = e.target.value;
          for (let j = 0; j < 3; j++) {{
            maps[j].removeLayer(baseLayers[j]);
            baseLayers[j] = makeBaseLayer(curBaseKey).addTo(maps[j]);
          }}
        }});

        // Metric Toggle (Suitability H vs Infection Risk I)
        const btnH = document.getElementById('btn-metric-h');
        const btnR = document.getElementById('btn-metric-r');
        btnH.addEventListener('click', () => {{ metricKey = 'h'; btnH.classList.add('active'); btnR.classList.remove('active'); renderAllLOD(); }});
        btnR.addEventListener('click', () => {{ metricKey = 'r'; btnR.classList.add('active'); btnH.classList.remove('active'); renderAllLOD(); }});

        // Reset Zoom All 3
        document.getElementById('btn-reset').addEventListener('click', () => {{
          maps[0].setView([INIT_LAT, INIT_LON], INIT_ZOOM);
        }});

        // Synchronized Location Search (All 3 Panels Jump Together!)
        const LANDMARKS = [
          {{ title: "แก่งละว้า / Kaeng Lawa (Khon Kaen)", sub: "Key Wetland Hotspot", lat: 16.1210, lon: 102.6710, z: 11 }},
          {{ title: "เขื่อนอุบลรัตน์ / Ubolratana Dam (Khon Kaen)", sub: "Major Reservoir", lat: 16.7745, lon: 102.6195, z: 11 }},
          {{ title: "คณะแพทยศาสตร์ มข. / KKU Medicine", sub: "KKU-MED-01 Station", lat: 16.4694, lon: 102.8303, z: 11 }},
          {{ title: "หนองหาน / Nong Han Lake (Sakon Nakhon)", sub: "Wetland Hotspot", lat: 17.2020, lon: 104.1850, z: 11 }},
          {{ title: "กว๊านพะเยา / Kwan Phayao (Phayao)", sub: "Northern B.f. Habitat", lat: 19.1680, lon: 99.8780, z: 11 }}
        ];
        const sIn = document.getElementById('s-in');
        const sRes = document.getElementById('s-res');

        function jumpAll(lat, lon, z, title) {{
          for (let j = 0; j < 3; j++) {{
            if (searchPins[j]) maps[j].removeLayer(searchPins[j]);
            searchPins[j] = L.marker([lat, lon]).addTo(maps[j]).bindPopup(`<b>📍 ${{title}}</b>`);
          }}
          maps[0].setView([lat, lon], z);
          sRes.style.display = 'none';
        }}
        function searchLocal(q) {{
          const ql = q.trim().toLowerCase();
          if (!ql) return [];
          const hits = [];
          LANDMARKS.forEach(lm => {{ if (lm.title.toLowerCase().includes(ql)) hits.push(lm); }});
          PROVS.forEach(p => {{ if (p.n.toLowerCase().includes(ql)) hits.push({{ title: p.n, sub: p.sub, lat: p.la, lon: p.lo, z: 8 }}); }});
          for (let i = 0; i < TAMS.length && hits.length < 10; i++) {{
            const t = TAMS[i];
            if (t.n.toLowerCase().includes(ql)) hits.push({{ title: "Tambon " + t.n, sub: "Amphoe " + t.d + ", " + t.p, lat: t.la, lon: t.lo, z: 11 }});
          }}
          return hits.slice(0, 8);
        }}
        function showHits(items) {{
          if (!items.length) {{ sRes.style.display = 'none'; return; }}
          sRes.innerHTML = items.map((it, idx) => `<div class="s-item" data-i="${{idx}}"><b>${{it.title}}</b><br/><span style="opacity:0.72;font-size:10px;">${{it.sub}}</span></div>`).join('');
          sRes.style.display = 'block';
          sRes.querySelectorAll('.s-item').forEach(el => {{
            el.onclick = () => {{
              const it = items[Number(el.dataset.i)];
              sIn.value = it.title;
              jumpAll(it.lat, it.lon, it.z, it.title);
            }};
          }});
        }}
        async function doSearch() {{
          const q = sIn.value.trim();
          if (!q) return;
          const loc = searchLocal(q);
          if (loc.length) {{ jumpAll(loc[0].lat, loc[0].lon, loc[0].z, loc[0].title); return; }}
          try {{
            const resp = await fetch(`https://nominatim.openstreetmap.org/search?countrycodes=th&format=json&limit=4&q=${{encodeURIComponent(q)}}`);
            const data = await resp.json();
            if (data && data.length) {{
              const mapped = data.map(d => ({{ title: d.display_name.split(',').slice(0,2).join(', '), sub: d.display_name, lat: Number(d.lat), lon: Number(d.lon), z: 11 }}));
              showHits(mapped);
              jumpAll(mapped[0].lat, mapped[0].lon, 11, mapped[0].title);
            }}
          }} catch (e) {{}}
        }}
        sIn.addEventListener('input', () => showHits(searchLocal(sIn.value)));
        sIn.addEventListener('keydown', (e) => {{ if (e.key === 'Enter') {{ e.preventDefault(); doSearch(); }} }});
        document.getElementById('s-go').addEventListener('click', doSearch);

        renderAllLOD();
      </script>
    </body>
    </html>
    """
    components.html(html, height=total_h + 6, scrolling=False)
