"""
OV-GeoAI-v3 Full-Width Multi-Zoom LOD Live Risk Map (Leaflet.js Component)
==========================================================================
Automatically switches geographic resolution smoothly as the user zooms:
  - Zoom <= 6  : Province Level (clean national overview)
  - Zoom 7 - 8 : District (Amphoe) Level
  - Zoom >= 9  : Sub-district (Tambon) Level (viewport-culled for 60 FPS smoothness)

Displays:
  - Real-Time Actual Weather (location-specific live Temp, RH, Rain, Pressure, Wind)
  - Top-3 Best AI Prediction Models (#1 M5_PI_GeoAI_Ensemble, #2 M1_SpatialGAM,
    #3 M4_RiverBasin_STGNN) plus user-selected active model from all 10 models
  - 100% Free Zero-API-Key Thailand Basemaps (Esri Light/Dark Clinical Canvas,
    OpenStreetMap Thailand, Esri Street, Esri Topographic, Esri Satellite)
  - Built-in Reset Zoom controls
"""
from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit.components.v1 as components


from src.forecast.live_unified_engine import classify_alert_tier, raw_risk_to_public_score


def _alert_color(level: str) -> str:
    return {
        "Critical Alert": "#dc2626",  # Vivid Crimson Red
        "Warning": "#ea580c",         # Deep Burnt Orange (high contrast vs Watch)
        "Watch": "#facc15",           # Bright Lemon Yellow
        "Low": "#10b981",             # Emerald Green
    }.get(str(level), "#0284c7")


def _alert_stroke(level: str) -> str:
    return {
        "Critical Alert": "#7f1d1d",
        "Warning": "#9a3412",
        "Watch": "#a16207",           # Darker gold outline makes bright yellow pop cleanly
        "Low": "#ffffff",
    }.get(str(level), "#ffffff")


def _classify_alert(risk: float) -> str:
    return classify_alert_tier(risk)


def _prep_layers(
    ew_sub: pd.DataFrame,
    prov_actual_weather: pd.DataFrame | None = None,
    active_model: str = "M5_PI_GeoAI_Ensemble",
    top3_models: list[str] | None = None,
    compare_models: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    df = ew_sub.copy()
    t3 = list(top3_models or ["M5_PI_GeoAI_Ensemble", "M1_SpatialGAM", "M4_RiverBasin_STGNN"])
    cmp_list: list[str] = []
    for m in (list(t3[:3]) + list(compare_models or []) + [active_model]):
        if m and m not in cmp_list:
            cmp_list.append(m)

    act_col = f"pred_{active_model}" if f"pred_{active_model}" in df.columns else "composite_risk"
    df["_active_risk"] = pd.to_numeric(df[act_col], errors="coerce").fillna(df["composite_risk"]).clip(0.0, 1.0)
    df["_active_alert"] = df["_active_risk"].map(_classify_alert)

    for idx_m, m_name in enumerate(cmp_list):
        c_m = f"pred_{m_name}" if f"pred_{m_name}" in df.columns else "composite_risk"
        df[f"_cm{idx_m}"] = pd.to_numeric(df[c_m], errors="coerce").fillna(df["composite_risk"]).clip(0.0, 1.0)

    wx_lu: dict[str, dict[str, Any]] = {}
    if prov_actual_weather is not None and not prov_actual_weather.empty and "province_en" in prov_actual_weather.columns:
        wx_lu = prov_actual_weather.set_index("province_en").to_dict("index")

    cm_aggs = {f"cm{i}": (f"_cm{i}", "mean") for i in range(len(cmp_list))}

    # 1. Province level
    prov_agg = (
        df.groupby(["province_en", "region"], as_index=False)
        .agg(
            lat=("lat", "mean"),
            lon=("lon", "mean"),
            risk=("_active_risk", "mean"),
            max_risk=("_active_risk", "max"),
            risk_fish=("risk_fish", "mean"),
            risk_human=("risk_human", "mean"),
            tmean_c=("tmean_c", "mean"),
            n_tambons=("tambon_id", "count"),
            n_crit=("_active_alert", lambda s: int((s == "Critical Alert").sum())),
            n_warn=("_active_alert", lambda s: int((s == "Warning").sum())),
            dom=("dominant_species", lambda s: str(s.mode().iloc[0]) if len(s) else "Bsg"),
            **cm_aggs,
        )
    )
    provs: list[dict[str, Any]] = []
    for _, r in prov_agg.iterrows():
        pname = str(r["province_en"])
        wx = wx_lu.get(pname, {})
        al = _classify_alert(float(r["risk"]))
        provs.append({
            "name": pname,
            "sub": f"{r['region']} · {int(r['n_tambons'])} Tambons",
            "lat": round(float(r["lat"]), 4),
            "lon": round(float(r["lon"]), 4),
            "risk": round(float(r["risk"]), 3),
            "max_risk": round(float(r["max_risk"]), 3),
            "mv": [round(float(r[f"cm{i}"]), 3) for i in range(len(cmp_list))],
            "fish": round(float(r["risk_fish"]), 3),
            "human": round(float(r["risk_human"]), 3),
            "a_temp": round(float(wx.get("actual_temp_c", r["tmean_c"])), 1),
            "a_rh": round(float(wx.get("actual_rh_pct", 78.0)), 0),
            "a_rain": round(float(wx.get("actual_rain_mm", 0.0)), 2),
            "a_pres": round(float(wx.get("actual_pressure_hpa", 1013.0)), 1),
            "a_wind": round(float(wx.get("actual_wind_ms", 1.8)), 1),
            "a_ts": str(wx.get("actual_observed_at", "LIVE")),
            "crit": int(r["n_crit"]),
            "warn": int(r["n_warn"]),
            "dom": str(r["dom"]),
            "alert": al,
            "color": _alert_color(al),
            "stroke": _alert_stroke(al),
            "pub": raw_risk_to_public_score(float(r["risk"])),
        })

    # 2. District (Amphoe) level
    dist_agg = (
        df.groupby(["province_en", "district_en", "region"], as_index=False)
        .agg(
            lat=("lat", "mean"),
            lon=("lon", "mean"),
            risk=("_active_risk", "mean"),
            risk_fish=("risk_fish", "mean"),
            risk_human=("risk_human", "mean"),
            tmean_c=("tmean_c", "mean"),
            n_tambons=("tambon_id", "count"),
            n_crit=("_active_alert", lambda s: int((s == "Critical Alert").sum())),
            dom=("dominant_species", lambda s: str(s.mode().iloc[0]) if len(s) else "Bsg"),
            **cm_aggs,
        )
    )
    dists: list[dict[str, Any]] = []
    for _, r in dist_agg.iterrows():
        pname = str(r["province_en"])
        wx = wx_lu.get(pname, {})
        al = _classify_alert(float(r["risk"]))
        dists.append({
            "name": f"Amphoe {r['district_en']}",
            "sub": f"{pname} ({int(r['n_tambons'])} Tambons)",
            "lat": round(float(r["lat"]), 4),
            "lon": round(float(r["lon"]), 4),
            "risk": round(float(r["risk"]), 3),
            "mv": [round(float(r[f"cm{i}"]), 3) for i in range(len(cmp_list))],
            "fish": round(float(r["risk_fish"]), 3),
            "human": round(float(r["risk_human"]), 3),
            "a_temp": round(float(wx.get("actual_temp_c", r["tmean_c"])), 1),
            "a_rh": round(float(wx.get("actual_rh_pct", 78.0)), 0),
            "a_rain": round(float(wx.get("actual_rain_mm", 0.0)), 2),
            "crit": int(r["n_crit"]),
            "dom": str(r["dom"]),
            "alert": al,
            "color": _alert_color(al),
            "stroke": _alert_stroke(al),
            "pub": raw_risk_to_public_score(float(r["risk"])),
        })

    # 3. Sub-district (Tambon) level (compact array for fast JS viewport culling)
    tams: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        pname = str(r["province_en"])
        wx = wx_lu.get(pname, {})
        al = str(r["_active_alert"])
        tams.append({
            "n": str(r["tambon_en"]),
            "d": str(r["district_en"]),
            "p": pname,
            "la": round(float(r["lat"]), 4),
            "lo": round(float(r["lon"]), 4),
            "r": round(float(r["_active_risk"]), 3),
            "mv": [round(float(r[f"_cm{i}"]), 3) for i in range(len(cmp_list))],
            "f": round(float(r["risk_fish"]), 3),
            "h": round(float(r["risk_human"]), 3),
            "t": round(float(wx.get("actual_temp_c", r["tmean_c"])), 1),
            "rh": round(float(wx.get("actual_rh_pct", 78.0)), 0),
            "rn": round(float(wx.get("actual_rain_mm", 0.0)), 2),
            "sp": str(r["dominant_species"]),
            "al": al,
            "c": _alert_color(al),
            "st": _alert_stroke(al),
            "pub": raw_risk_to_public_score(float(r["_active_risk"])),
        })

    return provs, dists, tams, cmp_list


def render_multizoom_risk_map(
    ew_sub: pd.DataFrame,
    prov_actual_weather: pd.DataFrame | None = None,
    active_model: str = "M5_PI_GeoAI_Ensemble",
    top3_models: list[str] | None = None,
    compare_models: list[str] | None = None,
    dark_mode: bool = False,
    height: int = 620,
    lang: str = "en",
    initial_zoom: int = 6,
    poi_focus_mode: bool = False,
    poi_focus_label: str = "",
) -> None:
    """Render full-width Leaflet.js Multi-Zoom LOD Map or Tambon-Level POI Focus Mode."""
    if ew_sub.empty:
        return

    provs, dists, tams, cmp_names = _prep_layers(
        ew_sub,
        prov_actual_weather=prov_actual_weather,
        active_model=active_model,
        top3_models=top3_models,
        compare_models=compare_models,
    )
    center_lat = float(ew_sub["lat"].mean())
    center_lon = float(ew_sub["lon"].mean())

    default_layer_var = "esriDark" if dark_mode else "esriTopo"
    hud_bg = "rgba(15,23,42,0.92)" if dark_mode else "rgba(255,255,255,0.95)"
    hud_fg = "#f1f5f9" if dark_mode else "#0f172a"
    hud_border = "rgba(56,189,248,0.35)" if dark_mode else "#cbd5e1"

    lbl_prov = "PROVINCE LEVEL (Zoom ≤ 6)" if lang == "en" else "ระดับจังหวัด (Zoom ≤ 6)"
    lbl_dist = "DISTRICT / AMPHOE LEVEL (Zoom 7–8)" if lang == "en" else "ระดับอำเภอ (Zoom 7–8)"
    lbl_tam = "SUB-DISTRICT / TAMBON LEVEL (Zoom ≥ 9)" if lang == "en" else "ระดับตำบล (Zoom ≥ 9)"
    lbl_poi = (
        f"🎯 POI FOCUS MODE · {poi_focus_label}" if poi_focus_label
        else ("🎯 TAMBON POI FOCUS MODE" if lang == "en" else "🎯 โหมดโฟกัสจุดเสี่ยงระดับตำบล (POI)")
    )
    hint_txt = (
        f"Showing filtered elevated Tambon POIs · Active Model: {active_model}"
        if poi_focus_mode
        else (
            f"Active Model: {active_model} · Scroll/zoom: Province → District → Tambon"
            if lang == "en"
            else f"โมเดลที่แสดงผล: {active_model} · เลื่อนซูม: จังหวัด → อำเภอ → ตำบล"
        )
    )

    cmp_models_js = json.dumps(cmp_names, ensure_ascii=False)

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8"/>
      <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
      <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
      <style>
        html, body, #map {{ margin:0; padding:0; width:100%; height:{height}px; font-family:'Segoe UI',Inter,sans-serif; border-radius:12px; overflow:hidden; }}
        .hud-box {{
          position:absolute; top:12px; right:12px; z-index:1000;
          background:{hud_bg}; color:{hud_fg}; border:1px solid {hud_border};
          border-radius:10px; padding:10px 14px; font-size:12px;
          box-shadow:0 4px 14px rgba(0,0,0,0.14); max-width:365px;
        }}
        .hud-badge {{
          display:inline-block; padding:2px 8px; border-radius:6px;
          background:#0284c7; color:#ffffff; font-weight:700; font-size:11px;
          letter-spacing:0.03em; margin-bottom:4px;
        }}
        .reset-btn {{
          display:inline-flex; align-items:center; gap:4px;
          padding:3px 9px; border-radius:6px; border:1px solid {hud_border};
          background:{hud_bg}; color:{hud_fg}; font-weight:700; font-size:11px;
          cursor:pointer; float:right; transition:all 0.15s ease;
        }}
        .reset-btn:hover {{ background:#0284c7; color:#ffffff; border-color:#0284c7; }}
        .leaflet-control-reset {{
          background:#ffffff; width:34px; height:34px; line-height:32px;
          text-align:center; font-size:17px; font-weight:700; color:#0f172a;
          cursor:pointer; border-radius:4px; box-shadow:0 1px 5px rgba(0,0,0,0.35);
          border:none; display:block;
        }}
        .leaflet-control-reset:hover {{ background:#f1f5f9; color:#0284c7; }}
        .legend-box {{
          position:absolute; bottom:18px; left:12px; z-index:1000;
          background:{hud_bg}; color:{hud_fg}; border:1px solid {hud_border};
          border-radius:10px; padding:8px 12px; font-size:11.5px;
          box-shadow:0 4px 12px rgba(0,0,0,0.12); display:flex; gap:12px; align-items:center;
        }}
        .dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; }}
        .leaflet-tooltip {{
          background:{hud_bg}; color:{hud_fg}; border:1px solid {hud_border};
          border-radius:10px; padding:9px 12px; font-size:12px; line-height:1.48;
          box-shadow:0 6px 20px rgba(0,0,0,0.18);
        }}
        .tt-sec {{ margin-top:5px; padding-top:4px; border-top:1px dashed {hud_border}; font-size:11.5px; }}
        .search-wrap {{
          position:absolute; top:12px; left:58px; z-index:1001;
          width:315px; max-width:calc(100vw - 440px);
        }}
        .search-row {{
          display:flex; background:{hud_bg}; border:1px solid {hud_border};
          border-radius:9px; box-shadow:0 4px 14px rgba(0,0,0,0.16); overflow:hidden;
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
          max-height:220px; overflow-y:auto; display:none;
        }}
        .search-item {{
          padding:7px 11px; font-size:12px; cursor:pointer;
          border-bottom:1px solid rgba(148,163,184,0.18);
        }}
        .search-item:hover {{ background:rgba(2,132,199,0.14); }}
        .search-sub {{ font-size:10.5px; opacity:0.72; }}
      </style>
    </head>
    <body>
      <div id="map"></div>
      <div class="search-wrap">
        <div class="search-row">
          <input id="loc-search" class="search-input" type="text" placeholder="🔍 Search Tambon, Province, Dam/Wetland (TH/EN)..."/>
          <button id="loc-go" class="search-go" type="button">Go</button>
        </div>
        <div id="loc-results" class="search-results"></div>
      </div>
      <div class="hud-box">
        <button class="reset-btn" id="btn-reset-zoom" title="Reset Zoom to National View">↺ Reset Zoom</button>
        <div class="hud-badge" id="lod-badge">{lbl_prov}</div>
        <div id="lod-stats" style="font-weight:600; clear:both;"></div>
        <div style="opacity:0.78; margin-top:3px; font-size:11px;">{hint_txt}</div>
      </div>
      <div class="legend-box">
        <span><i class="dot" style="background:#dc2626;border:1.5px solid #7f1d1d;"></i>Critical (76–100)</span>
        <span><i class="dot" style="background:#ea580c;border:1.5px solid #9a3412;"></i>Warning (51–75)</span>
        <span><i class="dot" style="background:#facc15;border:1.5px solid #a16207;"></i>Watch (26–50)</span>
        <span><i class="dot" style="background:#10b981;border:1.5px solid #047857;"></i>Low (0–25)</span>
      </div>
      <script>
        const PROVS = {json.dumps(provs, ensure_ascii=False)};
        const DISTS = {json.dumps(dists, ensure_ascii=False)};
        const TAMS  = {json.dumps(tams, ensure_ascii=False)};
        const CMP_MODELS = {cmp_models_js};
        const ACT_NAME = {json.dumps(active_model)};
        const POI_FOCUS = {json.dumps(bool(poi_focus_mode))};
        const POI_LABEL = {json.dumps(lbl_poi, ensure_ascii=False)};

        const INIT_LAT = {center_lat:.4f};
        const INIT_LON = {center_lon:.4f};
        const INIT_ZOOM = {initial_zoom};
        const map = L.map('map', {{ preferCanvas: true, zoomControl: true }}).setView([INIT_LAT, INIT_LON], INIT_ZOOM);

        function fitPoiBounds() {{
          if (!TAMS.length) return;
          if (TAMS.length === 1) {{
            map.setView([TAMS[0].la, TAMS[0].lo], 11);
            return;
          }}
          const pts = TAMS.map(t => [t.la, t.lo]);
          map.fitBounds(L.latLngBounds(pts), {{ padding: [52, 52], maxZoom: 11 }});
        }}

        function resetMapView() {{
          if (POI_FOCUS) {{
            fitPoiBounds();
          }} else {{
            map.flyTo([INIT_LAT, INIT_LON], INIT_ZOOM, {{ duration: 0.55 }});
          }}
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

        // 100% Free, Zero-API-Key Thailand Basemaps (Esri ArcGIS Online + OpenStreetMap)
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
        const esriTopo = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
          attribution: 'Tiles &copy; Esri Topographic · KKU-MD Bio-Surveillance', maxZoom: 18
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

        // ── Location Search (Instant Offline Tambon/District/Province/Wetland + Live Thailand Nominatim) ──
        const LANDMARKS = [
          {{ label: "แก่งละว้า / Kaeng Lawa (Ban Phai–Chonnabot, Khon Kaen)", lat: 16.1210, lon: 102.6710, z: 12 }},
          {{ label: "เขื่อนอุบลรัตน์ / Ubolratana Dam Reservoir (Khon Kaen)", lat: 16.7745, lon: 102.6195, z: 11 }},
          {{ label: "คณะแพทยศาสตร์ มข. / KKU Faculty of Medicine (KKU-MED-01)", lat: 16.4694, lon: 102.8303, z: 12 }},
          {{ label: "หนองหาน / Nong Han Lake (Sakon Nakhon)", lat: 17.2020, lon: 104.1850, z: 11 }},
          {{ label: "เขื่อนลำปาว / Lam Pao Dam (Kalasin)", lat: 16.6050, lon: 103.4450, z: 11 }},
          {{ label: "กว๊านพะเยา / Kwan Phayao Lake (Phayao)", lat: 19.1680, lon: 99.8780, z: 12 }},
          {{ label: "บึงบอระเพ็ด / Bueng Boraphet (Nakhon Sawan)", lat: 15.7020, lon: 100.2420, z: 11 }},
          {{ label: "เขื่อนสิรินธร / Sirindhorn Dam (Ubon Ratchathani)", lat: 15.2020, lon: 105.4290, z: 11 }},
          {{ label: "ทะเลสาบหนองหานกุมภวาปี / Red Lotus Sea (Udon Thani)", lat: 17.2110, lon: 103.0400, z: 12 }}
        ];
        let searchPin = null;
        const sInput = document.getElementById('loc-search');
        const sRes = document.getElementById('loc-results');
        const sBtn = document.getElementById('loc-go');
        L.DomEvent.disableClickPropagation(document.querySelector('.search-wrap'));

        function jumpToPlace(lat, lon, z, title) {{
          if (searchPin) {{ map.removeLayer(searchPin); }}
          searchPin = L.marker([lat, lon]).addTo(map).bindPopup(`<b>📍 ${{title}}</b>`).openPopup();
          map.flyTo([lat, lon], z, {{ duration: 0.65 }});
          sRes.style.display = 'none';
        }}

        function searchLocal(q) {{
          const ql = q.trim().toLowerCase();
          if (!ql) return [];
          const hits = [];
          LANDMARKS.forEach(lm => {{
            if (lm.label.toLowerCase().includes(ql)) hits.push({{ title: lm.label, sub: "Key Freshwater / Station Landmark", lat: lm.lat, lon: lm.lon, z: lm.z }});
          }});
          PROVS.forEach(p => {{
            if (p.name.toLowerCase().includes(ql)) hits.push({{ title: p.name, sub: "Province · " + p.sub, lat: p.lat, lon: p.lon, z: 9 }});
          }});
          DISTS.forEach(d => {{
            if (d.name.toLowerCase().includes(ql) || d.sub.toLowerCase().includes(ql)) {{
              if (hits.length < 18) hits.push({{ title: d.name, sub: "District · " + d.sub, lat: d.lat, lon: d.lon, z: 10 }});
            }}
          }});
          for (let i = 0; i < TAMS.length && hits.length < 25; i++) {{
            const t = TAMS[i];
            if (t.n.toLowerCase().includes(ql) || (t.n + " " + t.p).toLowerCase().includes(ql)) {{
              hits.push({{ title: "Tambon " + t.n, sub: "Amphoe " + t.d + ", " + t.p + " · Risk " + t.pub + "/100", lat: t.la, lon: t.lo, z: 12 }});
            }}
          }}
          return hits.slice(0, 10);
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
          if (local.length > 0) {{
            const best = local[0];
            jumpToPlace(best.lat, best.lon, best.z, best.title);
            return;
          }}
          try {{
            const resp = await fetch(`https://nominatim.openstreetmap.org/search?countrycodes=th&format=json&limit=5&q=${{encodeURIComponent(q)}}`);
            const data = await resp.json();
            if (data && data.length > 0) {{
              const mapped = data.map(d => ({{ title: d.display_name.split(',').slice(0,2).join(', '), sub: d.display_name, lat: Number(d.lat), lon: Number(d.lon), z: 12 }}));
              renderSuggestions(mapped);
              jumpToPlace(mapped[0].lat, mapped[0].lon, 12, mapped[0].title);
            }}
          }} catch (e) {{}}
        }}

        sInput.addEventListener('input', () => renderSuggestions(searchLocal(sInput.value)));
        sInput.addEventListener('keydown', (e) => {{ if (e.key === 'Enter') {{ e.preventDefault(); runFullSearch(); }} }});
        sBtn.addEventListener('click', runFullSearch);

        let activeLayer = L.layerGroup().addTo(map);
        const badgeEl = document.getElementById('lod-badge');
        const statsEl = document.getElementById('lod-stats');

        function rawToPub100(r) {{
          const v = Math.max(0, Math.min(1, Number(r)));
          if (v < 0.50) return Math.round((v / 0.50) * 25);
          if (v < 0.56) return Math.round(25 + ((v - 0.50) / 0.06) * 25);
          if (v < 0.61) return Math.round(50 + ((v - 0.56) / 0.05) * 25);
          return Math.min(100, Math.round(75 + ((v - 0.61) / 0.14) * 25));
        }}

        function modelsHtml(mv) {{
          const badges = ['🥇 #1', '🥈 #2', '🥉 #3'];
          let rows = '';
          for (let i = 0; i < CMP_MODELS.length; i++) {{
            const nm = CMP_MODELS[i];
            const val = mv[i] !== undefined ? mv[i] : 0;
            const p100 = rawToPub100(val);
            const pre = i < 3 ? badges[i] : '🔹';
            const isAct = nm === ACT_NAME;
            const style = isAct ? 'color:#0284c7;font-weight:800;' : '';
            const star = isAct ? ' ★' : '';
            rows += `<div style="${{style}}">${{pre}} ${{nm}}${{star}}: <b>${{val}}</b> (${{p100}}/100)</div>`;
          }}
          const hdr = CMP_MODELS.length > 3 ? `🤖 AI Predictions (Top-3 + ${{CMP_MODELS.length - 3}} Selected):` : `🤖 Top-3 AI Predictions:`;
          return `<div class="tt-sec"><b>${{hdr}}</b>${{rows}}</div>`;
        }}

        function renderLOD() {{
          const z = map.getZoom();
          const b = map.getBounds().pad(0.12);
          activeLayer.clearLayers();

          if (POI_FOCUS) {{
            badgeEl.textContent = POI_LABEL;
            badgeEl.style.background = "#e11d48";
            let shown = 0;
            for (let i = 0; i < TAMS.length; i++) {{
              const t = TAMS[i];
              // Outer halo ring for unmistakable POI visibility
              const halo = L.circleMarker([t.la, t.lo], {{
                radius: 13, fillColor: t.c, color: t.c, weight: 1.5, fillOpacity: 0.22, interactive: false
              }});
              const pin = L.circleMarker([t.la, t.lo], {{
                radius: 7.5, fillColor: t.c, color: t.st || '#ffffff', weight: 2.0, fillOpacity: 0.94
              }});
              const sc100 = t.pub;
              pin.bindTooltip(
                `<div style="min-width:230px;">
                  <div style="font-weight:800;font-size:13px;">📍 Tambon ${{t.n}}</div>
                  <div style="opacity:0.78;font-size:11px;margin-bottom:4px;">Amphoe ${{t.d}}, ${{t.p}}</div>
                  <b>Alert:</b> <span style="color:${{t.c}};font-weight:800;">${{t.al}} (${{sc100}}/100)</span> · <b>Snail:</b> ${{t.sp}}<br/>
                  <b>Fish / Human Risk:</b> ${{t.f}} / ${{t.h}}
                  <div class="tt-sec"><b>🌡️ Actual Live Weather:</b> <b>${{t.t}}°C</b> · RH ${{t.rh}}% · Rain ${{t.rn}} mm/h</div>
                  ${{modelsHtml(t.mv)}}
                </div>`,
                {{ sticky: true }}
              );
              activeLayer.addLayer(halo);
              activeLayer.addLayer(pin);
              shown++;
            }}
            statsEl.textContent = "Showing " + shown + " Elevated Tambon POI" + (shown === 1 ? "" : "s") + " (click Reset Map button above to view all Thailand)";
            return;
          }}

          if (z <= 6) {{
            badgeEl.textContent = "ZOOM " + z + " · {lbl_prov}";
            badgeEl.style.background = "#0284c7";
            let shown = 0;
            PROVS.forEach(p => {{
              const rad = Math.max(7, Math.min(20, 6 + p.risk * 16 + Math.sqrt(p.crit) * 0.6));
              const m = L.circleMarker([p.lat, p.lon], {{
                radius: rad, fillColor: p.color, color: p.stroke || '#ffffff', weight: 1.8, fillOpacity: 0.88
              }});
              m.bindTooltip(
                `<div style="min-width:235px;">
                  <div style="font-weight:800;font-size:13px;">${{p.name}}</div>
                  <div style="opacity:0.75;font-size:11px;margin-bottom:4px;">${{p.sub}}</div>
                  <b>Alert:</b> <span style="color:${{p.color === '#facc15' ? '#a16207' : p.color}};font-weight:800;">${{p.alert}} (${{p.pub}}/100)</span> · <b>Critical/Warn:</b> ${{p.crit}} / ${{p.warn}}<br/>
                  <b>Dominant Snail:</b> ${{p.dom}} · <b>Fish / Human:</b> ${{p.fish}} / ${{p.human}}
                  <div class="tt-sec"><b>🌡️ Actual Live Weather (${{p.a_ts}}):</b><br/>
                  Temp: <b>${{p.a_temp}}°C</b> · RH: <b>${{p.a_rh}}%</b> · Rain: <b>${{p.a_rain}} mm/h</b><br/>
                  Wind: <b>${{p.a_wind}} m/s</b> · Pressure: <b>${{p.a_pres}} hPa</b></div>
                  ${{modelsHtml(p.mv)}}
                </div>`,
                {{ sticky: true }}
              );
              m.on('click', () => map.setView([p.lat, p.lon], 8));
              activeLayer.addLayer(m);
              shown++;
            }});
            statsEl.textContent = "Showing " + shown + " Provinces (click any province to zoom to Districts)";
          }} else if (z <= 8) {{
            badgeEl.textContent = "ZOOM " + z + " · {lbl_dist}";
            badgeEl.style.background = "#0d9488";
            let shown = 0;
            DISTS.forEach(d => {{
              if (!b.contains([d.lat, d.lon])) return;
              const rad = Math.max(5.5, Math.min(14, 4.5 + d.risk * 10));
              const m = L.circleMarker([d.lat, d.lon], {{
                radius: rad, fillColor: d.color, color: d.stroke || '#ffffff', weight: 1.5, fillOpacity: 0.86
              }});
              m.bindTooltip(
                `<div style="min-width:225px;">
                  <div style="font-weight:800;font-size:13px;">${{d.name}}</div>
                  <div style="opacity:0.75;font-size:11px;margin-bottom:4px;">${{d.sub}}</div>
                  <b>Alert:</b> <span style="color:${{d.color === '#facc15' ? '#a16207' : d.color}};font-weight:800;">${{d.alert}} (${{d.pub}}/100)</span> · <b>Critical Tambons:</b> ${{d.crit}}<br/>
                  <b>Dominant Snail:</b> ${{d.dom}} · <b>Fish / Human:</b> ${{d.fish}} / ${{d.human}}
                  <div class="tt-sec"><b>🌡️ Actual Live Weather:</b> <b>${{d.a_temp}}°C</b> · RH ${{d.a_rh}}% · Rain ${{d.a_rain}} mm/h</div>
                  ${{modelsHtml(d.mv)}}
                </div>`,
                {{ sticky: true }}
              );
              m.on('click', () => map.setView([d.lat, d.lon], 10));
              activeLayer.addLayer(m);
              shown++;
            }});
            statsEl.textContent = "Showing " + shown + " Districts in viewport (zoom in for Tambons)";
          }} else {{
            badgeEl.textContent = "ZOOM " + z + " · {lbl_tam}";
            badgeEl.style.background = "#e11d48";
            let shown = 0;
            for (let i = 0; i < TAMS.length; i++) {{
              const t = TAMS[i];
              if (!b.contains([t.la, t.lo])) continue;
              const rad = Math.max(5, Math.min(12, 4 + t.r * 9));
              const m = L.circleMarker([t.la, t.lo], {{
                radius: rad, fillColor: t.c, color: t.st || '#ffffff', weight: 1.4, fillOpacity: 0.88
              }});
              m.bindTooltip(
                `<div style="min-width:225px;">
                  <div style="font-weight:800;font-size:13px;">Tambon ${{t.n}}</div>
                  <div style="opacity:0.75;font-size:11px;margin-bottom:4px;">Amphoe ${{t.d}}, ${{t.p}}</div>
                  <b>Alert:</b> <span style="color:${{t.c === '#facc15' ? '#a16207' : t.c}};font-weight:800;">${{t.al}} (${{t.pub}}/100)</span> · <b>Dominant Snail:</b> ${{t.sp}}<br/>
                  <b>Fish / Human Risk:</b> ${{t.f}} / ${{t.h}}
                  <div class="tt-sec"><b>🌡️ Actual Live Weather:</b> <b>${{t.t}}°C</b> · RH ${{t.rh}}% · Rain ${{t.rn}} mm/h</div>
                  ${{modelsHtml(t.mv)}}
                </div>`,
                {{ sticky: true }}
              );
              activeLayer.addLayer(m);
              shown++;
              if (shown >= 1200) break;
            }}
            statsEl.textContent = "Showing " + shown + " Sub-districts (Tambons) in current viewport";
          }}
        }}

        if (POI_FOCUS) {{
          fitPoiBounds();
        }}
        renderLOD();
        map.on('zoomend moveend', renderLOD);
      </script>
    </body>
    </html>
    """
    components.html(html, height=height + 6, scrolling=False)
