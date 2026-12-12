# OV-GeoAI-v3 · Clinical Bio-Surveillance & Multi-Host GeoAI Forecasting Platform

An end-to-end subdistrict (Tambon) spatiotemporal GeoAI surveillance, multi-host mechanistic ODE, and climate range-shift platform for *Opisthorchis viverrini* across Thailand, developed for Faculty of Medicine, Khon Kaen University (KKU-MD Weather Station Network).

## Key Capabilities
- **Unified Real-Time Single Source of Truth (SSOT):** Live weather telemetry drives genuine forward inference across trained multi-family models (`M0` Coupled 5-Host ODE, `M1` Spatial GAM, `M2a–d` GBDT/RF, `M3a–b` BiLSTM/TCN-Transformer, `M4` River-Basin ST-GNN, `M5` Physics-Informed OOF Ensemble + Split Conformal 90% CI).
- **100% Unified Leaflet.js Map Engine:** Multi-Zoom LOD (Province → District → Tambon), 6 free zero-API-key Thailand basemaps (`Esri Topographic / River Basins` default), Location Search, 60 FPS Time-Lapse & What-If Simulator, and Synchronized 3-Panel *Bithynia* spp. (`Bs.g.`, `B.f.`, `Bs.s.`) maps.
- **Continuous Past (Actual) → NOW → Future (Prediction) Telemetry:** Hourly (`-72h` to `+48h`) and Daily (`-14d` to `+30d`) monitoring plus operational early warning (`Day +1` to `+180`) and 3-GCM CMIP6 decadal projections (`2020–2150`).
- **WorldClim-Aligned GIS Export & Dissertation Studio:** Export EPSG:4326 Float32 GeoTIFF (`.tif`), QGIS `.qml` + Esri `.clr` bundles (`.zip`), OGC GeoPackage (`.gpkg`), and 300-DPI publication figures.

## Deploying on Streamlit Community Cloud
1. **Main file path:** `streamlit_app.py` (or `src/webapp/frontend/app.py`)
2. **Optional Live Weather Secret (Settings → Secrets):**
   ```toml
   OPENWEATHERMAP_API_KEY = "your_openweathermap_api_key"
   WEATHER_CACHE_TTL = 900
   ```
   *(If unset, the platform automatically uses live Thailand aviation METAR + Open-Meteo telemetry.)*
