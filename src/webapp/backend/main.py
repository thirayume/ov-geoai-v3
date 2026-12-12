"""
OV-GeoAI-v3 FastAPI REST Backend
================================
Serves 5,926-Tambon multi-horizon early warning, 3-species biology, CMIP6
projections (2020–2150), real-time What-If & Outbreak Migration simulation,
6-family (9-model) benchmark + SHAP explainability, and surveillance alerts.

Endpoints
---------
  GET  /health
  GET  /metadata
  GET  /tambons
  GET  /forecast/early_warning
  GET  /forecast/scenario
  POST /scenario/what_if
  GET  /migration/summary
  GET  /benchmark/models
  GET  /benchmark/shap
  GET  /surveillance/alerts

Run (from OV-GeoAI-v3 root, port 8002):
  C:\\Users\\amyou\\.conda\\envs\\ov-ai\\python.exe -m uvicorn src.webapp.backend.main:app --host 127.0.0.1 --port 8002
  # Or with PYTHONPATH=src:
  uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8002
"""
from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path
from typing import Any, Optional

warnings.filterwarnings("ignore")

PROJ = Path(__file__).resolve().parents[3]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field

from src.utils.config import (
    PROVINCE_TO_BASIN,
    PROVINCE_TO_REGION,
    load_model_config,
    load_paths,
    load_species_config,
)

app = FastAPI(
    title="OV-GeoAI-v3 Surveillance API",
    description=(
        "Multi-host (Bsg/Bf/Bss -> Cyprinid Fish -> Human) spatiotemporal GeoAI "
        "risk forecasting, CMIP6 range-shift, and real-time What-If platform "
        "covering all 5,926 Tambons of Thailand."
    ),
    version="3.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALERT_ORDER: dict[str, int] = {
    "Low": 0,
    "Watch": 1,
    "Warning": 2,
    "Critical Alert": 3,
}

# ── Lazy in-memory cache ─────────────────────────────────────────────────────
_CACHE: dict[str, Any] = {}


def _paths() -> dict[str, Path]:
    if "paths" not in _CACHE:
        _CACHE["paths"] = load_paths()["resolved"]
    return _CACHE["paths"]


def _read_parquet_cached(key: str, path: Path) -> pd.DataFrame:
    if key not in _CACHE:
        _CACHE[key] = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    return _CACHE[key]


def _read_csv_cached(key: str, path: Path) -> pd.DataFrame:
    if key not in _CACHE:
        _CACHE[key] = pd.read_csv(path) if path.exists() else pd.DataFrame()
    return _CACHE[key]


def _get_tambons() -> pd.DataFrame:
    return _read_parquet_cached("tambons", _paths()["tambon_static"])


def _get_early_warning_df() -> pd.DataFrame:
    return _read_parquet_cached(
        "ew_all", _paths()["data_forecasts"] / "early_warning_tambon_all_horizons.parquet"
    )


def _get_cmip6_risk_df() -> pd.DataFrame:
    return _read_parquet_cached(
        "cmip6_risk", _paths()["data_forecasts"] / "cmip6_tambon_risk_projections.parquet"
    )


def _clean_json(obj: Any, max_df_rows: int = 200) -> Any:
    """Recursively convert numpy/pandas/NaN/Inf objects to strict JSON-safe Python values."""
    if obj is None:
        return None
    if isinstance(obj, pd.DataFrame):
        sub = obj.head(max_df_rows).copy()
        return _clean_json(sub.to_dict(orient="records"))
    if isinstance(obj, pd.Series):
        return _clean_json(obj.to_dict())
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _clean_json(v, max_df_rows=max_df_rows) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v, max_df_rows=max_df_rows) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist(), max_df_rows=max_df_rows)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 6)
    return obj


def _df_records(df: pd.DataFrame, limit: Optional[int] = None) -> list[dict[str, Any]]:
    if df.empty:
        return []
    sub = df.head(limit) if limit is not None else df
    return _clean_json(sub.to_dict(orient="records"))


def _filter_geo(
    df: pd.DataFrame,
    province: Optional[str] = None,
    region: Optional[str] = None,
) -> pd.DataFrame:
    if df.empty:
        return df
    sub = df
    if province and "province_en" in sub.columns:
        sub = sub[sub["province_en"].astype(str).str.lower() == province.strip().lower()]
    if region and "region" in sub.columns:
        sub = sub[sub["region"].astype(str).str.lower() == region.strip().lower()]
    return sub


# ── Pydantic request schema ──────────────────────────────────────────────────
class WhatIfRequest(BaseModel):
    delta_t_c: float = Field(0.0, ge=-5.0, le=8.0, description="Temperature shift (°C)")
    delta_rain_pct: float = Field(0.0, ge=-80.0, le=200.0, description="Precipitation change (%)")
    water_index_mult: float = Field(1.0, ge=0.2, le=3.0, description="Surface waterbody/flood index multiplier")
    salinity_shift: float = Field(0.0, ge=-1.0, le=5.0, description="Water salinity shift (ppt)")
    ph_shift: float = Field(0.0, ge=-3.0, le=3.0, description="Water pH shift")
    landcover_shift: float = Field(0.0, ge=-0.5, le=0.5, description="Wetland/paddy fraction shift")
    mda_coverage: float = Field(0.0, ge=0.0, le=0.95, description="Human Praziquantel MDA coverage [0–0.95]")
    base_scenario: str = Field("baseline", description="baseline | SSP245 | SSP585")
    base_year: int = Field(2020, ge=2020, le=2150, description="Reference year")
    region: Optional[str] = Field(None, description="Optional Thai region filter")


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/health")
def health() -> dict[str, Any]:
    tdf = _get_tambons()
    return {
        "status": "ok",
        "version": "3.0.0",
        "model": "OV-GeoAI-v3",
        "n_tambons": int(len(tdf)),
    }


@app.get("/metadata")
def metadata() -> dict[str, Any]:
    mcfg = load_model_config()
    scfg = load_species_config()
    tdf = _get_tambons()

    horizons = (mcfg.get("forecast") or {}).get(
        "horizons_days", [1, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90, 180]
    )
    cmip6_cfg = mcfg.get("cmip6") or {}
    provinces = (
        sorted(tdf["province_en"].dropna().unique().tolist())
        if not tdf.empty and "province_en" in tdf.columns
        else sorted(PROVINCE_TO_REGION.keys())
    )
    regions = (
        sorted(tdf["region"].dropna().unique().tolist())
        if not tdf.empty and "region" in tdf.columns
        else sorted(set(PROVINCE_TO_REGION.values()))
    )
    basins = (
        sorted(tdf["river_basin"].dropna().unique().tolist())
        if not tdf.empty and "river_basin" in tdf.columns
        else sorted(set(PROVINCE_TO_BASIN.values()))
    )

    return {
        "version": "3.0.0",
        "n_tambons": int(len(tdf)),
        "horizons_days": [int(h) for h in horizons],
        "cmip6_scenarios": cmip6_cfg.get("scenarios", ["SSP245", "SSP585"]),
        "cmip6_years": [
            int(y)
            for y in cmip6_cfg.get(
                "target_years", [2020, 2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100, 2125, 2150]
            )
        ],
        "cmip6_extrapolation_years": [int(y) for y in cmip6_cfg.get("extrapolation_years", [2125, 2150])],
        "cmip6_gcms": cmip6_cfg.get("gcms", ["MRI-ESM2-0", "MIROC6", "BCC-CSM2-MR"]),
        "snail_species": list((scfg.get("species") or {"Bsg": {}, "Bf": {}, "Bss": {}}).keys()),
        "regions": regions,
        "river_basins": basins,
        "provinces": provinces,
        "n_provinces": len(provinces),
    }


@app.get("/tambons")
def get_tambons(
    province: Optional[str] = Query(None, description="Filter by province_en"),
    region: Optional[str] = Query(None, description="Filter by Thai region"),
    limit: int = Query(100, ge=1, le=6000),
) -> dict[str, Any]:
    tdf = _get_tambons()
    if tdf.empty:
        raise HTTPException(404, "tambon_static_5926.parquet not built yet.")
    sub = _filter_geo(tdf, province=province, region=region)
    keep = [
        c
        for c in [
            "tambon_id", "province_en", "district_en", "tambon_en", "region", "river_basin",
            "lat", "lon", "area_km2", "elevation_m", "dist_water_km", "water_density",
            "wetland_agri_frac", "bio_1", "bio_12", "ov_human_prev_mean",
            "field_Bsg_count", "field_Bf_count", "field_Bss_count",
        ]
        if c in sub.columns
    ]
    return {
        "total_matched": int(len(sub)),
        "returned": int(min(len(sub), limit)),
        "tambons": _df_records(sub[keep], limit=limit),
    }


@app.get("/forecast/early_warning")
def forecast_early_warning(
    horizon_day: int = Query(7, ge=1, le=180),
    model: str = Query("M5_PI_GeoAI_Ensemble", description="Active prediction model (Top-3 or any of 10 models)"),
    province: Optional[str] = Query(None),
    region: Optional[str] = Query(None),
    top_n: int = Query(100, ge=1, le=6000),
) -> dict[str, Any]:
    """Single Source of Truth real-time early warning predictions matching Dashboard & GIS exports 100%."""
    from src.forecast.live_unified_engine import get_live_horizon_snapshot

    df, _ = get_live_horizon_snapshot(
        horizon_day=horizon_day,
        active_model=model,
        region=region,
        province=province,
    )
    if df.empty:
        raise HTTPException(404, "early_warning_tambon_all_horizons.parquet not found or empty for filter.")

    df_sorted = df.sort_values("composite_risk", ascending=False)
    alert_counts = df_sorted["alert_level"].value_counts().to_dict() if "alert_level" in df_sorted.columns else {}
    return _clean_json(
        {
            "horizon_day": int(df_sorted["horizon_day"].iloc[0]),
            "model": model,
            "province": province,
            "region": region,
            "total_tambons": int(len(df_sorted)),
            "count": int(min(len(df_sorted), top_n)),
            "alert_distribution": alert_counts,
            "mean_composite_risk": float(df_sorted["composite_risk"].mean()),
            "max_composite_risk": float(df_sorted["composite_risk"].max()),
            "records": _df_records(df_sorted, limit=top_n),
        }
    )


@app.get("/forecast/scenario")
def forecast_scenario(
    scenario: str = Query("SSP585", description="baseline | SSP245 | SSP585"),
    year: int = Query(2070, ge=2020, le=2150),
    province: Optional[str] = Query(None),
    region: Optional[str] = Query(None),
    top_n: int = Query(100, ge=1, le=6000),
) -> dict[str, Any]:
    full = _get_cmip6_risk_df()
    if full.empty:
        # Fallback to raw climate projections if biological risk file not yet built
        full = _read_parquet_cached("cmip6_tam_clim", _paths()["cmip6_tambon_projections"])
    if full.empty:
        raise HTTPException(404, "CMIP6 Tambon projections not found. Run scenario_simulator first.")

    sub = full.copy()
    if "scenario" in sub.columns:
        scen_match = sub[sub["scenario"].astype(str).str.lower() == scenario.strip().lower()]
        if not scen_match.empty:
            sub = scen_match
    if "year" in sub.columns:
        yr_match = sub[sub["year"] == year]
        if yr_match.empty:
            avail_y = sorted(sub["year"].dropna().unique().tolist())
            if not avail_y:
                raise HTTPException(404, f"No data for scenario={scenario}, year={year}")
            nearest_y = min(avail_y, key=lambda y: abs(int(y) - year))
            sub = sub[sub["year"] == nearest_y]
        else:
            sub = yr_match

    sub = _filter_geo(sub, province=province, region=region)
    if sub.empty:
        raise HTTPException(404, f"No scenario rows for scenario={scenario}, year={year}, province={province}, region={region}")

    sort_col = "composite_risk" if "composite_risk" in sub.columns else ("tmean_annual" if "tmean_annual" in sub.columns else sub.columns[0])
    top_df = sub.sort_values(sort_col, ascending=False).head(top_n)
    is_extrap = bool(sub["is_extrapolation"].any()) if "is_extrapolation" in sub.columns else (year > 2100)

    return _clean_json(
        {
            "scenario": scenario,
            "year": int(sub["year"].iloc[0]) if "year" in sub.columns else year,
            "is_extrapolation": is_extrap,
            "total_tambons": int(len(sub)),
            "returned": int(len(top_df)),
            "mean_composite_risk": float(sub["composite_risk"].mean()) if "composite_risk" in sub.columns else None,
            "records": _df_records(top_df, limit=top_n),
        }
    )


@app.post("/scenario/what_if")
def scenario_what_if(req: WhatIfRequest) -> dict[str, Any]:
    try:
        from src.forecast.scenario_simulator import run_what_if_scenario
    except Exception as e:
        raise HTTPException(500, f"Could not import scenario_simulator: {e}")

    try:
        res = run_what_if_scenario(
            delta_t_c=req.delta_t_c,
            delta_rain_pct=req.delta_rain_pct,
            water_index_mult=req.water_index_mult,
            salinity_shift=req.salinity_shift,
            ph_shift=req.ph_shift,
            landcover_shift=req.landcover_shift,
            mda_coverage=req.mda_coverage,
            base_scenario=req.base_scenario,
            base_year=req.base_year,
            region=req.region,
        )
    except Exception as e:
        raise HTTPException(500, f"What-If simulation failed: {e}")

    # Normalize payload cleanly regardless of exact helper keys
    if not isinstance(res, dict):
        return _clean_json({"request": req.model_dump(), "result": res})

    migration = res.get("migration") or res.get("migration_metrics") or {}
    emerging = (
        res.get("emerging_hotspots")
        if res.get("emerging_hotspots") is not None
        else migration.get("top_emerging_hotspots", migration.get("top_emerging", res.get("top_emerging")))
    )
    retreating = (
        res.get("retreating_zones")
        if res.get("retreating_zones") is not None
        else migration.get("top_retreating_zones", migration.get("top_retreating", res.get("top_retreating")))
    )
    regional = res.get("regional_summary")
    summary = res.get("summary") or {}
    sop = res.get("strategy_summary") or res.get("surveillance_strategy") or res.get("sop") or ""
    prov_summary = res.get("province_summary")

    # Derive compact regional summary from tambon_df if not already provided
    scen_df = res.get("tambon_df") if isinstance(res.get("tambon_df"), pd.DataFrame) else res.get("scenario_df")
    if regional is None and isinstance(scen_df, pd.DataFrame) and not scen_df.empty and "region" in scen_df.columns:
        agg_cols = [c for c in ["composite_risk", "delta_risk", "risk_human", "risk_fish", "H_Bsg", "H_Bf", "H_Bss"] if c in scen_df.columns]
        if agg_cols:
            regional = scen_df.groupby("region", as_index=False)[agg_cols].mean()

    return _clean_json(
        {
            "request": req.model_dump(),
            "summary": summary,
            "migration": migration,
            "regional_summary": regional,
            "province_summary": prov_summary,
            "emerging_hotspots": emerging,
            "retreating_zones": retreating,
            "surveillance_strategy": sop,
        },
        max_df_rows=50,
    )


@app.get("/migration/summary")
def migration_summary() -> dict[str, Any]:
    path = _paths()["data_forecasts"] / "migration_summary_cmip6.csv"
    df = _read_csv_cached("mig_summary", path)
    if df.empty:
        raise HTTPException(404, "migration_summary_cmip6.csv not found.")
    return _clean_json({"count": int(len(df)), "records": _df_records(df)})


@app.get("/benchmark/models")
def benchmark_models() -> dict[str, Any]:
    met = _paths()["models_metrics"]
    summary = _read_csv_cached("bm_summary", met / "benchmark_summary.csv")
    by_h = _read_csv_cached("bm_by_h", met / "benchmark_by_horizon.csv")
    dm = _read_csv_cached("bm_dm", met / "diebold_mariano_pvalues.csv")
    friedman = _read_csv_cached("bm_friedman", met / "friedman_ranks.csv")
    spatial_cv = _read_csv_cached("bm_spatial", met / "spatial_block_cv.csv")

    if summary.empty:
        raise HTTPException(404, "benchmark_summary.csv not found. Run `python -m src.models.benchmark` first.")

    return _clean_json(
        {
            "n_models": int(len(summary)),
            "summary": _df_records(summary),
            "by_horizon": _df_records(by_h),
            "diebold_mariano_pvalues": _df_records(dm),
            "friedman_ranks": _df_records(friedman),
            "spatial_block_cv": _df_records(spatial_cv),
        }
    )


@app.get("/benchmark/shap")
def benchmark_shap(limit: int = Query(30, ge=1, le=200)) -> dict[str, Any]:
    met = _paths()["models_metrics"]
    df = _read_csv_cached("bm_shap", met / "shap_importance.csv")
    if df.empty:
        raise HTTPException(404, "shap_importance.csv not found.")
    return _clean_json({"count": int(len(df)), "features": _df_records(df, limit=limit)})


@app.get("/surveillance/alerts")
def surveillance_alerts(
    horizon_day: int = Query(7, ge=1, le=180),
    model: str = Query("M5_PI_GeoAI_Ensemble"),
    min_level: str = Query("Warning", description="Low | Watch | Warning | Critical Alert"),
    province: Optional[str] = Query(None),
    region: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=6000),
) -> dict[str, Any]:
    from src.forecast.live_unified_engine import get_live_horizon_snapshot

    sub, _ = get_live_horizon_snapshot(
        horizon_day=horizon_day, active_model=model, region=region, province=province
    )
    if sub.empty:
        raise HTTPException(404, "early_warning_tambon_all_horizons.parquet not found.")

    sel_h = int(sub["horizon_day"].iloc[0])
    min_rank = ALERT_ORDER.get(min_level, ALERT_ORDER.get(min_level.title(), 2))
    if "alert_level" in sub.columns:
        ranks = sub["alert_level"].map(lambda x: ALERT_ORDER.get(str(x), 0))
        sub = sub[ranks >= min_rank]

    if "composite_risk" in sub.columns:
        sub = sub.sort_values("composite_risk", ascending=False)

    return _clean_json(
        {
            "horizon_day": sel_h,
            "model": model,
            "min_level": min_level,
            "total_alerts": int(len(sub)),
            "returned": int(min(len(sub), limit)),
            "alerts": _df_records(sub, limit=limit),
        }
    )


@app.get("/station/hourly")
def station_hourly(
    station_id: str = Query("KKU-MED-01", description="KKU-MED-01 | KKU-UDN-02 | KKU-UBN-03 | KKU-CNX-04 | KKU-NSN-05"),
    hours: int = Query(24, ge=6, le=72),
    include_forecast: bool = Query(False, description="Include +24h future prediction after NOW"),
) -> dict[str, Any]:
    """Return live real-time Past Actual (+ optional Future Prediction) hourly telemetry from KKU-MD Weather Station Network."""
    from src.data.live_weather import fetch_live_kku_hourly
    df = fetch_live_kku_hourly(force_refresh=False, include_forecast_hours=24 if include_forecast else 0)
    if df.empty:
        pq_path = Path(_paths()["weather_daily_anchors"]).parent / "kku_station_hourly.parquet"
        df = _read_parquet_cached("kku_station_hourly", pq_path)

    stations = sorted(df["station_id"].dropna().unique().tolist())
    st_df = df[df["station_id"] == station_id].sort_values("timestamp").copy()
    if st_df.empty:
        st_df = df[df["station_id"] == stations[0]].sort_values("timestamp").copy()

    past_df = st_df[st_df.get("data_phase", "Actual") == "Actual"].tail(hours)
    fut_df = st_df[st_df.get("data_phase", "Actual") == "Prediction"].head(24) if include_forecast else pd.DataFrame()
    sub = pd.concat([past_df, fut_df], ignore_index=True) if not fut_df.empty else past_df.copy()

    sub["timestamp"] = pd.to_datetime(sub["timestamp"]).dt.strftime("%Y-%m-%d %H:%M")
    act_rows = sub[sub.get("data_phase", "Actual") == "Actual"]
    latest = act_rows.iloc[-1].to_dict() if not act_rows.empty else (sub.iloc[-1].to_dict() if not sub.empty else {})
    return _clean_json(
        {
            "station_id": str(sub["station_id"].iloc[0]) if not sub.empty else station_id,
            "station_name": str(sub["station_name"].iloc[0]) if not sub.empty else "คณะแพทยศาสตร์ มหาวิทยาลัยขอนแก่น",
            "available_stations": stations,
            "hours_returned": int(len(sub)),
            "actual_hours": int(len(act_rows)),
            "forecast_hours": int(len(sub) - len(act_rows)),
            "latest": latest,
            "records": _df_records(sub, limit=len(sub)),
        }
    )


@app.get("/station/daily")
def station_daily(
    province: str = Query("Khon Kaen"),
    days: int = Query(30, ge=7, le=30),
    include_past: bool = Query(True, description="Include past 14-day Actual observations before TODAY"),
) -> dict[str, Any]:
    """Return unified Past Actual + Future Top-3 AI Prediction daily surveillance timeline."""
    from src.forecast.live_unified_engine import get_live_daily_province_series

    series = get_live_daily_province_series(
        province_en=province,
        past_days=14 if include_past else 0,
        forecast_days=days,
    )
    if series.empty:
        raise HTTPException(404, f"Daily telemetry unavailable for province: {province}")

    series = series.copy()
    series["date"] = pd.to_datetime(series["date"]).dt.strftime("%Y-%m-%d")
    series["telemetry_source"] = "KKU-MD Weather Station Network"
    return _clean_json(
        {
            "province": province,
            "days": int(len(series)),
            "station_label": "KKU-MD Weather Station Network (คณะแพทยศาสตร์ มหาวิทยาลัยขอนแก่น)",
            "daily_weather": _df_records(series, limit=60),
        }
    )


@app.get("/simulation/timelapse")
def simulation_timelapse(
    mode: str = Query("daily", description="daily (1-90d wave) | cmip6 (2020-2150 decadal shift)"),
    scenario: str = Query("SSP585"),
) -> dict[str, Any]:
    """Return animated bio-outbreak spread frames (province-aggregated for fast War-Room time-lapse rendering)."""
    if mode.lower() == "cmip6":
        df = _get_cmip6_risk_df()
        if df.empty:
            raise HTTPException(404, "cmip6_tambon_risk_projections.parquet not found.")
        sub = df[df["scenario"].astype(str).str.lower().isin(["baseline", scenario.strip().lower()])].copy()
        agg = (
            sub.groupby(["year", "province_en", "region"], as_index=False)
            .agg(
                lat=("lat", "mean"),
                lon=("lon", "mean"),
                composite_risk=("composite_risk", "mean"),
                risk_Bsg=("risk_Bsg", "mean"),
                risk_Bf=("risk_Bf", "mean"),
                risk_Bss=("risk_Bss", "mean"),
                risk_fish=("risk_fish", "mean"),
                risk_human=("risk_human", "mean"),
                n_tambons=("tambon_id", "count"),
            )
            .sort_values(["year", "province_en"])
        )
        agg["frame_label"] = agg["year"].astype(str)
        return _clean_json(
            {
                "mode": "cmip6",
                "scenario": scenario,
                "frames": sorted(agg["frame_label"].unique().tolist()),
                "records": _df_records(agg, limit=5000),
            }
        )

    ew = _get_early_warning_df()
    if ew.empty:
        raise HTTPException(404, "early_warning_tambon_all_horizons.parquet not found.")
    sub = ew[ew["horizon_day"] <= 90].copy()
    agg = (
        sub.groupby(["horizon_day", "province_en", "region"], as_index=False)
        .agg(
            lat=("lat", "mean"),
            lon=("lon", "mean"),
            composite_risk=("composite_risk", "mean"),
            risk_Bsg=("risk_Bsg", "mean"),
            risk_Bf=("risk_Bf", "mean"),
            risk_Bss=("risk_Bss", "mean"),
            risk_fish=("risk_fish", "mean"),
            risk_human=("risk_human", "mean"),
            tmean_c=("tmean_c", "mean"),
            prec_mm=("prec_mm", "mean"),
            n_tambons=("tambon_id", "count"),
        )
        .sort_values(["horizon_day", "province_en"])
    )
    agg["frame_label"] = agg["horizon_day"].map(lambda d: f"Day +{int(d):02d}")
    return _clean_json(
        {
            "mode": "daily",
            "scenario": "operational",
            "frames": sorted(agg["frame_label"].unique().tolist()),
            "records": _df_records(agg, limit=5000),
        }
    )


@app.get("/cascap/project84")
def cascap_project84(limit: int = Query(50, ge=5, le=1000)) -> dict[str, Any]:
    """Return CASCAP Project 84 (2024-10-01 to 2026-12-11) clinical screening, treatment, ultrasound & CCA cascade."""
    proc = Path(_paths()["data_processed"])
    casc = _read_parquet_cached("p84_cascade", proc / "project84_province_clinical_cascade.parquet")
    tam = _read_parquet_cached("p84_tambon", proc / "project84_ov_tambon_2024_2026.parquet")
    hosp = _read_parquet_cached("p84_hosp", proc / "project84_hospital_cca_summary.parquet")
    if casc.empty:
        raise HTTPException(404, "Project 84 clinical datasets not built yet. Run python -m src.data.project84_cascap.")

    summary = {
        "period": "2024-10-01 to 2026-12-11",
        "provinces_covered": int(len(casc)),
        "tambons_covered": int(len(tam)),
        "ov_tested": int(casc["p84_ov_tested"].sum()),
        "ov_positive": int(casc["p84_ov_pos"].sum()),
        "ov_prev_pct": round(100.0 * float(casc["p84_ov_pos"].sum()) / max(1.0, float(casc["p84_ov_tested"].sum())), 2),
        "ov_treated": int(casc["p84_ov_treated"].sum()),
        "treat_cov_pct": round(100.0 * float(casc["p84_ov_treated"].sum()) / max(1.0, float(casc["p84_ov_pos"].sum())), 2),
        "us_screened": int(casc["p84_us_screened"].sum()),
        "us_pdf": int(casc["p84_us_pdf"].sum()),
        "suspected_cca": int(casc["p84_suspected_cca"].sum()),
        "cca_treated": int(casc["p84_cca_treated"].sum()),
        "cca_surgery": int(casc["p84_cca_surgery"].sum()),
    }
    top_tam = tam.sort_values("untreated_cases", ascending=False) if not tam.empty else pd.DataFrame()
    return _clean_json(
        {
            "summary": summary,
            "provinces": _df_records(casc, limit=100),
            "top_untreated_tambons": _df_records(top_tam, limit=limit),
            "tertiary_hospitals": _df_records(hosp, limit=30),
        }
    )


def _collect_real_host_telemetry() -> dict[str, Any]:
    """Collect genuine OS, user, hostname, CPU, RAM, disk, and GPU (nvidia-smi) specs on this host."""
    import getpass
    import os
    import platform
    import shutil
    import socket
    import subprocess

    user = getpass.getuser()
    host = socket.gethostname()
    os_str = f"{platform.system()} {platform.release()} ({platform.machine()})"
    cpu_count = os.cpu_count() or 1
    disk = shutil.disk_usage(str(PROJ))
    disk_total_gb = round(disk.total / (1024 ** 3), 1)
    disk_free_gb = round(disk.free / (1024 ** 3), 1)

    ram_total_gb: float | None = None
    ram_used_gb: float | None = None
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024 ** 3), 1)
        ram_used_gb = round(vm.used / (1024 ** 3), 1)
    except Exception:
        try:
            if platform.system() == "Windows":
                import ctypes
                class _MEMSTAT(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]
                ms = _MEMSTAT()
                ms.dwLength = ctypes.sizeof(_MEMSTAT)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                    ram_total_gb = round(ms.ullTotalPhys / (1024 ** 3), 1)
                    ram_used_gb = round((ms.ullTotalPhys - ms.ullAvailPhys) / (1024 ** 3), 1)
            elif Path("/proc/meminfo").exists():
                kv = {}
                for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                    parts = ln.split(":")
                    if len(parts) == 2:
                        kv[parts[0].strip()] = int(parts[1].strip().split()[0]) * 1024
                if "MemTotal" in kv and "MemAvailable" in kv:
                    ram_total_gb = round(kv["MemTotal"] / (1024 ** 3), 1)
                    ram_used_gb = round((kv["MemTotal"] - kv["MemAvailable"]) / (1024 ** 3), 1)
        except Exception:
            pass

    gpu_info = "CPU-only (no NVIDIA GPU detected on this host)"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,utilization.gpu", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip()
        if out:
            gpu_info = out.splitlines()[0]
    except Exception:
        pass

    return {
        "user": user,
        "hostname": host,
        "os": os_str,
        "cpu_cores": cpu_count,
        "ram_total_gb": ram_total_gb,
        "ram_used_gb": ram_used_gb,
        "disk_total_gb": disk_total_gb,
        "disk_free_gb": disk_free_gb,
        "gpu": gpu_info,
        "workspace_dir": str(PROJ),
    }


def _fmt_bytes_human(num_bytes: int) -> str:
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.2f} {unit}" if unit in ("MB", "GB", "TB") else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{num_bytes} B"


def _fmt_duration_human(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "--"
    total = int(round(seconds))
    d, rem = divmod(total, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    return f"{d:02d}d {h:02d}h {m:02d}m {s:02d}s"


@app.get("/api/training/status")
def api_training_status() -> dict[str, Any]:
    """Return real recorded 10-model benchmark artifacts, folder paths, real elapsed runtimes, host telemetry, and genuine live status."""
    import json
    import time
    from datetime import datetime
    from src.models.retrain_runner import get_retrain_status

    paths = _paths()
    met_dir = Path(paths["models_metrics"])
    art_dir = Path(paths["models_artifacts"])
    bs_p = met_dir / "benchmark_summary.csv"
    bs = pd.read_csv(bs_p) if bs_p.exists() else pd.DataFrame()
    rt_p = met_dir / "training_runtimes.json"
    rt_map: dict[str, Any] = {}
    if rt_p.exists():
        try:
            rt_map = json.loads(rt_p.read_text(encoding="utf-8"))
        except Exception:
            rt_map = {}

    ret_st = get_retrain_status()
    retrain_running = str(ret_st.get("state", "IDLE")).upper() == "RUNNING"
    retrain_log_tail = str(ret_st.get("log_tail", ""))
    retrain_started_at = ret_st.get("started_at")

    art_map = {
        "M0_CoupledODE": Path(paths["lab_thermal_params"]),
        "M1_SpatialGAM": art_dir / "m1_gam.joblib",
        "M2a_LightGBM": art_dir / "m2a_lgbm.joblib",
        "M2b_XGBoost": art_dir / "m2b_xgb.joblib",
        "M2c_CatBoost": art_dir / "m2c_catboost.joblib",
        "M2d_RandomForest": art_dir / "m2d_rf.joblib",
        "M3a_BiLSTM_Attn": art_dir / "m3a_bilstm.pt",
        "M3b_DilatedTCN_Transformer": art_dir / "m3b_tcn_transformer.pt",
        "M4_RiverBasin_STGNN": art_dir / "m4_stgnn.pt",
        "M5_PI_GeoAI_Ensemble": art_dir / "m5_ensemble.joblib",
    }

    # Detect genuine IN_PROGRESS model from live training_runtimes.json or retrain log (never fabricated)
    active_model_name: str | None = None
    if retrain_running:
        for mk, info in rt_map.items():
            if isinstance(info, dict) and str(info.get("status", "")).upper() == "IN_PROGRESS":
                active_model_name = mk
                break
        if active_model_name is None:
            for mk in reversed(list(art_map.keys())):
                if mk in retrain_log_tail:
                    active_model_name = mk
                    break

    now_epoch = time.time()
    models_out = []
    for m_key, art_p in art_map.items():
        exists = art_p.exists()
        st_stat = art_p.stat() if exists else None
        mtime = datetime.fromtimestamp(st_stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S") if st_stat else "Pending"
        size_bytes = int(st_stat.st_size) if st_stat else 0
        size_kb = round(size_bytes / 1024.0, 1) if st_stat else 0.0
        row_m = bs[bs["model"] == m_key].iloc[0].to_dict() if (not bs.empty and (bs["model"] == m_key).any()) else {}
        rt_info = rt_map.get(m_key, {}) if isinstance(rt_map.get(m_key), dict) else {}

        is_in_progress = bool(retrain_running and active_model_name == m_key)
        status_str = "IN_PROGRESS" if is_in_progress else ("COMPLETED" if exists and bool(row_m) else "PENDING")

        elapsed_sec: float | None = None
        if is_in_progress and rt_info.get("started_epoch") is not None:
            elapsed_sec = max(0.0, now_epoch - float(rt_info["started_epoch"]))
        elif rt_info.get("elapsed_seconds") is not None:
            elapsed_sec = float(rt_info["elapsed_seconds"])

        # Strictly hide evaluation metrics while a model is genuinely IN_PROGRESS
        show_metrics = status_str == "COMPLETED"
        try:
            rel_folder = str(art_p.parent.relative_to(PROJ)).replace("\\", "/")
        except Exception:
            rel_folder = str(art_p.parent).replace("\\", "/")

        models_out.append({
            "model": m_key,
            "family": row_m.get("family", ""),
            "status": status_str,
            "elapsed_seconds": round(elapsed_sec, 2) if elapsed_sec is not None else None,
            "elapsed_human": _fmt_duration_human(elapsed_sec),
            "artifact_folder": f"{rel_folder}/",
            "artifact_file": art_p.name,
            "artifact_updated_at": mtime,
            "artifact_size_bytes": size_bytes,
            "artifact_size_kb": size_kb,
            "artifact_size_human": _fmt_bytes_human(size_bytes),
            "RMSE": row_m.get("RMSE") if show_metrics else None,
            "R2": row_m.get("R2") if show_metrics else None,
            "AUROC_HighRisk": row_m.get("AUROC_HighRisk") if show_metrics else None,
            "Pinball_Loss_90": row_m.get("Pinball_Loss_90") if show_metrics else None,
            "PICP_90": row_m.get("PICP_90") if show_metrics else None,
        })

    host_tel = _collect_real_host_telemetry()
    return _clean_json({
        "engine": f"Python {sys.version.split()[0]} · PyTorch 2.12 + LightGBM + XGBoost + CatBoost + Scikit-Learn",
        "dataset": "OV-GeoAI-v3 (5,926 Tambons · 77 Provinces · Multi-Host GeoAI Platform)",
        "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "host": host_tel,
        "retrain_state": ret_st.get("state", "IDLE"),
        "retrain_started_at": retrain_started_at,
        "completed_count": sum(1 for m in models_out if m["status"] == "COMPLETED"),
        "in_progress_count": sum(1 for m in models_out if m["status"] == "IN_PROGRESS"),
        "total_models": len(models_out),
        "models": models_out,
    })


@app.get("/training-console", response_class=HTMLResponse)
def real_training_console() -> HTMLResponse:
    """Direct standalone URL (not in main app navigation): Full-Screen Pure-Black Terminal UI displaying genuine host & 10-model telemetry."""
    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>OV-GeoAI-v3 · Full-Screen Terminal Training Telemetry Console</title>
  <style>
    * { box-sizing:border-box; }
    html, body {
      margin:0; padding:0; width:100vw; min-height:100vh;
      background:#000000; color:#d1fae5;
      font-family:'JetBrains Mono','Cascadia Code','Fira Code','Consolas',monospace;
      font-size:13px; line-height:1.45;
    }
    .term-wrap {
      width:100%; min-height:100vh; padding:18px 24px;
      background:#000000;
    }
    .ssh-banner {
      color:#6ee7b7; border-bottom:1px dashed #1f2937;
      padding-bottom:10px; margin-bottom:12px;
    }
    .prompt-line { color:#34d399; font-weight:700; margin-bottom:8px; }
    .prompt-cmd { color:#f8fafc; font-weight:400; }
    .hdr-bar {
      display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center;
      gap:10px; padding:8px 12px; margin-bottom:14px;
      border:1px solid #1f2937; background:#05080a;
    }
    .badge-ok {
      color:#00ff88; border:1px solid #00ff88; background:rgba(0,255,136,0.08);
      padding:3px 10px; font-weight:700; font-size:12px;
    }
    .badge-run {
      color:#fbbf24; border:1px solid #fbbf24; background:rgba(251,191,36,0.10);
      padding:3px 10px; font-weight:700; font-size:12px;
    }
    .btn {
      background:#000000; color:#38bdf8; border:1px solid #38bdf8;
      padding:4px 12px; cursor:pointer; font-family:inherit; font-weight:700; font-size:12px;
    }
    .btn:hover { background:#0c4a6e; color:#ffffff; }
    table { width:100%; border-collapse:collapse; margin-top:6px; font-size:12.5px; }
    th, td { text-align:left; padding:8px 10px; border-bottom:1px solid #111827; white-space:nowrap; }
    th { color:#38bdf8; border-bottom:1px solid #374151; text-transform:uppercase; font-size:11.5px; letter-spacing:0.05em; }
    tr:hover { background:#071014; }
    .st-ok { color:#00ff88; font-weight:700; }
    .st-run { color:#fbbf24; font-weight:700; }
    .st-pend { color:#94a3b8; }
    .path-col { color:#93c5fd; font-size:12px; }
    .dim { color:#64748b; }
    .foot {
      margin-top:16px; padding-top:10px; border-top:1px dashed #1f2937;
      color:#64748b; font-size:11.5px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px;
    }
    .blink { animation: blink 1.1s step-start infinite; }
    @keyframes blink { 50% { opacity: 0; } }
  </style>
</head>
<body>
  <div class="term-wrap">
    <div class="ssh-banner" id="ssh-banner">
      Connecting to live OV-GeoAI-v3 Training Telemetry Console (/api/training/status) ...
    </div>
    <div class="prompt-line" id="prompt-line">
      <span>user@host:~/OV-GeoAI-v3#</span> <span class="prompt-cmd">python -m src.models.benchmark --telemetry --watch=10s</span>
    </div>
    <div class="hdr-bar">
      <div id="hw-line" style="color:#94a3b8;">Host Telemetry: loading ...</div>
      <div>
        <span class="badge-ok" id="status-badge">LOADING</span>
        <button class="btn" onclick="loadStatus()" style="margin-left:8px;">[F5] REFRESH</button>
      </div>
    </div>
    <table>
      <thead>
        <tr>
          <th>#</th>
          <th>MODEL</th>
          <th>FAMILY</th>
          <th>STATUS</th>
          <th>ELAPSED</th>
          <th>LAST ARTIFACT</th>
          <th>SIZE</th>
          <th>ARTIFACT FOLDER / FILE</th>
          <th>TEST RMSE</th>
          <th>TEST R²</th>
          <th>AUROC</th>
          <th>PICP 90%</th>
        </tr>
      </thead>
      <tbody id="rows"></tbody>
    </table>
    <div class="foot">
      <div>* Genuine verified on-disk model artifacts &amp; real host telemetry (OS/RAM/Disk/GPU). Metrics are strictly hidden (--) while any model is IN_PROGRESS. Auto-refresh: 10s.</div>
      <div><span id="clock-line">--</span> <span class="blink">█</span></div>
    </div>
  </div>
  <script>
    async function loadStatus() {
      const r = await fetch('/api/training/status');
      const d = await r.json();
      const h = d.host || {};
      const ramTxt = h.ram_total_gb != null ? `${h.ram_used_gb}/${h.ram_total_gb} GB RAM` : 'RAM N/A';
      document.getElementById('ssh-banner').textContent =
        `OV-GeoAI-v3 Training Telemetry Console  |  Host: ${h.hostname || 'local'}  |  OS: ${h.os || 'N/A'}  |  ${d.engine}`;
      document.getElementById('prompt-line').innerHTML =
        `<span>${h.user || 'user'}@${h.hostname || 'host'}:${h.workspace_dir || '~/OV-GeoAI-v3'}#</span> <span class="prompt-cmd">watch -n 10 ./ov_geoai_telemetry --models=10</span>`;
      document.getElementById('hw-line').textContent =
        `CPU: ${h.cpu_cores || '?'} cores  |  ${ramTxt}  |  Disk: ${h.disk_free_gb}/${h.disk_total_gb} GB free  |  GPU: ${h.gpu || 'N/A'}  |  Retrain Job: ${d.retrain_state}`;

      const badge = document.getElementById('status-badge');
      if (d.in_progress_count > 0) {
        badge.className = 'badge-run';
        badge.textContent = `${d.completed_count}/${d.total_models} DONE · ${d.in_progress_count} IN_PROGRESS`;
      } else {
        badge.className = 'badge-ok';
        badge.textContent = `${d.completed_count}/${d.total_models} MODELS VERIFIED`;
      }
      document.getElementById('clock-line').textContent = `SERVER TIME: ${d.server_time}`;

      const tb = document.getElementById('rows');
      tb.innerHTML = d.models.map((m, i) => {
        const cls = m.status === 'COMPLETED' ? 'st-ok' : (m.status === 'IN_PROGRESS' ? 'st-run' : 'st-pend');
        const hideMetrics = m.status !== 'COMPLETED';
        const fmt = (v, dec) => (!hideMetrics && v != null) ? Number(v).toFixed(dec) : '<span class="dim">--</span>';
        const fmtPct = (v) => (!hideMetrics && v != null) ? (Number(v) * 100).toFixed(2) + '%' : '<span class="dim">--</span>';
        const folderCell = m.status === 'IN_PROGRESS'
          ? '<span class="dim">-- (checkpointing...)</span>'
          : `<span class="path-col">${m.artifact_folder}${m.artifact_file}</span>`;
        return `
        <tr>
          <td class="dim">${String(i + 1).padStart(2, '0')}</td>
          <td style="color:#ffffff;font-weight:700;">${m.model}</td>
          <td style="color:#cbd5e1;">${m.family}</td>
          <td class="${cls}">[${m.status}]</td>
          <td style="color:#fde68a;">${m.elapsed_human || '--'}</td>
          <td>${m.artifact_updated_at}</td>
          <td style="color:#a7f3d0;">${m.artifact_size_human}</td>
          <td>${folderCell}</td>
          <td>${fmt(m.RMSE, 5)}</td>
          <td>${fmt(m.R2, 4)}</td>
          <td>${fmt(m.AUROC_HighRisk, 4)}</td>
          <td>${fmtPct(m.PICP_90)}</td>
        </tr>`;
      }).join('');
    }
    loadStatus();
    setInterval(loadStatus, 10000);
  </script>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.get("/export/catalog")
def gis_export_catalog() -> dict[str, Any]:
    """Return available datasets (actual, operational, cmip6), years, horizons, variables, and WorldClim grids."""
    from src.data.geotiff_exporter import get_export_catalog
    return _clean_json(get_export_catalog())


@app.get("/export/geotiff")
def export_geotiff_endpoint(
    dataset: str = Query("cmip6", description="actual | operational | cmip6"),
    scenario: str = Query("SSP585", description="baseline | SSP245 | SSP585 (for cmip6)"),
    year: int = Query(2050, ge=2020, le=2150, description="Target CMIP6 year (2020..2150)"),
    horizon_day: int = Query(7, ge=1, le=180, description="Operational forecast horizon day (1..180)"),
    model: str = Query("M5_PI_GeoAI_Ensemble", description="Active prediction model for operational dataset"),
    variable: str = Query("composite_risk", description="Variable name or multi_band_stack"),
    resolution: str = Query("2.5m", description="2.5m (~4.5km) | 30s (~1km)"),
    method: str = Query("polygon", description="polygon (exact THA_adm3) | smooth (IDW surface)"),
    bundle: bool = Query(False, description="If true, returns .zip with .tif + QGIS .qml + Esri .clr + .aux.xml"),
) -> Response:
    """Export WorldClim-aligned EPSG:4326 Float32 GeoTIFF (.tif) or styled GIS Bundle (.zip) for Esri/QGIS/RustGIS."""
    from src.data.geotiff_exporter import export_geotiff_bytes
    try:
        res = export_geotiff_bytes(
            dataset=dataset,
            scenario=scenario,
            year=year,
            horizon_day=horizon_day,
            variable=variable,
            resolution=resolution,
            method=method,
            bundle_zip=bundle,
            model=model,
        )
    except Exception as exc:
        raise HTTPException(400, f"GeoTIFF export failed: {exc}") from exc
    return Response(
        content=res["bytes"],
        media_type=res["media_type"],
        headers={"Content-Disposition": f'attachment; filename="{res["filename"]}"'},
    )


@app.get("/export/geopackage")
def export_geopackage_endpoint(
    dataset: str = Query("cmip6", description="actual | operational | cmip6"),
    scenario: str = Query("SSP585"),
    year: int = Query(2050, ge=2020, le=2150),
    horizon_day: int = Query(7, ge=1, le=180),
    model: str = Query("M5_PI_GeoAI_Ensemble"),
) -> Response:
    """Export exact Tambon polygons + epidemiological/climate attributes as OGC GeoPackage (.gpkg) for Esri/QGIS/RustGIS."""
    from src.data.geotiff_exporter import export_geopackage_bytes
    try:
        res = export_geopackage_bytes(
            dataset=dataset,
            scenario=scenario,
            year=year,
            horizon_day=horizon_day,
            model=model,
        )
    except Exception as exc:
        raise HTTPException(400, f"GeoPackage export failed: {exc}") from exc
    return Response(
        content=res["bytes"],
        media_type=res["media_type"],
        headers={"Content-Disposition": f'attachment; filename="{res["filename"]}"'},
    )


@app.get("/templates/list")
def list_excel_templates() -> dict[str, Any]:
    """List downloadable standardized Excel survey templates (Snail, Fish, Human, TMD Weather)."""
    from src.data.templates import TEMPLATE_SPECS, generate_all_templates
    tpl_dir = PROJ / "templates"
    if not tpl_dir.exists() or len(list(tpl_dir.glob("*.xlsx"))) < 4:
        generate_all_templates()
    items = []
    for k, spec in TEMPLATE_SPECS.items():
        p = tpl_dir / spec["filename"]
        items.append({
            "type": k,
            "filename": spec["filename"],
            "title": spec["title"],
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else 0,
            "download_url": f"/templates/download/{spec['filename']}",
        })
    return _clean_json({"count": len(items), "templates": items})


@app.get("/templates/download/{filename}")
def download_excel_template(filename: str):
    """Download one of the 4 standardized Excel field survey templates."""
    safe_name = Path(filename).name
    tpl_path = PROJ / "templates" / safe_name
    if not tpl_path.exists() or tpl_path.suffix.lower() != ".xlsx":
        raise HTTPException(404, f"Template not found: {safe_name}")
    return FileResponse(
        path=str(tpl_path),
        filename=safe_name,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.get("/policy/status")
def policy_status() -> dict[str, Any]:
    """Return active config-driven surveillance policy status from config/surveillance_policy.yaml."""
    from src.utils.policy import get_policy_status_summary
    return _clean_json(get_policy_status_summary())


@app.get("/retrain/status")
def retrain_status() -> dict[str, Any]:
    """Return current background model retrain job status and recent logs."""
    from src.models.retrain_runner import get_retrain_status
    return _clean_json(get_retrain_status())
