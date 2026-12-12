"""
OV-GeoAI-v3 WorldClim-Aligned GeoTIFF (.tif + .qml + .clr) & GeoPackage (.gpkg) Exporter
========================================================================================
Exports publication- and GIS-ready geospatial rasters & vectors compatible with:
  - Esri ArcGIS Pro / ArcMap
  - QGIS 3.x (with auto-styled .qml color ramp)
  - RustGIS / GDAL / R terra & raster

Capabilities:
  1. Datasets:
     - `actual`      : Observed CASCAP Project 84 (2024-2026) & MoPH OV prevalence + WorldClim baseline
     - `operational` : Short/medium-range GeoAI predictions (Day +1 .. +180)
     - `cmip6`       : WorldClim CMIP6 scenarios (`baseline`, `SSP245`, `SSP585`, years 2020..2150)
  2. Methods:
     - `polygon`     : Exact 1:1 Tambon polygon rasterization via THA_adm3.shp (5,926 polygons)
     - `smooth`      : Continuous k-NN Inverse-Distance Weighted (IDW) surface masked to active polygons
  3. Resolutions (aligned to WorldClim EPSG:4326 grid):
     - `2.5m`        : 2.5 arc-minutes (~4.5 km, 204x360 px)
     - `30s`         : 30 arc-seconds (~0.92 km, 1020x1800 px)
  4. Formats:
     - Single-band or 6-band Multi-Band Stack GeoTIFF (Float32, LZW, Tiled, NoData=-9999.0)
     - GIS Bundle (.zip) containing .tif + QGIS .qml + Esri .clr + GDAL/Esri .tif.aux.xml + README.txt
     - GeoPackage (.gpkg) vector polygons with full epidemiological & climate attribute table

Automatically respects `config/surveillance_policy.yaml` via `apply_surveillance_policy()`.
"""
from __future__ import annotations

import io
import tempfile
import zipfile
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from scipy.spatial import cKDTree

from src.utils.config import load_paths
from src.utils.policy import apply_surveillance_policy

NODATA_VAL = -9999.0

# Exact WorldClim-aligned Thailand bounding box (integer multiples of 1/24 deg and 1/120 deg)
TH_LON_MIN = 97.25
TH_LON_MAX = 105.75
TH_LAT_MIN = 5.50
TH_LAT_MAX = 20.50

GRID_SPECS: dict[str, dict[str, Any]] = {
    "2.5m": {
        "label": "2.5 arc-min (~4.5 km, WorldClim 2.5m)",
        "res": 2.5 / 60.0,
        "width": int(round((TH_LON_MAX - TH_LON_MIN) / (2.5 / 60.0))),   # 204
        "height": int(round((TH_LAT_MAX - TH_LAT_MIN) / (2.5 / 60.0))),  # 360
    },
    "30s": {
        "label": "30 arc-sec (~1 km, WorldClim 30s)",
        "res": 0.5 / 60.0,
        "width": int(round((TH_LON_MAX - TH_LON_MIN) / (0.5 / 60.0))),   # 1020
        "height": int(round((TH_LAT_MAX - TH_LAT_MIN) / (0.5 / 60.0))),  # 1800
    },
}

DATASET_VARIABLES: dict[str, dict[str, str]] = {
    "actual": {
        "actual_p84_ov_prev": "Actual Observed OV Prevalence Baseline (0-1)",
        "actual_ov_prev_2009_2019": "Actual Historical OV Prevalence (2009-2019, 0-1)",
        "actual_p84_treat_cov": "Actual Treatment Coverage Baseline (0-1)",
        "actual_p84_pdf_pct": "Actual Periductal Fibrosis Rate Baseline (0-1)",
        "actual_tmean_c": "Actual Baseline Annual Mean Temp (WorldClim BIO1, °C)",
        "actual_prec_mm": "Actual Baseline Annual Precipitation (WorldClim BIO12, mm)",
        "multi_band_stack": "Multi-Band Stack (5 Actual Bands: OV Prev, Hist Prev, Treat Cov, Temp, Prec)",
    },
    "operational": {
        "composite_risk": "Predicted Composite OV Risk Index (0-1)",
        "risk_Bsg": "Predicted Bithynia s. goniomphalos (Bs.g.) Risk (0-1)",
        "risk_Bf": "Predicted Bithynia funiculata (B.f.) Risk (0-1)",
        "risk_Bss": "Predicted Bithynia s. siamensis (Bs.s.) Risk (0-1)",
        "risk_fish": "Predicted Cyprinid Fish Metacercariae Risk (0-1)",
        "risk_human": "Predicted Human OV Infection Risk (0-1)",
        "tmean_c": "Forecast Daily Mean Temperature (°C)",
        "prec_mm": "Forecast Daily Precipitation (mm)",
        "multi_band_stack": "Multi-Band Stack (6 Risk Bands: Composite, Bs.g., B.f., Bs.s., Fish, Human)",
    },
    "cmip6": {
        "composite_risk": "CMIP6 Predicted Composite OV Risk Index (0-1)",
        "risk_Bsg": "CMIP6 Predicted Bithynia s. goniomphalos (Bs.g.) Risk (0-1)",
        "risk_Bf": "CMIP6 Predicted Bithynia funiculata (B.f.) Risk (0-1)",
        "risk_Bss": "CMIP6 Predicted Bithynia s. siamensis (Bs.s.) Risk (0-1)",
        "risk_fish": "CMIP6 Predicted Cyprinid Fish Risk (0-1)",
        "risk_human": "CMIP6 Predicted Human OV Risk (0-1)",
        "delta_risk_vs_baseline": "CMIP6 Risk Shift vs 2020 Baseline (ΔRisk)",
        "tmean_annual_c": "CMIP6 Projected Annual Mean Temperature (°C)",
        "prec_annual_mm": "CMIP6 Projected Annual Precipitation (mm)",
        "multi_band_stack": "Multi-Band Stack (6 Risk Bands: Composite, Bs.g., B.f., Bs.s., Fish, Human)",
    },
}

STACK_BANDS: dict[str, list[str]] = {
    "actual": [
        "actual_p84_ov_prev",
        "actual_ov_prev_2009_2019",
        "actual_p84_treat_cov",
        "actual_tmean_c",
        "actual_prec_mm",
    ],
    "operational": [
        "composite_risk",
        "risk_Bsg",
        "risk_Bf",
        "risk_Bss",
        "risk_fish",
        "risk_human",
    ],
    "cmip6": [
        "composite_risk",
        "risk_Bsg",
        "risk_Bf",
        "risk_Bss",
        "risk_fish",
        "risk_human",
    ],
}


@lru_cache(maxsize=1)
def _load_adm3_geometries() -> gpd.GeoDataFrame:
    paths = load_paths()["resolved"]
    shp_path = Path(paths.get("spatial_adm3_shp") or (paths["spatial_root"] / "THA_adm3.shp"))
    if shp_path.exists():
        gdf = gpd.read_file(shp_path)
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        elif str(gdf.crs).upper() != "EPSG:4326":
            gdf = gdf.to_crs("EPSG:4326")
        gdf["tambon_id"] = gdf["ID_3"].astype(int).astype(str)
        return gdf[["tambon_id", "NAME_1", "NAME_2", "NAME_3", "geometry"]].copy()

    # Cloud-portable fallback when external THA_adm3.shp is not bundled:
    # synthesize buffered Tambon polygons directly from tambon_static_5926.parquet
    from shapely.geometry import Point

    ts = pd.read_parquet(paths["tambon_static"])
    geoms = [
        Point(float(lon), float(lat)).buffer(0.048, resolution=6)
        for lon, lat in zip(ts["lon"], ts["lat"])
    ]
    gdf = gpd.GeoDataFrame(
        {
            "tambon_id": ts["tambon_id"].astype(str),
            "NAME_1": ts["province_en"].astype(str),
            "NAME_2": ts["district_en"].astype(str),
            "NAME_3": ts["tambon_en"].astype(str),
        },
        geometry=geoms,
        crs="EPSG:4326",
    )
    return gdf


@lru_cache(maxsize=4)
def _load_parquet_cached(key: str) -> pd.DataFrame:
    paths = load_paths()["resolved"]
    if key == "actual":
        return pd.read_parquet(paths["tambon_static"])
    if key == "operational":
        return pd.read_parquet(paths["data_forecasts"] / "early_warning_tambon_all_horizons.parquet")
    if key == "cmip6":
        return pd.read_parquet(paths["data_forecasts"] / "cmip6_tambon_risk_projections.parquet")
    raise ValueError(f"Unknown dataset key: {key}")


def get_export_catalog() -> dict[str, Any]:
    """Return all available datasets, scenarios, years, horizons, variables, and resolutions."""
    ew = _load_parquet_cached("operational")
    cm = _load_parquet_cached("cmip6")
    return {
        "datasets": ["actual", "operational", "cmip6"],
        "horizons": sorted(int(x) for x in ew["horizon_day"].dropna().unique()),
        "cmip6_scenarios": sorted(str(x) for x in cm["scenario"].dropna().unique()),
        "cmip6_years": sorted(int(x) for x in cm["year"].dropna().unique()),
        "variables": DATASET_VARIABLES,
        "resolutions": {k: v["label"] for k, v in GRID_SPECS.items()},
        "methods": {
            "polygon": "Exact Tambon Polygon Rasterization (THA_adm3.shp)",
            "smooth": "Smooth Continuous Surface (IDW clipped to Thailand)",
        },
        "crs": "EPSG:4326",
        "nodata": NODATA_VAL,
    }


def _prepare_dataset_frame(
    dataset: str,
    scenario: str = "SSP585",
    year: int = 2050,
    horizon_day: int = 7,
    model: str = "M5_PI_GeoAI_Ensemble",
) -> tuple[pd.DataFrame, str, dict[str, str]]:
    """Load, filter by scenario/year/horizon, apply surveillance_policy.yaml, and return standardized columns."""
    ds = dataset.strip().lower()
    if ds not in DATASET_VARIABLES:
        raise ValueError(f"Invalid dataset '{dataset}'. Choose from {list(DATASET_VARIABLES.keys())}.")

    if ds == "actual":
        df = _load_parquet_cached("actual").copy()
        p84_prev = pd.to_numeric(df.get("p84_ov_prev_pct", 0.0), errors="coerce").fillna(0.0) / 100.0
        hist_prev = pd.to_numeric(df.get("ov_human_prev_mean", 0.0), errors="coerce").fillna(0.0)
        p84_tested = pd.to_numeric(df.get("p84_ov_tested", 0.0), errors="coerce").fillna(0.0)
        df["actual_p84_ov_prev"] = np.where(p84_tested > 0, p84_prev, hist_prev).clip(0.0, 1.0)
        df["actual_ov_prev_2009_2019"] = hist_prev.clip(0.0, 1.0)
        df["actual_p84_treat_cov"] = (
            pd.to_numeric(df.get("p84_treat_cov_pct", 0.0), errors="coerce").fillna(0.0) / 100.0
        ).clip(0.0, 1.0)
        df["actual_p84_pdf_pct"] = (
            pd.to_numeric(df.get("p84_pdf_pct", 0.0), errors="coerce").fillna(0.0) / 100.0
        ).clip(0.0, 1.0)
        df["actual_tmean_c"] = pd.to_numeric(df.get("bio_1", 27.0), errors="coerce").fillna(27.0)
        df["actual_prec_mm"] = pd.to_numeric(df.get("bio_12", 1400.0), errors="coerce").fillna(1400.0)
        tag = "actual_baseline"
        meta = {
            "DATASET": "actual",
            "SCENARIO": "observed_baseline_worldclim",
            "YEAR_OR_HORIZON": "baseline",
            "MODEL": "observed",
        }
    elif ds == "operational":
        from src.forecast.live_unified_engine import get_live_horizon_snapshot
        df, _ = get_live_horizon_snapshot(horizon_day=int(horizon_day), active_model=model)
        if df.empty:
            ew = _load_parquet_cached("operational")
            avail_h = sorted(int(x) for x in ew["horizon_day"].dropna().unique())
            h_use = int(horizon_day) if int(horizon_day) in avail_h else min(avail_h, key=lambda x: abs(x - int(horizon_day)))
            df = ew[ew["horizon_day"] == h_use].copy()
        else:
            h_use = int(df["horizon_day"].iloc[0])
            if "live_tmean_c" in df.columns:
                df["tmean_c"] = df["live_tmean_c"]
            if "live_prec_mm" in df.columns:
                df["prec_mm"] = df["live_prec_mm"]
        t_dt = str(df["target_date"].iloc[0])[:10] if "target_date" in df.columns and len(df) else f"day_{h_use}"
        tag = f"operational_{model}_day{h_use:03d}_{t_dt}"
        meta = {
            "DATASET": "operational",
            "SCENARIO": "KKU_MD_GeoAI_Live_Forecast",
            "YEAR_OR_HORIZON": f"Day+{h_use} ({t_dt})",
            "MODEL": model,
        }
    else:  # cmip6
        cm = _load_parquet_cached("cmip6")
        scen_norm = "baseline" if int(year) <= 2020 or scenario.strip().lower() == "baseline" else scenario.strip().upper()
        sub = cm[(cm["scenario"].astype(str).str.lower() == scen_norm.lower()) & (cm["year"].astype(int) == int(year))].copy()
        if sub.empty:
            # Fallback to nearest available year for selected scenario
            s_only = cm[cm["scenario"].astype(str).str.lower() == scen_norm.lower()]
            if s_only.empty:
                s_only = cm[cm["scenario"].astype(str).str.upper() == "SSP585"]
                scen_norm = "SSP585"
            avail_y = sorted(int(x) for x in s_only["year"].dropna().unique())
            y_use = min(avail_y, key=lambda x: abs(x - int(year)))
            sub = s_only[s_only["year"].astype(int) == y_use].copy()
            year = y_use
        df = sub
        tag = f"cmip6_{scen_norm}_{int(year)}"
        meta = {
            "DATASET": "cmip6",
            "SCENARIO": scen_norm,
            "YEAR_OR_HORIZON": str(int(year)),
        }

    # Strictly apply config/surveillance_policy.yaml (suppress South until 2029-12-31 unless POI-unlocked)
    df = apply_surveillance_policy(df)
    df["tambon_id"] = df["tambon_id"].astype(str)
    return df, tag, meta


def _rasterize_band(
    gdf_joined: gpd.GeoDataFrame,
    col: str,
    resolution: str,
    method: str,
    active_mask: np.ndarray,
    transform: Any,
    height: int,
    width: int,
) -> np.ndarray:
    """Rasterize a single variable column onto the WorldClim-aligned Thailand grid."""
    vals = pd.to_numeric(gdf_joined[col], errors="coerce").to_numpy(dtype=np.float32)

    if method == "smooth":
        valid = np.isfinite(vals)
        if not valid.any():
            return np.full((height, width), NODATA_VAL, dtype=np.float32)
        lons = gdf_joined.loc[valid, "lon"].to_numpy(dtype=np.float64)
        lats = gdf_joined.loc[valid, "lat"].to_numpy(dtype=np.float64)
        z = vals[valid].astype(np.float64)

        rows, cols = np.where(active_mask)
        if len(rows) == 0:
            return np.full((height, width), NODATA_VAL, dtype=np.float32)
        res = GRID_SPECS[resolution]["res"]
        px_lons = TH_LON_MIN + (cols + 0.5) * res
        px_lats = TH_LAT_MAX - (rows + 0.5) * res

        tree = cKDTree(np.column_stack([lons, lats]))
        k = min(8, len(z))
        dists, idxs = tree.query(np.column_stack([px_lons, px_lats]), k=k)
        if k == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        weights = 1.0 / np.maximum(dists, 1e-4) ** 2.0
        interp = np.sum(weights * z[idxs], axis=1) / np.sum(weights, axis=1)

        out = np.full((height, width), NODATA_VAL, dtype=np.float32)
        out[rows, cols] = interp.astype(np.float32)
        return out

    # Exact Tambon Polygon Rasterization
    shapes = [
        (geom, float(v))
        for geom, v in zip(gdf_joined.geometry, vals)
        if geom is not None and not geom.is_empty and np.isfinite(v)
    ]
    if not shapes:
        return np.full((height, width), NODATA_VAL, dtype=np.float32)
    arr = rasterize(
        shapes=shapes,
        out_shape=(height, width),
        transform=transform,
        fill=NODATA_VAL,
        dtype="float32",
        all_touched=False,
    )
    return arr


def _build_qgis_qml(vmin: float, vmax: float, var_name: str) -> str:
    """Generate a QGIS 3.x Singleband Pseudocolor .qml style file (Clinical Risk Green->Yellow->Amber->Crimson)."""
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = 0.0, 1.0
    span = vmax - vmin
    stops = [
        (vmin + 0.00 * span, "#10b981", "Low"),
        (vmin + 0.35 * span, "#84cc16", "Low-Moderate"),
        (vmin + 0.55 * span, "#eab308", "Watch"),
        (vmin + 0.75 * span, "#f59e0b", "Warning"),
        (vmin + 1.00 * span, "#e11d48", "Critical Alert"),
    ]
    items_xml = "\n".join(
        f'          <item alpha="255" value="{val:.5f}" label="{lbl} ({val:.3f})" color="{col}"/>'
        for val, col, lbl in stops
    )
    return f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34.0" styleCategories="Symbology">
  <pipe>
    <rasterrenderer opacity="0.88" alphaBand="-1" classificationMax="{vmax:.5f}" classificationMin="{vmin:.5f}" band="1" type="singlebandpseudocolor">
      <rasterTransparency/>
      <rastershader>
        <colorrampshader colorRampType="INTERPOLATED" classificationMode="1" clip="0" labelPrecision="3">
          <colorramp type="gradient" name="[source]">
            <Option type="Map">
              <Option type="QString" name="color1" value="16,185,129,255"/>
              <Option type="QString" name="color2" value="225,29,72,255"/>
              <Option type="QString" name="stops" value="0.35;132,204,22,255:0.55;234,179,8,255:0.75;245,158,11,255"/>
            </Option>
          </colorramp>
{items_xml}
        </colorrampshader>
      </rastershader>
    </rasterrenderer>
  </pipe>
  <!-- OV-GeoAI-v3 Clinical Symbology for {var_name} -->
</qgis>
"""


def _build_esri_clr() -> str:
    """Generate an Esri ArcGIS / GDAL 256-entry RGB colormap (.clr) from Emerald to Crimson."""
    anchors = np.array([0.0, 0.35, 0.55, 0.75, 1.0])
    r_a = np.array([16, 132, 234, 245, 225])
    g_a = np.array([185, 204, 179, 158, 29])
    b_a = np.array([129, 22, 8, 11, 72])
    lines = []
    for idx in range(256):
        t = idx / 255.0
        r = int(round(np.interp(t, anchors, r_a)))
        g = int(round(np.interp(t, anchors, g_a)))
        b = int(round(np.interp(t, anchors, b_a)))
        lines.append(f"{idx} {r} {g} {b}")
    return "\n".join(lines) + "\n"


def _build_pam_aux_xml(band_stats: list[dict[str, Any]]) -> str:
    """Generate GDAL/Esri .tif.aux.xml PAM metadata with band statistics for instant ArcGIS/QGIS stretch."""
    blocks = []
    for i, st in enumerate(band_stats, start=1):
        blocks.append(
            f"""  <PAMRasterBand band="{i}">
    <Description>{st['band']}</Description>
    <Metadata>
      <MDI key="STATISTICS_MINIMUM">{st['min']:.6f}</MDI>
      <MDI key="STATISTICS_MAXIMUM">{st['max']:.6f}</MDI>
      <MDI key="STATISTICS_MEAN">{st['mean']:.6f}</MDI>
      <MDI key="STATISTICS_STDDEV">{st['std']:.6f}</MDI>
      <MDI key="STATISTICS_VALID_PERCENT">{st['valid_pct']:.2f}</MDI>
    </Metadata>
  </PAMRasterBand>"""
        )
    return "<PAMDataset>\n" + "\n".join(blocks) + "\n</PAMDataset>\n"


def export_geotiff_bytes(
    dataset: str = "cmip6",
    scenario: str = "SSP585",
    year: int = 2050,
    horizon_day: int = 7,
    variable: str = "composite_risk",
    resolution: str = "2.5m",
    method: str = "polygon",
    bundle_zip: bool = False,
    model: str = "M5_PI_GeoAI_Ensemble",
) -> dict[str, Any]:
    """
    Generate a WorldClim-aligned EPSG:4326 Float32 LZW GeoTIFF (or GIS .zip bundle with .qml/.clr/.aux.xml).
    Returns dict with `bytes`, `filename`, `media_type`, and `metadata`.
    """
    res_key = resolution if resolution in GRID_SPECS else "2.5m"
    meth_key = method.strip().lower() if method.strip().lower() in ("polygon", "smooth") else "polygon"
    spec = GRID_SPECS[res_key]
    width, height, res = spec["width"], spec["height"], spec["res"]
    transform = from_origin(TH_LON_MIN, TH_LAT_MAX, res, res)

    df, tag, base_meta = _prepare_dataset_frame(dataset=dataset, scenario=scenario, year=year, horizon_day=horizon_day, model=model)
    ds_key = dataset.strip().lower()
    if variable not in DATASET_VARIABLES[ds_key]:
        variable = next(iter(DATASET_VARIABLES[ds_key].keys()))

    bands_to_write = STACK_BANDS[ds_key] if variable == "multi_band_stack" else [variable]

    adm3 = _load_adm3_geometries()
    joined = adm3.merge(df, on="tambon_id", how="inner")

    # Build terrestrial active mask (used by smooth interpolation so ocean & suppressed areas stay NoData)
    active_mask = rasterize(
        shapes=[(geom, 1) for geom in joined.geometry if geom is not None and not geom.is_empty],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    ).astype(bool)

    band_arrays: list[np.ndarray] = []
    band_stats: list[dict[str, Any]] = []
    total_px = float(width * height)

    for b_col in bands_to_write:
        arr = _rasterize_band(
            gdf_joined=joined,
            col=b_col,
            resolution=res_key,
            method=meth_key,
            active_mask=active_mask,
            transform=transform,
            height=height,
            width=width,
        )
        valid = arr[arr != NODATA_VAL]
        if len(valid) > 0:
            st_info = {
                "band": b_col,
                "min": float(np.min(valid)),
                "max": float(np.max(valid)),
                "mean": float(np.mean(valid)),
                "std": float(np.std(valid)),
                "valid_pixels": int(len(valid)),
                "valid_pct": round(100.0 * len(valid) / total_px, 2),
            }
        else:
            st_info = {"band": b_col, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "valid_pixels": 0, "valid_pct": 0.0}
        band_arrays.append(arr)
        band_stats.append(st_info)

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(band_arrays),
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": transform,
        "nodata": NODATA_VAL,
        "compress": "lzw",
        "predictor": 3,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tif_tags = {
        **base_meta,
        "VARIABLE": variable,
        "RESOLUTION": res_key,
        "METHOD": meth_key,
        "CRS": "EPSG:4326",
        "NODATA": str(NODATA_VAL),
        "TAMBONS_INCLUDED": str(len(joined)),
        "POLICY_APPLIED": "config/surveillance_policy.yaml",
        "SOURCE": "OV-GeoAI-v3 (KKU Faculty of Medicine Clinical Bio-Surveillance)",
        "GENERATED_UTC": now_utc,
    }

    with MemoryFile() as memfile:
        with memfile.open(**profile) as dst:
            dst.update_tags(**tif_tags)
            for idx, (arr, st_info) in enumerate(zip(band_arrays, band_stats), start=1):
                dst.write(arr, idx)
                dst.set_band_description(idx, st_info["band"])
                dst.update_tags(
                    idx,
                    STATISTICS_MINIMUM=f"{st_info['min']:.6f}",
                    STATISTICS_MAXIMUM=f"{st_info['max']:.6f}",
                    STATISTICS_MEAN=f"{st_info['mean']:.6f}",
                    STATISTICS_STDDEV=f"{st_info['std']:.6f}",
                )
        tif_bytes = memfile.read()

    stem = f"OV_GeoAI_v3_{tag}_{variable}_{res_key}_{meth_key}"
    tif_name = f"{stem}.tif"
    summary_meta = {
        **tif_tags,
        "width": width,
        "height": height,
        "bands": len(band_arrays),
        "band_stats": band_stats,
    }

    if not bundle_zip:
        return {
            "bytes": tif_bytes,
            "filename": tif_name,
            "media_type": "image/tiff",
            "metadata": summary_meta,
        }

    # Build GIS Bundle (.zip) with .tif + QGIS .qml + Esri .clr + GDAL/Esri .tif.aux.xml + README
    first_st = band_stats[0]
    qml_txt = _build_qgis_qml(first_st["min"], first_st["max"], first_st["band"])
    clr_txt = _build_esri_clr()
    aux_xml = _build_pam_aux_xml(band_stats)
    readme_txt = (
        f"OV-GeoAI-v3 WorldClim-Aligned GIS Raster Bundle\n"
        f"===============================================\n"
        f"GeoTIFF File : {tif_name}\n"
        f"CRS          : EPSG:4326 (WGS84 Geographic)\n"
        f"Grid         : {width} x {height} px ({GRID_SPECS[res_key]['label']})\n"
        f"Method       : {meth_key}\n"
        f"Dataset      : {base_meta['DATASET']} | Scenario: {base_meta['SCENARIO']} | Period: {base_meta['YEAR_OR_HORIZON']}\n"
        f"Bands        : {', '.join(bands_to_write)}\n"
        f"NoData Value : {NODATA_VAL}\n"
        f"Generated    : {now_utc}\n\n"
        f"GIS Usage Instructions:\n"
        f"  - QGIS 3.x     : Drag-and-drop {tif_name} into QGIS (auto-loads {stem}.qml clinical color ramp).\n"
        f"  - Esri ArcGIS  : Add {tif_name} to Map; Symbology -> Import {stem}.clr colormap if desired.\n"
        f"  - RustGIS/GDAL : Read with `gdal::Dataset::open(\"{tif_name}\")` (Float32 LZW Tiled EPSG:4326).\n"
    )

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(tif_name, tif_bytes)
        zf.writestr(f"{stem}.qml", qml_txt.encode("utf-8"))
        zf.writestr(f"{stem}.clr", clr_txt.encode("utf-8"))
        zf.writestr(f"{tif_name}.aux.xml", aux_xml.encode("utf-8"))
        zf.writestr("README_GIS.txt", readme_txt.encode("utf-8"))

    return {
        "bytes": zbuf.getvalue(),
        "filename": f"{stem}_GIS_Bundle.zip",
        "media_type": "application/zip",
        "metadata": summary_meta,
    }


def export_geopackage_bytes(
    dataset: str = "cmip6",
    scenario: str = "SSP585",
    year: int = 2050,
    horizon_day: int = 7,
    model: str = "M5_PI_GeoAI_Ensemble",
) -> dict[str, Any]:
    """
    Export exact active Tambon polygons (`THA_adm3.shp`, EPSG:4326) joined with all
    epidemiological & climate attributes as an OGC GeoPackage (.gpkg) for Esri/QGIS/RustGIS.
    """
    df, tag, base_meta = _prepare_dataset_frame(dataset=dataset, scenario=scenario, year=year, horizon_day=horizon_day, model=model)
    adm3 = _load_adm3_geometries()
    joined = adm3.merge(df, on="tambon_id", how="inner")

    # Select clean, GIS-friendly attribute columns (avoid mixed object types)
    keep_cols = ["tambon_id", "province_en", "district_en", "tambon_en", "region", "river_basin", "lat", "lon"]
    ds_key = dataset.strip().lower()
    for c in DATASET_VARIABLES[ds_key].keys():
        if c != "multi_band_stack" and c in joined.columns:
            keep_cols.append(c)
    for extra in ("public_risk_100", "alert_level", "dominant_species", "active_model", "actual_temp_c", "actual_rh_pct", "actual_rain_mm", "scenario", "year", "horizon_day", "target_date"):
        if extra in joined.columns and extra not in keep_cols:
            keep_cols.append(extra)
    keep_cols = [c for c in keep_cols if c in joined.columns] + ["geometry"]
    out_gdf = gpd.GeoDataFrame(joined[keep_cols].copy(), geometry="geometry", crs="EPSG:4326")

    # Convert date/timestamp columns to ISO strings for GeoPackage compatibility
    for c in out_gdf.columns:
        if c != "geometry" and pd.api.types.is_datetime64_any_dtype(out_gdf[c]):
            out_gdf[c] = out_gdf[c].astype(str)

    fname = f"OV_GeoAI_v3_{tag}_Tambons.gpkg"
    with tempfile.TemporaryDirectory() as tmpd:
        out_path = Path(tmpd) / fname
        out_gdf.to_file(out_path, driver="GPKG", layer=f"ov_{ds_key}")
        gpkg_bytes = out_path.read_bytes()

    return {
        "bytes": gpkg_bytes,
        "filename": fname,
        "media_type": "application/geopackage+sqlite3",
        "metadata": {
            **base_meta,
            "features": int(len(out_gdf)),
            "crs": "EPSG:4326",
            "columns": [c for c in keep_cols if c != "geometry"],
        },
    }
