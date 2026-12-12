"""
OV-GeoAI-v3 Tambon Static Feature & Spatial Graph Builder
=========================================================
Builds the national subdistrict (Tambon, N = 5,926) geospatial feature table
and river-basin-weighted spatial graph for all downstream biological and GeoAI models.

Outputs
-------
  data/processed/tambon_static_5926.parquet
  data/processed/tambon_graph.npz  (edge_index, edge_weight, tambon_ids)

CLI
---
  python -m src.data.tambon_builder
"""
from __future__ import annotations

import os
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Optional

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

from src.utils.config import (
    PROVINCE_TO_BASIN,
    PROVINCE_TO_REGION,
    load_model_config,
    load_paths,
    normalise_province,
)

warnings.filterwarnings("ignore")

EPSG_WGS84 = 4326
EPSG_THAI_UTM = 32647  # WGS 84 / UTM zone 47N (meters)


# ── Helpers ──────────────────────────────────────────────────────────────────
def _pick_col(columns: list[str], candidates: list[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _clean_raster_values(vals: np.ndarray, nodata: Any) -> np.ndarray:
    arr = vals.astype(np.float64, copy=True)
    if nodata is not None and np.isfinite(nodata):
        arr[np.isclose(arr, float(nodata), rtol=1e-5, atol=1e-5)] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    arr[(arr < -1e10) | (arr > 1e10) | (arr == -9999.0) | (arr == -32768.0)] = np.nan
    return arr


def _sample_raster_single(tif_path: Path, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """Fast vectorized single-band raster sampling via a single Thailand-bbox window read."""
    from rasterio.windows import from_bounds
    with rasterio.open(tif_path) as src:
        xs, ys = lons, lats
        if src.crs is not None and src.crs.to_epsg() != EPSG_WGS84:
            tr = Transformer.from_crs(f"EPSG:{EPSG_WGS84}", src.crs, always_xy=True)
            xs, ys = tr.transform(lons, lats)
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        pad_x = max(abs(src.res[0]) * 3.0, 0.05)
        pad_y = max(abs(src.res[1]) * 3.0, 0.05)
        win = from_bounds(
            float(xs.min() - pad_x),
            float(ys.min() - pad_y),
            float(xs.max() + pad_x),
            float(ys.max() + pad_y),
            transform=src.transform,
        ).round_offsets().round_lengths()
        arr = src.read(1, window=win, boundless=True, fill_value=src.nodata)
        win_transform = src.window_transform(win)
        rows, cols = rasterio.transform.rowcol(win_transform, xs, ys)
        rows = np.clip(np.asarray(rows, dtype=np.int64), 0, arr.shape[0] - 1)
        cols = np.clip(np.asarray(cols, dtype=np.int64), 0, arr.shape[1] - 1)
        raw = arr[rows, cols].astype(np.float64)
        return _clean_raster_values(raw, src.nodata)


def _sample_raster_multiband(tif_path: Path, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """Fast vectorized multi-band raster sampling via a single Thailand-bbox window read."""
    from rasterio.windows import from_bounds
    with rasterio.open(tif_path) as src:
        xs, ys = lons, lats
        if src.crs is not None and src.crs.to_epsg() != EPSG_WGS84:
            tr = Transformer.from_crs(f"EPSG:{EPSG_WGS84}", src.crs, always_xy=True)
            xs, ys = tr.transform(lons, lats)
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        pad_x = max(abs(src.res[0]) * 3.0, 0.05)
        pad_y = max(abs(src.res[1]) * 3.0, 0.05)
        win = from_bounds(
            float(xs.min() - pad_x),
            float(ys.min() - pad_y),
            float(xs.max() + pad_x),
            float(ys.max() + pad_y),
            transform=src.transform,
        ).round_offsets().round_lengths()
        arr = src.read(window=win, boundless=True, fill_value=src.nodata)
        win_transform = src.window_transform(win)
        rows, cols = rasterio.transform.rowcol(win_transform, xs, ys)
        rows = np.clip(np.asarray(rows, dtype=np.int64), 0, arr.shape[1] - 1)
        cols = np.clip(np.asarray(cols, dtype=np.int64), 0, arr.shape[2] - 1)
        raw = arr[:, rows, cols].T.astype(np.float64)
        return _clean_raster_values(raw, src.nodata)


def _index_worldclim_tifs(search_dirs: list[Path]) -> dict[str, Path]:
    """
    Scan WorldClim directories once and index TIF paths by canonical key:
      bio_1..bio_19, tavg_01..12, tmin_01..12, tmax_01..12, prec_01..12,
      srad_01..12, wind_01..12, vapr_01..12 (plus multi-band fallbacks).
    Earlier directories in `search_dirs` take precedence (30sec > 2.5min).
    """
    found: dict[str, Path] = {}
    pat_bio = re.compile(r"bio[_-]?(\d{1,2})\.tif$", re.IGNORECASE)
    pat_var = re.compile(
        r"(tavg|tmin|tmax|prec|srad|wind|vapr)[_-]?(\d{1,2})\.tif$", re.IGNORECASE
    )

    for d in search_dirs:
        if not d.exists():
            continue
        for fp in sorted(d.rglob("*.tif")):
            name = fp.name
            m_bio = pat_bio.search(name)
            if m_bio:
                idx = int(m_bio.group(1))
                if 1 <= idx <= 19:
                    found.setdefault(f"bio_{idx}", fp)
                continue
            m_var = pat_var.search(name)
            if m_var:
                var = m_var.group(1).lower()
                mo = int(m_var.group(2))
                if 1 <= mo <= 12:
                    found.setdefault(f"{var}_{mo:02d}", fp)
                continue
            # Check for multi-band stacks (e.g. bioc, tavg, prec)
            low = name.lower()
            for stack_var in ("bioc", "tavg", "tmin", "tmax", "prec", "srad", "wind", "vapr"):
                if stack_var in low and f"{stack_var}_stack" not in found:
                    found[f"{stack_var}_stack"] = fp
    return found


def _impute_spatial_nans(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Fill NaNs in numeric columns using nearest valid Tambon in (lat, lon)."""
    coords = df[["lat", "lon"]].values
    for col in cols:
        if col not in df.columns:
            continue
        vals = df[col].values.astype(np.float64)
        mask_nan = ~np.isfinite(vals)
        if not mask_nan.any():
            continue
        if mask_nan.all():
            df[col] = 0.0
            continue
        valid_idx = np.where(~mask_nan)[0]
        tree = cKDTree(coords[valid_idx])
        _, nn = tree.query(coords[mask_nan], k=1)
        vals[mask_nan] = vals[valid_idx[nn]]
        df[col] = vals
    return df


# ── Step 1: Load Tambon polygons ─────────────────────────────────────────────
def _load_tambons(paths_cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    res = paths_cfg["resolved"]
    override = paths_cfg.get("spatial", {}).get("tambon_override")
    if override and Path(override).exists():
        shp_path = Path(override)
        print(f"  Loading Tambon override: {shp_path}")
    else:
        shp_path = res["spatial_adm3_shp"]
        print(f"  Loading Tambon shapefile: {shp_path}")

    gdf = gpd.read_file(shp_path)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=EPSG_WGS84)
    elif gdf.crs.to_epsg() != EPSG_WGS84:
        gdf = gdf.to_crs(epsg=EPSG_WGS84)

    cols = list(gdf.columns)
    id_col = _pick_col(cols, ["ID_3", "GID_3", "TAMBON_ID", "TB_IDN", "ADM3_PCODE", "admin_code"])
    prov_col = _pick_col(cols, ["NAME_1", "ADM1_EN", "PROV_NAM_E", "province_en", "PROVINCE"])
    amp_col = _pick_col(cols, ["NAME_2", "ADM2_EN", "AMP_NAM_E", "district_en", "AMPHOE"])
    tam_col = _pick_col(cols, ["NAME_3", "ADM3_EN", "TAM_NAM_E", "subdistrict_en", "TAMBON"])

    # Project to UTM 47N for accurate area and interior representative points
    gdf_utm = gdf.to_crs(epsg=EPSG_THAI_UTM)
    area_km2 = gdf_utm.geometry.area.values / 1e6
    rep_pts_utm = gdf_utm.geometry.representative_point()
    rep_pts_wgs = gpd.GeoSeries(rep_pts_utm, crs=f"EPSG:{EPSG_THAI_UTM}").to_crs(epsg=EPSG_WGS84)

    if id_col is not None:
        raw_ids = gdf[id_col].astype(str).str.replace(r"\.0$", "", regex=True)
        # Ensure uniqueness even if source has duplicate IDs
        if raw_ids.nunique() == len(gdf):
            tambon_ids = raw_ids.values
        else:
            tambon_ids = np.array([f"TB_{i:05d}" for i in range(len(gdf))])
    else:
        tambon_ids = np.array([f"TB_{i:05d}" for i in range(len(gdf))])

    prov_en = (
        gdf[prov_col].map(normalise_province).values
        if prov_col
        else np.full(len(gdf), "Unknown")
    )
    amp_en = gdf[amp_col].astype(str).str.strip().values if amp_col else np.full(len(gdf), "")
    tam_en = gdf[tam_col].astype(str).str.strip().values if tam_col else np.full(len(gdf), "")

    out = gpd.GeoDataFrame(
        {
            "tambon_id": tambon_ids,
            "province_en": prov_en,
            "district_en": amp_en,
            "tambon_en": tam_en,
            "region": [PROVINCE_TO_REGION.get(p, "Central") for p in prov_en],
            "river_basin": [PROVINCE_TO_BASIN.get(p, "ChaoPhraya_Other") for p in prov_en],
            "lat": rep_pts_wgs.y.values.astype(np.float64),
            "lon": rep_pts_wgs.x.values.astype(np.float64),
            "area_km2": np.clip(area_km2, 0.01, None).astype(np.float64),
            "_x_utm": rep_pts_utm.x.values.astype(np.float64),
            "_y_utm": rep_pts_utm.y.values.astype(np.float64),
        },
        geometry=gdf.geometry.values,
        crs=f"EPSG:{EPSG_WGS84}",
    )
    print(f"  Loaded {len(out):,} Tambons across {out['province_en'].nunique()} provinces.")
    return out


# ── Step 2: Sample WorldClim 30s + Elevation + Landcover ─────────────────────
def _attach_raster_features(gdf: gpd.GeoDataFrame, paths_cfg: dict[str, Any]) -> pd.DataFrame:
    res = paths_cfg["resolved"]
    lons = gdf["lon"].values
    lats = gdf["lat"].values
    n = len(gdf)
    feats: dict[str, np.ndarray] = {}

    # 2a. WorldClim 2.5min (~4.5 km, fast on Google Drive) by default;
    # set OV_USE_30SEC=1 for local SSD 30sec (~1 km) full sampling.
    use_30s = os.environ.get("OV_USE_30SEC", "0") == "1"
    if use_30s:
        wc_dirs = [
            res.get("worldclim_climate_30sec", Path("__missing__")),
            res.get("worldclim_climate_2_5min", Path("__missing__")),
        ]
    else:
        wc_dirs = [
            res.get("worldclim_climate_2_5min", Path("__missing__")),
            res.get("worldclim_climate_30sec", Path("__missing__")),
        ]
    tif_index = _index_worldclim_tifs(wc_dirs)
    print(f"  Indexed {len(tif_index)} WorldClim raster files (use_30s={use_30s}) from {[str(d) for d in wc_dirs if d.exists()]}")

    from concurrent.futures import ThreadPoolExecutor

    single_keys = (
        [f"bio_{i}" for i in range(1, 20) if f"bio_{i}" in tif_index]
        + [f"{v}_{m:02d}" for v in ("tavg", "tmin", "tmax", "prec") for m in range(1, 13) if f"{v}_{m:02d}" in tif_index]
        + [f"{v}_{m:02d}" for v in ("srad", "wind", "vapr") for m in range(1, 13) if f"{v}_{m:02d}" in tif_index]
    )
    print(f"  Sampling {len(single_keys)} WorldClim rasters in parallel (6 threads)...")
    sampled_map: dict[str, np.ndarray] = {}
    def _sample_key(k: str) -> tuple[str, np.ndarray]:
        return k, _sample_raster_single(tif_index[k], lons, lats)

    with ThreadPoolExecutor(max_workers=6) as ex:
        for idx, (k, arr) in enumerate(ex.map(_sample_key, single_keys), 1):
            sampled_map[k] = arr
            if idx % 20 == 0 or idx == len(single_keys):
                print(f"    ...sampled {idx}/{len(single_keys)} rasters")

    # Bioclim 1..19
    if "bioc_stack" in tif_index and not all(f"bio_{i}" in sampled_map for i in range(1, 20)):
        arr = _sample_raster_multiband(tif_index["bioc_stack"], lons, lats)
        for i in range(1, min(19, arr.shape[1]) + 1):
            feats[f"bio_{i}"] = arr[:, i - 1]
    for i in range(1, 20):
        k = f"bio_{i}"
        if k in sampled_map:
            feats[k] = sampled_map[k]

    # Monthly climate variables
    for var in ("tavg", "tmin", "tmax", "prec"):
        stack_key = f"{var}_stack"
        has_all = all(f"{var}_{m:02d}" in sampled_map for m in range(1, 13))
        if not has_all and stack_key in tif_index:
            arr = _sample_raster_multiband(tif_index[stack_key], lons, lats)
            for m in range(1, min(12, arr.shape[1]) + 1):
                feats[f"{var}_{m:02d}"] = arr[:, m - 1]
        for m in range(1, 13):
            k = f"{var}_{m:02d}"
            if k in sampled_map:
                feats[k] = sampled_map[k]

    # Annual summary rasters (srad_mean, wind_mean, vapr_mean)
    for var in ("srad", "wind", "vapr"):
        col_name = f"{var}_mean"
        monthly_arrs = [sampled_map[f"{var}_{m:02d}"] for m in range(1, 13) if f"{var}_{m:02d}" in sampled_map]
        if monthly_arrs:
            feats[col_name] = np.nanmean(np.vstack(monthly_arrs), axis=0)
        elif f"{var}_stack" in tif_index:
            feats[col_name] = np.nanmean(_sample_raster_multiband(tif_index[f"{var}_stack"], lons, lats), axis=1)
        else:
            default_val = {"srad": 17500.0, "wind": 1.8, "vapr": 2.7}[var]
            feats[col_name] = np.full(n, default_val, dtype=np.float64)

    # Guard against WorldClim 1.4 int16*10 temperature scaling
    for k in list(feats.keys()):
        if k.startswith(("tavg_", "tmin_", "tmax_")) or k in {f"bio_{i}" for i in range(1, 12)}:
            med = float(np.nanmedian(feats[k])) if np.isfinite(feats[k]).any() else 0.0
            if k != "bio_3" and abs(med) > 100.0:
                feats[k] = feats[k] / 10.0

    # Derive tavg from (tmin + tmax)/2 if missing
    for m in range(1, 13):
        tk = f"tavg_{m:02d}"
        if tk not in feats and f"tmin_{m:02d}" in feats and f"tmax_{m:02d}" in feats:
            feats[tk] = 0.5 * (feats[f"tmin_{m:02d}"] + feats[f"tmax_{m:02d}"])

    # Graceful fallback to V1 province baseline if any monthly climate rasters absent
    need_fallback = any(
        f"{v}_{m:02d}" not in feats for v in ("tavg", "tmin", "tmax", "prec") for m in range(1, 13)
    )
    if need_fallback:
        v1_base_path = res.get("v1_baseline_climate")
        if v1_base_path and v1_base_path.exists():
            print("  Backfilling missing WorldClim monthly layers from V1 baseline climatology...")
            bc = pd.read_csv(v1_base_path)
            bc["province_en"] = bc["province"].map(normalise_province)
            piv_t = bc.pivot_table(index="province_en", columns="month", values="T_baseline", aggfunc="mean")
            piv_tmax = bc.pivot_table(index="province_en", columns="month", values="Tmax_baseline", aggfunc="mean")
            piv_tmin = bc.pivot_table(index="province_en", columns="month", values="Tmin_baseline", aggfunc="mean")
            piv_r = bc.pivot_table(index="province_en", columns="month", values="R_baseline", aggfunc="mean")
            provs = gdf["province_en"]
            for m in range(1, 13):
                for prefix, piv, default in [
                    ("tavg", piv_t, 27.5),
                    ("tmax", piv_tmax, 33.0),
                    ("tmin", piv_tmin, 22.5),
                    ("prec", piv_r, 120.0),
                ]:
                    k = f"{prefix}_{m:02d}"
                    if k not in feats:
                        col_vals = provs.map(piv[m] if m in piv.columns else {}).values.astype(np.float64)
                        col_vals = np.where(np.isfinite(col_vals), col_vals, default)
                        feats[k] = col_vals
        else:
            for m in range(1, 13):
                feats.setdefault(f"tavg_{m:02d}", np.full(n, 27.5))
                feats.setdefault(f"tmax_{m:02d}", np.full(n, 33.0))
                feats.setdefault(f"tmin_{m:02d}", np.full(n, 22.5))
                feats.setdefault(f"prec_{m:02d}", np.full(n, 120.0))

    # Derive missing bio_1..bio_19 from monthly climate if bioclim rasters absent
    tavg_mat = np.column_stack([feats[f"tavg_{m:02d}"] for m in range(1, 13)])
    tmin_mat = np.column_stack([feats[f"tmin_{m:02d}"] for m in range(1, 13)])
    tmax_mat = np.column_stack([feats[f"tmax_{m:02d}"] for m in range(1, 13)])
    prec_mat = np.column_stack([feats[f"prec_{m:02d}"] for m in range(1, 13)])

    bio_derived = {
        "bio_1": np.nanmean(tavg_mat, axis=1),
        "bio_2": np.nanmean(tmax_mat - tmin_mat, axis=1),
        "bio_4": np.nanstd(tavg_mat, axis=1) * 100.0,
        "bio_5": np.nanmax(tmax_mat, axis=1),
        "bio_6": np.nanmin(tmin_mat, axis=1),
        "bio_12": np.nansum(prec_mat, axis=1),
        "bio_13": np.nanmax(prec_mat, axis=1),
        "bio_14": np.nanmin(prec_mat, axis=1),
        "bio_15": (np.nanstd(prec_mat, axis=1) / (np.nanmean(prec_mat, axis=1) + 1e-6)) * 100.0,
    }
    bio_derived["bio_7"] = bio_derived["bio_5"] - bio_derived["bio_6"]
    bio_derived["bio_3"] = (bio_derived["bio_2"] / (bio_derived["bio_7"] + 1e-6)) * 100.0
    # Rolling 3-month seasonal means for bio_8..11 and bio_16..19
    t_q = np.column_stack([np.nanmean(np.roll(tavg_mat, -i, axis=1)[:, :3], axis=1) for i in range(12)])
    p_q = np.column_stack([np.nansum(np.roll(prec_mat, -i, axis=1)[:, :3], axis=1) for i in range(12)])
    wet_q = np.nanargmax(p_q, axis=1)
    dry_q = np.nanargmin(p_q, axis=1)
    warm_q = np.nanargmax(t_q, axis=1)
    cold_q = np.nanargmin(t_q, axis=1)
    rows_idx = np.arange(n)
    bio_derived["bio_8"] = t_q[rows_idx, wet_q]
    bio_derived["bio_9"] = t_q[rows_idx, dry_q]
    bio_derived["bio_10"] = t_q[rows_idx, warm_q]
    bio_derived["bio_11"] = t_q[rows_idx, cold_q]
    bio_derived["bio_16"] = p_q[rows_idx, wet_q]
    bio_derived["bio_17"] = p_q[rows_idx, dry_q]
    bio_derived["bio_18"] = p_q[rows_idx, warm_q]
    bio_derived["bio_19"] = p_q[rows_idx, cold_q]

    for i in range(1, 20):
        feats.setdefault(f"bio_{i}", bio_derived[f"bio_{i}"])

    # 2b. Elevation raster
    elev_tif = res.get("spatial_elevation")
    if elev_tif and elev_tif.exists():
        print(f"  Sampling elevation: {elev_tif.name}")
        elev = _sample_raster_single(elev_tif, lons, lats)
        elev = np.where(np.isfinite(elev), np.clip(elev, 0.0, 3000.0), np.nan)
        feats["elevation_m"] = elev
    else:
        print("  Warning: elevation raster not found; using default 120 m.")
        feats["elevation_m"] = np.full(n, 120.0)

    # 2c. Landcover raster (GLC2000 / DIVA-GIS Thailand cover)
    lc_tif = res.get("spatial_landcover")
    if lc_tif and lc_tif.exists():
        print(f"  Sampling landcover: {lc_tif.name}")
        lc = _sample_raster_single(lc_tif, lons, lats)
        feats["landcover_class"] = lc
    else:
        print("  Warning: landcover raster not found; using default class 16 (cultivated).")
        feats["landcover_class"] = np.full(n, 16.0)

    return pd.DataFrame(feats, index=gdf.index)


# ── Step 3: Waterbody distance & local density (vectorized STRtree) ──────────
def _compute_water_metrics(gdf: gpd.GeoDataFrame, paths_cfg: dict[str, Any]) -> pd.DataFrame:
    res = paths_cfg["resolved"]
    water_all = res.get("spatial_water_all")
    water_lines = res.get("spatial_water_lines")
    water_areas = res.get("spatial_water_areas")

    geoms_list: list[np.ndarray] = []
    if water_all and water_all.exists():
        print(f"  Loading waterbodies: {water_all.name}")
        w = gpd.read_file(water_all)
        if w.crs is None:
            w = w.set_crs(epsg=EPSG_WGS84)
        w = w.to_crs(epsg=EPSG_THAI_UTM)
        geoms_list.append(w.geometry.dropna().values)
    else:
        for p in (water_lines, water_areas):
            if p and p.exists():
                print(f"  Loading water layer: {p.name}")
                w = gpd.read_file(p)
                if w.crs is None:
                    w = w.set_crs(epsg=EPSG_WGS84)
                w = w.to_crs(epsg=EPSG_THAI_UTM)
                geoms_list.append(w.geometry.dropna().values)

    n = len(gdf)
    if not geoms_list:
        print("  Warning: no waterbody shapefile found; using fallback values.")
        return pd.DataFrame(
            {"dist_water_km": np.full(n, 2.5), "water_density": np.full(n, 0.05)},
            index=gdf.index,
        )

    all_water = np.concatenate(geoms_list)
    valid_mask = ~shapely.is_empty(all_water)
    all_water = all_water[valid_mask]

    pts_utm = shapely.points(gdf["_x_utm"].values, gdf["_y_utm"].values)
    tree = shapely.STRtree(all_water)

    # Vectorized nearest-waterbody distance (km)
    nearest_idx = tree.nearest(pts_utm)
    dist_m = shapely.distance(pts_utm, all_water[nearest_idx])
    dist_km = np.clip(dist_m / 1000.0, 0.0, 150.0)

    # Vectorized 5 km buffer water feature density (features per km²)
    radius_m = 5000.0
    buf_area_km2 = np.pi * (radius_m / 1000.0) ** 2
    buffers = shapely.buffer(pts_utm, radius_m, quad_segs=6)
    left_idx, _ = tree.query(buffers, predicate="intersects")
    counts = np.bincount(left_idx, minlength=n).astype(np.float64)
    density = counts / buf_area_km2

    return pd.DataFrame(
        {"dist_water_km": dist_km, "water_density": density},
        index=gdf.index,
    )


def _derive_wetland_agri_frac(
    landcover_class: np.ndarray, dist_water_km: np.ndarray, water_density: np.ndarray
) -> np.ndarray:
    """
    Combine GLC2000/DIVA-GIS landcover class suitability for irrigated paddy/wetland
    habitats with local hydrological proximity into a continuous [0, 1] index.
    """
    # Standard GLC2000 / global landcover classes:
    # 7-8 flooded forest, 15 wetland/flooded herbaceous, 16-18 cultivated/cropland mosaic, 20 water
    lc_int = np.where(np.isfinite(landcover_class), np.round(landcover_class).astype(int), 16)
    lc_score = np.full(len(lc_int), 0.35, dtype=np.float64)
    lc_score[np.isin(lc_int, [16, 17, 18])] = 0.85   # paddy / cropland / mosaic
    lc_score[np.isin(lc_int, [7, 8, 15, 20])] = 0.95  # flooded forest / wetland / water
    lc_score[np.isin(lc_int, [11, 12, 13, 14])] = 0.50  # shrub / herbaceous
    lc_score[np.isin(lc_int, [1, 2, 3, 4, 5, 6])] = 0.20  # closed upland forest
    lc_score[np.isin(lc_int, [22])] = 0.15            # urban / artificial

    hydro_prox = np.exp(-np.clip(dist_water_km, 0.0, 30.0) / 4.0)
    dens_norm = np.clip(water_density / (np.nanpercentile(water_density, 95) + 1e-6), 0.0, 1.0)
    return np.clip(0.55 * lc_score + 0.30 * hydro_prox + 0.15 * dens_norm, 0.0, 1.0)


# ── Step 4: Spatial joins (OV prevalence & Environmental Field Survey) ───────
def _join_points_to_tambons(
    pts_df: pd.DataFrame,
    lon_col: str,
    lat_col: str,
    tambon_gdf: gpd.GeoDataFrame,
    max_nearest_km: float = 15.0,
) -> pd.DataFrame:
    """Assign point records to Tambons via polygon containment + UTM nearest fallback."""
    pts = pts_df.dropna(subset=[lon_col, lat_col]).copy()
    pts_gdf = gpd.GeoDataFrame(
        pts,
        geometry=gpd.points_from_xy(pts[lon_col], pts[lat_col]),
        crs=f"EPSG:{EPSG_WGS84}",
    )
    joined = gpd.sjoin(
        pts_gdf,
        tambon_gdf[["tambon_id", "geometry"]],
        how="left",
        predicate="within",
    )
    # Deduplicate if point sits on shared polygon boundary
    joined = joined[~joined.index.duplicated(keep="first")].copy()

    missing_mask = joined["tambon_id"].isna()
    if missing_mask.any():
        miss_utm = joined.loc[missing_mask].to_crs(epsg=EPSG_THAI_UTM)
        tree = cKDTree(tambon_gdf[["_x_utm", "_y_utm"]].values)
        dists_m, idxs = tree.query(
            np.column_stack([miss_utm.geometry.x.values, miss_utm.geometry.y.values]), k=1
        )
        within_tol = (dists_m / 1000.0) <= max_nearest_km
        assign_ids = np.where(within_tol, tambon_gdf["tambon_id"].values[idxs], None)
        joined.loc[missing_mask, "tambon_id"] = assign_ids

    return pd.DataFrame(joined.drop(columns=["geometry", "index_right"], errors="ignore"))


def _attach_prevalence_and_field(
    tambon_gdf: gpd.GeoDataFrame, paths_cfg: dict[str, Any]
) -> pd.DataFrame:
    res = paths_cfg["resolved"]
    out = pd.DataFrame({"tambon_id": tambon_gdf["tambon_id"].values})

    # 4a. OV human prevalence points (854 points across 2009/2014/2019)
    prev_path = res.get("v1_prevalence_points")
    if prev_path and prev_path.exists():
        print(f"  Joining human prevalence survey points: {prev_path.name}")
        pts = pd.read_csv(prev_path, encoding="utf-8-sig")
        pts["prevalence_pct"] = pd.to_numeric(pts["prevalence_pct"], errors="coerce")
        pts["tested"] = pd.to_numeric(pts.get("tested"), errors="coerce")
        pts["positive"] = pd.to_numeric(pts.get("positive"), errors="coerce")
        joined = _join_points_to_tambons(pts, "longitude", "latitude", tambon_gdf, max_nearest_km=10.0)
        joined = joined.dropna(subset=["tambon_id"])

        for yr in (2009, 2014, 2019):
            sub = joined[joined["survey_year"] == yr].groupby("tambon_id")["prevalence_pct"].mean()
            out[f"ov_human_prev_{yr}"] = out["tambon_id"].map(sub)

        agg = joined.groupby("tambon_id").agg(
            ov_human_prev_mean=("prevalence_pct", "mean"),
            ov_n_surveys=("prevalence_pct", "count"),
            prev_n_tested=("tested", "sum"),
            prev_n_positive=("positive", "sum"),
        )
        for col in agg.columns:
            out[col] = out["tambon_id"].map(agg[col])
        out["ov_n_surveys"] = out["ov_n_surveys"].fillna(0).astype(int)
        print(f"    Matched {(out['ov_n_surveys'] > 0).sum()} Tambons with survey points.")
    else:
        for col in (
            "ov_human_prev_2009", "ov_human_prev_2014", "ov_human_prev_2019",
            "ov_human_prev_mean", "prev_n_tested", "prev_n_positive",
        ):
            out[col] = np.nan
        out["ov_n_surveys"] = 0

    # 4b. Environmental Field Survey (56 sites: Bsg, Bf, Bss + water chemistry)
    fs_path = res.get("v1_field_survey")
    if fs_path and fs_path.exists():
        print(f"  Joining environmental field survey: {fs_path.name}")
        fs = pd.read_csv(fs_path, encoding="utf-8-sig")
        fs.columns = [c.strip() for c in fs.columns]
        num_cols = [
            "Lat", "Long", "Elevation (m)", "DO (mg/L)", "Temp (oC)",
            "Salinity (ppt)", "pH", "Bithynia funiculata (Bf)", "Bss",
            "Snail abundance (Bsg)", "infection rate (%)",
        ]
        for c in num_cols:
            if c in fs.columns:
                fs[c] = pd.to_numeric(fs[c], errors="coerce")

        joined_fs = _join_points_to_tambons(fs, "Long", "Lat", tambon_gdf, max_nearest_km=15.0)
        joined_fs = joined_fs.dropna(subset=["tambon_id"])

        fagg = joined_fs.groupby("tambon_id").agg(
            field_Bsg_count=("Snail abundance (Bsg)", "sum"),
            field_Bf_count=("Bithynia funiculata (Bf)", "sum"),
            field_Bss_count=("Bss", "sum"),
            field_n_sites=("Lat", "count"),
            field_ph=("pH", "mean"),
            field_salinity_ppt=("Salinity (ppt)", "mean"),
            field_do_mgl=("DO (mg/L)", "mean"),
            field_water_temp_c=("Temp (oC)", "mean"),
            field_infection_rate_pct=("infection rate (%)", "mean"),
        )
        for col in fagg.columns:
            out[col] = out["tambon_id"].map(fagg[col])

        for cnt_col in ("field_Bsg_count", "field_Bf_count", "field_Bss_count", "field_n_sites"):
            out[cnt_col] = out[cnt_col].fillna(0.0)
        out["field_n_sites"] = out["field_n_sites"].astype(int)
        print(f"    Matched {(out['field_n_sites'] > 0).sum()} Tambons with field snail sites.")
    else:
        for cnt_col in ("field_Bsg_count", "field_Bf_count", "field_Bss_count"):
            out[cnt_col] = 0.0
        out["field_n_sites"] = 0
        for col in ("field_ph", "field_salinity_ppt", "field_do_mgl", "field_water_temp_c", "field_infection_rate_pct"):
            out[col] = np.nan

    return out.drop(columns=["tambon_id"]).set_axis(tambon_gdf.index)


# ── Step 5: Tambon + River-Basin Spatial Graph ───────────────────────────────
def _build_tambon_graph(
    df: pd.DataFrame,
    x_utm: np.ndarray,
    y_utm: np.ndarray,
    k_neighbors: int = 6,
    same_basin_boost: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build undirected k-NN spatial graph over Tambons with Gaussian distance decay,
    boosting edge weights when two neighboring Tambons share a river basin.
    """
    coords_km = np.column_stack([x_utm / 1000.0, y_utm / 1000.0])
    n = len(df)
    k = min(k_neighbors, max(1, n - 1))
    tree = cKDTree(coords_km)
    dists, idxs = tree.query(coords_km, k=k + 1)

    basins = df["river_basin"].values
    valid_dists = dists[:, 1:]
    scale_km = float(np.median(valid_dists)) + 1e-6

    edge_map: dict[tuple[int, int], float] = {}
    for u in range(n):
        bu = basins[u]
        for j in range(1, k + 1):
            v = int(idxs[u, j])
            if v == u:
                continue
            d = float(dists[u, j])
            w = float(np.exp(-d / scale_km))
            if bu != "ChaoPhraya_Other" and bu == basins[v]:
                w *= same_basin_boost
            # Symmetrize undirected edges
            for a, b in ((u, v), (v, u)):
                if (a, b) not in edge_map or w > edge_map[(a, b)]:
                    edge_map[(a, b)] = w

    src_nodes = np.fromiter((e[0] for e in edge_map), dtype=np.int64, count=len(edge_map))
    dst_nodes = np.fromiter((e[1] for e in edge_map), dtype=np.int64, count=len(edge_map))
    weights = np.fromiter(edge_map.values(), dtype=np.float32, count=len(edge_map))
    edge_index = np.vstack([src_nodes, dst_nodes])
    tambon_ids = df["tambon_id"].astype(str).values
    return edge_index, weights, tambon_ids


# ── Main orchestrator ────────────────────────────────────────────────────────
def build_tambon_static_and_graph(force: bool = False) -> pd.DataFrame:
    """Build and save `tambon_static_5926.parquet` and `tambon_graph.npz`."""
    paths_cfg = load_paths()
    model_cfg = load_model_config()
    res = paths_cfg["resolved"]
    out_parquet: Path = res["tambon_static"]
    out_graph: Path = res["tambon_graph"]
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    if out_parquet.exists() and out_graph.exists() and not force:
        print(f"Cached outputs already exist: {out_parquet.name} & {out_graph.name}")
        return pd.read_parquet(out_parquet)

    print("=" * 70)
    print("  OV-GeoAI-v3: Building Tambon Static Table & River-Basin Graph")
    print("=" * 70)

    gdf = _load_tambons(paths_cfg)
    x_utm = gdf["_x_utm"].values.copy()
    y_utm = gdf["_y_utm"].values.copy()

    raster_df = _attach_raster_features(gdf, paths_cfg)
    water_df = _compute_water_metrics(gdf, paths_cfg)
    survey_df = _attach_prevalence_and_field(gdf, paths_cfg)

    static_df = pd.concat(
        [
            pd.DataFrame(gdf.drop(columns=["geometry", "_x_utm", "_y_utm"])),
            raster_df,
            water_df,
            survey_df,
        ],
        axis=1,
    )

    # Spatial nearest-neighbor imputation for zero NaNs in core numeric features
    core_numeric = (
        ["lat", "lon", "area_km2", "elevation_m", "landcover_class", "dist_water_km", "water_density",
         "srad_mean", "wind_mean", "vapr_mean"]
        + [f"bio_{i}" for i in range(1, 20)]
        + [f"{v}_{m:02d}" for v in ("tavg", "tmin", "tmax", "prec") for m in range(1, 13)]
    )
    static_df = _impute_spatial_nans(static_df, core_numeric)
    static_df["landcover_class"] = np.round(static_df["landcover_class"]).astype(np.int32)
    static_df["wetland_agri_frac"] = _derive_wetland_agri_frac(
        static_df["landcover_class"].values,
        static_df["dist_water_km"].values,
        static_df["water_density"].values,
    )

    # Enforce compact float32 for heavy numeric columns (keeps Parquet lean & fast)
    for col in core_numeric + ["wetland_agri_frac"]:
        if col not in ("lat", "lon", "landcover_class") and col in static_df.columns:
            static_df[col] = static_df[col].astype(np.float32)

    # Sanity check: zero NaNs in core features
    nan_counts = static_df[core_numeric + ["wetland_agri_frac"]].isna().sum()
    assert int(nan_counts.sum()) == 0, f"Unexpected NaNs remain: {nan_counts[nan_counts > 0]}"

    static_df.to_parquet(out_parquet, index=False)
    print(f"  Saved Tambon static table -> {out_parquet} ({static_df.shape[0]:,} rows x {static_df.shape[1]} cols)")

    # Build Tambon + river-basin graph
    gnn_cfg = (model_cfg.get("models") or {}).get("m7_spatiotemporal_gnn") or {}
    k_nn = int(gnn_cfg.get("k_neighbors", 6))
    basin_boost = float(gnn_cfg.get("same_basin_boost", 1.5))
    edge_index, edge_weight, tambon_ids = _build_tambon_graph(
        static_df, x_utm, y_utm, k_neighbors=k_nn, same_basin_boost=basin_boost
    )
    np.savez_compressed(
        out_graph,
        edge_index=edge_index,
        edge_weight=edge_weight,
        tambon_ids=tambon_ids,
    )
    print(
        f"  Saved Tambon spatial graph -> {out_graph} "
        f"({len(tambon_ids):,} nodes, {edge_index.shape[1]:,} directed edges)"
    )
    return static_df


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    force = "--force" in sys.argv
    build_tambon_static_and_graph(force=force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
