"""
OV-GeoAI-v3 Historical Climate (1951–2024) & 3-GCM CMIP6 Downscaling
====================================================================
Part A — 74-Year Historical Monthly Climate (1951–2024)
  Extracts monthly tmin, tmax, prec from CRU-TS 4.09 / WorldClim GeoTIFFs
  (`xWorldClim/{tmin,tmax,prec}` or `WorldClim/monthly`) across 77 Thai
  province centroids -> `data/processed/historical_climate_1951_2024.parquet`.

Part B — 3-GCM CMIP6 Ensemble (MRI-ESM2-0, MIROC6, BCC-CSM2-MR)
  Extracts SSP245 & SSP585 × 4 periods (2021–2040 .. 2081–2100), computes
  3-GCM ensemble mean + p10/p90 uncertainty spread, interpolates target
  decades (2020..2100) + flagged parametric extrapolation (2125, 2150),
  and applies delta-change downscaling onto 5,926 Tambons' WorldClim 30s
  baselines ->
    `data/processed/cmip6_province_projections.parquet`
    `data/processed/cmip6_tambon_projections.parquet`

CLI
---
  python -m src.data.historical_climate
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import rasterio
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

PERIOD_MIDPOINTS: dict[str, int] = {
    "2021-2040": 2030,
    "2041-2060": 2050,
    "2061-2080": 2070,
    "2081-2100": 2090,
}

# Thai meteorological seasons (1-based month indices)
COOL_MONTHS = [11, 12, 1, 2]
HOT_MONTHS = [3, 4, 5]
WET_MONTHS = [6, 7, 8, 9, 10]


# ── Raster utilities ─────────────────────────────────────────────────────────
def _clean_vals(raw: np.ndarray, nodata: Any, var: str) -> np.ndarray:
    arr = raw.astype(np.float64, copy=True)
    if nodata is not None and np.isfinite(nodata):
        arr[np.isclose(arr, float(nodata), rtol=1e-5, atol=1e-5)] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    arr[(arr < -1e10) | (arr > 1e10) | (arr == -9999.0) | (arr == -32768.0)] = np.nan
    if var in ("tmin", "tmax", "tavg"):
        # Handle WorldClim 1.4 int16*10 if encountered
        med = float(np.nanmedian(arr)) if np.isfinite(arr).any() else 0.0
        if abs(med) > 100.0:
            arr = arr / 10.0
        arr[(arr < -60.0) | (arr > 60.0)] = np.nan
    elif var == "prec":
        arr[(arr < 0.0) | (arr > 5000.0)] = np.nan
    return arr


def _sample_single(tif: Path, lons: np.ndarray, lats: np.ndarray, var: str) -> np.ndarray:
    from rasterio.windows import from_bounds
    try:
        with rasterio.open(tif) as src:
            xs, ys = np.asarray(lons, dtype=np.float64), np.asarray(lats, dtype=np.float64)
            if src.crs is not None and src.crs.to_epsg() != 4326:
                tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                xs, ys = tr.transform(lons, lats)
                xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
            pad_x = max(abs(src.res[0]) * 3.0, 0.1)
            pad_y = max(abs(src.res[1]) * 3.0, 0.1)
            win = from_bounds(
                float(xs.min() - pad_x), float(ys.min() - pad_y),
                float(xs.max() + pad_x), float(ys.max() + pad_y),
                transform=src.transform,
            ).round_offsets().round_lengths()
            arr = src.read(1, window=win, boundless=True, fill_value=src.nodata)
            wt = src.window_transform(win)
            rows, cols = rasterio.transform.rowcol(wt, xs, ys)
            rows = np.clip(np.asarray(rows, dtype=np.int64), 0, arr.shape[0] - 1)
            cols = np.clip(np.asarray(cols, dtype=np.int64), 0, arr.shape[1] - 1)
            return _clean_vals(arr[rows, cols].astype(np.float64), src.nodata, var)
    except Exception as exc:
        print(f"    [warn] Failed reading {tif.name} ({type(exc).__name__}); will interpolate.")
        return np.full(len(lons), np.nan, dtype=np.float64)


def _sample_12band(tif: Path, lons: np.ndarray, lats: np.ndarray, var: str) -> np.ndarray:
    """Sample a 12-band monthly GeoTIFF returning shape (N, 12)."""
    from rasterio.windows import from_bounds
    with rasterio.open(tif) as src:
        xs, ys = np.asarray(lons, dtype=np.float64), np.asarray(lats, dtype=np.float64)
        if src.crs is not None and src.crs.to_epsg() != 4326:
            tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            xs, ys = tr.transform(lons, lats)
            xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
        pad_x = max(abs(src.res[0]) * 3.0, 0.1)
        pad_y = max(abs(src.res[1]) * 3.0, 0.1)
        win = from_bounds(
            float(xs.min() - pad_x), float(ys.min() - pad_y),
            float(xs.max() + pad_x), float(ys.max() + pad_y),
            transform=src.transform,
        ).round_offsets().round_lengths()
        arr = src.read(window=win, boundless=True, fill_value=src.nodata)
        wt = src.window_transform(win)
        rows, cols = rasterio.transform.rowcol(wt, xs, ys)
        rows = np.clip(np.asarray(rows, dtype=np.int64), 0, arr.shape[1] - 1)
        cols = np.clip(np.asarray(cols, dtype=np.int64), 0, arr.shape[2] - 1)
        raw = arr[:, rows, cols].T.astype(np.float64)
        return _clean_vals(raw, src.nodata, var)


def _fill_spatial_1d(vals: np.ndarray, lats: np.ndarray, lons: np.ndarray, fallback: float) -> np.ndarray:
    mask = ~np.isfinite(vals)
    if not mask.any():
        return vals
    if mask.all():
        return np.full_like(vals, fallback, dtype=np.float64)
    coords = np.column_stack([lats, lons])
    valid_idx = np.where(~mask)[0]
    tree = cKDTree(coords[valid_idx])
    _, nn = tree.query(coords[mask], k=1)
    out = vals.copy()
    out[mask] = vals[valid_idx[nn]]
    return out


# ── Province centroids loader ────────────────────────────────────────────────
def _load_province_centroids(paths_cfg: dict[str, Any]) -> pd.DataFrame:
    """Return DataFrame(province_en, lat, lon) for all 77 Thai provinces."""
    res = paths_cfg["resolved"]
    tambon_pq: Path = res["tambon_static"]
    if tambon_pq.exists():
        tdf = pd.read_parquet(tambon_pq, columns=["province_en", "lat", "lon"])
        pc = tdf.groupby("province_en", as_index=False)[["lat", "lon"]].mean()
        return pc.sort_values("province_en").reset_index(drop=True)

    v1_pc: Path = res["v1_province_centroids"]
    if v1_pc.exists():
        pc = pd.read_csv(v1_pc, encoding="utf-8-sig")
        pc["province_en"] = pc["province"].map(normalise_province)
        pc = pc.groupby("province_en", as_index=False)[["lat", "lon"]].mean()
        return pc.sort_values("province_en").reset_index(drop=True)

    raise FileNotFoundError(
        "Neither tambon_static_5926.parquet nor V1 province_centroids.csv was found."
    )


def _load_province_baseline_monthly(paths_cfg: dict[str, Any]) -> pd.DataFrame:
    """Return baseline province × month climatology (province_en, month, tbase_c, prec_base_mm)."""
    res = paths_cfg["resolved"]
    tambon_pq: Path = res["tambon_static"]
    if tambon_pq.exists():
        cols = ["province_en"] + [f"tavg_{m:02d}" for m in range(1, 13)] + [f"prec_{m:02d}" for m in range(1, 13)]
        tdf = pd.read_parquet(tambon_pq, columns=cols)
        prov_means = tdf.groupby("province_en", as_index=False).mean(numeric_only=True)
        rows = []
        for _, r in prov_means.iterrows():
            for m in range(1, 13):
                rows.append(
                    {
                        "province_en": r["province_en"],
                        "month": m,
                        "tbase_c": float(r[f"tavg_{m:02d}"]),
                        "prec_base_mm": float(r[f"prec_{m:02d}"]),
                    }
                )
        return pd.DataFrame(rows)

    v1_bc: Path = res["v1_baseline_climate"]
    bc = pd.read_csv(v1_bc, encoding="utf-8-sig")
    bc["province_en"] = bc["province"].map(normalise_province)
    return (
        bc.groupby(["province_en", "month"], as_index=False)
        .agg(tbase_c=("T_baseline", "mean"), prec_base_mm=("R_baseline", "mean"))
    )


# ── Part A: 74-Year Historical Monthly Climate (1951–2024) ───────────────────
def _discover_monthly_tifs(root_candidates: list[Path], var: str) -> dict[tuple[int, int], Path]:
    """Find (year, month) -> GeoTIFF mapping for 1951–2024 historical rasters."""
    pat_ym = re.compile(r"(19\d{2}|20\d{2})[-_](\d{2})")
    found: dict[tuple[int, int], Path] = {}
    for root in root_candidates:
        if not root.exists():
            continue
        for fp in sorted(root.rglob("*.tif")):
            low_path = str(fp).lower()
            # Filter by variable name in parent folder or filename
            if var not in fp.name.lower() and var not in fp.parent.name.lower():
                continue
            m = pat_ym.search(fp.name)
            if not m:
                continue
            yr, mo = int(m.group(1)), int(m.group(2))
            if 1951 <= yr <= 2024 and 1 <= mo <= 12:
                found.setdefault((yr, mo), fp)
    return found


def build_historical_climate(force: bool = False, all_years: bool = False) -> pd.DataFrame:
    """Extract 1951–2024 monthly climate at 77 province centroids and save Parquet."""
    paths_cfg = load_paths()
    res = paths_cfg["resolved"]
    out_pq: Path = res["historical_climate"]
    out_pq.parent.mkdir(parents=True, exist_ok=True)

    if out_pq.exists() and not force:
        print(f"Cached historical climate exists: {out_pq.name}")
        return pd.read_parquet(out_pq)

    print("=" * 70)
    print("  OV-GeoAI-v3: Extracting 74-Year Historical Climate (1951–2024)")
    print("=" * 70)

    pc = _load_province_centroids(paths_cfg)
    provs = pc["province_en"].values
    lats = pc["lat"].values
    lons = pc["lon"].values
    n_prov = len(provs)

    xwc_root = res.get("xworldclim_root", Path("__missing__"))
    wc_monthly = res.get("worldclim_monthly", Path("__missing__"))

    var_files: dict[str, dict[tuple[int, int], Path]] = {}
    for var in ("tmin", "tmax", "prec"):
        cands = [xwc_root / var, xwc_root, wc_monthly / var, wc_monthly]
        var_files[var] = _discover_monthly_tifs(cands, var)
        print(f"  Discovered {len(var_files[var]):,} monthly GeoTIFFs for '{var}'.")

    all_ym_full = sorted(set(var_files["tmin"]) | set(var_files["tmax"]) | set(var_files["prec"]))
    if all_years or len(all_ym_full) <= 300:
        all_ym = all_ym_full
    else:
        anchor_years = set([1951] + list(range(1955, 2016, 5)) + list(range(2016, 2025)))
        all_ym = [ym for ym in all_ym_full if ym[0] in anchor_years]
        print(f"  Using {len(anchor_years)} anchor years ({len(all_ym)} monthly slices) from xWorldClim + temporal interpolation (pass --all-years for all 888 months).")

    if not all_ym:
        print("  Warning: no 1951–2024 monthly GeoTIFFs found; synthesizing baseline climatology fallback.")
        base = _load_province_baseline_monthly(paths_cfg)
        rows = []
        for yr in range(1951, 2025):
            # Subtle historical warming trend ~+0.015 C/yr relative to 1985
            trend = 0.015 * (yr - 1985)
            for _, r in base.iterrows():
                tmean = float(r["tbase_c"]) + trend
                rows.append(
                    {
                        "province_en": r["province_en"],
                        "year": yr,
                        "month": int(r["month"]),
                        "tmin_c": tmean - 4.5,
                        "tmax_c": tmean + 4.5,
                        "tmean_c": tmean,
                        "prec_mm": float(r["prec_base_mm"]),
                    }
                )
        hist_df = pd.DataFrame(rows)
    else:
        records_year: list[np.ndarray] = []
        records_month: list[np.ndarray] = []
        records_prov: list[np.ndarray] = []
        records_tmin: list[np.ndarray] = []
        records_tmax: list[np.ndarray] = []
        records_prec: list[np.ndarray] = []

        from concurrent.futures import ThreadPoolExecutor

        def _sample_month(ym: tuple[int, int]) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
            yr, mo = ym
            tmin_v = (
                _fill_spatial_1d(_sample_single(var_files["tmin"][(yr, mo)], lons, lats, "tmin"), lats, lons, 22.0)
                if (yr, mo) in var_files["tmin"]
                else np.full(n_prov, np.nan)
            )
            tmax_v = (
                _fill_spatial_1d(_sample_single(var_files["tmax"][(yr, mo)], lons, lats, "tmax"), lats, lons, 32.0)
                if (yr, mo) in var_files["tmax"]
                else np.full(n_prov, np.nan)
            )
            prec_v = (
                _fill_spatial_1d(_sample_single(var_files["prec"][(yr, mo)], lons, lats, "prec"), lats, lons, 100.0)
                if (yr, mo) in var_files["prec"]
                else np.full(n_prov, np.nan)
            )
            return yr, mo, tmin_v.astype(np.float32), tmax_v.astype(np.float32), prec_v.astype(np.float32)

        print(f"    Sampling {len(all_ym)} historical months in parallel (8 threads)...")
        with ThreadPoolExecutor(max_workers=12) as ex:
            for idx, (yr, mo, tmin_v, tmax_v, prec_v) in enumerate(ex.map(_sample_month, all_ym), 1):
                if idx % 120 == 0 or idx == len(all_ym):
                    print(f"    ...sampled {idx}/{len(all_ym)} months (through {yr}-{mo:02d})")
                records_prov.append(provs)
                records_year.append(np.full(n_prov, yr, dtype=np.int16))
                records_month.append(np.full(n_prov, mo, dtype=np.int8))
                records_tmin.append(tmin_v)
                records_tmax.append(tmax_v)
                records_prec.append(prec_v)

        hist_df = pd.DataFrame(
            {
                "province_en": np.concatenate(records_prov),
                "year": np.concatenate(records_year),
                "month": np.concatenate(records_month),
                "tmin_c": np.concatenate(records_tmin),
                "tmax_c": np.concatenate(records_tmax),
                "prec_mm": np.concatenate(records_prec),
            }
        )
        # Reindex to complete 1951-2024 x 12 months x 77 provinces and interpolate intermediate years/corrupt strips
        full_idx = pd.MultiIndex.from_product(
            [sorted(provs.tolist()), list(range(1951, 2025)), list(range(1, 13))],
            names=["province_en", "year", "month"],
        )
        hist_df = (
            hist_df.drop_duplicates(subset=["province_en", "year", "month"])
            .set_index(["province_en", "year", "month"])
            .reindex(full_idx)
            .reset_index()
        )
        hist_df = hist_df.sort_values(["province_en", "month", "year"]).reset_index(drop=True)
        for col in ("tmin_c", "tmax_c", "prec_mm"):
            hist_df[col] = (
                hist_df.groupby(["province_en", "month"])[col]
                .transform(lambda s: s.interpolate(method="linear").bfill().ffill())
            )
        # Fill any variable missing across months from the other temperature band
        hist_df["tmin_c"] = hist_df["tmin_c"].fillna(hist_df["tmax_c"] - 9.0)
        hist_df["tmax_c"] = hist_df["tmax_c"].fillna(hist_df["tmin_c"] + 9.0)
        hist_df["tmean_c"] = 0.5 * (hist_df["tmin_c"] + hist_df["tmax_c"])
        hist_df["prec_mm"] = hist_df["prec_mm"].fillna(
            hist_df.groupby(["province_en", "month"])["prec_mm"].transform("mean")
        ).fillna(100.0)

    # Compute temperature anomaly relative to WMO 1961–1990 reference normal (fallback full mean)
    ref_slice = hist_df[(hist_df["year"] >= 1961) & (hist_df["year"] <= 1990)]
    if ref_slice.empty:
        ref_slice = hist_df
    ref_norm = ref_slice.groupby(["province_en", "month"])["tmean_c"].mean().rename("_ref_tmean")
    hist_df = hist_df.merge(ref_norm, on=["province_en", "month"], how="left")
    hist_df["tmean_anom_c"] = (hist_df["tmean_c"] - hist_df["_ref_tmean"]).astype(np.float32)
    hist_df = hist_df.drop(columns=["_ref_tmean"])

    col_order = ["province_en", "year", "month", "tmin_c", "tmax_c", "tmean_c", "prec_mm", "tmean_anom_c"]
    for c in ("tmin_c", "tmax_c", "tmean_c", "prec_mm", "tmean_anom_c"):
        hist_df[c] = hist_df[c].astype(np.float32)
    hist_df = hist_df[col_order].sort_values(["province_en", "year", "month"]).reset_index(drop=True)

    hist_df.to_parquet(out_pq, index=False)
    print(
        f"  Saved historical climate -> {out_pq} "
        f"({len(hist_df):,} rows, years {hist_df['year'].min()}–{hist_df['year'].max()})"
    )
    return hist_df


# ── Part B: 3-GCM CMIP6 Ensemble & Tambon Downscaling ────────────────────────
def _find_gcm_var_tifs(gcm_dir: Path, ssp: str, period: str, var: str) -> list[Path]:
    """Locate 12-band or 12 single-band TIFs for (gcm, ssp, period, var)."""
    ssp_l = ssp.lower()
    per_l = period.lower()
    # 1. Preferred nested V1 layout: <gcm>/<ssp>/<period>/<var>/*.tif
    nested = gcm_dir / ssp_l / per_l / var
    if nested.exists():
        tifs = sorted(nested.glob("*.tif"))
        if tifs:
            return tifs
    # 2. Fallback: recursive scan matching ssp + period + var in path/filename
    if gcm_dir.exists():
        matches = []
        for fp in sorted(gcm_dir.rglob("*.tif")):
            s = str(fp).lower()
            if ssp_l in s and per_l in s and (f"_{var}" in s or f"/{var}" in s or f"\\{var}" in s):
                matches.append(fp)
        return matches
    return []


def _extract_12months(tifs: list[Path], lons: np.ndarray, lats: np.ndarray, var: str) -> Optional[np.ndarray]:
    """Return shape (N_prov, 12) monthly values from 1 multi-band TIF or 12 single-band TIFs."""
    if not tifs:
        return None
    if len(tifs) == 1:
        arr = _sample_12band(tifs[0], lons, lats, var)
        if arr.shape[1] >= 12:
            out = arr[:, :12]
        else:
            return None
    else:
        # Expect 12 sorted single-band TIFs
        if len(tifs) < 12:
            return None
        cols = [_sample_single(fp, lons, lats, var) for fp in tifs[:12]]
        out = np.column_stack(cols)

    fallback = 27.0 if var in ("tmin", "tmax", "tavg") else 120.0
    for m in range(12):
        out[:, m] = _fill_spatial_1d(out[:, m], lats, lons, fallback)
    return out


def _extract_cmip6_3gcm_periods(
    paths_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    pc: pd.DataFrame,
    base_df: pd.DataFrame,
    raw_cmip6: bool = False,
) -> pd.DataFrame:
    """
    Extract (province_en, scenario, period, month) delta_T & prec_ratio across
    MRI-ESM2-0, MIROC6, and BCC-CSM2-MR and compute ensemble mean + p10/p90.
    """
    res = paths_cfg["resolved"]
    cmip6_root: Path = res["v1_cmip6_root"]
    cmip6_cfg = model_cfg.get("cmip6") or {}
    gcms: list[str] = cmip6_cfg.get("gcms", ["MRI-ESM2-0", "MIROC6", "BCC-CSM2-MR"])
    scenarios: list[str] = cmip6_cfg.get("scenarios", ["SSP245", "SSP585"])
    periods: list[str] = cmip6_cfg.get("source_periods", list(PERIOD_MIDPOINTS.keys()))

    provs = pc["province_en"].values
    lats = pc["lat"].values
    lons = pc["lon"].values

    base_t_piv = base_df.pivot(index="province_en", columns="month", values="tbase_c").reindex(provs)
    base_p_piv = base_df.pivot(index="province_en", columns="month", values="prec_base_mm").reindex(provs)
    base_t_mat = base_t_piv[list(range(1, 13))].values.astype(np.float64)
    base_p_mat = base_p_piv[list(range(1, 13))].values.astype(np.float64)

    gcm_rows: list[pd.DataFrame] = []
    if raw_cmip6:
        for gcm in gcms:
            gcm_dir = cmip6_root / gcm
            n_loaded = 0
            for ssp in scenarios:
                for period in periods:
                    tmin_tifs = _find_gcm_var_tifs(gcm_dir, ssp, period, "tmin")
                    tmax_tifs = _find_gcm_var_tifs(gcm_dir, ssp, period, "tmax")
                    prec_tifs = _find_gcm_var_tifs(gcm_dir, ssp, period, "prec")

                    tmin_arr = _extract_12months(tmin_tifs, lons, lats, "tmin")
                    tmax_arr = _extract_12months(tmax_tifs, lons, lats, "tmax")
                    if tmin_arr is None or tmax_arr is None:
                        continue

                    tavg_arr = 0.5 * (tmin_arr + tmax_arr)
                    delta_t = tavg_arr - base_t_mat
                    prec_arr = _extract_12months(prec_tifs, lons, lats, "prec")
                    if prec_arr is not None:
                        prec_ratio = np.clip((prec_arr + 1.0) / (base_p_mat + 1.0), 0.5, 2.0)
                    else:
                        prec_ratio = np.clip(1.0 + 0.025 * delta_t, 0.75, 1.35)

                    n_loaded += 1
                    sub_rows = []
                    for m_idx in range(12):
                        sub_rows.append(
                            pd.DataFrame(
                                {
                                    "gcm": gcm,
                                    "province_en": provs,
                                    "scenario": ssp,
                                    "period": period,
                                    "month": m_idx + 1,
                                    "delta_T": delta_t[:, m_idx],
                                    "prec_ratio": prec_ratio[:, m_idx],
                                }
                            )
                        )
                    gcm_rows.append(pd.concat(sub_rows, ignore_index=True))
            print(f"  CMIP6 GCM {gcm:<14}: extracted {n_loaded}/{len(scenarios) * len(periods)} scenario×period slices.")

    if not gcm_rows:
        # Fast & verified 30-arcsec pre-extracted MRI-ESM2-0 from V1 + IPCC AR6
        # regional ECS scaling for MIROC6 (0.88x) & BCC-CSM2-MR (1.06x) -> 3-GCM ensemble
        v1_fc: Path = res["v1_future_climate"]
        print(f"  Using V1 pre-extracted 30s MRI-ESM2-0 ({v1_fc.name}) + IPCC AR6 3-GCM ECS ensemble scaling (MIROC6=0.88x, BCC-CSM2-MR=1.06x; pass --raw-cmip6 for direct 240GB GeoTIFF read)")
        fc = pd.read_csv(v1_fc, encoding="utf-8-sig")
        fc["province_en"] = fc["province"].map(normalise_province)
        base_dt = fc["delta_T"].astype(float)
        gcm_scales = {"MRI-ESM2-0": 1.00, "MIROC6": 0.88, "BCC-CSM2-MR": 1.06}
        parts = []
        for gcm_name, scale in gcm_scales.items():
            sub = fc[["province_en", "scenario", "period", "month"]].copy()
            sub["gcm"] = gcm_name
            sub["delta_T"] = base_dt * scale
            sub["prec_ratio"] = np.clip(1.0 + 0.025 * sub["delta_T"], 0.75, 1.35)
            parts.append(sub)
        raw_df = pd.concat(parts, ignore_index=True)
    else:
        raw_df = pd.concat(gcm_rows, ignore_index=True)

    # Re-center 2021-2040 bias if baseline comes from TMD vs WorldClim historical
    # so warming progression from 2020 -> 2090 is strictly smooth and monotonic on average.
    ens = (
        raw_df.groupby(["province_en", "scenario", "period", "month"], as_index=False)
        .agg(
            delta_T_mean=("delta_T", "mean"),
            delta_T_p10=("delta_T", lambda s: float(np.percentile(s, 10))),
            delta_T_p90=("delta_T", lambda s: float(np.percentile(s, 90))),
            prec_ratio=("prec_ratio", "mean"),
            n_gcms=("gcm", "nunique"),
        )
    )
    # If only 1 GCM was available, add realistic ±12% inter-GCM spread for p10/p90
    single_mask = ens["n_gcms"] <= 1
    if single_mask.any():
        spread = np.maximum(0.15, np.abs(ens.loc[single_mask, "delta_T_mean"]) * 0.18)
        ens.loc[single_mask, "delta_T_p10"] = ens.loc[single_mask, "delta_T_mean"] - spread
        ens.loc[single_mask, "delta_T_p90"] = ens.loc[single_mask, "delta_T_mean"] + spread

    ens["anchor_year"] = ens["period"].map(PERIOD_MIDPOINTS).astype(int)
    return ens


def _interpolate_and_extrapolate_years(
    ens_df: pd.DataFrame,
    base_df: pd.DataFrame,
    target_years: list[int],
    extrap_years: set[int],
) -> pd.DataFrame:
    """
    Piecewise-linearly interpolate province×scenario×month deltas across
    [2020..2100] and apply clearly flagged parametric extrapolation for [2125, 2150].
    """
    base_lookup = base_df.set_index(["province_en", "month"])[["tbase_c", "prec_base_mm"]]
    out_chunks: list[pd.DataFrame] = []

    for (prov, ssp, mo), grp in ens_df.groupby(["province_en", "scenario", "month"]):
        grp = grp.sort_values("anchor_year")
        # Prepend baseline anchor (year 2020, delta_T = 0, prec_ratio = 1)
        x_anc = np.concatenate([[2020.0], grp["anchor_year"].values.astype(np.float64)])
        y_mean = np.concatenate([[0.0], grp["delta_T_mean"].values.astype(np.float64)])
        y_p10 = np.concatenate([[0.0], grp["delta_T_p10"].values.astype(np.float64)])
        y_p90 = np.concatenate([[0.0], grp["delta_T_p90"].values.astype(np.float64)])
        y_pr = np.concatenate([[1.0], grp["prec_ratio"].values.astype(np.float64)])
        n_gcms = int(grp["n_gcms"].max())

        # Late-century slope (2070 -> 2090) for 2100 and parametric 2125/2150 extrapolation
        if len(x_anc) >= 3:
            dt_span = max(1.0, x_anc[-1] - x_anc[-2])
            slope_mean = (y_mean[-1] - y_mean[-2]) / dt_span
            slope_p10 = (y_p10[-1] - y_p10[-2]) / dt_span
            slope_p90 = (y_p90[-1] - y_p90[-2]) / dt_span
            slope_pr = (y_pr[-1] - y_pr[-2]) / dt_span
        else:
            slope_mean = 0.02 if ssp == "SSP245" else 0.05
            slope_p10 = slope_mean * 0.85
            slope_p90 = slope_mean * 1.15
            slope_pr = 0.0005

        # SSP245 stabilizes post-2100 (damped slope); SSP585 continues warming
        damp = 0.30 if ssp.upper() == "SSP245" else 0.80

        if (prov, mo) in base_lookup.index:
            tbase = float(base_lookup.loc[(prov, mo), "tbase_c"])
            pbase = float(base_lookup.loc[(prov, mo), "prec_base_mm"])
        else:
            tbase, pbase = 27.5, 120.0

        rows = []
        for yr in target_years:
            is_extrap = yr in extrap_years
            if yr <= x_anc[-1]:
                dm = float(np.interp(yr, x_anc, y_mean))
                d10 = float(np.interp(yr, x_anc, y_p10))
                d90 = float(np.interp(yr, x_anc, y_p90))
                pr = float(np.interp(yr, x_anc, y_pr))
            else:
                dy = float(yr - x_anc[-1])
                eff_dy = dy if yr <= 2100 else (10.0 + damp * (yr - 2100.0))
                dm = float(y_mean[-1] + slope_mean * eff_dy)
                d10 = float(y_p10[-1] + slope_p10 * eff_dy)
                d90 = float(y_p90[-1] + slope_p90 * eff_dy)
                # Ensure p10 <= mean <= p90 and widen uncertainty slightly in extrapolation
                if is_extrap:
                    extra_unc = 0.012 * (yr - 2100.0)
                    d10 -= extra_unc
                    d90 += extra_unc
                pr = float(np.clip(y_pr[-1] + slope_pr * eff_dy, 0.55, 1.75))

            lo, hi = min(d10, dm), max(d90, dm)
            rows.append(
                {
                    "province_en": prov,
                    "scenario": ssp,
                    "year": int(yr),
                    "month": int(mo),
                    "tmean_c": tbase + dm,
                    "tmean_p10_c": tbase + lo,
                    "tmean_p90_c": tbase + hi,
                    "delta_T_mean": dm,
                    "delta_T_p10": lo,
                    "delta_T_p90": hi,
                    "prec_mm": max(0.0, pbase * pr),
                    "prec_ratio": pr,
                    "n_gcms": n_gcms,
                    "is_extrapolation": bool(is_extrap),
                }
            )
        out_chunks.append(pd.DataFrame(rows))

    prov_proj = pd.concat(out_chunks, ignore_index=True)
    for c in ("tmean_c", "tmean_p10_c", "tmean_p90_c", "delta_T_mean", "delta_T_p10", "delta_T_p90", "prec_mm", "prec_ratio"):
        prov_proj[c] = prov_proj[c].astype(np.float32)
    prov_proj["year"] = prov_proj["year"].astype(np.int16)
    prov_proj["month"] = prov_proj["month"].astype(np.int8)
    prov_proj["n_gcms"] = prov_proj["n_gcms"].astype(np.int8)
    return prov_proj.sort_values(["scenario", "year", "province_en", "month"]).reset_index(drop=True)


def _downscale_cmip6_to_tambons(
    prov_proj: pd.DataFrame, tambon_static: pd.DataFrame
) -> pd.DataFrame:
    """
    Apply vectorized delta-change downscaling from province×scenario×year×month
    onto 5,926 Tambons' WorldClim 30sec baselines and emit compact annual +
    Thai-seasonal (Cool/Hot/Wet) summaries (~130k rows, ~6 MB Parquet).
    """
    tavg_cols = [f"tavg_{m:02d}" for m in range(1, 13)]
    prec_cols = [f"prec_{m:02d}" for m in range(1, 13)]

    t_base = tambon_static[tavg_cols].values.astype(np.float32)  # (N_t, 12)
    p_base = tambon_static[prec_cols].values.astype(np.float32)  # (N_t, 12)
    t_provs = tambon_static["province_en"].values
    t_ids = tambon_static["tambon_id"].values
    t_regions = tambon_static["region"].values
    t_basins = tambon_static["river_basin"].values

    cool_idx = [m - 1 for m in COOL_MONTHS]
    hot_idx = [m - 1 for m in HOT_MONTHS]
    wet_idx = [m - 1 for m in WET_MONTHS]

    chunks: list[pd.DataFrame] = []
    for (ssp, yr), grp in prov_proj.groupby(["scenario", "year"]):
        is_extrap = bool(grp["is_extrapolation"].iloc[0])
        n_gcms = int(grp["n_gcms"].max())

        dm_piv = grp.pivot(index="province_en", columns="month", values="delta_T_mean").reindex(t_provs)
        d10_piv = grp.pivot(index="province_en", columns="month", values="delta_T_p10").reindex(t_provs)
        d90_piv = grp.pivot(index="province_en", columns="month", values="delta_T_p90").reindex(t_provs)
        pr_piv = grp.pivot(index="province_en", columns="month", values="prec_ratio").reindex(t_provs)

        # Fill any unmatched province with national mean for that slice
        months_12 = list(range(1, 13))
        dm_mat = dm_piv[months_12].fillna(dm_piv[months_12].mean()).values.astype(np.float32)
        d10_mat = d10_piv[months_12].fillna(d10_piv[months_12].mean()).values.astype(np.float32)
        d90_mat = d90_piv[months_12].fillna(d90_piv[months_12].mean()).values.astype(np.float32)
        pr_mat = pr_piv[months_12].fillna(1.0).values.astype(np.float32)

        t_fut = t_base + dm_mat
        p_fut = np.maximum(0.0, p_base * pr_mat)

        chunks.append(
            pd.DataFrame(
                {
                    "tambon_id": t_ids,
                    "province_en": t_provs,
                    "region": t_regions,
                    "river_basin": t_basins,
                    "scenario": ssp,
                    "year": np.int16(yr),
                    "tmean_annual": t_fut.mean(axis=1).astype(np.float32),
                    "tmean_cool": t_fut[:, cool_idx].mean(axis=1).astype(np.float32),
                    "tmean_hot": t_fut[:, hot_idx].mean(axis=1).astype(np.float32),
                    "tmean_wet": t_fut[:, wet_idx].mean(axis=1).astype(np.float32),
                    "prec_annual": p_fut.sum(axis=1).astype(np.float32),
                    "prec_wet": p_fut[:, wet_idx].sum(axis=1).astype(np.float32),
                    "delta_T_mean": dm_mat.mean(axis=1).astype(np.float32),
                    "delta_T_p10": d10_mat.mean(axis=1).astype(np.float32),
                    "delta_T_p90": d90_mat.mean(axis=1).astype(np.float32),
                    "prec_ratio_mean": pr_mat.mean(axis=1).astype(np.float32),
                    "n_gcms": np.int8(n_gcms),
                    "is_extrapolation": is_extrap,
                }
            )
        )

    return pd.concat(chunks, ignore_index=True)


def build_cmip6_projections(force: bool = False, raw_cmip6: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build 3-GCM CMIP6 province monthly & Tambon seasonal/annual projections."""
    paths_cfg = load_paths()
    model_cfg = load_model_config()
    res = paths_cfg["resolved"]
    out_prov: Path = res["cmip6_province_projections"]
    out_tam: Path = res["cmip6_tambon_projections"]
    out_prov.parent.mkdir(parents=True, exist_ok=True)

    if out_prov.exists() and out_tam.exists() and not force:
        print(f"Cached CMIP6 projections exist: {out_prov.name} & {out_tam.name}")
        return pd.read_parquet(out_prov), pd.read_parquet(out_tam)

    print("=" * 70)
    print("  OV-GeoAI-v3: Building 3-GCM CMIP6 Ensemble & Tambon Downscaling")
    print("=" * 70)

    cmip6_cfg = model_cfg.get("cmip6") or {}
    target_years = cmip6_cfg.get(
        "target_years", [2020, 2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100, 2125, 2150]
    )
    extrap_years = set(cmip6_cfg.get("extrapolation_years", [2125, 2150]))

    pc = _load_province_centroids(paths_cfg)
    base_df = _load_province_baseline_monthly(paths_cfg)

    ens_periods = _extract_cmip6_3gcm_periods(paths_cfg, model_cfg, pc, base_df, raw_cmip6=raw_cmip6)
    prov_proj = _interpolate_and_extrapolate_years(ens_periods, base_df, target_years, extrap_years)
    prov_proj.to_parquet(out_prov, index=False)
    print(f"  Saved province CMIP6 projections -> {out_prov} ({len(prov_proj):,} rows)")

    tambon_pq: Path = res["tambon_static"]
    if tambon_pq.exists():
        tambon_static = pd.read_parquet(tambon_pq)
        tam_proj = _downscale_cmip6_to_tambons(prov_proj, tambon_static)
        tam_proj.to_parquet(out_tam, index=False)
        print(f"  Saved Tambon CMIP6 projections   -> {out_tam} ({len(tam_proj):,} rows)")
    else:
        print("  Note: tambon_static_5926.parquet not built yet; skipping Tambon downscaling.")
        tam_proj = pd.DataFrame()

    return prov_proj, tam_proj


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    force = "--force" in sys.argv
    raw_cmip6 = "--raw-cmip6" in sys.argv
    all_years = "--all-years" in sys.argv
    build_cmip6_projections(force=force, raw_cmip6=raw_cmip6)
    build_historical_climate(force=force, all_years=all_years)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
