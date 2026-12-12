"""
OV-GeoAI-v3 Multi-Horizon Early Warning & Surveillance SOP Engine (Component 7).

Generates 5,926-Tambon multi-host OV transmission risk forecasts across all 12
operational horizons: ``[1, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90, 180]`` days.

Pipeline:
1. Loads static Tambon features (``tambon_static_5926.parquet``), baseline snail
   SDM (``tambon_snail_sdm.parquet``), and daily meteorological anchors
   (``weather_daily_anchors.parquet``).
2. Downscales 28-anchor weather to 5,926 Tambons via
   ``src.data.weather_engine.downscale_to_tambons`` (with WorldClim 30sec
   climatology fallback if weather cache is absent).
3. Runs the vectorized 5-compartment ``CoupledMultiHostODE`` daily trajectory
   (``I_Bsg``, ``I_Bf``, ``I_Bss``, ``I_fish``, ``I_human``) + dynamic 3-species
   habitat suitability ``predict_dynamic_suitability``.
4. Optionally blends the trained leakage-free Physics-Informed AI Ensemble
   (``models/artifacts/m5_ensemble.joblib`` + ``conformal_quantiles.json``) when
   present, falling back deterministically to the mechanistic ODE + SDM model.
5. Assigns 4-tier alert levels (``Low``, ``Watch``, ``Warning``,
   ``Critical Alert``) and tailored bilingual (EN/TH) Surveillance SOP actions.
6. Saves:
   - ``data/forecasts/early_warning_tambon_all_horizons.parquet``
   - ``data/forecasts/early_warning_province_summary.parquet``

CLI usage:
    python -m src.forecast.early_warning
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

from src.biology.coupled_ode import CoupledMultiHostODE
from src.biology.snail_sdm import SPECIES_KEYS, load_snail_sdm, predict_dynamic_suitability
from src.utils.config import get_project_root, load_model_config, load_paths, load_species_config

warnings.filterwarnings("ignore")

HORIZONS: list[int] = [1, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90, 180]

ALERT_THRESHOLDS: dict[str, float] = {
    "Critical Alert": 0.61,
    "Warning": 0.56,
    "Watch": 0.50,
    "Low": 0.0,
}

# Horizon-dependent fallback 90% half-width when Split Conformal JSON is absent
_FALLBACK_CI90_HALFWIDTH: dict[int, float] = {
    1: 0.018,
    3: 0.022,
    5: 0.025,
    7: 0.028,
    10: 0.032,
    15: 0.036,
    20: 0.040,
    30: 0.046,
    45: 0.052,
    60: 0.058,
    90: 0.068,
    180: 0.085,
}

# In-process read cache for fast FastAPI / Streamlit queries
_EW_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Alert Classification & Actionable Surveillance SOP Generator
# ---------------------------------------------------------------------------


def classify_alert_level(risk: float) -> str:
    """Map composite OV risk in ``[0, 1]`` to 4-tier early warning alert level."""
    if not np.isfinite(risk):
        return "Low"
    if risk >= ALERT_THRESHOLDS["Critical Alert"]:
        return "Critical Alert"
    if risk >= ALERT_THRESHOLDS["Warning"]:
        return "Warning"
    if risk >= ALERT_THRESHOLDS["Watch"]:
        return "Watch"
    return "Low"


def classify_alert_array(risk_arr: np.ndarray) -> np.ndarray:
    """Vectorized 4-tier alert classification."""
    r = np.asarray(risk_arr, dtype=np.float64)
    return np.where(
        r >= ALERT_THRESHOLDS["Critical Alert"],
        "Critical Alert",
        np.where(
            r >= ALERT_THRESHOLDS["Warning"],
            "Warning",
            np.where(r >= ALERT_THRESHOLDS["Watch"], "Watch", "Low"),
        ),
    )


def recommend_surveillance_action(
    alert_level: str,
    dominant_species: str,
    risk_fish: float,
    horizon_day: int,
) -> str:
    """
    Generate an actionable, concise bilingual (EN/TH) surveillance SOP tailored
    to alert level, dominant *Bithynia* taxon, fish infection risk, and horizon.
    """
    sp_habitat = {
        "Bsg": "Bs.g. paddy/pond snail survey (สำรวจหอย บ.ก. ในนาข้าว/หนองน้ำ)",
        "Bf": "B.f. upland stream/irrigation snail survey (สำรวจหอย B.f. ในลำธาร/คลองส่งน้ำภาคเหนือ)",
        "Bss": "Bs.s. lowland canal/wetland snail survey (สำรวจหอย บ.ส. ในคลอง/พื้นที่ชุ่มน้ำ)",
    }.get(str(dominant_species), "Bithynia snail survey (สำรวจหอยน้ำจืด)")

    fish_note = (
        " + Cyprinid raw-fish metacercariae market screening (ตรวจเมตาเซอร์คาเรียปลาน้ำจืด/รณรงค์งดปลาดิบ)"
        if float(risk_fish) >= 0.12
        else ""
    )

    if horizon_day <= 10:
        cadence = "Immediate 1-10d SRRT/VHV response (แจ้งเตือนด่วน อสม./รพ.สต.)"
    elif horizon_day <= 45:
        cadence = "Pre-emptive 15-45d mobilization (เตรียมทีมคัดกรองอุจจาระและยาพราซิควอนเทล)"
    else:
        cadence = "Seasonal 60-180d resource & MDA planning (วางแผนงบประมาณและ MDA ประจำฤดูกาล)"

    if alert_level == "Critical Alert":
        return f"[CRITICAL] {cadence}: Activate stool screening & targeted Praziquantel MDA + {sp_habitat}{fish_note}."
    if alert_level == "Warning":
        return f"[WARNING] {cadence}: Intensify {sp_habitat}{fish_note}; verify village sanitation & stool-test clinics."
    if alert_level == "Watch":
        return f"[WATCH] {cadence}: Routine {sp_habitat}{fish_note}; monitor rainfall/temperature surge."
    return f"[LOW] Routine passive surveillance (เฝ้าระวังตามปกติ) — {sp_habitat}."


# ---------------------------------------------------------------------------
# Optional AI Ensemble + Conformal Uncertainty Loader
# ---------------------------------------------------------------------------


def _load_optional_ai_artifacts(proj_root: Path) -> tuple[Any, dict[str, Any], list[str]]:
    """
    Load optional trained AI ensemble (``m5_ensemble.joblib``), conformal
    quantiles (``conformal_quantiles.json``), and feature columns if present.
    Never fails if Component 6 benchmark has not run yet.
    """
    art_dir = proj_root / "models" / "artifacts"
    ensemble_obj = None
    conformal: dict[str, Any] = {}
    feature_cols: list[str] = []

    ens_path = art_dir / "m5_ensemble.joblib"
    if ens_path.exists():
        try:
            ensemble_obj = joblib.load(ens_path)
        except Exception:
            ensemble_obj = None

    conf_path = art_dir / "conformal_quantiles.json"
    if conf_path.exists():
        try:
            conformal = json.loads(conf_path.read_text(encoding="utf-8"))
        except Exception:
            conformal = {}

    fcol_path = art_dir / "feature_cols.json"
    if fcol_path.exists():
        try:
            loaded_cols = json.loads(fcol_path.read_text(encoding="utf-8"))
            if isinstance(loaded_cols, list):
                feature_cols = [str(c) for c in loaded_cols]
        except Exception:
            feature_cols = []

    return ensemble_obj, conformal, feature_cols


def _get_conformal_q90(conformal: dict[str, Any], horizon_day: int) -> float:
    """Resolve split-conformal 90% half-width for horizon ``h``, with safe fallback."""
    if isinstance(conformal, dict) and conformal:
        h_idx = HORIZONS.index(horizon_day) if horizon_day in HORIZONS else 0
        # Exact schema written by src/models/benchmark.py:
        # {"M5_PI_GeoAI_Ensemble_tabular": {"q_90": [12 floats]}, "M5_PI_GeoAI_Ensemble": {"q_90": [12 floats]}}
        for model_key in ("M5_PI_GeoAI_Ensemble_tabular", "M5_PI_GeoAI_Ensemble"):
            entry = conformal.get(model_key)
            if isinstance(entry, dict) and isinstance(entry.get("q_90"), list):
                q_list = entry["q_90"]
                if h_idx < len(q_list) and np.isfinite(float(q_list[h_idx])):
                    return float(np.clip(float(q_list[h_idx]), 0.005, 0.25))
        # Generic dict fallbacks
        h_str = str(horizon_day)
        for container_key in ("q90_by_horizon", "by_horizon", "horizons"):
            sub = conformal.get(container_key)
            if isinstance(sub, dict) and h_str in sub:
                val = sub[h_str]
                if isinstance(val, dict):
                    q = val.get("q90", val.get("q_90", val.get("0.10")))
                    if q is not None and np.isfinite(float(q)):
                        return float(np.clip(float(q), 0.005, 0.25))
                elif np.isfinite(float(val)):
                    return float(np.clip(float(val), 0.005, 0.25))
        if "q90" in conformal and np.isfinite(float(conformal["q90"])):
            return float(np.clip(float(conformal["q90"]), 0.005, 0.25))
    return _FALLBACK_CI90_HALFWIDTH.get(horizon_day, 0.045)


def _try_blend_ai_ensemble(
    ode_composite: np.ndarray,
    horizon_day: int,
    tambon_df: pd.DataFrame,
    tmean_c: np.ndarray,
    prec_mm: np.ndarray,
    h_dict: dict[str, np.ndarray],
    kt_eff: np.ndarray,
    ensemble_obj: Any,
    feature_cols: list[str],
) -> tuple[np.ndarray, bool]:
    """
    Attempt to blend Component 6 ``predict_ensemble_with_uncertainty`` output with
    the mechanistic ODE composite risk. Returns ``(blended_risk, used_ai)``.
    """
    if ensemble_obj is None:
        return ode_composite, False
    try:
        from src.models.benchmark import predict_ensemble_with_uncertainty  # type: ignore

        feat_dict: dict[str, Any] = {
            "tmean_c": tmean_c,
            "prec_mm": prec_mm,
            "H_Bsg": h_dict["H_Bsg"],
            "H_Bf": h_dict["H_Bf"],
            "H_Bss": h_dict["H_Bss"],
            "KT_eff": kt_eff,
            "ode_risk": ode_composite,
            "horizon_day": np.full(len(tambon_df), horizon_day, dtype=float),
        }
        for col in ("lat", "lon", "elevation_m", "dist_water_km", "water_density", "wetland_agri_frac"):
            if col in tambon_df.columns:
                feat_dict[col] = pd.to_numeric(tambon_df[col], errors="coerce").fillna(0.0).to_numpy()
        X_df = pd.DataFrame(feat_dict)
        if feature_cols:
            for c in feature_cols:
                if c not in X_df.columns and c in tambon_df.columns:
                    X_df[c] = pd.to_numeric(tambon_df[c], errors="coerce").fillna(0.0).to_numpy()

        pred_out = predict_ensemble_with_uncertainty(X_df, ode_composite)
        if isinstance(pred_out, dict):
            ai_pred = np.asarray(pred_out.get("point", pred_out.get("pred")), dtype=np.float64)
            out_horizons = list(pred_out.get("horizons", HORIZONS))
        elif isinstance(pred_out, tuple) and len(pred_out) >= 1:
            ai_pred = np.asarray(pred_out[0], dtype=np.float64)
            out_horizons = HORIZONS
        else:
            ai_pred = np.asarray(pred_out, dtype=np.float64)
            out_horizons = HORIZONS

        if ai_pred.ndim == 2:
            h_idx = out_horizons.index(horizon_day) if horizon_day in out_horizons else 0
            ai_pred = ai_pred[:, min(h_idx, ai_pred.shape[1] - 1)]

        if ai_pred.shape == ode_composite.shape and np.isfinite(ai_pred).all():
            blended = np.clip(0.55 * ai_pred + 0.45 * ode_composite, 0.0, 1.0)
            return blended, True
    except Exception:
        pass
    return ode_composite, False


# ---------------------------------------------------------------------------
# Fast 180-Day Weather Matrix Builder (Anchors -> 5,926 Tambons)
# ---------------------------------------------------------------------------


def _build_180d_weather_matrices(
    tambon_df: pd.DataFrame,
    anchor_weather_df: Optional[pd.DataFrame],
    start_date: date,
    max_horizon: int = 180,
) -> tuple[np.ndarray, np.ndarray, list[date], dict[int, np.ndarray]]:
    """
    Build dense daily ``(max_horizon, N)`` temperature (C) and daily rainfall
    (mm/day) matrices for all Tambons, plus per-horizon weather source labels.
    Uses ``src.data.weather_engine`` anchor mapping + WorldClim 30sec offsets
    so downscaling matches ``downscale_to_tambons`` exactly while executing in
    <0.3 s for 180 days x 5,926 Tambons.
    """
    n = len(tambon_df)
    target_dates = [start_date + timedelta(days=h) for h in range(1, max_horizon + 1)]
    months = np.array([d.month for d in target_dates], dtype=int)

    has_wc = all(
        f"tavg_{m:02d}" in tambon_df.columns and f"prec_{m:02d}" in tambon_df.columns
        for m in range(1, 13)
    )
    if has_wc:
        t_wc = np.stack(
            [pd.to_numeric(tambon_df[f"tavg_{m:02d}"], errors="coerce").fillna(27.5).to_numpy(dtype=np.float64) for m in range(1, 13)],
            axis=0,
        )  # (12, N)
        p_wc = np.stack(
            [pd.to_numeric(tambon_df[f"prec_{m:02d}"], errors="coerce").fillna(110.0).to_numpy(dtype=np.float64) for m in range(1, 13)],
            axis=0,
        )  # (12, N) monthly mm
    else:
        t_wc = np.full((12, n), 27.5, dtype=np.float64)
        p_wc = np.full((12, n), 110.0, dtype=np.float64)

    # Default climatology fallback arrays
    temp_mat = t_wc[months - 1, :].copy()
    prec_mat = np.maximum(p_wc[months - 1, :] / 30.0, 0.0)
    horizon_sources: dict[int, np.ndarray] = {
        h: np.full(n, "worldclim_climatology", dtype=object) for h in HORIZONS
    }

    if anchor_weather_df is None or anchor_weather_df.empty:
        return temp_mat, prec_mat, target_dates, horizon_sources

    try:
        from scipy.spatial import cKDTree
        from src.data.weather_engine import (
            downscale_to_tambons,
            get_anchors_df,
            map_to_nearest_anchor,
        )

        adf = anchor_weather_df.copy()
        adf["date"] = pd.to_datetime(adf["date"]).dt.date

        # Use actual downscale_to_tambons on the 12 operational horizon dates for exact metadata
        h_date_list = [start_date + timedelta(days=h) for h in HORIZONS if h <= max_horizon]
        ds_h = downscale_to_tambons(anchor_weather_df, tambon_df, target_dates=h_date_list)
        if not ds_h.empty:
            ds_h["date_d"] = pd.to_datetime(ds_h["date"]).dt.date
            for h in HORIZONS:
                if h > max_horizon:
                    continue
                d_h = start_date + timedelta(days=h)
                sub = ds_h[ds_h["date_d"] == d_h]
                if len(sub) == n:
                    horizon_sources[h] = sub["source"].to_numpy(dtype=object)

        # Vectorized daily mapping for all 180 steps (consistent with downscale_to_tambons)
        anchors_meta = get_anchors_df().set_index("anchor_id")
        a_ids = map_to_nearest_anchor(tambon_df).to_numpy()
        anchor_list = list(anchors_meta.index)
        a_to_idx = {aid: i for i, aid in enumerate(anchor_list)}
        tam_a_idx = np.array([a_to_idx[a] for a in a_ids], dtype=int)

        if has_wc:
            tree_t = cKDTree(tambon_df[["lat", "lon"]].to_numpy(dtype=float))
            _, anc_t_idx = tree_t.query(anchors_meta[["lat", "lon"]].to_numpy(dtype=float), k=1)
            anc_t_wc = t_wc[:, anc_t_idx]  # (12, A)
            anc_p_wc = p_wc[:, anc_t_idx]  # (12, A)
            t_off_12 = np.clip(t_wc - anc_t_wc[:, tam_a_idx], -8.0, 8.0)  # (12, N)
            p_rat_12 = np.clip((p_wc + 1.0) / (anc_p_wc[:, tam_a_idx] + 1.0), 0.3, 3.0)
        else:
            elev_a = anchors_meta["elevation_m"].to_numpy(dtype=float)[tam_a_idx]
            elev_t = pd.to_numeric(tambon_df.get("elevation_m", 100.0), errors="coerce").fillna(100.0).to_numpy(dtype=float)
            t_off_12 = np.tile(np.clip(-0.0065 * (elev_t - elev_a), -8.0, 8.0), (12, 1))
            p_rat_12 = np.ones((12, n), dtype=np.float64)

        piv_t = adf.pivot_table(index="date", columns="anchor_id", values="tmean_c", aggfunc="first").reindex(columns=anchor_list)
        piv_p = adf.pivot_table(index="date", columns="anchor_id", values="prec_mm", aggfunc="first").reindex(columns=anchor_list)
        piv_s = adf.pivot_table(index="date", columns="anchor_id", values="source", aggfunc="first").reindex(columns=anchor_list)

        for d_idx, dt in enumerate(target_dates):
            mo_idx = dt.month - 1
            if dt in piv_t.index:
                t_a = piv_t.loc[dt].to_numpy(dtype=np.float64)
                p_a = piv_p.loc[dt].to_numpy(dtype=np.float64)
                t_day = t_a[tam_a_idx] + t_off_12[mo_idx]
                p_day = np.maximum(p_a[tam_a_idx] * p_rat_12[mo_idx], 0.0)
                temp_mat[d_idx] = np.where(np.isfinite(t_day), t_day, temp_mat[d_idx])
                prec_mat[d_idx] = np.where(np.isfinite(p_day), p_day, prec_mat[d_idx])
                h_day = d_idx + 1
                if h_day in horizon_sources and dt in piv_s.index:
                    s_a = piv_s.loc[dt].to_numpy(dtype=object)[tam_a_idx]
                    horizon_sources[h_day] = np.where(pd.notna(s_a), s_a, horizon_sources[h_day])
    except Exception:
        pass

    return temp_mat, prec_mat, target_dates, horizon_sources


# ---------------------------------------------------------------------------
# Main Early Warning Pipeline (5,926 Tambons x 12 Horizons)
# ---------------------------------------------------------------------------


def run_early_warning_pipeline(
    start_date: Optional[date] = None,
    horizons: Optional[list[int]] = None,
    force_weather_offline: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate 5,926-Tambon multi-horizon early warning forecasts and provincial
    summaries, saving both Parquet tables under ``data/forecasts/``.
    """
    paths_cfg = load_paths()
    species_cfg = load_species_config()
    model_cfg = load_model_config()
    res = paths_cfg["resolved"]
    proj_root = Path(get_project_root())

    use_horizons = sorted(horizons or model_cfg.get("horizons_days") or HORIZONS)
    max_h = max(use_horizons)

    tambon_df = pd.read_parquet(res["tambon_static"])
    n = len(tambon_df)
    regions = tambon_df["region"].astype(str).to_numpy() if "region" in tambon_df.columns else None

    # Load weather cache (or fallback gracefully)
    anchor_weather_df: Optional[pd.DataFrame] = None
    w_pq: Path = res["weather_daily_anchors"]
    if w_pq.exists():
        anchor_weather_df = pd.read_parquet(w_pq)
    elif not force_weather_offline:
        try:
            from src.data.weather_engine import build_weather_cache

            anchor_weather_df = build_weather_cache(force=False, offline=True)
        except Exception:
            anchor_weather_df = None

    # Determine forecast issue date from latest forecast anchor date or today
    if start_date is None:
        if anchor_weather_df is not None and "horizon_day" in anchor_weather_df.columns:
            day0 = anchor_weather_df[anchor_weather_df["horizon_day"] == 0]
            if not day0.empty:
                start_date = pd.to_datetime(day0["date"].iloc[0]).date()
            else:
                start_date = date.today()
        else:
            start_date = date.today()

    # Load SDM artifact & baseline suitability
    sdm_art = load_snail_sdm()
    sdm_pq: Path = res["tambon_snail_sdm"]
    if sdm_pq.exists():
        sdm_base = pd.read_parquet(sdm_pq).set_index("tambon_id").reindex(tambon_df["tambon_id"])
        h_base = {
            f"H_{sp}": pd.to_numeric(sdm_base[f"H_{sp}"], errors="coerce").fillna(0.3).to_numpy(dtype=np.float64)
            for sp in SPECIES_KEYS
        }
    else:
        tavg_cols = [f"tavg_{m:02d}" for m in range(1, 13) if f"tavg_{m:02d}" in tambon_df.columns]
        prec_cols = [f"prec_{m:02d}" for m in range(1, 13) if f"prec_{m:02d}" in tambon_df.columns]
        t_ann = tambon_df[tavg_cols].mean(axis=1).to_numpy(dtype=float) if tavg_cols else np.full(n, 27.5)
        p_mo = tambon_df[prec_cols].mean(axis=1).to_numpy(dtype=float) if prec_cols else np.full(n, 110.0)
        h_base = predict_dynamic_suitability(tambon_df, t_ann, p_mo, sdm_artifact=sdm_art, species_cfg=species_cfg)

    # Initialize ODE at baseline seasonal equilibrium nudged by empirical OV prevalence
    ode = CoupledMultiHostODE(species_cfg=species_cfg)
    has_wc = all(f"tavg_{m:02d}" in tambon_df.columns for m in range(1, 13))
    if has_wc:
        t_12 = np.stack([tambon_df[f"tavg_{m:02d}"].to_numpy(dtype=np.float64) for m in range(1, 13)], axis=0)
        p_12 = np.stack([tambon_df[f"prec_{m:02d}"].to_numpy(dtype=np.float64) for m in range(1, 13)], axis=0)
    else:
        t_12 = np.full((12, n), 27.5, dtype=np.float64)
        p_12 = np.full((12, n), 110.0, dtype=np.float64)

    eq_base = ode.solve_equilibrium(t_12, p_12, h_base, mda_coverage=0.0, regions=regions)

    # Blend surveyed empirical prevalence softly into initial human state
    emp_prev = np.full(n, np.nan, dtype=np.float64)
    for pcol in ("ov_human_prev_mean", "ov_human_prev_2019"):
        if pcol in tambon_df.columns:
            vals = pd.to_numeric(tambon_df[pcol], errors="coerce").to_numpy(dtype=np.float64)
            # Convert percentage (0..100) to proportion (0..1) if needed
            if np.nanmax(vals) > 1.0:
                vals = vals / 100.0
            emp_prev = np.where(np.isfinite(emp_prev), emp_prev, vals)
    has_emp = np.isfinite(emp_prev) & (emp_prev >= 0.0)
    init_state = {
        "I_Bsg": eq_base["I_Bsg"],
        "I_Bf": eq_base["I_Bf"],
        "I_Bss": eq_base["I_Bss"],
        "I_fish": eq_base["I_fish"],
        "I_human": np.where(has_emp, 0.70 * eq_base["I_human"] + 0.30 * np.clip(emp_prev, 0.0, 0.8), eq_base["I_human"]),
    }

    # Build 180-day downscaled weather matrices & run daily coupled ODE
    temp_mat, prec_mat, target_dates, horizon_sources = _build_180d_weather_matrices(
        tambon_df=tambon_df,
        anchor_weather_df=anchor_weather_df,
        start_date=start_date,
        max_horizon=max_h,
    )
    traj = ode.simulate_daily_trajectory(
        init_state=init_state,
        temp_seq=temp_mat,
        prec_seq=prec_mat,
        H_dict=h_base,
        mda_coverage=0.0,
        regions=regions,
        prec_is_monthly=False,
    )

    ensemble_obj, conformal, feature_cols = _load_optional_ai_artifacts(proj_root)

    # Static metadata columns
    t_ids = tambon_df["tambon_id"].to_numpy()
    provs = tambon_df["province_en"].astype(str).to_numpy()
    dists = tambon_df["district_en"].astype(str).to_numpy() if "district_en" in tambon_df.columns else provs
    tams = tambon_df["tambon_en"].astype(str).to_numpy() if "tambon_en" in tambon_df.columns else t_ids.astype(str)
    regs = tambon_df["region"].astype(str).to_numpy() if "region" in tambon_df.columns else np.full(n, "Unknown")
    basins = tambon_df["river_basin"].astype(str).to_numpy() if "river_basin" in tambon_df.columns else np.full(n, "Unknown")
    lats = pd.to_numeric(tambon_df["lat"], errors="coerce").to_numpy(dtype=np.float32)
    lons = pd.to_numeric(tambon_df["lon"], errors="coerce").to_numpy(dtype=np.float32)

    chunks: list[pd.DataFrame] = []
    for h in use_horizons:
        idx = h - 1
        t_h = temp_mat[idx]
        p_day_h = prec_mat[idx]
        # 30-day rolling monthly rainfall equivalent for dynamic suitability
        lo_i = max(0, idx - 29)
        p_mo_h = np.mean(prec_mat[lo_i : idx + 1], axis=0) * 30.0

        h_dyn = predict_dynamic_suitability(
            tambon_df=tambon_df,
            tmean_c=t_h,
            prec_mm=p_mo_h,
            sdm_artifact=sdm_art,
            species_cfg=species_cfg,
        )

        # Multi-host risk scores in [0, 1]
        act_bsg = traj["active_Bsg"][idx]
        act_bf = traj["active_Bf"][idx]
        act_bss = traj["active_Bss"][idx]
        kt_bsg = traj["KT_Bsg"][idx]
        kt_bf = traj["KT_Bf"][idx]
        kt_bss = traj["KT_Bss"][idx]
        kt_eff = traj["KT_eff"][idx]

        # Normalized species risk combines habitat suitability, active fraction, and infected snail pool
        risk_bsg = np.clip(0.55 * traj["I_Bsg"][idx] * 4.0 + 0.45 * h_dyn["H_Bsg"] * act_bsg * np.clip(kt_bsg / 6.0, 0.0, 1.0), 0.0, 1.0)
        risk_bf = np.clip(0.55 * traj["I_Bf"][idx] * 4.0 + 0.45 * h_dyn["H_Bf"] * act_bf * np.clip(kt_bf / 6.0, 0.0, 1.0), 0.0, 1.0)
        risk_bss = np.clip(0.55 * traj["I_Bss"][idx] * 4.0 + 0.45 * h_dyn["H_Bss"] * act_bss * np.clip(kt_bss / 6.0, 0.0, 1.0), 0.0, 1.0)
        risk_fish = np.clip(traj["I_fish"][idx], 0.0, 1.0)
        risk_human = np.clip(traj["I_human"][idx], 0.0, 1.0)

        snail_max = np.maximum.reduce([risk_bsg, risk_bf, risk_bss])
        composite_ode = np.clip(
            0.55 * risk_human + 0.25 * risk_fish + 0.20 * snail_max,
            0.0,
            1.0,
        )
        composite_risk, _used_ai = _try_blend_ai_ensemble(
            ode_composite=composite_ode,
            horizon_day=h,
            tambon_df=tambon_df,
            tmean_c=t_h,
            prec_mm=p_day_h,
            h_dict=h_dyn,
            kt_eff=kt_eff,
            ensemble_obj=ensemble_obj,
            feature_cols=feature_cols,
        )

        # Empirical behavioral transmission gate (CASCAP / MoPH 2009-2019):
        # Southern Thailand lacks raw freshwater cyprinid fish culinary practices (~0.1% sporadic migrant cases).
        # Preserve pure ecological potential while gating active human-transmission risk in South.
        ecological_potential = composite_risk.copy()
        south_mask = np.asarray(regs, dtype=str) == "South"
        if south_mask.any():
            composite_risk = np.where(south_mask, np.clip(composite_risk * 0.04, 0.0, 0.05), composite_risk)
            risk_human = np.where(south_mask, np.clip(risk_human * 0.02, 0.0, 0.03), risk_human)
            risk_fish = np.where(south_mask, np.clip(risk_fish * 0.08, 0.0, 0.08), risk_fish)

        q90 = _get_conformal_q90(conformal, h)
        ci_lo = np.clip(composite_risk - np.where(south_mask, q90 * 0.15, q90), 0.0, 1.0)
        ci_hi = np.clip(composite_risk + np.where(south_mask, q90 * 0.15, q90), 0.0, 1.0)

        h_stack = np.column_stack([h_dyn["H_Bsg"], h_dyn["H_Bf"], h_dyn["H_Bss"]])
        dom_idx = np.argmax(h_stack, axis=1)
        dom_sp = np.array([SPECIES_KEYS[i] for i in dom_idx], dtype=object)

        # Habitat-weighted mean active snail fraction
        h_sum = np.maximum(h_dyn["H_Bsg"] + h_dyn["H_Bf"] + h_dyn["H_Bss"], 1e-6)
        act_mean = (
            h_dyn["H_Bsg"] * act_bsg + h_dyn["H_Bf"] * act_bf + h_dyn["H_Bss"] * act_bss
        ) / h_sum

        alerts = classify_alert_array(composite_risk)
        actions = [
            recommend_surveillance_action(str(al), str(sp), float(rf), int(h))
            for al, sp, rf in zip(alerts, dom_sp, risk_fish)
        ]

        chunks.append(
            pd.DataFrame(
                {
                    "tambon_id": t_ids,
                    "province_en": provs,
                    "district_en": dists,
                    "tambon_en": tams,
                    "region": regs,
                    "river_basin": basins,
                    "lat": lats,
                    "lon": lons,
                    "horizon_day": np.int16(h),
                    "target_date": pd.Timestamp(target_dates[idx]),
                    "weather_source": horizon_sources.get(h, np.full(n, "worldclim_climatology")),
                    "tmean_c": t_h.astype(np.float32),
                    "prec_mm": p_day_h.astype(np.float32),
                    "H_Bsg": h_dyn["H_Bsg"].astype(np.float32),
                    "H_Bf": h_dyn["H_Bf"].astype(np.float32),
                    "H_Bss": h_dyn["H_Bss"].astype(np.float32),
                    "active_snail_frac": act_mean.astype(np.float32),
                    "KT_Bsg": kt_bsg.astype(np.float32),
                    "KT_Bf": kt_bf.astype(np.float32),
                    "KT_Bss": kt_bss.astype(np.float32),
                    "KT_eff": kt_eff.astype(np.float32),
                    "risk_Bsg": risk_bsg.astype(np.float32),
                    "risk_Bf": risk_bf.astype(np.float32),
                    "risk_Bss": risk_bss.astype(np.float32),
                    "risk_fish": risk_fish.astype(np.float32),
                    "risk_human": risk_human.astype(np.float32),
                    "composite_risk": composite_risk.astype(np.float32),
                    "risk_ci90_lo": ci_lo.astype(np.float32),
                    "risk_ci90_hi": ci_hi.astype(np.float32),
                    "alert_level": alerts,
                    "dominant_species": dom_sp,
                    "surveillance_action": actions,
                }
            )
        )

    full_df = pd.concat(chunks, ignore_index=True)

    # Province-level summary per horizon (77 x 12 = 924 rows)
    prov_rows: list[dict[str, Any]] = []
    for (h, prov), grp in full_df.groupby(["horizon_day", "province_en"], sort=True):
        top_row = grp.loc[grp["composite_risk"].idxmax()]
        dom_mode = str(grp["dominant_species"].mode().iloc[0])
        n_crit = int((grp["alert_level"] == "Critical Alert").sum())
        n_warn = int((grp["alert_level"] == "Warning").sum())
        n_watch = int((grp["alert_level"] == "Watch").sum())
        mean_risk = float(grp["composite_risk"].mean())
        max_risk = float(grp["composite_risk"].max())
        prov_alert = classify_alert_level(max(mean_risk, 0.75 * max_risk))
        prov_rows.append(
            {
                "horizon_day": int(h),
                "target_date": grp["target_date"].iloc[0],
                "province_en": prov,
                "region": str(grp["region"].iloc[0]),
                "river_basin": str(grp["river_basin"].mode().iloc[0]),
                "n_tambons": int(len(grp)),
                "tmean_c": round(float(grp["tmean_c"].mean()), 2),
                "prec_mm": round(float(grp["prec_mm"].mean()), 2),
                "KT_eff": round(float(grp["KT_eff"].mean()), 4),
                "risk_human": round(float(grp["risk_human"].mean()), 4),
                "risk_fish": round(float(grp["risk_fish"].mean()), 4),
                "composite_risk_mean": round(mean_risk, 4),
                "composite_risk_max": round(max_risk, 4),
                "risk_ci90_lo": round(float(grp["risk_ci90_lo"].mean()), 4),
                "risk_ci90_hi": round(float(grp["risk_ci90_hi"].mean()), 4),
                "n_critical_tambons": n_crit,
                "n_warning_tambons": n_warn,
                "n_watch_tambons": n_watch,
                "alert_level": prov_alert,
                "dominant_species": dom_mode,
                "top_hotspot_tambon": str(top_row["tambon_en"]),
                "top_hotspot_district": str(top_row["district_en"]),
                "surveillance_action": recommend_surveillance_action(
                    prov_alert, dom_mode, float(grp["risk_fish"].mean()), int(h)
                ),
            }
        )
    prov_df = pd.DataFrame(prov_rows).sort_values(["horizon_day", "composite_risk_mean"], ascending=[True, False]).reset_index(drop=True)

    out_dir: Path = res["data_forecasts"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tambon = out_dir / "early_warning_tambon_all_horizons.parquet"
    out_prov = out_dir / "early_warning_province_summary.parquet"
    full_df.to_parquet(out_tambon, index=False)
    prov_df.to_parquet(out_prov, index=False)

    _EW_CACHE["tambon_all"] = full_df
    _EW_CACHE["province_all"] = prov_df
    return full_df, prov_df


# ---------------------------------------------------------------------------
# Fast API / Dashboard Query Helper
# ---------------------------------------------------------------------------


def get_early_warning(
    horizon_day: int = 7,
    province: Optional[str] = None,
    region: Optional[str] = None,
    top_n: int = 50,
) -> dict[str, Any]:
    """
    Fast query helper for FastAPI & Streamlit returning filtered Tambon alerts
    and summary KPIs for a requested horizon (1..180 days).
    """
    if "tambon_all" not in _EW_CACHE:
        paths_cfg = load_paths()
        pq_path = paths_cfg["resolved"]["data_forecasts"] / "early_warning_tambon_all_horizons.parquet"
        if pq_path.exists():
            _EW_CACHE["tambon_all"] = pd.read_parquet(pq_path)
        else:
            full_df, _ = run_early_warning_pipeline()
            _EW_CACHE["tambon_all"] = full_df

    df: pd.DataFrame = _EW_CACHE["tambon_all"]
    avail_h = sorted(int(x) for x in df["horizon_day"].unique())
    snapped_h = min(avail_h, key=lambda x: abs(x - int(horizon_day)))

    sub = df[df["horizon_day"] == snapped_h]
    if region:
        sub = sub[sub["region"].str.lower() == str(region).strip().lower()]
    if province:
        sub = sub[sub["province_en"].str.lower() == str(province).strip().lower()]

    sub_sorted = sub.sort_values("composite_risk", ascending=False)
    alert_counts = sub_sorted["alert_level"].value_counts().to_dict()

    top_df = sub_sorted.head(max(int(top_n), 1)) if top_n else sub_sorted
    return {
        "requested_horizon_day": int(horizon_day),
        "horizon_day": int(snapped_h),
        "target_date": str(sub_sorted["target_date"].iloc[0].date()) if not sub_sorted.empty else None,
        "n_tambons_matched": int(len(sub_sorted)),
        "mean_composite_risk": round(float(sub_sorted["composite_risk"].mean()), 4) if not sub_sorted.empty else 0.0,
        "max_composite_risk": round(float(sub_sorted["composite_risk"].max()), 4) if not sub_sorted.empty else 0.0,
        "alert_counts": {
            lvl: int(alert_counts.get(lvl, 0))
            for lvl in ("Critical Alert", "Warning", "Watch", "Low")
        },
        "top_tambons": top_df.to_dict(orient="records"),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("=" * 70)
    print("  OV-GeoAI-v3: Multi-Horizon Early Warning Engine (5,926 Tambons x 12 Horizons)")
    print("=" * 70)
    full_df, prov_df = run_early_warning_pipeline()
    h7 = full_df[full_df["horizon_day"] == 7]
    print(f"  Generated Tambon forecast table  : {len(full_df):,} rows ({len(h7):,} Tambons x {full_df['horizon_day'].nunique()} horizons)")
    print(f"  Generated Province summary table : {len(prov_df):,} rows")
    print(f"  7-day Alert distribution         : {h7['alert_level'].value_counts().to_dict()}")
    print(f"  7-day Mean/Max composite risk    : {h7['composite_risk'].mean():.4f} / {h7['composite_risk'].max():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
