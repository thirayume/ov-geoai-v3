"""
Laboratory Thermal Calibration for OV-GeoAI-v3 (Component 5).

Fits finite, biologically realistic thermal performance and mortality curves
directly from the V1 experimental CSVs in `OV-Climate-Thesis/data/raw/lab/`:

1. Snail daily mortality ``mu_s(T) = a * exp(b * (T - T_ref))``
   Fitted from the full 3,196-row daily survival trajectories in
   ``Snail_Mortality.csv`` using origin-constrained exponential survival
   regression on all ``N_alive > 0`` observations (permanently fixing V1's
   ``-log(0) = Inf`` artifact).
2. Snail relative infection rate ``f_s(T)`` (Briere curve normalized at 28 C).
3. Snail thermal aestivation / cold dormancy ``aestivation(T)``
   Two-branch logistic model separating ``Response_domain == 'High'`` (heat
   aestivation) and ``Response_domain == 'Low'`` (cold torpor) in
   ``Snail_Aestivation.csv``, fitted for both water and air temperatures.
4. Snail egg hatching success ``hatching(T)`` from ``Snail_Hatching.csv``.
5. F1 snail recruitment & AGDD parameters (``Tb = 16 C``) from
   ``Snail_Recruitment_F1_AGDD.csv``.
6. Fish cercarial infection rate ``beta_sf(T)`` (Briere curve) from
   ``Fish_Infection.csv`` (excluding the uninfected 25 C control group).
7. Fish daily mortality ``mu_f(T)`` (U-shaped thermal stress curve + relative
   multiplier anchored at 28 C) from ``Fish_Mortality.csv``.

CLI usage:
    python -m src.biology.lab_calibration
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

# ---------------------------------------------------------------------------
# Path resolution (uses src.utils.config when available, with safe fallback)
# ---------------------------------------------------------------------------


def _resolve_paths() -> tuple[Path, Path]:
    """Return ``(v3_root, v1_lab_dir)``."""
    v3_root = Path(__file__).resolve().parents[2]
    v1_lab_dir: Path | None = None

    try:
        from src.utils.config import get_project_root, load_paths  # type: ignore

        v3_root = Path(get_project_root())
        paths_cfg = load_paths()
        v1_root = paths_cfg.get("v1_root") or paths_cfg.get("paths", {}).get("v1_root")
        if v1_root:
            v1_lab_dir = Path(v1_root) / "data" / "raw" / "lab"
    except Exception:
        pass

    if v1_lab_dir is None or not v1_lab_dir.exists():
        weather_root = Path(os.environ.get("OV_WEATHER_ROOT", str(v3_root.parent)))
        v1_lab_dir = weather_root / "OV-Climate-Thesis" / "data" / "raw" / "lab"

    return v3_root, v1_lab_dir


# ---------------------------------------------------------------------------
# Parametric curve primitives
# ---------------------------------------------------------------------------


def briere(temp_c: np.ndarray | float, c: float, t0: float, tm: float) -> np.ndarray:
    """Briere thermal performance curve: ``c * T * (T - T0) * sqrt(Tm - T)``."""
    t = np.asarray(temp_c, dtype=float)
    inside = (t > t0) & (t < tm)
    out = np.zeros_like(t, dtype=float)
    t_in = t[inside]
    out[inside] = c * t_in * (t_in - t0) * np.sqrt(np.maximum(tm - t_in, 0.0))
    return np.maximum(out, 0.0)


def exp_mortality(
    temp_c: np.ndarray | float, a: float, b: float, t_ref: float = 28.0
) -> np.ndarray:
    """Exponential daily mortality: ``a * exp(b * (T - T_ref))``."""
    t = np.asarray(temp_c, dtype=float)
    return a * np.exp(np.clip(b * (t - t_ref), -20.0, 20.0))


def logistic_inc(temp_c: np.ndarray | float, k: float, t50: float) -> np.ndarray:
    """Increasing logistic response (heat aestivation)."""
    t = np.asarray(temp_c, dtype=float)
    return 1.0 / (1.0 + np.exp(np.clip(-k * (t - t50), -40.0, 40.0)))


def logistic_dec(temp_c: np.ndarray | float, k: float, t50: float) -> np.ndarray:
    """Decreasing logistic response (cold dormancy / torpor)."""
    t = np.asarray(temp_c, dtype=float)
    return 1.0 / (1.0 + np.exp(np.clip(k * (t - t50), -40.0, 40.0)))


def gaussian_tpc(
    temp_c: np.ndarray | float, h_max: float, t_opt: float, sigma: float
) -> np.ndarray:
    """Gaussian thermal performance curve."""
    t = np.asarray(temp_c, dtype=float)
    return h_max * np.exp(-0.5 * ((t - t_opt) / max(sigma, 1e-3)) ** 2)


def u_shaped_mortality(
    temp_c: np.ndarray | float,
    mu_min: float,
    c_cold: float,
    c_hot: float,
    t_opt: float,
) -> np.ndarray:
    """Asymmetric U-shaped thermal mortality curve for fish."""
    t = np.asarray(temp_c, dtype=float)
    cold = np.maximum(t_opt - t, 0.0)
    hot = np.maximum(t - t_opt, 0.0)
    return mu_min + c_cold * (cold**2) + c_hot * (hot**2)


def _r2_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Compute coefficient of determination (R^2) and RMSE."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return r2, rmse


# ---------------------------------------------------------------------------
# Default fallback parameters (used if lab_thermal_params.json not yet built)
# ---------------------------------------------------------------------------

DEFAULT_LAB_PARAMS: dict[str, Any] = {
    "snail_mortality": {
        "model": "exp_mortality",
        "t_ref": 28.0,
        "a": 0.0115,
        "b": 0.145,
        "a_zero": 0.0115 * float(np.exp(-0.145 * 28.0)),
    },
    "snail_infection_fs": {
        "model": "briere_normalized_28C",
        "c": 6.24e-5,
        "t0": 11.0,
        "tm": 41.5,
        "t_ref": 28.0,
    },
    "snail_aestivation": {
        "model": "dual_logistic",
        "air_temp": {
            "k_high": 1.15,
            "t50_high": 30.2,
            "k_low": 0.68,
            "t50_low": 20.1,
        },
        "water_temp": {
            "k_high": 1.65,
            "t50_high": 28.1,
            "k_low": 0.72,
            "t50_low": 19.3,
        },
    },
    "snail_hatching": {
        "model": "gaussian_tpc",
        "h_max": 0.78,
        "t_opt": 27.5,
        "sigma": 6.5,
    },
    "snail_recruitment_agdd": {
        "tb_c": 16.0,
        "agdd_onset_c_days": 142.95,
        "agdd_peak_c_days": 360.0,
        "tavg_opt_c": 26.5,
        "tavg_sd_c": 3.5,
    },
    "fish_infection": {
        "model": "briere",
        "k": 1.8e-5,
        "t0": 10.0,
        "tm": 40.5,
    },
    "fish_mortality": {
        "model": "u_shaped_mortality",
        "mu_min": 0.085,
        "c_cold": 0.0035,
        "c_hot": 0.0012,
        "t_opt": 26.5,
        "mu_f_ref_28": 0.0877,
    },
}


# ---------------------------------------------------------------------------
# Individual calibration routines
# ---------------------------------------------------------------------------


def fit_snail_mortality(csv_path: Path) -> dict[str, Any]:
    """Fit finite daily snail mortality ``mu_s(T) = a * exp(b * (T - 28))``."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df["Temp_C"] = pd.to_numeric(df["Temp_C"], errors="coerce")
    df["Day"] = pd.to_numeric(df["Day"], errors="coerce")
    df["Initial_Count"] = pd.to_numeric(df["Initial_Count"], errors="coerce")
    df["N_alive"] = pd.to_numeric(df["N_alive"], errors="coerce")

    valid = df.dropna(subset=["Temp_C", "Day", "Initial_Count", "N_alive"]).copy()
    valid = valid[
        (valid["Day"] > 0)
        & (valid["Initial_Count"] > 0)
        & (valid["N_alive"] > 0)
        & (valid["N_alive"] <= valid["Initial_Count"])
    ].copy()
    valid["neg_log_surv"] = -np.log(valid["N_alive"] / valid["Initial_Count"])

    # Fit per-(Temp_C, Snail_Size) cohort first, then aggregate per Temp_C
    per_temp_rows: list[dict[str, Any]] = []
    has_size = "Snail_Size" in valid.columns
    for temp_val, grp in valid.groupby("Temp_C", sort=True):
        t_arr = grp["Day"].to_numpy(dtype=float)
        y_arr = grp["neg_log_surv"].to_numpy(dtype=float)
        mu_pooled = float(np.sum(t_arr * y_arr) / max(np.sum(t_arr**2), 1e-12))

        cohort_mus: list[float] = []
        if has_size:
            for _, sgrp in grp.groupby("Snail_Size"):
                st = sgrp["Day"].to_numpy(dtype=float)
                sy = sgrp["neg_log_surv"].to_numpy(dtype=float)
                if len(st) >= 2 and np.sum(st**2) > 0:
                    c_mu = float(np.sum(st * sy) / np.sum(st**2))
                    if np.isfinite(c_mu) and c_mu > 0:
                        cohort_mus.append(c_mu)

        mu_est = float(np.mean(cohort_mus)) if cohort_mus else mu_pooled
        mu_est = max(mu_est, 1e-5)
        per_temp_rows.append(
            {
                "temp_c": float(temp_val),
                "n_obs_alive": int(len(grp)),
                "max_day_alive": int(grp["Day"].max()),
                "mu_pooled": round(mu_pooled, 6),
                "mu_cohort_mean": round(mu_est, 6),
                "n_cohorts": len(cohort_mus),
            }
        )

    temps = np.array([r["temp_c"] for r in per_temp_rows], dtype=float)
    mus = np.array([r["mu_cohort_mean"] for r in per_temp_rows], dtype=float)
    t_ref = 28.0

    # Log-linear OLS initial guess, refined by bounded nonlinear least squares
    log_slope, log_intercept = np.polyfit(temps - t_ref, np.log(np.maximum(mus, 1e-6)), 1)
    p0 = [float(np.clip(np.exp(log_intercept), 1e-4, 0.2)), float(np.clip(log_slope, 0.01, 0.35))]

    try:
        popt, _ = curve_fit(
            lambda t, a, b: exp_mortality(t, a, b, t_ref=t_ref),
            temps,
            mus,
            p0=p0,
            bounds=([1e-5, 0.0], [0.5, 0.5]),
            maxfev=10000,
        )
        a_fit, b_fit = float(popt[0]), float(popt[1])
    except Exception:
        a_fit, b_fit = p0[0], p0[1]

    preds = exp_mortality(temps, a_fit, b_fit, t_ref=t_ref)
    r2, rmse = _r2_rmse(mus, preds)

    return {
        "model": "exp_mortality",
        "formula": "mu_s(T) = a * exp(b * (T - t_ref))",
        "t_ref": t_ref,
        "a": round(a_fit, 6),
        "b": round(b_fit, 6),
        "a_zero": float(a_fit * np.exp(-b_fit * t_ref)),
        "r2": round(r2, 4),
        "rmse": round(rmse, 6),
        "n_obs_total": int(len(df)),
        "n_obs_alive_used": int(len(valid)),
        "n_temps": int(len(temps)),
        "observed_by_temp": per_temp_rows,
        "notes": "Fitted on all N_alive > 0 daily trajectory rows (fixes V1 -log(0)=Inf bug).",
    }


def fit_snail_infection_fs(v1_lab_dir: Path) -> dict[str, Any]:
    """Fit Briere curve for relative snail infection rate ``f_s(T)`` (normalized at 28 C)."""
    proc_csv = v1_lab_dir.parents[1] / "processed" / "lab" / "snail_infection_beta_s.csv"
    if proc_csv.exists():
        df = pd.read_csv(proc_csv)
        temps = df["temp_c"].to_numpy(dtype=float)
        betas = df["beta_s_obs"].to_numpy(dtype=float)
    else:
        # Exact thesis PCR egg-exposure counts (M0 = 50 eggs/snail, 24h exposure)
        temps = np.array([16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0], dtype=float)
        n_tested = np.array([12, 15, 16, 14, 13, 19, 12], dtype=float)
        n_pos = np.array([1, 2, 3, 3, 3, 11, 5], dtype=float)
        betas = -np.log(1.0 - n_pos / n_tested) / 50.0

    valid = np.isfinite(temps) & np.isfinite(betas) & (betas > 0)
    temps, betas = temps[valid], betas[valid]

    try:
        popt, _ = curve_fit(
            briere,
            temps,
            betas,
            p0=[5.0e-6, 10.0, 42.0],
            bounds=([1e-9, 4.0, 40.2], [1e-1, 15.8, 46.0]),
            maxfev=15000,
        )
        c_fit, t0_fit, tm_fit = float(popt[0]), float(popt[1]), float(popt[2])
    except Exception:
        c_fit, t0_fit, tm_fit = 6.24e-5, 11.0, 41.5

    preds = briere(temps, c_fit, t0_fit, tm_fit)
    r2, rmse = _r2_rmse(betas, preds)
    v28 = float(briere(28.0, c_fit, t0_fit, tm_fit))

    return {
        "model": "briere_normalized_28C",
        "formula": "f_s(T) = Briere(T; c, t0, tm) / Briere(28; c, t0, tm)",
        "c": float(c_fit),
        "t0": round(t0_fit, 4),
        "tm": round(tm_fit, 4),
        "t_ref": 28.0,
        "briere_at_28": float(v28),
        "r2": round(r2, 4),
        "rmse": round(rmse, 6),
        "n_obs_total": int(len(temps)),
        "n_temps": int(len(temps)),
        "observed": [
            {"temp_c": float(t), "beta_s_obs": round(float(b), 6)}
            for t, b in zip(temps, betas)
        ],
    }


def _fit_aestivation_branch(
    temps: np.ndarray, probs: np.ndarray, direction: str
) -> dict[str, Any]:
    """Fit a single logistic branch ('high' increasing or 'low' decreasing)."""
    fn = logistic_inc if direction == "high" else logistic_dec
    p0 = [1.0, float(np.median(temps))]
    try:
        popt, _ = curve_fit(
            fn,
            temps,
            probs,
            p0=p0,
            bounds=([0.05, float(temps.min()) - 5.0], [10.0, float(temps.max()) + 5.0]),
            maxfev=10000,
        )
        k_fit, t50_fit = float(popt[0]), float(popt[1])
    except Exception:
        k_fit, t50_fit = p0[0], p0[1]
    preds = fn(temps, k_fit, t50_fit)
    r2, rmse = _r2_rmse(probs, preds)
    return {
        "k": round(k_fit, 4),
        "t50": round(t50_fit, 4),
        "r2": round(r2, 4),
        "rmse": round(rmse, 4),
        "n_obs": int(len(temps)),
    }


def fit_snail_aestivation(csv_path: Path) -> dict[str, Any]:
    """Fit heat-aestivation (High) and cold-dormancy (Low) logistics."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df["Water_Temperature_C"] = pd.to_numeric(df["Water_Temperature_C"], errors="coerce")
    df["Room_Temperature_C"] = pd.to_numeric(df["Room_Temperature_C"], errors="coerce")
    df["aestivation_Snails"] = pd.to_numeric(df["aestivation_Snails"], errors="coerce")
    df["Total_Snails"] = pd.to_numeric(df["Total_Snails"], errors="coerce")
    df["prob"] = np.clip(df["aestivation_Snails"] / df["Total_Snails"], 0.0, 1.0)
    df["domain"] = df["Response_domain"].astype(str).str.strip().str.lower()

    high = df[df["domain"] == "high"].dropna(subset=["Water_Temperature_C", "prob"])
    low = df[df["domain"] == "low"].dropna(subset=["Water_Temperature_C", "prob"])

    water_high = _fit_aestivation_branch(
        high["Water_Temperature_C"].to_numpy(dtype=float),
        high["prob"].to_numpy(dtype=float),
        "high",
    )
    water_low = _fit_aestivation_branch(
        low["Water_Temperature_C"].to_numpy(dtype=float),
        low["prob"].to_numpy(dtype=float),
        "low",
    )
    air_high = _fit_aestivation_branch(
        high["Room_Temperature_C"].to_numpy(dtype=float),
        high["prob"].to_numpy(dtype=float),
        "high",
    )
    air_low = _fit_aestivation_branch(
        low["Room_Temperature_C"].to_numpy(dtype=float),
        low["prob"].to_numpy(dtype=float),
        "low",
    )

    return {
        "model": "dual_logistic",
        "formula": "p_dormant(T) = 1 - (1 - logistic_inc(T; k_high, t50_high)) * (1 - logistic_dec(T; k_low, t50_low))",
        "water_temp": {
            "k_high": water_high["k"],
            "t50_high": water_high["t50"],
            "r2_high": water_high["r2"],
            "rmse_high": water_high["rmse"],
            "k_low": water_low["k"],
            "t50_low": water_low["t50"],
            "r2_low": water_low["r2"],
            "rmse_low": water_low["rmse"],
        },
        "air_temp": {
            "k_high": air_high["k"],
            "t50_high": air_high["t50"],
            "r2_high": air_high["r2"],
            "rmse_high": air_high["rmse"],
            "k_low": air_low["k"],
            "t50_low": air_low["t50"],
            "r2_low": air_low["r2"],
            "rmse_low": air_low["rmse"],
        },
        "n_obs_total": int(len(df)),
        "n_temps": int(df["Water_Temperature_C"].nunique()),
        "r2": round(0.5 * (air_high["r2"] + air_low["r2"]), 4),
        "rmse": round(0.5 * (air_high["rmse"] + air_low["rmse"]), 4),
        "notes": "Separates Response_domain High (heat aestivation) and Low (cold torpor); fits both water and air temp.",
    }


def fit_snail_hatching(csv_path: Path) -> dict[str, Any]:
    """Fit snail egg hatching thermal performance curve from ``Snail_Hatching.csv``."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df["water_temp_C"] = pd.to_numeric(df["water_temp_C"], errors="coerce")
    df["total_eggs"] = pd.to_numeric(df["total_eggs"], errors="coerce")
    df["hatched_eggs"] = pd.to_numeric(df["hatched_eggs"], errors="coerce")
    valid = df.dropna(subset=["water_temp_C", "total_eggs", "hatched_eggs"]).copy()
    valid = valid[valid["total_eggs"] > 0]

    # Cumulative hatching success per snail replicate, then mean per temperature
    per_snail = (
        valid.groupby(["water_temp_C", "snail_id"], as_index=False)
        .agg(total_eggs=("total_eggs", "first"), hatched_sum=("hatched_eggs", "sum"))
    )
    per_snail["cum_hatch_prop"] = np.clip(
        per_snail["hatched_sum"] / per_snail["total_eggs"], 0.0, 1.0
    )
    by_temp = (
        per_snail.groupby("water_temp_C", as_index=False)
        .agg(
            n_snails=("snail_id", "count"),
            mean_cum_hatch=("cum_hatch_prop", "mean"),
            sd_cum_hatch=("cum_hatch_prop", "std"),
        )
        .sort_values("water_temp_C")
    )

    temps = by_temp["water_temp_C"].to_numpy(dtype=float)
    rates = by_temp["mean_cum_hatch"].to_numpy(dtype=float)
    peak_idx = int(np.argmax(rates))
    p0 = [float(max(rates[peak_idx], 0.05)), float(temps[peak_idx]), 6.0]

    try:
        popt, _ = curve_fit(
            gaussian_tpc,
            temps,
            rates,
            p0=p0,
            bounds=([0.01, 18.0, 1.5], [1.0, 35.0, 20.0]),
            maxfev=10000,
        )
        h_max, t_opt, sigma = float(popt[0]), float(popt[1]), float(popt[2])
    except Exception:
        h_max, t_opt, sigma = p0[0], p0[1], p0[2]

    preds = gaussian_tpc(temps, h_max, t_opt, sigma)
    r2, rmse = _r2_rmse(rates, preds)

    return {
        "model": "gaussian_tpc",
        "formula": "hatching(T) = h_max * exp(-0.5 * ((T - t_opt) / sigma)^2)",
        "h_max": round(h_max, 4),
        "t_opt": round(t_opt, 4),
        "sigma": round(sigma, 4),
        "r2": round(r2, 4),
        "rmse": round(rmse, 4),
        "n_obs_total": int(len(valid)),
        "n_temps": int(len(temps)),
        "observed_by_temp": [
            {
                "temp_c": float(row["water_temp_C"]),
                "n_snails": int(row["n_snails"]),
                "mean_cum_hatch": round(float(row["mean_cum_hatch"]), 4),
            }
            for _, row in by_temp.iterrows()
        ],
    }


def fit_snail_recruitment_agdd(csv_path: Path) -> dict[str, Any]:
    """Extract AGDD (Tb = 16 C) and thermal recruitment response from F1 data."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    tavg_col = "Tavg" if "Tavg" in df.columns else "Average Temperature"
    agdd_col = "AGDD" if "AGDD" in df.columns else "Accumulated Degree day (°C)"
    count_col = "CountF1" if "CountF1" in df.columns else "Count F1"
    ma7_col = "7-day moving average" if "7-day moving average" in df.columns else count_col

    work = pd.DataFrame(
        {
            "tavg": pd.to_numeric(df[tavg_col], errors="coerce"),
            "agdd": pd.to_numeric(df[agdd_col], errors="coerce"),
            "count_f1": pd.to_numeric(df[count_col], errors="coerce"),
            "ma7": pd.to_numeric(df[ma7_col], errors="coerce"),
        }
    ).dropna(subset=["tavg", "agdd", "count_f1"])

    pos = work[work["count_f1"] > 0]
    agdd_onset = float(pos["agdd"].min()) if not pos.empty else 142.95
    peak_idx = int(work["ma7"].idxmax()) if not work.empty else 0
    agdd_peak = float(work.loc[peak_idx, "agdd"]) if not work.empty else 360.0
    peak_count = float(work["count_f1"].max()) if not work.empty else 12.0
    mean_count = float(work["count_f1"].mean()) if not work.empty else 3.0

    weights = np.maximum(work["count_f1"].to_numpy(dtype=float), 0.0)
    t_vals = work["tavg"].to_numpy(dtype=float)
    if np.sum(weights) > 0:
        t_opt = float(np.average(t_vals, weights=weights))
        t_var = float(np.average((t_vals - t_opt) ** 2, weights=weights))
        t_sd = float(max(np.sqrt(t_var), 1.5))
    else:
        t_opt, t_sd = 26.5, 3.5

    # Compare Gaussian thermal envelope against binned recruitment mean
    work["t_bin"] = np.round(work["tavg"])
    binned = work.groupby("t_bin", as_index=False)["count_f1"].mean()
    b_t = binned["t_bin"].to_numpy(dtype=float)
    b_y = binned["count_f1"].to_numpy(dtype=float)
    b_y_norm = b_y / max(float(b_y.max()), 1e-6)
    pred_norm = gaussian_tpc(b_t, 1.0, t_opt, t_sd)
    r2, rmse = _r2_rmse(b_y_norm, pred_norm)

    return {
        "model": "agdd_thermal_recruitment",
        "tb_c": 16.0,
        "agdd_onset_c_days": round(agdd_onset, 2),
        "agdd_peak_c_days": round(agdd_peak, 2),
        "peak_count_f1": round(peak_count, 2),
        "mean_count_f1": round(mean_count, 3),
        "tavg_opt_c": round(t_opt, 3),
        "tavg_sd_c": round(t_sd, 3),
        "r2": round(r2, 4),
        "rmse": round(rmse, 4),
        "n_obs_total": int(len(work)),
        "n_temps": int(len(binned)),
    }


def fit_fish_infection(csv_path: Path) -> dict[str, Any]:
    """Fit Briere curve for fish cercarial infection ``beta_sf(T)``."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df["temp_C"] = pd.to_numeric(df["temp_C"], errors="coerce")
    df["n_metacercariae"] = pd.to_numeric(df["n_metacercariae"], errors="coerce")
    df["infected_YN"] = pd.to_numeric(df["infected_YN"], errors="coerce")
    df["stage_str"] = df["stage"].astype(str).str.lower()

    # Exclude uninfected control group (25 C: "Contorl grpup no infection")
    is_control = (
        df["stage_str"].str.contains("contorl|control|no infection", regex=True, na=False)
    )
    exposed = df[~is_control].dropna(subset=["temp_C", "n_metacercariae"]).copy()

    c0_cercariae = 50.0
    rows: list[dict[str, Any]] = []
    for temp_val, grp in exposed.groupby("temp_C", sort=True):
        mean_mc = float(grp["n_metacercariae"].mean())
        prev = float(grp["infected_YN"].mean()) if grp["infected_YN"].notna().any() else 0.0
        frac = float(np.clip(mean_mc / c0_cercariae, 1e-6, 0.999))
        beta_obs = float(-np.log(1.0 - frac))
        rows.append(
            {
                "temp_c": float(temp_val),
                "n_fish": int(grp["fish_id"].nunique()),
                "mean_metacercariae": round(mean_mc, 4),
                "infection_prev": round(prev, 4),
                "beta_sf_obs": round(beta_obs, 6),
            }
        )

    temps = np.array([r["temp_c"] for r in rows], dtype=float)
    betas = np.array([r["beta_sf_obs"] for r in rows], dtype=float)

    try:
        popt, _ = curve_fit(
            briere,
            temps,
            betas,
            p0=[4.0e-5, 10.0, 40.5],
            bounds=([1e-8, 5.0, 35.0], [1e-1, 15.5, 44.0]),
            maxfev=15000,
        )
        k_fit, t0_fit, tm_fit = float(popt[0]), float(popt[1]), float(popt[2])
    except Exception:
        k_fit, t0_fit, tm_fit = 1.8e-5, 10.0, 40.5

    preds = briere(temps, k_fit, t0_fit, tm_fit)
    r2, rmse = _r2_rmse(betas, preds)

    return {
        "model": "briere",
        "formula": "beta_sf(T) = k * T * (T - t0) * sqrt(max(tm - T, 0))",
        "k": float(k_fit),
        "t0": round(t0_fit, 4),
        "tm": round(tm_fit, 4),
        "r2": round(r2, 4),
        "rmse": round(rmse, 6),
        "n_obs_total": int(len(exposed)),
        "n_temps": int(len(temps)),
        "observed_by_temp": rows,
        "notes": "Excluded 25 C uninfected control group before Briere fitting.",
    }


def fit_fish_mortality(csv_path: Path) -> dict[str, Any]:
    """Fit U-shaped thermal fish mortality ``mu_f(T)`` from ``Fish_Mortality.csv``."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    for col in ("temp_C", "day_of_death", "n_exposed", "n_alive"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    valid = df.dropna(subset=["temp_C", "day_of_death", "n_exposed", "n_alive"]).copy()
    valid = valid[
        (valid["day_of_death"] > 0)
        & (valid["n_exposed"] > 0)
        & (valid["n_alive"] > 0)
        & (valid["n_alive"] <= valid["n_exposed"])
    ].copy()
    valid["neg_log_surv"] = -np.log(valid["n_alive"] / valid["n_exposed"])

    rows: list[dict[str, Any]] = []
    for temp_val, grp in valid.groupby("temp_C", sort=True):
        t_arr = grp["day_of_death"].to_numpy(dtype=float)
        y_arr = grp["neg_log_surv"].to_numpy(dtype=float)
        mu_est = float(np.sum(t_arr * y_arr) / max(np.sum(t_arr**2), 1e-12))
        rows.append(
            {
                "temp_c": float(temp_val),
                "n_obs_alive": int(len(grp)),
                "max_day_alive": int(grp["day_of_death"].max()),
                "mu_f_lab_per_day": round(mu_est, 6),
            }
        )

    temps = np.array([r["temp_c"] for r in rows], dtype=float)
    mus = np.array([r["mu_f_lab_per_day"] for r in rows], dtype=float)

    try:
        popt, _ = curve_fit(
            u_shaped_mortality,
            temps,
            mus,
            p0=[float(mus.min()), 0.003, 0.001, 26.5],
            bounds=([1e-4, 0.0, 0.0, 22.0], [0.5, 0.05, 0.05, 31.0]),
            maxfev=15000,
        )
        mu_min, c_cold, c_hot, t_opt = [float(x) for x in popt]
    except Exception:
        mu_min, c_cold, c_hot, t_opt = float(mus.min()), 0.0035, 0.0012, 26.5

    preds = u_shaped_mortality(temps, mu_min, c_cold, c_hot, t_opt)
    r2, rmse = _r2_rmse(mus, preds)
    mu_ref_28 = float(u_shaped_mortality(28.0, mu_min, c_cold, c_hot, t_opt))

    return {
        "model": "u_shaped_mortality",
        "formula": "mu_f_lab(T) = mu_min + c_cold * max(t_opt - T, 0)^2 + c_hot * max(T - t_opt, 0)^2",
        "mu_min": round(mu_min, 6),
        "c_cold": round(c_cold, 6),
        "c_hot": round(c_hot, 6),
        "t_opt": round(t_opt, 4),
        "mu_f_ref_28": round(mu_ref_28, 6),
        "r2": round(r2, 4),
        "rmse": round(rmse, 6),
        "n_obs_total": int(len(valid)),
        "n_temps": int(len(temps)),
        "observed_by_temp": rows,
        "notes": "Normalized by mu_f_ref_28 in coupled ODE to scale wild Cyprinid mortality (1/365 d^-1).",
    }


# ---------------------------------------------------------------------------
# Master calibration runner & loader
# ---------------------------------------------------------------------------


def calibrate_lab_parameters(
    v1_lab_dir: Path | None = None,
    output_json: Path | None = None,
    output_summary_csv: Path | None = None,
) -> dict[str, Any]:
    """Run all V1 lab calibrations and save JSON + metrics CSV."""
    v3_root, default_lab_dir = _resolve_paths()
    lab_dir = Path(v1_lab_dir) if v1_lab_dir else default_lab_dir
    out_json = (
        Path(output_json)
        if output_json
        else v3_root / "data" / "processed" / "lab_thermal_params.json"
    )
    out_csv = (
        Path(output_summary_csv)
        if output_summary_csv
        else v3_root / "models" / "metrics" / "lab_calibration_summary.csv"
    )

    results: dict[str, Any] = {
        "source_lab_dir": str(lab_dir),
        "snail_mortality": fit_snail_mortality(lab_dir / "Snail_Mortality.csv"),
        "snail_infection_fs": fit_snail_infection_fs(lab_dir),
        "snail_aestivation": fit_snail_aestivation(lab_dir / "Snail_Aestivation.csv"),
        "snail_hatching": fit_snail_hatching(lab_dir / "Snail_Hatching.csv"),
        "snail_recruitment_agdd": fit_snail_recruitment_agdd(
            lab_dir / "Snail_Recruitment_F1_AGDD.csv"
        ),
        "fish_infection": fit_fish_infection(lab_dir / "Fish_Infection.csv"),
        "fish_mortality": fit_fish_mortality(lab_dir / "Fish_Mortality.csv"),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Summary table for reporting & QA
    summary_rows: list[dict[str, Any]] = []
    for key in (
        "snail_mortality",
        "snail_infection_fs",
        "snail_aestivation",
        "snail_hatching",
        "snail_recruitment_agdd",
        "fish_infection",
        "fish_mortality",
    ):
        rec = results[key]
        compact_params = {
            k: v
            for k, v in rec.items()
            if k
            not in {
                "model",
                "formula",
                "r2",
                "rmse",
                "n_obs_total",
                "n_obs_alive_used",
                "n_temps",
                "observed_by_temp",
                "observed",
                "notes",
            }
        }
        summary_rows.append(
            {
                "parameter": key,
                "model_form": rec.get("model", ""),
                "n_obs": rec.get("n_obs_alive_used", rec.get("n_obs_total", 0)),
                "n_temps": rec.get("n_temps", 0),
                "r2": rec.get("r2", np.nan),
                "rmse": rec.get("rmse", np.nan),
                "params_json": json.dumps(compact_params),
                "notes": rec.get("notes", ""),
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(out_csv, index=False, encoding="utf-8")
    return results


def load_lab_params(json_path: Path | None = None) -> dict[str, Any]:
    """Load calibrated lab parameters from JSON, falling back to defaults."""
    if json_path is None:
        v3_root, _ = _resolve_paths()
        json_path = v3_root / "data" / "processed" / "lab_thermal_params.json"
    p = Path(json_path)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(json.dumps(DEFAULT_LAB_PARAMS))


def main() -> None:
    print("[lab_calibration] Calibrating V1 laboratory thermal curves...")
    res = calibrate_lab_parameters()
    sm = res["snail_mortality"]
    sa = res["snail_aestivation"]["air_temp"]
    fi = res["fish_infection"]
    fm = res["fish_mortality"]
    print(
        f"  mu_s(T): a={sm['a']:.5f}, b={sm['b']:.4f} (T_ref={sm['t_ref']}C, R2={sm['r2']:.3f}, finite across {sm['n_temps']} temps)"
    )
    print(
        f"  aestivation(air): T50_high={sa['t50_high']:.2f}C (R2={sa['r2_high']:.3f}), "
        f"T50_low={sa['t50_low']:.2f}C (R2={sa['r2_low']:.3f})"
    )
    print(
        f"  beta_sf(T): k={fi['k']:.3e}, T0={fi['t0']:.2f}C, Tm={fi['tm']:.2f}C (R2={fi['r2']:.3f})"
    )
    print(
        f"  mu_f_lab(T): mu_min={fm['mu_min']:.4f}, T_opt={fm['t_opt']:.2f}C (R2={fm['r2']:.3f})"
    )
    print("[lab_calibration] Saved data/processed/lab_thermal_params.json & models/metrics/lab_calibration_summary.csv")


if __name__ == "__main__":
    main()
