"""
OV-GeoAI-v3 Long-Term CMIP6 (2020–2150), Real-Time What-If Scenario Simulator
& Outbreak Migration Analytics Engine (Component 7).

Part A — Long-Term 3-GCM CMIP6 Projections (2020–2100 + 2125/2150 Extrapolation):
  Evaluates dynamic 3-species snail suitability (``H_Bsg``, ``H_Bf``, ``H_Bss``)
  and 5-host ``CoupledMultiHostODE.solve_equilibrium`` across all 5,926 Thai
  Tambons for ``baseline (2020)`` and ``SSP245`` / ``SSP585`` across
  ``[2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100, 2125, 2150]`` (with
  explicit ``is_extrapolation`` flag for years > 2100).
  Saves:
    - ``data/forecasts/cmip6_tambon_risk_projections.parquet``
    - ``data/forecasts/migration_summary_cmip6.csv``

Part B — Real-Time Interactive What-If Scenario & Outbreak Migration Engine:
  ``run_what_if_scenario(...)`` recomputes 3-species habitat shifts, 5-host
  coupled equilibrium, composite risk, and spatial Outbreak Migration Analytics
  (risk-weighted centroid shift km + compass bearing overall & per snail taxon,
  mean elevation shift m, emerging hotspots vs retreating zones, species
  turnover, and bilingual surveillance strategy) across all 5,926 Tambons in <1 s.

CLI usage:
    python -m src.forecast.scenario_simulator
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.biology.coupled_ode import CoupledMultiHostODE
from src.biology.snail_sdm import SPECIES_KEYS, load_snail_sdm, predict_dynamic_suitability
from src.forecast.early_warning import classify_alert_array
from src.utils.config import load_model_config, load_paths, load_species_config

warnings.filterwarnings("ignore")

CMIP6_SCENARIOS: list[str] = ["SSP245", "SSP585"]
CMIP6_YEARS: list[int] = [2020, 2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100, 2125, 2150]

EARTH_RADIUS_KM: float = 6371.0
COMPASS_8: tuple[str, ...] = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")

# In-process cache for <1s interactive What-If slider responsiveness
_SIM_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Geospatial Centroid, Distance & Compass Bearing Utilities
# ---------------------------------------------------------------------------


def _haversine_km_and_bearing(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, float, str]:
    """Return ``(distance_km, bearing_deg, compass_8pt)`` between two WGS84 points."""
    if not all(np.isfinite([lat1, lon1, lat2, lon2])):
        return 0.0, 0.0, "N"
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    dist_km = 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(max(a, 0.0))))

    if dist_km < 1e-4:
        return 0.0, 0.0, "N"

    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    bearing_deg = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    compass = COMPASS_8[int((bearing_deg + 22.5) // 45.0) % 8]
    return round(dist_km, 2), round(bearing_deg, 1), compass


def _weighted_centroid(
    lats: np.ndarray, lons: np.ndarray, weights: np.ndarray
) -> tuple[float, float]:
    """Compute non-negative risk-weighted geographic centroid ``(lat, lon)``."""
    w = np.maximum(np.where(np.isfinite(weights), weights, 0.0), 0.0)
    total = float(w.sum())
    if total <= 1e-12:
        return float(np.nanmean(lats)), float(np.nanmean(lons))
    return float(np.sum(lats * w) / total), float(np.sum(lons * w) / total)


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute non-negative risk-weighted scalar mean."""
    w = np.maximum(np.where(np.isfinite(weights), weights, 0.0), 0.0)
    v = np.where(np.isfinite(values), values, 0.0)
    total = float(w.sum())
    if total <= 1e-12:
        return float(np.nanmean(values))
    return float(np.sum(v * w) / total)


# ---------------------------------------------------------------------------
# Outbreak Migration Analytics & Surveillance Strategy Generator
# ---------------------------------------------------------------------------


def compute_migration_metrics(
    base_df: pd.DataFrame,
    scen_df: pd.DataFrame,
    emerging_delta: float = 0.05,
    retreating_delta: float = -0.05,
    top_k: int = 15,
) -> dict[str, Any]:
    """
    Compare a simulated scenario table against a baseline table (aligned by
    ``tambon_id``) to quantify spatial Outbreak Migration:

    - Overall & per-snail-taxon (``Bsg``, ``Bf``, ``Bss``) risk-weighted
      centroid shift (km) and 8-point compass bearing.
    - Risk-weighted mean elevation shift (m) (highland/upland migration).
    - Counts & top lists of Emerging Hotspots vs Retreating Zones.
    - Dominant-species turnover count across Tambons.
    """
    b = base_df.sort_values("tambon_id").reset_index(drop=True)
    s = scen_df.sort_values("tambon_id").reset_index(drop=True)

    lats = b["lat"].to_numpy(dtype=np.float64)
    lons = b["lon"].to_numpy(dtype=np.float64)
    elev = (
        pd.to_numeric(b["elevation_m"], errors="coerce").fillna(100.0).to_numpy(dtype=np.float64)
        if "elevation_m" in b.columns
        else np.full(len(b), 100.0, dtype=np.float64)
    )

    r_base = b["composite_risk"].to_numpy(dtype=np.float64)
    r_scen = s["composite_risk"].to_numpy(dtype=np.float64)
    delta_r = r_scen - r_base

    # 1. Overall risk-weighted centroid shift
    c_lat_b, c_lon_b = _weighted_centroid(lats, lons, r_base)
    c_lat_s, c_lon_s = _weighted_centroid(lats, lons, r_scen)
    shift_km, bearing_deg, compass = _haversine_km_and_bearing(c_lat_b, c_lon_b, c_lat_s, c_lon_s)

    # 2. Risk-weighted elevation shift (m)
    elev_b = _weighted_mean(elev, r_base)
    elev_s = _weighted_mean(elev, r_scen)
    elev_shift_m = round(elev_s - elev_b, 2)

    # 3. Per-species habitat/risk-weighted centroid shifts
    species_shifts: dict[str, dict[str, Any]] = {}
    for sp in SPECIES_KEYS:
        w_col = f"risk_{sp}" if f"risk_{sp}" in b.columns else f"H_{sp}"
        wb = b[w_col].to_numpy(dtype=np.float64) if w_col in b.columns else r_base
        ws = s[w_col].to_numpy(dtype=np.float64) if w_col in s.columns else r_scen
        slat_b, slon_b = _weighted_centroid(lats, lons, wb)
        slat_s, slon_s = _weighted_centroid(lats, lons, ws)
        dkm, bdeg, comp = _haversine_km_and_bearing(slat_b, slon_b, slat_s, slon_s)
        selev_shift = round(_weighted_mean(elev, ws) - _weighted_mean(elev, wb), 2)
        species_shifts[sp] = {
            "base_centroid": {"lat": round(slat_b, 4), "lon": round(slon_b, 4)},
            "scenario_centroid": {"lat": round(slat_s, 4), "lon": round(slon_s, 4)},
            "shift_km": dkm,
            "bearing_deg": bdeg,
            "compass": comp,
            "elevation_shift_m": selev_shift,
            "mean_suitability_base": round(float(b[f"H_{sp}"].mean()), 4) if f"H_{sp}" in b.columns else 0.0,
            "mean_suitability_scen": round(float(s[f"H_{sp}"].mean()), 4) if f"H_{sp}" in s.columns else 0.0,
        }

    # 4. Emerging Hotspots vs Retreating Zones
    high_levels = {"Warning", "Critical Alert"}
    base_high = b["alert_level"].isin(high_levels).to_numpy()
    scen_high = s["alert_level"].isin(high_levels).to_numpy()

    emerging_mask = (delta_r >= emerging_delta) | ((~base_high) & scen_high)
    retreating_mask = (delta_r <= retreating_delta) | (base_high & (~scen_high))

    cmp = pd.DataFrame(
        {
            "tambon_id": b["tambon_id"],
            "province_en": b["province_en"],
            "district_en": b["district_en"] if "district_en" in b.columns else b["province_en"],
            "tambon_en": b["tambon_en"] if "tambon_en" in b.columns else b["tambon_id"],
            "region": b["region"],
            "elevation_m": np.round(elev, 1),
            "risk_base": np.round(r_base, 4),
            "risk_scen": np.round(r_scen, 4),
            "delta_risk": np.round(delta_r, 4),
            "alert_base": b["alert_level"],
            "alert_scen": s["alert_level"],
            "dominant_species_scen": s["dominant_species"],
        }
    )

    top_emerging = (
        cmp[emerging_mask]
        .sort_values("delta_risk", ascending=False)
        .head(top_k)
        .to_dict(orient="records")
    )
    top_retreating = (
        cmp[retreating_mask]
        .sort_values("delta_risk", ascending=True)
        .head(top_k)
        .to_dict(orient="records")
    )

    # 5. Species dominance turnover
    turnover_n = int((b["dominant_species"].to_numpy() != s["dominant_species"].to_numpy()).sum())

    return {
        "overall": {
            "base_centroid": {"lat": round(c_lat_b, 4), "lon": round(c_lon_b, 4)},
            "scenario_centroid": {"lat": round(c_lat_s, 4), "lon": round(c_lon_s, 4)},
            "shift_km": shift_km,
            "bearing_deg": bearing_deg,
            "compass": compass,
            "elevation_base_m": round(elev_b, 1),
            "elevation_scen_m": round(elev_s, 1),
            "elevation_shift_m": elev_shift_m,
            "mean_risk_base": round(float(r_base.mean()), 4),
            "mean_risk_scen": round(float(r_scen.mean()), 4),
            "delta_mean_risk": round(float(r_scen.mean() - r_base.mean()), 4),
        },
        "species_shifts": species_shifts,
        "n_emerging_hotspots": int(emerging_mask.sum()),
        "n_retreating_zones": int(retreating_mask.sum()),
        "n_species_turnover": turnover_n,
        "top_emerging_hotspots": top_emerging,
        "top_retreating_zones": top_retreating,
    }


def summarize_migration_strategy(migration: dict[str, Any], mda_coverage: float = 0.0) -> str:
    """Produce a concise bilingual surveillance strategy tailored to migration metrics."""
    ov = migration["overall"]
    shift_km = ov["shift_km"]
    compass = ov["compass"]
    elev_m = ov["elevation_shift_m"]
    n_em = migration["n_emerging_hotspots"]
    n_ret = migration["n_retreating_zones"]
    delta_r = ov["delta_mean_risk"]

    parts: list[str] = []
    if shift_km >= 5.0:
        parts.append(
            f"Risk centroid shifts {shift_km:.1f} km {compass} (ศูนย์กลางความเสี่ยงเคลื่อนตัว {shift_km:.1f} กม. ไปทิศ {compass})."
        )
    else:
        parts.append("Risk centroid remains geographically stable (<5 km shift; ศูนย์กลางความเสี่ยงคงที่).")

    if elev_m >= 8.0:
        parts.append(
            f"Upland/highland migration detected (+{elev_m:.1f} m elevation): expand B. funiculata & foothill stream surveillance (ขยายการเฝ้าระวังพื้นที่สูงและลำธาร)."
        )
    elif elev_m <= -8.0:
        parts.append(
            f"Lowland concentration shift ({elev_m:.1f} m): prioritize floodplain/canal Bs.g. & Bs.s. control (เน้นพื้นที่ลุ่มและคลอง)."
        )

    if n_em > 0:
        parts.append(
            f"{n_em} Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ {n_em} ตำบลเสี่ยงเพิ่มขึ้นใหม่)."
        )
    if n_ret > 0 and delta_r < -0.01:
        parts.append(
            f"{n_ret} Retreating Zones show reduced transmission pressure (พบ {n_ret} ตำบลความเสี่ยงลดลง)."
        )
    if mda_coverage > 0.0:
        parts.append(
            f"Praziquantel MDA at {mda_coverage * 100:.0f}% coverage suppresses human prevalence by {delta_r * 100:+.2f} pp (การให้ยา MDA ลดความชุกในคน)."
        )
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Core Vectorized Scenario Evaluation Helper (5,926 Tambons in ~0.3 s)
# ---------------------------------------------------------------------------


def _load_simulator_context() -> dict[str, Any]:
    """Load & cache static Tambon layers, baseline 12-mo climate, SDM, and ODE."""
    if _SIM_CACHE.get("ready"):
        return _SIM_CACHE

    paths_cfg = load_paths()
    species_cfg = load_species_config()
    res = paths_cfg["resolved"]

    tambon_df = pd.read_parquet(res["tambon_static"])
    n = len(tambon_df)
    has_wc = all(
        f"tavg_{m:02d}" in tambon_df.columns and f"prec_{m:02d}" in tambon_df.columns
        for m in range(1, 13)
    )
    if has_wc:
        t_base_12 = np.stack(
            [pd.to_numeric(tambon_df[f"tavg_{m:02d}"], errors="coerce").fillna(27.5).to_numpy(dtype=np.float64) for m in range(1, 13)],
            axis=0,
        )  # (12, N)
        p_base_12 = np.stack(
            [pd.to_numeric(tambon_df[f"prec_{m:02d}"], errors="coerce").fillna(110.0).to_numpy(dtype=np.float64) for m in range(1, 13)],
            axis=0,
        )  # (12, N)
    else:
        t_base_12 = np.full((12, n), 27.5, dtype=np.float64)
        p_base_12 = np.full((12, n), 110.0, dtype=np.float64)

    prov_proj: Optional[pd.DataFrame] = None
    if res["cmip6_province_projections"].exists():
        prov_proj = pd.read_parquet(res["cmip6_province_projections"])
    tam_proj: Optional[pd.DataFrame] = None
    if res["cmip6_tambon_projections"].exists():
        tam_proj = pd.read_parquet(res["cmip6_tambon_projections"])

    _SIM_CACHE.update(
        {
            "ready": True,
            "paths_cfg": paths_cfg,
            "species_cfg": species_cfg,
            "tambon_df": tambon_df,
            "t_base_12": t_base_12,
            "p_base_12": p_base_12,
            "sdm_art": load_snail_sdm(),
            "ode": CoupledMultiHostODE(species_cfg=species_cfg),
            "cmip6_prov": prov_proj,
            "cmip6_tam": tam_proj,
        }
    )
    return _SIM_CACHE


def _get_cmip6_monthly_climate(
    ctx: dict[str, Any], scenario: str, year: int
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Return ``(t_monthly_12xN, p_monthly_12xN, is_extrapolation)`` for a given
    ``(scenario, year)`` slice, downscaled onto the 5,926 Tambons.
    """
    t_base_12: np.ndarray = ctx["t_base_12"]
    p_base_12: np.ndarray = ctx["p_base_12"]
    tambon_df: pd.DataFrame = ctx["tambon_df"]
    is_extrap = bool(int(year) > 2100)

    if str(scenario).lower() == "baseline" or int(year) <= 2020:
        return t_base_12.copy(), p_base_12.copy(), False

    prov_proj: Optional[pd.DataFrame] = ctx.get("cmip6_prov")
    if prov_proj is not None and not prov_proj.empty:
        sub = prov_proj[
            (prov_proj["scenario"].str.upper() == str(scenario).upper())
            & (prov_proj["year"] == int(year))
        ]
        if not sub.empty:
            t_provs = tambon_df["province_en"].to_numpy()
            months_12 = list(range(1, 13))
            dm_piv = sub.pivot(index="province_en", columns="month", values="delta_T_mean").reindex(t_provs)
            pr_piv = sub.pivot(index="province_en", columns="month", values="prec_ratio").reindex(t_provs)
            dm_mat = dm_piv[months_12].fillna(dm_piv[months_12].mean()).fillna(0.0).to_numpy(dtype=np.float64).T
            pr_mat = pr_piv[months_12].fillna(1.0).to_numpy(dtype=np.float64).T
            is_extrap = bool(sub["is_extrapolation"].iloc[0])
            return t_base_12 + dm_mat, np.maximum(p_base_12 * pr_mat, 0.0), is_extrap

    # Fallback: use annual deltas from cmip6_tambon_projections.parquet
    tam_proj: Optional[pd.DataFrame] = ctx.get("cmip6_tam")
    if tam_proj is not None and not tam_proj.empty:
        sub_t = tam_proj[
            (tam_proj["scenario"].str.upper() == str(scenario).upper())
            & (tam_proj["year"] == int(year))
        ].set_index("tambon_id").reindex(tambon_df["tambon_id"])
        if not sub_t.empty:
            dm = sub_t["delta_T_mean"].fillna(0.0).to_numpy(dtype=np.float64)
            pr = sub_t["prec_ratio_mean"].fillna(1.0).to_numpy(dtype=np.float64)
            is_extrap = bool(sub_t["is_extrapolation"].dropna().iloc[0]) if sub_t["is_extrapolation"].notna().any() else is_extrap
            return t_base_12 + dm[np.newaxis, :], np.maximum(p_base_12 * pr[np.newaxis, :], 0.0), is_extrap

    # Parametric fallback if CMIP6 parquets not yet built
    dy = max(0.0, float(year) - 2020.0)
    rate_per_dec = 0.28 if str(scenario).upper() == "SSP245" else 0.52
    dt_approx = rate_per_dec * (dy / 10.0)
    return t_base_12 + dt_approx, p_base_12.copy(), is_extrap


def _evaluate_equilibrium_slice(
    tambon_df: pd.DataFrame,
    t_12: np.ndarray,
    p_12: np.ndarray,
    ode: CoupledMultiHostODE,
    sdm_art: Any,
    species_cfg: dict[str, Any],
    water_index_mult: float = 1.0,
    salinity_shift: float = 0.0,
    ph_shift: float = 0.0,
    landcover_shift: float = 0.0,
    mda_coverage: float = 0.0,
) -> pd.DataFrame:
    """Evaluate dynamic 3-species SDM + 5-host coupled ODE equilibrium on ``tambon_df``."""
    t_ann = np.mean(t_12, axis=0)
    p_mo = np.mean(p_12, axis=0)
    regions = tambon_df["region"].astype(str).to_numpy() if "region" in tambon_df.columns else None

    h_dict = predict_dynamic_suitability(
        tambon_df=tambon_df,
        tmean_c=t_ann,
        prec_mm=p_mo,
        water_index_mult=water_index_mult,
        salinity_shift=salinity_shift,
        ph_shift=ph_shift,
        landcover_shift=landcover_shift,
        sdm_artifact=sdm_art,
        species_cfg=species_cfg,
    )
    eq = ode.solve_equilibrium(
        temp_monthly=t_12,
        prec_monthly=p_12,
        H_dict=h_dict,
        mda_coverage=mda_coverage,
        regions=regions,
    )

    risk_bsg = np.clip(0.55 * eq["I_Bsg"] * 4.0 + 0.45 * h_dict["H_Bsg"] * np.clip(eq["KT_Bsg"] / 6.0, 0.0, 1.0), 0.0, 1.0)
    risk_bf = np.clip(0.55 * eq["I_Bf"] * 4.0 + 0.45 * h_dict["H_Bf"] * np.clip(eq["KT_Bf"] / 6.0, 0.0, 1.0), 0.0, 1.0)
    risk_bss = np.clip(0.55 * eq["I_Bss"] * 4.0 + 0.45 * h_dict["H_Bss"] * np.clip(eq["KT_Bss"] / 6.0, 0.0, 1.0), 0.0, 1.0)
    risk_fish = np.clip(eq["I_fish"], 0.0, 1.0)
    risk_human = np.clip(eq["I_human"], 0.0, 1.0)
    snail_max = np.maximum.reduce([risk_bsg, risk_bf, risk_bss])
    composite = np.clip(0.55 * risk_human + 0.25 * risk_fish + 0.20 * snail_max, 0.0, 1.0)

    h_stack = np.column_stack([h_dict["H_Bsg"], h_dict["H_Bf"], h_dict["H_Bss"]])
    dom_sp = np.array([SPECIES_KEYS[i] for i in np.argmax(h_stack, axis=1)], dtype=object)
    alerts = classify_alert_array(composite)

    return pd.DataFrame(
        {
            "tambon_id": tambon_df["tambon_id"].to_numpy(),
            "province_en": tambon_df["province_en"].astype(str).to_numpy(),
            "district_en": tambon_df["district_en"].astype(str).to_numpy() if "district_en" in tambon_df.columns else tambon_df["province_en"].astype(str).to_numpy(),
            "tambon_en": tambon_df["tambon_en"].astype(str).to_numpy() if "tambon_en" in tambon_df.columns else tambon_df["tambon_id"].astype(str).to_numpy(),
            "region": tambon_df["region"].astype(str).to_numpy() if "region" in tambon_df.columns else "Unknown",
            "river_basin": tambon_df["river_basin"].astype(str).to_numpy() if "river_basin" in tambon_df.columns else "Unknown",
            "lat": pd.to_numeric(tambon_df["lat"], errors="coerce").to_numpy(dtype=np.float32),
            "lon": pd.to_numeric(tambon_df["lon"], errors="coerce").to_numpy(dtype=np.float32),
            "elevation_m": pd.to_numeric(tambon_df.get("elevation_m", 100.0), errors="coerce").fillna(100.0).to_numpy(dtype=np.float32),
            "tmean_annual_c": t_ann.astype(np.float32),
            "prec_annual_mm": np.sum(p_12, axis=0).astype(np.float32),
            "H_Bsg": h_dict["H_Bsg"].astype(np.float32),
            "H_Bf": h_dict["H_Bf"].astype(np.float32),
            "H_Bss": h_dict["H_Bss"].astype(np.float32),
            "I_Bsg": eq["I_Bsg"].astype(np.float32),
            "I_Bf": eq["I_Bf"].astype(np.float32),
            "I_Bss": eq["I_Bss"].astype(np.float32),
            "I_fish": eq["I_fish"].astype(np.float32),
            "I_human": eq["I_human"].astype(np.float32),
            "KT_Bsg": eq["KT_Bsg"].astype(np.float32),
            "KT_Bf": eq["KT_Bf"].astype(np.float32),
            "KT_Bss": eq["KT_Bss"].astype(np.float32),
            "KT_eff": eq["KT_eff"].astype(np.float32),
            "R0_proxy": eq["R0_proxy"].astype(np.float32),
            "risk_Bsg": risk_bsg.astype(np.float32),
            "risk_Bf": risk_bf.astype(np.float32),
            "risk_Bss": risk_bss.astype(np.float32),
            "risk_fish": risk_fish.astype(np.float32),
            "risk_human": risk_human.astype(np.float32),
            "composite_risk": composite.astype(np.float32),
            "alert_level": alerts,
            "dominant_species": dom_sp,
        }
    )


# ---------------------------------------------------------------------------
# Part A: Long-Term 3-GCM CMIP6 Risk Projections (2020–2150)
# ---------------------------------------------------------------------------


def run_cmip6_projections(
    scenarios: Optional[list[str]] = None,
    years: Optional[list[int]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run 3-GCM CMIP6 coupled multi-host projections across all 5,926 Tambons for
    ``baseline (2020)`` and ``SSP245``/``SSP585`` × ``[2030..2100, 2125, 2150]``.
    Saves ``cmip6_tambon_risk_projections.parquet`` & ``migration_summary_cmip6.csv``.
    """
    ctx = _load_simulator_context()
    model_cfg = load_model_config()
    cmip_cfg = model_cfg.get("cmip6") or {}

    use_scenarios = scenarios or cmip_cfg.get("scenarios") or CMIP6_SCENARIOS
    use_years = [int(y) for y in (years or cmip_cfg.get("target_years") or CMIP6_YEARS)]
    future_years = [y for y in use_years if y > 2020]

    tambon_df: pd.DataFrame = ctx["tambon_df"]
    ode: CoupledMultiHostODE = ctx["ode"]
    sdm_art = ctx["sdm_art"]
    species_cfg = ctx["species_cfg"]

    # 1. Baseline 2020 slice
    t_b, p_b, _ = _get_cmip6_monthly_climate(ctx, "baseline", 2020)
    base_df = _evaluate_equilibrium_slice(tambon_df, t_b, p_b, ode, sdm_art, species_cfg)
    base_df["scenario"] = "baseline"
    base_df["year"] = np.int16(2020)
    base_df["is_extrapolation"] = False
    base_df["delta_risk_vs_baseline"] = np.float32(0.0)

    all_slices: list[pd.DataFrame] = [base_df]
    mig_rows: list[dict[str, Any]] = []

    base_risk_arr = base_df["composite_risk"].to_numpy(dtype=np.float64)

    for ssp in use_scenarios:
        for yr in future_years:
            t_s, p_s, is_extrap = _get_cmip6_monthly_climate(ctx, ssp, yr)
            scen_df = _evaluate_equilibrium_slice(tambon_df, t_s, p_s, ode, sdm_art, species_cfg)
            scen_df["scenario"] = ssp
            scen_df["year"] = np.int16(yr)
            scen_df["is_extrapolation"] = bool(is_extrap)
            scen_df["delta_risk_vs_baseline"] = (
                scen_df["composite_risk"].to_numpy(dtype=np.float64) - base_risk_arr
            ).astype(np.float32)
            all_slices.append(scen_df)

            mig = compute_migration_metrics(base_df, scen_df)
            ov = mig["overall"]
            sp_s = mig["species_shifts"]
            mig_rows.append(
                {
                    "scenario": ssp,
                    "year": int(yr),
                    "is_extrapolation": bool(is_extrap),
                    "tmean_national_c": round(float(scen_df["tmean_annual_c"].mean()), 2),
                    "delta_t_vs_2020_c": round(
                        float(scen_df["tmean_annual_c"].mean() - base_df["tmean_annual_c"].mean()), 2
                    ),
                    "mean_risk_base": ov["mean_risk_base"],
                    "mean_risk_scen": ov["mean_risk_scen"],
                    "delta_mean_risk": ov["delta_mean_risk"],
                    "centroid_shift_km": ov["shift_km"],
                    "centroid_bearing_deg": ov["bearing_deg"],
                    "centroid_compass": ov["compass"],
                    "elevation_shift_m": ov["elevation_shift_m"],
                    "Bsg_shift_km": sp_s["Bsg"]["shift_km"],
                    "Bsg_compass": sp_s["Bsg"]["compass"],
                    "Bf_shift_km": sp_s["Bf"]["shift_km"],
                    "Bf_compass": sp_s["Bf"]["compass"],
                    "Bss_shift_km": sp_s["Bss"]["shift_km"],
                    "Bss_compass": sp_s["Bss"]["compass"],
                    "n_emerging_hotspots": mig["n_emerging_hotspots"],
                    "n_retreating_zones": mig["n_retreating_zones"],
                    "n_species_turnover": mig["n_species_turnover"],
                    "n_critical_tambons": int((scen_df["alert_level"] == "Critical Alert").sum()),
                    "n_warning_tambons": int((scen_df["alert_level"] == "Warning").sum()),
                    "strategy_summary": summarize_migration_strategy(mig),
                }
            )

    proj_df = pd.concat(all_slices, ignore_index=True)
    mig_df = pd.DataFrame(mig_rows)

    out_dir: Path = ctx["paths_cfg"]["resolved"]["data_forecasts"]
    out_dir.mkdir(parents=True, exist_ok=True)
    proj_df.to_parquet(out_dir / "cmip6_tambon_risk_projections.parquet", index=False)
    mig_df.to_csv(out_dir / "migration_summary_cmip6.csv", index=False, encoding="utf-8")
    return proj_df, mig_df


# ---------------------------------------------------------------------------
# Part B: Real-Time Interactive What-If Scenario & Outbreak Migration Engine
# ---------------------------------------------------------------------------


def run_what_if_scenario(
    delta_t_c: float = 0.0,
    delta_rain_pct: float = 0.0,
    water_index_mult: float = 1.0,
    salinity_shift: float = 0.0,
    ph_shift: float = 0.0,
    landcover_shift: float = 0.0,
    mda_coverage: float = 0.0,
    base_scenario: str = "baseline",
    base_year: int = 2020,
    region: Optional[str] = None,
) -> dict[str, Any]:
    """
    Real-time interactive What-If scenario simulator (<1 s for all 5,926 Tambons).

    Perturbs temperature, rainfall, water density/proximity, salinity, pH,
    wetland/paddy land-cover, and Praziquantel MDA coverage on top of any
    baseline or CMIP6 scenario slice, returning full Tambon/Province tables,
    KPI summary, Outbreak Migration Analytics, and surveillance strategy.
    """
    ctx = _load_simulator_context()
    tambon_df: pd.DataFrame = ctx["tambon_df"]
    ode: CoupledMultiHostODE = ctx["ode"]
    sdm_art = ctx["sdm_art"]
    species_cfg = ctx["species_cfg"]

    t_base_12, p_base_12, is_extrap = _get_cmip6_monthly_climate(ctx, base_scenario, base_year)

    # Optional regional slice
    if region and str(region).strip().lower() not in {"all", "thailand", ""}:
        mask = tambon_df["region"].astype(str).str.lower() == str(region).strip().lower()
        idx_mask = np.where(mask.to_numpy())[0]
        if len(idx_mask) > 0:
            sub_tambon = tambon_df.iloc[idx_mask].reset_index(drop=True)
            t_b = t_base_12[:, idx_mask]
            p_b = p_base_12[:, idx_mask]
        else:
            sub_tambon, t_b, p_b = tambon_df, t_base_12, p_base_12
    else:
        sub_tambon, t_b, p_b = tambon_df, t_base_12, p_base_12

    # Cache unperturbed baseline slice for instant repeat slider drags
    base_cache_key = f"base::{base_scenario}::{int(base_year)}::{str(region or 'all').lower()}"
    if base_cache_key in _SIM_CACHE:
        base_df = _SIM_CACHE[base_cache_key]
    else:
        base_df = _evaluate_equilibrium_slice(sub_tambon, t_b, p_b, ode, sdm_art, species_cfg)
        _SIM_CACHE[base_cache_key] = base_df

    # Apply What-If perturbations
    rain_mult = max(0.05, 1.0 + float(delta_rain_pct) / 100.0)
    t_s = t_b + float(delta_t_c)
    p_s = np.maximum(p_b * rain_mult, 0.0)

    scen_df = _evaluate_equilibrium_slice(
        tambon_df=sub_tambon,
        t_12=t_s,
        p_12=p_s,
        ode=ode,
        sdm_art=sdm_art,
        species_cfg=species_cfg,
        water_index_mult=float(water_index_mult),
        salinity_shift=float(salinity_shift),
        ph_shift=float(ph_shift),
        landcover_shift=float(landcover_shift),
        mda_coverage=float(mda_coverage),
    )

    delta_r = scen_df["composite_risk"].to_numpy(dtype=np.float64) - base_df["composite_risk"].to_numpy(dtype=np.float64)
    high_levels = {"Warning", "Critical Alert"}
    em_mask = (delta_r >= 0.05) | ((~base_df["alert_level"].isin(high_levels).to_numpy()) & scen_df["alert_level"].isin(high_levels).to_numpy())
    ret_mask = (delta_r <= -0.05) | (base_df["alert_level"].isin(high_levels).to_numpy() & (~scen_df["alert_level"].isin(high_levels).to_numpy()))

    scen_df["composite_risk_base"] = base_df["composite_risk"].to_numpy(dtype=np.float32)
    scen_df["delta_risk"] = delta_r.astype(np.float32)
    scen_df["status_tag"] = np.where(
        em_mask,
        "Emerging Hotspot",
        np.where(
            ret_mask,
            "Retreating Zone",
            np.where(scen_df["alert_level"].isin(high_levels), "Persistent High", "Stable"),
        ),
    )

    migration = compute_migration_metrics(base_df, scen_df)
    strategy = summarize_migration_strategy(migration, mda_coverage=float(mda_coverage))

    # Province-level delta summary
    prov_summary = (
        scen_df.groupby(["province_en", "region"], as_index=False)
        .agg(
            n_tambons=("tambon_id", "count"),
            mean_risk_base=("composite_risk_base", "mean"),
            mean_risk_scen=("composite_risk", "mean"),
            delta_risk=("delta_risk", "mean"),
            mean_I_human=("I_human", "mean"),
            mean_KT_eff=("KT_eff", "mean"),
            n_emerging=("status_tag", lambda s: int((s == "Emerging Hotspot").sum())),
            n_retreating=("status_tag", lambda s: int((s == "Retreating Zone").sum())),
            dominant_species=("dominant_species", lambda s: str(s.mode().iloc[0])),
        )
        .sort_values("delta_risk", ascending=False)
        .reset_index(drop=True)
    )

    mean_base = float(base_df["composite_risk"].mean())
    mean_scen = float(scen_df["composite_risk"].mean())
    pct_change = ((mean_scen - mean_base) / max(mean_base, 1e-6)) * 100.0

    summary = {
        "n_tambons": int(len(scen_df)),
        "base_scenario": base_scenario,
        "base_year": int(base_year),
        "is_extrapolation": bool(is_extrap),
        "mean_risk_base": round(mean_base, 4),
        "mean_risk_scen": round(mean_scen, 4),
        "delta_mean_risk": round(mean_scen - mean_base, 4),
        "pct_change_risk": round(pct_change, 2),
        "mean_I_human_base": round(float(base_df["I_human"].mean()), 4),
        "mean_I_human_scen": round(float(scen_df["I_human"].mean()), 4),
        "mean_I_fish_scen": round(float(scen_df["I_fish"].mean()), 4),
        "mean_KT_eff_scen": round(float(scen_df["KT_eff"].mean()), 4),
        "mean_H_Bsg": round(float(scen_df["H_Bsg"].mean()), 4),
        "mean_H_Bf": round(float(scen_df["H_Bf"].mean()), 4),
        "mean_H_Bss": round(float(scen_df["H_Bss"].mean()), 4),
        "alert_counts_base": base_df["alert_level"].value_counts().to_dict(),
        "alert_counts_scen": scen_df["alert_level"].value_counts().to_dict(),
    }

    return {
        "params": {
            "delta_t_c": float(delta_t_c),
            "delta_rain_pct": float(delta_rain_pct),
            "water_index_mult": float(water_index_mult),
            "salinity_shift": float(salinity_shift),
            "ph_shift": float(ph_shift),
            "landcover_shift": float(landcover_shift),
            "mda_coverage": float(mda_coverage),
            "base_scenario": base_scenario,
            "base_year": int(base_year),
            "region": region,
        },
        "summary": summary,
        "migration": migration,
        "strategy_summary": strategy,
        "tambon_df": scen_df,
        "province_summary": prov_summary,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("=" * 70)
    print("  OV-GeoAI-v3: Long-Term CMIP6 (2020-2150) & Outbreak Migration Engine")
    print("=" * 70)
    proj_df, mig_df = run_cmip6_projections()
    print(f"  Generated CMIP6 Tambon risk table : {len(proj_df):,} rows ({proj_df['scenario'].nunique()} scenarios)")
    print(f"  Generated CMIP6 Migration summary : {len(mig_df):,} rows")
    for _, row in mig_df[mig_df["year"].isin([2050, 2090, 2150])].iterrows():
        ext = " [EXTRAPOLATION]" if row["is_extrapolation"] else ""
        print(
            f"    {row['scenario']} {int(row['year'])}{ext}: mean_risk={row['mean_risk_scen']:.4f} "
            f"(d={row['delta_mean_risk']:+.4f}), shift={row['centroid_shift_km']:.1f} km {row['centroid_compass']}, "
            f"elev={row['elevation_shift_m']:+.1f} m, emerging={int(row['n_emerging_hotspots'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
