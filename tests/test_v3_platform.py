"""
OV-GeoAI-v3 Comprehensive Automated Verification Suite (6 Pillars)
==================================================================
Run from OV-GeoAI-v3 root:
    $env:PYTHONDONTWRITEBYTECODE="1"
    python -m pytest tests/test_v3_platform.py -v -o cache_dir=C:/tmp/pytest_cache

Covers all 6 verification pillars:
  1. Tambon & Spatial Integrity (5,926 Tambons, 77 provinces, 6 regions, spatial graph)
  2. Biology Calibration, 3-Species Hybrid SDM & Coupled 5-Host ODE
  3. Seamless Multi-Horizon Weather Engine & 1951-2024 / 3-GCM CMIP6 Projections
  4. Anti-Leakage & 6-Family (9-Model) Benchmark + Conformal Intervals + Inference
  5. Early Warning (1-180d), What-If Scenario & Outbreak Migration Analytics
  6. FastAPI Endpoints (10 routes via TestClient) & Research Report
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for _p in (str(PROJECT_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.utils.config import load_paths  # noqa: E402

EXPECTED_HORIZONS = [1, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90, 180]
EXPECTED_MODELS = {
    "M0_CoupledODE",
    "M1_SpatialGAM",
    "M2a_LightGBM",
    "M2b_XGBoost",
    "M2c_CatBoost",
    "M2d_RandomForest",
    "M3a_BiLSTM_Attn",
    "M3b_DilatedTCN_Transformer",
    "M4_RiverBasin_STGNN",
    "M5_PI_GeoAI_Ensemble",
}
VALID_ALERT_LEVELS = {"Low", "Watch", "Warning", "Critical Alert"}


@pytest.fixture(scope="module")
def paths_resolved() -> dict[str, Path]:
    return load_paths()["resolved"]


@pytest.fixture(scope="module")
def tambon_static_df(paths_resolved: dict[str, Path]) -> pd.DataFrame:
    pq = paths_resolved["tambon_static"]
    assert pq.exists(), f"Missing {pq}"
    return pd.read_parquet(pq)


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 1: Tambon & Spatial Integrity
# ─────────────────────────────────────────────────────────────────────────────

def test_pillar1_tambon_static_schema_and_zero_nans(tambon_static_df: pd.DataFrame) -> None:
    assert len(tambon_static_df) == 5926, f"Expected 5,926 Tambons, got {len(tambon_static_df)}"
    assert tambon_static_df["province_en"].nunique() == 77
    assert tambon_static_df["region"].nunique() == 6

    required_non_null = [
        "tambon_id",
        "province_en",
        "region",
        "river_basin",
        "lat",
        "lon",
        "bio_1",
        "elevation_m",
        "dist_water_km",
        *[f"tavg_{m:02d}" for m in range(1, 13)],
        *[f"prec_{m:02d}" for m in range(1, 13)],
    ]
    missing_cols = [c for c in required_non_null if c not in tambon_static_df.columns]
    assert not missing_cols, f"Missing required columns in tambon_static_5926: {missing_cols}"

    for col in required_non_null:
        n_na = int(tambon_static_df[col].isna().sum())
        assert n_na == 0, f"Column '{col}' has {n_na} NaN values"

    assert tambon_static_df["lat"].between(5.0, 21.0).all()
    assert tambon_static_df["lon"].between(97.0, 106.5).all()


def test_pillar1_tambon_spatial_graph(paths_resolved: dict[str, Path]) -> None:
    npz_path = paths_resolved["tambon_graph"]
    assert npz_path.exists(), f"Missing {npz_path}"
    data = np.load(npz_path, allow_pickle=True)
    assert "edge_index" in data and "edge_weight" in data

    edge_index = data["edge_index"]
    edge_weight = data["edge_weight"]
    assert edge_index.ndim == 2 and edge_index.shape[0] == 2
    assert edge_index.shape[1] > 5926
    assert edge_weight.shape == (edge_index.shape[1],)
    assert int(edge_index.min()) >= 0 and int(edge_index.max()) < 5926
    assert np.isfinite(edge_weight).all() and (edge_weight > 0).all()


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 2: Biology Calibration, 3-Species SDM & Coupled 5-Host ODE
# ─────────────────────────────────────────────────────────────────────────────

def test_pillar2_lab_calibration_fixes_v1_inf_and_aestivation(paths_resolved: dict[str, Path]) -> None:
    lab_path = paths_resolved["lab_thermal_params"]
    assert lab_path.exists(), f"Missing {lab_path}"
    raw = json.loads(lab_path.read_text(encoding="utf-8"))

    # Verify finite positive mu_s(T) across 16..40 C (permanently fixing V1 Inf bug)
    mort = raw["snail_mortality"]
    a = float(mort["a"])
    b = float(mort["b"])
    t_ref = float(mort.get("t_ref", mort.get("T_ref", 28.0)))
    temps = np.linspace(16.0, 40.0, 25)
    mu_vals = a * np.exp(b * (temps - t_ref))
    assert np.isfinite(mu_vals).all(), "mu_s(T) contains non-finite values"
    assert (mu_vals > 0.0).all() and (mu_vals < 1.0).all(), "mu_s(T) out of realistic daily hazard range"

    # Verify heat aestivation increases above 28 C
    from src.biology.coupled_ode import CoupledMultiHostODE

    ode = CoupledMultiHostODE(lab_params=raw)
    aest_28 = float(np.mean(ode.aestivation_prob(np.array([28.0]), np.array([100.0]), "Bsg")))
    aest_36 = float(np.mean(ode.aestivation_prob(np.array([36.0]), np.array([100.0]), "Bsg")))
    assert 0.0 <= aest_28 <= 1.0 and 0.0 <= aest_36 <= 1.0
    assert aest_36 > aest_28, f"Expected heat aestivation to increase above 28 C: 28C={aest_28}, 36C={aest_36}"


def test_pillar2_three_species_sdm_regional_dominance(
    paths_resolved: dict[str, Path],
    tambon_static_df: pd.DataFrame,
) -> None:
    sdm_path = paths_resolved["tambon_snail_sdm"]
    assert sdm_path.exists(), f"Missing {sdm_path}"
    sdm = pd.read_parquet(sdm_path)
    assert len(sdm) == 5926

    for col in ("H_Bsg", "H_Bf", "H_Bss"):
        assert col in sdm.columns, f"Missing {col} in tambon_snail_sdm.parquet"
        vals = sdm[col].to_numpy(dtype=float)
        assert np.isfinite(vals).all()
        assert (vals >= 0.0).all() and (vals <= 1.0).all()

    merged = tambon_static_df[["tambon_id", "region"]].merge(
        sdm[["tambon_id", "H_Bsg", "H_Bf", "H_Bss"]], on="tambon_id", how="inner"
    )
    reg_means = merged.groupby("region")[["H_Bsg", "H_Bf", "H_Bss"]].mean()

    assert reg_means["H_Bsg"].idxmax() == "Northeast", f"Bsg should peak in Northeast, got:\n{reg_means}"
    assert reg_means["H_Bf"].idxmax() == "North", f"Bf should peak in North, got:\n{reg_means}"
    assert reg_means["H_Bss"].idxmax() in {"Central", "South", "East"}, (
        f"Bss should peak in Central/South/East, got:\n{reg_means}"
    )


def test_pillar2_coupled_ode_bounded_and_finite() -> None:
    from src.biology.coupled_ode import CoupledMultiHostODE

    ode = CoupledMultiHostODE()
    n = 20
    H_dict = {
        "H_Bsg": np.linspace(0.1, 0.95, n),
        "H_Bf": np.linspace(0.85, 0.1, n),
        "H_Bss": np.full(n, 0.45),
    }
    temp_seq = np.full((30, n), 28.5, dtype=float)
    prec_seq = np.full((30, n), 5.0, dtype=float)
    traj = ode.simulate_daily_trajectory(
        init_state=None,
        temp_seq=temp_seq,
        prec_seq=prec_seq,
        H_dict=H_dict,
        mda_coverage=0.0,
    )
    for k in ("I_Bsg", "I_Bf", "I_Bss", "I_fish", "I_human"):
        arr = np.asarray(traj[k], dtype=float)
        assert np.isfinite(arr).all(), f"Non-finite values in trajectory {k}"
        assert (arr >= 0.0).all() and (arr <= 1.0).all(), f"Out-of-bounds [0,1] in trajectory {k}"

    eq = ode.solve_equilibrium(
        temp_monthly=np.full((12, n), 28.5),
        prec_monthly=np.full((12, n), 120.0),
        H_dict=H_dict,
        mda_coverage=0.0,
    )
    for k in ("I_Bsg", "I_Bf", "I_Bss", "I_fish", "I_human"):
        arr = np.asarray(eq[k], dtype=float)
        assert np.isfinite(arr).all() and (arr >= 0.0).all() and (arr <= 1.0).all()


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 3: Seamless Weather Engine & Climate Projections
# ─────────────────────────────────────────────────────────────────────────────

def test_pillar3_weather_engine_and_downscaling(
    paths_resolved: dict[str, Path],
    tambon_static_df: pd.DataFrame,
) -> None:
    w_path = paths_resolved["weather_daily_anchors"]
    assert w_path.exists(), f"Missing {w_path}"
    wdf = pd.read_parquet(w_path)
    assert len(wdf) > 1000
    assert "horizon_day" in wdf.columns

    h_days = wdf["horizon_day"].to_numpy()
    assert (h_days <= 0).any(), "Expected historical days (horizon_day <= 0)"
    assert (h_days >= 1).any() and int(h_days.max()) >= 170, (
        f"Expected positive forecast horizons up to ~180d, got max={int(h_days.max())}"
    )

    from src.data.weather_engine import downscale_to_tambons

    target_dt = pd.to_datetime(wdf.loc[wdf["horizon_day"] >= 1, "date"]).min()
    ds_df = downscale_to_tambons(wdf, tambon_static_df, target_dates=[target_dt])
    assert len(ds_df) == 5926
    assert np.isfinite(ds_df["tmean_c"].to_numpy(dtype=float)).all()
    assert ds_df["tmean_c"].between(5.0, 48.0).all()


def test_pillar3_historical_and_cmip6_projections(paths_resolved: dict[str, Path]) -> None:
    hist_path = paths_resolved["historical_climate"]
    assert hist_path.exists(), f"Missing {hist_path}"
    hdf = pd.read_parquet(hist_path)
    assert int(hdf["year"].min()) <= 1951 and int(hdf["year"].max()) >= 2024

    cmip_path = paths_resolved["cmip6_tambon_projections"]
    assert cmip_path.exists(), f"Missing {cmip_path}"
    cdf = pd.read_parquet(cmip_path)
    scenarios = set(cdf["scenario"].astype(str).unique())
    assert {"SSP245", "SSP585"}.issubset(scenarios), f"Expected SSP245 & SSP585, got {scenarios}"
    assert "is_extrapolation" in cdf.columns
    if "n_gcms" in cdf.columns:
        assert int(cdf["n_gcms"].max()) >= 3, f"Expected 3-GCM ensemble, got max n_gcms={cdf['n_gcms'].max()}"

    extrap_rows = cdf[cdf["year"] > 2100]
    non_extrap_rows = cdf[cdf["year"] <= 2100]
    assert len(extrap_rows) > 0, "Expected >2100 extrapolation rows (2125/2150)"
    assert extrap_rows["is_extrapolation"].all(), "Years > 2100 must have is_extrapolation == True"
    assert (~non_extrap_rows["is_extrapolation"]).all(), "Years <= 2100 must have is_extrapolation == False"


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 4: Anti-Leakage & 6-Family (9-Model) Benchmark
# ─────────────────────────────────────────────────────────────────────────────

def test_pillar4_benchmark_metrics_and_anti_leakage(paths_resolved: dict[str, Path]) -> None:
    met_dir = paths_resolved["models_metrics"]
    art_dir = paths_resolved["models_artifacts"]

    summary = pd.read_csv(met_dir / "benchmark_summary.csv")
    by_h = pd.read_csv(met_dir / "benchmark_by_horizon.csv")
    dm = pd.read_csv(met_dir / "diebold_mariano_pvalues.csv")
    friedman = pd.read_csv(met_dir / "friedman_ranks.csv")
    shap_df = pd.read_csv(met_dir / "shap_importance.csv")
    spatial_cv = pd.read_csv(met_dir / "spatial_block_cv.csv")

    assert EXPECTED_MODELS.issubset(set(summary["model"])), (
        f"Missing models in benchmark_summary.csv: {EXPECTED_MODELS - set(summary['model'])}"
    )
    assert set(EXPECTED_HORIZONS).issubset(set(by_h["horizon_days"].astype(int))), (
        "benchmark_by_horizon.csv missing expected horizons"
    )

    # Anti-leakage check: M5 must NOT exhibit suspicious R2 > 0.999 target leakage
    m5_row = summary.loc[summary["model"] == "M5_PI_GeoAI_Ensemble"].iloc[0]
    assert float(m5_row["R2"]) < 0.999, f"Suspicious target leakage in M5_PI_GeoAI_Ensemble: R2={m5_row['R2']}"
    assert np.isfinite(float(m5_row["RMSE"])) and float(m5_row["RMSE"]) > 0.0

    assert len(summary) == 10, f"Expected 10 models, got {len(summary)}"
    assert np.isfinite(summary["AUROC_HighRisk"].to_numpy(dtype=float)).all(), "Expected finite AUROC_HighRisk for all 10 models"
    # All statistical test & explainability outputs must be non-empty & finite
    assert len(dm) == 10 and np.isfinite(dm.select_dtypes(include=[np.number]).to_numpy()).all()
    assert len(friedman) == 10 and np.isfinite(friedman["avg_rank"].to_numpy()).all()
    assert len(shap_df) > 10 and np.isfinite(shap_df["mean_abs_shap"].to_numpy()).all()
    assert len(spatial_cv) > 5 and np.isfinite(spatial_cv["RMSE"].to_numpy()).all()

    # Conformal quantiles must be strictly positive & q_95 >= q_90
    conf_path = art_dir / "conformal_quantiles.json"
    assert conf_path.exists(), f"Missing {conf_path}"
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    q90 = np.asarray(conf["M5_PI_GeoAI_Ensemble"]["q_90"], dtype=float)
    q95 = np.asarray(conf["M5_PI_GeoAI_Ensemble"]["q_95"], dtype=float)
    assert len(q90) == len(EXPECTED_HORIZONS)
    assert (q90 > 0.0).all() and (q95 >= q90).all()


def test_pillar4_ensemble_inference_helper() -> None:
    from src.models.benchmark import predict_ensemble_with_uncertainty

    X_dummy = pd.DataFrame({
        "tmean_c": [28.0, 30.5, 24.0],
        "prec_mm": [5.0, 0.5, 18.0],
        "KT_eff": [8.5, 9.2, 5.1],
        "H_Bsg": [0.85, 0.75, 0.20],
        "H_Bf": [0.15, 0.10, 0.80],
        "H_Bss": [0.25, 0.30, 0.35],
        "raw_fish_mult": [1.35, 1.35, 0.95],
    })
    ode_dummy = np.array([0.22, 0.18, 0.09], dtype=np.float32)
    res = predict_ensemble_with_uncertainty(X_dummy, ode_dummy)
    assert res["point"].shape == (3, 12)
    assert (res["lower_90"] <= res["point"] + 1e-6).all()
    assert (res["point"] <= res["upper_90"] + 1e-6).all()
    assert (res["lower_95"] <= res["lower_90"] + 1e-6).all()
    assert (res["upper_95"] >= res["upper_90"] - 1e-6).all()
    assert (res["lower_95"] >= 0.0).all() and (res["upper_95"] <= 1.0).all()


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 5: Early Warning, What-If Scenario & Outbreak Migration
# ─────────────────────────────────────────────────────────────────────────────

def test_pillar5_early_warning_parquet(paths_resolved: dict[str, Path]) -> None:
    ew_path = paths_resolved["data_forecasts"] / "early_warning_tambon_all_horizons.parquet"
    assert ew_path.exists(), f"Missing {ew_path}"
    ew = pd.read_parquet(ew_path)

    assert set(EXPECTED_HORIZONS).issubset(set(ew["horizon_day"].astype(int).unique()))
    assert set(ew["alert_level"].astype(str).unique()).issubset(VALID_ALERT_LEVELS)
    assert (ew["surveillance_action"].astype(str).str.strip().str.len() > 5).all()
    assert ew["composite_risk"].between(0.0, 1.0).all()


def _extract_what_if_parts(res: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract (tambon_df, migration_dict) cleanly from run_what_if_scenario return value."""
    if isinstance(res, tuple) and len(res) >= 2:
        return res[0], res[1]
    if isinstance(res, dict):
        df = None
        for k in ("tambon_df", "scenario_df", "tambons", "results_df", "df", "data"):
            if k in res and isinstance(res[k], pd.DataFrame):
                df = res[k]
                break
        mig = None
        for k in ("migration", "migration_metrics", "outbreak_migration"):
            if k in res and isinstance(res[k], dict):
                mig = res[k]
                break
        if mig is None:
            mig = res
        assert df is not None or "summary" in res or "mean_risk_human" in res, (
            f"Unexpected run_what_if_scenario keys: {list(res.keys())}"
        )
        return df if df is not None else pd.DataFrame(), mig
    raise AssertionError(f"Unexpected return type from run_what_if_scenario: {type(res)}")


def _extract_mean_human_risk(res: Any) -> float:
    df, mig = _extract_what_if_parts(res)
    if not df.empty:
        for c in ("risk_human", "I_human", "risk_human_scenario"):
            if c in df.columns:
                return float(df[c].mean())
    if isinstance(res, dict):
        for container in (res, res.get("summary", {}), res.get("after", {}), res.get("scenario_summary", {})):
            if isinstance(container, dict):
                for k in ("mean_risk_human", "risk_human_mean", "mean_I_human", "risk_human"):
                    if k in container and container[k] is not None:
                        return float(container[k])
    raise AssertionError("Could not locate mean human risk in run_what_if_scenario output")


def _extract_centroid_shift_km(res: Any) -> float:
    _, mig = _extract_what_if_parts(res)
    candidates = [mig]
    if isinstance(mig, dict):
        for subk in ("overall", "composite", "centroid_shift", "summary"):
            if isinstance(mig.get(subk), dict):
                candidates.append(mig[subk])
    for d in candidates:
        if isinstance(d, dict):
            for k in ("centroid_shift_km", "shift_km", "distance_km", "overall_shift_km"):
                if k in d and d[k] is not None:
                    return float(d[k])
    raise AssertionError(f"Could not locate centroid shift km in migration metrics: {mig}")


def test_pillar5_what_if_mda_and_warming_migration() -> None:
    from src.forecast.scenario_simulator import run_what_if_scenario

    base_res = run_what_if_scenario(mda_coverage=0.0)
    mda_res = run_what_if_scenario(mda_coverage=0.8)
    human_base = _extract_mean_human_risk(base_res)
    human_mda = _extract_mean_human_risk(mda_res)
    assert human_mda < human_base, (
        f"Expected MDA coverage=0.8 to reduce human risk vs 0.0: base={human_base:.5f}, mda={human_mda:.5f}"
    )

    warm_res = run_what_if_scenario(delta_t_c=3.0)
    shift_km = _extract_centroid_shift_km(warm_res)
    assert np.isfinite(shift_km) and shift_km > 0.0, (
        f"Expected positive centroid shift under +3.0 C warming, got {shift_km}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 6: FastAPI Endpoints (TestClient) & Research Report
# ─────────────────────────────────────────────────────────────────────────────

def test_pillar6_fastapi_all_endpoints() -> None:
    from fastapi.testclient import TestClient
    from webapp.backend.main import app

    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body_h = r_health.json()
    assert body_h.get("status") == "ok"

    r_meta = client.get("/metadata")
    assert r_meta.status_code == 200
    meta = r_meta.json()
    assert "horizons" in meta or "horizons_days" in meta

    r_tam = client.get("/tambons?limit=5")
    assert r_tam.status_code == 200
    tam_body = r_tam.json()
    assert len(tam_body if isinstance(tam_body, list) else tam_body.get("tambons", tam_body.get("items", []))) <= 5

    r_ew = client.get("/forecast/early_warning?horizon_day=7&top_n=10")
    assert r_ew.status_code == 200

    r_scen = client.get("/forecast/scenario?scenario=SSP585&year=2070&top_n=10")
    assert r_scen.status_code == 200

    r_whatif = client.post(
        "/scenario/what_if",
        json={
            "delta_t_c": 2.0,
            "delta_rain_pct": 10.0,
            "water_index_mult": 1.1,
            "salinity_shift": 0.0,
            "ph_shift": 0.0,
            "landcover_shift": 0.0,
            "mda_coverage": 0.5,
            "base_scenario": "baseline",
            "base_year": 2020,
        },
    )
    assert r_whatif.status_code == 200

    r_mig = client.get("/migration/summary")
    assert r_mig.status_code == 200

    r_bm = client.get("/benchmark/models")
    assert r_bm.status_code == 200

    r_shap = client.get("/benchmark/shap")
    assert r_shap.status_code == 200

    r_alerts = client.get("/surveillance/alerts?horizon_day=7")
    assert r_alerts.status_code == 200

    r_hr = client.get("/station/hourly?station_id=KKU-MED-01&hours=24")
    assert r_hr.status_code == 200 and r_hr.json()["hours_returned"] == 24

    r_dy = client.get("/station/daily?province=Khon%20Kaen&days=30")
    assert r_dy.status_code == 200 and r_dy.json()["days"] >= 7

    r_tl_d = client.get("/simulation/timelapse?mode=daily")
    assert r_tl_d.status_code == 200 and len(r_tl_d.json()["frames"]) >= 10

    r_tl_c = client.get("/simulation/timelapse?mode=cmip6&scenario=SSP585")
    assert r_tl_c.status_code == 200 and len(r_tl_c.json()["frames"]) >= 8

    r_p84 = client.get("/cascap/project84")
    assert r_p84.status_code == 200 and r_p84.json()["summary"]["ov_tested"] > 400000

    r_ts = client.get("/api/training/status")
    assert r_ts.status_code == 200 and r_ts.json()["total_models"] == 10

    r_tc = client.get("/training-console")
    assert r_tc.status_code == 200 and "Training Telemetry Console" in r_tc.text

    r_tpl = client.get("/templates/list")
    assert r_tpl.status_code == 200 and r_tpl.json()["count"] == 4

    r_dl = client.get("/templates/download/Template_01_Snail_Field_Survey.xlsx")
    assert r_dl.status_code == 200 and len(r_dl.content) > 2000

    r_pol = client.get("/policy/status")
    assert r_pol.status_code == 200 and r_pol.json()["suppress_until_date"] == "2029-12-31"

    r_ret = client.get("/retrain/status")
    assert r_ret.status_code == 200 and "state" in r_ret.json()


def test_pillar6_research_report_exists_and_nonempty(paths_resolved: dict[str, Path]) -> None:
    report_path = paths_resolved["reports_dir"] / "OV_GeoAI_v3_Research_Report.md"
    assert report_path.exists(), f"Missing {report_path}"
    text = report_path.read_text(encoding="utf-8")
    assert len(text.strip()) > 500, f"Research report looks too short ({len(text)} chars)"


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 7: Config-Driven Surveillance Policy, Excel Templates & UI Hygiene
# ─────────────────────────────────────────────────────────────────────────────

def test_pillar7_config_surveillance_policy_and_surgical_poi_unlock() -> None:
    from datetime import date
    from src.utils.policy import apply_surveillance_policy, load_surveillance_policy

    pol = load_surveillance_policy()
    assert pol["regional_display_policy"]["suppress_until_date"] == "2029-12-31"
    assert pol["regional_display_policy"]["unlock_mode"] == "surgical_poi"

    sample = pd.DataFrame([
        {"province_en": "Khon Kaen", "tambon_en": "Nai Mueang", "region": "Northeast"},
        {"province_en": "Chiang Mai", "tambon_en": "Si Phum", "region": "North"},
        {"province_en": "Ranong", "tambon_en": "Nai Wong Tai", "region": "South"},
        {"province_en": "Phuket", "tambon_en": "Talat Yai", "region": "South"},
    ])

    # 1. Pre-2029-12-31 with no detected Southern POIs -> suppress South completely
    f_pre = apply_surveillance_policy(
        sample,
        as_of_date=date(2026, 12, 11),
        detected_pois={"provinces": [], "tambons": [], "events": []},
    )
    assert set(f_pre["region"]) == {"Northeast", "North"}
    assert len(f_pre) == 2

    # 2. Pre-2029-12-31 with confirmed POI in Ranong / Nai Wong Tai -> Surgical POI Unlock ONLY that tambon
    f_poi = apply_surveillance_policy(
        sample,
        as_of_date=date(2026, 12, 11),
        detected_pois={
            "provinces": ["Ranong"],
            "tambons": ["ranong|nai wong tai"],
            "events": [{"province_en": "Ranong", "tambon_en": "Nai Wong Tai", "positive_count": 2}],
        },
    )
    assert set(f_poi["province_en"]) == {"Khon Kaen", "Chiang Mai", "Ranong"}
    assert "Phuket" not in set(f_poi["province_en"])

    # 3. Post-2029-12-31 -> suppression period lifted
    f_post = apply_surveillance_policy(
        sample,
        as_of_date=date(2030, 1, 1),
        detected_pois={"provinces": [], "tambons": [], "events": []},
    )
    assert len(f_post) == 4


def test_pillar7_excel_templates_and_upload_validator() -> None:
    from src.data.ingestion import read_uploaded_table, validate_survey_dataframe
    from src.data.templates import TEMPLATE_SPECS

    tpl_dir = PROJECT_ROOT / "templates"
    for data_type, spec in TEMPLATE_SPECS.items():
        p = tpl_dir / spec["filename"]
        assert p.exists(), f"Missing generated Excel template: {p}"
        df = read_uploaded_table(p, filename=p.name)
        val = validate_survey_dataframe(df, data_type)
        assert val["ok"] is True, f"Template {p.name} failed validation: {val['errors']}"
        assert len(val["cleaned_df"]) >= 1


def test_pillar7_no_south_filter_in_frontend_ui() -> None:
    app_py = PROJECT_ROOT / "src" / "webapp" / "frontend" / "app.py"
    src_text = app_py.read_text(encoding="utf-8")
    forbidden = [
        "exclude_south_nonendemic",
        "South Filter",
        "Southern Thailand",
        "Exclude non-endemic South",
    ]
    for token in forbidden:
        assert token not in src_text, f"Found forbidden South-filter UI token '{token}' in app.py"


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 8: Free Thailand Basemaps, WorldClim GeoTIFF/GPKG & Terminal Console
# ─────────────────────────────────────────────────────────────────────────────

def test_pillar8_zero_carto_free_thailand_basemaps() -> None:
    zm_txt = (PROJECT_ROOT / "src" / "webapp" / "frontend" / "zoom_map.py").read_text(encoding="utf-8")
    app_txt = (PROJECT_ROOT / "src" / "webapp" / "frontend" / "app.py").read_text(encoding="utf-8")
    for bad in ("cartocdn.com", "carto-positron", "carto-darkmatter"):
        assert bad not in zm_txt, f"Found API-key-gated CARTO reference '{bad}' in zoom_map.py"
        assert bad not in app_txt, f"Found API-key-gated CARTO reference '{bad}' in app.py"
    assert "server.arcgisonline.com" in zm_txt
    assert "tile.openstreetmap.org" in zm_txt


def test_pillar8_geotiff_actual_operational_cmip6_and_bundle() -> None:
    import io
    import tempfile
    import zipfile
    import geopandas as gpd
    from rasterio.io import MemoryFile
    from src.data.geotiff_exporter import export_geopackage_bytes, export_geotiff_bytes

    # 1. Actual Baseline (Polygon rasterization)
    r_act = export_geotiff_bytes(dataset="actual", variable="actual_p84_ov_prev", resolution="2.5m", method="polygon")
    with MemoryFile(r_act["bytes"]) as mf:
        with mf.open() as ds:
            assert str(ds.crs) == "EPSG:4326"
            assert ds.dtypes[0] == "float32"
            assert ds.nodata == -9999.0
            arr = ds.read(1)
            valid = arr[arr != ds.nodata]
            assert len(valid) > 1000 and float(valid.min()) >= 0.0 and float(valid.max()) <= 1.0

    # 2. Operational Forecast (Smooth continuous surface)
    r_op = export_geotiff_bytes(dataset="operational", horizon_day=7, variable="composite_risk", resolution="2.5m", method="smooth")
    with MemoryFile(r_op["bytes"]) as mf:
        with mf.open() as ds:
            arr = ds.read(1)
            valid = arr[arr != ds.nodata]
            assert len(valid) > 1000 and np.isfinite(valid).all()

    # 3. CMIP6 Multi-Band Stack + Styled GIS Bundle (.zip with .tif + .qml + .clr + .aux.xml)
    r_zip = export_geotiff_bytes(
        dataset="cmip6", scenario="SSP585", year=2050, variable="multi_band_stack",
        resolution="2.5m", method="polygon", bundle_zip=True,
    )
    with zipfile.ZipFile(io.BytesIO(r_zip["bytes"]), "r") as zf:
        names = zf.namelist()
        assert any(n.endswith(".tif") for n in names)
        assert any(n.endswith(".qml") for n in names)
        assert any(n.endswith(".clr") for n in names)
        assert any(n.endswith(".tif.aux.xml") for n in names)
        tif_member = next(n for n in names if n.endswith(".tif"))
        with MemoryFile(zf.read(tif_member)) as mf:
            with mf.open() as ds:
                assert ds.count == 6 and str(ds.crs) == "EPSG:4326"

    # 4. GeoPackage Vector Export (.gpkg)
    r_gpkg = export_geopackage_bytes(dataset="cmip6", scenario="SSP585", year=2050)
    with tempfile.TemporaryDirectory() as td:
        gp = Path(td) / r_gpkg["filename"]
        gp.write_bytes(r_gpkg["bytes"])
        gdf = gpd.read_file(gp)
        assert len(gdf) > 4000
        assert str(gdf.crs) == "EPSG:4326"
        assert "composite_risk" in gdf.columns


def test_pillar8_fastapi_gis_export_and_terminal_console() -> None:
    from fastapi.testclient import TestClient
    from webapp.backend.main import app

    client = TestClient(app)

    r_cat = client.get("/export/catalog")
    assert r_cat.status_code == 200 and "cmip6" in r_cat.json()["datasets"]

    r_tif = client.get("/export/geotiff?dataset=cmip6&scenario=SSP585&year=2050&variable=composite_risk&resolution=2.5m&method=polygon")
    assert r_tif.status_code == 200 and len(r_tif.content) > 5000

    r_zip = client.get("/export/geotiff?dataset=actual&variable=actual_p84_ov_prev&resolution=2.5m&bundle=true")
    assert r_zip.status_code == 200 and r_zip.headers["content-type"] == "application/zip"

    r_gpkg = client.get("/export/geopackage?dataset=operational&horizon_day=7")
    assert r_gpkg.status_code == 200 and len(r_gpkg.content) > 100000

    r_ts = client.get("/api/training/status")
    assert r_ts.status_code == 200
    ts_j = r_ts.json()
    assert "host" in ts_j and "hostname" in ts_j["host"]
    assert all("artifact_folder" in m and "artifact_size_human" in m for m in ts_j["models"])

    r_tc = client.get("/training-console")
    assert r_tc.status_code == 200
    assert "background:#000000" in r_tc.text
    assert "ARTIFACT FOLDER / FILE" in r_tc.text
    assert (PROJECT_ROOT / "deploy" / "dgx_spark_setup.sh").exists()


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 9: Live Weather Schema (`hourly_ov_risk`) & Genuine 10-Model Inference
# ─────────────────────────────────────────────────────────────────────────────

def test_pillar9_live_hourly_schema_includes_hourly_ov_risk() -> None:
    from src.data.live_weather import fetch_live_kku_hourly, get_weather_api_status

    st_info = get_weather_api_status()
    assert "configured" in st_info and "cache_ttl_seconds" in st_info

    kh = fetch_live_kku_hourly(force_refresh=False)
    assert not kh.empty
    for col in ("temp_c", "rh_pct", "pressure_hpa", "cercarial_shedding_index", "hourly_ov_risk"):
        assert col in kh.columns, f"Missing required hourly telemetry column '{col}'"
    assert kh["hourly_ov_risk"].between(0.0, 1.0).all()


def test_pillar9_genuine_10_model_live_inference_weather_sensitivity(paths_resolved: dict[str, Path]) -> None:
    from src.forecast.model_selector import compute_all_model_risks
    from src.utils.policy import apply_surveillance_policy

    ew = apply_surveillance_policy(
        pd.read_parquet(paths_resolved["data_forecasts"] / "early_warning_tambon_all_horizons.parquet")
    )
    s7 = ew[ew["horizon_day"] == 7].head(200).copy()
    provs = s7["province_en"].unique().tolist()
    wx_base = pd.DataFrame({
        "province_en": provs,
        "actual_temp_c": 26.5,
        "actual_rh_pct": 78.0,
        "actual_rain_mm": 0.5,
        "actual_pressure_hpa": 1013.0,
        "actual_wind_ms": 1.8,
    })
    wx_hot = wx_base.copy()
    wx_hot["actual_temp_c"] = 33.5

    out_base = compute_all_model_risks(s7, 7, live_prov_wx=wx_base, include_rf=False)
    out_hot = compute_all_model_risks(s7, 7, live_prov_wx=wx_hot, include_rf=False)

    for m in EXPECTED_MODELS:
        col = f"pred_{m}"
        assert col in out_base.columns, f"Missing live prediction column {col}"
        assert out_base[col].between(0.0, 1.0).all()

    # Genuine trained models must respond measurably to +7 C live weather shift
    delta_m5 = float((out_hot["pred_M5_PI_GeoAI_Ensemble"] - out_base["pred_M5_PI_GeoAI_Ensemble"]).abs().mean())
    delta_m4 = float((out_hot["pred_M4_RiverBasin_STGNN"] - out_base["pred_M4_RiverBasin_STGNN"]).abs().mean())
    delta_m0 = float((out_hot["pred_M0_CoupledODE"] - out_base["pred_M0_CoupledODE"]).abs().mean())
    assert delta_m5 > 0.002 and delta_m4 > 0.005 and delta_m0 > 0.01, (
        f"Expected live weather sensitivity: dM5={delta_m5}, dM4={delta_m4}, dM0={delta_m0}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 10: Sidebar Nav Redesign, Tambon POI Focus & Dissertation Narratives
# ─────────────────────────────────────────────────────────────────────────────

def test_pillar10_dissertation_narratives_bilingual_complete() -> None:
    from src.reports.figure_narratives import (
        build_manuscript_companion_md,
        build_manuscript_companion_tex,
        get_all_narratives,
    )

    narrs = get_all_narratives()
    expected_figs = [f"Fig0{i}_" for i in range(1, 9)]
    expected_tabs = [f"Table{i}_" for i in range(1, 9)]
    for pref in expected_figs + expected_tabs:
        matches = [k for k in narrs if k.startswith(pref)]
        assert len(matches) == 1, f"Missing narrative for prefix {pref}"
        entry = narrs[matches[0]]
        for lang in ("en", "th"):
            for sec in ("caption", "results", "discussion", "conclusions"):
                assert len(entry[lang][sec].strip()) > 30, f"Short/missing {matches[0]}[{lang}][{sec}]"

    md_en = build_manuscript_companion_md("en")
    md_th = build_manuscript_companion_md("th")
    tex_en = build_manuscript_companion_tex("en")
    assert "Results" in md_en and "Discussion" in md_en and "Conclusions" in md_en
    assert "ผลการศึกษา" in md_th and "การอภิปรายผล" in md_th
    assert "\\section{Results, Discussion, and Conclusions}" in tex_en


def test_pillar10_sidebar_nav_and_poi_focus_mode() -> None:
    app_txt = (PROJECT_ROOT / "src" / "webapp" / "frontend" / "app.py").read_text(encoding="utf-8")
    zm_txt = (PROJECT_ROOT / "src" / "webapp" / "frontend" / "zoom_map.py").read_text(encoding="utf-8")

    # No overflowing horizontal 9-tab st.tabs bar
    assert "st.tabs(" not in app_txt, "Expected Sidebar Navigation instead of overflowing st.tabs()"
    assert "NAV_GROUPS" in app_txt and "poi_filter_province" in app_txt
    assert 'not p.stem.startswith("Fig09")' in app_txt
    assert 'not p.stem.startswith("Table9")' in app_txt

    # Tambon POI Focus Mode with fitBounds in zoom_map.py
    assert "poi_focus_mode" in zm_txt and "fitPoiBounds" in zm_txt and "fitBounds" in zm_txt


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 11: Unified Production SSOT Parity (Dashboard == FastAPI == GeoTIFF)
#            & Continuous Past (Actual) | NOW | Future (Prediction) Timelines
# ─────────────────────────────────────────────────────────────────────────────

def test_pillar11_production_ssot_cross_system_parity() -> None:
    from fastapi.testclient import TestClient
    from src.data.geotiff_exporter import export_geotiff_bytes
    from src.forecast.live_unified_engine import get_live_horizon_snapshot
    from src.webapp.frontend.zoom_map import _prep_layers
    from webapp.backend.main import app

    client = TestClient(app)

    # 1. SSOT Snapshot (Dashboard source)
    ssot_df, live_wx = get_live_horizon_snapshot(
        horizon_day=7,
        active_model="M5_PI_GeoAI_Ensemble",
        compare_models=["M5_PI_GeoAI_Ensemble", "M1_SpatialGAM", "M4_RiverBasin_STGNN", "M2a_LightGBM"],
    )
    assert not ssot_df.empty
    ssot_mean = float(ssot_df["active_risk"].mean())
    ssot_top_tid = str(ssot_df.sort_values("active_risk", ascending=False).iloc[0]["tambon_id"])

    # 2. FastAPI /forecast/early_warning must match SSOT numerically!
    r_ew = client.get("/forecast/early_warning?horizon_day=7&model=M5_PI_GeoAI_Ensemble&top_n=20")
    assert r_ew.status_code == 200
    ew_json = r_ew.json()
    assert abs(float(ew_json["mean_composite_risk"]) - ssot_mean) < 1e-4, (
        f"SSOT vs FastAPI mismatch: ssot={ssot_mean:.6f}, api={ew_json['mean_composite_risk']}"
    )
    assert str(ew_json["records"][0]["tambon_id"]) == ssot_top_tid

    # 3. FastAPI /surveillance/alerts must also match SSOT elevated count!
    r_al = client.get("/surveillance/alerts?horizon_day=7&model=M5_PI_GeoAI_Ensemble&min_level=Warning")
    assert r_al.status_code == 200
    al_json = r_al.json()
    expected_elev = int(ssot_df["active_alert"].isin(["Warning", "Critical Alert"]).sum())
    assert int(al_json["total_alerts"]) == expected_elev

    # 4. GeoTIFF operational raster must pull from the exact same SSOT model & horizon!
    tif_res = export_geotiff_bytes(
        dataset="operational",
        horizon_day=7,
        model="M5_PI_GeoAI_Ensemble",
        variable="composite_risk",
        resolution="2.5m",
        method="polygon",
        bundle_zip=False,
    )
    tif_mean = float(tif_res["metadata"]["band_stats"][0]["mean"])
    assert abs(tif_mean - ssot_mean) < 0.06, f"GeoTIFF raster mean {tif_mean:.4f} drifted from SSOT {ssot_mean:.4f}"

    # 5. Dynamic extra-model parity: switching to M2a_LightGBM updates SSOT, API & Zoom Map layers!
    ssot_lgb, _ = get_live_horizon_snapshot(horizon_day=7, active_model="M2a_LightGBM")
    r_lgb = client.get("/forecast/early_warning?horizon_day=7&model=M2a_LightGBM&top_n=5")
    assert r_lgb.status_code == 200
    assert abs(float(r_lgb.json()["mean_composite_risk"]) - float(ssot_lgb["active_risk"].mean())) < 1e-4

    provs, dists, tams, cmp_names = _prep_layers(
        ssot_df.head(120),
        prov_actual_weather=live_wx,
        active_model="M5_PI_GeoAI_Ensemble",
        compare_models=["M5_PI_GeoAI_Ensemble", "M1_SpatialGAM", "M4_RiverBasin_STGNN", "M2a_LightGBM"],
    )
    assert len(cmp_names) == 4 and "M2a_LightGBM" in cmp_names
    assert len(provs[0]["mv"]) == 4 and len(tams[0]["mv"]) == 4


def test_pillar11_past_actual_now_future_prediction_continuity() -> None:
    from fastapi.testclient import TestClient
    from src.data.live_weather import fetch_live_kku_hourly
    from src.forecast.live_unified_engine import get_live_daily_province_series
    from webapp.backend.main import app

    client = TestClient(app)

    # 1. Hourly Past Actual | NOW | Future Prediction
    kh = fetch_live_kku_hourly(force_refresh=False, include_forecast_hours=24)
    assert "data_phase" in kh.columns
    phases_h = set(kh["data_phase"].unique())
    assert {"Actual", "Prediction"}.issubset(phases_h), f"Missing hourly phases: {phases_h}"

    r_hr = client.get("/station/hourly?station_id=KKU-MED-01&hours=24&include_forecast=true")
    assert r_hr.status_code == 200
    hr_rows = r_hr.json()["records"]
    assert {"Actual", "Prediction"}.issubset({r["data_phase"] for r in hr_rows})

    # 2. Daily Past Actual (-14..0d) | TODAY | Future Multi-Model Predictions (Top-3 + Extra #4)
    models_4 = ["M5_PI_GeoAI_Ensemble", "M1_SpatialGAM", "M4_RiverBasin_STGNN", "M2a_LightGBM"]
    dw = get_live_daily_province_series("Khon Kaen", past_days=14, forecast_days=14, compare_models=models_4)
    assert not dw.empty
    assert {"Actual", "Prediction"}.issubset(set(dw["data_phase"].unique()))
    for mn in models_4:
        col = f"pred_{mn}"
        assert col in dw.columns
        pred_vals = dw.loc[dw["horizon_day"] >= 0, col].dropna()
        assert len(pred_vals) >= 14 and pred_vals.between(0.0, 1.0).all()

    r_dy = client.get("/station/daily?province=Khon%20Kaen&days=14&include_past=true")
    assert r_dy.status_code == 200
    dy_rows = r_dy.json()["daily_weather"]
    assert {"Actual", "Prediction"}.issubset({r["data_phase"] for r in dy_rows})
