"""
OV-GeoAI-v3 Publication & Dissertation Assets Generator (300-600 DPI Figures + CSV/LaTeX Tables)
================================================================================================
Generates all publication-ready figures (PNG + PDF/SVG) and LaTeX/CSV tables for
dissertation chapters and journal manuscripts (PLOS NTDs, Lancet Planetary Health, MEE).

Supports dynamic regeneration for custom reference dates, horizons, climate scenarios,
What-If perturbations, or user-uploaded weather/survey CSVs directly from the Streamlit app.

CLI:
    python -m src.reports.dissertation_figures [--dpi 300] [--scenario SSP585]
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_PROJ_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from src.utils.config import load_paths  # noqa: E402

MODEL_SHORT_LABELS: dict[str, str] = {
    "M0_CoupledODE": "M0: Coupled 5-Host ODE",
    "M1_SpatialGAM": "M1: Spatial GAM",
    "M2a_LightGBM": "M2: LightGBM",
    "M2b_XGBoost": "M3: XGBoost",
    "M2c_CatBoost": "M4: CatBoost",
    "M2d_RandomForest": "M5: Random Forest",
    "M3a_BiLSTM_Attn": "M6: BiLSTM-Attn",
    "M3b_DilatedTCN_Transformer": "M7: TCN-Transformer",
    "M4_RiverBasin_STGNN": "M8: River-Basin ST-GNN",
    "M5_PI_GeoAI_Ensemble": "M9: PI-GeoAI Ensemble",
}

FAMILY_COLORS: dict[str, str] = {
    "F0_Mechanistic": "#64748b",
    "F1_Statistical_GAM": "#8b5cf6",
    "F2_GBDT": "#0284c7",
    "F2b_Bagging_RF": "#0ea5e9",
    "F3_DeepSequence": "#f59e0b",
    "F4_SpatiotemporalGNN": "#10b981",
    "F5_PhysicsInformed_Ensemble": "#e11d48",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
})


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 300) -> dict[str, str]:
    png_p = out_dir / f"{stem}.png"
    pdf_p = out_dir / f"{stem}.pdf"
    fig.savefig(png_p, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    return {"name": stem, "png": str(png_p), "pdf": str(pdf_p)}


def _df_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    align = "l" + "r" * (len(cols) - 1)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{align}}}",
        r"\hline",
        " & ".join(str(c).replace("_", r"\_") for c in cols) + r" \\",
        r"\hline",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append(f"{v:.4f}" if np.isfinite(v) else "--")
            else:
                vals.append(str(v).replace("_", r"\_").replace("%", r"\%"))
        lines.append(" & ".join(vals) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def generate_all_dissertation_assets(
    dpi: int = 300,
    ref_date: Optional[str] = None,
    scenario: str = "SSP585",
    what_if_delta_t: float = 2.5,
    what_if_mda: float = 0.5,
    custom_weather_df: Optional[pd.DataFrame] = None,
    horizons_map: tuple[int, int, int, int] = (7, 30, 90, 180),
) -> dict[str, Any]:
    """
    Generate all 8 publication figures (PNG + PDF) and 8 tables (CSV + LaTeX .tex)
    plus a downloadable ZIP archive in `reports/dissertation_assets/`.
    """
    paths = load_paths()["resolved"]
    assets_root = Path(paths["reports_dir"]) / "dissertation_assets"
    fig_dir = assets_root / "figures"
    tab_dir = assets_root / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    date_tag = ref_date or datetime.now().strftime("%Y-%m-%d")
    generated_figs: list[dict[str, str]] = []
    generated_tabs: list[dict[str, str]] = []

    met_dir = Path(paths["models_metrics"])
    fc_dir = Path(paths["data_forecasts"])
    proc_dir = Path(paths["data_processed"])

    # Load all core datasets
    lab_params = json.loads(Path(paths["lab_thermal_params"]).read_text(encoding="utf-8")) if Path(paths["lab_thermal_params"]).exists() else {}
    tambon_df = pd.read_parquet(paths["tambon_static"]) if Path(paths["tambon_static"]).exists() else pd.DataFrame()
    sdm_df = pd.read_parquet(paths["tambon_snail_sdm"]) if Path(paths["tambon_snail_sdm"]).exists() else pd.DataFrame()
    ew_df = pd.read_parquet(fc_dir / "early_warning_tambon_all_horizons.parquet") if (fc_dir / "early_warning_tambon_all_horizons.parquet").exists() else pd.DataFrame()
    cmip6_df = pd.read_parquet(fc_dir / "cmip6_tambon_risk_projections.parquet") if (fc_dir / "cmip6_tambon_risk_projections.parquet").exists() else pd.DataFrame()
    mig_df = pd.read_csv(fc_dir / "migration_summary_cmip6.csv") if (fc_dir / "migration_summary_cmip6.csv").exists() else pd.DataFrame()
    hourly_df = pd.read_parquet(proc_dir / "kku_station_hourly.parquet") if (proc_dir / "kku_station_hourly.parquet").exists() else pd.DataFrame()
    if custom_weather_df is not None and not custom_weather_df.empty:
        hourly_df = custom_weather_df.copy()

    bench_sum = pd.read_csv(met_dir / "benchmark_summary.csv") if (met_dir / "benchmark_summary.csv").exists() else pd.DataFrame()
    bench_h = pd.read_csv(met_dir / "benchmark_by_horizon.csv") if (met_dir / "benchmark_by_horizon.csv").exists() else pd.DataFrame()
    fried_df = pd.read_csv(met_dir / "friedman_ranks.csv") if (met_dir / "friedman_ranks.csv").exists() else pd.DataFrame()
    dm_df = pd.read_csv(met_dir / "diebold_mariano_pvalues.csv") if (met_dir / "diebold_mariano_pvalues.csv").exists() else pd.DataFrame()
    shap_df = pd.read_csv(met_dir / "shap_importance.csv") if (met_dir / "shap_importance.csv").exists() else pd.DataFrame()
    spcv_df = pd.read_csv(met_dir / "spatial_block_cv.csv") if (met_dir / "spatial_block_cv.csv").exists() else pd.DataFrame()
    lab_csv = pd.read_csv(met_dir / "lab_calibration_summary.csv") if (met_dir / "lab_calibration_summary.csv").exists() else pd.DataFrame()

    # ── Fig 01: Lab Thermal Calibration (4-Panel) ────────────────────────────
    if lab_params:
        T_grid = np.linspace(14.0, 42.0, 200)
        mu_cfg = lab_params.get("mu_s", {})
        a_mu = float(mu_cfg.get("a", 0.00107))
        b_mu = float(mu_cfg.get("b", 0.4269))
        t_ref = float(mu_cfg.get("T_ref", 28.0))
        mu_s_curve = a_mu * np.exp(np.clip(b_mu * (T_grid - t_ref), -8, 6))

        aest_cfg = lab_params.get("aestivation_air", lab_params.get("aestivation", {}))
        t50_hi = float(aest_cfg.get("T50_high", 30.07))
        k_hi = float(aest_cfg.get("k_high", 0.55))
        t50_lo = float(aest_cfg.get("T50_low", 20.05))
        k_lo = float(aest_cfg.get("k_low", 0.55))
        aest_hi = 1.0 / (1.0 + np.exp(-k_hi * (T_grid - t50_hi)))
        aest_lo = 1.0 / (1.0 + np.exp(k_lo * (T_grid - t50_lo)))
        aest_tot = np.clip(np.maximum(aest_hi, aest_lo), 0, 1)

        bsf = lab_params.get("beta_sf", {})
        k_b = float(bsf.get("k", 5.258e-5))
        t0_b = float(bsf.get("T0", 15.09))
        tm_b = float(bsf.get("Tm", 44.0))
        beta_sf_c = np.where((T_grid > t0_b) & (T_grid < tm_b), k_b * T_grid * (T_grid - t0_b) * np.sqrt(np.maximum(tm_b - T_grid, 0)), 0.0)

        muf = lab_params.get("mu_f_lab", {})
        mu_min = float(muf.get("mu_min", 0.0913))
        t_opt_f = float(muf.get("T_opt", 26.61))
        c_f = float(muf.get("c_quad", 0.0022))
        mu_f_c = mu_min + c_f * (T_grid - t_opt_f) ** 2

        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
        axes[0, 0].plot(T_grid, mu_s_curve, color="#e11d48", lw=2.4)
        axes[0, 0].set_title(f"(A) Snail Daily Mortality $\\mu_s(T)$ (Survival-Fitted, $R^2$={mu_cfg.get('R2', 0.961):.3f})")
        axes[0, 0].set_xlabel("Temperature (°C)")
        axes[0, 0].set_ylabel("Mortality Rate (day⁻¹)")
        axes[0, 0].set_ylim(0, min(0.5, float(np.percentile(mu_s_curve, 90))))
        axes[0, 0].grid(alpha=0.25)

        axes[0, 1].plot(T_grid, aest_tot * 100, color="#d97706", lw=2.4, label="Total Aestivation/Torpor")
        axes[0, 1].plot(T_grid, (1 - aest_tot) * 100, color="#059669", lw=2.2, ls="--", label="Active Snail Fraction")
        axes[0, 1].axvline(t50_hi, color="#e11d48", ls=":", lw=1.4, label=f"Heat $T_{{50}}$={t50_hi:.1f}°C")
        axes[0, 1].axvline(t50_lo, color="#0284c7", ls=":", lw=1.4, label=f"Cold $T_{{50}}$={t50_lo:.1f}°C")
        axes[0, 1].set_title("(B) Dual-Branch Bithynia Aestivation & Activity Curve")
        axes[0, 1].set_xlabel("Temperature (°C)")
        axes[0, 1].set_ylabel("Snail Population (%)")
        axes[0, 1].legend(fontsize=8)
        axes[0, 1].grid(alpha=0.25)

        axes[1, 0].plot(T_grid, beta_sf_c, color="#0284c7", lw=2.4)
        axes[1, 0].set_title(f"(C) Snail-to-Cyprinid Fish Infection $\\beta_{{sf}}(T)$ (Brière, $R^2$={bsf.get('R2', 0.621):.3f})")
        axes[1, 0].set_xlabel("Water Temperature (°C)")
        axes[1, 0].set_ylabel("Transmission Rate $\\beta_{sf}$")
        axes[1, 0].grid(alpha=0.25)

        axes[1, 1].plot(T_grid, mu_f_c, color="#7c3aed", lw=2.4)
        axes[1, 1].axvline(t_opt_f, color="#059669", ls="--", lw=1.4, label=f"Optimal $T_{{opt}}$={t_opt_f:.1f}°C")
        axes[1, 1].set_title(f"(D) Cyprinid Fish Thermal Stress Mortality $\\mu_f(T)$ ($R^2$={muf.get('R2', 0.996):.3f})")
        axes[1, 1].set_xlabel("Water Temperature (°C)")
        axes[1, 1].set_ylabel("Lab Mortality Index (day⁻¹)")
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(alpha=0.25)

        fig.suptitle(f"OV-GeoAI-v3 Laboratory Thermal Calibration Curves (Generated {date_tag})", fontsize=12.5, fontweight="bold", y=1.01)
        fig.tight_layout()
        generated_figs.append(_save_fig(fig, fig_dir, "Fig01_Lab_Thermal_Calibration_4panel", dpi=dpi))

    # ── Fig 02: 3-Species SDM Across 5,926 Tambons ───────────────────────────
    if not tambon_df.empty and not sdm_df.empty:
        m_sdm = tambon_df[["tambon_id", "lat", "lon", "region"]].merge(sdm_df, on="tambon_id", how="inner")
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 6.2))
        specs = [
            ("H_Bsg", "(A) B. siamensis goniomphalos (Bs.g.)\nPrimary Northeast / Mekong Vector", "YlOrRd"),
            ("H_Bf", "(B) Bithynia funiculata (B.f.)\nNorthern Highland Stream Vector", "viridis"),
            ("H_Bss", "(C) B. siamensis siamensis (Bs.s.)\nCentral / Southern Wetland Vector", "plasma"),
        ]
        for ax, (col, title, cmap) in zip(axes, specs):
            sc = ax.scatter(m_sdm["lon"], m_sdm["lat"], c=m_sdm[col], cmap=cmap, vmin=0, vmax=1, s=3.2, alpha=0.85, rasterized=True)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Longitude (°E)")
            ax.set_ylabel("Latitude (°N)")
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.2)
            plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.03, label="Habitat Suitability [0–1]")
        fig.suptitle(f"Hybrid 3-Species Bithynia Habitat Suitability Across 5,926 Thai Tambons ({date_tag})", fontsize=12.5, fontweight="bold", y=1.02)
        fig.tight_layout()
        generated_figs.append(_save_fig(fig, fig_dir, "Fig02_Three_Species_SDM_Thailand_3panel", dpi=dpi))

    # ── Fig 03: Multi-Horizon Early Warning Maps (4 Selected Horizons) ───────
    if not ew_df.empty:
        fig, axes = plt.subplots(1, 4, figsize=(16.5, 5.8))
        avail_h = sorted(ew_df["horizon_day"].unique().tolist())
        for ax, h_req in zip(axes, horizons_map):
            h_use = h_req if h_req in avail_h else min(avail_h, key=lambda x: abs(x - h_req))
            sub = ew_df[ew_df["horizon_day"] == h_use]
            sc = ax.scatter(sub["lon"], sub["lat"], c=sub["composite_risk"], cmap="RdYlGn_r", vmin=0.42, vmax=0.68, s=2.6, alpha=0.88, rasterized=True)
            n_crit = int((sub["alert_level"] == "Critical Alert").sum())
            ax.set_title(f"Day +{h_use} Forecast\nCritical: {n_crit:,} Tambons", fontsize=10)
            ax.set_xlabel("Longitude (°E)")
            ax.set_ylabel("Latitude (°N)")
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.2)
        cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.018, pad=0.02)
        cbar.set_label("Composite OV Bio-Risk Index [0–1]")
        fig.suptitle(f"National Tambon-Level Multi-Horizon OV Early Warning Maps (5,926 Tambons · Ref: {date_tag})", fontsize=12.5, fontweight="bold", y=1.03)
        generated_figs.append(_save_fig(fig, fig_dir, "Fig03_Early_Warning_MultiHorizon_4panel", dpi=dpi))

    # ── Fig 04: 10-Model Comparative Benchmark (4-Panel Publication Figure) ──
    if not bench_sum.empty:
        bs = bench_sum.copy()
        bs["label"] = bs["model"].map(lambda m: MODEL_SHORT_LABELS.get(m, m))
        bs["color"] = bs["family"].map(lambda f: FAMILY_COLORS.get(f, "#334155"))
        bs_ai = bs[bs["model"] != "M0_CoupledODE"].sort_values("RMSE", ascending=True)

        fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8))

        # (A) RMSE across 9 AI Models + inset note for M0 ODE
        ax = axes[0, 0]
        ax.barh(bs_ai["label"][::-1], bs_ai["RMSE"][::-1], color=bs_ai["color"][::-1], edgecolor="#0f172a", linewidth=0.5)
        for idx, (_, r) in enumerate(bs_ai[::-1].iterrows()):
            ax.text(r["RMSE"] + 0.0002, idx, f"{r['RMSE']:.5f} (R²={r['R2']:.3f})", va="center", fontsize=8)
        m0_r = bs[bs["model"] == "M0_CoupledODE"]
        m0_txt = f"Physics Baseline M0_CoupledODE RMSE = {float(m0_r['RMSE'].iloc[0]):.4f}" if not m0_r.empty else ""
        ax.set_title(f"(A) 10-Model Point Accuracy — Test RMSE (Lower is Better)\n[{m0_txt}]")
        ax.set_xlabel("Root Mean Squared Error (RMSE)")
        ax.set_xlim(0, float(bs_ai["RMSE"].max()) * 1.38)
        ax.grid(axis="x", alpha=0.25)

        # (B) High-Risk Alert Detection: AUROC & F1 across ALL 10 Models
        ax = axes[0, 1]
        bs_all_auroc = bs.sort_values("AUROC_HighRisk", ascending=True)
        y_pos = np.arange(len(bs_all_auroc))
        ax.barh(y_pos - 0.18, bs_all_auroc["AUROC_HighRisk"], height=0.35, color="#0284c7", label="AUROC (High Risk)")
        ax.barh(y_pos + 0.18, bs_all_auroc["F1_HighRisk"], height=0.35, color="#e11d48", label="F1 Score")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(bs_all_auroc["label"], fontsize=8.5)
        ax.set_xlim(0.60, 1.02)
        ax.set_title("(B) High-Risk Outbreak Classification (All 10 Models)")
        ax.set_xlabel("Score [0–1]")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(axis="x", alpha=0.25)

        # (C) Multi-Horizon RMSE Curves (1-180 days)
        ax = axes[1, 0]
        if not bench_h.empty:
            for m in bs_ai["model"].tolist():
                sub_m = bench_h[bench_h["model"] == m].sort_values("horizon_days")
                lw = 2.6 if m in ("M2b_XGBoost", "M5_PI_GeoAI_Ensemble", "M4_RiverBasin_STGNN") else 1.4
                ax.plot(sub_m["horizon_days"], sub_m["RMSE"], marker="o", ms=3.5, lw=lw, label=MODEL_SHORT_LABELS.get(m, m))
        ax.set_title("(C) Multi-Horizon RMSE Degradation (Day +1 to +180)")
        ax.set_xlabel("Forecast Horizon (Days Ahead)")
        ax.set_ylabel("Test RMSE")
        ax.legend(fontsize=7.3, ncol=2)
        ax.grid(alpha=0.25)

        # (D) Probabilistic Calibration: Pinball Loss vs PICP 90%
        ax = axes[1, 1]
        for _, r in bs_ai.iterrows():
            ax.scatter(r["PICP_90"] * 100.0, r["Pinball_Loss_90"], s=110, color=r["color"], edgecolor="#0f172a", zorder=4)
            ax.annotate(r["label"].split(":")[0], (r["PICP_90"] * 100.0 + 0.18, r["Pinball_Loss_90"]), fontsize=8.5, fontweight="bold")
        ax.axvline(90.0, color="#059669", ls="--", lw=1.6, label="Target 90% Conformal Coverage")
        ax.set_title("(D) Conformal Uncertainty Calibration (Lower-Left Near 90% is Optimal)")
        ax.set_xlabel("Empirical 90% Interval Coverage — PICP (%)")
        ax.set_ylabel("90% Pinball Loss (Lower is Better)")
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.25)

        fig.suptitle(f"OV-GeoAI-v3 Comprehensive 10-Model Comparative Benchmark (Leakage-Free Test Split · {date_tag})", fontsize=13, fontweight="bold", y=1.01)
        fig.tight_layout()
        generated_figs.append(_save_fig(fig, fig_dir, "Fig04_10Model_Benchmark_Comparison_4panel", dpi=dpi))

    # ── Fig 05: Friedman Ranks, Diebold-Mariano 10x10 & TreeSHAP ─────────────
    if not fried_df.empty and not dm_df.empty and not shap_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8))

        # (A) Friedman Ranks + Nemenyi CD
        fr = fried_df.sort_values("avg_rank", ascending=True)
        cd = float(fr["nemenyi_CD_005"].iloc[0]) if "nemenyi_CD_005" in fr.columns else 1.6
        labels_f = [MODEL_SHORT_LABELS.get(m, m) for m in fr["model"]]
        axes[0].barh(labels_f[::-1], fr["avg_rank"][::-1], color="#0284c7", edgecolor="#0f172a", lw=0.5)
        axes[0].axvline(float(fr["avg_rank"].iloc[0]) + cd, color="#e11d48", ls="--", lw=1.5, label=f"Best + Nemenyi CD ({cd:.2f})")
        axes[0].set_title(f"(A) Friedman Ranks ($\\chi^2$={fr['friedman_chi2'].iloc[0]:.1f})")
        axes[0].set_xlabel("Average Rank (Lower is Better)")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="x", alpha=0.25)

        # (B) Diebold-Mariano 10x10 p-value Heatmap
        dm_mat = dm_df.set_index("model")
        short_cols = [MODEL_SHORT_LABELS.get(m, m).split(":")[0] for m in dm_mat.columns]
        im = axes[1].imshow(dm_mat.values.astype(float), cmap="RdBu", vmin=0.0, vmax=0.10)
        axes[1].set_xticks(range(len(short_cols)))
        axes[1].set_xticklabels(short_cols, rotation=45, ha="right", fontsize=8)
        axes[1].set_yticks(range(len(short_cols)))
        axes[1].set_yticklabels(short_cols, fontsize=8)
        axes[1].set_title("(B) Diebold-Mariano Pairwise p-values (p < 0.05 = Red)")
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="p-value")

        # (C) TreeSHAP Top 12 Drivers
        top_sh = shap_df.groupby("feature", as_index=False)["mean_abs_shap"].mean().sort_values("mean_abs_shap", ascending=True).tail(12)
        axes[2].barh(top_sh["feature"], top_sh["mean_abs_shap"], color="#059669", edgecolor="#0f172a", lw=0.5)
        axes[2].set_title("(C) TreeSHAP Top-12 Environmental & Biological Drivers")
        axes[2].set_xlabel("Mean |SHAP value|")
        axes[2].grid(axis="x", alpha=0.25)

        fig.suptitle(f"Statistical Significance Testing & Model Explainability (10 Models · {date_tag})", fontsize=12.5, fontweight="bold", y=1.02)
        fig.tight_layout()
        generated_figs.append(_save_fig(fig, fig_dir, "Fig05_Statistical_Tests_DM_Friedman_SHAP", dpi=dpi))

    # ── Fig 06: CMIP6 Range Shift & Migration (2020-2150) ────────────────────
    if not mig_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
        for sc_name, col_c in [("SSP245", "#0284c7"), ("SSP585", "#e11d48")]:
            sub_m = mig_df[mig_df["scenario"] == sc_name].sort_values("year")
            if sub_m.empty:
                continue
            risk_col = "mean_risk_scen" if "mean_risk_scen" in sub_m.columns else "mean_risk"
            axes[0].plot(sub_m["year"], sub_m[risk_col], marker="o", lw=2.4, color=col_c, label=sc_name)
            axes[1].plot(sub_m["year"], sub_m["centroid_shift_km"], marker="s", lw=2.4, color=col_c, label=sc_name)
            axes[2].plot(sub_m["year"], sub_m["elevation_shift_m"], marker="^", lw=2.4, color=col_c, label=sc_name)

        for ax in axes:
            ax.axvline(2100, color="#64748b", ls="--", lw=1.3, label="CMIP6 End (2100) / Extrap >2100")
            ax.set_xlabel("Projection Year")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        axes[0].set_title("(A) National Mean OV Composite Risk")
        axes[0].set_ylabel("Mean Risk Index [0–1]")
        axes[1].set_title("(B) Outbreak Centroid Displacement (km)")
        axes[1].set_ylabel("Shift Distance (km, NE/N)")
        axes[2].set_title("(C) Risk-Weighted Highland Elevation Shift (m)")
        axes[2].set_ylabel("Elevation Shift (+m uphill)")

        fig.suptitle(f"3-GCM CMIP6 Climate Range Shift & Outbreak Migration (2020–2150 · {date_tag})", fontsize=12.5, fontweight="bold", y=1.03)
        fig.tight_layout()
        generated_figs.append(_save_fig(fig, fig_dir, "Fig06_CMIP6_Range_Shift_Migration_2020_2150", dpi=dpi))

    # ── Fig 07: KKU-MD Weather Station Hourly Telemetry & Cercarial Shedding ─
    if not hourly_df.empty:
        hq = hourly_df[hourly_df["station_id"] == "KKU-MED-01"].sort_values("timestamp").tail(48) if "station_id" in hourly_df.columns else hourly_df.tail(48)
        if not hq.empty:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 7.2), sharex=True)
            ts = pd.to_datetime(hq["timestamp"])
            ax1.plot(ts, hq["temp_c"], color="#e11d48", lw=2.2, label="Air Temp (°C)")
            if "water_temp_c" in hq.columns:
                ax1.plot(ts, hq["water_temp_c"], color="#0284c7", lw=2.0, ls="--", label="Shallow Water Temp Est (°C)")
            ax1.axhline(30.07, color="#d97706", ls=":", lw=1.4, label="Bithynia Heat Aestivation T50 (30.1°C)")
            ax1.set_ylabel("Temperature (°C)")
            ax1.set_title("(A) KKU-MD Weather Station Network (KKU-MED-01) — 48h Hourly Telemetry")
            ax1.legend(loc="upper left", fontsize=8.5)
            ax1.grid(alpha=0.25)

            if "snail_activity_pct" in hq.columns:
                ax2.plot(ts, hq["snail_activity_pct"], color="#059669", lw=2.2, label="Active Snails (%)")
            if "aestivation_pct" in hq.columns:
                ax2.plot(ts, hq["aestivation_pct"], color="#d97706", lw=1.8, ls="--", label="Aestivation (%)")
            ax2.set_ylabel("Snail Activity / Aestivation (%)")
            ax2.set_xlabel("Local Timestamp (Asia/Bangkok)")
            ax2.set_title("(B) Diurnal Bithynia Activity & Cercarial Shedding Exposure Index")
            ax2.grid(alpha=0.25)
            if "cercarial_shedding_index" in hq.columns:
                ax2r = ax2.twinx()
                ax2r.plot(ts, hq["cercarial_shedding_index"], color="#e11d48", lw=2.4, label="Cercarial Shedding Index")
                ax2r.set_ylabel("Cercarial Shedding Index [0–1]", color="#e11d48")
                ax2r.spines["right"].set_visible(True)
            ax2.legend(loc="upper left", fontsize=8.5)
            fig.suptitle(f"Hourly Eco-Meteorological Telemetry — Faculty of Medicine, Khon Kaen University ({date_tag})", fontsize=12.2, fontweight="bold", y=1.01)
            fig.tight_layout()
            generated_figs.append(_save_fig(fig, fig_dir, "Fig07_KKU_Weather_Station_Hourly_Diurnal", dpi=dpi))

    # ── Fig 08: Counterfactual What-If MDA & Warming Sensitivity ─────────────
    try:
        from src.forecast.scenario_simulator import run_what_if_scenario

        mda_grid = [0.0, 0.2, 0.4, 0.6, 0.8]
        mda_human, mda_comp = [], []
        for cov in mda_grid:
            r = run_what_if_scenario(mda_coverage=cov)
            mda_human.append(r["summary"]["mean_I_human_scen"])
            mda_comp.append(r["summary"]["mean_risk_scen"])

        dt_grid = [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        dt_risk, dt_shift = [], []
        for dt_val in dt_grid:
            r = run_what_if_scenario(delta_t_c=dt_val, mda_coverage=0.0)
            dt_risk.append(r["summary"]["mean_risk_scen"])
            dt_shift.append(r["migration"]["overall"]["shift_km"])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
        ax1.plot([c * 100 for c in mda_grid], mda_human, marker="o", lw=2.5, color="#e11d48", label="Human Infection Risk (Ih)")
        ax1.plot([c * 100 for c in mda_grid], mda_comp, marker="s", lw=2.2, color="#0284c7", label="Composite OV Risk")
        ax1.axvline(what_if_mda * 100, color="#059669", ls="--", lw=1.4, label=f"Selected MDA ({int(what_if_mda*100)}%)")
        ax1.set_title("(A) Impact of Praziquantel MDA Coverage (5,926 Tambons)")
        ax1.set_xlabel("MDA Coverage (%)")
        ax1.set_ylabel("Mean Risk Index [0–1]")
        ax1.legend(fontsize=8.5)
        ax1.grid(alpha=0.25)

        ax2.plot(dt_grid, dt_risk, marker="o", lw=2.5, color="#0284c7", label="National Composite Risk")
        ax2.axvline(what_if_delta_t, color="#d97706", ls="--", lw=1.4, label=f"Selected ΔT ({what_if_delta_t:+.1f}°C)")
        ax2.set_title("(B) Temperature Perturbation & Outbreak Centroid Shift")
        ax2.set_xlabel("Temperature Perturbation ΔT (°C)")
        ax2.set_ylabel("National Mean Composite Risk", color="#0284c7")
        ax2r = ax2.twinx()
        ax2r.plot(dt_grid, dt_shift, marker="^", lw=2.2, ls="--", color="#e11d48", label="Centroid Shift (km)")
        ax2r.set_ylabel("Centroid Migration Distance (km)", color="#e11d48")
        ax2r.spines["right"].set_visible(True)
        ax2.grid(alpha=0.25)
        ax2.legend(loc="lower left", fontsize=8.5)

        fig.suptitle(f"Counterfactual Policy (MDA) & Climate Sensitivity Analysis ({date_tag})", fontsize=12.2, fontweight="bold", y=1.02)
        fig.tight_layout()
        generated_figs.append(_save_fig(fig, fig_dir, "Fig08_WhatIf_MDA_Warming_Sensitivity", dpi=dpi))
    except Exception as exc:
        print(f"[warn] Fig08 skipped: {exc}")

    # ── Fig 09: CASCAP Project 84 (2024-2026) Clinical Care Cascade ──────────
    p84_casc_p = proc_dir / "project84_province_clinical_cascade.parquet"
    p84_casc_df = pd.read_parquet(p84_casc_p) if p84_casc_p.exists() else pd.DataFrame()
    if not p84_casc_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

        # (A) Clinical Care Cascade Funnel (log-bar)
        stages = [
            ("OV Tested", float(p84_casc_df["p84_ov_tested"].sum()), "#0284c7"),
            ("OV Positive", float(p84_casc_df["p84_ov_pos"].sum()), "#e11d48"),
            ("OV Treated", float(p84_casc_df["p84_ov_treated"].sum()), "#10b981"),
            ("Ultrasound", float(p84_casc_df["p84_us_screened"].sum()), "#0ea5e9"),
            ("U/S PDF", float(p84_casc_df["p84_us_pdf"].sum()), "#f59e0b"),
            ("Suspected CCA", float(p84_casc_df["p84_suspected_cca"].sum()), "#dc2626"),
            ("CCA Treated", float(p84_casc_df["p84_cca_treated"].sum()), "#7c3aed"),
            ("CCA Surgery", float(p84_casc_df["p84_cca_surgery"].sum()), "#991b1b"),
        ]
        s_lbls = [s[0] for s in stages][::-1]
        s_vals = [max(1.0, s[1]) for s in stages][::-1]
        s_cols = [s[2] for s in stages][::-1]
        axes[0].barh(s_lbls, s_vals, color=s_cols, edgecolor="#0f172a", lw=0.5)
        axes[0].set_xscale("log")
        for idx_s, v in enumerate(s_vals):
            axes[0].text(v * 1.15, idx_s, f"{int(v):,}", va="center", fontsize=8, fontweight="bold")
        axes[0].set_xlim(100, max(s_vals) * 4.5)
        axes[0].set_title("(A) CASCAP Project 84 Care Cascade (2024–2026)")
        axes[0].set_xlabel("Patients / Screenings (Log Scale)")
        axes[0].grid(axis="x", alpha=0.25)

        # (B) Top 12 Provinces: OV Positivity (%) vs Treatment Coverage (%)
        top_p84 = p84_casc_df[p84_casc_df["p84_ov_tested"] >= 1000].sort_values("p84_ov_prev_pct", ascending=True).tail(12)
        yp = np.arange(len(top_p84))
        axes[1].barh(yp - 0.18, top_p84["p84_ov_prev_pct"], height=0.35, color="#e11d48", label="% OV Positive")
        axes[1].barh(yp + 0.18, top_p84["p84_treat_cov_pct"], height=0.35, color="#10b981", label="% Treated (MDA)")
        axes[1].set_yticks(yp)
        axes[1].set_yticklabels(top_p84["province_en"], fontsize=8.5)
        axes[1].set_title("(B) Top Endemic Provinces: %OV+ vs Treatment Coverage")
        axes[1].set_xlabel("Percentage (%)")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="x", alpha=0.25)

        # (C) Ultrasound PDF (%) vs Suspected CCA (%) in Screened Provinces
        us_sub = p84_casc_df[p84_casc_df["p84_us_screened"] >= 500].sort_values("p84_pdf_pct", ascending=True).tail(12)
        axes[2].barh(us_sub["province_en"], us_sub["p84_pdf_pct"], color="#f59e0b", edgecolor="#0f172a", lw=0.5, label="% U/S PDF")
        for idx_u, (_, ru) in enumerate(us_sub.iterrows()):
            axes[2].text(ru["p84_pdf_pct"] + 0.3, idx_u, f"{ru['p84_pdf_pct']:.1f}% (CCA {ru['p84_suspected_cca_pct']:.1f}%)", va="center", fontsize=7.5)
        axes[2].set_xlim(0, max(25.0, float(us_sub["p84_pdf_pct"].max()) * 1.45))
        axes[2].set_title("(C) Ultrasound Periductal Fibrosis (%PDF) & Suspected CCA")
        axes[2].set_xlabel("Prevalence Among U/S Screened (%)")
        axes[2].grid(axis="x", alpha=0.25)

        fig.suptitle(f"Real-World Clinical Surveillance: CASCAP Project 84 (Oct 2024 – Dec 2026 · {date_tag})", fontsize=12.5, fontweight="bold", y=1.02)
        fig.tight_layout()
        generated_figs.append(_save_fig(fig, fig_dir, "Fig09_Project84_CASCAP_Clinical_Cascade_2024_2026", dpi=dpi))

    # ── Export All 9 Publication Tables (CSV + LaTeX .tex) ───────────────────
    table_specs = [
        ("Table1_10Model_Benchmark_Summary", bench_sum, "10-Model Multi-Horizon Leakage-Free Benchmark Summary (Held-out Test Split)", "tab:benchmark_10models"),
        ("Table2_Benchmark_By_Horizon", bench_h, "10-Model Performance Across Forecast Horizons (1–180 Days)", "tab:benchmark_horizon"),
        ("Table3_Friedman_Nemenyi_Ranks", fried_df, "Friedman Test and Nemenyi Average Ranks Across 72 Region-Horizon Blocks", "tab:friedman_ranks"),
        ("Table4_Diebold_Mariano_Pvalues", dm_df, "Pairwise Diebold-Mariano Forecast Accuracy p-values (10 Models)", "tab:dm_pvalues"),
        ("Table5_CMIP6_Migration_2020_2150", mig_df, "3-GCM CMIP6 Outbreak Centroid Migration and Elevation Shift (2020–2150)", "tab:cmip6_migration"),
        ("Table6_SHAP_Feature_Importance", shap_df.groupby("feature", as_index=False)["mean_abs_shap"].mean().sort_values("mean_abs_shap", ascending=False).head(20) if not shap_df.empty else pd.DataFrame(), "Top-20 TreeSHAP Environmental and Biological Drivers", "tab:shap_drivers"),
        ("Table7_Lab_Thermal_Calibration", lab_csv, "Laboratory Thermal Response Calibration Parameters (Bithynia and Cyprinid Fish)", "tab:lab_calibration"),
        ("Table8_Spatial_Block_CV", spcv_df, "5-Fold Spatial Block Cross-Validation and Endemic Province Holdout", "tab:spatial_cv"),
        ("Table9_Project84_Clinical_Cascade", p84_casc_df, "CASCAP Project 84 Clinical Screening, Treatment, Ultrasound PDF, and CCA Care Cascade (2024–2026)", "tab:project84_cascade"),
    ]
    for stem, df_t, cap, lbl in table_specs:
        if df_t is None or df_t.empty:
            continue
        csv_p = tab_dir / f"{stem}.csv"
        tex_p = tab_dir / f"{stem}.tex"
        df_t.to_csv(csv_p, index=False, encoding="utf-8-sig")
        tex_p.write_text(_df_to_latex(df_t.head(30), cap, lbl), encoding="utf-8")
        generated_tabs.append({"name": stem, "csv": str(csv_p), "tex": str(tex_p), "rows": len(df_t)})

    # ── Create Complete Downloadable ZIP Bundle ──────────────────────────────
    zip_path = assets_root / "OV_GeoAI_v3_Dissertation_Assets_Bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(fig_dir.glob("*")):
            zf.write(fp, arcname=f"figures/{fp.name}")
        for fp in sorted(tab_dir.glob("*")):
            zf.write(fp, arcname=f"tables/{fp.name}")
        rep_md = Path(paths["reports_dir"]) / "OV_GeoAI_v3_Research_Report.md"
        if rep_md.exists():
            zf.write(rep_md, arcname="OV_GeoAI_v3_Research_Report.md")

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "ref_date": date_tag,
        "dpi": dpi,
        "scenario": scenario,
        "figures": generated_figs,
        "tables": generated_tabs,
        "zip_bundle": str(zip_path),
    }
    (assets_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[dissertation_figures] Generated {len(generated_figs)} figures (PNG+PDF), {len(generated_tabs)} tables (CSV+LaTeX), and ZIP bundle -> {zip_path}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--scenario", type=str, default="SSP585")
    parser.add_argument("--ref-date", type=str, default=None)
    args = parser.parse_args()
    generate_all_dissertation_assets(dpi=args.dpi, ref_date=args.ref_date, scenario=args.scenario)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
