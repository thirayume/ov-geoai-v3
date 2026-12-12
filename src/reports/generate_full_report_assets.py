"""
OV-GeoAI-v3 Full Research Report — quantitative analysis, tables, figures & facts.

Reads (read-only) the project artefacts produced by the OV-GeoAI-v3 pipeline and
writes reproducible report assets to ``reports/full_research``:

* ``tables/*.csv``           decadal Bithynia (national / regional), hosts, factor
                             effects, SHAP groups, model-selection tables
* ``figures/Fig09..Fig14``   300-DPI journal-style figures (English labels)
* ``analysis_facts.json``    flat dictionary of every headline number

Logic mirrors ``src/forecast/scenario_simulator.py`` (risk-weighted centroids,
haversine distance, 8-point compass bearing, dominant species = argmax H) so
that values reproduce ``data/forecasts/migration_summary_cmip6.csv``.

Restricted clinical-cascade covariates (``p84_*``) are dropped on load and are
never reported.

Usage:
    python src/reports/generate_full_report_assets.py
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FR = ROOT / "reports" / "full_research"
FIG = FR / "figures"
TAB = FR / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

SPECIES = ["Bsg", "Bf", "Bss"]
SP_LABEL = {"Bsg": "B. s. goniomphalos", "Bf": "B. funiculata", "Bss": "B. s. siamensis"}
SP_LABEL_IT = {"Bsg": r"$B.\ s.\ goniomphalos$", "Bf": r"$B.\ funiculata$", "Bss": r"$B.\ s.\ siamensis$"}
SCEN = ["SSP245", "SSP585"]
SCEN_LABEL = {"SSP245": "SSP2-4.5", "SSP585": "SSP5-8.5", "baseline": "Baseline"}
DECADES = [2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100]
YEARS_FUT = DECADES + [2125, 2150]
YEARS_ALL = [2020] + YEARS_FUT
REGIONS = ["Northeast", "North", "Central", "East", "West", "South"]
REGION_ROLE = {r: "endemic-study region" for r in REGIONS}
REGION_ROLE["South"] = "endemicity-negative control"
SUIT_THR = 0.5

# Okabe–Ito colour-blind-safe palette
C_SP = {"Bsg": "#0072B2", "Bf": "#E69F00", "Bss": "#009E73"}
C_SP_LIGHT = {"Bsg": "#A6CBE8", "Bf": "#F6D79B", "Bss": "#A3DCC9"}
C_FISH, C_HUMAN, C_COMP = "#56B4E9", "#D55E00", "#CC79A7"
LS_SCEN = {"SSP245": (0, (4, 2)), "SSP585": "-"}
MK_SCEN = {"SSP245": "o", "SSP585": "s"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "savefig.dpi": 300,
        "figure.dpi": 100,
        "hatch.linewidth": 0.5,
    }
)

FACTS: dict[str, Any] = {}


def fact(key: str, value: Any, nd: int = 4) -> None:
    """Store a JSON-safe fact (floats rounded to ``nd`` decimals)."""
    if isinstance(value, (np.integer,)):
        value = int(value)
    elif isinstance(value, (np.floating, float)):
        value = None if not np.isfinite(value) else round(float(value), nd)
    elif isinstance(value, (np.bool_,)):
        value = bool(value)
    FACTS[key] = value


def panel_label(ax, s: str, x: float = -0.14, y: float = 1.06) -> None:
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


# ---------------------------------------------------------------------------
# Geodesy (identical to scenario_simulator.py)
# ---------------------------------------------------------------------------
COMPASS_8 = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def hav_bearing(lat1, lon1, lat2, lon2) -> tuple[float, float, str]:
    if not all(np.isfinite([lat1, lon1, lat2, lon2])):
        return 0.0, 0.0, "N"
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dlam = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    d = 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(max(a, 0.0))))
    if d < 1e-4:
        return 0.0, 0.0, "N"
    y = math.sin(dlam) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dlam)
    b = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    return round(d, 2), round(b, 1), COMPASS_8[int((b + 22.5) // 45.0) % 8]


def wcentroid(lat, lon, w) -> tuple[float, float]:
    w = np.maximum(np.where(np.isfinite(w), w, 0.0), 0.0)
    t = float(w.sum())
    if t <= 1e-12:
        return float(np.nanmean(lat)), float(np.nanmean(lon))
    return float(np.sum(lat * w) / t), float(np.sum(lon * w) / t)


def wmean(v, w) -> float:
    w = np.maximum(np.where(np.isfinite(w), w, 0.0), 0.0)
    t = float(w.sum())
    if t <= 1e-12:
        return float(np.nanmean(v))
    return float(np.sum(np.where(np.isfinite(v), v, 0.0) * w) / t)


# ---------------------------------------------------------------------------
# Load inputs
# ---------------------------------------------------------------------------
print("Loading inputs ...")
proj = pd.read_parquet(ROOT / "data/forecasts/cmip6_tambon_risk_projections.parquet")
proj["tambon_id"] = proj["tambon_id"].astype(str)
static = pd.read_parquet(ROOT / "data/processed/tambon_static_5926.parquet")
static = static[[c for c in static.columns if not c.startswith("p84_")]].copy()  # restricted
static["tambon_id"] = static["tambon_id"].astype(str)
mig = pd.read_csv(ROOT / "data/forecasts/migration_summary_cmip6.csv", encoding="utf-8")
ew = pd.read_parquet(ROOT / "data/forecasts/early_warning_tambon_all_horizons.parquet")
sdm = pd.read_parquet(ROOT / "data/processed/tambon_snail_sdm.parquet")
hist = pd.read_parquet(ROOT / "data/processed/historical_climate_1951_2024.parquet")
anchors = pd.read_parquet(ROOT / "data/processed/weather_daily_anchors.parquet")
kku = pd.read_parquet(ROOT / "data/processed/kku_station_hourly.parquet")
cmip_tam = pd.read_parquet(ROOT / "data/processed/cmip6_tambon_projections.parquet")
cmip_prov = pd.read_parquet(ROOT / "data/processed/cmip6_province_projections.parquet")
MET = ROOT / "models/metrics"
bs = pd.read_csv(MET / "benchmark_summary.csv")
byh = pd.read_csv(MET / "benchmark_by_horizon.csv")
fr = pd.read_csv(MET / "friedman_ranks.csv")
dm = pd.read_csv(MET / "diebold_mariano_pvalues.csv").set_index("model")
sbcv = pd.read_csv(MET / "spatial_block_cv.csv")
shap = pd.read_csv(MET / "shap_importance.csv")
labsum = pd.read_csv(MET / "lab_calibration_summary.csv")
conf = json.loads((ROOT / "models/artifacts/conformal_quantiles.json").read_text(encoding="utf-8"))
labp = json.loads((ROOT / "data/processed/lab_thermal_params.json").read_text(encoding="utf-8"))
panel = json.loads((ROOT / "data/processed/benchmark_panel_summary.json").read_text(encoding="utf-8"))

try:
    from src.biology.coupled_ode import _load_merged_species_cfg  # type: ignore

    RAW_FISH = dict(_load_merged_species_cfg()["human"]["regional_raw_fish_multiplier"])
except Exception as exc:  # pragma: no cover - fallback to code defaults
    print("  species cfg fallback:", exc)
    RAW_FISH = {"Northeast": 1.35, "North": 0.95, "Central": 0.45, "East": 0.40, "West": 0.45, "South": 0.25}

base = proj[proj["scenario"] == "baseline"].set_index("tambon_id")
IDS = base.index
SL: dict[tuple[str, int], pd.DataFrame] = {
    (s, int(y)): g.set_index("tambon_id").reindex(IDS) for (s, y), g in proj.groupby(["scenario", "year"])
}
SL[("SSP245", 2020)] = base
SL[("SSP585", 2020)] = base
LAT = base["lat"].to_numpy(np.float64)
LON = base["lon"].to_numpy(np.float64)
ELEV = pd.to_numeric(base["elevation_m"], errors="coerce").fillna(100.0).to_numpy(np.float64)
REG = base["region"].astype(str).to_numpy()


def sl(scen: str, yr: int) -> pd.DataFrame:
    return base if yr == 2020 else SL[(scen, yr)]


def scen_rows():
    yield "Baseline", "baseline", 2020
    for s in SCEN:
        for y in YEARS_FUT:
            yield SCEN_LABEL[s], s, y


THR75 = {sp: float(base[f"H_{sp}"].quantile(0.75)) for sp in SPECIES}

# ---------------------------------------------------------------------------
# 1. National decadal Bithynia table
# ---------------------------------------------------------------------------
print("1. National decadal table ...")


def species_block(df: pd.DataFrame, b: pd.DataFrame, sp: str, mask: np.ndarray | None = None) -> dict[str, Any]:
    m = np.ones(len(b), bool) if mask is None else mask
    lat, lon, elev = LAT[m], LON[m], ELEV[m]
    H, Hb = df[f"H_{sp}"].to_numpy(np.float64)[m], b[f"H_{sp}"].to_numpy(np.float64)[m]
    R, Rb = df[f"risk_{sp}"].to_numpy(np.float64)[m], b[f"risk_{sp}"].to_numpy(np.float64)[m]
    dom = df["dominant_species"].to_numpy()[m]
    blat, blon = wcentroid(lat, lon, Rb)
    slat, slon = wcentroid(lat, lon, R)
    dkm, bdeg, comp = hav_bearing(blat, blon, slat, slon)
    hblat, hblon = wcentroid(lat, lon, Hb)
    hslat, hslon = wcentroid(lat, lon, H)
    hkm, hdeg, hcomp = hav_bearing(hblat, hblon, hslat, hslon)
    s75, s75b = H >= THR75[sp], Hb >= THR75[sp]
    e75 = float(np.mean(elev[s75])) if s75.any() else np.nan
    e75b = float(np.mean(elev[s75b])) if s75b.any() else np.nan
    suit, suitb = H >= SUIT_THR, Hb >= SUIT_THR
    return {
        "n_tambons": int(m.sum()),
        "H_mean": float(np.mean(H)),
        "H_p90": float(np.percentile(H, 90)),
        "H_delta_vs_2020": float(np.mean(H) - np.mean(Hb)),
        "I_mean": float(np.nanmean(df[f"I_{sp}"].to_numpy(np.float64)[m])),
        "KT_mean": float(np.nanmean(df[f"KT_{sp}"].to_numpy(np.float64)[m])),
        "risk_mean": float(np.mean(R)),
        "n_dominant": int((dom == sp).sum()),
        "centroid_lat": round(slat, 4),
        "centroid_lon": round(slon, 4),
        "centroid_shift_km": dkm,
        "centroid_bearing_deg": bdeg,
        "centroid_compass": comp,
        "H_centroid_shift_km": hkm,
        "H_centroid_compass": hcomp,
        "riskw_elev_m": wmean(elev, R),
        "riskw_elev_shift_m": wmean(elev, R) - wmean(elev, Rb),
        "n_suitable_P75": int(s75.sum()),
        "suitable_P75_elev_mean_m": e75,
        "suitable_P75_elev_shift_m": e75 - e75b,
        "n_suitable_H05": int(suit.sum()),
        "n_gained_H05": int((suit & ~suitb).sum()),
        "n_lost_H05": int((~suit & suitb).sum()),
    }


nat_rows = []
for lab, s, y in scen_rows():
    df = sl(s, y)
    turnover = int((df["dominant_species"].to_numpy() != base["dominant_species"].to_numpy()).sum())
    for sp in SPECIES:
        r = {"scenario": lab, "scenario_code": s, "year": y, "is_extrapolation": bool(y > 2100),
             "species": sp, "species_name": SP_LABEL[sp]}
        r.update(species_block(df, base, sp))
        r["n_species_turnover_all"] = turnover
        r["tmean_national_c"] = float(df["tmean_annual_c"].mean())
        r["delta_tmean_vs_2020_c"] = float(df["tmean_annual_c"].mean() - base["tmean_annual_c"].mean())
        r["P75_threshold_2020"] = THR75[sp]
        nat_rows.append(r)
nat = pd.DataFrame(nat_rows)
NAT_COLS = ["scenario", "scenario_code", "year", "is_extrapolation", "species", "species_name", "tmean_national_c",
            "delta_tmean_vs_2020_c", "H_mean", "H_p90", "H_delta_vs_2020", "I_mean", "KT_mean", "risk_mean",
            "n_dominant", "centroid_lat", "centroid_lon", "centroid_shift_km", "centroid_bearing_deg",
            "centroid_compass", "H_centroid_shift_km", "H_centroid_compass", "riskw_elev_shift_m",
            "P75_threshold_2020", "n_suitable_P75", "suitable_P75_elev_mean_m", "suitable_P75_elev_shift_m",
            "n_suitable_H05", "n_gained_H05", "n_lost_H05", "n_species_turnover_all"]
nat = nat[NAT_COLS]
nat.round(4).to_csv(TAB / "decadal_bithynia_national_2020_2150.csv", index=False)

# cross-check against pipeline migration summary
chk = []
for _, mr in mig.iterrows():
    for sp in SPECIES:
        v = nat[(nat.scenario_code == mr.scenario) & (nat.year == mr.year) & (nat.species == sp)].centroid_shift_km
        chk.append(abs(float(v.iloc[0]) - float(mr[f"{sp}_shift_km"])))
fact("check_species_centroid_shift_max_abs_diff_vs_migration_csv_km", max(chk), 3)

# report-ready wide tables
YCOL = {y: (f"{y}*" if y > 2100 else str(y)) for y in YEARS_ALL}


def wide(metrics: list[tuple[str, str, int]], fname: str) -> pd.DataFrame:
    rows = []
    for sp in SPECIES:
        for s in SCEN:
            for col, label, nd in metrics:
                r = {"Species": SP_LABEL[sp], "Scenario": SCEN_LABEL[s], "Metric": label}
                for y in YEARS_ALL:
                    code = "baseline" if y == 2020 else s
                    v = nat[(nat.scenario_code == code) & (nat.year == y) & (nat.species == sp)][col].iloc[0]
                    r[YCOL[y]] = (f"{v:.{nd}f}" if nd > 0 else f"{int(round(v))}")
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(TAB / fname, index=False)
    return out


wide([("H_mean", "Mean H", 4), ("KT_mean", "Mean KT", 2)], "decadal_bithynia_wide_H_KT.csv")
wide([("I_mean", "Mean snail infection I", 4), ("risk_mean", "Mean species risk", 4)], "decadal_bithynia_wide_I_risk.csv")
wide([("centroid_shift_km", "Risk-centroid shift (km)", 1), ("suitable_P75_elev_shift_m", "Suitable-habitat elevation shift (m)", 1),
      ("n_dominant", "Dominant Tambons (n)", 0)], "decadal_bithynia_wide_migration.csv")
wide([("n_suitable_H05", "Suitable Tambons H>=0.5 (n)", 0), ("n_gained_H05", "Gained vs 2020 (n)", 0),
      ("n_lost_H05", "Lost vs 2020 (n)", 0)], "decadal_bithynia_wide_suitability_counts.csv")

for _, r in nat.iterrows():
    k = f"nat_{r.scenario_code}_{r.year}_{r.species}"
    for col in ["H_mean", "H_p90", "H_delta_vs_2020", "I_mean", "KT_mean", "risk_mean", "n_dominant",
                "centroid_shift_km", "centroid_bearing_deg", "centroid_compass", "H_centroid_shift_km",
                "riskw_elev_shift_m", "suitable_P75_elev_mean_m", "suitable_P75_elev_shift_m", "n_suitable_P75",
                "n_suitable_H05", "n_gained_H05", "n_lost_H05"]:
        fact(f"{k}_{col}", r[col], 4 if col.startswith(("H_", "I_", "risk")) else 2)
    if r.species == "Bsg":
        fact(f"nat_{r.scenario_code}_{r.year}_tmean_c", r.tmean_national_c, 2)
        fact(f"nat_{r.scenario_code}_{r.year}_delta_tmean_c", r.delta_tmean_vs_2020_c, 2)
        fact(f"nat_{r.scenario_code}_{r.year}_n_species_turnover", r.n_species_turnover_all)
for sp in SPECIES:
    fact(f"suitability_P75_threshold_2020_{sp}", THR75[sp])

# ---------------------------------------------------------------------------
# 2. Regional decadal table
# ---------------------------------------------------------------------------
print("2. Regional decadal table ...")
reg_rows = []
for region in REGIONS:
    msk = REG == region
    for lab, s, y in scen_rows():
        df = sl(s, y)
        for sp in SPECIES:
            blk = species_block(df, base, sp, msk)
            reg_rows.append({
                "region": region, "region_role": REGION_ROLE[region], "scenario": lab, "scenario_code": s,
                "year": y, "is_extrapolation": bool(y > 2100), "species": sp, "species_name": SP_LABEL[sp],
                "n_tambons": blk["n_tambons"], "H_mean": blk["H_mean"], "H_p90": blk["H_p90"],
                "H_delta_vs_2020": blk["H_delta_vs_2020"], "I_mean": blk["I_mean"], "KT_mean": blk["KT_mean"],
                "risk_mean": blk["risk_mean"], "n_dominant": blk["n_dominant"],
                "pct_dominant": 100.0 * blk["n_dominant"] / blk["n_tambons"],
                "n_suitable_H05": blk["n_suitable_H05"], "n_gained_H05": blk["n_gained_H05"],
                "n_lost_H05": blk["n_lost_H05"], "centroid_shift_km": blk["centroid_shift_km"],
                "centroid_compass": blk["centroid_compass"],
                "tmean_c": float(df["tmean_annual_c"].to_numpy()[msk].mean()),
            })
reg = pd.DataFrame(reg_rows)
reg.round(4).to_csv(TAB / "decadal_bithynia_regional_2030_2150.csv", index=False)

compact = []
for region in REGIONS:
    for sp in SPECIES:
        for s in SCEN:
            g = reg[(reg.region == region) & (reg.species == sp)]
            def gv(y, col):
                code = "baseline" if y == 2020 else s
                return float(g[(g.scenario_code == code) & (g.year == y)][col].iloc[0])
            compact.append({
                "Region": region + (" (control)" if region == "South" else ""), "Species": SP_LABEL[sp],
                "Scenario": SCEN_LABEL[s], "H_2020": gv(2020, "H_mean"), "H_2050": gv(2050, "H_mean"),
                "H_2100": gv(2100, "H_mean"), "H_2150*": gv(2150, "H_mean"),
                "dH_2100": gv(2100, "H_mean") - gv(2020, "H_mean"),
                "n_dominant_2020": int(gv(2020, "n_dominant")), "n_dominant_2100": int(gv(2100, "n_dominant")),
            })
pd.DataFrame(compact).round(4).to_csv(TAB / "decadal_bithynia_regional_compact.csv", index=False)

for _, r in reg.iterrows():
    k = f"reg_{r.region}_{r.scenario_code}_{r.year}_{r.species}"
    fact(f"{k}_H_mean", r.H_mean)
    fact(f"{k}_H_delta_vs_2020", r.H_delta_vs_2020)
    fact(f"{k}_risk_mean", r.risk_mean)
    fact(f"{k}_n_dominant", r.n_dominant)
    fact(f"{k}_n_suitable_H05", r.n_suitable_H05)

# ---------------------------------------------------------------------------
# 3. Hosts (fish, human, composite) decadal table
# ---------------------------------------------------------------------------
print("3. Hosts table ...")
host_rows = []
for level in ["National"] + REGIONS:
    msk = np.ones(len(base), bool) if level == "National" else (REG == level)
    bcomp = base["composite_risk"].to_numpy(np.float64)[msk]
    for lab, s, y in scen_rows():
        df = sl(s, y)
        comp = df["composite_risk"].to_numpy(np.float64)[msk]
        al = df["alert_level"].to_numpy()[msk]
        host_rows.append({
            "level": level, "region_role": "national" if level == "National" else REGION_ROLE[level],
            "scenario": lab, "scenario_code": s, "year": y, "is_extrapolation": bool(y > 2100),
            "n_tambons": int(msk.sum()),
            "tmean_c": float(df["tmean_annual_c"].to_numpy()[msk].mean()),
            "prec_annual_mm": float(df["prec_annual_mm"].to_numpy()[msk].mean()),
            "I_fish_mean": float(df["I_fish"].to_numpy()[msk].mean()),
            "I_fish_p90": float(np.percentile(df["I_fish"].to_numpy()[msk], 90)),
            "I_human_mean": float(df["I_human"].to_numpy()[msk].mean()),
            "I_human_p90": float(np.percentile(df["I_human"].to_numpy()[msk], 90)),
            "KT_eff_mean": float(df["KT_eff"].to_numpy()[msk].mean()),
            "composite_risk_mean": float(comp.mean()),
            "composite_risk_p10": float(np.percentile(comp, 10)),
            "composite_risk_p90": float(np.percentile(comp, 90)),
            "composite_delta_vs_2020": float(comp.mean() - bcomp.mean()),
            "n_critical": int((al == "Critical Alert").sum()),
            "n_warning": int((al == "Warning").sum()),
            "n_watch": int((al == "Watch").sum()),
            "n_low": int((al == "Low").sum()),
            "pct_critical": 100.0 * float((al == "Critical Alert").mean()),
        })
hosts = pd.DataFrame(host_rows)
hosts.round(4).to_csv(TAB / "decadal_hosts_fish_human_2030_2150.csv", index=False)
hn = hosts[hosts.level == "National"]
hn[["scenario", "year", "is_extrapolation", "tmean_c", "I_fish_mean", "I_human_mean", "composite_risk_mean",
    "n_critical", "n_warning", "n_watch", "n_low"]].round(4).to_csv(TAB / "decadal_hosts_national_compact.csv", index=False)

for _, r in hosts.iterrows():
    k = f"hosts_{r.level}_{r.scenario_code}_{r.year}"
    for col in ["I_fish_mean", "I_human_mean", "composite_risk_mean", "composite_delta_vs_2020", "KT_eff_mean",
                "n_critical", "n_warning", "n_watch", "n_low", "pct_critical"]:
        fact(f"{k}_{col}", r[col], 2 if col == "pct_critical" else 4)
# cross-check against migration csv critical counts
cc = []
for _, mr in mig.iterrows():
    v = hn[(hn.scenario_code == mr.scenario) & (hn.year == mr.year)]
    cc.append(abs(int(v.n_critical.iloc[0]) - int(mr.n_critical_tambons)) + abs(float(v.composite_risk_mean.iloc[0]) - float(mr.mean_risk_scen)))
fact("check_hosts_vs_migration_csv_max_abs_diff", max(cc), 4)

# ---------------------------------------------------------------------------
# 4. Factor effects (multi-host)
# ---------------------------------------------------------------------------
print("4. Factor effects ...")
fe = base.reset_index().merge(
    static[["tambon_id", "dist_water_km", "water_density", "wetland_agri_frac", "field_ph", "field_salinity_ppt",
            "field_do_mgl", "field_water_temp_c", "field_infection_rate_pct", "field_n_sites"]],
    on="tambon_id", how="left")
fe["raw_fish_mult"] = fe["region"].map(RAW_FISH).astype(float)

FACTORS = [
    ("tmean_annual_c", "Mean annual temperature", "degC"),
    ("prec_annual_mm", "Annual precipitation", "mm"),
    ("elevation_m", "Elevation", "m"),
    ("dist_water_km", "Distance to surface water", "km"),
    ("water_density", "Surface-water density", "index"),
    ("wetland_agri_frac", "Wetland/paddy agriculture fraction", "fraction"),
    ("raw_fish_mult", "Regional raw-fish consumption multiplier", "multiplier"),
]
FLAB = {f: l for f, l, _ in FACTORS}
RESP = [
    ("H_Bsg", "H B. s. goniomphalos"), ("H_Bf", "H B. funiculata"), ("H_Bss", "H B. s. siamensis"),
    ("risk_fish", "Cyprinid fish infection"), ("risk_human", "Human infection"), ("composite_risk", "Composite OV risk"),
]
RLAB = dict(RESP)
fx_rows = []

# 4a cross-sectional multivariable standardized regression
Xraw = fe[[f for f, _, _ in FACTORS]].to_numpy(np.float64)
Xz = (Xraw - Xraw.mean(0)) / Xraw.std(0)
Xd = np.column_stack([np.ones(len(Xz)), Xz])
XtXi = np.linalg.inv(Xd.T @ Xd)
vif = {}
for j, (f, _, _) in enumerate(FACTORS):
    others = np.delete(Xz, j, axis=1)
    od = np.column_stack([np.ones(len(others)), others])
    coef, *_ = np.linalg.lstsq(od, Xz[:, j], rcond=None)
    r2j = 1 - np.sum((Xz[:, j] - od @ coef) ** 2) / np.sum((Xz[:, j] - Xz[:, j].mean()) ** 2)
    vif[f] = 1.0 / max(1 - r2j, 1e-9)

quint_rows = []
QF = ["tmean_annual_c", "prec_annual_mm", "elevation_m", "dist_water_km", "water_density", "wetland_agri_frac"]
qbins = {f: pd.qcut(fe[f].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int) for f in QF}
for f in QF:
    for q in range(1, 6):
        sub = fe[qbins[f] == q]
        row = {"factor": f, "factor_label": FLAB[f], "quintile": q, "n_tambons": len(sub),
               "factor_min": sub[f].min(), "factor_median": sub[f].median(), "factor_max": sub[f].max()}
        for rcol, _ in RESP:
            row[f"mean_{rcol}"] = sub[rcol].mean()
        quint_rows.append(row)
quint = pd.DataFrame(quint_rows)
quint.round(4).to_csv(TAB / "factor_binned_quintile_response.csv", index=False)

for rcol, rlab in RESP:
    y = fe[rcol].to_numpy(np.float64)
    yz = (y - y.mean()) / y.std()
    coef, *_ = np.linalg.lstsq(Xd, yz, rcond=None)
    resid = yz - Xd @ coef
    dof = len(yz) - Xd.shape[1]
    s2 = float(resid @ resid) / dof
    se = np.sqrt(np.diag(XtXi) * s2)
    r2 = 1 - float(resid @ resid) / float(((yz - yz.mean()) ** 2).sum())
    for j, (f, flab, unit) in enumerate(FACTORS):
        rho, p = stats.spearmanr(fe[f], y)
        t = coef[j + 1] / se[j + 1]
        row = {"analysis": "cross_sectional_2020_national", "factor": f, "factor_label": flab, "unit": unit,
               "response": rcol, "response_label": rlab, "n": len(y), "spearman_rho": rho, "spearman_p": p,
               "std_beta": coef[j + 1], "std_beta_se": se[j + 1],
               "std_beta_p": float(2 * stats.t.sf(abs(t), dof)), "model_r2": r2, "vif": vif[f]}
        if f in QF:
            qm = quint[quint.factor == f].set_index("quintile")[f"mean_{rcol}"]
            row.update({"q1_mean": qm.loc[1], "q5_mean": qm.loc[5], "q5_minus_q1": qm.loc[5] - qm.loc[1]})
        else:
            gm = fe.groupby("raw_fish_mult")[rcol].mean()
            row.update({"q1_mean": gm.iloc[0], "q5_mean": gm.iloc[-1], "q5_minus_q1": gm.iloc[-1] - gm.iloc[0],
                        "note": "lowest vs highest multiplier class (South 0.25 vs Northeast 1.35)"})
        fx_rows.append(row)

# 4b within-Tambon CMIP6 climate sensitivity (2020-2100, non-extrapolated slices)
keys = [("baseline", 2020)] + [(s, y) for s in SCEN for y in DECADES]
T = np.stack([SL[k]["tmean_annual_c"].to_numpy(np.float64) for k in keys])
P = np.stack([SL[k]["prec_annual_mm"].to_numpy(np.float64) for k in keys]) / 100.0
Tdm, Pdm = T - T.mean(0), P - P.mean(0)
within = {}
for rcol, rlab in RESP:
    Y = np.stack([SL[k][rcol].to_numpy(np.float64) for k in keys])
    Ydm = Y - Y.mean(0)
    Xw = np.column_stack([Tdm.ravel(), Pdm.ravel()])
    cw, *_ = np.linalg.lstsq(Xw, Ydm.ravel(), rcond=None)
    res = Ydm.ravel() - Xw @ cw
    dofw = Ydm.size - len(IDS) - 2
    s2w = float(res @ res) / dofw
    sew = np.sqrt(np.diag(np.linalg.inv(Xw.T @ Xw)) * s2w)
    vt = (Tdm ** 2).sum(0)
    slope_t = np.where(vt > 1e-9, (Tdm * Ydm).sum(0) / np.where(vt > 1e-9, vt, 1.0), np.nan)
    frac_neg = float(np.nanmean(slope_t < 0))
    within[rcol] = {"beta_T": cw[0], "beta_P": cw[1], "frac_neg": frac_neg, "median_slope_T": float(np.nanmedian(slope_t)),
                    "p25": float(np.nanpercentile(slope_t, 25)), "p75": float(np.nanpercentile(slope_t, 75))}
    for j, (f, flab, unit) in enumerate([("warming_within_tambon", "CMIP6 warming (within-Tambon)", "per degC"),
                                         ("rainfall_within_tambon", "CMIP6 rainfall change (within-Tambon)", "per 100 mm")]):
        tval = cw[j] / sew[j]
        sdx = (Tdm if j == 0 else Pdm).std()
        row = {"analysis": "within_tambon_cmip6_2020_2100", "factor": f, "factor_label": flab, "unit": unit,
               "response": rcol, "response_label": rlab, "n": int(Ydm.size), "slope_per_unit": cw[j],
               "std_beta": cw[j] * sdx / Ydm.std(), "std_beta_se": sew[j] * sdx / Ydm.std(),
               "std_beta_p": float(2 * stats.t.sf(abs(tval), dofw)),
               "note": (f"Tambon fixed effects, 17 slices (2020 + 8 decades x 2 SSPs); "
                        f"median per-Tambon slope {within[rcol]['median_slope_T']:.4f} per degC; "
                        f"{100*frac_neg:.1f}% of Tambons negative") if j == 0 else "Tambon fixed effects, 17 slices"}
        fx_rows.append(row)

# 4c field water chemistry (Tambons with field survey sites)
fsub = fe[fe["field_ph"].notna()].copy()
FIELD = [("field_ph", "Field water pH", "pH"), ("field_salinity_ppt", "Field salinity", "ppt"),
         ("field_do_mgl", "Field dissolved oxygen", "mg/L"), ("field_water_temp_c", "Field water temperature", "degC")]
FRESP = RESP + [("field_infection_rate_pct", "Observed snail infection rate (%)")]
for f, flab, unit in FIELD:
    for rcol, rlab in FRESP:
        a, b2 = fsub[f].to_numpy(float), fsub[rcol].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b2)
        rho, p = stats.spearmanr(a[ok], b2[ok])
        r, pr = stats.pearsonr(a[ok], b2[ok])
        fx_rows.append({"analysis": "field_water_chemistry", "factor": f, "factor_label": flab, "unit": unit,
                        "response": rcol, "response_label": rlab, "n": int(ok.sum()), "spearman_rho": rho,
                        "spearman_p": p, "std_beta": r, "std_beta_p": pr,
                        "note": "univariate; small-sample exploratory (Tambons with field survey sites)"})

fx = pd.DataFrame(fx_rows)
FX_COLS = ["analysis", "factor", "factor_label", "unit", "response", "response_label", "n", "spearman_rho", "spearman_p",
           "std_beta", "std_beta_se", "std_beta_p", "model_r2", "vif", "slope_per_unit", "q1_mean", "q5_mean",
           "q5_minus_q1", "note"]
fx = fx.reindex(columns=FX_COLS)
fx.to_csv(TAB / "factor_effects_multihost_summary.csv", index=False, float_format="%.6g")

# compact matrices for the report
cs = fx[fx.analysis == "cross_sectional_2020_national"]
mat_rho = cs.pivot(index="factor_label", columns="response", values="spearman_rho").reindex(
    [FLAB[f] for f, _, _ in FACTORS])[[r for r, _ in RESP]]
mat_rho.columns = [RLAB[c] for c in mat_rho.columns]
mat_rho.round(3).reset_index().rename(columns={"factor_label": "Factor"}).to_csv(TAB / "factor_effects_matrix_spearman.csv", index=False)
mat_b = cs.pivot(index="factor_label", columns="response", values="std_beta").reindex(
    [FLAB[f] for f, _, _ in FACTORS])[[r for r, _ in RESP]]
mat_b.columns = [RLAB[c] for c in mat_b.columns]
mat_b.round(3).reset_index().rename(columns={"factor_label": "Factor"}).to_csv(TAB / "factor_effects_matrix_std_beta.csv", index=False)

for _, r in fx.iterrows():
    k = f"factor_{r.analysis.split('_')[0]}_{r.factor}__{r.response}"
    for col in ["spearman_rho", "spearman_p", "std_beta", "std_beta_p", "slope_per_unit", "q1_mean", "q5_mean", "q5_minus_q1"]:
        if pd.notna(r[col]):
            fact(f"{k}_{col}", r[col], 6 if col.endswith("_p") else 4)
for rcol in within:
    fact(f"factor_within_{rcol}_pct_tambons_negative_T_slope", 100 * within[rcol]["frac_neg"], 2)
    fact(f"factor_within_{rcol}_median_T_slope", within[rcol]["median_slope_T"], 5)
fact("factor_cross_sectional_n_tambons", len(fe))
fact("factor_field_chemistry_n_tambons", len(fsub))
for f in vif:
    fact(f"factor_vif_{f}", vif[f], 2)
for rg, v in RAW_FISH.items():
    fact(f"raw_fish_multiplier_{rg}", v, 2)

# 4d SHAP by feature group (restricted covariates excluded)
def shap_group(f: str) -> str:
    if f.startswith("risk_lag"):
        return "Autoregressive risk lags"
    if f.startswith("ode_"):
        return "Mechanistic ODE host states"
    if f.startswith(("H_", "KT_", "active_")):
        return "Snail suitability, KT and activity"
    if f in ("tmean_c", "tmin_c", "tmax_c", "prec_mm", "rh_pct", "srad_wm2", "wind_ms", "et0_mm") or f.startswith(
            ("tmean_roll", "tmean_anom", "prec_sum", "agdd", "dry_days")):
        return "Short-term weather"
    if f in ("elevation_m", "dist_water_km", "water_density", "wetland_agri_frac", "bio_1", "bio_12"):
        return "Static environment and climate normals"
    if f in ("lat", "lon"):
        return "Geographic coordinates"
    if f.startswith(("sin_", "cos_")):
        return "Seasonal calendar"
    if f in ("raw_fish_mult", "ov_prev_prior"):
        return "Behavioural and prevalence priors"
    return "Other"


GROUP_ORDER = ["Autoregressive risk lags", "Mechanistic ODE host states", "Snail suitability, KT and activity",
               "Short-term weather", "Static environment and climate normals", "Geographic coordinates",
               "Seasonal calendar", "Behavioural and prevalence priors", "Other"]
sh = shap[~shap["feature"].str.startswith("p84_")].copy()
sh["group"] = sh["feature"].map(shap_group)
grp_rows = []
for (mname, h), g in list(sh.groupby(["model", "horizon_days"])) + [(("All models", "All"), sh)]:
    tot = g["mean_abs_shap"].sum() if mname != "All models" else None
    if mname == "All models":
        # pooled: average over model x horizon of within-block shares
        shares = []
        for _, gg in sh.groupby(["model", "horizon_days"]):
            s_ = gg.groupby("group")["mean_abs_shap"].sum() / gg["mean_abs_shap"].sum()
            shares.append(s_)
        sh_pool = pd.concat(shares, axis=1).fillna(0).mean(axis=1)
        for grp in GROUP_ORDER:
            if grp in sh_pool.index:
                sub = sh[sh.group == grp]
                top = sub.groupby("feature")["mean_abs_shap"].mean().sort_values(ascending=False)
                grp_rows.append({"model": "All models", "horizon_days": "All", "group": grp,
                                 "sum_mean_abs_shap": float(sub.groupby(["model", "horizon_days"])["mean_abs_shap"].sum().mean()),
                                 "share_pct": 100 * float(sh_pool[grp]), "n_features": sub.feature.nunique(),
                                 "top_feature": top.index[0]})
        continue
    for grp, gg in g.groupby("group"):
        grp_rows.append({"model": mname, "horizon_days": h, "group": grp, "sum_mean_abs_shap": gg["mean_abs_shap"].sum(),
                         "share_pct": 100 * gg["mean_abs_shap"].sum() / tot, "n_features": gg.feature.nunique(),
                         "top_feature": gg.sort_values("mean_abs_shap", ascending=False).feature.iloc[0]})
shg = pd.DataFrame(grp_rows)
shg["group"] = pd.Categorical(shg["group"], GROUP_ORDER, ordered=True)
shg["_hord"] = shg["horizon_days"].map(lambda x: 9999 if str(x) == "All" else int(x))
shg = shg.sort_values(["model", "_hord", "group"]).drop(columns=["_hord"])
shg.round(4).to_csv(TAB / "shap_feature_group_summary.csv", index=False)
top15 = (sh.groupby(["feature", "group"])["mean_abs_shap"].mean().reset_index()
         .sort_values("mean_abs_shap", ascending=False).head(15).reset_index(drop=True))
top15.insert(0, "rank", np.arange(1, len(top15) + 1))
top15.round(6).to_csv(TAB / "shap_top15_features_clean.csv", index=False)
for _, r in shg[shg.model == "All models"].iterrows():
    fact("shap_pooled_share_pct_" + str(r.group).lower().replace(",", "").replace(" ", "_"), r.share_pct, 2)
for _, r in top15.iterrows():
    fact(f"shap_top15_rank{int(r['rank'])}_feature", r.feature)
    fact(f"shap_top15_rank{int(r['rank'])}_mean_abs_shap", r.mean_abs_shap, 6)
fact("shap_models", ", ".join(sorted(sh.model.unique())))
fact("shap_horizons_days", ", ".join(str(x) for x in sorted(sh.horizon_days.unique())))

# ---------------------------------------------------------------------------
# 5. Model-selection tables
# ---------------------------------------------------------------------------
print("5. Model selection ...")
ms = bs.copy()
ms["PICP90_gap"] = (ms["PICP_90"] - 0.90).abs()
rank_spec = {"RMSE": True, "MAE": True, "R2": False, "Pinball_Loss_90": True, "PICP90_gap": True,
             "AUROC_HighRisk": False, "F1_HighRisk": False}
for col, asc in rank_spec.items():
    ms[f"rank_{col}"] = ms[col].rank(ascending=asc, method="min").astype(int)
ms["mean_metric_rank"] = ms[[f"rank_{c}" for c in rank_spec]].mean(axis=1)
ms = ms.merge(fr[["model", "avg_rank"]].rename(columns={"avg_rank": "friedman_avg_rank"}), on="model", how="left")
ms["friedman_position"] = ms["friedman_avg_rank"].rank(method="min").astype(int)
cvm = sbcv.groupby("model")["RMSE"].agg(["mean", "std"]).rename(columns={"mean": "spatial_cv_RMSE_mean", "std": "spatial_cv_RMSE_sd"})
ms = ms.merge(cvm, left_on="model", right_index=True, how="left")
ms["DM_p_vs_M5"] = ms["model"].map(lambda m: float(dm.loc[m, "M5_PI_GeoAI_Ensemble"]) if m != "M5_PI_GeoAI_Ensemble" else np.nan)
ms = ms.sort_values("RMSE").reset_index(drop=True)
ms.insert(0, "rank_overall_RMSE", np.arange(1, len(ms) + 1))
ms.round(6).to_csv(TAB / "model_selection_10model_ranked.csv", index=False)

hw = byh.pivot(index="model", columns="horizon_days", values="RMSE")
hw = hw.loc[ms["model"]]
hw.columns = [f"RMSE_h{c}" for c in hw.columns]
hw.reset_index().round(6).to_csv(TAB / "model_rmse_by_horizon_wide.csv", index=False)
pw = byh.pivot(index="model", columns="horizon_days", values="PICP_90").loc[ms["model"]]
pw.columns = [f"PICP90_h{c}" for c in pw.columns]
pw.reset_index().round(4).to_csv(TAB / "model_picp90_by_horizon_wide.csv", index=False)

cd = float(fr["nemenyi_CD_005"].iloc[0])
best_fr = float(fr["avg_rank"].min())
m = ms.set_index("model")
top3 = []
rat = {
    "M5_PI_GeoAI_Ensemble": "Lowest pooled test RMSE and MAE, highest R2; PICP90 above nominal 0.90; DM test shows significantly lower squared error than all nine alternatives (all p < 0.001); Friedman average rank within the Nemenyi CD of the best-ranked model. Selected as operational primary.",
    "M1_SpatialGAM": "Second-lowest RMSE; interpretable penalized spatial GAM; PICP90 above nominal; statistically indistinguishable from M4 (DM p = {p14:.3f}). Retained as interpretable challenger.",
    "M4_RiverBasin_STGNN": "Third-lowest RMSE; encodes hydrological river-basin graph connectivity between Tambons; PICP90 above nominal; statistically indistinguishable from M1 (DM p = {p14:.3f}). Retained as spatial-structure challenger.",
}
p14 = float(dm.loc["M1_SpatialGAM", "M4_RiverBasin_STGNN"])
for mod in ["M5_PI_GeoAI_Ensemble", "M1_SpatialGAM", "M4_RiverBasin_STGNN"]:
    r = m.loc[mod]
    top3.append({
        "Selection_rank": len(top3) + 1, "Model": mod, "Family": r.family, "RMSE": r.RMSE, "MAE": r.MAE, "R2": r.R2,
        "PICP90": r.PICP_90, "AUROC_HighRisk": r.AUROC_HighRisk, "F1_HighRisk": r.F1_HighRisk,
        "Friedman_avg_rank": r.friedman_avg_rank, "Friedman_rank_gap_to_best": r.friedman_avg_rank - best_fr,
        "Nemenyi_CD_005": cd, "DM_p_vs_M5": (np.nan if mod == "M5_PI_GeoAI_Ensemble" else float(dm.loc[mod, "M5_PI_GeoAI_Ensemble"])),
        "Spatial_CV_RMSE_mean": r.spatial_cv_RMSE_mean, "Rationale": rat[mod].format(p14=p14),
    })
pd.DataFrame(top3).round(6).to_csv(TAB / "model_top3_selection_rationale.csv", index=False)

dmv = []
for mod in ms["model"]:
    if mod == "M5_PI_GeoAI_Ensemble":
        continue
    p = float(dm.loc[mod, "M5_PI_GeoAI_Ensemble"])
    dmv.append({"Model": mod, "RMSE": m.loc[mod, "RMSE"], "RMSE_M5": m.loc["M5_PI_GeoAI_Ensemble", "RMSE"],
                "RMSE_ratio_vs_M5": m.loc[mod, "RMSE"] / m.loc["M5_PI_GeoAI_Ensemble", "RMSE"],
                "DM_p_vs_M5": p, "M5_significantly_better_p05": bool(p < 0.05 and m.loc[mod, "RMSE"] > m.loc["M5_PI_GeoAI_Ensemble", "RMSE"])})
pd.DataFrame(dmv).round(6).to_csv(TAB / "model_dm_vs_M5.csv", index=False)

for _, r in ms.iterrows():
    k = f"model_{r.model}"
    for col in ["RMSE", "MAE", "R2", "Pinball_Loss_90", "PICP_90", "AUROC_HighRisk", "F1_HighRisk", "mean_q90_halfwidth",
                "friedman_avg_rank", "spatial_cv_RMSE_mean", "spatial_cv_RMSE_sd", "DM_p_vs_M5", "mean_metric_rank"]:
        if pd.notna(r[col]):
            fact(f"{k}_{col}", r[col], 6)
    fact(f"{k}_rank_RMSE", r.rank_overall_RMSE)
    fact(f"{k}_friedman_position", r.friedman_position)
fact("friedman_chi2", float(fr["friedman_chi2"].iloc[0]), 4)
fact("friedman_pvalue", float(fr["friedman_pvalue"].iloc[0]), 60)
fact("friedman_n_blocks", int(fr["n_blocks"].iloc[0]))
fact("friedman_blocks_definition", "12 forecast horizons x 6 regions")
fact("nemenyi_CD_005", cd, 4)
fact("friedman_best_avg_rank", best_fr, 4)
fact("friedman_M5_gap_to_best_rank", float(m.loc["M5_PI_GeoAI_Ensemble", "friedman_avg_rank"]) - best_fr, 4)
fact("dm_p_M1_vs_M4", p14, 6)
fact("dm_max_p_vs_M5", float(pd.DataFrame(dmv)["DM_p_vs_M5"].max()), 6)
fact("m0_rmse_ratio_vs_m5", float(m.loc["M0_CoupledODE", "RMSE"] / m.loc["M5_PI_GeoAI_Ensemble", "RMSE"]), 2)
for _, r in byh.iterrows():
    if r.model in ("M5_PI_GeoAI_Ensemble", "M1_SpatialGAM", "M4_RiverBasin_STGNN", "M0_CoupledODE"):
        fact(f"horizon_{r.model}_h{int(r.horizon_days)}_RMSE", r.RMSE, 6)
        fact(f"horizon_{r.model}_h{int(r.horizon_days)}_PICP90", r.PICP_90, 4)
m5h = byh[byh.model == "M5_PI_GeoAI_Ensemble"].set_index("horizon_days")
fact("horizon_M5_RMSE_increase_h1_to_h180_pct", 100 * (m5h.RMSE.loc[180] / m5h.RMSE.loc[1] - 1), 2)
for i, h in enumerate(conf["horizons"]):
    fact(f"conformal_M5_q90_h{h}", conf["M5_PI_GeoAI_Ensemble"]["q_90"][i], 5)
    fact(f"conformal_M5_q95_h{h}", conf["M5_PI_GeoAI_Ensemble"]["q_95"][i], 5)
fact("conformal_n_calibration_rows", conf.get("n_calibration_rows"))
fact("conformal_method", conf.get("method"))

# ---------------------------------------------------------------------------
# 6. Data inventory & calibration facts
# ---------------------------------------------------------------------------
print("6. Inventory facts ...")
fact("n_tambons", static.tambon_id.nunique())
fact("n_provinces", static.province_en.nunique())
fact("n_districts", static.district_en.nunique())
fact("n_regions", static.region.nunique())
fact("n_river_basins", static.river_basin.nunique())
for rg, n in static.region.value_counts().items():
    fact(f"n_tambons_region_{rg}", n)
for rg, n in static.groupby("region").province_en.nunique().items():
    fact(f"n_provinces_region_{rg}", n)
for bsn, n in static.river_basin.value_counts().items():
    fact(f"n_tambons_basin_{bsn}", n)
fact("n_worldclim_bioclim_vars", len([c for c in static.columns if c.startswith("bio_")]))
fact("tambon_elevation_mean_m", static.elevation_m.mean(), 1)
fact("tambon_elevation_max_m", static.elevation_m.max(), 1)
fact("tambon_dist_water_km_median", static.dist_water_km.median(), 3)
fact("tambon_wetland_agri_frac_mean", static.wetland_agri_frac.mean(), 4)

fact("hist_climate_n_records", len(hist))
fact("hist_climate_year_min", int(hist.year.min()))
fact("hist_climate_year_max", int(hist.year.max()))
fact("hist_climate_n_years", hist.year.nunique())
fact("hist_climate_n_provinces", hist.province_en.nunique())
ann = hist.groupby("year").tmean_c.mean()
slope = stats.linregress(ann.index.to_numpy(float), ann.to_numpy(float))
fact("hist_climate_national_tmean_mean_c", float(hist.tmean_c.mean()), 2)
fact("hist_climate_warming_rate_c_per_decade", 10 * slope.slope, 3)
fact("hist_climate_warming_trend_pvalue", slope.pvalue, 8)
fact("hist_climate_annual_prec_national_mean_mm", float(hist.groupby(["province_en", "year"]).prec_mm.sum().mean()), 1)

fact("weather_anchor_n_rows", len(anchors))
fact("weather_anchor_n_anchors", anchors.anchor_id.nunique())
fact("weather_anchor_date_min", str(anchors.date.min().date()))
fact("weather_anchor_date_max", str(anchors.date.max().date()))
for src, n in anchors.source.value_counts().items():
    fact(f"weather_anchor_source_{src}", n)

fact("prevalence_survey_records", int(static.ov_n_surveys.sum()))
fact("prevalence_tambons_surveyed", int((static.ov_n_surveys > 0).sum()))
fact("prevalence_n_tested", int(static.prev_n_tested.sum()))
fact("prevalence_n_positive", int(static.prev_n_positive.sum()))
fact("prevalence_pooled_pct", 100 * static.prev_n_positive.sum() / static.prev_n_tested.sum(), 3)
for yv in (2009, 2014, 2019):
    fact(f"prevalence_tambons_with_{yv}_survey", int(static[f"ov_human_prev_{yv}"].notna().sum()))
    fact(f"prevalence_mean_pct_{yv}", float(static[f"ov_human_prev_{yv}"].mean()), 3)

fact("snail_field_sites", int(static.field_n_sites.sum()))
fact("snail_field_tambons", int((static.field_n_sites > 0).sum()))
for sp in SPECIES:
    fact(f"snail_field_count_total_{sp}", int(static[f"field_{sp}_count"].sum()))
for c in ["field_ph", "field_salinity_ppt", "field_do_mgl", "field_water_temp_c", "field_infection_rate_pct"]:
    fact(f"{c}_mean", static[c].mean(), 3)
    fact(f"{c}_min", static[c].min(), 3)
    fact(f"{c}_max", static[c].max(), 3)
for sp in SPECIES:
    fact(f"sdm_spatial_cv_auc_{sp}", float(sdm[f"sdm_cv_auc_{sp}"].iloc[0]), 4)
    fact(f"sdm_baseline_n_dominant_{sp}", int((sdm.dominant_species == sp).sum()))

fact("kku_hourly_n_rows", len(kku))
fact("kku_n_stations", kku.station_id.nunique())
fact("kku_n_hourly_timestamps", kku.timestamp.nunique())
fact("kku_timestamp_min", str(kku.timestamp.min()))
fact("kku_timestamp_max", str(kku.timestamp.max()))

fact("early_warning_n_rows", len(ew))
fact("early_warning_n_horizons", ew.horizon_day.nunique())
fact("early_warning_horizons", ", ".join(str(int(h)) for h in sorted(ew.horizon_day.unique())))
fact("early_warning_target_date_min", str(pd.to_datetime(ew.target_date).min().date()))
fact("early_warning_target_date_max", str(pd.to_datetime(ew.target_date).max().date()))
for h in (1, 7, 30, 90, 180):
    e = ew[ew.horizon_day == h]
    fact(f"early_warning_h{h}_n_critical", int((e.alert_level == "Critical Alert").sum()))
    fact(f"early_warning_h{h}_composite_mean", float(e.composite_risk.mean()))

fact("cmip6_risk_projection_n_rows", len(proj))
fact("cmip6_risk_projection_n_slices", proj.groupby(["scenario", "year"]).ngroups)
fact("cmip6_tambon_climate_n_rows", len(cmip_tam))
fact("cmip6_province_monthly_n_rows", len(cmip_prov))
fact("cmip6_n_gcms", int(cmip_tam.n_gcms.max()))
fact("cmip6_gcms", "MRI-ESM2-0, MIROC6, BCC-CSM2-MR")

fact("benchmark_n_provinces", panel["n_provinces"])
fact("benchmark_n_daily_weather_days", panel["n_daily_weather_days"])
fact("benchmark_n_origin_timestamps", panel["n_origin_timestamps"])
fact("benchmark_lookback_window_days", panel["lookback_window"])
fact("benchmark_n_tabular_features", panel["n_tabular_features"])
fact("benchmark_n_seq_features", panel["n_seq_features"])
for part in ("train", "cal", "test"):
    fact(f"benchmark_{part}_rows", panel["splits"][f"{part}_rows"])
    fact(f"benchmark_{part}_origins", panel["splits"][f"{part}_origins"])
    fact(f"benchmark_{part}_date_start", panel["splits"][f"{part}_date_range"][0])
    fact(f"benchmark_{part}_date_end", panel["splits"][f"{part}_date_range"][1])
fact("n_benchmark_models", len(bs))

for _, r in labsum.iterrows():
    fact(f"lab_{r.parameter}_r2", r.r2, 4)
    fact(f"lab_{r.parameter}_n_obs", int(r.n_obs))
    fact(f"lab_{r.parameter}_n_temps", int(r.n_temps))
sm = labp["snail_mortality"]
fact("lab_snail_mortality_a", sm["a"], 6)
fact("lab_snail_mortality_b", sm["b"], 6)
aes = labp["snail_aestivation"]
for br in ("air_temp", "water_temp"):
    for kk in ("t50_high", "k_high", "t50_low", "k_low", "r2_high", "r2_low"):
        if kk in aes.get(br, {}):
            fact(f"lab_aestivation_{br}_{kk}", aes[br][kk], 4)
fi = labp["fish_infection"]
fact("lab_fish_infection_T0", fi["t0"], 4)
fact("lab_fish_infection_Tm", fi["tm"], 4)
fmort = labp["fish_mortality"]
fact("lab_fish_mortality_t_opt", fmort["t_opt"], 4)
fact("lab_fish_mortality_mu_min", fmort["mu_min"], 6)
fs_ = labp["snail_infection_fs"]
fact("lab_snail_infection_fs_T0", fs_["t0"], 3)
fact("lab_snail_infection_fs_Tm", fs_["tm"], 3)

for k in ("SSP245", "SSP585"):
    r = mig[(mig.scenario == k) & (mig.year == 2100)].iloc[0]
    for col in ("tmean_national_c", "delta_t_vs_2020_c", "mean_risk_scen", "centroid_shift_km", "centroid_compass",
                "elevation_shift_m", "n_species_turnover", "n_emerging_hotspots", "n_retreating_zones"):
        fact(f"migration_{k}_2100_{col}", r[col], 2 if isinstance(r[col], float) else 4)
fact("migration_mean_risk_base_2020", float(mig.mean_risk_base.iloc[0]), 4)
fact("alert_thresholds", "Critical >= 0.61, Warning >= 0.56, Watch >= 0.50 (composite risk)")
fact("suitability_threshold_H", SUIT_THR, 2)

# baseline 2020 snapshot
for sp in SPECIES:
    fact(f"baseline_2020_n_dominant_{sp}", int((base.dominant_species == sp).sum()))
fact("baseline_2020_n_critical", int((base.alert_level == "Critical Alert").sum()))
fact("baseline_2020_composite_mean", float(base.composite_risk.mean()))
fact("baseline_2020_I_human_mean", float(base.I_human.mean()))
fact("baseline_2020_I_fish_mean", float(base.I_fish.mean()))

(FR / "analysis_facts.json").write_text(json.dumps(FACTS, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"   facts written: {len(FACTS)} keys")

# ---------------------------------------------------------------------------
# 7. Figures
# ---------------------------------------------------------------------------
print("7. Figures ...")
try:
    import geopandas as gpd

    adm1 = gpd.read_file(Path("M:/My Drive/WeatherStation/THA_adm/THA_adm1.shp"))
    if adm1.crs is not None and adm1.crs.to_epsg() != 4326:
        adm1 = adm1.to_crs(4326)
    adm1["geometry"] = adm1.geometry.simplify(0.02, preserve_topology=True)
except Exception as exc:  # pragma: no cover
    print("   basemap unavailable:", exc)
    adm1 = None


def basemap(ax) -> None:
    if adm1 is not None:
        adm1.boundary.plot(ax=ax, color="0.65", linewidth=0.18, zorder=1)
    ax.set_xlim(96.8, 105.9)
    ax.set_ylim(5.4, 21.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, name: str) -> None:
    fig.savefig(FIG / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("   saved", name)


# ---- Fig09 factor effects ----
fig = plt.figure(figsize=(6.5, 8.7))
gs = fig.add_gridspec(3, 2, hspace=0.62, wspace=0.38, left=0.12, right=0.97, top=0.96, bottom=0.06)
ax = fig.add_subplot(gs[0, :])
mrho = cs.pivot(index="factor", columns="response", values="spearman_rho").reindex([f for f, _, _ in FACTORS])[[r for r, _ in RESP]]
mp = cs.pivot(index="factor", columns="response", values="std_beta").reindex([f for f, _, _ in FACTORS])[[r for r, _ in RESP]]
im = ax.imshow(mrho.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
for i in range(mrho.shape[0]):
    for j in range(mrho.shape[1]):
        v, bb = mrho.iat[i, j], mp.iat[i, j]
        ax.text(j, i, f"{v:+.2f}\n({bb:+.2f})", ha="center", va="center", fontsize=5.8,
                color="white" if abs(v) > 0.6 else "black")
ax.set_xticks(range(len(RESP)))
ax.set_xticklabels([r"$H$ Bsg", r"$H$ Bf", r"$H$ Bss", "Fish $I$", "Human $I$", "Composite"], fontsize=6.8)
ax.set_yticks(range(len(FACTORS)))
ax.set_yticklabels([FLAB[f] for f, _, _ in FACTORS], fontsize=6.6)
ax.spines[:].set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label(r"Spearman $\rho$", fontsize=6.5)
cb.ax.tick_params(labelsize=6)
ax.set_title(r"Cross-sectional factor effects, 5,926 Tambons (2020): Spearman $\rho$ (standardized $\beta$)", fontsize=7.5, loc="left")
panel_label(ax, "A", x=-0.28, y=1.02)

RESP_PLOT = [("H_Bsg", C_SP["Bsg"], r"$H$ Bsg", "-"), ("H_Bf", C_SP["Bf"], r"$H$ Bf", "-"), ("H_Bss", C_SP["Bss"], r"$H$ Bss", "-"),
             ("risk_fish", C_FISH, r"Fish $I$", (0, (3, 1.5))), ("risk_human", C_HUMAN, r"Human $I$", (0, (3, 1.5))),
             ("composite_risk", C_COMP, "Composite", (0, (1, 1)))]


def quint_panel(ax, f, xlabel, fmt):
    q = quint[quint.factor == f].sort_values("quintile")
    for rcol, col, lab, ls in RESP_PLOT:
        ax.plot(q.quintile, q[f"mean_{rcol}"], color=col, ls=ls, marker="o", ms=2.8, lw=1.1, label=lab)
    ax.set_xticks(q.quintile)
    ax.set_xticklabels([f"Q{int(a)}\n{fmt.format(b)}" for a, b in zip(q.quintile, q.factor_median)], fontsize=6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean value")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", lw=0.3, alpha=0.5)


ax_b = fig.add_subplot(gs[1, 0]); quint_panel(ax_b, "dist_water_km", "Distance-to-water quintile (median km)", "{:.1f}"); panel_label(ax_b, "B")
ax_c = fig.add_subplot(gs[1, 1]); quint_panel(ax_c, "wetland_agri_frac", "Wetland/paddy fraction quintile (median)", "{:.2f}"); panel_label(ax_c, "C")
handles_q, labels_q = ax_b.get_legend_handles_labels()
fig.legend(handles_q, labels_q, ncol=6, frameon=False, fontsize=6.1, loc="center", bbox_to_anchor=(0.54, 0.652))
ax = fig.add_subplot(gs[2, 0]); quint_panel(ax, "tmean_annual_c", "Mean temperature quintile (median \u00b0C)", "{:.1f}"); panel_label(ax, "D")

ax = fig.add_subplot(gs[2, 1])
labs = [r"$H$ Bsg", r"$H$ Bf", r"$H$ Bss", r"Fish $I$", r"Human $I$", "Comp."]
vals = [within[r]["beta_T"] for r, _ in RESP]
cols = [C_SP["Bsg"], C_SP["Bf"], C_SP["Bss"], C_FISH, C_HUMAN, C_COMP]
ax.bar(range(6), vals, color=cols, edgecolor="black", linewidth=0.4)
for i, (r, _) in enumerate(RESP):
    v = vals[i]
    ax.text(i, v + (0.004 if v >= 0 else -0.004), f"{100*within[r]['frac_neg']:.0f}%", ha="center",
            va="bottom" if v >= 0 else "top", fontsize=5.6)
ax.axhline(0, color="black", lw=0.6)
ax.set_xticks(range(6)); ax.set_xticklabels(labs, fontsize=6.1)
ax.set_ylabel("Change per +1 \u00b0C (within-Tambon)")
ax.set_title("CMIP6 thermal sensitivity, 2020\u20132100\n(labels: % Tambons with negative slope)", fontsize=6.8, loc="left")
lo, hi = min(vals), max(vals)
ax.set_ylim(min(lo * 1.32, -0.01), max(hi * 1.32, 0.01))
ax.grid(axis="y", lw=0.3, alpha=0.5)
panel_label(ax, "E")
save(fig, "Fig09_Factor_Effects_Climate_Wetland_MultiHost.png")

# ---- Fig10 decadal spatial maps ----
fig, axes = plt.subplots(4, 4, figsize=(6.5, 9.4))
plt.subplots_adjust(left=0.06, right=0.995, top=0.955, bottom=0.07, wspace=0.02, hspace=0.12)
for si, s in enumerate(SCEN):
    for di, y in enumerate(DECADES):
        ax = axes[si * 2 + di // 4, di % 4]
        basemap(ax)
        df = SL[(s, y)]
        H = df[["H_Bsg", "H_Bf", "H_Bss"]].to_numpy()
        dom = df["dominant_species"].to_numpy()
        hmax = H.max(axis=1)
        for sp in SPECIES:
            mk = dom == sp
            lo_ = mk & (hmax < SUIT_THR)
            hi_ = mk & (hmax >= SUIT_THR)
            ax.scatter(LON[lo_], LAT[lo_], s=0.55, c=C_SP_LIGHT[sp], linewidths=0, zorder=2, rasterized=True)
            ax.scatter(LON[hi_], LAT[hi_], s=0.55, c=C_SP[sp], linewidths=0, zorder=3, rasterized=True)
        nb = {sp: int((dom == sp).sum()) for sp in SPECIES}
        ax.text(0.015, 0.99, f"{y}", transform=ax.transAxes, fontsize=7.4, fontweight="bold", va="top")
        ax.text(0.98, 0.02, f"Bsg {nb['Bsg']}\nBf {nb['Bf']}\nBss {nb['Bss']}", transform=ax.transAxes,
                fontsize=5.2, ha="right", va="bottom", linespacing=1.15)
        if di % 4 == 0:
            ax.text(-0.07, 0.5, f"{SCEN_LABEL[s]}", transform=ax.transAxes, rotation=90, fontsize=8,
                    fontweight="bold", va="center", ha="center")
handles = []
for sp in SPECIES:
    handles.append(Line2D([], [], marker="o", ls="", color=C_SP[sp], ms=4, label=f"{SP_LABEL_IT[sp]} dominant, $H \\geq 0.5$"))
for sp in SPECIES:
    handles.append(Line2D([], [], marker="o", ls="", color=C_SP_LIGHT[sp], ms=4, label=f"{SP_LABEL_IT[sp]} dominant, $H < 0.5$"))
fig.legend(handles=handles, ncol=2, loc="lower center", frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, 0.0))
fig.suptitle(r"Dominant $\it{Bithynia}$ taxon and habitat suitability across 5,926 Tambons, 2030–2100", fontsize=8.5, y=0.985)
save(fig, "Fig10_Decadal_Bithynia_Spatial_Maps_2030_2100.png")

# ---- Fig11 trajectories ----
fig, axs = plt.subplots(2, 2, figsize=(6.5, 5.6))
plt.subplots_adjust(left=0.1, right=0.98, top=0.87, bottom=0.09, wspace=0.3, hspace=0.38)
PAN = [("H_mean", r"Mean habitat suitability $H$", False, 0.97),
       ("KT_mean", r"Mean thermal transmission index $KT$", True, 0.97),
       ("centroid_shift_km", "Risk-weighted centroid shift vs 2020 (km)", False, 0.54),
       ("n_dominant", "Tambons where taxon is dominant (n)", False, 0.68)]
for ax, (col, ylab, logy, ytxt), lab in zip(axs.ravel(), PAN, "ABCD"):
    ax.axvspan(2100, 2155, facecolor="none", edgecolor="0.72", hatch="////", lw=0, zorder=0)
    for sp in SPECIES:
        for s in SCEN:
            d = nat[((nat.scenario_code == s) | (nat.scenario_code == "baseline")) & (nat.species == sp)].sort_values("year")
            ax.plot(d.year, d[col], color=C_SP[sp], ls=LS_SCEN[s], marker=MK_SCEN[s], ms=2.6, lw=1.1,
                    mfc="white" if s == "SSP245" else C_SP[sp], mew=0.7)
    if logy:
        ax.set_yscale("log")
    ax.set_xlim(2015, 2155)
    ax.set_xticks([2020, 2040, 2060, 2080, 2100, 2125, 2150])
    ax.set_xticklabels(["2020", "2040", "2060", "2080", "2100", "2125*", "2150*"], fontsize=6.3)
    ax.set_ylabel(ylab)
    ax.grid(lw=0.3, alpha=0.5)
    ax.text(0.98, ytxt, "Parametric\nextrapolation", transform=ax.transAxes,
            ha="right", va="top", fontsize=5.5, color="0.3",
            bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=1.2))
    panel_label(ax, lab)
hand = [Line2D([], [], color=C_SP[sp], lw=1.6, label=SP_LABEL_IT[sp]) for sp in SPECIES]
hand += [Line2D([], [], color="0.2", ls=LS_SCEN["SSP245"], marker="o", mfc="white", ms=3, label="SSP2-4.5"),
         Line2D([], [], color="0.2", ls="-", marker="s", ms=3, label="SSP5-8.5"),
         Patch(facecolor="none", edgecolor="0.6", hatch="////", label="2125/2150 extrapolation")]
fig.legend(handles=hand, ncol=3, loc="upper center", frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.995))
save(fig, "Fig11_Bithynia_3Species_Decadal_Trajectories_2030_2150.png")

# ---- Fig12 architecture schematic ----
fig = plt.figure(figsize=(6.5, 8.0))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 124); ax.axis("off")


def block(x, y, w, h, title, lines, color, fs=5.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc="white", ec=color, lw=1.1))
    ax.add_patch(FancyBboxPatch((x, y + h - 4.2), w, 4.2, boxstyle="round,pad=0.25,rounding_size=1.2", fc=color, ec=color, lw=1.1))
    ax.text(x + 1.2, y + h - 2.1, title, fontsize=7, fontweight="bold", color="white", va="center")
    ax.text(x + 1.2, y + h - 5.4, "\n".join(lines), fontsize=fs, va="top", linespacing=1.35)


def arrow(x1, y1, x2, y2, txt=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=1.0, color="0.25"))
    if txt:
        ax.text((x1 + x2) / 2 + 1, (y1 + y2) / 2, txt, fontsize=5.4, color="0.3", va="center", style="italic")


F = FACTS
block(2, 101, 96, 21, "1  Data foundation and spatial hierarchy", [
    f"{F['n_tambons']:,} Tambons | {F['n_provinces']} provinces | {F['n_regions']} regions | {F['n_river_basins']} river basins (South = endemicity-negative control, {F['n_tambons_region_South']:,} Tambons)",
    "WorldClim 2.1 bioclimatic + monthly normals (bio_1–19) | SRTM elevation | GLC2000 land cover | surface-water network",
    f"Historical climate {F['hist_climate_year_min']}–{F['hist_climate_year_max']}: {F['hist_climate_n_records']:,} province-month records | CMIP6 3-GCM ensemble (MRI-ESM2-0, MIROC6, BCC-CSM2-MR)",
    f"Weather engine: {F['weather_anchor_n_rows']:,} anchor-day rows at {F['weather_anchor_n_anchors']} anchors | KKU-MD {F['kku_n_stations']}-station hourly telemetry",
    f"{F['prevalence_survey_records']} OV prevalence survey records ({F['prevalence_tambons_surveyed']} Tambons) | {F['snail_field_sites']} Bithynia field survey sites (pH, salinity, DO, water temperature)",
], "#0072B2")
arrow(50, 101, 50, 97.2)
block(2, 80, 96, 17, "2  Laboratory and field thermal calibration (finite, artefact-free kinetics)", [
    f"Snail mortality  \u03bc_s(T) = {F['lab_snail_mortality_a']:.6f} \u00b7 exp({F['lab_snail_mortality_b']:.4f} \u00b7 (T \u2212 28))   R\u00b2 = {F['lab_snail_mortality_r2']:.4f}  (fixes \u2212log(0) = \u221e)",
    f"Aestivation / cold torpor: dual logistic, t50_high air {F['lab_aestivation_air_temp_t50_high']:.2f} \u00b0C, water {F['lab_aestivation_water_temp_t50_high']:.2f} \u00b0C",
    f"Cercaria-to-fish infection: Bri\u00e8re (T0 {F['lab_fish_infection_T0']:.2f} \u00b0C, Tm {F['lab_fish_infection_Tm']:.1f} \u00b0C) | fish U-shaped mortality (T_opt {F['lab_fish_mortality_t_opt']:.2f} \u00b0C)",
    "Snail infection f_s(T): normalized Bri\u00e8re curve | AGDD recruitment and hatching curves",
], "#009E73")
arrow(26, 80, 26, 76.2); arrow(74, 80, 74, 76.2)
block(2, 56, 46, 20, "3a  Hybrid 3-species Bithynia SDM", [
    "Bsg | Bf | Bss habitat suitability H in [0, 1]",
    "Empirical logistic + random forest on field sites",
    "  (spatial group CV) blended with niche priors:",
    "  temperature, rainfall, elevation, distance to",
    "  water, water density, wetland/paddy fraction,",
    "  salinity, pH, soft biogeographic prior",
], "#E69F00")
block(52, 56, 46, 20, "3b  Coupled 5-host daily ODE", [
    "I_Bsg, I_Bf, I_Bss \u2192 I_fish \u2192 I_human",
    "Active fraction = 1 \u2212 aestivation(T, rainfall)",
    "Thermal transmission index KT per taxon, KT_eff",
    "Regional raw-fish consumption multiplier",
    "Praziquantel MDA clearance term",
    "Exponential-Euler integration (states in [0, 1])",
], "#E69F00")
arrow(48, 66, 52, 66, None)
ax.text(50, 68.2, "H_s", fontsize=5.6, ha="center", style="italic", color="0.3")
arrow(26, 56, 40, 52.2); arrow(74, 56, 60, 52.2)
block(2, 33, 96, 19, "4  Leakage-free 10-model multi-horizon benchmark (12 horizons, 1–180 days)", [
    "M0 Coupled ODE | M1 Spatial GAM | M2a LightGBM | M2b XGBoost | M2c CatBoost | M2d Random Forest |",
    "M3a BiLSTM-Attention | M3b Dilated TCN-Transformer | M4 River-basin ST-GNN | M5 Physics-informed OOF ensemble",
    f"Chronological split: train {F['benchmark_train_rows']:,} / calibration {F['benchmark_cal_rows']:,} / test {F['benchmark_test_rows']:,} rows | split-conformal 90% intervals",
    f"Diebold–Mariano (HLN) | Friedman–Nemenyi ({F['friedman_n_blocks']} blocks) | spatial block CV | TreeSHAP",
    f"Selected: M5 (RMSE {F['model_M5_PI_GeoAI_Ensemble_RMSE']:.6f}, PICP90 {F['model_M5_PI_GeoAI_Ensemble_PICP_90']:.3f}); challengers M1, M4",
], "#CC79A7")
arrow(26, 33, 26, 29.2); arrow(74, 33, 74, 29.2)
block(2, 13, 46, 16, "5a  Unified SSOT live inference", [
    "Single source of truth for every view",
    "Past actual | NOW | future prediction",
    "Day +1 \u2026 +180 risk with conformal bands",
    "4-tier alerts and surveillance actions",
], "#D55E00")
block(52, 13, 46, 16, "5b  CMIP6 decadal projections", [
    "SSP2-4.5 and SSP5-8.5, 2030–2100 every decade",
    "+ flagged parametric extrapolation 2125, 2150",
    "Centroid migration, elevation shift, turnover",
    "What-if: warming \u00d7 MDA \u00d7 hydrology",
], "#D55E00")
arrow(26, 13, 40, 9.7); arrow(74, 13, 60, 9.7)
block(2, 0.8, 96, 8.9, "6  Delivery to public-health users", [
    "Interactive multi-zoom dashboard | FastAPI service | GeoTIFF / GeoPackage export for GIS teams | field-survey retraining loop",
], "#555555", fs=6.2)
save(fig, "Fig12_OV_GeoAI_v3_Architecture_Workflow.png")

# ---- Fig13 hosts & alerts ----
fig, axs = plt.subplots(2, 2, figsize=(6.5, 5.5))
plt.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.1, wspace=0.3, hspace=0.42)
ax = axs[0, 0]
ax.axvspan(2100, 2155, facecolor="none", edgecolor="0.72", hatch="////", lw=0, zorder=0)
for s in SCEN:
    d = hn[(hn.scenario_code == s) | (hn.scenario_code == "baseline")].sort_values("year")
    ax.plot(d.year, d.I_fish_mean, color=C_FISH, ls=LS_SCEN[s], marker=MK_SCEN[s], ms=2.6, lw=1.1, mfc="white" if s == "SSP245" else C_FISH)
    ax.plot(d.year, d.I_human_mean, color=C_HUMAN, ls=LS_SCEN[s], marker=MK_SCEN[s], ms=2.6, lw=1.1, mfc="white" if s == "SSP245" else C_HUMAN)
ax.set_ylabel("Mean equilibrium infection")
ax.set_title("Cyprinid fish and human infection", loc="left")
panel_label(ax, "A")
ax = axs[0, 1]
ax.axvspan(2100, 2155, facecolor="none", edgecolor="0.72", hatch="////", lw=0, zorder=0)
for s, c in zip(SCEN, ["#0072B2", "#D55E00"]):
    d = hn[(hn.scenario_code == s) | (hn.scenario_code == "baseline")].sort_values("year")
    ax.fill_between(d.year, d.composite_risk_p10, d.composite_risk_p90, color=c, alpha=0.15, lw=0)
    ax.plot(d.year, d.composite_risk_mean, color=c, ls=LS_SCEN[s], marker=MK_SCEN[s], ms=2.6, lw=1.1, label=SCEN_LABEL[s])
for thr, nm in [(0.61, "Critical"), (0.56, "Warning"), (0.50, "Watch")]:
    ax.axhline(thr, color="0.5", lw=0.5, ls=":")
    ax.text(2017, thr + 0.005, nm, fontsize=5.2, color="0.35",
            bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=0.4))
ax.set_ylabel("Composite OV risk (mean, P10–P90)")
ax.set_title("Composite risk", loc="left")
ax.legend(frameon=False, loc="lower left")
panel_label(ax, "B")
for a in axs[0]:
    a.set_xlim(2015, 2155)
    a.set_xticks([2020, 2040, 2060, 2080, 2100, 2125, 2150])
    a.set_xticklabels(["2020", "2040", "2060", "2080", "2100", "2125*", "2150*"], fontsize=6.3)
    a.grid(lw=0.3, alpha=0.5)
ax = axs[1, 0]
xs = np.arange(len(YEARS_ALL))
wdt = 0.38
for k, (s, c) in enumerate(zip(SCEN, ["#0072B2", "#D55E00"])):
    d = hn[(hn.scenario_code == s) | (hn.scenario_code == "baseline")].sort_values("year")
    off = (k - 0.5) * wdt
    ax.bar(xs + off, d.n_critical, wdt, color=c, edgecolor="black", lw=0.3, label=f"{SCEN_LABEL[s]} Critical")
    ax.bar(xs + off, d.n_warning, wdt, bottom=d.n_critical, color=c, alpha=0.45, edgecolor="black", lw=0.3,
           label=f"{SCEN_LABEL[s]} Warning")
ax.set_xticks(xs); ax.set_xticklabels([YCOL[y] for y in YEARS_ALL], rotation=60, fontsize=5.8)
ax.set_ylim(0, 6400)
ax.set_ylabel("Tambons (n)")
ax.set_title("Critical and Warning Tambons", loc="left")
ax.legend(frameon=False, fontsize=5.4, ncol=1, loc="upper right")
ax.grid(axis="y", lw=0.3, alpha=0.5)
panel_label(ax, "C")
ax = axs[1, 1]
hr = hosts[hosts.level != "National"]
xs = np.arange(len(REGIONS)); wdt = 0.26
for k, (lab_, s, y, c) in enumerate([("2020 baseline", "baseline", 2020, "0.6"), ("SSP2-4.5 2100", "SSP245", 2100, "#0072B2"),
                                     ("SSP5-8.5 2100", "SSP585", 2100, "#D55E00")]):
    v = [float(hr[(hr.level == rg) & (hr.scenario_code == s) & (hr.year == y)].composite_risk_mean.iloc[0]) for rg in REGIONS]
    ax.bar(xs + (k - 1) * wdt, v, wdt, color=c, edgecolor="black", lw=0.3, label=lab_)
ax.set_xticks(xs); ax.set_xticklabels([r if r != "South" else "South\n(control)" for r in REGIONS], fontsize=6.2)
ax.set_ylabel("Mean composite risk")
ax.set_title("Regional composite risk", loc="left")
ax.legend(frameon=False, fontsize=5.6)
ax.grid(axis="y", lw=0.3, alpha=0.5)
panel_label(ax, "D")
hand = [Line2D([], [], color=C_FISH, lw=1.5, label="Fish $I$"), Line2D([], [], color=C_HUMAN, lw=1.5, label="Human $I$"),
        Line2D([], [], color="0.2", ls=LS_SCEN["SSP245"], marker="o", mfc="white", ms=3, label="SSP2-4.5"),
        Line2D([], [], color="0.2", ls="-", marker="s", ms=3, label="SSP5-8.5"),
        Patch(facecolor="none", edgecolor="0.6", hatch="////", label="Extrapolation 2125/2150")]
fig.legend(handles=hand, ncol=5, loc="upper center", frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, 0.995))
save(fig, "Fig13_Decadal_Fish_Human_Composite_Risk_2030_2150.png")

# ---- Fig14 per-horizon RMSE & PICP ----
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9))
plt.subplots_adjust(left=0.09, right=0.77, top=0.9, bottom=0.17, wspace=0.32)
STY = {"M5_PI_GeoAI_Ensemble": ("#D55E00", "-", 1.8, "o"), "M1_SpatialGAM": ("#0072B2", "-", 1.5, "s"),
       "M4_RiverBasin_STGNN": ("#009E73", "-", 1.5, "^"), "M0_CoupledODE": ("black", (0, (4, 2)), 1.0, "x")}
others = ["M2a_LightGBM", "M2b_XGBoost", "M2c_CatBoost", "M2d_RandomForest", "M3a_BiLSTM_Attn", "M3b_DilatedTCN_Transformer"]
grey = ["0.35", "0.5", "0.62", "0.42", "0.55", "0.7"]
mks = ["v", "D", "P", "*", "<", ">"]
for o, g_, mk in zip(others, grey, mks):
    STY[o] = (g_, (0, (1.5, 1)), 0.8, mk)
for mod in ms["model"]:
    d = byh[byh.model == mod].sort_values("horizon_days")
    c, ls, lw, mk = STY[mod]
    axs[0].plot(d.horizon_days, d.RMSE, color=c, ls=ls, lw=lw, marker=mk, ms=2.6, label=mod.replace("_", " "))
    axs[1].plot(d.horizon_days, d.PICP_90, color=c, ls=ls, lw=lw, marker=mk, ms=2.6)
for a in axs:
    a.set_xscale("log")
    a.set_xticks([1, 3, 7, 15, 30, 60, 180])
    a.set_xticklabels(["1", "3", "7", "15", "30", "60", "180"])
    a.set_xlabel("Forecast horizon (days)")
    a.grid(lw=0.3, alpha=0.5)
axs[0].set_yscale("log")
axs[0].set_ylabel("Test RMSE (log scale)")
axs[0].set_title("Accuracy by horizon", loc="left")
axs[1].axhline(0.90, color="black", lw=0.8, ls=":", label="Nominal 0.90")
axs[1].set_ylabel("PICP (90% conformal interval)")
axs[1].set_title("Interval coverage by horizon", loc="left")
panel_label(axs[0], "A"); panel_label(axs[1], "B")
h0, l0 = axs[0].get_legend_handles_labels()
h0.append(Line2D([], [], color="black", ls=":", lw=0.8))
l0.append("Nominal 0.90 (panel B)")
axs[0].legend(h0, l0, frameon=False, fontsize=5.5, loc="center left", bbox_to_anchor=(2.42, 0.5))
save(fig, "Fig14_10Model_Per_Horizon_RMSE_PICP.png")

# ---------------------------------------------------------------------------
# Self-audit (zero restricted tokens across tables and facts)
# ---------------------------------------------------------------------------
RESTRICTED = ("p84", "cascap", "project 84", "project84")
bad_files = []
for p in sorted(TAB.glob("*.csv")) + [FR / "analysis_facts.json"]:
    txt = p.read_text(encoding="utf-8").lower()
    hits = [w for w in RESTRICTED if w in txt]
    if hits:
        bad_files.append((p.name, hits))
print("\nSelf-audit:")
print("  tables generated:", len(list(TAB.glob("*.csv"))))
print("  figures generated:", len(list(FIG.glob("*.png"))))
print("  restricted-token hits:", bad_files if bad_files else "NONE (clean)")
assert not bad_files, f"Restricted tokens found: {bad_files}"

# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------
print("\nKey checks:")
print("  centroid shift max |diff| vs migration csv:", FACTS["check_species_centroid_shift_max_abs_diff_vs_migration_csv_km"])
print("  hosts vs migration csv max |diff|:", FACTS["check_hosts_vs_migration_csv_max_abs_diff"])
for s in SCEN:
    for sp in SPECIES:
        k = f"nat_{s}_2100_{sp}"
        print(f"  {s} 2100 {sp}: H={FACTS[k+'_H_mean']} dH={FACTS[k+'_H_delta_vs_2020']} shift={FACTS[k+'_centroid_shift_km']}km "
              f"{FACTS[k+'_centroid_compass']} elevP75={FACTS[k+'_suitable_P75_elev_shift_m']} ndom={FACTS[k+'_n_dominant']}")
print("Done.")
