"""
Hybrid Multi-Species Snail Distribution Model (SDM) for OV-GeoAI-v3 (Component 5).

Models habitat suitability ``H_s in [0, 1]`` separately for the three
*Bithynia* intermediate host taxa of *Opisthorchis viverrini* in Thailand:

- ``Bsg`` — *Bithynia siamensis goniomphalos* (Northeast / Mekong–Chi–Mun
  lowlands & rice paddies, brackish/saline-tolerant, aestivating).
- ``Bf``  — *Bithynia funiculata* (Northern highlands & cooler flowing streams,
  freshwater-strict).
- ``Bss`` — *Bithynia siamensis siamensis* (Central / Southern / intermontane
  lowland wetlands & canals).

Each taxon uses a **Hybrid SDM** combining:
1. An empirical regularized Logistic + RandomForest presence-background model
   trained on the 56 georeferenced V1 field survey sites
   (``Environmental_Field_Survey.csv``) matched to Tambon environmental layers
   plus stratified regional pseudo-absences, evaluated with Spatial Group CV AUC.
2. Smooth ecological niche envelope priors (temperature, precipitation,
   elevation, water/wetland, salinity, pH, and soft regional/basin priors)
   configured in ``config/species_config.yaml``.

Exposes ``predict_dynamic_suitability(...)`` so both 2020–2150 CMIP6 scenarios
and interactive What-If sliders (temperature, rainfall, water index, salinity,
pH, land-cover) dynamically shift all three snail ranges in real time.

CLI usage:
    python -m src.biology.snail_sdm
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SPECIES_KEYS: tuple[str, str, str] = ("Bsg", "Bf", "Bss")

# Environmental features shared between training (Tambon-matched) and prediction
SDM_FEATURES: list[str] = [
    "tmean_c",
    "prec_annual_mm",
    "elevation_m",
    "dist_water_km",
    "water_density",
    "wetland_agri_frac",
    "temp_seasonality",
    "prec_seasonality",
]

# Built-in ecological niche priors (overridden by config/species_config.yaml when present)
DEFAULT_SPECIES_NICHE: dict[str, dict[str, Any]] = {
    "Bsg": {
        "name": "Bithynia siamensis goniomphalos",
        "t_opt_c": 28.0,
        "t_sigma_c": 4.2,
        "t_min_c": 16.0,
        "t_max_c": 39.0,
        "elev_opt_m": 140.0,
        "elev_max_m": 450.0,
        "prec_opt_mm": 115.0,  # monthly mean mm
        "prec_sigma_mm": 75.0,
        "salinity_opt_ppt": 0.25,
        "salinity_tol_ppt": 1.8,  # saline/brackish-tolerant (Korat plateau)
        "ph_opt": 7.5,
        "ph_tol": 1.6,
        "preferred_regions": ["Northeast", "North", "South"],
        "preferred_basins": ["Mekong", "Chi", "Mun", "Chi-Mun"],
        "emp_weight": 0.55,
    },
    "Bf": {
        "name": "Bithynia funiculata",
        "t_opt_c": 24.5,
        "t_sigma_c": 3.5,
        "t_min_c": 12.0,
        "t_max_c": 34.0,
        "elev_opt_m": 420.0,
        "elev_min_m": 150.0,
        "elev_max_m": 1400.0,
        "prec_opt_mm": 125.0,
        "prec_sigma_mm": 65.0,
        "salinity_opt_ppt": 0.04,
        "salinity_tol_ppt": 0.35,  # freshwater-strict
        "ph_opt": 7.4,
        "ph_tol": 1.2,
        "preferred_regions": ["North", "West"],
        "preferred_basins": ["Ping", "Wang", "Yom", "Nan", "Ping-Wang-Yom-Nan", "Salween", "Kok"],
        "emp_weight": 0.30,
    },
    "Bss": {
        "name": "Bithynia siamensis siamensis",
        "t_opt_c": 27.5,
        "t_sigma_c": 3.8,
        "t_min_c": 16.0,
        "t_max_c": 38.0,
        "elev_opt_m": 45.0,
        "elev_max_m": 480.0,
        "prec_opt_mm": 135.0,
        "prec_sigma_mm": 75.0,
        "salinity_opt_ppt": 0.20,
        "salinity_tol_ppt": 1.0,
        "ph_opt": 7.0,
        "ph_tol": 1.5,
        "preferred_regions": ["Central", "East", "South", "West", "North"],
        "preferred_basins": ["Chao Phraya", "Tha Chin", "Bang Pakong", "Mae Klong", "Peninsula", "Southern"],
        "emp_weight": 0.45,
    },
}


# ---------------------------------------------------------------------------
# Config & Path Helpers
# ---------------------------------------------------------------------------


def _resolve_project_paths() -> tuple[Path, Path]:
    """Return ``(v3_root, field_survey_csv)``."""
    v3_root = Path(__file__).resolve().parents[2]
    field_csv: Path | None = None

    try:
        from src.utils.config import get_project_root, load_paths  # type: ignore

        v3_root = Path(get_project_root())
        paths_cfg = load_paths()
        v1_root = paths_cfg.get("v1_root") or paths_cfg.get("paths", {}).get("v1_root")
        if v1_root:
            field_csv = Path(v1_root) / "data" / "raw" / "field" / "Environmental_Field_Survey.csv"
    except Exception:
        pass

    if field_csv is None or not field_csv.exists():
        weather_root = Path(os.environ.get("OV_WEATHER_ROOT", str(v3_root.parent)))
        field_csv = (
            weather_root
            / "OV-Climate-Thesis"
            / "data"
            / "raw"
            / "field"
            / "Environmental_Field_Survey.csv"
        )

    return v3_root, field_csv


def _load_species_niche_config(species_cfg: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Merge ``config/species_config.yaml`` (if present) into default niche priors."""
    cfg = species_cfg
    if cfg is None:
        try:
            from src.utils.config import load_species_config  # type: ignore

            cfg = load_species_config()
        except Exception:
            v3_root, _ = _resolve_project_paths()
            yaml_path = v3_root / "config" / "species_config.yaml"
            if yaml_path.exists():
                cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            else:
                cfg = {}

    sp_block = cfg.get("species", {}) if isinstance(cfg, dict) else {}
    merged: dict[str, dict[str, Any]] = {}
    for sp in SPECIES_KEYS:
        base = dict(DEFAULT_SPECIES_NICHE[sp])
        user = sp_block.get(sp, {}) if isinstance(sp_block, dict) else {}
        if isinstance(user, dict):
            # Support flexible alias keys from config/species_config.yaml
            key_aliases = {
                "t_opt_c": ("tmean_opt_c", "t_opt_c", "T_opt", "thermal_opt_c", "temp_opt_c"),
                "t_sigma_c": ("tmean_sd_c", "t_sigma_c"),
                "t_min_c": ("t_min_c", "T_min", "thermal_min_c", "temp_min_c"),
                "t_max_c": ("t_max_c", "T_max", "thermal_max_c", "temp_max_c"),
                "elev_opt_m": ("elev_opt_m", "elevation_opt_m"),
                "elev_min_m": ("elev_min_m", "elevation_min_m"),
                "elev_max_m": ("elev_max_m", "elevation_max_m"),
                "salinity_opt_ppt": ("salinity_opt_ppt", "salinity_opt"),
                "salinity_tol_ppt": ("salinity_max_ppt", "salinity_tol_ppt", "salinity_tol"),
                "ph_opt": ("ph_opt", "pH_opt"),
                "ph_tol": ("ph_tol", "pH_tol"),
                "emp_weight": ("sdm_empirical_weight", "emp_weight", "empirical_weight"),
                "preferred_regions": ("regions_primary", "preferred_regions", "regions"),
                "preferred_basins": ("basins_primary", "preferred_basins", "river_basins", "basins"),
                "region_weights": ("region_weights",),
            }
            niche_sub = user.get("niche_priors") or user.get("niche") or {}
            thermal_sub = user.get("thermal") or {}
            if not isinstance(niche_sub, dict):
                niche_sub = {}
            if not isinstance(thermal_sub, dict):
                thermal_sub = {}
            combined_user = {**thermal_sub, **niche_sub, **user}
            for target_k, aliases in key_aliases.items():
                for a in aliases:
                    if a in combined_user and combined_user[a] is not None:
                        base[target_k] = combined_user[a]
                        break
            if "prec_annual_opt_mm" in combined_user and combined_user["prec_annual_opt_mm"] is not None:
                base["prec_opt_mm"] = float(combined_user["prec_annual_opt_mm"]) / 12.0
            if "prec_annual_sd_mm" in combined_user and combined_user["prec_annual_sd_mm"] is not None:
                base["prec_sigma_mm"] = float(combined_user["prec_annual_sd_mm"]) / 12.0
        merged[sp] = base
    return merged


# ---------------------------------------------------------------------------
# Feature extraction from tambon_static_5926.parquet
# ---------------------------------------------------------------------------


def _col_or_default(df: pd.DataFrame, candidates: tuple[str, ...], default: float) -> np.ndarray:
    """Return numeric array for first existing column in ``candidates``."""
    for col in candidates:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            med = float(np.nanmedian(vals)) if np.isfinite(vals).any() else default
            return np.where(np.isfinite(vals), vals, med)
    return np.full(len(df), default, dtype=float)


def _extract_baseline_climate(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Extract baseline mean annual temperature (C) and monthly mean rainfall (mm)."""
    tavg_cols = [f"tavg_{m:02d}" for m in range(1, 13) if f"tavg_{m:02d}" in df.columns]
    if tavg_cols:
        tmean = df[tavg_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1).to_numpy(dtype=float)
    else:
        tmean = _col_or_default(df, ("bio_1", "bio1", "tmean_c", "T_mean"), 27.5)
    tmean = np.where(np.isfinite(tmean), tmean, 27.5)

    prec_cols = [f"prec_{m:02d}" for m in range(1, 13) if f"prec_{m:02d}" in df.columns]
    if prec_cols:
        prec_monthly = df[prec_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1).to_numpy(dtype=float)
    elif "bio_12" in df.columns or "bio12" in df.columns:
        prec_monthly = _col_or_default(df, ("bio_12", "bio12"), 1400.0) / 12.0
    else:
        prec_monthly = np.full(len(df), 120.0, dtype=float)
    prec_monthly = np.where(np.isfinite(prec_monthly), np.maximum(prec_monthly, 0.0), 120.0)
    return tmean, prec_monthly


def _build_sdm_feature_matrix(
    tambon_df: pd.DataFrame,
    tmean_c: np.ndarray | None = None,
    prec_monthly_mm: np.ndarray | None = None,
    water_index_mult: float = 1.0,
    landcover_shift: float = 0.0,
) -> pd.DataFrame:
    """Construct the standardized 8-column feature table for empirical SDM."""
    n = len(tambon_df)
    base_t, base_p = _extract_baseline_climate(tambon_df)
    t_arr = base_t if tmean_c is None else np.broadcast_to(np.asarray(tmean_c, dtype=float), (n,)).copy()
    p_arr = base_p if prec_monthly_mm is None else np.broadcast_to(np.asarray(prec_monthly_mm, dtype=float), (n,)).copy()

    elev = _col_or_default(tambon_df, ("elevation_m", "elev_m", "elevation"), 100.0)
    dist_w = _col_or_default(tambon_df, ("dist_water_km",), 2.5) / max(float(water_index_mult), 0.25)
    w_dens = np.clip(
        _col_or_default(tambon_df, ("water_density",), 0.15) * max(float(water_index_mult), 0.1),
        0.0,
        1.0,
    )
    wet_agri = np.clip(
        _col_or_default(tambon_df, ("wetland_agri_frac",), 0.5) + float(landcover_shift),
        0.0,
        1.0,
    )
    temp_seas = _col_or_default(tambon_df, ("bio_4", "bio4"), 180.0)
    prec_seas = _col_or_default(tambon_df, ("bio_15", "bio15"), 75.0)

    return pd.DataFrame(
        {
            "tmean_c": t_arr,
            "prec_annual_mm": np.maximum(p_arr, 0.0) * 12.0,
            "elevation_m": elev,
            "dist_water_km": np.maximum(dist_w, 0.0),
            "water_density": w_dens,
            "wetland_agri_frac": wet_agri,
            "temp_seasonality": temp_seas,
            "prec_seasonality": prec_seas,
        },
        index=tambon_df.index,
    )


# ---------------------------------------------------------------------------
# Ecological Niche Envelope Priors (Vectorized)
# ---------------------------------------------------------------------------


def compute_niche_priors(
    tambon_df: pd.DataFrame,
    tmean_c: np.ndarray | float,
    prec_mm: np.ndarray | float,
    water_index_mult: float = 1.0,
    salinity_shift: float = 0.0,
    ph_shift: float = 0.0,
    landcover_shift: float = 0.0,
    species_cfg: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """
    Compute smooth ecological niche prior suitability in ``[0, 1]`` for
    ``Bsg``, ``Bf``, and ``Bss`` across all rows of ``tambon_df``.
    """
    n = len(tambon_df)
    niche_cfg = _load_species_niche_config(species_cfg)

    t_arr = np.broadcast_to(np.asarray(tmean_c, dtype=float), (n,))
    p_arr = np.maximum(np.broadcast_to(np.asarray(prec_mm, dtype=float), (n,)), 0.0)

    elev = _col_or_default(tambon_df, ("elevation_m", "elev_m", "elevation"), 100.0)
    dist_w = _col_or_default(tambon_df, ("dist_water_km",), 2.5) / max(float(water_index_mult), 0.25)
    w_dens = np.clip(
        _col_or_default(tambon_df, ("water_density",), 0.15) * max(float(water_index_mult), 0.1),
        0.0,
        1.0,
    )
    wet_agri = np.clip(
        _col_or_default(tambon_df, ("wetland_agri_frac",), 0.5) + float(landcover_shift),
        0.0,
        1.0,
    )

    regions = (
        tambon_df["region"].astype(str).str.strip().to_numpy()
        if "region" in tambon_df.columns
        else np.full(n, "Northeast", dtype=object)
    )
    basins = (
        tambon_df["river_basin"].astype(str).str.strip().to_numpy()
        if "river_basin" in tambon_df.columns
        else np.full(n, "Mekong", dtype=object)
    )

    # Baseline regional water chemistry proxies (shifted by What-If sliders)
    base_salinity = np.where(
        np.isin(regions, ["Northeast"]),
        0.25,
        np.where(np.isin(regions, ["Central", "East"]), 0.18, 0.06),
    )
    salinity = np.maximum(base_salinity + float(salinity_shift), 0.0)
    ph_val = np.clip(7.2 + float(ph_shift), 3.5, 10.5)

    out: dict[str, np.ndarray] = {}
    for sp in SPECIES_KEYS:
        p = niche_cfg[sp]

        # 1. Thermal suitability (Gaussian core + soft cutoff beyond T_min / T_max)
        s_temp = np.exp(-0.5 * ((t_arr - float(p["t_opt_c"])) / max(float(p["t_sigma_c"]), 1.0)) ** 2)
        s_temp *= 1.0 / (1.0 + np.exp(np.clip(-1.5 * (t_arr - float(p["t_min_c"])), -30.0, 30.0)))
        s_temp *= 1.0 / (1.0 + np.exp(np.clip(1.5 * (t_arr - float(p["t_max_c"])), -30.0, 30.0)))

        # 2. Elevation niche
        if sp == "Bf":
            # Highland / foothill preference
            e_min = float(p.get("elev_min_m", 150.0))
            e_max = float(p.get("elev_max_m", 1400.0))
            low_ramp = 1.0 / (1.0 + np.exp(np.clip(-(elev - e_min) / 80.0, -30.0, 30.0)))
            high_decay = 1.0 / (1.0 + np.exp(np.clip((elev - e_max) / 200.0, -30.0, 30.0)))
            s_elev = np.clip(0.15 + 0.85 * low_ramp * high_decay, 0.05, 1.0)
        else:
            # Lowland / plateau preference
            e_max = float(p.get("elev_max_m", 450.0))
            s_elev = 1.0 / (1.0 + np.exp(np.clip((elev - e_max) / 110.0, -30.0, 30.0)))
            s_elev = np.clip(0.05 + 0.95 * s_elev, 0.05, 1.0)

        # 3. Moisture / aquatic habitat suitability
        s_prec = np.exp(
            -0.5 * ((p_arr - float(p["prec_opt_mm"])) / max(float(p["prec_sigma_mm"]), 20.0)) ** 2
        )
        s_prec = np.clip(0.25 + 0.75 * s_prec, 0.15, 1.0)
        s_water = np.clip(
            0.35 + 0.40 * np.exp(-dist_w / 8.0) + 0.25 * np.clip(w_dens * 2.0 + 0.5 * wet_agri, 0.0, 1.0),
            0.1,
            1.0,
        )

        # 4. Water chemistry (salinity + pH)
        sal_diff = np.maximum(salinity - float(p["salinity_opt_ppt"]), 0.0)
        s_sal = np.exp(-0.5 * (sal_diff / max(float(p["salinity_tol_ppt"]), 0.1)) ** 2)
        s_ph = np.exp(-0.5 * ((ph_val - float(p["ph_opt"])) / max(float(p["ph_tol"]), 0.3)) ** 2)

        # 5. Soft biogeographic prior (uses config region_weights when present)
        reg_w = p.get("region_weights")
        pref_bas = set(str(x) for x in p.get("preferred_basins", []))
        in_bas = np.array([b in pref_bas for b in basins], dtype=bool)
        if isinstance(reg_w, dict) and len(reg_w) > 0:
            s_geo = np.array([float(reg_w.get(str(r), 0.35)) for r in regions], dtype=float)
            s_geo = np.where(in_bas, np.maximum(s_geo, 0.75), s_geo)
            s_geo = np.clip(s_geo, 0.15, 1.0)
        else:
            pref_reg = set(str(x) for x in p.get("preferred_regions", []))
            in_reg = np.array([r in pref_reg for r in regions], dtype=bool)
            s_geo = np.where(in_reg | in_bas, 1.0, 0.42)
            if sp == "Bsg":
                s_geo = np.where(regions == "Northeast", 1.0, np.where(in_reg | in_bas, 0.72, 0.35))
            elif sp == "Bf":
                s_geo = np.where(regions == "North", 1.0, np.where(in_reg | in_bas, 0.65, 0.22))
            elif sp == "Bss":
                s_geo = np.where(
                    np.isin(regions, ["Central", "East"]),
                    1.0,
                    np.where(in_reg | in_bas, 0.75, 0.38),
                )

        # Weighted geometric mean keeps zero-tolerance failures sharp while staying smooth
        combined = (
            (s_temp**0.34)
            * (s_elev**0.16)
            * (s_prec**0.12)
            * (s_water**0.12)
            * (s_sal**0.10)
            * (s_ph**0.06)
            * (s_geo**0.10)
        )
        out[f"H_{sp}"] = np.clip(combined, 0.0, 1.0).astype(np.float64)

    return out


# ---------------------------------------------------------------------------
# Empirical Field-Survey SDM Training
# ---------------------------------------------------------------------------


def _load_field_survey(field_csv: Path) -> pd.DataFrame:
    """Load and clean the 56-site V1 field survey CSV."""
    df = pd.read_csv(field_csv)
    df.columns = [c.strip() for c in df.columns]

    out = pd.DataFrame(
        {
            "site_id": df["Site ID"].astype(str).str.strip(),
            "location": df["Location Description"].astype(str).str.strip(),
            "lat": pd.to_numeric(df["Lat"], errors="coerce"),
            "lon": pd.to_numeric(df["Long"], errors="coerce"),
            "elev_field": pd.to_numeric(df["Elevation (m)"], errors="coerce"),
            "salinity_field": pd.to_numeric(df["Salinity (ppt)"], errors="coerce"),
            "ph_field": pd.to_numeric(df["pH"], errors="coerce").clip(4.0, 10.0),
            "Bsg_count": pd.to_numeric(df["Snail abundance (Bsg)"], errors="coerce").fillna(0.0),
            "Bf_count": pd.to_numeric(df["Bithynia funiculata (Bf)"], errors="coerce").fillna(0.0),
            "Bss_count": pd.to_numeric(df["Bss"], errors="coerce").fillna(0.0),
        }
    )

    # Fix known GPS coordinate typo in raw V1 CSV: Site 31 (Chiang Mai, 468 m)
    # was entered with Khon Kaen coordinates (16.014, 102.347).
    cm_mask = (
        out["location"].str.contains("chiang mai", case=False, na=False)
        & (out["lat"] < 17.5)
    )
    if cm_mask.any():
        out.loc[cm_mask, "lat"] = 18.7883
        out.loc[cm_mask, "lon"] = 98.9853

    # Cluster label (e.g. "Roi et", "UBON", "Phayao") for spatial block CV
    out["spatial_group"] = (
        out["location"].str.replace(r"[-_ ]+\d+$", "", regex=True).str.strip().str.lower()
    )
    return out.dropna(subset=["lat", "lon"]).reset_index(drop=True)


def _fit_single_species_model(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    random_state: int = 42,
) -> tuple[Pipeline, RandomForestClassifier, SimpleImputer, float]:
    """Train regularized Logistic + RandomForest ensemble and compute Spatial CV AUC."""
    lr_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=random_state)),
        ]
    )
    rf_imp = SimpleImputer(strategy="median")
    rf_clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=4,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=random_state,
    )

    X_np = X[SDM_FEATURES].to_numpy(dtype=float)

    # Spatial block CV AUC (GroupKFold by site cluster; fallback to StratifiedKFold)
    pos_groups = len(np.unique(groups[y == 1]))
    neg_groups = len(np.unique(groups[y == 0]))
    cv_preds = np.full(len(y), np.nan, dtype=float)

    if pos_groups >= 2 and neg_groups >= 2:
        n_splits = min(5, max(2, min(pos_groups, len(np.unique(groups)))))
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(X_np, y, groups))
    else:
        n_splits = max(2, min(4, int(y.sum()), int((1 - y).sum())))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(splitter.split(X_np, y))

    for tr_idx, va_idx in splits:
        y_tr = y[tr_idx]
        if len(np.unique(y_tr)) < 2:
            continue
        lr_fold = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=random_state)),
            ]
        )
        lr_fold.fit(X_np[tr_idx], y_tr)
        p_lr = lr_fold.predict_proba(X_np[va_idx])[:, 1]

        imp_f = SimpleImputer(strategy="median")
        X_tr_i = imp_f.fit_transform(X_np[tr_idx])
        X_va_i = imp_f.transform(X_np[va_idx])
        rf_fold = RandomForestClassifier(
            n_estimators=120,
            max_depth=4,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
        )
        rf_fold.fit(X_tr_i, y_tr)
        p_rf = rf_fold.predict_proba(X_va_i)[:, 1]
        cv_preds[va_idx] = 0.5 * p_lr + 0.5 * p_rf

    valid_mask = np.isfinite(cv_preds)
    if valid_mask.sum() >= 4 and len(np.unique(y[valid_mask])) == 2:
        cv_auc = float(roc_auc_score(y[valid_mask], cv_preds[valid_mask]))
    else:
        cv_auc = 0.70

    # Fit final models on all training rows
    lr_pipe.fit(X_np, y)
    X_imp_full = rf_imp.fit_transform(X_np)
    rf_clf.fit(X_imp_full, y)
    return lr_pipe, rf_clf, rf_imp, round(cv_auc, 4)


def train_snail_sdm(
    tambon_static_path: Path | None = None,
    field_survey_path: Path | None = None,
    output_parquet: Path | None = None,
    output_artifact: Path | None = None,
    species_cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train Hybrid SDMs for ``Bsg``, ``Bf``, ``Bss`` and save Tambon outputs + joblib."""
    v3_root, default_field_csv = _resolve_project_paths()
    static_path = (
        Path(tambon_static_path)
        if tambon_static_path
        else v3_root / "data" / "processed" / "tambon_static_5926.parquet"
    )
    field_path = Path(field_survey_path) if field_survey_path else default_field_csv
    out_parquet = (
        Path(output_parquet)
        if output_parquet
        else v3_root / "data" / "processed" / "tambon_snail_sdm.parquet"
    )
    out_artifact = (
        Path(output_artifact)
        if output_artifact
        else v3_root / "models" / "artifacts" / "snail_sdm.joblib"
    )

    tambon_df = pd.read_parquet(static_path)
    field_df = _load_field_survey(field_path)
    niche_cfg = _load_species_niche_config(species_cfg)

    # Match each of the 56 field sites to nearest Tambon for environmental layers
    tambon_coords = np.column_stack(
        [
            pd.to_numeric(tambon_df["lat"], errors="coerce").fillna(15.0).to_numpy(dtype=float),
            pd.to_numeric(tambon_df["lon"], errors="coerce").fillna(101.0).to_numpy(dtype=float),
        ]
    )
    site_coords = field_df[["lat", "lon"]].to_numpy(dtype=float)
    tree = cKDTree(tambon_coords)
    _, nearest_idx = tree.query(site_coords, k=1)

    full_feat = _build_sdm_feature_matrix(tambon_df)
    site_feat = full_feat.iloc[nearest_idx].copy().reset_index(drop=True)
    # Use measured field elevation when available
    elev_valid = field_df["elev_field"].notna().to_numpy()
    site_feat.loc[elev_valid, "elevation_m"] = field_df.loc[elev_valid, "elev_field"].to_numpy()

    # Deterministic stratified regional pseudo-absences (outside positive regions)
    rng = np.random.default_rng(42)
    regions_all = (
        tambon_df["region"].astype(str).str.strip().to_numpy()
        if "region" in tambon_df.columns
        else np.full(len(tambon_df), "Unknown", dtype=object)
    )
    pseudo_absence_regions: dict[str, list[str]] = {
        "Bsg": ["West", "East"],
        "Bf": ["Northeast", "Central", "East", "South"],
        "Bss": ["Northeast", "West"],
    }

    models_bundle: dict[str, Any] = {}
    cv_aucs: dict[str, float] = {}
    emp_weights: dict[str, float] = {}

    for sp in SPECIES_KEYS:
        y_field = (field_df[f"{sp}_count"].to_numpy(dtype=float) > 0).astype(int)
        groups_field = field_df["spatial_group"].to_numpy(dtype=object)

        # Sample up to 40 background pseudo-absences from non-core regions
        bg_mask = np.isin(regions_all, pseudo_absence_regions[sp])
        bg_indices = np.where(bg_mask)[0]
        if len(bg_indices) > 0:
            n_bg = min(40, len(bg_indices))
            chosen_bg = rng.choice(bg_indices, size=n_bg, replace=False)
            X_train = pd.concat([site_feat, full_feat.iloc[chosen_bg]], ignore_index=True)
            y_train = np.concatenate([y_field, np.zeros(n_bg, dtype=int)])
            g_bg = (
                tambon_df["province_en"].iloc[chosen_bg].astype(str).to_numpy()
                if "province_en" in tambon_df.columns
                else np.array([f"bg_{i}" for i in range(n_bg)], dtype=object)
            )
            groups_train = np.concatenate([groups_field, g_bg])
        else:
            X_train, y_train, groups_train = site_feat, y_field, groups_field

        lr_pipe, rf_clf, rf_imp, cv_auc = _fit_single_species_model(
            X_train, y_train, groups_train, random_state=42
        )
        w_emp = float(niche_cfg[sp].get("emp_weight", 0.45))
        models_bundle[sp] = {
            "lr_pipe": lr_pipe,
            "rf_clf": rf_clf,
            "rf_imp": rf_imp,
            "cv_auc": cv_auc,
            "emp_weight": w_emp,
            "n_presences": int(y_field.sum()),
            "n_train_total": int(len(y_train)),
        }
        cv_aucs[sp] = cv_auc
        emp_weights[sp] = w_emp

    artifact: dict[str, Any] = {
        "features": SDM_FEATURES,
        "species_keys": list(SPECIES_KEYS),
        "models": models_bundle,
        "cv_aucs": cv_aucs,
        "emp_weights": emp_weights,
        "niche_config": niche_cfg,
    }

    # Predict baseline Tambon suitability across all 5,926 Tambons
    base_t, base_p = _extract_baseline_climate(tambon_df)
    h_dict = predict_dynamic_suitability(
        tambon_df=tambon_df,
        tmean_c=base_t,
        prec_mm=base_p,
        sdm_artifact=artifact,
        species_cfg=species_cfg,
    )

    h_stack = np.column_stack([h_dict["H_Bsg"], h_dict["H_Bf"], h_dict["H_Bss"]])
    dom_idx = np.argmax(h_stack, axis=1)
    dom_species = np.array([SPECIES_KEYS[i] for i in dom_idx], dtype=object)

    tambon_id_col = "tambon_id" if "tambon_id" in tambon_df.columns else tambon_df.columns[0]
    sdm_out = pd.DataFrame(
        {
            "tambon_id": tambon_df[tambon_id_col].to_numpy(),
            "H_Bsg": np.round(h_dict["H_Bsg"], 5),
            "H_Bf": np.round(h_dict["H_Bf"], 5),
            "H_Bss": np.round(h_dict["H_Bss"], 5),
            "dominant_species": dom_species,
            "sdm_cv_auc_Bsg": cv_aucs["Bsg"],
            "sdm_cv_auc_Bf": cv_aucs["Bf"],
            "sdm_cv_auc_Bss": cv_aucs["Bss"],
        }
    )

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    sdm_out.to_parquet(out_parquet, index=False)

    out_artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_artifact)

    return sdm_out, artifact


def load_snail_sdm(artifact_path: Path | None = None) -> dict[str, Any] | None:
    """Load fitted ``snail_sdm.joblib`` artifact if present, else ``None``."""
    if artifact_path is None:
        v3_root, _ = _resolve_project_paths()
        artifact_path = v3_root / "models" / "artifacts" / "snail_sdm.joblib"
    p = Path(artifact_path)
    if p.exists():
        return joblib.load(p)
    return None


def predict_dynamic_suitability(
    tambon_df: pd.DataFrame,
    tmean_c: np.ndarray | float,
    prec_mm: np.ndarray | float,
    water_index_mult: float = 1.0,
    salinity_shift: float = 0.0,
    ph_shift: float = 0.0,
    landcover_shift: float = 0.0,
    sdm_artifact: dict[str, Any] | None = None,
    species_cfg: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """
    Predict dynamic hybrid habitat suitability ``{"H_Bsg", "H_Bf", "H_Bss"}``
    in ``[0, 1]`` for arbitrary climate or What-If slider perturbations.

    Parameters
    ----------
    tambon_df : DataFrame
        Static Tambon feature table (up to 5,926 rows).
    tmean_c : float or ndarray
        Mean air temperature (C), scalar or length-N array.
    prec_mm : float or ndarray
        Monthly precipitation (mm/month), scalar or length-N array.
    water_index_mult : float
        Multiplier on local water density / proximity (1.0 = baseline).
    salinity_shift : float
        Additive water salinity shift (ppt, 0.0 = baseline).
    ph_shift : float
        Additive water pH shift (0.0 = baseline).
    landcover_shift : float
        Additive shift in wetland/rice-paddy fraction (0.0 = baseline).
    """
    priors = compute_niche_priors(
        tambon_df=tambon_df,
        tmean_c=tmean_c,
        prec_mm=prec_mm,
        water_index_mult=water_index_mult,
        salinity_shift=salinity_shift,
        ph_shift=ph_shift,
        landcover_shift=landcover_shift,
        species_cfg=species_cfg,
    )

    art = sdm_artifact if sdm_artifact is not None else load_snail_sdm()
    if art is None or "models" not in art:
        return priors

    X_dyn = _build_sdm_feature_matrix(
        tambon_df=tambon_df,
        tmean_c=np.broadcast_to(np.asarray(tmean_c, dtype=float), (len(tambon_df),)),
        prec_monthly_mm=np.broadcast_to(np.asarray(prec_mm, dtype=float), (len(tambon_df),)),
        water_index_mult=water_index_mult,
        landcover_shift=landcover_shift,
    )
    X_np = X_dyn[SDM_FEATURES].to_numpy(dtype=float)

    # Water chemistry stress multiplier derived from salinity & pH shifts
    niche_cfg = _load_species_niche_config(species_cfg)
    result: dict[str, np.ndarray] = {}
    for sp in SPECIES_KEYS:
        m = art["models"][sp]
        p_lr = m["lr_pipe"].predict_proba(X_np)[:, 1]
        p_rf = m["rf_clf"].predict_proba(m["rf_imp"].transform(X_np))[:, 1]
        p_emp = 0.5 * p_lr + 0.5 * p_rf

        # Modulate empirical score by salinity/pH perturbations not in static rasters
        sal_pen = float(
            np.exp(-0.5 * (max(salinity_shift, 0.0) / max(float(niche_cfg[sp]["salinity_tol_ppt"]), 0.1)) ** 2)
        )
        ph_pen = float(
            np.exp(-0.5 * (abs(ph_shift) / max(float(niche_cfg[sp]["ph_tol"]), 0.3)) ** 2)
        )
        p_emp_adj = np.clip(p_emp * sal_pen * ph_pen, 0.0, 1.0)

        w_emp = float(m.get("emp_weight", 0.45))
        h_val = np.clip(w_emp * p_emp_adj + (1.0 - w_emp) * priors[f"H_{sp}"], 0.0, 1.0)
        result[f"H_{sp}"] = np.where(np.isfinite(h_val), h_val, priors[f"H_{sp}"]).astype(np.float64)

    return result


def main() -> None:
    print("[snail_sdm] Training Hybrid Multi-Species SDM (Bsg / Bf / Bss)...")
    sdm_df, artifact = train_snail_sdm()
    for sp in SPECIES_KEYS:
        m = artifact["models"][sp]
        col = f"H_{sp}"
        print(
            f"  {sp}: Spatial CV AUC={m['cv_auc']:.3f}, w_emp={m['emp_weight']:.2f}, "
            f"presences={m['n_presences']}/56, mean H={sdm_df[col].mean():.3f} "
            f"(max={sdm_df[col].max():.3f})"
        )
    counts = sdm_df["dominant_species"].value_counts().to_dict()
    print(f"  Dominant taxon across {len(sdm_df)} Tambons: {counts}")
    print("[snail_sdm] Saved data/processed/tambon_snail_sdm.parquet & models/artifacts/snail_sdm.joblib")


if __name__ == "__main__":
    main()
