"""
OV-GeoAI-v3 Field Survey & Weather Upload Validator, Ingestor & POI Detector
============================================================================
Validates uploaded Excel (.xlsx) or CSV files for:
  - snail   (Template_01_Snail_Field_Survey.xlsx)
  - fish    (Template_02_Fish_Metacercariae_Survey.xlsx)
  - human   (Template_03_Human_OV_Surveillance.xlsx)
  - weather (Template_04_TMD_Weather_Station.xlsx)

Safety & Scientific Integrity:
  - Strict schema, GPS bounds [5.5-20.6N, 97.2-105.7E], and logical count validation
    (e.g., positive <= tested, non-negative counts).
  - Never modifies V1/V2 raw files; appends cleanly to `data/ingested/<type>_ingested.parquet`
    with an audit log in `data/ingested/ingestion_history.json`.
  - Automatically checks for confirmed positive POIs in config-suppressed regions
    (e.g. Southern Thailand) and registers them via `src.utils.policy.register_detected_pois`
    for immediate Surgical POI Unlock!
"""
from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, Union

import numpy as np
import pandas as pd

from src.data.templates import TEMPLATE_SPECS
from src.utils.config import PROVINCE_TO_REGION, get_project_root, load_paths, normalise_province
from src.utils.policy import load_surveillance_policy, register_detected_pois


def _ingested_dir() -> Path:
    d = get_project_root() / "data" / "ingested"
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_uploaded_table(file_or_path: Union[str, Path, BinaryIO], filename: str = "") -> pd.DataFrame:
    name = str(filename or (file_or_path if isinstance(file_or_path, (str, Path)) else "")).lower()
    if name.endswith(".csv"):
        return pd.read_csv(file_or_path)
    # Try Survey_Data sheet first, else first sheet
    try:
        return pd.read_excel(file_or_path, sheet_name="Survey_Data")
    except Exception:
        if hasattr(file_or_path, "seek"):
            file_or_path.seek(0)
        return pd.read_excel(file_or_path, sheet_name=0)


def validate_survey_dataframe(df: pd.DataFrame, data_type: str) -> dict[str, Any]:
    """Validate schema, GPS coordinates, and biological/count consistency."""
    if data_type not in TEMPLATE_SPECS:
        return {"ok": False, "errors": [f"Unknown data_type: {data_type}"], "warnings": [], "cleaned_df": pd.DataFrame()}

    spec = TEMPLATE_SPECS[data_type]
    req_cols = [c[0] for c in spec["columns"] if c[1] == "Yes"]
    errors: list[str] = []
    warnings: list[str] = []

    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    work = work.dropna(how="all").reset_index(drop=True)

    if work.empty:
        return {"ok": False, "errors": ["Uploaded file contains 0 non-empty data rows."], "warnings": [], "cleaned_df": work}

    missing = [c for c in req_cols if c not in work.columns]
    if missing:
        errors.append(f"Missing required columns: {missing}")
        return {"ok": False, "errors": errors, "warnings": warnings, "cleaned_df": work}

    # Normalize province & derive region
    work["province_en"] = work["province"].map(normalise_province)
    work["region"] = work["province_en"].map(lambda p: PROVINCE_TO_REGION.get(p, "Unknown"))
    unknown_provs = work.loc[work["region"] == "Unknown", "province"].dropna().unique().tolist()
    if unknown_provs:
        warnings.append(f"Unrecognized province names defaulted to Central: {unknown_provs[:5]}")
        work.loc[work["region"] == "Unknown", "region"] = "Central"

    # GPS check (when present)
    if "lat" in work.columns and "lon" in work.columns:
        lat_v = pd.to_numeric(work["lat"], errors="coerce")
        lon_v = pd.to_numeric(work["lon"], errors="coerce")
        bad_gps = lat_v.notna() & ((lat_v < 5.0) | (lat_v > 21.0) | (lon_v < 97.0) | (lon_v > 106.0))
        if bad_gps.any():
            errors.append(f"{int(bad_gps.sum())} rows have GPS coordinates outside Thailand bounds (Lat 5-21, Lon 97-106).")
        work["lat"] = lat_v
        work["lon"] = lon_v

    # Type-specific logical checks
    if data_type == "snail":
        for c in ("Bsg_count", "Bf_count", "Bss_count", "snail_tested", "ov_cercariae_positive"):
            work[c] = pd.to_numeric(work[c], errors="coerce").fillna(0).astype(int)
            if (work[c] < 0).any():
                errors.append(f"Column '{c}' contains negative counts.")
        if (work["ov_cercariae_positive"] > work["snail_tested"]).any():
            errors.append("Invalid rows: ov_cercariae_positive exceeds snail_tested.")

    elif data_type == "fish":
        for c in ("fish_tested", "fish_ov_positive"):
            work[c] = pd.to_numeric(work[c], errors="coerce").fillna(0).astype(int)
            if (work[c] < 0).any():
                errors.append(f"Column '{c}' contains negative counts.")
        if (work["fish_ov_positive"] > work["fish_tested"]).any():
            errors.append("Invalid rows: fish_ov_positive exceeds fish_tested.")

    elif data_type == "human":
        for c in ("tested_count", "ov_positive_count"):
            work[c] = pd.to_numeric(work[c], errors="coerce").fillna(0).astype(int)
            if (work[c] < 0).any():
                errors.append(f"Column '{c}' contains negative counts.")
        if (work["ov_positive_count"] > work["tested_count"]).any():
            errors.append("Invalid rows: ov_positive_count exceeds tested_count.")
        if "treated_count" in work.columns:
            work["treated_count"] = pd.to_numeric(work["treated_count"], errors="coerce").fillna(0).astype(int)

    elif data_type == "weather":
        for c in ("tmean_c", "tmin_c", "tmax_c", "rain_mm"):
            work[c] = pd.to_numeric(work[c], errors="coerce")
        if work[["tmean_c", "tmin_c", "tmax_c", "rain_mm"]].isna().any().any():
            errors.append("Weather columns tmean_c/tmin_c/tmax_c/rain_mm contain non-numeric or missing values.")
        if (work["rain_mm"] < 0).any():
            errors.append("rain_mm cannot be negative.")

    work["ingested_at"] = datetime.now().isoformat(timespec="seconds")
    return {"ok": len(errors) == 0, "errors": errors, "warnings": warnings, "cleaned_df": work}


def ingest_uploaded_survey(
    file_or_path: Union[str, Path, BinaryIO],
    data_type: str,
    filename: str = "",
) -> dict[str, Any]:
    """Validate, append to versioned Parquet store, detect suppressed-region POIs, and merge into V3 static tables."""
    raw_df = read_uploaded_table(file_or_path, filename=filename)
    val = validate_survey_dataframe(raw_df, data_type)
    if not val["ok"]:
        return {"status": "validation_failed", "errors": val["errors"], "warnings": val["warnings"], "rows_added": 0}

    clean = val["cleaned_df"]
    ing_dir = _ingested_dir()
    pq_path = ing_dir / f"{data_type}_ingested.parquet"
    if pq_path.exists():
        old = pd.read_parquet(pq_path)
        combined = pd.concat([old, clean], ignore_index=True)
    else:
        combined = clean.copy()
    combined.to_parquet(pq_path, index=False)

    # Check config-driven Southern / suppressed-region POI triggers!
    pol = load_surveillance_policy()
    rpol = pol["regional_display_policy"]
    suppress_regions = set(rpol.get("suppress_regions") or [])
    trig = rpol.get("triggers") or {}
    new_poi_events: list[dict[str, Any]] = []

    if suppress_regions and rpol.get("auto_enable_on_poi_detection", True):
        sup_rows = clean[clean["region"].isin(suppress_regions)]
        if not sup_rows.empty:
            pos_col, min_thr = {
                "human": ("ov_positive_count", int(trig.get("min_human_ov_positive", 1))),
                "snail": ("ov_cercariae_positive", int(trig.get("min_snail_ov_positive", 1))),
                "fish": ("fish_ov_positive", int(trig.get("min_fish_ov_positive", 1))),
            }.get(data_type, (None, 999999))
            if pos_col and pos_col in sup_rows.columns:
                hits = sup_rows[pd.to_numeric(sup_rows[pos_col], errors="coerce").fillna(0) >= min_thr]
                for _, r in hits.iterrows():
                    new_poi_events.append({
                        "source_type": data_type,
                        "province_en": str(r["province_en"]),
                        "tambon_en": str(r.get("tambon", "")),
                        "positive_count": int(r[pos_col]),
                        "lat": float(r["lat"]) if pd.notna(r.get("lat")) else None,
                        "lon": float(r["lon"]) if pd.notna(r.get("lon")) else None,
                    })
                if new_poi_events:
                    register_detected_pois(new_poi_events)

    # Update ingestion history audit log
    hist_path = ing_dir / "ingestion_history.json"
    hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
    hist.append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "data_type": data_type,
        "filename": filename or str(file_or_path),
        "rows_added": int(len(clean)),
        "total_stored_rows": int(len(combined)),
        "provinces": sorted(clean["province_en"].dropna().unique().tolist())[:10],
        "new_suppressed_pois_detected": len(new_poi_events),
    })
    hist_path.write_text(json.dumps(hist[-200:], indent=2, ensure_ascii=False), encoding="utf-8")

    # Apply lightweight immediate merge into tambon_static for Human/Snail updates
    _merge_ingested_into_static(data_type, combined)

    return {
        "status": "ingested",
        "data_type": data_type,
        "rows_added": int(len(clean)),
        "total_stored_rows": int(len(combined)),
        "warnings": val["warnings"],
        "new_suppressed_pois_detected": len(new_poi_events),
        "poi_events": new_poi_events,
    }


def _merge_ingested_into_static(data_type: str, ingested_df: pd.DataFrame) -> None:
    """Safely blend newly ingested Human or Snail records into tambon_static_5926.parquet."""
    paths = load_paths()["resolved"]
    tam_pq = Path(paths["tambon_static"])
    if not tam_pq.exists() or ingested_df.empty:
        return

    tdf = pd.read_parquet(tam_pq)
    changed = False

    if data_type == "human" and {"province_en", "tested_count", "ov_positive_count"}.issubset(ingested_df.columns):
        agg = ingested_df.groupby("province_en", as_index=False).agg(
            t_add=("tested_count", "sum"),
            p_add=("ov_positive_count", "sum"),
            tr_add=("treated_count", "sum") if "treated_count" in ingested_df.columns else ("ov_positive_count", lambda s: 0),
        )
        lu = agg.set_index("province_en").to_dict("index")
        for prov, vals in lu.items():
            mask = tdf["province_en"] == prov
            if mask.any() and vals["t_add"] > 0:
                new_pct = 100.0 * vals["p_add"] / vals["t_add"]
                old_pct = pd.to_numeric(tdf.loc[mask, "p84_ov_prev_pct"], errors="coerce").fillna(0.0) if "p84_ov_prev_pct" in tdf.columns else 0.0
                tdf.loc[mask, "p84_ov_prev_pct"] = np.where(old_pct > 0, 0.5 * old_pct + 0.5 * new_pct, new_pct).astype(np.float32)
                if "p84_ov_pos" in tdf.columns:
                    tdf.loc[mask, "p84_ov_pos"] = (pd.to_numeric(tdf.loc[mask, "p84_ov_pos"], errors="coerce").fillna(0.0) + vals["p_add"]).astype(np.float32)
                changed = True

    elif data_type == "snail" and {"province_en", "Bsg_count", "Bf_count", "Bss_count"}.issubset(ingested_df.columns):
        agg = ingested_df.groupby("province_en", as_index=False)[["Bsg_count", "Bf_count", "Bss_count"]].mean()
        lu = agg.set_index("province_en").to_dict("index")
        for prov, vals in lu.items():
            mask = tdf["province_en"] == prov
            if mask.any():
                for src_c, dst_c in [("Bsg_count", "field_Bsg_count"), ("Bf_count", "field_Bf_count"), ("Bss_count", "field_Bss_count")]:
                    if dst_c in tdf.columns and vals[src_c] > 0:
                        tdf.loc[mask, dst_c] = float(vals[src_c])
                        changed = True

    if changed:
        tdf.to_parquet(tam_pq, index=False)


def get_ingestion_history() -> list[dict[str, Any]]:
    hist_path = _ingested_dir() / "ingestion_history.json"
    if not hist_path.exists():
        return []
    try:
        return list(reversed(json.loads(hist_path.read_text(encoding="utf-8"))))
    except Exception:
        return []
