"""
OV-GeoAI-v3 Config-Driven Regional Surveillance Policy Engine
=============================================================
Reads `config/surveillance_policy.yaml` (never exposed as a UI switch).

Behavior:
  - Through `suppress_until_date` (default 2029-12-31), regions in
    `suppress_regions` (["South"]) are hidden from operational views UNLESS
    confirmed positive POIs have been ingested for specific provinces/tambons
    in `data/ingested/detected_southern_pois.json` (Surgical POI Unlock).
  - After `suppress_until_date`, rows in those regions with confirmed POIs
    (or all rows if `unlock_mode == "region_wide"`) become visible automatically.
"""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml

from src.utils.config import get_project_root, normalise_province

DEFAULT_POLICY: dict[str, Any] = {
    "regional_display_policy": {
        "suppress_regions": ["South"],
        "suppress_until_date": "2029-12-31",
        "auto_enable_on_poi_detection": True,
        "unlock_mode": "surgical_poi",
        "triggers": {
            "min_human_ov_positive": 1,
            "min_snail_ov_positive": 1,
            "min_fish_ov_positive": 1,
        },
        "poi_registry_file": "data/ingested/detected_southern_pois.json",
    },
    "retrain_policy": {
        "backup_before_retrain": True,
        "backup_dir": "models/backups",
        "max_backups_retained": 10,
    },
}


def load_surveillance_policy() -> dict[str, Any]:
    cfg_path = get_project_root() / "config" / "surveillance_policy.yaml"
    if not cfg_path.exists():
        return DEFAULT_POLICY
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    merged = {
        "regional_display_policy": {**DEFAULT_POLICY["regional_display_policy"], **(data.get("regional_display_policy") or {})},
        "retrain_policy": {**DEFAULT_POLICY["retrain_policy"], **(data.get("retrain_policy") or {})},
    }
    return merged


def _poi_registry_path(policy: Optional[dict[str, Any]] = None) -> Path:
    pol = policy or load_surveillance_policy()
    rel = pol["regional_display_policy"].get("poi_registry_file", "data/ingested/detected_southern_pois.json")
    return get_project_root() / rel


def get_detected_southern_pois(policy: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    p = _poi_registry_path(policy)
    if not p.exists():
        return {"provinces": [], "tambons": [], "events": []}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return {
            "provinces": sorted({normalise_province(x) for x in data.get("provinces", []) if x}),
            "tambons": sorted({str(x).strip().lower() for x in data.get("tambons", []) if x}),
            "events": list(data.get("events", [])),
        }
    except Exception:
        return {"provinces": [], "tambons": [], "events": []}


def register_detected_pois(new_events: list[dict[str, Any]]) -> dict[str, Any]:
    """Persist newly detected confirmed POIs in suppressed regions to unlock them surgically."""
    pol = load_surveillance_policy()
    cur = get_detected_southern_pois(pol)
    provs = set(cur["provinces"])
    tams = set(cur["tambons"])
    events = list(cur["events"])

    for ev in new_events:
        prov = normalise_province(ev.get("province_en", ""))
        tam = str(ev.get("tambon_en", "") or "").strip().lower()
        if prov:
            provs.add(prov)
        if prov and tam:
            tams.add(f"{prov.lower()}|{tam}")
        events.append({
            **ev,
            "province_en": prov,
            "detected_at": datetime.now().isoformat(timespec="seconds"),
        })

    out = {
        "provinces": sorted(provs),
        "tambons": sorted(tams),
        "events": events[-500:],
    }
    reg_path = _poi_registry_path(pol)
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def apply_surveillance_policy(
    df: pd.DataFrame,
    as_of_date: Optional[date] = None,
    policy: Optional[dict[str, Any]] = None,
    detected_pois: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Filter operational surveillance DataFrame according to `config/surveillance_policy.yaml`.
    - Before/on `suppress_until_date` (2029-12-31): hides suppressed regions ("South")
      EXCEPT provinces/tambons with confirmed POIs in `detected_southern_pois.json`.
    - After `suppress_until_date`: lifts suppression cleanly (showing POI-confirmed or all rows).
    """
    if df is None or df.empty or "region" not in df.columns:
        return df

    pol = policy or load_surveillance_policy()
    rpol = pol["regional_display_policy"]
    suppress_regions = set(rpol.get("suppress_regions") or [])
    if not suppress_regions:
        return df

    today = as_of_date or date.today()
    until_dt = date.fromisoformat(str(rpol.get("suppress_until_date", "2029-12-31")))
    auto_poi = bool(rpol.get("auto_enable_on_poi_detection", True))
    unlock_mode = str(rpol.get("unlock_mode", "surgical_poi")).lower()
    pois = detected_pois if detected_pois is not None else get_detected_southern_pois(pol)

    in_suppressed = df["region"].astype(str).isin(suppress_regions)
    if not in_suppressed.any():
        return df

    # After suppress_until_date (post 2029-12-31): show confirmed POIs (or full region if region_wide)
    if today > until_dt:
        if unlock_mode == "region_wide":
            return df
        # Post-2029-12-31: show any Southern rows with confirmed POI or positive historical/ingested prevalence
        keep_post = ~in_suppressed
        if pois["provinces"] and "province_en" in df.columns:
            keep_post = keep_post | (in_suppressed & df["province_en"].isin(pois["provinces"]))
        if "ov_human_prev_mean" in df.columns:
            keep_post = keep_post | (in_suppressed & (pd.to_numeric(df["ov_human_prev_mean"], errors="coerce").fillna(0) > 0))
        if "p84_ov_pos" in df.columns:
            keep_post = keep_post | (in_suppressed & (pd.to_numeric(df["p84_ov_pos"], errors="coerce").fillna(0) > 0))
        # If no specific POI columns exist on an aggregated frame after 2029-12-31, allow all rows
        if not any(c in df.columns for c in ("ov_human_prev_mean", "p84_ov_pos")) and not pois["provinces"]:
            return df
        return df[keep_post].copy()

    # On or before suppress_until_date (<= 2029-12-31)
    if not auto_poi or not pois["provinces"]:
        return df[~in_suppressed].copy()

    if unlock_mode == "region_wide":
        return df

    # Surgical POI Unlock: unlock ONLY specific provinces/tambons where confirmed POIs were ingested
    keep = ~in_suppressed
    if "province_en" in df.columns and "tambon_en" in df.columns and pois["tambons"]:
        row_keys = (
            df["province_en"].astype(str).str.lower().str.strip()
            + "|"
            + df["tambon_en"].astype(str).str.lower().str.strip()
        )
        tam_match = row_keys.isin(set(pois["tambons"]))
        if tam_match.any():
            keep = keep | (in_suppressed & tam_match)
        else:
            keep = keep | (in_suppressed & df["province_en"].isin(pois["provinces"]))
    elif "province_en" in df.columns:
        keep = keep | (in_suppressed & df["province_en"].isin(pois["provinces"]))

    return df[keep].copy()


def get_policy_status_summary() -> dict[str, Any]:
    pol = load_surveillance_policy()
    rpol = pol["regional_display_policy"]
    pois = get_detected_southern_pois(pol)
    today = date.today()
    until_dt = date.fromisoformat(str(rpol.get("suppress_until_date", "2029-12-31")))
    return {
        "suppress_regions": rpol.get("suppress_regions", []),
        "suppress_until_date": str(until_dt),
        "suppression_period_active": today <= until_dt,
        "unlock_mode": rpol.get("unlock_mode", "surgical_poi"),
        "detected_poi_provinces": pois["provinces"],
        "detected_poi_tambons_count": len(pois["tambons"]),
        "detected_events_count": len(pois["events"]),
    }
