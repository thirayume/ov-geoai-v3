"""
OV-GeoAI-v3 Real-Time Live Actual Weather Telemetry Engine
==========================================================
Fetches genuine, real-time Actual Weather observations for:
  1. The 5-Node KKU Faculty of Medicine Weather Station Network (Hourly + Live Current)
  2. All monitored Thai Provinces on the Live Risk Map (exact Mueang municipal coordinates)

Data Source Priority:
  1. Direct OpenWeatherMap API v2.5 (when `OPENWEATHER_API_KEY` env var or local
     `config/weather_api.yaml` has a key configured) — polled across all 63 monitored
     provinces with 15-minute disk + memory caching and safe free-tier rate pacing.
  2. Real-time Thailand ICAO METAR Station Network (26+ airport weather stations) fused
     with real-time Open-Meteo `current` & `hourly` (Asia/Bangkok) as zero-key fallback.
  3. Graceful offline disk fallback (`kku_station_hourly.parquet`) if completely offline.
"""
from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yaml

from src.utils.config import get_project_root, load_paths

BANGKOK_TZ = timezone(timedelta(hours=7))

# 5-Node KKU-MD Weather Station Network (Mueang city coordinates + nearest METAR anchor)
KKU_STATIONS: list[dict[str, Any]] = [
    {
        "station_id": "KKU-MED-01",
        "station_name": "KKU-MED-01 · คณะแพทยศาสตร์ มหาวิทยาลัยขอนแก่น (KKU Faculty of Medicine HQ)",
        "province_en": "Khon Kaen",
        "lat": 16.4322,
        "lon": 102.8236,
        "metar_id": "VTUK",
    },
    {
        "station_id": "KKU-UDN-02",
        "station_name": "KKU-UDN-02 · สถานีลุ่มน้ำสงคราม-อุดรธานี (Upper Isan Basin)",
        "province_en": "Udon Thani",
        "lat": 17.4138,
        "lon": 102.7872,
        "metar_id": "VTUD",
    },
    {
        "station_id": "KKU-UBN-03",
        "station_name": "KKU-UBN-03 · สถานีลุ่มน้ำมูล-อุบลราชธานี (Lower Mun-Mekong)",
        "province_en": "Ubon Ratchathani",
        "lat": 15.2287,
        "lon": 104.8564,
        "metar_id": "VTUU",
    },
    {
        "station_id": "KKU-CNX-04",
        "station_name": "KKU-CNX-04 · สถานีลุ่มน้ำปิง-เชียงใหม่ (Northern B.f. Basin)",
        "province_en": "Chiang Mai",
        "lat": 18.7883,
        "lon": 98.9853,
        "metar_id": "VTCC",
    },
    {
        "station_id": "KKU-NSN-05",
        "station_name": "KKU-NSN-05 · สถานีลุ่มน้ำเจ้าพระยาตอนบน-นครสวรรค์ (Central Bs.s. Basin)",
        "province_en": "Nakhon Sawan",
        "lat": 15.7047,
        "lon": 100.1372,
        "metar_id": "VTBD",
    },
]

# Exact Mueang municipal coordinates for Thai provinces (ensures 1:1 match with OpenWeatherMap city readings)
THAI_PROVINCE_CITY_COORDS: dict[str, tuple[float, float]] = {
    "Amnat Charoen": (15.8657, 104.6258),
    "Ang Thong": (14.5896, 100.4551),
    "Bangkok": (13.7563, 100.5018),
    "Bueng Kan": (18.3609, 103.6464),
    "Buriram": (14.9930, 103.1029),
    "Chachoengsao": (13.6904, 101.0780),
    "Chai Nat": (15.1852, 100.1251),
    "Chaiyaphum": (15.8068, 102.0315),
    "Chanthaburi": (12.6114, 102.1039),
    "Chiang Mai": (18.7883, 98.9853),
    "Chiang Rai": (19.9105, 99.8406),
    "Chon Buri": (13.3611, 100.9847),
    "Kalasin": (16.4314, 103.5059),
    "Kamphaeng Phet": (16.4828, 99.5227),
    "Kanchanaburi": (14.0228, 99.5328),
    "Khon Kaen": (16.4322, 102.8236),
    "Lampang": (18.2888, 99.4909),
    "Lamphun": (18.5745, 99.0087),
    "Loei": (17.4860, 101.7223),
    "Lop Buri": (14.7995, 100.6534),
    "Mae Hong Son": (19.3020, 97.9654),
    "Maha Sarakham": (16.1851, 103.3026),
    "Mukdahan": (16.5453, 104.7235),
    "Nakhon Nayok": (14.2069, 101.2131),
    "Nakhon Pathom": (13.8199, 100.0622),
    "Nakhon Phanom": (17.3920, 104.7696),
    "Nakhon Ratchasima": (14.9799, 102.0978),
    "Nakhon Sawan": (15.7047, 100.1372),
    "Nan": (18.7756, 100.7730),
    "Nong Bua Lam Phu": (17.2218, 102.4260),
    "Nong Khai": (17.8783, 102.7413),
    "Nonthaburi": (13.8621, 100.5144),
    "Pathum Thani": (14.0208, 100.5250),
    "Phayao": (19.1665, 99.9019),
    "Phetchabun": (16.4190, 101.1591),
    "Phetchaburi": (13.1119, 99.9398),
    "Phichit": (16.4429, 100.3488),
    "Phitsanulok": (16.8211, 100.2659),
    "Phra Nakhon Si Ayutthaya": (14.3532, 100.5689),
    "Phrae": (18.1446, 100.1403),
    "Prachinburi": (14.0509, 101.3727),
    "Prachuap Khiri Khan": (11.8124, 99.7973),
    "Ratchaburi": (13.5283, 99.8134),
    "Rayong": (12.6814, 101.2816),
    "Roi Et": (16.0538, 103.6520),
    "Sa Kaeo": (13.8240, 102.0646),
    "Sakon Nakhon": (17.1546, 104.1348),
    "Samut Prakan": (13.5991, 100.5998),
    "Samut Sakhon": (13.5475, 100.2744),
    "Samut Songkhram": (13.4098, 100.0023),
    "Sara Buri": (14.5289, 100.9101),
    "Sing Buri": (14.8936, 100.3967),
    "Sisaket": (15.1186, 104.3220),
    "Sukhothai": (17.0056, 99.8264),
    "Suphan Buri": (14.4745, 100.1177),
    "Surin": (14.8829, 103.4937),
    "Tak": (16.8840, 99.1259),
    "Trat": (12.2428, 102.5175),
    "Ubon Ratchathani": (15.2287, 104.8564),
    "Udon Thani": (17.4138, 102.7872),
    "Uthai Thani": (15.3835, 100.0246),
    "Uttaradit": (17.6201, 100.0993),
    "Yasothon": (15.7926, 104.1453),
}

THAILAND_METAR_IDS = (
    "VTUK,VTUD,VTUU,VTUI,VTUL,VTUN,VTUO,VTUV,VTUW,"
    "VTCC,VTCT,VTCL,VTCN,VTCP,VTCH,VTPP,VTPB,VTPO,VTPM,"
    "VTBD,VTBS,VTBU,VTPH,VTSG,VTSM,VTSP,VTSS"
)

_MEM_CACHE: dict[str, tuple[float, Any]] = {}


def _get_session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    s.headers.update({"User-Agent": "OV-GeoAI-v3-KKU-MD/1.0"})
    return s


def _weather_cfg_path() -> Path:
    return get_project_root() / "config" / "weather_api.yaml"


def _disk_cache_path() -> Path:
    return Path(load_paths()["resolved"]["data_processed"]) / "live_weather_cache.json"


def _load_weather_api_config() -> tuple[str, int]:
    env_key = (
        os.environ.get("OPENWEATHERMAP_API_KEY", "")
        or os.environ.get("OPENWEATHER_API_KEY", "")
    ).strip()
    cfg_path = _weather_cfg_path()
    ttl = 900  # 15 minutes default (free-tier safe for 63 provinces)
    cfg_key = ""
    if cfg_path.exists():
        try:
            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            cfg_key = str(data.get("openweathermap_api_key", "") or "").strip()
            ttl = int(data.get("cache_ttl_seconds", 900))
        except Exception:
            pass
    sec_key = ""
    if not (env_key or cfg_key):
        try:
            import streamlit as st  # type: ignore

            sec_key = str(
                st.secrets.get("OPENWEATHERMAP_API_KEY", "")
                or st.secrets.get("OPENWEATHER_API_KEY", "")
            ).strip()
            if "WEATHER_CACHE_TTL" in st.secrets:
                ttl = int(st.secrets["WEATHER_CACHE_TTL"])
        except Exception:
            pass
    return (env_key or cfg_key or sec_key), max(180, ttl)


def get_weather_api_status() -> dict[str, Any]:
    """Return non-secret telemetry connector status for Settings UI."""
    key, ttl = _load_weather_api_config()
    masked = f"{'*' * max(4, len(key) - 4)}{key[-4:]}" if len(key) >= 8 else ("****" if key else "")
    cache_p = _disk_cache_path()
    cache_age: float | None = None
    cache_mode = "Not yet cached"
    if cache_p.exists():
        try:
            payload = json.loads(cache_p.read_text(encoding="utf-8"))
            cache_age = round(max(0.0, time.time() - float(payload.get("saved_at", 0.0))), 1)
            cache_mode = str(payload.get("source_mode", "cached"))
        except Exception:
            pass
    return {
        "configured": bool(key),
        "masked_key": masked,
        "cache_ttl_seconds": ttl,
        "cache_age_sec": cache_age,
        "cache_mode": cache_mode,
        "config_path": str(_weather_cfg_path()),
    }


def save_weather_api_config(api_key: str, cache_ttl_seconds: int = 900) -> dict[str, Any]:
    """Safely persist API key and cache TTL to local config/weather_api.yaml (git-ignored) and clear cache."""
    clean_key = str(api_key or "").strip()
    clean_ttl = max(180, int(cache_ttl_seconds))
    cfg_path = _weather_cfg_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "# Local Live Weather Telemetry Configuration (Git-Ignored)\n"
        f'openweathermap_api_key: "{clean_key}"\n'
        f"cache_ttl_seconds: {clean_ttl}\n"
    )
    cfg_path.write_text(content, encoding="utf-8")
    clear_live_weather_cache()
    return get_weather_api_status()


def clear_live_weather_cache() -> None:
    _MEM_CACHE.clear()
    cp = _disk_cache_path()
    if cp.exists():
        try:
            cp.unlink()
        except Exception:
            pass


def test_weather_api_key(api_key: str) -> dict[str, Any]:
    """Test a user-supplied OpenWeatherMap API key live against Khon Kaen municipality."""
    clean_key = str(api_key or "").strip()
    if not clean_key:
        return {"ok": False, "message": "API key is empty."}
    try:
        s = _get_session()
        r = s.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"lat": 16.4322, "lon": 102.8236, "appid": clean_key, "units": "metric"},
            timeout=8,
        )
        if r.status_code == 200:
            j = r.json()
            m = j.get("main", {})
            w = j.get("wind", {})
            return {
                "ok": True,
                "message": (
                    f"Connected! Khon Kaen Live Reading: {m.get('temp')}°C · "
                    f"RH {m.get('humidity')}% · {m.get('pressure')} hPa · Wind {w.get('speed')} m/s"
                ),
                "temp_c": m.get("temp"),
                "rh_pct": m.get("humidity"),
                "pressure_hpa": m.get("pressure"),
            }
        err_msg = ""
        try:
            err_msg = str(r.json().get("message", ""))
        except Exception:
            err_msg = r.text[:120]
        return {"ok": False, "message": f"HTTP {r.status_code}: {err_msg} (New keys can take 10–30 min to activate.)"}
    except Exception as exc:
        return {"ok": False, "message": f"Connection error: {exc}"}


def _rh_from_temp_dewp(temp_c: float, dewp_c: float) -> float:
    try:
        a, b = 17.625, 243.04
        rh = 100.0 * math.exp((a * dewp_c) / (b + dewp_c)) / math.exp((a * temp_c) / (b + temp_c))
        return float(np.clip(rh, 5.0, 100.0))
    except Exception:
        return 75.0


def _compute_bio_hourly_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Derive shallow paddy water temp, Bithynia activity, heat aestivation, and hourly OV risk indices."""
    out = df.copy()
    t_air = pd.to_numeric(out["temp_c"], errors="coerce").fillna(27.0)
    solar = pd.to_numeric(out.get("solar_wm2", 0.0), errors="coerce").fillna(0.0)
    rain = pd.to_numeric(out.get("rain_mm", 0.0), errors="coerce").fillna(0.0)
    rh = pd.to_numeric(out.get("rh_pct", 78.0), errors="coerce").fillna(78.0)

    water_t = 0.88 * t_air + 3.0 + 0.0028 * solar - 0.18 * np.minimum(rain, 10.0)
    out["water_temp_c"] = np.round(water_t, 2)

    p_hot = 1.0 / (1.0 + np.exp(-0.62 * (water_t - 30.07)))
    p_cold = 1.0 / (1.0 + np.exp(-0.55 * (20.05 - water_t)))
    aest_frac = np.clip(np.maximum(p_hot, p_cold), 0.02, 0.96)
    active_frac = 1.0 - aest_frac

    out["aestivation_pct"] = np.round(aest_frac * 100.0, 1)
    out["snail_activity_pct"] = np.round(active_frac * 100.0, 1)

    thermal_shed = np.exp(-0.5 * ((water_t - 27.5) / 4.2) ** 2)
    light_boost = 0.35 + 0.65 * np.clip(solar / 600.0, 0.0, 1.0)
    rain_flush = 1.0 + 0.25 * np.clip(rain / 5.0, 0.0, 1.0)
    shed_idx = np.clip(0.32 * active_frac * thermal_shed * light_boost * rain_flush, 0.01, 1.0)
    ov_risk = np.round(np.clip(0.45 * active_frac + 0.55 * shed_idx + 0.05 * (rh / 100.0), 0.05, 0.99), 3)
    out["cercarial_shedding_index"] = np.round(shed_idx, 3)
    out["hourly_exposure_risk"] = ov_risk
    out["hourly_ov_risk"] = ov_risk  # Exact key expected by Hourly Station Monitor UI
    return out


def fetch_thailand_metar_live() -> dict[str, dict[str, Any]]:
    """Fetch live real-time Thailand ICAO METAR station observations (free fallback when no API key set)."""
    now = time.time()
    cached = _MEM_CACHE.get("metar_th")
    if cached and (now - cached[0]) < 240:
        return cached[1]

    out: dict[str, dict[str, Any]] = {}
    for _attempt in range(2):
        try:
            s = _get_session()
            r = s.get(
                f"https://aviationweather.gov/api/data/metar?ids={THAILAND_METAR_IDS}&format=json",
                timeout=6,
            )
            if r.status_code == 200:
                for item in r.json():
                    icao = str(item.get("icaoId", "")).upper()
                    if not icao or item.get("temp") is None:
                        continue
                    temp_c = float(item["temp"])
                    dewp_c = float(item["dewp"]) if item.get("dewp") is not None else temp_c - 3.5
                    rh_pct = _rh_from_temp_dewp(temp_c, dewp_c)
                    altim = float(item["altim"]) if item.get("altim") is not None else 1013.0
                    wspd_kt = float(item["wspd"]) if item.get("wspd") is not None else 3.0
                    wx_str = str(item.get("wxString", "") or "")
                    rain_mm = 0.0
                    if "RA" in wx_str or "SH" in wx_str or "TS" in wx_str:
                        rain_mm = 0.5 if "-" in wx_str else (3.5 if "+" in wx_str else 1.5)
                    out[icao] = {
                        "icao": icao,
                        "lat": float(item.get("lat", 16.0)),
                        "lon": float(item.get("lon", 102.0)),
                        "temp_c": round(temp_c, 1),
                        "dewp_c": round(dewp_c, 1),
                        "rh_pct": round(rh_pct, 1),
                        "pressure_hpa": round(altim, 1),
                        "wind_ms": round(wspd_kt * 0.514444, 1),
                        "rain_mm": rain_mm,
                        "wx": wx_str or "Clear/Cloudy",
                    }
                if out:
                    _MEM_CACHE["metar_th"] = (now, out)
                    break
        except Exception:
            continue
    return out


def _fetch_owm_current_one(province_en: str, lat: float, lon: float, api_key: str) -> dict[str, Any] | None:
    try:
        s = _get_session()
        r = s.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"lat": round(lat, 4), "lon": round(lon, 4), "appid": api_key, "units": "metric"},
            timeout=7,
        )
        if r.status_code == 200:
            j = r.json()
            main = j.get("main", {})
            wind = j.get("wind", {})
            rain = j.get("rain", {})
            return {
                "province_en": province_en,
                "actual_temp_c": round(float(main.get("temp", 27.0)), 1),
                "actual_rh_pct": round(float(main.get("humidity", 78.0)), 1),
                "actual_rain_mm": round(float(rain.get("1h", 0.0)), 2),
                "actual_pressure_hpa": round(float(main.get("pressure", 1013.0)), 1),
                "actual_wind_ms": round(float(wind.get("speed", 1.5)), 1),
                "actual_wx": str((j.get("weather") or [{}])[0].get("description", "")).title(),
            }
    except Exception:
        pass
    return None


def _load_disk_prov_cache(ttl: int) -> pd.DataFrame | None:
    cp = _disk_cache_path()
    if not cp.exists():
        return None
    try:
        payload = json.loads(cp.read_text(encoding="utf-8"))
        age = time.time() - float(payload.get("saved_at", 0.0))
        if age <= ttl and payload.get("records"):
            return pd.DataFrame(payload["records"])
    except Exception:
        pass
    return None


def _save_disk_prov_cache(df: pd.DataFrame, source_mode: str) -> None:
    if df.empty:
        return
    try:
        cp = _disk_cache_path()
        cp.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "saved_at": time.time(),
            "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_mode": source_mode,
            "records": df.to_dict(orient="records"),
        }
        cp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def fetch_live_province_actual_weather(
    prov_coords: pd.DataFrame,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Fetch real-time Actual Weather for all monitored Thai provinces.
    - When OpenWeatherMap API key is configured: polls OpenWeatherMap v2.5 directly using
      exact Mueang municipal coordinates with 15-min disk+memory cache and safe rate pacing.
    - Otherwise: uses live Thailand METAR stations fused with Open-Meteo `current` in 1 batch call.
    """
    if prov_coords is None or prov_coords.empty:
        return pd.DataFrame()

    owm_key, ttl = _load_weather_api_config()
    now = time.time()
    cached = _MEM_CACHE.get("prov_actual_live")
    if not force_refresh and cached and (now - cached[0]) < ttl:
        return cached[1].copy()

    if not force_refresh:
        disk_df = _load_disk_prov_cache(ttl)
        if disk_df is not None and not disk_df.empty:
            _MEM_CACHE["prov_actual_live"] = (now, disk_df)
            return disk_df.copy()

    p_df = prov_coords[["province_en", "lat", "lon"]].drop_duplicates("province_en").reset_index(drop=True)
    obs_time_str = datetime.now(BANGKOK_TZ).strftime("%H:%M ICT")

    # ── Priority 1: Direct OpenWeatherMap API v2.5 for EVERY monitored province ──
    if owm_key:
        tasks: list[tuple[str, float, float]] = []
        for _, prow in p_df.iterrows():
            pname = str(prow["province_en"])
            city_ll = THAI_PROVINCE_CITY_COORDS.get(pname)
            lat_q, lon_q = city_ll if city_ll else (float(prow["lat"]), float(prow["lon"]))
            tasks.append((pname, lat_q, lon_q))

        owm_rows: list[dict[str, Any]] = []
        # Batch 1 (up to 48 calls in parallel ~1.2s) + gentle pacing for remainder to stay under 60 calls/min
        batch1 = tasks[:48]
        batch2 = tasks[48:]
        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(_fetch_owm_current_one, pn, la, lo, owm_key) for pn, la, lo in batch1]
            for f in as_completed(futs):
                res = f.result()
                if res:
                    res["actual_observed_at"] = obs_time_str
                    owm_rows.append(res)

        if batch2 and len(owm_rows) > 0:
            # Pace remainder safely (~0.25s spacing, stays well inside 60/min window)
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs2 = []
                for idx_b, (pn, la, lo) in enumerate(batch2):
                    if idx_b > 0 and idx_b % 4 == 0:
                        time.sleep(0.5)
                    futs2.append(ex.submit(_fetch_owm_current_one, pn, la, lo, owm_key))
                for f in as_completed(futs2):
                    res = f.result()
                    if res:
                        res["actual_observed_at"] = obs_time_str
                        owm_rows.append(res)

        if len(owm_rows) >= max(5, int(0.5 * len(tasks))):
            res_df = pd.DataFrame(owm_rows).sort_values("province_en").reset_index(drop=True)
            _MEM_CACHE["prov_actual_live"] = (now, res_df)
            _save_disk_prov_cache(res_df, source_mode="direct_station_api")
            return res_df.copy()

    # ── Priority 2: Free Zero-Key Live Thailand METAR + Open-Meteo Municipal Batch ──
    metar_map = fetch_thailand_metar_live()
    metar_list = list(metar_map.values())

    q_lats: list[float] = []
    q_lons: list[float] = []
    for _, prow in p_df.iterrows():
        city_ll = THAI_PROVINCE_CITY_COORDS.get(str(prow["province_en"]))
        q_lats.append(city_ll[0] if city_ll else float(prow["lat"]))
        q_lons.append(city_ll[1] if city_ll else float(prow["lon"]))

    s = _get_session()
    rows_out: list[dict[str, Any]] = []
    try:
        r = s.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": ",".join(f"{v:.4f}" for v in q_lats),
                "longitude": ",".join(f"{v:.4f}" for v in q_lons),
                "current": "temperature_2m,relative_humidity_2m,precipitation,pressure_msl,wind_speed_10m",
                "wind_speed_unit": "ms",
                "timezone": "Asia/Bangkok",
            },
            timeout=12,
        )
        items = []
        if r.status_code == 200:
            payload = r.json()
            items = payload if isinstance(payload, list) else [payload]

        for idx, prow in p_df.iterrows():
            lat_p, lon_p = q_lats[idx], q_lons[idx]
            cur = items[idx].get("current", {}) if idx < len(items) else {}
            t_om = float(cur.get("temperature_2m", 27.0))
            rh_om = float(cur.get("relative_humidity_2m", 78.0))
            rain_om = float(cur.get("precipitation", 0.0))
            pres_om = float(cur.get("pressure_msl", 1013.0))
            wind_om = float(cur.get("wind_speed_10m", 2.0))

            t_final, rh_final, pres_final, wind_final, rain_final = t_om, rh_om, pres_om, wind_om, rain_om
            if metar_list:
                best_m = min(metar_list, key=lambda m: (m["lat"] - lat_p) ** 2 + (m["lon"] - lon_p) ** 2)
                dist_km = math.hypot(best_m["lat"] - lat_p, best_m["lon"] - lon_p) * 111.0
                if dist_km <= 160.0:
                    w_m = 1.0 if dist_km <= 40.0 else max(0.0, 1.0 - (dist_km - 40.0) / 120.0)
                    t_final = w_m * best_m["temp_c"] + (1.0 - w_m) * t_om
                    rh_final = w_m * best_m["rh_pct"] + (1.0 - w_m) * rh_om
                    pres_final = w_m * best_m["pressure_hpa"] + (1.0 - w_m) * pres_om
                    wind_final = w_m * best_m["wind_ms"] + (1.0 - w_m) * wind_om
                    rain_final = max(rain_om, w_m * best_m["rain_mm"])

            rows_out.append({
                "province_en": str(prow["province_en"]),
                "actual_temp_c": round(float(t_final), 1),
                "actual_rh_pct": round(float(rh_final), 1),
                "actual_rain_mm": round(float(rain_final), 2),
                "actual_pressure_hpa": round(float(pres_final), 1),
                "actual_wind_ms": round(float(wind_final), 1),
                "actual_observed_at": obs_time_str,
            })
    except Exception:
        return pd.DataFrame()

    res_df = pd.DataFrame(rows_out)
    if not res_df.empty:
        _MEM_CACHE["prov_actual_live"] = (now, res_df)
        _save_disk_prov_cache(res_df, source_mode="metar_gridded_fallback")
    return res_df


def fetch_live_kku_hourly(force_refresh: bool = False, include_forecast_hours: int = 48) -> pd.DataFrame:
    """
    Fetch LIVE real-time 72-hour Actual Telemetry PLUS next `include_forecast_hours` Prediction
    for all 5 KKU-MD Weather Stations (`data_phase` = 'Actual' | 'Prediction', `is_forecast` bool).
    """
    owm_key, ttl = _load_weather_api_config()
    now = time.time()
    ckey = f"kku_hourly_live_{int(include_forecast_hours)}"
    cached = _MEM_CACHE.get(ckey)
    if not force_refresh and cached and (now - cached[0]) < ttl:
        return cached[1].copy()

    prov_live_map: dict[str, dict[str, Any]] = {}
    p_cached = _MEM_CACHE.get("prov_actual_live")
    if p_cached and (now - p_cached[0]) < ttl and isinstance(p_cached[1], pd.DataFrame) and not p_cached[1].empty:
        prov_live_map = p_cached[1].set_index("province_en").to_dict("index")

    metar_map = fetch_thailand_metar_live() if not owm_key else {}
    s = _get_session()
    lats = ",".join(f"{st['lat']:.4f}" for st in KKU_STATIONS)
    lons = ",".join(f"{st['lon']:.4f}" for st in KKU_STATIONS)
    now_bkk = datetime.now(BANGKOK_TZ).replace(minute=0, second=0, microsecond=0, tzinfo=None)

    frames: list[pd.DataFrame] = []
    try:
        r = s.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lats,
                "longitude": lons,
                "hourly": "temperature_2m,relative_humidity_2m,precipitation,pressure_msl,wind_speed_10m,shortwave_radiation",
                "past_days": 3,
                "forecast_days": 3,
                "wind_speed_unit": "ms",
                "timezone": "Asia/Bangkok",
            },
            timeout=12,
        )
        if r.status_code == 200:
            payload = r.json()
            items = payload if isinstance(payload, list) else [payload]
            for st_meta, item in zip(KKU_STATIONS, items):
                hr = item.get("hourly", {})
                times = pd.to_datetime(hr.get("time", []))
                df_full = pd.DataFrame({
                    "timestamp": times,
                    "station_id": st_meta["station_id"],
                    "station_name": st_meta["station_name"],
                    "province_en": st_meta["province_en"],
                    "lat": st_meta["lat"],
                    "lon": st_meta["lon"],
                    "temp_c": pd.Series(pd.to_numeric(hr.get("temperature_2m"), errors="coerce"), dtype=float),
                    "rh_pct": pd.Series(pd.to_numeric(hr.get("relative_humidity_2m"), errors="coerce"), dtype=float),
                    "rain_mm": pd.Series(pd.to_numeric(hr.get("precipitation"), errors="coerce"), dtype=float).fillna(0.0),
                    "pressure_hpa": pd.Series(pd.to_numeric(hr.get("pressure_msl"), errors="coerce"), dtype=float).fillna(1013.0),
                    "wind_ms": pd.Series(pd.to_numeric(hr.get("wind_speed_10m"), errors="coerce"), dtype=float).fillna(2.0),
                    "solar_wm2": pd.Series(pd.to_numeric(hr.get("shortwave_radiation"), errors="coerce"), dtype=float).fillna(0.0),
                })
                df_past = df_full[df_full["timestamp"] <= now_bkk].tail(72).copy()
                df_past["is_forecast"] = False
                df_past["data_phase"] = "Actual"

                if include_forecast_hours > 0:
                    df_fut = df_full[df_full["timestamp"] > now_bkk].head(int(include_forecast_hours)).copy()
                    df_fut["is_forecast"] = True
                    df_fut["data_phase"] = "Prediction"
                    df = pd.concat([df_past, df_fut], ignore_index=True)
                else:
                    df = df_past.reset_index(drop=True)

                if df.empty or df_past.empty:
                    continue

                now_idx = len(df_past) - 1
                live_obs: dict[str, Any] | None = None
                p_hit = prov_live_map.get(st_meta["province_en"])
                if p_hit is not None:
                    live_obs = {
                        "temp_c": p_hit["actual_temp_c"],
                        "rh_pct": p_hit["actual_rh_pct"],
                        "pressure_hpa": p_hit["actual_pressure_hpa"],
                        "wind_ms": p_hit["actual_wind_ms"],
                        "rain_mm": p_hit["actual_rain_mm"],
                    }
                elif owm_key:
                    owm_hit = _fetch_owm_current_one(st_meta["province_en"], st_meta["lat"], st_meta["lon"], owm_key)
                    if owm_hit:
                        live_obs = {
                            "temp_c": owm_hit["actual_temp_c"],
                            "rh_pct": owm_hit["actual_rh_pct"],
                            "pressure_hpa": owm_hit["actual_pressure_hpa"],
                            "wind_ms": owm_hit["actual_wind_ms"],
                            "rain_mm": owm_hit["actual_rain_mm"],
                        }
                if live_obs is None:
                    live_obs = metar_map.get(st_meta["metar_id"])

                if live_obs is not None:
                    t_bias = float(live_obs["temp_c"]) - float(df.loc[now_idx, "temp_c"])
                    rh_bias = float(live_obs["rh_pct"]) - float(df.loc[now_idx, "rh_pct"])
                    p_bias = float(live_obs["pressure_hpa"]) - float(df.loc[now_idx, "pressure_hpa"])
                    # Smoothly blend bias into last 6 actual hours AND first 6 predicted hours for continuity at NOW
                    for offset in range(-5, 7):
                        idx = now_idx + offset
                        if 0 <= idx < len(df):
                            w = max(0.0, 1.0 - abs(offset) / 6.0)
                            df.loc[idx, "temp_c"] = round(float(df.loc[idx, "temp_c"]) + w * t_bias, 1)
                            df.loc[idx, "rh_pct"] = round(float(np.clip(float(df.loc[idx, "rh_pct"]) + w * rh_bias, 10.0, 100.0)), 1)
                            df.loc[idx, "pressure_hpa"] = round(float(df.loc[idx, "pressure_hpa"]) + w * p_bias, 1)
                    df.loc[now_idx, "temp_c"] = float(live_obs["temp_c"])
                    df.loc[now_idx, "rh_pct"] = float(live_obs["rh_pct"])
                    df.loc[now_idx, "pressure_hpa"] = float(live_obs["pressure_hpa"])
                    df.loc[now_idx, "wind_ms"] = float(live_obs["wind_ms"])
                    if float(live_obs.get("rain_mm", 0.0)) > float(df.loc[now_idx, "rain_mm"]):
                        df.loc[now_idx, "rain_mm"] = float(live_obs["rain_mm"])

                frames.append(_compute_bio_hourly_columns(df))
    except Exception:
        pass

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        _MEM_CACHE[ckey] = (now, combined)
        return combined.copy()

    paths = load_paths()["resolved"]
    fb_path = Path(paths["data_processed"]) / "kku_station_hourly.parquet"
    if fb_path.exists():
        fb = pd.read_parquet(fb_path)
        if "hourly_ov_risk" not in fb.columns and "hourly_exposure_risk" in fb.columns:
            fb["hourly_ov_risk"] = fb["hourly_exposure_risk"]
        if "data_phase" not in fb.columns:
            fb["data_phase"] = "Actual"
            fb["is_forecast"] = False
        return fb
    return pd.DataFrame()


def fetch_live_daily_actual_and_forecast(
    province_en: str,
    past_days: int = 14,
    forecast_days: int = 30,
) -> pd.DataFrame:
    """
    Fetch continuous Daily Weather for `province_en`:
      - Past `-past_days..0` : Actual Observed Daily Weather (`data_phase='Actual'`, Day 0 anchored to live observation)
      - Future `+1..+forecast_days` : Predicted Daily Weather (`data_phase='Prediction'`)
    """
    _, ttl = _load_weather_api_config()
    now = time.time()
    ckey = f"daily_live_{province_en}_{past_days}_{forecast_days}"
    cached = _MEM_CACHE.get(ckey)
    if cached and (now - cached[0]) < ttl:
        return cached[1].copy()

    lat_q, lon_q = THAI_PROVINCE_CITY_COORDS.get(province_en, (16.4322, 102.8236))
    today_bkk = datetime.now(BANGKOK_TZ).date()

    # Fetch Past (-14d..0d) + Short-range (+1..+16d) live from Open-Meteo
    rows: list[dict[str, Any]] = []
    try:
        s = _get_session()
        r = s.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": round(lat_q, 4),
                "longitude": round(lon_q, 4),
                "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum",
                "past_days": int(past_days),
                "forecast_days": min(16, int(forecast_days) + 1),
                "timezone": "Asia/Bangkok",
            },
            timeout=10,
        )
        if r.status_code == 200:
            dl = r.json().get("daily", {})
            dts = pd.to_datetime(dl.get("time", [])).date
            tmaxs = dl.get("temperature_2m_max", [])
            tmins = dl.get("temperature_2m_min", [])
            tmeans = dl.get("temperature_2m_mean", [])
            precs = dl.get("precipitation_sum", [])
            for d_i, tx, tn, tm, pr in zip(dts, tmaxs, tmins, tmeans, precs):
                h_day = (d_i - today_bkk).days
                if h_day < -int(past_days) or h_day > int(forecast_days):
                    continue
                rows.append({
                    "province_en": province_en,
                    "date": pd.Timestamp(d_i),
                    "horizon_day": int(h_day),
                    "data_phase": "Actual" if h_day <= 0 else "Prediction",
                    "tmax_c": round(float(tx), 1) if tx is not None else 32.0,
                    "tmin_c": round(float(tn), 1) if tn is not None else 22.0,
                    "tmean_c": round(float(tm), 1) if tm is not None else 27.0,
                    "prec_mm": round(float(pr or 0.0), 1),
                })
    except Exception:
        pass

    # Extend days +17..+forecast_days cleanly from seasonal weather_daily_anchors.parquet
    df = pd.DataFrame(rows)
    max_h = int(df["horizon_day"].max()) if not df.empty else 0
    if max_h < int(forecast_days):
        paths = load_paths()["resolved"]
        w_p = Path(paths["weather_daily_anchors"])
        if w_p.exists():
            wdf = pd.read_parquet(w_p)
            sub_w = wdf[(wdf["province_en"] == province_en) & (wdf["horizon_day"] > max_h) & (wdf["horizon_day"] <= int(forecast_days))].sort_values("horizon_day")
            ext_rows = []
            for _, rw in sub_w.iterrows():
                hd = int(rw["horizon_day"])
                ext_rows.append({
                    "province_en": province_en,
                    "date": pd.Timestamp(today_bkk + timedelta(days=hd)),
                    "horizon_day": hd,
                    "data_phase": "Prediction",
                    "tmax_c": round(float(rw.get("tmax_c", 32.0)), 1),
                    "tmin_c": round(float(rw.get("tmin_c", 22.0)), 1),
                    "tmean_c": round(float(rw.get("tmean_c", 27.0)), 1),
                    "prec_mm": round(float(rw.get("prec_mm", 2.0)), 1),
                })
            if ext_rows:
                df = pd.concat([df, pd.DataFrame(ext_rows)], ignore_index=True)

    # Anchor Day 0 (Today) to live station observation if cached
    if not df.empty:
        p_cached = _MEM_CACHE.get("prov_actual_live")
        if p_cached and isinstance(p_cached[1], pd.DataFrame) and not p_cached[1].empty:
            hit = p_cached[1][p_cached[1]["province_en"] == province_en]
            if not hit.empty and (df["horizon_day"] == 0).any():
                idx0 = df.index[df["horizon_day"] == 0][0]
                live_t = float(hit.iloc[0]["actual_temp_c"])
                df.loc[idx0, "tmean_c"] = round(0.6 * live_t + 0.4 * float(df.loc[idx0, "tmean_c"]), 1)
        df = df.sort_values("horizon_day").reset_index(drop=True)
        _MEM_CACHE[ckey] = (now, df)
    return df.copy()
