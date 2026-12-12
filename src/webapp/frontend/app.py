"""
OV-GeoAI-v3 Clinical Bio-Surveillance & GeoAI Forecasting Platform (Streamlit, Port 8502)
=========================================================================================
- Default Theme: Medical Clinical Light (SOC Bio-Defense Dark available in Settings)
- Global Localization: English (Default) & Thai (switchable in Settings tab)
- Regional Display Policy: Governed strictly by config/surveillance_policy.yaml (never editable in UI)
- KKU-MD Weather Station Network (Faculty of Medicine, Khon Kaen University) Hourly & Daily Telemetry
- Ultra-Smooth 60-Frame Bio-Hazard Outbreak Time-Lapse & What-If Simulator
- Complete 10-Model AI Comparative Charts & 300-600 DPI Dissertation Asset Studio
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

_PROJ_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from src.utils.config import load_paths  # noqa: E402
from src.utils.policy import apply_surveillance_policy  # noqa: E402

st.set_page_config(
    page_title="OV-GeoAI-v3 · KKU-MD Clinical Bio-Surveillance Platform",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session Defaults (Medical Light + English + Ultra-Smooth + 5m Auto-Refresh)
if "lang" not in st.session_state:
    st.session_state["lang"] = "en"
if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "light"
if "tl_smoothness" not in st.session_state:
    st.session_state["tl_smoothness"] = "ultra"  # ultra=60, balanced=36, fast=20
if "auto_refresh_sec" not in st.session_state:
    st.session_state["auto_refresh_sec"] = 300  # default 5 min (300s)
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "overview"
if "poi_filter_province" not in st.session_state:
    st.session_state["poi_filter_province"] = None  # None | "__ALL_ELEVATED__" | "<province_en>"

# ── Global EN / TH Translation Dictionary ────────────────────────────────────
I18N: dict[str, dict[str, str]] = {
    "app_title": {
        "en": "OV-GeoAI-v3 · Clinical Bio-Surveillance & Multi-Host Forecasting Platform",
        "th": "OV-GeoAI-v3 · แพลตฟอร์มเฝ้าระวังและพยากรณ์พยาธิใบไม้ตับระดับคลินิกและสาธารณสุข",
    },
    "app_subtitle": {
        "en": "Opisthorchis viverrini (Bs.g. · B.f. · Bs.s. → Cyprinid Fish → Human) · 5,926 Sub-districts · Weather Station: Faculty of Medicine, Khon Kaen University (KKU-MED-01)",
        "th": "พยาธิใบไม้ตับ (Bs.g. · B.f. · Bs.s. → ปลาเกล็ดขาว Cyprinid → คน) · 5,926 ตำบล · สถานีตรวจวัดอากาศ: คณะแพทยศาสตร์ มหาวิทยาลัยขอนแก่น (KKU-MED-01)",
    },
    "telemetry_live": {
        "en": "● LIVE · KKU-MD STATION ONLINE",
        "th": "● ออนไลน์ · สถานีอากาศ คณะแพทย์ มข.",
    },
    "station_caption": {
        "en": "KKU Faculty of Medicine Weather Station Network (5-Node Basin Telemetry)",
        "th": "เครือข่ายสถานีตรวจวัดสภาพอากาศ คณะแพทยศาสตร์ มหาวิทยาลัยขอนแก่น (5 ลุ่มน้ำ)",
    },
    "sidebar_title": {
        "en": "🏥 KKU-MD Clinical Surveillance",
        "th": "🏥 ศูนย์เฝ้าระวัง คณะแพทยศาสตร์ มข.",
    },
    "region_filter": {"en": "Region Filter", "th": "เลือกภูมิภาค"},
    "province_filter": {"en": "Inspect Province", "th": "เลือกจังหวัด"},
    "horizon_slider": {"en": "Active Forecast Horizon (Days)", "th": "ระยะพยากรณ์ล่วงหน้า (วัน)"},
    "all_regions": {"en": "All Monitored Regions", "th": "ทุกภูมิภาคที่เฝ้าระวัง"},
    "all_provinces": {"en": "All Provinces", "th": "ทุกจังหวัด"},
    "tab_overview": {"en": "🏥 Population Health Overview", "th": "🏥 ภาพรวมสุขภาพประชากร"},
    "tab_hourly": {"en": "⏱️ Hourly Station Monitor", "th": "⏱️ ข้อมูลรายชั่วโมง (KKU-MD)"},
    "tab_daily": {"en": "📅 Weekly / 30-Day Daily View", "th": "📅 เฝ้าระวังรายสัปดาห์ / 30 วัน"},
    "tab_timelapse": {"en": "☣️ Bio-Hazard Time-Lapse & Sim", "th": "☣️ แผนที่ Time-Lapse และจำลองการระบาด"},
    "tab_lifecycle": {"en": "🐌 3-Species Life Cycle", "th": "🐌 วงจรชีวิตหอย 3 สปีชีส์"},
    "tab_benchmark": {"en": "🤖 10-Model Benchmark & Charts", "th": "🤖 เปรียบเทียบ 10 โมเดล AI & กราฟ"},
    "tab_assets": {"en": "📚 Dissertation Assets Studio", "th": "📚 คลังรูปภาพและตารางวิทยานิพนธ์"},
    "tab_ingest": {"en": "📥 Data Templates & Retrain", "th": "📥 Template นำเข้าข้อมูล & Retrain"},
    "tab_settings": {"en": "⚙️ Settings", "th": "⚙️ ตั้งค่าระบบ"},
    "kpi_safety": {"en": "Population Bio-Safety Score", "th": "ดัชนีความปลอดภัยทางชีวภาพ"},
    "kpi_highrisk": {"en": "High-Risk Sub-districts", "th": "สัดส่วนตำบลความเสี่ยงสูง"},
    "kpi_alerts": {"en": "Active Critical Bio-Alerts", "th": "ตำบลแจ้งเตือนระดับวิกฤต"},
    "kpi_coverage": {"en": "Monitored Sub-districts", "th": "จำนวนตำบลที่เฝ้าระวัง"},
    "live_risk_map": {"en": "🗺️ Live Sub-district (Tambon) Risk Map", "th": "🗺️ แผนที่ความเสี่ยงระดับตำบล"},
    "surv_traj": {"en": "📈 Disease Surveillance Trajectory (Day +1 to +180)", "th": "📈 แนวโน้มการเฝ้าระวังโรค (วัน +1 ถึง +180)"},
    "intervention_board": {"en": "🚑 Clinical & Public Health Intervention Board", "th": "🚑 แผนปฏิบัติการควบคุมโรคและเฝ้าระวัง"},
    "regional_gap": {"en": "📊 Regional Risk Distribution", "th": "📊 การกระจายความเสี่ยงรายภูมิภาค"},
    "priority_alerts": {"en": "🚨 Priority Sub-district Alerts", "th": "🚨 รายชื่อตำบลเฝ้าระวังเร่งด่วน"},
}


def T(key: str) -> str:
    lang = st.session_state.get("lang", "en")
    entry = I18N.get(key)
    if not entry:
        return key
    return entry.get(lang, entry.get("en", key))


# ── Friendly Display Names for All 10 Research Models ────────────────────────
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "M0_CoupledODE": "M0 · Coupled 5-Host Daily ODE (Mechanistic)",
    "M1_SpatialGAM": "M1 · Spatial Penalized GAM (Statistical)",
    "M2a_LightGBM": "M2 · LightGBM Multi-Horizon (GBDT)",
    "M2b_XGBoost": "M3 · XGBoost Multi-Horizon (GBDT)",
    "M2c_CatBoost": "M4 · CatBoost Multi-Horizon (Oblivious GBDT)",
    "M2d_RandomForest": "M5 · Random Forest Multi-Output (Bagging)",
    "M3a_BiLSTM_Attn": "M6 · BiLSTM + Temporal Attention (Deep RNN)",
    "M3b_DilatedTCN_Transformer": "M7 · Dilated TCN + Self-Attention Transformer",
    "M4_RiverBasin_STGNN": "M8 · River-Basin Spatiotemporal GNN (ST-GNN)",
    "M5_PI_GeoAI_Ensemble": "M9 · Physics-Informed OOF GeoAI Ensemble + Conformal CI",
}

ALERT_COLORS = {
    "Critical Alert": "#e11d48",
    "Warning": "#f59e0b",
    "Watch": "#eab308",
    "Low": "#10b981",
}

HORIZON_OPTIONS = [1, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90, 180]


# ── Cached Data Loaders ──────────────────────────────────────────────────────
@st.cache_resource
def _get_resolved_paths() -> dict[str, Path]:
    return load_paths()["resolved"]


@st.cache_data(ttl=300)
def load_parquet(key: str, filename_override: str | None = None, base_key: str = "data_processed") -> pd.DataFrame:
    paths = _get_resolved_paths()
    if filename_override:
        p = Path(paths[base_key]) / filename_override
    else:
        p = paths.get(key)
    if p is None or not Path(p).exists():
        return pd.DataFrame()
    return pd.read_parquet(p)


@st.cache_data(ttl=300)
def load_metric_csv(filename: str) -> pd.DataFrame:
    p = _get_resolved_paths()["models_metrics"] / filename
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data(ttl=300)
def load_forecast_csv(filename: str) -> pd.DataFrame:
    p = _get_resolved_paths()["data_forecasts"] / filename
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data(ttl=300)
def load_kku_hourly(include_forecast_hours: int = 48) -> pd.DataFrame:
    try:
        from src.data.live_weather import fetch_live_kku_hourly
        df = fetch_live_kku_hourly(force_refresh=False, include_forecast_hours=include_forecast_hours)
        if not df.empty:
            return df
    except Exception:
        pass
    df_fb = load_parquet("weather_daily_anchors", filename_override="kku_station_hourly.parquet")
    if not df_fb.empty and "data_phase" not in df_fb.columns:
        df_fb["data_phase"] = "Actual"
        df_fb["is_forecast"] = False
    return df_fb


@st.cache_data(ttl=300)
def load_ssot_snapshot(
    horizon_day: int,
    active_model: str,
    compare_models_key: tuple[str, ...],
    region: str | None = None,
    province: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from src.forecast.live_unified_engine import get_live_horizon_snapshot
    return get_live_horizon_snapshot(
        horizon_day=horizon_day,
        active_model=active_model,
        compare_models=list(compare_models_key),
        region=region,
        province=province,
    )


@st.cache_data(ttl=300)
def load_ssot_trajectory(
    compare_models_key: tuple[str, ...],
    region: str | None = None,
    province: str | None = None,
) -> pd.DataFrame:
    from src.forecast.live_unified_engine import get_live_multi_horizon_trajectory
    return get_live_multi_horizon_trajectory(
        compare_models=list(compare_models_key),
        region=region,
        province=province,
    )


@st.cache_data(ttl=300)
def load_ssot_daily(
    province_en: str,
    past_days: int,
    forecast_days: int,
    compare_models_key: tuple[str, ...],
) -> pd.DataFrame:
    from src.forecast.live_unified_engine import get_live_daily_province_series
    return get_live_daily_province_series(
        province_en=province_en,
        past_days=past_days,
        forecast_days=forecast_days,
        compare_models=list(compare_models_key),
    )


def _add_now_divider(fig: go.Figure, x_val: Any, label: str, rows: list[int] | None = None) -> None:
    """Version-safe vertical NOW / TODAY divider positioned cleanly inside the plot without touching titles."""
    x_iso = x_val.isoformat() if hasattr(x_val, "isoformat") else str(x_val)
    if not rows:
        fig.add_shape(
            type="line", x0=x_iso, x1=x_iso, y0=0, y1=1, xref="x", yref="paper",
            line=dict(color="#0284c7", width=2, dash="dash"),
        )
        fig.add_annotation(
            x=x_iso, y=0.98, xref="x", yref="paper", text=f"<b>{label}</b>",
            showarrow=False, xanchor="left", yanchor="top", xshift=6,
            font=dict(size=10.5, color="#0369a1"),
            bgcolor="rgba(240,249,255,0.92)", bordercolor="#0284c7", borderwidth=1, borderpad=3,
        )
        return
    for r in rows:
        fig.add_shape(
            type="line", x0=x_iso, x1=x_iso, y0=0, y1=1,
            xref=f"x{'' if r == 1 else r}", yref=f"y{'' if r == 1 else (2 * r - 1)} domain",
            line=dict(color="#0284c7", width=2, dash="dash"),
        )
    fig.add_annotation(
        x=x_iso, y=0.98, xref="x", yref="y domain", text=f"<b>{label}</b>",
        showarrow=False, xanchor="left", yanchor="top", xshift=6,
        font=dict(size=10.5, color="#0369a1"),
        bgcolor="rgba(240,249,255,0.92)", bordercolor="#0284c7", borderwidth=1, borderpad=3,
    )


def apply_endemic_mask(df: pd.DataFrame) -> pd.DataFrame:
    """Apply config-driven regional surveillance policy from config/surveillance_policy.yaml."""
    return apply_surveillance_policy(df)


# ── Medical Clinical Light (Default) & SOC Bio-Defense Dark CSS ──────────────
def inject_theme_css(dark_mode: bool) -> dict[str, str]:
    if dark_mode:
        pal = {
            "bg": "#070b14",
            "card": "rgba(15, 23, 42, 0.92)",
            "border": "rgba(56, 189, 248, 0.24)",
            "text": "#e6f1ff",
            "muted": "#94a3b8",
            "accent": "#00e5ff",
            "danger": "#ff2a55",
            "warn": "#f59e0b",
            "ok": "#10b981",
            "plot_tpl": "plotly_dark",
            "map_style": "white-bg",
            "paper_bg": "rgba(11, 18, 32, 0.88)",
            "hdr_bg": "linear-gradient(135deg, #0b1325 0%, #140a18 60%, #091826 100%)",
            "shadow": "0 4px 18px rgba(0,0,0,0.35)",
        }
    else:
        pal = {
            "bg": "#f5f8fc",
            "card": "#ffffff",
            "border": "#e2e8f0",
            "text": "#0f172a",
            "muted": "#475569",
            "accent": "#0284c7",
            "danger": "#e11d48",
            "warn": "#d97706",
            "ok": "#0d9488",
            "plot_tpl": "plotly_white",
            "map_style": "open-street-map",
            "paper_bg": "#ffffff",
            "hdr_bg": "linear-gradient(135deg, #ffffff 0%, #f0f9ff 60%, #ecfeff 100%)",
            "shadow": "0 2px 10px rgba(15,23,42,0.05)",
        }

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {pal['bg']};
            color: {pal['text']};
        }}
        .med-header {{
            background: {pal['hdr_bg']};
            border: 1px solid {pal['border']};
            border-left: 5px solid {pal['accent']};
            border-radius: 14px;
            padding: 16px 22px;
            margin-bottom: 12px;
            box-shadow: {pal['shadow']};
        }}
        .kpi-card {{
            background: {pal['card']};
            border: 1px solid {pal['border']};
            border-radius: 14px;
            padding: 15px 17px;
            height: 100%;
            box-shadow: {pal['shadow']};
        }}
        .kpi-title {{
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {pal['muted']};
            margin-bottom: 4px;
            font-weight: 700;
        }}
        .kpi-val {{
            font-size: 1.80rem;
            font-weight: 800;
            color: {pal['text']};
            line-height: 1.15;
            font-family: 'Segoe UI', 'Inter', sans-serif;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {pal['muted']};
            margin-top: 4px;
        }}
        .seg-bar {{
            display: flex;
            gap: 2px;
            margin-top: 9px;
            height: 7px;
        }}
        .seg {{
            flex: 1;
            border-radius: 2px;
        }}
        .live-pill {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            background: rgba(13, 148, 136, 0.12);
            color: {pal['ok']};
            border: 1px solid rgba(13, 148, 136, 0.35);
        }}
        .cascap-bar {{
            font-size: 0.80rem;
            padding: 7px 14px;
            border-radius: 9px;
            background: {'rgba(2,132,199,0.12)' if dark_mode else '#e0f2fe'};
            color: {'#bae6fd' if dark_mode else '#075985'};
            border: 1px solid {'rgba(56,189,248,0.35)' if dark_mode else '#bae6fd'};
            margin-bottom: 10px;
        }}
        .bio-banner {{
            background: linear-gradient(90deg, rgba(160,0,28,0.92) 0%, rgba(15,23,42,0.96) 60%, rgba(2,132,199,0.88) 100%);
            border: 1px solid rgba(255, 42, 85, 0.65);
            border-radius: 10px;
            padding: 12px 18px;
            margin-bottom: 12px;
            font-family: 'Consolas', monospace;
            color: #fff1f2;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return pal


def render_kpi_card(title: str, value: str, subtitle: str, fill_pct: float, color: str, pal: dict[str, str]) -> None:
    n_segs = 18
    filled = int(np.clip(round(fill_pct / 100.0 * n_segs), 1, n_segs))
    inactive = "rgba(148,163,184,0.22)"
    segs_html = "".join(
        f'<div class="seg" style="background:{color if i < filled else inactive};"></div>'
        for i in range(n_segs)
    )
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-title">{title}</div>
            <div class="kpi-val">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
            <div class="seg-bar">{segs_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, pal: dict[str, str], height: int = 420) -> go.Figure:
    """Apply clean clinical styling with zero Title / Subplot-Title / Legend overlap."""
    n_leg = sum(
        1
        for tr in (fig.data or [])
        if getattr(tr, "showlegend", None) is not False and bool(getattr(tr, "name", None))
    )
    is_map = any(getattr(tr, "type", "") in ("scattermap", "scattermapbox", "choroplethmap") for tr in (fig.data or []))
    has_title = bool(fig.layout.title and fig.layout.title.text)
    has_subplots = any(
        getattr(a, "yref", None) == "paper" and getattr(a, "showarrow", True) is False
        for a in (fig.layout.annotations or [])
    )
    has_xtitle = bool(
        (fig.layout.xaxis and fig.layout.xaxis.title and fig.layout.xaxis.title.text)
        or (getattr(fig.layout, "xaxis2", None) and fig.layout.xaxis2.title and fig.layout.xaxis2.title.text)
    )
    show_leg = (not is_map) and (n_leg > 1 or (n_leg == 1 and fig.layout.showlegend is True))

    top_m = 62 if (has_title or has_subplots) else 38
    if show_leg:
        leg_rows = max(1, int(np.ceil(n_leg / 4.0)))
        bot_m = 42 + 22 * leg_rows + (24 if has_xtitle else 0)
        leg_y = -0.11 if height >= 500 else (-0.26 if height < 340 else -0.20)
        if has_xtitle and height < 500:
            leg_y -= 0.06
        final_h = height + max(0, bot_m - 26)
        legend_cfg = dict(
            orientation="h",
            yanchor="top",
            y=leg_y,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
            tracegroupgap=4,
        )
    else:
        bot_m = 24
        final_h = height
        legend_cfg = dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, font=dict(size=11))

    layout_kwargs: dict[str, Any] = dict(
        template=pal["plot_tpl"],
        paper_bgcolor=pal["paper_bg"],
        plot_bgcolor="rgba(0,0,0,0)",
        height=final_h,
        margin=dict(l=18, r=18, t=top_m, b=bot_m),
        font=dict(color=pal["text"], size=12),
        legend=legend_cfg,
    )
    if has_title:
        layout_kwargs["title"] = dict(
            text=fig.layout.title.text,
            y=0.98,
            yanchor="top",
            x=0.01,
            xanchor="left",
            pad=dict(b=10),
        )
    fig.update_layout(**layout_kwargs)
    if not is_map:
        fig.update_xaxes(automargin=True)
        fig.update_yaxes(automargin=True)
    return fig


def _build_smooth_interpolated_frames(
    df_key: pd.DataFrame,
    time_col: str,
    group_col: str,
    val_cols: list[str],
    n_frames: int,
    label_fmt,
) -> pd.DataFrame:
    """
    Smoothly interpolate province-level frames across a dense continuous time grid
    (e.g., 50-60 frames) so Plotly time-lapse animations glide fluidly without jumping.
    """
    times_orig = np.sort(df_key[time_col].unique().astype(np.float64))
    t_dense = np.linspace(float(times_orig[0]), float(times_orig[-1]), n_frames)
    static_cols = [c for c in ["region", "lat", "lon", "n_tambons"] if c in df_key.columns]

    out_chunks: list[pd.DataFrame] = []
    for g_val, grp in df_key.groupby(group_col):
        grp = grp.sort_values(time_col)
        tx = grp[time_col].to_numpy(dtype=np.float64)
        rec: dict[str, Any] = {
            group_col: np.full(n_frames, g_val, dtype=object),
            "_t": t_dense,
            "frame": [label_fmt(t) for t in t_dense],
        }
        for sc in static_cols:
            rec[sc] = np.full(n_frames, grp[sc].iloc[0])
        for vc in val_cols:
            if vc in grp.columns:
                rec[vc] = np.interp(t_dense, tx, grp[vc].to_numpy(dtype=np.float64))
        out_chunks.append(pd.DataFrame(rec))
    return pd.concat(out_chunks, ignore_index=True).sort_values(["_t", group_col]).reset_index(drop=True)


# ── Load Core Datasets ───────────────────────────────────────────────────────
tambon_df = load_parquet("tambon_static")
sdm_df = load_parquet("tambon_snail_sdm")
ew_df_raw = load_parquet("early_warning", filename_override="early_warning_tambon_all_horizons.parquet", base_key="data_forecasts")
ew_prov_df = load_parquet("early_warning_prov", filename_override="early_warning_province_summary.parquet", base_key="data_forecasts")
cmip6_risk_raw = load_parquet("cmip6_risk", filename_override="cmip6_tambon_risk_projections.parquet", base_key="data_forecasts")
weather_daily_df = load_parquet("weather_daily_anchors")
kku_hourly_df = load_kku_hourly()
mig_df = load_forecast_csv("migration_summary_cmip6.csv")
bench_sum = load_metric_csv("benchmark_summary.csv")
bench_h = load_metric_csv("benchmark_by_horizon.csv")
shap_df = load_metric_csv("shap_importance.csv")
dm_df = load_metric_csv("diebold_mariano_pvalues.csv")
fried_df = load_metric_csv("friedman_ranks.csv")
spcv_df = load_metric_csv("spatial_block_cv.csv")

# Apply config-driven regional surveillance policy (config/surveillance_policy.yaml)
ew_df = apply_endemic_mask(ew_df_raw)
cmip6_risk_df = apply_endemic_mask(cmip6_risk_raw)
tambon_active_df = apply_endemic_mask(tambon_df)

# Inject selected theme CSS (Medical Clinical Light by default!)
dark_mode = st.session_state.get("theme_mode", "light") == "dark"
pal = inject_theme_css(dark_mode)

# ── Sidebar Grouped Navigation & Filters (Zero Horizontal Tab Overflow) ──────
NAV_GROUPS = [
    (
        "📡 LIVE SURVEILLANCE" if st.session_state["lang"] == "en" else "📡 เฝ้าระวังแบบเรียลไทม์",
        [
            ("overview", T("tab_overview")),
            ("hourly", T("tab_hourly")),
            ("daily", T("tab_daily")),
        ],
    ),
    (
        "🧬 MODELING & SIMULATION" if st.session_state["lang"] == "en" else "🧬 แบบจำลองและจำลองการระบาด",
        [
            ("timelapse", T("tab_timelapse")),
            ("lifecycle", T("tab_lifecycle")),
            ("benchmark", T("tab_benchmark")),
        ],
    ),
    (
        "📦 RESEARCH, GIS & ADMIN" if st.session_state["lang"] == "en" else "📦 วิจัย, GIS และจัดการระบบ",
        [
            ("assets", T("tab_assets")),
            ("ingest", T("tab_ingest")),
            ("settings", T("tab_settings")),
        ],
    ),
]

with st.sidebar:
    st.markdown(f"### {T('sidebar_title')}")
    st.markdown(f'<span class="live-pill">{T("telemetry_live")}</span>', unsafe_allow_html=True)
    st.caption(T("station_caption"))

    for grp_title, grp_items in NAV_GROUPS:
        st.markdown(
            f"<div style='font-size:0.70rem;font-weight:800;letter-spacing:0.06em;color:{pal['muted']};margin:10px 0 4px 2px;'>{grp_title}</div>",
            unsafe_allow_html=True,
        )
        for pg_key, pg_lbl in grp_items:
            is_cur = st.session_state["active_page"] == pg_key
            if st.button(
                pg_lbl,
                key=f"nav_btn_{pg_key}",
                type="primary" if is_cur else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_page"] = pg_key
                st.rerun()

    st.markdown("---")
    from src.forecast.model_selector import get_ranked_models as _get_ranked_models_global

    ranked_models = _get_ranked_models_global()
    top3_info = ranked_models[:3]
    top3_names = [m["model"] for m in top3_info]
    model_names_all = [m["model"] for m in ranked_models]
    medals = {1: "🥇", 2: "🥈", 3: "🥉"}
    model_label_map = {
        m["model"]: f"{medals.get(m['rank'], '🔹')} #{m['rank']} {m['model']} (RMSE {m['RMSE']:.5f} · R² {m['R2']:.4f})"
        for m in ranked_models
    }
    model_short_map = {
        m["model"]: f"{medals.get(m['rank'], '🔹')} #{m['rank']} {m['model']}"
        for m in ranked_models
    }

    with st.expander(
        "🎛️ Area, Horizon & AI Models" if st.session_state["lang"] == "en" else "🎛️ พื้นที่ ระยะพยากรณ์ และโมเดล AI",
        expanded=True,
    ):
        all_reg_label = T("all_regions")
        avail_regions = sorted(tambon_active_df["region"].dropna().unique().tolist()) if not tambon_active_df.empty else []
        sel_region = st.selectbox(T("region_filter"), [all_reg_label] + avail_regions, index=0)
        is_all_reg = sel_region == all_reg_label

        all_prov_label = T("all_provinces")
        if not tambon_active_df.empty:
            sub_p = tambon_active_df if is_all_reg else tambon_active_df[tambon_active_df["region"] == sel_region]
            avail_provs = sorted(sub_p["province_en"].dropna().unique().tolist())
        else:
            avail_provs = []
        sel_province = st.selectbox(T("province_filter"), [all_prov_label] + avail_provs, index=0)
        is_all_prov = sel_province == all_prov_label

        sel_horizon = st.select_slider(T("horizon_slider"), options=HORIZON_OPTIONS, value=7)

        st.markdown(
            f"<div style='font-size:0.72rem;font-weight:800;color:{pal['muted']};margin-top:6px;'>🤖 GLOBAL AI MODEL SYNC (ALL PAGES)</div>",
            unsafe_allow_html=True,
        )
        sel_map_model = st.selectbox(
            "Primary Active Model" if st.session_state["lang"] == "en" else "โมเดลหลักที่แสดงผล",
            model_names_all,
            index=0,
            format_func=lambda m: model_short_map.get(m, m),
            key="global_primary_model",
        )
        sel_compare_raw = st.multiselect(
            "Compare Models (Top-3 + Add #4–#10)" if st.session_state["lang"] == "en" else "เปรียบเทียบโมเดล (Top-3 + เพิ่ม #4–#10)",
            options=model_names_all,
            default=top3_names,
            format_func=lambda m: model_short_map.get(m, m),
            key="global_compare_models",
        )
        effective_compare_models: list[str] = []
        for _m in [sel_map_model] + list(sel_compare_raw or top3_names):
            if _m not in effective_compare_models:
                effective_compare_models.append(_m)
        # Keep Top-3 ranked order first when present, then any extra selected models
        ordered_compare: list[str] = [m for m in top3_names if m in effective_compare_models]
        for _m in effective_compare_models:
            if _m not in ordered_compare:
                ordered_compare.append(_m)
        effective_compare_models = ordered_compare
        compare_models_tuple = tuple(effective_compare_models)

    st.caption(
        f"Theme: {'Medical Light' if not dark_mode else 'SOC Dark'} · "
        f"Lang: {st.session_state['lang'].upper()} · "
        f"Synced Models: {len(effective_compare_models)}/10"
    )

# ── Top Clinical Command Header (Always pinned to Actual Live NOW!) ──────────
latest_kku = {}
if not kku_hourly_df.empty:
    kku_hq = kku_hourly_df[kku_hourly_df["station_id"] == "KKU-MED-01"].sort_values("timestamp")
    if "data_phase" in kku_hq.columns:
        kku_act_only = kku_hq[kku_hq["data_phase"] == "Actual"]
        if not kku_act_only.empty:
            kku_hq = kku_act_only
    if not kku_hq.empty:
        latest_kku = kku_hq.iloc[-1].to_dict()

st.markdown(
    f"""
    <div class="med-header">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
            <div>
                <div style="font-size:1.38rem; font-weight:800; letter-spacing:-0.01em;">
                    🏥 {T('app_title')}
                </div>
                <div style="font-size:0.84rem; color:{pal['muted']}; margin-top:3px;">
                    {T('app_subtitle')}
                </div>
            </div>
            <div style="text-align:right; font-family:'Segoe UI',Consolas,monospace; font-size:0.83rem;">
                <span class="live-pill">{T('telemetry_live')}</span><br/>
                <span style="color:{pal['muted']};">
                    KKU-MED-01: <b>{latest_kku.get('temp_c', 25.0):.1f}°C</b> · Water Est: <b>{latest_kku.get('water_temp_c', 24.7):.1f}°C</b> · RH <b>{latest_kku.get('rh_pct', 80.0):.0f}%</b> · Models: <b>{len(bench_sum) if not bench_sum.empty else 10}</b>
                </span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

active_page = st.session_state["active_page"]

# =============================================================================
# PAGE 1: MEDICAL POPULATION HEALTH OVERVIEW (100% Unified Real-Time SSOT)
# =============================================================================
if active_page == "overview":
    if ew_df.empty:
        st.warning("Early warning forecasts not built yet. Run `python -m src.forecast.early_warning`.")
    else:
        from src.forecast.live_unified_engine import raw_risk_to_public_score
        from src.webapp.frontend.zoom_map import render_multizoom_risk_map

        extra_cnt = len([m for m in effective_compare_models if m not in top3_names])
        cmp_badges = " · ".join(model_short_map.get(m, m) for m in effective_compare_models)
        st.markdown(
            f"""
            <div class="cascap-bar">
                <b>🤖 Synced Primary Model:</b> <code>{model_label_map.get(sel_map_model, sel_map_model)}</code> &nbsp;|&nbsp;
                <b>📊 Active Comparison ({len(effective_compare_models)} models{f' · +{extra_cnt} extra' if extra_cnt else ''}):</b> {cmp_badges} &nbsp;|&nbsp;
                <span><i>Live actual weather → real-time inference synced across Map, Trajectory, Daily View, API &amp; GIS Export</i></span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Single Source of Truth live inference across every Tambon POI
        sub_ew, live_prov_wx = load_ssot_snapshot(
            horizon_day=int(sel_horizon),
            active_model=sel_map_model,
            compare_models_key=compare_models_tuple,
            region=None if is_all_reg else sel_region,
            province=None if is_all_prov else sel_province,
        )

        n_tot = max(len(sub_ew), 1)
        mean_risk = float(sub_ew["active_risk"].mean())
        pub_risk_100 = raw_risk_to_public_score(mean_risk)
        health_score = int(np.clip(100 - pub_risk_100, 0, 100))
        n_crit = int((sub_ew["active_alert"] == "Critical Alert").sum())
        n_warn = int((sub_ew["active_alert"] == "Warning").sum())
        high_risk_pct = 100.0 * (n_crit + n_warn) / n_tot
        dom_sp = sub_ew["dominant_species"].mode().iloc[0] if not sub_ew.empty else "Bsg"

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card(T("kpi_safety"), f"{health_score}/100", f"{sel_map_model} · Day +{sel_horizon} · Risk {mean_risk:.3f}", health_score, pal["ok"], pal)
        with c2:
            render_kpi_card(T("kpi_highrisk"), f"{high_risk_pct:.1f}%", f"{n_crit + n_warn:,} / {n_tot:,} Tambons elevated", high_risk_pct, pal["danger"], pal)
        with c3:
            render_kpi_card(T("kpi_alerts"), f"{n_crit:,}", f"+{n_warn:,} Warning · Primary Vector: {dom_sp}", min(100.0, 100.0 * n_crit / max(n_tot * 0.4, 1)), pal["warn"], pal)
        with c4:
            render_kpi_card(T("kpi_coverage"), f"{n_tot:,}", f"5 KKU-MD Live Stations · {len(bench_sum)} AI Models", 95.0, pal["accent"], pal)

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        # Full-Width Multi-Zoom LOD Live Risk Map (Province -> District -> Sub-district) + Live Refresh Bar
        rf1, rf2, rf3, rf4 = st.columns([2.0, 1.0, 0.85, 0.75])
        with rf1:
            st.markdown(f"#### {T('live_risk_map')}")
        with rf2:
            ar_sec = int(st.session_state.get("auto_refresh_sec", 300))
            ar_lbl = f"Auto-Refresh: Every {ar_sec // 60}m" if ar_sec > 0 else "Auto-Refresh: Off"
            st.caption(f"🕒 Updated: {pd.Timestamp.now().strftime('%H:%M:%S')} · {ar_lbl}")
        with rf3:
            if ar_sec > 0:
                if st.button("⏸️ Auto-Refresh Off", use_container_width=True, key="btn_ar_off"):
                    st.session_state["auto_refresh_sec"] = 0
                    st.rerun()
            else:
                if st.button("▶️ Auto-Refresh (5m)", use_container_width=True, key="btn_ar_on"):
                    st.session_state["auto_refresh_sec"] = 300
                    st.rerun()
        with rf4:
            if st.button("🔄 Refresh Now", use_container_width=True, key="btn_refresh_map"):
                st.cache_data.clear()
                st.rerun()

        if ar_sec > 0:
            st.markdown(
                f"<script>setTimeout(function(){{ window.parent.location.reload(); }}, {ar_sec * 1000});</script>",
                unsafe_allow_html=True,
            )

        from src.webapp.frontend.zoom_map import raw_risk_to_public_score, render_multizoom_risk_map
        elev_all_df = sub_ew[sub_ew["active_alert"].isin(["Critical Alert", "Warning"])].copy()
        watch_all_df = sub_ew[sub_ew["active_alert"] == "Watch"].copy()
        active_focus_pool = elev_all_df if not elev_all_df.empty else watch_all_df
        focus_tier_lbl = "Warning/Critical" if not elev_all_df.empty else "Watch"

        poi_filter = st.session_state.get("poi_filter_province")
        if poi_filter == "__ALL_ELEVATED__" and active_focus_pool.empty:
            poi_filter = None
            st.session_state["poi_filter_province"] = None
        elif poi_filter and poi_filter != "__ALL_ELEVATED__":
            if active_focus_pool[active_focus_pool["province_en"] == poi_filter].empty:
                poi_filter = None
                st.session_state["poi_filter_province"] = None

        poi_mode = poi_filter is not None
        if poi_filter == "__ALL_ELEVATED__":
            map_render_df = active_focus_pool
            poi_lbl = f"ALL {len(active_focus_pool):,} {focus_tier_lbl.upper()} TAMBON POIs"
        elif poi_filter:
            map_render_df = active_focus_pool[active_focus_pool["province_en"] == poi_filter].copy()
            poi_lbl = f"{poi_filter.upper()} · {len(map_render_df):,} {focus_tier_lbl.upper()} TAMBON POIs"
        else:
            map_render_df = sub_ew
            poi_lbl = ""

        if poi_mode:
            pf1, pf2 = st.columns([2.6, 1.0])
            with pf1:
                st.warning(
                    f"🎯 **Tambon POI Focus Active:** Showing **{len(map_render_df):,} elevated sub-district POI(s)** "
                    f"({'All Elevated Provinces' if poi_filter == '__ALL_ELEVATED__' else poi_filter}). "
                    "Click another card below or reset to full Thailand view."
                )
            with pf2:
                if st.button("🗺️ Show Full National Map", type="primary", use_container_width=True, key="btn_clear_poi_top"):
                    st.session_state["poi_filter_province"] = None
                    st.rerun()

        init_z = 6 if is_all_prov else 9
        render_multizoom_risk_map(
            map_render_df,
            prov_actual_weather=live_prov_wx,
            active_model=sel_map_model,
            top3_models=top3_names,
            compare_models=effective_compare_models,
            dark_mode=dark_mode,
            height=620,
            lang=st.session_state["lang"],
            initial_zoom=init_z,
            poi_focus_mode=poi_mode,
            poi_focus_label=poi_lbl,
        )

        # ── Plain-Language Citizen & Public Health Risk Summary Below Live Map ──
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        is_th = st.session_state["lang"] == "th"
        # Calibrated 0-100 Public Risk Index (0-25 Low, 26-50 Watch, 51-75 Warning, 76-100 Critical)
        risk_score_100 = raw_risk_to_public_score(mean_risk)
        if mean_risk >= 0.61:
            lvl_icon, lvl_en, lvl_th, lvl_clr = "🔴", "CRITICAL RISK (Very High)", "ความเสี่ยงสูงมาก (วิกฤต)", "#dc2626"
        elif mean_risk >= 0.56:
            lvl_icon, lvl_en, lvl_th, lvl_clr = "🟠", "HIGH RISK (Warning)", "ความเสี่ยงสูง (เตือนภัย)", "#ea580c"
        elif mean_risk >= 0.50:
            lvl_icon, lvl_en, lvl_th, lvl_clr = "🟡", "MODERATE RISK (Watch)", "ความเสี่ยงปานกลาง (เฝ้าระวัง)", "#ca8a04"
        else:
            lvl_icon, lvl_en, lvl_th, lvl_clr = "🟢", "LOW RISK (Normal)", "ความเสี่ยงต่ำ (ปกติ)", "#10b981"

        prov_rank_df = (
            sub_ew.groupby(["province_en", "region"], as_index=False)
            .agg(
                risk=("active_risk", "mean"),
                max_risk=("active_risk", "max"),
                n_tam=("tambon_id", "count"),
                n_hi=("active_alert", lambda s: int(s.isin(["Critical Alert", "Warning"]).sum())),
                n_watch=("active_alert", lambda s: int((s == "Watch").sum())),
            )
            .sort_values(["n_hi", "n_watch", "risk"], ascending=[False, False, False])
        )
        if not live_prov_wx.empty:
            prov_rank_df = prov_rank_df.merge(
                live_prov_wx[["province_en", "actual_temp_c", "actual_rh_pct", "actual_rain_mm"]],
                on="province_en",
                how="left",
            )
        elev_provs_df = prov_rank_df[prov_rank_df["n_hi"] > 0].reset_index(drop=True)
        watch_provs_df = prov_rank_df[prov_rank_df["n_watch"] > 0].reset_index(drop=True)
        n_elev_provs = int(len(elev_provs_df))
        n_elev_tams = int(len(elev_all_df))
        n_watch_tams = int(len(watch_all_df))

        banner_title = (
            f"{lvl_icon} ดัชนีความเสี่ยงโรคพยาธิใบไม้ตับวันนี้: {lvl_th} — {risk_score_100}/100"
            if is_th
            else f"{lvl_icon} Today's Public Risk Index: {lvl_en} — {risk_score_100}/100"
        )
        scale_note = (
            f"เกณฑ์ดัชนี 0–100: 🟢 0–25 ต่ำ · 🟡 26–50 เฝ้าระวัง · 🟠 51–75 สูง · 🔴 76–100 วิกฤต (แปลงจากค่าดัชนีโมเดลดิบ {mean_risk:.3f})"
            if is_th
            else f"Public Scale (0–100): 🟢 0–25 Low · 🟡 26–50 Watch · 🟠 51–75 Warning · 🔴 76–100 Critical (calibrated from raw GeoAI index {mean_risk:.3f})"
        )
        banner_desc = (
            f"พบพื้นที่ความเสี่ยงสูง (Warning/Critical) <b>{n_elev_provs} จังหวัด ({n_elev_tams:,} ตำบล)</b> · เฝ้าระวัง (Watch) <b>{n_watch_tams:,} ตำบล</b> จากทั้งหมด {n_tot:,} ตำบล — โมเดล <code>{sel_map_model}</code><br/><span style='font-size:11.5px;opacity:0.85;'>{scale_note}</span>"
            if is_th
            else f"<b>{n_elev_provs} province(s) ({n_elev_tams:,} sub-districts)</b> at Warning/Critical · <b>{n_watch_tams:,} sub-districts</b> at Watch (out of {n_tot:,}) via <code>{sel_map_model}</code>.<br/><span style='font-size:11.5px;opacity:0.85;'>{scale_note}</span>"
        )
        st.markdown(
            f"""
            <div style="background:{pal['card']}; border:1px solid {pal['border']}; border-left:6px solid {lvl_clr};
                        border-radius:12px; padding:14px 18px; margin:6px 0 12px 0; box-shadow:{pal['shadow']};">
              <div style="font-size:16px; font-weight:800; color:{pal['text']};">{banner_title}</div>
              <div style="font-size:13px; color:{pal['muted']}; margin-top:4px;">{banner_desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Clickable Elevated-Risk Cards (Warning/Critical if present, else top Watch provinces!) ──
        cards_df = elev_provs_df if not elev_provs_df.empty else watch_provs_df
        cnt_col = "n_hi" if not elev_provs_df.empty else "n_watch"
        n_focus_total = n_elev_tams if not elev_provs_df.empty else n_watch_tams
        is_watch_fallback = elev_provs_df.empty and not watch_provs_df.empty

        if not cards_df.empty:
            if is_watch_fallback:
                st.success(
                    f"✅ ไม่มีตำบลใดอยู่ในระดับ Warning/Critical ในขณะนี้ — แสดงพื้นที่ระดับเฝ้าระวัง (🟡 Watch: {n_watch_tams:,} ตำบล) ที่สามารถคลิก Filter ดูจุด POI ได้:"
                    if is_th
                    else f"✅ 0 sub-districts at Warning/Critical right now — showing top Watch areas (🟡 {n_watch_tams:,} Tambons) you can click to inspect POIs:"
                )
            else:
                st.markdown(
                    f"##### 🎯 พื้นที่ที่มีตำบลความเสี่ยงสูงตอนนี้ ({n_elev_provs} จังหวัด · รวม {n_elev_tams:,} ตำบล) — คลิกเพื่อ Filter จุด POI บนแผนที่"
                    if is_th
                    else f"##### 🎯 Active Elevated-Risk Provinces Right Now ({n_elev_provs} Provinces · {n_elev_tams:,} Tambon POIs) — Click to Filter Map"
                )
            shown_provs = cards_df.head(5)
            card_cols = st.columns(1 + len(shown_provs))

            # Card 0: ALL Active POIs
            is_all_sel = poi_filter == "__ALL_ELEVATED__"
            c0_clr = "#ca8a04" if is_watch_fallback else "#dc2626"
            c0_icon = "🟡" if is_watch_fallback else "🔴"
            with card_cols[0]:
                st.markdown(
                    f"""
                    <div style="background:{pal['card']}; border:{'2px solid ' + c0_clr if is_all_sel else '1px solid ' + pal['border']};
                                border-top:4px solid {c0_clr}; border-radius:10px; padding:11px 12px; margin-bottom:6px; box-shadow:{pal['shadow']};">
                      <div style="font-size:11px; color:{c0_clr}; font-weight:800;">ALL {focus_tier_lbl.upper()} POIs</div>
                      <div style="font-size:14px; font-weight:800; color:{pal['text']}; margin:2px 0;">{'รวมทุกพื้นที่' if is_th else 'All Active POIs'}</div>
                      <div style="font-size:13px; font-weight:800; color:{c0_clr};">{c0_icon} {n_focus_total:,} {'ตำบล' if is_th else 'Tambons'}</div>
                      <div style="font-size:11.5px; color:{pal['muted']}; margin-top:4px;">Across {len(cards_df)} province(s)</div>
                      <div style="font-size:11px; color:{pal['text']}; margin-top:6px; padding-top:5px; border-top:1px dashed {pal['border']};"><b>Action:</b> {'ปรุงสุกปลาน้ำจืด 100%' if is_watch_fallback else ('งดปลาดิบ 100% · เร่งคัดกรอง' if is_th else 'Avoid raw fish · Priority screening')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(
                    f"📍 {'ดูทั้งหมด' if is_th else 'View All'} {n_focus_total:,} POIs",
                    key="btn_poi_all_elev",
                    type="primary" if is_all_sel else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["poi_filter_province"] = None if is_all_sel else "__ALL_ELEVATED__"
                    st.rerun()

            for idx_p, (col_p, pr) in enumerate(zip(card_cols[1:], shown_provs.itertuples()), start=1):
                sc100 = raw_risk_to_public_score(float(pr.max_risk))
                cnt_p = int(getattr(pr, cnt_col))
                pct_hi = round(100.0 * cnt_p / max(1, int(pr.n_tam)), 0)
                is_p_sel = poi_filter == pr.province_en
                if pr.max_risk >= 0.61:
                    b_col, b_txt = "#dc2626", ("🔴 วิกฤต" if is_th else "🔴 Critical")
                    act_short = "งดปลาดิบ 100% · เร่งคัดกรอง" if is_th else "Avoid raw fish · Urgent screening"
                elif pr.max_risk >= 0.56:
                    b_col, b_txt = "#ea580c", ("🟠 สูง" if is_th else "🟠 Warning")
                    act_short = "งดก้อยปลา/ปลาร้าดิบ · แจ้งเตือน อสม." if is_th else "Avoid raw fish · Alert CHWs"
                else:
                    b_col, b_txt = "#ca8a04", ("🟡 เฝ้าระวัง" if is_th else "🟡 Watch")
                    act_short = "ปรุงสุกก่อนกิน · ติดตามแหล่งน้ำ" if is_th else "Cook fish well · Watch wetlands"
                t_val = getattr(pr, "actual_temp_c", np.nan)
                rn_val = getattr(pr, "actual_rain_mm", 0.0)
                wx_line = f"🌡️ {t_val:.1f}°C · 🌧️ {rn_val:.1f} mm/h" if pd.notna(t_val) else "🌡️ Live Telemetry"
                with col_p:
                    st.markdown(
                        f"""
                        <div style="background:{pal['card']}; border:{'2px solid ' + b_col if is_p_sel else '1px solid ' + pal['border']};
                                    border-top:4px solid {b_col}; border-radius:10px; padding:11px 12px; margin-bottom:6px; box-shadow:{pal['shadow']};">
                          <div style="font-size:11px; color:{pal['muted']}; font-weight:700;">#{idx_p} · {pr.region}</div>
                          <div style="font-size:14px; font-weight:800; color:{pal['text']}; margin:2px 0;">{pr.province_en}</div>
                          <div style="font-size:13px; font-weight:800; color:{b_col};">{b_txt} ({sc100}/100)</div>
                          <div style="font-size:11.5px; color:{pal['muted']}; margin-top:4px;">{wx_line}</div>
                          <div style="font-size:11px; color:{pal['muted']};"><b>{cnt_p}</b>/{int(pr.n_tam)} Tambons ({pct_hi:.0f}%)</div>
                          <div style="font-size:11px; color:{pal['text']}; margin-top:6px; padding-top:5px; border-top:1px dashed {pal['border']};"><b>Action:</b> {act_short}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        f"📍 {'ดู' if is_th else 'Filter'} {cnt_p} POI{'s' if cnt_p > 1 else ''}",
                        key=f"btn_poi_prov_{pr.province_en}",
                        type="primary" if is_p_sel else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["poi_filter_province"] = None if is_p_sel else pr.province_en
                        st.rerun()

            if poi_mode and not map_render_df.empty:
                with st.expander(f"📋 Filtered {focus_tier_lbl} Tambon POI List ({len(map_render_df):,} Tambons)", expanded=True):
                    poi_tbl = map_render_df.sort_values("active_risk", ascending=False)[
                        ["province_en", "district_en", "tambon_en", "active_alert", "active_risk", "dominant_species", "live_tmean_c", "surveillance_action"]
                    ].copy()
                    poi_tbl["public_risk_100"] = poi_tbl["active_risk"].map(raw_risk_to_public_score)
                    st.dataframe(
                        poi_tbl[["province_en", "district_en", "tambon_en", "active_alert", "public_risk_100", "dominant_species", "live_tmean_c", "surveillance_action"]],
                        use_container_width=True,
                        hide_index=True,
                        height=min(320, 45 + 35 * len(poi_tbl)),
                    )
        else:
            st.success(
                "✅ ทุกพื้นที่อยู่ในระดับความเสี่ยงต่ำ (🟢 Low 0–25/100)"
                if is_th
                else "✅ All monitored areas are currently at Low Risk (🟢 0–25/100)."
            )

        top5 = cards_df if not cards_df.empty else prov_rank_df.head(3)

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        g1, g2, g3 = st.columns(3)
        avg_live_t = float(live_prov_wx["actual_temp_c"].mean()) if (not live_prov_wx.empty and "actual_temp_c" in live_prov_wx.columns) else float(sub_ew["tmean_c"].mean())
        avg_live_r = float(live_prov_wx["actual_rain_mm"].mean()) if (not live_prov_wx.empty and "actual_rain_mm" in live_prov_wx.columns) else 0.0
        with g1:
            if is_th:
                st.info("**👤 สำหรับประชาชนทั่วไป**\n- ปรุงสุกปลาน้ำจืดเกล็ดขาว 100% งดก้อยปลา ลาบปลาดิบ ปลาร้า/ปลาส้มดิบ\n- หากเคยรับประทานปลาดิบ ควรตรวจคัดกรองอุจจาระที่ รพ.สต./รพ. ใกล้บ้าน")
            else:
                st.info("**👤 For the General Public**\n- Thoroughly cook all freshwater cyprinid fish (avoid raw/fermented fish dishes like *koi pla*).\n- If you have eaten raw freshwater fish, request OV stool screening at your local health center.")
        with g2:
            if is_th:
                st.warning(f"**🏥 สำหรับ อสม. / รพ.สต. / สสจ.**\n- โฟกัสจังหวัดเสี่ยงสูงสุด 5 อันดับแรก ({', '.join(top5['province_en'].head(3).tolist())})\n- เร่งตรวจคัดกรองเชิงรุก จ่ายยา Praziquantel และสำรวจหอยไซในแหล่งน้ำเสี่ยง")
            else:
                st.warning(f"**🏥 For Public Health Officers & CHWs**\n- Prioritize active screening & Praziquantel coverage in top risk provinces ({', '.join(top5['province_en'].head(3).tolist())}).\n- Conduct *Bithynia* snail & wetland water-quality field sweeps in elevated Tambons.")
        with g3:
            wx_state = (
                "อุณหภูมิเหมาะสมต่อการตื่นตัวและปล่อยตัวอ่อนของหอยไซ (24–30°C)"
                if 23.0 <= avg_live_t <= 30.5
                else ("อากาศร้อนจัด หอยบางส่วนเริ่มจำศีลหนีร้อน (>30.5°C)" if avg_live_t > 30.5 else "อากาศเย็นลง การแพร่ตัวอ่อนชะลอตัว (<23°C)")
            )
            wx_state_en = (
                "Optimal thermal window (24–30°C) for active *Bithynia* snails & cercarial shedding."
                if 23.0 <= avg_live_t <= 30.5
                else ("Hot conditions (>30.5°C) trigger partial snail heat-aestivation." if avg_live_t > 30.5 else "Cooler conditions (<23°C) slow cercarial release.")
            )
            if is_th:
                st.success(f"**🌦️ ปัจจัยสภาพอากาศจริงวันนี้**\n- อุณหภูมิเฉลี่ยปัจจุบัน **{avg_live_t:.1f}°C** · ฝนเฉลี่ย **{avg_live_r:.2f} mm/h**\n- {wx_state}")
            else:
                st.success(f"**🌦️ Today's Live Weather Impact**\n- Live national mean **{avg_live_t:.1f}°C** · Mean rain **{avg_live_r:.2f} mm/h**\n- {wx_state_en}")

        with st.expander(
            f"🗺️ Export Live Map to GeoTIFF (.tif) / QGIS-Esri Bundle (.zip) / GeoPackage (.gpkg) — Horizon Day +{sel_horizon}",
            expanded=False,
        ):
            from src.data.geotiff_exporter import export_geopackage_bytes, export_geotiff_bytes
            q1, q2, q3, q4 = st.columns([1.2, 1.0, 1.0, 1.2])
            with q1:
                q_var = st.selectbox(
                    "Raster Layer",
                    ["composite_risk", "risk_human", "risk_fish", "risk_Bsg", "risk_Bf", "risk_Bss", "tmean_c", "prec_mm", "multi_band_stack"],
                    key="ov_quick_gis_var",
                )
            with q2:
                q_res = st.selectbox("WorldClim Grid", ["2.5m", "30s"], index=0, key="ov_quick_gis_res")
            with q3:
                q_meth = st.selectbox("Method", ["polygon", "smooth"], index=0, key="ov_quick_gis_meth")
            with q4:
                q_fmt = st.selectbox("Export Format", ["GeoTIFF (.tif)", "Styled GIS Bundle (.zip: .tif+.qml+.clr)", "GeoPackage Vector (.gpkg)"], key="ov_quick_gis_fmt")

            if st.button("⚡ Build GIS File for Current Map View", key="btn_quick_gis_build", type="primary"):
                with st.spinner(f"Generating EPSG:4326 GIS raster/vector via {sel_map_model}..."):
                    if q_fmt.startswith("GeoPackage"):
                        st.session_state["quick_gis_out"] = export_geopackage_bytes(
                            dataset="operational",
                            horizon_day=int(sel_horizon),
                            model=sel_map_model,
                        )
                    else:
                        st.session_state["quick_gis_out"] = export_geotiff_bytes(
                            dataset="operational",
                            horizon_day=int(sel_horizon),
                            model=sel_map_model,
                            variable=q_var,
                            resolution=q_res,
                            method=q_meth,
                            bundle_zip=q_fmt.startswith("Styled"),
                        )
            q_out = st.session_state.get("quick_gis_out")
            if q_out:
                st.download_button(
                    label=f"⬇️ Download {q_out['filename']} ({len(q_out['bytes'])/1024:.1f} KB)",
                    data=q_out["bytes"],
                    file_name=q_out["filename"],
                    mime=q_out["media_type"],
                    key="dl_quick_gis_file",
                )

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

        left_col, right_col = st.columns([1.15, 1.15])
        with left_col:
            st.markdown(f"#### {T('surv_traj')} (Actual Day 0 → Top-3 & Selected Models)")
            traj_df = load_ssot_trajectory(
                compare_models_key=compare_models_tuple,
                region=None if is_all_reg else sel_region,
                province=None if is_all_prov else sel_province,
            )
            fig_surv = go.Figure()
            if not traj_df.empty:
                pred_t = traj_df[traj_df["horizon_day"] >= 1]
                act_t = traj_df[traj_df["horizon_day"] == 0]
                if not pred_t.empty:
                    fig_surv.add_trace(go.Scatter(x=pred_t["horizon_day"], y=pred_t["ci90_hi"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
                    fig_surv.add_trace(go.Scatter(x=pred_t["horizon_day"], y=pred_t["ci90_lo"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(225,29,72,0.13)", name="90% Conformal CI"))
                model_palette = ["#e11d48", "#0284c7", "#d97706", "#7c3aed", "#0d9488", "#ec4899", "#2563eb", "#65a30d", "#ea580c", "#64748b"]
                model_dashes = ["solid", "dash", "dashdot", "dot", "longdash", "dash", "dot", "dashdot", "solid", "dot"]
                for m_idx, mn in enumerate(effective_compare_models):
                    if mn in traj_df.columns:
                        is_prim = mn == sel_map_model
                        fig_surv.add_trace(
                            go.Scatter(
                                x=traj_df["horizon_day"],
                                y=traj_df[mn],
                                mode="lines+markers" if is_prim else "lines",
                                name=f"{'★ ' if is_prim else ''}{mn}",
                                line=dict(
                                    color=model_palette[m_idx % len(model_palette)],
                                    width=3.0 if is_prim else 1.9,
                                    dash="solid" if is_prim else model_dashes[m_idx % len(model_dashes)],
                                ),
                            )
                        )
                if not act_t.empty:
                    fig_surv.add_trace(
                        go.Scatter(
                            x=[0],
                            y=[float(act_t["actual_risk"].iloc[0])],
                            mode="markers",
                            name="Actual Today (Day 0)",
                            marker=dict(symbol="diamond", size=11, color="#10b981", line=dict(width=2, color="#064e3b")),
                        )
                    )
                fig_surv.add_vline(x=0, line_dash="dash", line_color="#0284c7")
            fig_surv.update_xaxes(title="Lead Time (Day 0 = Actual Today · Day +1..+180 = AI Prediction)")
            fig_surv.update_yaxes(title="Risk Index [0–1]")
            style_plotly(fig_surv, pal, height=295)
            st.plotly_chart(fig_surv, use_container_width=True)

            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                st.metric("Bs.g. Snail Risk (Northeast)", f"{sub_ew['risk_Bsg'].mean():.3f}", f"Suitability H={sub_ew['H_Bsg'].mean():.2f}")
            with mc2:
                st.metric("B.f. Snail Risk (North)", f"{sub_ew['risk_Bf'].mean():.3f}", f"Suitability H={sub_ew['H_Bf'].mean():.2f}")
            with mc3:
                st.metric("Cyprinid Fish Risk", f"{sub_ew['risk_fish'].mean():.3f}", f"Human={sub_ew['risk_human'].mean():.2f}")

        with right_col:
            st.markdown(f"#### {T('intervention_board')} ({sel_map_model})")
            top_provs = (
                sub_ew.groupby("province_en", as_index=False)
                .agg(
                    tambons=("tambon_id", "count"),
                    crit=("active_alert", lambda s: int((s == "Critical Alert").sum())),
                    warn=("active_alert", lambda s: int((s == "Warning").sum())),
                    risk=("active_risk", "mean"),
                    dom=("dominant_species", lambda s: s.mode().iloc[0]),
                )
                .sort_values("risk", ascending=False)
                .head(6)
            )
            initiatives = [
                ("Mobile Stool Screening & Praziquantel MDA", "Deployed" if (n_crit + n_warn) > 0 else "Standby"),
                ("Bithynia Snail Shedding Field Sweep", "In Progress"),
                ("Cyprinid Fish Metacercariae Market Audit", "Ready"),
                ("Wetland Water-Quality & Salinity Check", "Ready"),
                ("Community Raw-Fish Risk Alert Broadcast", "Deployed"),
                ("Ultrasound PDF & Suspected CCA Follow-up", "In Progress"),
            ]
            board_rows = []
            for idx, (_, pr) in enumerate(top_provs.iterrows()):
                init_name, status = initiatives[idx % len(initiatives)]
                board_rows.append(
                    {
                        "Initiative": init_name,
                        "Target Province": pr["province_en"],
                        "Dominant Vector": pr["dom"],
                        "Crit / Warn": f"{int(pr['crit'])} / {int(pr['warn'])}",
                        "Public Risk": f"{raw_risk_to_public_score(float(pr['risk']))}/100",
                        "Mean Risk": round(float(pr["risk"]), 3),
                        "Status": status,
                    }
                )
            st.dataframe(pd.DataFrame(board_rows), use_container_width=True, hide_index=True, height=345)

        b1, b2 = st.columns([1.0, 1.5])
        with b1:
            st.markdown(f"#### {T('regional_gap')} ({sel_map_model})")
            nat_ew, _ = load_ssot_snapshot(
                horizon_day=int(sel_horizon),
                active_model=sel_map_model,
                compare_models_key=compare_models_tuple,
            )
            reg_gap = (
                nat_ew.groupby("region", as_index=False)
                .agg(active_risk=("active_risk", "mean"))
                .sort_values("active_risk", ascending=True)
            )
            reg_gap["pub_100"] = reg_gap["active_risk"].map(raw_risk_to_public_score)
            fig_gap = px.bar(
                reg_gap,
                x="active_risk",
                y="region",
                orientation="h",
                color="active_risk",
                color_continuous_scale=["#10b981", "#facc15", "#ea580c", "#dc2626"],
                text=reg_gap.apply(lambda r: f"{r['active_risk']:.3f} ({int(r['pub_100'])}/100)", axis=1),
            )
            style_plotly(fig_gap, pal, height=270)
            fig_gap.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_gap, use_container_width=True)

        with b2:
            st.markdown(f"#### {T('priority_alerts')} — Day +{sel_horizon} ({sel_map_model})")
            temp_col_show = "actual_temp_c" if "actual_temp_c" in sub_ew.columns else "tmean_c"
            top_t = sub_ew.sort_values("active_risk", ascending=False).head(15)[
                ["province_en", "district_en", "tambon_en", "active_alert", "public_risk_100", "dominant_species", "active_risk", temp_col_show, "surveillance_action"]
            ].rename(columns={"active_alert": "Alert", "public_risk_100": "Risk/100", "active_risk": "Model Risk", temp_col_show: "Live °C"})
            st.dataframe(top_t, use_container_width=True, hide_index=True, height=270)

        # Live Side-by-Side Comparison Cards for ALL Selected Models (Top-3 + Extra Selected #4..#10)
        st.markdown("---")
        st.markdown(
            f"#### 🏆 Multi-Model Live Comparison ({len(effective_compare_models)} Selected Models) — Horizon Day +{sel_horizon}"
            if st.session_state["lang"] == "en"
            else f"#### 🏆 เปรียบเทียบผลการพยากรณ์แบบเรียลไทม์ ({len(effective_compare_models)} โมเดลที่เลือก) — ล่วงหน้า Day +{sel_horizon}"
        )
        ranked_lu = {m["model"]: m for m in ranked_models}
        compare_meta_list = [ranked_lu[m] for m in effective_compare_models if m in ranked_lu]
        card_colors = [pal["ok"], pal["accent"], pal["warn"], pal["danger"], "#7c3aed", "#0d9488", "#2563eb", "#ea580c", "#65a30d", "#ec4899"]

        for row_start in range(0, len(compare_meta_list), 4):
            chunk = compare_meta_list[row_start : row_start + 4]
            t3_cols = st.columns(len(chunk))
            for c_idx, (col_c, m_info) in enumerate(zip(t3_cols, chunk)):
                m_col = f"pred_{m_info['model']}"
                vals_m = pd.to_numeric(sub_ew[m_col], errors="coerce").fillna(sub_ew["active_risk"])
                m_mean = float(vals_m.mean())
                m_pub = raw_risk_to_public_score(m_mean)
                m_crit = int((vals_m >= 0.61).sum())
                m_warn = int(((vals_m >= 0.56) & (vals_m < 0.61)).sum())
                badge_m = medals.get(m_info["rank"], f"🔹 #{m_info['rank']}")
                star_m = " ★ ACTIVE" if m_info["model"] == sel_map_model else ""
                clr = card_colors[(row_start + c_idx) % len(card_colors)]
                with col_c:
                    render_kpi_card(
                        f"{badge_m} #{m_info['rank']} {m_info['model']}{star_m}",
                        f"{m_mean:.3f} ({m_pub}/100)",
                        f"Crit: {m_crit:,} · Warn: {m_warn:,} · RMSE {m_info['RMSE']:.5f} · R² {m_info['R2']:.4f}",
                        float(m_pub),
                        clr,
                        pal,
                    )
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

# =============================================================================
# TAB 2: HOURLY TELEMETRY MONITOR (Past Actual | NOW | Future Prediction)
# =============================================================================
elif active_page == "hourly":
    st.markdown(
        "#### ⏱️ KKU Faculty of Medicine Weather Station Network — Hourly Past Actual & Future Prediction"
        if st.session_state["lang"] == "en"
        else "#### ⏱️ สถานีตรวจวัดสภาพอากาศ คณะแพทยศาสตร์ มข. — ข้อมูลรายชั่วโมง (อดีต Actual | ปัจจุบัน NOW | อนาคต Prediction)"
    )
    if kku_hourly_df.empty:
        st.warning("Hourly station telemetry unavailable.")
    else:
        st_opts = kku_hourly_df[["station_id", "station_name"]].drop_duplicates().to_dict("records")
        st_labels = {r["station_id"]: f"{r['station_id']} · {r['station_name']}" for r in st_opts}
        hc1, hc2, hc3 = st.columns([2.0, 1.0, 0.9])
        with hc1:
            sel_station = st.selectbox("Weather Station", list(st_labels.keys()), format_func=lambda k: st_labels[k], index=0)
        with hc2:
            sel_hours = st.radio("Past Actual (Hours)", [24, 48, 72], index=0, horizontal=True)
        with hc3:
            sel_fc_hours = st.radio("Future Prediction", [24, 48], index=0, horizontal=True, format_func=lambda h: f"+{h}h")

        hdf_all = kku_hourly_df[kku_hourly_df["station_id"] == sel_station].sort_values("timestamp").copy()
        if "data_phase" not in hdf_all.columns:
            hdf_all["data_phase"] = "Actual"
            hdf_all["is_forecast"] = False

        hdf_act = hdf_all[hdf_all["data_phase"] == "Actual"].tail(sel_hours).copy()
        hdf_pred = hdf_all[hdf_all["data_phase"] == "Prediction"].head(sel_fc_hours).copy()
        if hdf_act.empty:
            hdf_act = hdf_all.tail(sel_hours).copy()
        cur = hdf_act.iloc[-1]
        now_ts = cur["timestamp"]
        # Join Prediction curve smoothly from NOW anchor point
        hdf_pred_join = pd.concat([hdf_act.tail(1), hdf_pred], ignore_index=True) if not hdf_pred.empty else pd.DataFrame()
        hdf_disp = pd.concat([hdf_act, hdf_pred], ignore_index=True)

        st.caption(
            f"🟢 **Solid lines:** Past Actual Observations (-{len(hdf_act)}h up to NOW `{pd.to_datetime(now_ts).strftime('%Y-%m-%d %H:%M')} ICT`) · "
            f"🔵 **Dashed lines:** Future Forecast (+{len(hdf_pred)}h Ahead)"
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            render_kpi_card("Air Temp (Actual NOW)", f"{cur['temp_c']:.1f}°C", f"Water Est: {cur['water_temp_c']:.1f}°C", min(100, cur["temp_c"] * 2.5), pal["danger"], pal)
        with k2:
            render_kpi_card("Relative Humidity", f"{cur['rh_pct']:.0f}%", f"Pressure: {cur['pressure_hpa']:.1f} hPa", cur["rh_pct"], pal["accent"], pal)
        with k3:
            render_kpi_card("Rain / Solar", f"{cur['rain_mm']:.1f} mm/h", f"Solar: {cur['solar_wm2']:.0f} W/m² · Wind {cur['wind_ms']:.1f} m/s", min(100, cur["solar_wm2"] / 9.0), pal["warn"], pal)
        with k4:
            render_kpi_card("Snail Activity (NOW)", f"{cur['snail_activity_pct']:.1f}%", f"Aestivation: {cur['aestivation_pct']:.1f}%", cur["snail_activity_pct"], pal["ok"], pal)
        with k5:
            h_ov_val = float(cur.get("hourly_ov_risk", cur.get("hourly_exposure_risk", 0.0)))
            render_kpi_card("Hourly OV Shedding", f"{cur['cercarial_shedding_index']:.3f}", f"Exposure Risk: {h_ov_val:.3f}", h_ov_val * 100.0, pal["danger"], pal)

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        fig_hr = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.15,
            subplot_titles=(
                f"Hourly Air Temp, Water Temp & Rainfall — {sel_station} (Past Actual | NOW | +{sel_fc_hours}h Prediction)",
                "Hourly Bithynia Activity (%), Heat Aestivation (%) & Cercarial Shedding (Actual vs Prediction)",
            ),
            specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
        )
        # Row 1: Actual (solid) + Prediction (dashed)
        fig_hr.add_trace(go.Scatter(x=hdf_act["timestamp"], y=hdf_act["temp_c"], name="Air Temp Actual (°C)", line=dict(color="#e11d48", width=2.6)), row=1, col=1, secondary_y=False)
        fig_hr.add_trace(go.Scatter(x=hdf_act["timestamp"], y=hdf_act["water_temp_c"], name="Water Temp Actual (°C)", line=dict(color="#0284c7", width=2.2)), row=1, col=1, secondary_y=False)
        fig_hr.add_trace(go.Bar(x=hdf_act["timestamp"], y=hdf_act["rain_mm"], name="Rain Actual (mm/h)", marker_color="rgba(2,132,199,0.45)"), row=1, col=1, secondary_y=True)
        if not hdf_pred_join.empty:
            fig_hr.add_trace(go.Scatter(x=hdf_pred_join["timestamp"], y=hdf_pred_join["temp_c"], name="Air Temp Forecast (°C)", line=dict(color="#fb7185", width=2.2, dash="dash")), row=1, col=1, secondary_y=False)
            fig_hr.add_trace(go.Scatter(x=hdf_pred_join["timestamp"], y=hdf_pred_join["water_temp_c"], name="Water Temp Forecast (°C)", line=dict(color="#38bdf8", width=1.9, dash="dash")), row=1, col=1, secondary_y=False)
            fig_hr.add_trace(go.Bar(x=hdf_pred["timestamp"], y=hdf_pred["rain_mm"], name="Rain Forecast (mm/h)", marker_color="rgba(56,189,248,0.28)"), row=1, col=1, secondary_y=True)
        fig_hr.add_hline(y=30.07, line_dash="dot", line_color="#d97706", annotation_text="Aestivation T50 (30.1°C)", row=1, col=1)

        # Row 2: Actual (solid) + Prediction (dashed)
        fig_hr.add_trace(go.Scatter(x=hdf_act["timestamp"], y=hdf_act["snail_activity_pct"], name="Active Snails Actual (%)", fill="tozeroy", fillcolor="rgba(16,185,129,0.14)", line=dict(color="#10b981", width=2.4)), row=2, col=1, secondary_y=False)
        fig_hr.add_trace(go.Scatter(x=hdf_act["timestamp"], y=hdf_act["aestivation_pct"], name="Aestivation Actual (%)", line=dict(color="#f59e0b", width=2.0)), row=2, col=1, secondary_y=False)
        fig_hr.add_trace(go.Scatter(x=hdf_act["timestamp"], y=hdf_act["cercarial_shedding_index"], name="Shedding Actual [0–1]", line=dict(color="#e11d48", width=2.8)), row=2, col=1, secondary_y=True)
        if not hdf_pred_join.empty:
            fig_hr.add_trace(go.Scatter(x=hdf_pred_join["timestamp"], y=hdf_pred_join["snail_activity_pct"], name="Active Snails Pred (%)", line=dict(color="#34d399", width=2.0, dash="dash")), row=2, col=1, secondary_y=False)
            fig_hr.add_trace(go.Scatter(x=hdf_pred_join["timestamp"], y=hdf_pred_join["cercarial_shedding_index"], name="Shedding Pred [0–1]", line=dict(color="#fb7185", width=2.3, dash="dash")), row=2, col=1, secondary_y=True)

        _add_now_divider(fig_hr, now_ts, "NOW (Actual → Prediction)", rows=[1, 2])
        fig_hr.update_yaxes(title_text="Temp (°C)", row=1, col=1, secondary_y=False)
        fig_hr.update_yaxes(title_text="Rain (mm/h)", row=1, col=1, secondary_y=True)
        fig_hr.update_yaxes(title_text="Snails (%)", row=2, col=1, secondary_y=False)
        fig_hr.update_yaxes(title_text="Shedding Index", row=2, col=1, secondary_y=True)
        style_plotly(fig_hr, pal, height=560)
        st.plotly_chart(fig_hr, use_container_width=True)

        with st.expander("📋 Raw Hourly Telemetry & Forecast Log — KKU-MD Weather Station Network"):
            log_cols = [c for c in ["timestamp", "data_phase", "station_id", "temp_c", "water_temp_c", "rh_pct", "rain_mm", "solar_wm2", "wind_ms", "snail_activity_pct", "cercarial_shedding_index", "hourly_ov_risk"] if c in hdf_disp.columns]
            show_h = hdf_disp[log_cols].copy()
            show_h["timestamp"] = pd.to_datetime(show_h["timestamp"]).dt.strftime("%Y-%m-%d %H:%M")
            st.dataframe(show_h.iloc[::-1], use_container_width=True, hide_index=True)

# =============================================================================
# TAB 3: WEEKLY & 30-DAY DAILY MONITOR (Past Actual | TODAY | Future Top-3 + Extra Models)
# =============================================================================
elif active_page == "daily":
    st.markdown(
        "#### 📅 Weekly to 30-Day Daily Surveillance Board (Past Actual | TODAY | Future Multi-Model Predictions)"
        if st.session_state["lang"] == "en"
        else "#### 📅 กระดานเฝ้าระวังรายวัน (อดีต Actual -14 วัน | วันนี้ TODAY | พยากรณ์ล่วงหน้า Top-3 + โมเดลที่เลือก)"
    )
    dc1, dc2, dc3 = st.columns([1.4, 0.9, 1.0])
    with dc1:
        daily_provs = sorted(tambon_active_df["province_en"].dropna().unique().tolist()) if not tambon_active_df.empty else ["Khon Kaen"]
        default_prov = sel_province if (not is_all_prov and sel_province in daily_provs) else ("Khon Kaen" if "Khon Kaen" in daily_provs else daily_provs[0])
        sel_daily_prov = st.selectbox("Monitored Province", daily_provs, index=daily_provs.index(default_prov), key="daily_prov")
    with dc2:
        sel_past_days = st.radio("Past Actual", [7, 14], index=1, horizontal=True, format_func=lambda d: f"-{d}d")
    with dc3:
        sel_days = st.radio("Future Prediction", [7, 14, 30], index=2, horizontal=True, format_func=lambda d: f"+{d}d")

    dw = load_ssot_daily(
        province_en=sel_daily_prov,
        past_days=int(sel_past_days),
        forecast_days=int(sel_days),
        compare_models_key=compare_models_tuple,
    )
    if not dw.empty:
        dw_act = dw[dw["horizon_day"] <= 0].copy()
        dw_pred = dw[dw["horizon_day"] >= 0].copy()
        today_row = dw[dw["horizon_day"] == 0]
        today_str = str(today_row["date"].iloc[0]) if not today_row.empty else str(dw_act["date"].iloc[-1])

        st.caption(
            f"🟢 **Past (-{sel_past_days}d → TODAY `{today_str}`):** Actual Daily Weather & Realized Risk · "
            f"🔵 **Future (Day +1 → +{sel_days}):** Real-Time Predictions from **{len(effective_compare_models)} synced models** "
            f"({', '.join(effective_compare_models)}) — add or remove models anytime in the left sidebar."
        )

        fig_d = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.15,
            subplot_titles=(
                f"Daily Weather Telemetry — {sel_daily_prov} (Past -{sel_past_days}d Actual | TODAY | +{sel_days}d Prediction)",
                f"Daily OV Risk Trajectory — Past Actual vs Future Multi-Model Predictions ({len(effective_compare_models)} Models + 90% CI)",
            ),
            specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
        )
        # Row 1: Past Actual (solid) | Future Prediction (dashed)
        fig_d.add_trace(go.Scatter(x=dw_act["date"], y=dw_act["tmean_c"], name="Tmean Actual (°C)", line=dict(color="#e11d48", width=2.6)), row=1, col=1, secondary_y=False)
        fig_d.add_trace(go.Scatter(x=dw_act["date"], y=dw_act["tmax_c"], name="Tmax Actual (°C)", line=dict(color="#f97316", width=1.4, dash="dot")), row=1, col=1, secondary_y=False)
        fig_d.add_trace(go.Scatter(x=dw_act["date"], y=dw_act["tmin_c"], name="Tmin Actual (°C)", line=dict(color="#0284c7", width=1.4, dash="dot")), row=1, col=1, secondary_y=False)
        fig_d.add_trace(go.Bar(x=dw_act["date"], y=dw_act["prec_mm"], name="Rain Actual (mm)", marker_color="rgba(2,132,199,0.45)"), row=1, col=1, secondary_y=True)

        fig_d.add_trace(go.Scatter(x=dw_pred["date"], y=dw_pred["tmean_c"], name="Tmean Forecast (°C)", line=dict(color="#fb7185", width=2.2, dash="dash")), row=1, col=1, secondary_y=False)
        fig_d.add_trace(go.Bar(x=dw_pred[dw_pred["horizon_day"] > 0]["date"], y=dw_pred[dw_pred["horizon_day"] > 0]["prec_mm"], name="Rain Forecast (mm)", marker_color="rgba(56,189,248,0.28)"), row=1, col=1, secondary_y=True)

        # Row 2: Past Actual (solid) + 90% CI + ALL synced models (Top-3 + Extra Selected)
        if "ci90_hi" in dw.columns and "ci90_lo" in dw.columns:
            ci_p = dw[dw["horizon_day"] >= 1]
            fig_d.add_trace(go.Scatter(x=ci_p["date"], y=ci_p["ci90_hi"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"), row=2, col=1)
            fig_d.add_trace(go.Scatter(x=ci_p["date"], y=ci_p["ci90_lo"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(225,29,72,0.13)", name="90% Conformal CI"), row=2, col=1)

        if "actual_risk" in dw_act.columns:
            fig_d.add_trace(
                go.Scatter(
                    x=dw_act["date"], y=dw_act["actual_risk"], name="Actual Realized OV Risk (Past)",
                    mode="lines+markers", line=dict(color="#10b981", width=3.0), marker=dict(size=5),
                ),
                row=2, col=1,
            )

        m_pal_d = ["#e11d48", "#0284c7", "#d97706", "#7c3aed", "#0d9488", "#ec4899", "#2563eb", "#65a30d", "#ea580c", "#64748b"]
        m_dash_d = ["solid", "dash", "dashdot", "dot", "longdash", "dash", "dot", "dashdot", "solid", "dot"]
        for m_idx, mn in enumerate(effective_compare_models):
            pcol = f"pred_{mn}"
            if pcol in dw_pred.columns:
                is_prim = mn == sel_map_model
                fig_d.add_trace(
                    go.Scatter(
                        x=dw_pred["date"], y=dw_pred[pcol],
                        name=f"{'★ ' if is_prim else ''}{mn} (Pred)",
                        mode="lines+markers" if is_prim else "lines",
                        line=dict(
                            color=m_pal_d[m_idx % len(m_pal_d)],
                            width=2.9 if is_prim else 1.8,
                            dash="solid" if is_prim else m_dash_d[m_idx % len(m_dash_d)],
                        ),
                    ),
                    row=2, col=1,
                )

        _add_now_divider(fig_d, today_str, "TODAY (Actual → Prediction)", rows=[1, 2])
        fig_d.update_yaxes(title_text="Temp (°C)", row=1, col=1, secondary_y=False)
        fig_d.update_yaxes(title_text="Rain (mm)", row=1, col=1, secondary_y=True)
        fig_d.update_yaxes(title_text="OV Risk [0–1]", row=2, col=1)
        style_plotly(fig_d, pal, height=580)
        st.plotly_chart(fig_d, use_container_width=True)

        pred_cols_tbl = [f"pred_{m}" for m in effective_compare_models if f"pred_{m}" in dw.columns]
        cols_show = [c for c in ["date", "data_phase", "horizon_day", "tmean_c", "prec_mm", "rh_pct", "actual_risk"] + pred_cols_tbl + ["public_risk_100", "alert_tier"] if c in dw.columns]
        st.dataframe(
            dw[cols_show].rename(columns={"data_phase": "Phase", "horizon_day": "Day", "public_risk_100": "Risk/100"}),
            use_container_width=True,
            hide_index=True,
        )

# =============================================================================
# TAB 4: 60 FPS THEME-SYNCED LEAFLET TIME-LAPSE & WHAT-IF SIMULATOR
# =============================================================================
elif active_page == "timelapse":
    from src.forecast.live_unified_engine import raw_risk_to_public_score
    from src.webapp.frontend.timelapse_map import render_timelapse_leaflet_map

    dur_map = {"ultra": 10.0, "balanced": 7.5, "fast": 5.0}
    dur_sec = dur_map.get(st.session_state.get("tl_smoothness", "ultra"), 10.0)

    banner_bg = (
        "linear-gradient(90deg, rgba(160,0,28,0.92) 0%, rgba(15,23,42,0.96) 60%, rgba(2,132,199,0.88) 100%)"
        if dark_mode
        else pal["hdr_bg"]
    )
    banner_fg = "#fff1f2" if dark_mode else pal["text"]
    banner_border = "rgba(255,42,85,0.65)" if dark_mode else pal["border"]
    st.markdown(
        f"""
        <div style="background:{banner_bg}; border:1px solid {banner_border}; border-left:5px solid {pal['danger']};
                    border-radius:12px; padding:12px 18px; margin-bottom:12px; color:{banner_fg}; box-shadow:{pal['shadow']};">
            <b>☣️ 60 FPS BIO-SURVEILLANCE TIME-LAPSE &amp; WHAT-IF SIMULATOR</b> &nbsp;|&nbsp;
            MODEL: <b>{sel_map_model}</b> &nbsp;|&nbsp;
            BASEMAP: <b>{'Esri Dark Gray Canvas' if dark_mode else 'Esri Topographic / River Basins'}</b> &nbsp;|&nbsp;
            ENGINE: <b>Leaflet.js 60 FPS Canvas</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sim_mode = st.radio(
        "Simulation Mode",
        [
            "🔴 Operational Outbreak Wave (Day +1 → Day +90)",
            "🌡️ Climate Range-Shift Time-Lapse (2020 → 2150 CMIP6 3-GCM)",
            "🧪 Interactive What-If Bio-Hazard Simulator (Form Controls + ΔRisk Toggle)",
        ],
        horizontal=True,
    )

    if sim_mode.startswith("🔴"):
        if ew_df.empty:
            st.warning("Early warning data missing.")
        else:
            host_opts = [
                ("composite_risk", "Composite OV Risk (All Hosts)"),
                ("risk_human", "Human Infection Risk (Definitive Host)"),
                ("risk_fish", "Cyprinid Fish Metacercariae Risk"),
                ("risk_Bsg", "Bithynia s. goniomphalos (Bs.g.)"),
                ("risk_Bf", "Bithynia funiculata (B.f.)"),
                ("risk_Bss", "Bithynia s. siamensis (Bs.s.)"),
            ]
            host_layer, host_label = st.selectbox(
                "Active Pathogen Compartment",
                host_opts,
                format_func=lambda x: x[1],
            )

            keyframes_op: list[dict[str, Any]] = []
            base_vals_lu: dict[str, float] = {}
            for _h in [1, 3, 7, 15, 30, 60, 90]:
                _snap_h, _ = load_ssot_snapshot(
                    horizon_day=_h,
                    active_model=sel_map_model,
                    compare_models_key=(sel_map_model,),
                    region=None if is_all_reg else sel_region,
                    province=None if is_all_prov else sel_province,
                )
                if _snap_h.empty:
                    continue
                _g = (
                    _snap_h.groupby(["province_en", "region"], as_index=False)
                    .agg(
                        lat=("lat", "mean"), lon=("lon", "mean"),
                        composite_risk=("active_risk", "mean"),
                        risk_Bsg=("risk_Bsg", "mean"), risk_Bf=("risk_Bf", "mean"), risk_Bss=("risk_Bss", "mean"),
                        risk_fish=("risk_fish", "mean"), risk_human=("risk_human", "mean"),
                        tmean_c=("actual_temp_c" if "actual_temp_c" in _snap_h.columns else "tmean_c", "mean"),
                        n_tambons=("tambon_id", "count"),
                    )
                    .sort_values("province_en")
                )
                if not base_vals_lu:
                    base_vals_lu = dict(zip(_g["province_en"], _g[host_layer]))
                pts = []
                for r in _g.itertuples():
                    v = float(getattr(r, host_layer))
                    b0 = float(base_vals_lu.get(r.province_en, v))
                    pts.append({
                        "id": str(r.province_en), "name": str(r.province_en), "region": str(r.region),
                        "lat": round(float(r.lat), 4), "lon": round(float(r.lon), 4),
                        "val": round(v, 4), "delta": round(v - b0, 4),
                        "temp": round(float(r.tmean_c), 1),
                        "fish": round(float(r.risk_fish), 3), "human": round(float(r.risk_human), 3),
                        "bsg": round(float(r.risk_Bsg), 3), "bf": round(float(r.risk_Bf), 3),
                        "n_tam": int(r.n_tambons),
                    })
                keyframes_op.append({
                    "label": f"DAY +{_h}",
                    "sublabel": f"{sel_map_model} · {host_label}",
                    "is_extrap": False,
                    "points": pts,
                })

            render_timelapse_leaflet_map(
                keyframes_op,
                mode_title=f"Operational Outbreak Wave (Day +1 → +90)",
                metric_label=host_label,
                dark_mode=dark_mode,
                height=590,
                lang=st.session_state["lang"],
                enable_delta_toggle=True,
                default_delta_mode=False,
                show_centroid_vector=True,
                autoplay=False,
                duration_sec=dur_sec,
            )

    elif sim_mode.startswith("🌡️"):
        if cmip6_risk_df.empty:
            st.warning("CMIP6 projections missing.")
        else:
            cm_c1, cm_c2 = st.columns([1.0, 1.6])
            with cm_c1:
                scen_pick = st.radio("CMIP6 Pathway (3-GCM Ensemble)", ["SSP585", "SSP245"], horizontal=True)
            with cm_c2:
                cm_layer, cm_label = st.selectbox(
                    "Target Compartment (2020 → 2150)",
                    [
                        ("composite_risk", "Composite OV Risk (All Hosts)"),
                        ("H_Bsg", "B. s. goniomphalos Suitability (Bs.g.)"),
                        ("H_Bf", "B. funiculata Suitability (B.f.)"),
                        ("H_Bss", "B. s. siamensis Suitability (Bs.s.)"),
                        ("risk_fish", "Cyprinid Fish Risk"),
                        ("risk_human", "Human Infection Risk"),
                    ],
                    format_func=lambda x: x[1],
                    key="cmip6_tl_layer",
                )
            sub_c = cmip6_risk_df[cmip6_risk_df["scenario"].isin(["baseline", scen_pick])].copy()
            if not is_all_reg:
                sub_c = sub_c[sub_c["region"] == sel_region]
            if not is_all_prov:
                sub_c = sub_c[sub_c["province_en"] == sel_province]

            agg_raw = (
                sub_c.groupby(["year", "province_en", "region"], as_index=False)
                .agg(
                    lat=("lat", "mean"), lon=("lon", "mean"),
                    composite_risk=("composite_risk", "mean"),
                    H_Bsg=("H_Bsg", "mean"), H_Bf=("H_Bf", "mean"), H_Bss=("H_Bss", "mean"),
                    risk_Bsg=("risk_Bsg", "mean"), risk_Bf=("risk_Bf", "mean"),
                    risk_fish=("risk_fish", "mean"), risk_human=("risk_human", "mean"),
                    tmean_annual_c=("tmean_annual_c", "mean"),
                    n_tambons=("tambon_id", "count"),
                )
                .sort_values(["year", "province_en"])
            )
            yrs_sorted = sorted(int(y) for y in agg_raw["year"].unique())
            base_yr_df = agg_raw[agg_raw["year"] == yrs_sorted[0]]
            base_cm_lu = dict(zip(base_yr_df["province_en"], base_yr_df[cm_layer]))
            keyframes_cm: list[dict[str, Any]] = []
            for yr in yrs_sorted:
                yd = agg_raw[agg_raw["year"] == yr]
                is_ex = yr > 2100
                pts = []
                for r in yd.itertuples():
                    v = float(getattr(r, cm_layer))
                    b0 = float(base_cm_lu.get(r.province_en, v))
                    pts.append({
                        "id": str(r.province_en), "name": str(r.province_en), "region": str(r.region),
                        "lat": round(float(r.lat), 4), "lon": round(float(r.lon), 4),
                        "val": round(v, 4), "delta": round(v - b0, 4),
                        "temp": round(float(r.tmean_annual_c), 1),
                        "fish": round(float(r.risk_fish), 3), "human": round(float(r.risk_human), 3),
                        "bsg": round(float(r.risk_Bsg), 3), "bf": round(float(r.risk_Bf), 3),
                        "n_tam": int(r.n_tambons),
                    })
                keyframes_cm.append({
                    "label": f"{yr} [EXTRAP]" if is_ex else f"{yr}",
                    "sublabel": f"CMIP6 3-GCM {scen_pick} · {cm_label}",
                    "is_extrap": is_ex,
                    "points": pts,
                })

            render_timelapse_leaflet_map(
                keyframes_cm,
                mode_title=f"CMIP6 Range Shift ({scen_pick}, 2020 → 2150)",
                metric_label=cm_label,
                dark_mode=dark_mode,
                height=590,
                lang=st.session_state["lang"],
                enable_delta_toggle=True,
                default_delta_mode=False,
                show_centroid_vector=True,
                autoplay=False,
                duration_sec=dur_sec + 2.0,
            )
            if not mig_df.empty:
                st.dataframe(mig_df[mig_df["scenario"] == scen_pick], use_container_width=True, hide_index=True)

    else:
        st.markdown("#### 🧪 Interactive What-If Bio-Hazard Simulator (60 FPS Leaflet Wave + ΔRisk & Centroid Migration)")
        if "what_if_params" not in st.session_state:
            st.session_state["what_if_params"] = {
                "d_temp": 2.5, "d_rain": -10.0, "w_mult": 1.15,
                "sal_s": 0.1, "ph_s": 0.0, "lc_s": 0.05, "mda_pct": 0,
            }
        wp = st.session_state["what_if_params"]

        with st.form("what_if_sim_form", clear_on_submit=False):
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                f_temp = st.slider("Temperature Shift ΔT (°C)", -2.0, 6.0, float(wp["d_temp"]), 0.25)
                f_rain = st.slider("Rainfall Shift ΔRain (%)", -50.0, 80.0, float(wp["d_rain"]), 5.0)
            with s2:
                f_wmult = st.slider("Water Body / Flood Index", 0.4, 2.0, float(wp["w_mult"]), 0.05)
                f_sal = st.slider("Salinity Shift (ppt)", -0.5, 1.5, float(wp["sal_s"]), 0.05)
            with s3:
                f_ph = st.slider("Water pH Shift", -1.5, 1.5, float(wp["ph_s"]), 0.1)
                f_lc = st.slider("Wetland/Agri Expansion", -0.4, 0.4, float(wp["lc_s"]), 0.05)
            with s4:
                f_mda = st.slider("Praziquantel MDA Coverage (%)", 0, 90, int(wp["mda_pct"]), 5)
                st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                submitted_sim = st.form_submit_button("☣️ Run Simulation", type="primary", use_container_width=True)

        if submitted_sim:
            st.session_state["what_if_params"] = {
                "d_temp": f_temp, "d_rain": f_rain, "w_mult": f_wmult,
                "sal_s": f_sal, "ph_s": f_ph, "lc_s": f_lc, "mda_pct": f_mda,
            }
            wp = st.session_state["what_if_params"]

        from src.forecast.scenario_simulator import run_what_if_scenario

        sim_res = run_what_if_scenario(
            delta_t_c=float(wp["d_temp"]),
            delta_rain_pct=float(wp["d_rain"]),
            water_index_mult=float(wp["w_mult"]),
            salinity_shift=float(wp["sal_s"]),
            ph_shift=float(wp["ph_s"]),
            landcover_shift=float(wp["lc_s"]),
            mda_coverage=float(wp["mda_pct"]) / 100.0,
            region=None if is_all_reg else sel_region,
        )
        summ = sim_res["summary"]
        mig = sim_res["migration"]["overall"]
        sim_pub = raw_risk_to_public_score(float(summ["mean_risk_scen"]))
        w1, w2, w3, w4 = st.columns(4)
        with w1:
            render_kpi_card("Simulated Risk Index", f"{sim_pub}/100", f"Raw {summ['mean_risk_scen']:.3f} · Δ {summ['delta_mean_risk']:+.3f}", float(sim_pub), pal["danger"], pal)
        with w2:
            render_kpi_card("Centroid Migration", f"{mig['shift_km']:.1f} km {mig['compass']}", f"Elevation Shift: {mig['elevation_shift_m']:+.1f} m", min(100, mig["shift_km"] * 1.2 + 5), pal["warn"], pal)
        with w3:
            render_kpi_card("Emerging Hotspots", f"{int(sim_res['migration']['n_emerging_hotspots']):,}", f"Retreating Zones: {int(sim_res['migration']['n_retreating_zones']):,}", min(100, sim_res["migration"]["n_emerging_hotspots"] / 10.0 + 10), pal["danger"], pal)
        with w4:
            render_kpi_card("Human Risk (Post-MDA)", f"{summ['mean_I_human_scen']:.3f}", f"MDA Coverage: {int(wp['mda_pct'])}%", summ["mean_I_human_scen"] * 100, pal["accent"], pal)

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        tdf_s = apply_endemic_mask(sim_res["tambon_df"])
        agg_dict = {
            "lat": ("lat", "mean"), "lon": ("lon", "mean"),
            "base_risk": ("composite_risk_base", "mean"),
            "scen_risk": ("composite_risk", "mean"),
            "delta_risk": ("delta_risk", "mean"),
            "n_tambons": ("tambon_id", "count"),
        }
        for _opt_c in ["risk_Bsg", "risk_Bf", "risk_fish", "risk_human", "tmean_c"]:
            if _opt_c in tdf_s.columns:
                agg_dict[_opt_c] = (_opt_c, "mean")
        p_sim = tdf_s.groupby(["province_en", "region"], as_index=False).agg(**agg_dict).sort_values("province_en")

        # 5 clean logistic keyframes smoothly interpolated at 60 FPS inside Leaflet Canvas!
        wf_steps = [(0.0, "Baseline (0%)"), (0.25, "Transition (25%)"), (0.50, "Mid-Shock (50%)"), (0.75, "Near-Peak (75%)"), (1.0, "Simulated Shock (100%)")]
        keyframes_wf: list[dict[str, Any]] = []
        for frac, lbl in wf_steps:
            pts = []
            for r in p_sim.itertuples():
                br = float(r.base_risk)
                sr = float(r.scen_risk)
                cur_v = br + frac * (sr - br)
                cur_d = frac * (sr - br)
                t_now = float(getattr(r, "tmean_c", 27.0)) + frac * float(wp["d_temp"])
                pts.append({
                    "id": str(r.province_en), "name": str(r.province_en), "region": str(r.region),
                    "lat": round(float(r.lat), 4), "lon": round(float(r.lon), 4),
                    "val": round(cur_v, 4), "delta": round(cur_d, 4),
                    "temp": round(t_now, 1),
                    "fish": round(float(getattr(r, "risk_fish", cur_v)), 3),
                    "human": round(float(getattr(r, "risk_human", cur_v)), 3),
                    "bsg": round(float(getattr(r, "risk_Bsg", cur_v)), 3),
                    "bf": round(float(getattr(r, "risk_Bf", cur_v * 0.6)), 3),
                    "n_tam": int(r.n_tambons),
                })
            keyframes_wf.append({
                "label": lbl,
                "sublabel": f"ΔT {wp['d_temp']:+.2f}°C · ΔRain {wp['d_rain']:+.0f}% · Water {wp['w_mult']:.2f}× · MDA {int(wp['mda_pct'])}%",
                "is_extrap": False,
                "points": pts,
            })

        render_timelapse_leaflet_map(
            keyframes_wf,
            mode_title="What-If Bio-Hazard Shock Wave",
            metric_label="Simulated OV Risk",
            dark_mode=dark_mode,
            height=560,
            lang=st.session_state["lang"],
            enable_delta_toggle=True,
            default_delta_mode=False,
            show_centroid_vector=True,
            autoplay=True,
            duration_sec=max(4.5, dur_sec - 2.5),
        )
        st.info(f"**Tailored Surveillance SOP:** {sim_res.get('strategy_summary', sim_res.get('surveillance_strategy', ''))}")

# =============================================================================
# TAB 5: 3-SPECIES LIFE CYCLE (Unified Synchronized 3-Panel Leaflet.js Engine)
# =============================================================================
elif active_page == "lifecycle":
    st.markdown(f"#### 🐌 Multi-Host Eco-Epidemiological Dynamics: 3 *Bithynia* Taxa → Cyprinid Fish → Human (`{sel_map_model}` · Day +{sel_horizon})")
    sp_ew, _ = load_ssot_snapshot(
        horizon_day=int(sel_horizon),
        active_model=sel_map_model,
        compare_models_key=compare_models_tuple,
        region=None if is_all_reg else sel_region,
        province=None if is_all_prov else sel_province,
    )
    if not sp_ew.empty:
        from src.webapp.frontend.species_map import render_three_species_synced_leaflet_map

        render_three_species_synced_leaflet_map(
            sp_ew,
            dark_mode=dark_mode,
            height=470,
            lang=st.session_state["lang"],
        )
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        reg_hosts = (
            sp_ew.groupby("region", as_index=False)[["risk_Bsg", "risk_Bf", "risk_Bss", "risk_fish", "risk_human", "active_risk"]]
            .mean()
            .melt(id_vars="region", var_name="Compartment", value_name="Score")
        )
        fig_h = px.bar(reg_hosts, x="region", y="Score", color="Compartment", barmode="group", title=f"Live 5-Host Risk & {sel_map_model} Index by Region (Day +{sel_horizon})")
        style_plotly(fig_h, pal, height=360)
        st.plotly_chart(fig_h, use_container_width=True)

# =============================================================================
# TAB 6: 10-MODEL AI BENCHMARK & COMPARATIVE CHARTS
# =============================================================================
elif active_page == "benchmark":
    st.markdown("#### 🤖 10-Model AI Comparative Benchmark & Explainability (Leakage-Free Held-out Test Split)")
    if bench_sum.empty:
        st.warning("Benchmark metrics not found.")
    else:
        bs = bench_sum.copy()
        bs["Model Name"] = bs["model"].map(lambda m: MODEL_DISPLAY_NAMES.get(m, m))
        if not fried_df.empty:
            bs = bs.merge(fried_df[["model", "avg_rank"]], on="model", how="left")

        best_row = bs.iloc[0]
        best_prob = bs.sort_values("Pinball_Loss_90").iloc[0]
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            render_kpi_card("Models Benchmarked", f"{len(bs)} Models", "7 Families · Zero Data Leakage", 100.0, pal["accent"], pal)
        with b2:
            render_kpi_card("Best RMSE Model", f"{best_row['RMSE']:.5f}", best_row["model"], 96.0, pal["ok"], pal)
        with b3:
            render_kpi_card("Best High-Risk AUROC", f"{bs['AUROC_HighRisk'].max():.4f}", bs.sort_values("AUROC_HighRisk", ascending=False).iloc[0]["model"], bs["AUROC_HighRisk"].max() * 100.0, pal["accent"], pal)
        with b4:
            render_kpi_card("Best Conformal Pinball", f"{best_prob['Pinball_Loss_90']:.5f}", f"{best_prob['model']} · PICP90={best_prob['PICP_90']*100:.1f}%", best_prob["PICP_90"] * 100.0, pal["warn"], pal)

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        disp_cols = [c for c in ["Model Name", "model", "family", "RMSE", "MAE", "R2", "AUROC_HighRisk", "F1_HighRisk", "Pinball_Loss_90", "PICP_90", "avg_rank"] if c in bs.columns]
        st.dataframe(bs[disp_cols], use_container_width=True, hide_index=True)

        bs_ai = bs[bs["model"] != "M0_CoupledODE"].sort_values("RMSE", ascending=True).copy()
        c_bar1, c_bar2 = st.columns(2)
        with c_bar1:
            fig_rmse = px.bar(
                bs_ai[::-1], x="RMSE", y="Model Name", color="family", orientation="h",
                text=bs_ai[::-1]["RMSE"].map(lambda v: f"{v:.5f}"),
                title="10-Model Point Accuracy — Test RMSE (9 AI Models; M0 ODE = 0.1574)",
            )
            style_plotly(fig_rmse, pal, height=390)
            fig_rmse.update_traces(textposition="outside")
            fig_rmse.update_xaxes(range=[0, float(bs_ai["RMSE"].max()) * 1.25])
            st.plotly_chart(fig_rmse, use_container_width=True)

        with c_bar2:
            if "AUROC_HighRisk" in bs.columns and "F1_HighRisk" in bs.columns:
                cls_m = bs[["Model Name", "AUROC_HighRisk", "F1_HighRisk"]].melt(id_vars="Model Name", var_name="Metric", value_name="Score")
                fig_cls = px.bar(
                    cls_m, x="Score", y="Model Name", color="Metric", barmode="group", orientation="h",
                    color_discrete_map={"AUROC_HighRisk": "#0284c7", "F1_HighRisk": "#e11d48"},
                    title="High-Risk Alert Classification — AUROC & F1 Across All 10 Models",
                )
                style_plotly(fig_cls, pal, height=390)
                fig_cls.update_xaxes(range=[0.60, 1.02])
                st.plotly_chart(fig_cls, use_container_width=True)

        c_cal, c_fr = st.columns(2)
        with c_cal:
            bs_ai["PICP_pct"] = bs_ai["PICP_90"] * 100.0
            fig_cal = px.scatter(
                bs_ai, x="PICP_pct", y="Pinball_Loss_90", color="family", text="model", size="R2", size_max=20,
                title="Probabilistic Calibration: 90% Conformal Coverage vs Pinball Loss",
            )
            fig_cal.add_vline(x=90.0, line_dash="dash", line_color="#10b981", annotation_text="Target 90%")
            fig_cal.update_traces(textposition="top center")
            style_plotly(fig_cal, pal, height=380)
            st.plotly_chart(fig_cal, use_container_width=True)

        with c_fr:
            if not fried_df.empty:
                fr_p = fried_df.sort_values("avg_rank", ascending=True).copy()
                fr_p["Model Name"] = fr_p["model"].map(lambda m: MODEL_DISPLAY_NAMES.get(m, m))
                cd_val = float(fr_p["nemenyi_CD_005"].iloc[0]) if "nemenyi_CD_005" in fr_p.columns else 1.6
                fig_fr = px.bar(
                    fr_p[::-1], x="avg_rank", y="Model Name", color="family", orientation="h",
                    text=fr_p[::-1]["avg_rank"].map(lambda v: f"{v:.2f}"),
                    title=f"Friedman Average Ranks Across 72 Blocks (Lower = Better · CD={cd_val:.2f})",
                )
                fig_fr.add_vline(x=float(fr_p["avg_rank"].iloc[0]) + cd_val, line_dash="dash", line_color="#e11d48", annotation_text="Best + CD")
                style_plotly(fig_fr, pal, height=380)
                st.plotly_chart(fig_fr, use_container_width=True)

        g1, g2 = st.columns([1.25, 1.0])
        with g1:
            if not bench_h.empty:
                bh = bench_h[bench_h["model"] != "M0_CoupledODE"].copy()
                bh["Model"] = bh["model"].map(lambda m: MODEL_DISPLAY_NAMES.get(m, m))
                fig_bh = px.line(bh, x="horizon_days", y="RMSE", color="Model", markers=True, title="Multi-Horizon RMSE Degradation Across All AI Models (Day +1 to +180)")
                style_plotly(fig_bh, pal, height=400)
                st.plotly_chart(fig_bh, use_container_width=True)

        with g2:
            if not shap_df.empty:
                top_shap = shap_df.groupby("feature", as_index=False)["mean_abs_shap"].mean().sort_values("mean_abs_shap", ascending=True).tail(14)
                fig_sh = px.bar(top_shap, x="mean_abs_shap", y="feature", orientation="h", color="mean_abs_shap", color_continuous_scale="Tealgrn", title="TreeSHAP Top-14 Environmental & Climate Drivers")
                style_plotly(fig_sh, pal, height=400)
                fig_sh.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_sh, use_container_width=True)

        if not dm_df.empty:
            with st.expander("📐 Diebold-Mariano 10×10 Pairwise Statistical Test & Spatial Block CV"):
                dm_num = dm_df.set_index("model")
                fig_dm = px.imshow(dm_num.values, x=list(dm_num.columns), y=list(dm_num.index), color_continuous_scale="RdBu", zmin=0.0, zmax=0.10, text_auto=".3f", title="Diebold-Mariano Pairwise p-values (p < 0.05 = Significant)")
                style_plotly(fig_dm, pal, height=460)
                st.plotly_chart(fig_dm, use_container_width=True)
                if not spcv_df.empty:
                    st.dataframe(spcv_df, use_container_width=True, hide_index=True)

# =============================================================================
# TAB 7: DISSERTATION ASSETS & PUBLICATION FIGURE STUDIO
# =============================================================================
elif active_page == "assets":
    st.markdown("#### 📚 Dissertation, GIS Export & Manuscript Assets Studio (GeoTIFF · GeoPackage · 300–600 DPI Figures · LaTeX)")

    # ── WorldClim-Style GIS Export Studio (Esri ArcGIS, QGIS, RustGIS) ────────
    with st.expander("🗺️ WorldClim-Style GIS Export Studio — Actual & Prediction GeoTIFF (.tif + .qml + .clr) & GeoPackage (.gpkg)", expanded=True):
        from src.data.geotiff_exporter import (
            DATASET_VARIABLES,
            export_geopackage_bytes,
            export_geotiff_bytes,
            get_export_catalog,
        )

        gis_cat = get_export_catalog()
        gc1, gc2, gc3, gc4 = st.columns(4)
        with gc1:
            gis_ds = st.selectbox(
                "1. Dataset Type",
                ["cmip6", "actual", "operational"],
                format_func=lambda k: {
                    "actual": "Actual / Observed Baseline (Epidemiological + WorldClim)",
                    "operational": "Prediction: Operational Forecast (Day +1..+180)",
                    "cmip6": "Prediction: WorldClim CMIP6 Scenario (2020–2150)",
                }[k],
                key="gis_studio_ds",
            )
        with gc2:
            if gis_ds == "cmip6":
                gis_scen = st.selectbox("2. CMIP6 Scenario", ["SSP585", "SSP245", "baseline"], index=0, key="gis_studio_scen")
                gis_year = st.selectbox("3. Target Year", gis_cat["cmip6_years"], index=gis_cat["cmip6_years"].index(2050) if 2050 in gis_cat["cmip6_years"] else 0, key="gis_studio_year")
                gis_hday = 7
            elif gis_ds == "operational":
                gis_scen = "operational"
                gis_year = 2026
                gis_hday = st.selectbox("2. Forecast Horizon (Days)", gis_cat["horizons"], index=gis_cat["horizons"].index(int(sel_horizon)) if int(sel_horizon) in gis_cat["horizons"] else 0, key="gis_studio_hday")
                gis_model = st.selectbox("3. Prediction Model (Synced)", model_names_all, index=model_names_all.index(sel_map_model) if sel_map_model in model_names_all else 0, format_func=lambda m: model_short_map.get(m, m), key="gis_studio_model")
            else:
                gis_scen = "baseline"
                gis_year = 2026
                gis_hday = 7
                gis_model = sel_map_model
                st.info("Period: Observed Baseline Surveillance + WorldClim BIO Climatology")
        if gis_ds == "cmip6":
            gis_model = sel_map_model
        with gc3:
            var_opts = list(DATASET_VARIABLES[gis_ds].keys())
            gis_var = st.selectbox(
                "Variable / Band",
                var_opts,
                format_func=lambda v: DATASET_VARIABLES[gis_ds][v],
                key="gis_studio_var",
            )
            gis_res = st.selectbox(
                "WorldClim Resolution (EPSG:4326)",
                ["2.5m", "30s"],
                format_func=lambda r: gis_cat["resolutions"][r],
                key="gis_studio_res",
            )
        with gc4:
            gis_meth = st.selectbox(
                "Rasterization Method",
                ["polygon", "smooth"],
                format_func=lambda m: gis_cat["methods"][m],
                key="gis_studio_meth",
            )
            st.caption("CRS: EPSG:4326 (WGS84) · Float32 · LZW · NoData=-9999.0 · Esri/QGIS/RustGIS ready")

        gb1, gb2, gb3 = st.columns(3)
        with gb1:
            if st.button("🗺️ Build GeoTIFF (.tif)", key="btn_studio_tif", type="primary", use_container_width=True):
                with st.spinner("Rasterizing EPSG:4326 Float32 GeoTIFF..."):
                    st.session_state["gis_studio_result"] = export_geotiff_bytes(
                        dataset=gis_ds, scenario=gis_scen, year=int(gis_year), horizon_day=int(gis_hday),
                        model=gis_model, variable=gis_var, resolution=gis_res, method=gis_meth, bundle_zip=False,
                    )
        with gb2:
            if st.button("📦 Build Styled GIS Bundle (.zip: .tif + QGIS .qml + Esri .clr)", key="btn_studio_zip", use_container_width=True):
                with st.spinner("Building GeoTIFF + QGIS .qml + Esri .clr + .tif.aux.xml bundle..."):
                    st.session_state["gis_studio_result"] = export_geotiff_bytes(
                        dataset=gis_ds, scenario=gis_scen, year=int(gis_year), horizon_day=int(gis_hday),
                        model=gis_model, variable=gis_var, resolution=gis_res, method=gis_meth, bundle_zip=True,
                    )
        with gb3:
            if st.button("🌐 Build Vector GeoPackage (.gpkg — Tambon Polygons)", key="btn_studio_gpkg", use_container_width=True):
                with st.spinner("Exporting OGC GeoPackage (.gpkg) with exact THA_adm3 polygons..."):
                    st.session_state["gis_studio_result"] = export_geopackage_bytes(
                        dataset=gis_ds, scenario=gis_scen, year=int(gis_year), horizon_day=int(gis_hday),
                        model=gis_model,
                    )

        gis_res_obj = st.session_state.get("gis_studio_result")
        if gis_res_obj:
            meta_r = gis_res_obj["metadata"]
            st.success(f"Ready: `{gis_res_obj['filename']}` ({len(gis_res_obj['bytes'])/1024:.1f} KB) · CRS: `{meta_r.get('crs', meta_r.get('CRS', 'EPSG:4326'))}`")
            st.download_button(
                label=f"⬇️ Download {gis_res_obj['filename']}",
                data=gis_res_obj["bytes"],
                file_name=gis_res_obj["filename"],
                mime=gis_res_obj["media_type"],
                type="primary",
                key="dl_studio_gis_out",
            )
            if "band_stats" in meta_r:
                st.dataframe(pd.DataFrame(meta_r["band_stats"]), use_container_width=True, hide_index=True)

    assets_root = Path(_get_resolved_paths()["reports_dir"]) / "dissertation_assets"
    fig_dir = assets_root / "figures"
    tab_dir = assets_root / "tables"
    zip_path = assets_root / "OV_GeoAI_v3_Dissertation_Assets_Bundle.zip"

    with st.expander("⚙️ Generate New Dissertation Assets (Custom Date / Scenario / DPI / Upload CSV)", expanded=True):
        rc1, rc2, rc3, rc4 = st.columns(4)
        with rc1:
            gen_date = st.date_input("Reference Date Tag", value=pd.Timestamp.now().date())
            gen_dpi = st.selectbox("Resolution (DPI)", [150, 300, 600], index=1)
        with rc2:
            gen_scen = st.selectbox("CMIP6 Scenario", ["SSP585", "SSP245"], index=0)
            gen_dt = st.slider("What-If ΔT Marker (°C)", -1.0, 5.0, 2.5, 0.5)
        with rc3:
            gen_mda = st.slider("What-If MDA Marker (%)", 0, 80, 50, 10) / 100.0
            h_preset = st.selectbox("Early Warning Map Horizons", ["7, 30, 90, 180", "1, 7, 15, 30", "3, 10, 45, 90"], index=0)
        with rc4:
            uploaded_csv = st.file_uploader("Upload Custom Station CSV (Optional)", type=["csv"])
            btn_gen = st.button("🎨 Generate / Refresh All Figures & Tables", type="primary", use_container_width=True)

        if btn_gen:
            with st.spinner(f"Rendering 8 figures at {gen_dpi} DPI + 8 CSV/LaTeX tables + ZIP bundle..."):
                from src.reports.dissertation_figures import generate_all_dissertation_assets
                from src.data.weather_engine import _compute_hourly_bio_telemetry

                custom_df = None
                if uploaded_csv is not None:
                    try:
                        raw_up = pd.read_csv(uploaded_csv)
                        if "timestamp" in raw_up.columns and "temp_c" in raw_up.columns:
                            for col_def, val_def in [("solar_wm2", 450.0), ("rain_mm", 0.0), ("rh_pct", 72.0)]:
                                if col_def not in raw_up.columns:
                                    raw_up[col_def] = val_def
                            if "cercarial_shedding_index" not in raw_up.columns:
                                raw_up = _compute_hourly_bio_telemetry(raw_up)
                            custom_df = raw_up
                    except Exception as up_err:
                        st.error(f"Could not parse CSV: {up_err}")

                h_tuple = tuple(int(x.strip()) for x in h_preset.split(","))
                man = generate_all_dissertation_assets(
                    dpi=int(gen_dpi), ref_date=str(gen_date), scenario=gen_scen,
                    what_if_delta_t=float(gen_dt), what_if_mda=float(gen_mda),
                    custom_weather_df=custom_df, horizons_map=h_tuple,  # type: ignore[arg-type]
                )
                st.success(f"Generated {len(man['figures'])} figures (PNG+PDF) & {len(man['tables'])} tables (CSV+LaTeX) at {gen_dpi} DPI!")

    from src.reports.figure_narratives import (
        build_manuscript_companion_md,
        build_manuscript_companion_tex,
        get_narrative_for_stem,
    )
    cur_lang = st.session_state["lang"]
    dl_b1, dl_b2, dl_b3 = st.columns([1.6, 1.0, 1.0])
    with dl_b1:
        if zip_path.exists():
            st.download_button(
                label="📦 Download Complete Dissertation Bundle (.ZIP — PNG + PDF + CSV + LaTeX)",
                data=zip_path.read_bytes(), file_name=zip_path.name, mime="application/zip", type="primary", use_container_width=True,
            )
    with dl_b2:
        st.download_button(
            label="📄 Manuscript Companion (.md — Results→Conclusions)",
            data=build_manuscript_companion_md(lang=cur_lang).encode("utf-8"),
            file_name=f"OV_GeoAI_v3_Manuscript_Companion_{cur_lang.upper()}.md",
            mime="text/markdown",
            use_container_width=True,
            key="dl_companion_md",
        )
    with dl_b3:
        st.download_button(
            label="📝 LaTeX Companion (.tex — Results→Conclusions)",
            data=build_manuscript_companion_tex(lang=cur_lang).encode("utf-8"),
            file_name=f"OV_GeoAI_v3_Manuscript_Companion_{cur_lang.upper()}.tex",
            mime="text/plain",
            use_container_width=True,
            key="dl_companion_tex",
        )

    # Filter out raw CASCAP Fig09/Table9 from UI gallery
    png_files = [p for p in (sorted(fig_dir.glob("*.png")) if fig_dir.exists() else []) if not p.stem.startswith("Fig09")]
    for i in range(0, len(png_files), 2):
        cols = st.columns(2)
        for col_ui, png_p in zip(cols, png_files[i : i + 2]):
            pdf_p = png_p.with_suffix(".pdf")
            narr = get_narrative_for_stem(png_p.stem, lang=cur_lang)
            with col_ui:
                st.markdown(f"##### {png_p.stem}")
                st.image(str(png_p), use_container_width=True)
                b_dl1, b_dl2 = st.columns(2)
                with b_dl1:
                    st.download_button("⬇️ PNG (300 DPI)", data=png_p.read_bytes(), file_name=png_p.name, mime="image/png", key=f"dl_png_{png_p.name}", use_container_width=True)
                with b_dl2:
                    if pdf_p.exists():
                        st.download_button("⬇️ Vector PDF", data=pdf_p.read_bytes(), file_name=pdf_p.name, mime="application/pdf", key=f"dl_pdf_{pdf_p.name}", use_container_width=True)
                if narr:
                    with st.expander(
                        "📖 คำอธิบายวิชาการ: Results → Discussion & Conclusions" if cur_lang == "th" else "📖 Scientific Narrative: Results → Discussion & Conclusions",
                        expanded=True,
                    ):
                        st.caption(f"**{'คำอธิบายภาพ' if cur_lang == 'th' else 'Caption'}:** {narr['caption']}")
                        st.markdown(f"**📊 {'ผลการศึกษา (Results)' if cur_lang == 'th' else 'Results'}:** {narr['results']}")
                        st.markdown(f"**🔬 {'การอภิปรายผล (Discussion)' if cur_lang == 'th' else 'Discussion'}:** {narr['discussion']}")
                        st.markdown(f"**✅ {'สรุปผล (Conclusions)' if cur_lang == 'th' else 'Conclusions'}:** {narr['conclusions']}")

    csv_files = [p for p in (sorted(tab_dir.glob("*.csv")) if tab_dir.exists() else []) if not p.stem.startswith("Table9")]
    if csv_files:
        st.markdown("### 📊 Publication Tables (CSV + LaTeX + Results → Discussion & Conclusions)")
        sel_tab_name = st.selectbox("Select Table", [p.stem for p in csv_files])
        sel_csv_p = tab_dir / f"{sel_tab_name}.csv"
        sel_tex_p = tab_dir / f"{sel_tab_name}.tex"
        st.dataframe(pd.read_csv(sel_csv_p), use_container_width=True, hide_index=True)
        tab_narr = get_narrative_for_stem(sel_tab_name, lang=cur_lang)
        if tab_narr:
            st.markdown(
                f"""
                <div style="background:{pal['card']}; border:1px solid {pal['border']}; border-left:4px solid {pal['accent']};
                            border-radius:10px; padding:12px 16px; margin:8px 0 12px 0;">
                  <div style="font-size:12.5px; color:{pal['muted']}; margin-bottom:6px;"><b>Caption:</b> {tab_narr['caption']}</div>
                  <div style="font-size:13px; color:{pal['text']}; margin-bottom:4px;"><b>📊 Results:</b> {tab_narr['results']}</div>
                  <div style="font-size:13px; color:{pal['text']}; margin-bottom:4px;"><b>🔬 Discussion:</b> {tab_narr['discussion']}</div>
                  <div style="font-size:13px; color:{pal['text']};"><b>✅ Conclusions:</b> {tab_narr['conclusions']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        td1, td2 = st.columns(2)
        with td1:
            st.download_button("⬇️ Download CSV", data=sel_csv_p.read_bytes(), file_name=sel_csv_p.name, mime="text/csv", use_container_width=True)
        with td2:
            if sel_tex_p.exists():
                st.download_button("⬇️ Download LaTeX (.tex)", data=sel_tex_p.read_bytes(), file_name=sel_tex_p.name, mime="text/plain", use_container_width=True)

# =============================================================================
# TAB: DATA INGESTION TEMPLATES & MODEL RETRAINING
# =============================================================================
elif active_page == "ingest":
    st.markdown(
        "#### 📥 Field Survey Excel Templates, Data Upload & Automated 10-Model Retraining"
        if st.session_state["lang"] == "en"
        else "#### 📥 ดาวน์โหลดแบบฟอร์ม Excel, อัปโหลดข้อมูลสำรวจใหม่ และ Retrain 10 โมเดล AI"
    )
    st.caption(
        "Download standardized `.xlsx` templates for Bithynia snails, Cyprinid fish, Human OV surveillance, or TMD/KKU weather stations. "
        "Upload completed files to validate, append safely to the repository, and trigger Quick or Full 10-Model retraining (with automatic model backup)."
    )

    from src.data.templates import TEMPLATE_SPECS, generate_all_templates
    from src.data.ingestion import get_ingestion_history, ingest_uploaded_survey
    from src.models.retrain_runner import get_retrain_status, start_background_retrain

    tpl_dir = _PROJ_ROOT / "templates"
    if not tpl_dir.exists() or len(list(tpl_dir.glob("*.xlsx"))) < 4:
        generate_all_templates()

    st.markdown("##### 1️⃣ Download Standardized Excel Templates (`.xlsx` — includes `Survey_Data` + `Data_Dictionary` sheets)")
    tc1, tc2, tc3, tc4 = st.columns(4)
    tpl_cards = [
        ("snail", "🐌 Snail Field Survey", "Bs.g., B.f., Bs.s. counts, water chemistry & OV cercariae+"),
        ("fish", "🐟 Cyprinid Fish Survey", "Fish species, pepsin-HCl tested, OV metacercariae+"),
        ("human", "🩺 Human OV Surveillance", "PDPA-safe counts: tested, OV+, Praziquantel treated, U/S PDF, CCA"),
        ("weather", "🌦️ TMD / KKU Weather", "Station daily Tmean/Tmin/Tmax, Rain, RH, Solar, Wind, Water Temp"),
    ]
    for col_ui, (t_key, t_hdr, t_desc) in zip([tc1, tc2, tc3, tc4], tpl_cards):
        fname = TEMPLATE_SPECS[t_key]["filename"]
        fpath = tpl_dir / fname
        with col_ui:
            st.markdown(f"**{t_hdr}**")
            st.caption(t_desc)
            if fpath.exists():
                st.download_button(
                    f"⬇️ {fname.replace('Template_', '')}",
                    data=fpath.read_bytes(),
                    file_name=fname,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"dl_tpl_{t_key}",
                    use_container_width=True,
                )

    st.markdown("---")
    st.markdown("##### 2️⃣ Upload Completed Survey / Weather Data (Strict Schema & GPS Validation)")
    up_c1, up_c2 = st.columns([1.0, 2.0])
    with up_c1:
        up_type = st.selectbox(
            "Dataset Category",
            ["snail", "fish", "human", "weather"],
            format_func=lambda k: {
                "snail": "🐌 Snail Field Survey (Template 01)",
                "fish": "🐟 Cyprinid Fish Survey (Template 02)",
                "human": "🩺 Human OV Surveillance (Template 03)",
                "weather": "🌦️ TMD / KKU Weather Log (Template 04)",
            }[k],
        )
    with up_c2:
        up_file = st.file_uploader("Upload `.xlsx` or `.csv` file", type=["xlsx", "csv"], key="survey_uploader")

    if up_file is not None and st.button("✅ Validate & Ingest Data", type="primary"):
        res_ing = ingest_uploaded_survey(up_file, data_type=up_type, filename=up_file.name)
        if res_ing["status"] == "ingested":
            st.success(
                f"Ingested **{res_ing['rows_added']:,} rows** into `{up_type}_ingested.parquet` "
                f"(Total stored: {res_ing['total_stored_rows']:,} rows)."
            )
            if res_ing.get("new_suppressed_pois_detected", 0) > 0:
                st.warning(
                    f"Automatic Surveillance Trigger: {res_ing['new_suppressed_pois_detected']} confirmed POI(s) detected in newly activated surveillance area — maps unlocked automatically."
                )
            for w in res_ing.get("warnings", []):
                st.info(w)
            st.cache_data.clear()
        else:
            st.error("Validation failed — please check template columns and values:")
            for err in res_ing.get("errors", []):
                st.write(f"- {err}")

    st.markdown("---")
    st.markdown("##### 3️⃣ Retrain All 10 AI Models (Automatic Model Backup Before Overwrite)")
    rt1, rt2, rt3 = st.columns([1.2, 1.2, 1.4])
    with rt1:
        if st.button("⚡ Quick Retrain (~90s)", use_container_width=True, help="Backups models -> snail_sdm -> 10-model fast benchmark -> early_warning"):
            resp_rt = start_background_retrain(mode="quick")
            st.info(resp_rt["message"])
    with rt2:
        if st.button("🚀 Full 10-Model Retrain (~8m)", type="primary", use_container_width=True, help="Backups models -> snail_sdm -> full 10-model benchmark -> early_warning -> report -> 9 dissertation figures"):
            resp_rt = start_background_retrain(mode="full")
            st.info(resp_rt["message"])
    with rt3:
        if st.button("🔄 Refresh Job Status & Logs", use_container_width=True):
            st.rerun()

    rt_st = get_retrain_status()
    st.markdown(f"**Current Retrain Job State:** `{rt_st.get('state', 'IDLE')}` · Mode: `{rt_st.get('mode')}` · Started: `{rt_st.get('started_at', '--')}`")
    if rt_st.get("backup_path"):
        st.caption(f"Last automatic model backup: `{rt_st['backup_path']}`")
    if rt_st.get("log_tail"):
        with st.expander("Live Retrain Log Output", expanded=(rt_st.get("state") == "RUNNING")):
            st.code(rt_st["log_tail"], language="bash")

    hist = get_ingestion_history()
    if hist:
        st.markdown("##### 📋 Data Ingestion Audit Log")
        st.dataframe(pd.DataFrame(hist), use_container_width=True, hide_index=True)

# =============================================================================
# TAB 8: GLOBAL APP SETTINGS (Language, Medical/Dark Theme, FPS, Auto-Refresh)
# =============================================================================
elif active_page == "settings":
    st.markdown("#### ⚙️ Global Platform Settings / ตั้งค่าระบบส่วนกลาง")
    st.caption("Configure display language, clinical visual theme, live refresh cadence, and time-lapse animation smoothness.")

    scol1, scol2 = st.columns(2)
    with scol1:
        st.markdown("##### 🌐 Language & Localization")
        lang_opt = st.radio(
            "Interface Language",
            ["en", "th"],
            index=0 if st.session_state["lang"] == "en" else 1,
            format_func=lambda x: "English (Default)" if x == "en" else "ภาษาไทย (Thai)",
        )
        st.markdown("##### 🎨 Medical UI Theme")
        theme_opt = st.radio(
            "Visual Theme",
            ["light", "dark"],
            index=0 if st.session_state["theme_mode"] == "light" else 1,
            format_func=lambda x: "Medical Clinical Light (Default — Recommended for Healthcare)" if x == "light" else "SOC Bio-Defense War-Room (Dark Tactical)",
        )

    with scol2:
        st.markdown("##### 🎞️ Bio-Hazard Time-Lapse Smoothness")
        smooth_opt = st.radio(
            "Animation Interpolation Density",
            ["ultra", "balanced", "fast"],
            index=["ultra", "balanced", "fast"].index(st.session_state["tl_smoothness"]),
            format_func=lambda x: {
                "ultra": "Ultra-Smooth (60 interpolated frames · 65 ms/frame)",
                "balanced": "Balanced (36 frames · 95 ms/frame)",
                "fast": "Fast Preview (20 frames · 145 ms/frame)",
            }[x],
        )
        st.markdown("##### 🔄 Live Risk Map & Weather Auto-Refresh")
        ar_opts = [0, 60, 300, 900]
        ar_cur = int(st.session_state.get("auto_refresh_sec", 300))
        ar_opt = st.selectbox(
            "Auto-Refresh Interval",
            ar_opts,
            index=ar_opts.index(ar_cur) if ar_cur in ar_opts else 2,
            format_func=lambda s: {0: "Off (Manual Refresh Only)", 60: "Every 1 Minute (60s)", 300: "Every 5 Minutes (300s · Default)", 900: "Every 15 Minutes (900s)"}[s],
        )

    if st.button("💾 Apply Global Settings", type="primary"):
        st.session_state["lang"] = lang_opt
        st.session_state["theme_mode"] = theme_opt
        st.session_state["tl_smoothness"] = smooth_opt
        st.session_state["auto_refresh_sec"] = ar_opt
        st.rerun()
