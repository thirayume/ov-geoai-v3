"""
Coupled 5-Compartment Daily Multi-Host Mechanistic ODE Model for OV-GeoAI-v3 (Component 5).

Vectorized NumPy implementation across ``N`` spatial units (all 5,926 Thai Tambons
in <0.5 s) tracking infection proportions in ``[0, 1]`` for five coupled hosts:

- ``I_Bsg``   — *Bithynia siamensis goniomphalos*
- ``I_Bf``    — *Bithynia funiculata*
- ``I_Bss``   — *Bithynia siamensis siamensis*
- ``I_fish``  — Freshwater Cyprinid fish (2nd intermediate host)
- ``I_human`` — Human definitive host (with optional Praziquantel MDA)

Key scientific features:
1. Uses finite, lab-calibrated thermal curves from ``data/processed/lab_thermal_params.json``
   combined with taxon-specific thermal offsets & niche weights from
   ``config/species_config.yaml``.
2. Incorporates ``active_fraction = 1 - aestivation(T, prec_mm)`` capturing both
   heat/cold thermal dormancy (``Snail_Aestivation.csv``) and dry-season drought
   aestivation, plus dynamic habitat suitability ``H_s`` from ``snail_sdm.py``.
3. Uses exact exponential-Euler daily integration per compartment so states are
   strictly guaranteed to remain finite and within ``[0, 1]`` without stiffness.
4. Exposes:
   - ``CoupledMultiHostODE`` class (clean OO wrapper)
   - ``compute_kt_components(...)`` -> ``KT_Bsg``, ``KT_Bf``, ``KT_Bss``, ``KT_eff``
   - ``simulate_daily_trajectory(...)`` -> 1..180-day rolling forecasts
   - ``solve_equilibrium(...)`` -> 2020–2150 CMIP6 & What-If scenario equilibria
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.biology.lab_calibration import (
    briere,
    exp_mortality,
    load_lab_params,
    logistic_dec,
    logistic_inc,
    u_shaped_mortality,
)

SPECIES_KEYS: tuple[str, str, str] = ("Bsg", "Bf", "Bss")
STATE_KEYS: tuple[str, str, str, str, str] = ("I_Bsg", "I_Bf", "I_Bss", "I_fish", "I_human")
MONTH_DAYS: np.ndarray = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=float)

# Default species/host parameters (merged with config/species_config.yaml)
DEFAULT_SPECIES_PARAMS: dict[str, Any] = {
    "species": {
        "Bsg": {
            "thermal": {
                "T_opt": 29.5,
                "T_min": 11.0,
                "T_max": 40.5,
                "delta_T_opt_from_Bsg": 0.0,
                "mortality_scale": 1.0,
                "aestivation_T_thresh": 32.5,
                "aestivation_rain_thresh_mm": 35.0,
                "aestivation_steepness": 0.45,
            },
            "transmission_weight": 1.00,
        },
        "Bf": {
            "thermal": {
                "T_opt": 26.5,
                "T_min": 9.5,
                "T_max": 37.5,
                "delta_T_opt_from_Bsg": -3.0,
                "mortality_scale": 1.15,
                "aestivation_T_thresh": 30.5,
                "aestivation_rain_thresh_mm": 45.0,
                "aestivation_steepness": 0.50,
            },
            "transmission_weight": 0.85,
        },
        "Bss": {
            "thermal": {
                "T_opt": 28.5,
                "T_min": 11.5,
                "T_max": 39.5,
                "delta_T_opt_from_Bsg": -1.0,
                "mortality_scale": 1.05,
                "aestivation_T_thresh": 32.0,
                "aestivation_rain_thresh_mm": 40.0,
                "aestivation_steepness": 0.40,
            },
            "transmission_weight": 0.80,
        },
    },
    "fish": {
        "thermal": {
            "T_opt": 28.5,
            "T_min": 10.0,
            "T_max": 41.0,
            "beta_sf_briere_k": 4.63e-6,
            "beta_sf_scale": 1.50,
            "mu_f_daily_base": 0.00274,
            "T_ref": 28.0,
        }
    },
    "human": {
        "beta_fh_daily_base": 0.0020,
        "beta_hs0_daily_base": 0.0060,
        "gamma_h_daily": 0.000274,
        "mu_h_daily": 0.0000391,
        "regional_raw_fish_multiplier": {
            "Northeast": 1.35,
            "North": 0.95,
            "Central": 0.45,
            "East": 0.40,
            "West": 0.45,
            "South": 0.25,
        },
        "mda": {
            "praziquantel_efficacy": 0.92,
            "default_coverage": 0.0,
            "max_coverage": 0.95,
            "clearance_boost_per_coverage": 0.0085,
        },
    },
}


# ---------------------------------------------------------------------------
# Config loader helper
# ---------------------------------------------------------------------------


def _load_merged_species_cfg(species_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load ``config/species_config.yaml`` and merge defaults safely."""
    user_cfg = species_cfg
    if user_cfg is None:
        try:
            from src.utils.config import load_species_config  # type: ignore

            user_cfg = load_species_config()
        except Exception:
            yaml_path = Path(__file__).resolve().parents[2] / "config" / "species_config.yaml"
            if yaml_path.exists():
                user_cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            else:
                user_cfg = {}

    merged = {
        "species": {},
        "fish": {"thermal": dict(DEFAULT_SPECIES_PARAMS["fish"]["thermal"])},
        "human": {
            **DEFAULT_SPECIES_PARAMS["human"],
            "mda": dict(DEFAULT_SPECIES_PARAMS["human"]["mda"]),
            "regional_raw_fish_multiplier": dict(
                DEFAULT_SPECIES_PARAMS["human"]["regional_raw_fish_multiplier"]
            ),
        },
    }
    if isinstance(user_cfg, dict):
        u_sp = user_cfg.get("species", {}) or {}
        for sp in SPECIES_KEYS:
            d_sp = DEFAULT_SPECIES_PARAMS["species"][sp]
            cur = u_sp.get(sp, {}) if isinstance(u_sp, dict) else {}
            th = dict(d_sp["thermal"])
            if isinstance(cur.get("thermal"), dict):
                th.update(cur["thermal"])
            merged["species"][sp] = {
                "thermal": th,
                "transmission_weight": float(
                    cur.get("transmission_weight", d_sp["transmission_weight"])
                ),
            }
        u_fish = user_cfg.get("fish", {}) or {}
        if isinstance(u_fish.get("thermal"), dict):
            merged["fish"]["thermal"].update(u_fish["thermal"])

        u_hum = user_cfg.get("human", {}) or {}
        for k in ("beta_fh_daily_base", "beta_hs0_daily_base", "gamma_h_daily", "mu_h_daily"):
            if k in u_hum and u_hum[k] is not None:
                merged["human"][k] = float(u_hum[k])
        if isinstance(u_hum.get("mda"), dict):
            merged["human"]["mda"].update(u_hum["mda"])
        if isinstance(u_hum.get("regional_raw_fish_multiplier"), dict):
            merged["human"]["regional_raw_fish_multiplier"].update(
                u_hum["regional_raw_fish_multiplier"]
            )
    else:
        merged["species"] = DEFAULT_SPECIES_PARAMS["species"]

    return merged


def _as_h_arrays(
    h_dict: dict[str, np.ndarray | float] | None, n: int
) -> dict[str, np.ndarray]:
    """Normalize ``H_dict`` into length-``N`` float64 arrays clipped to ``[0, 1]``."""
    out: dict[str, np.ndarray] = {}
    for sp in SPECIES_KEYS:
        if h_dict is None:
            val: np.ndarray | float = 0.6 if sp == "Bsg" else 0.3
        elif f"H_{sp}" in h_dict:
            val = h_dict[f"H_{sp}"]
        elif sp in h_dict:
            val = h_dict[sp]
        else:
            val = 0.3
        arr = np.broadcast_to(np.asarray(val, dtype=np.float64), (n,)).copy()
        out[sp] = np.clip(np.where(np.isfinite(arr), arr, 0.0), 0.0, 1.0)
    return out


def _exp_euler_step(
    state: np.ndarray, inflow_rate: np.ndarray, outflow_rate: np.ndarray, dt: float
) -> np.ndarray:
    """
    Exact exponential-Euler step for ``dI/dt = A*(1 - I) - B*I = A - (A + B)*I``.
    Strictly preserves ``0 <= I <= 1`` for all ``A >= 0, B >= 0, dt >= 0``.
    """
    a = np.maximum(inflow_rate, 0.0)
    b = np.maximum(outflow_rate, 0.0)
    total = a + b
    eq = np.divide(a, total, out=np.zeros_like(state), where=total > 1e-15)
    decay = np.exp(-np.clip(total * dt, 0.0, 60.0))
    nxt = eq + (state - eq) * decay
    return np.clip(np.where(np.isfinite(nxt), nxt, state), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Vectorized Thermal & Ecological Rate Engine
# ---------------------------------------------------------------------------


class CoupledMultiHostODE:
    """Vectorized 5-compartment mechanistic OV transmission model."""

    def __init__(
        self,
        lab_params: dict[str, Any] | None = None,
        species_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.lab = lab_params if lab_params is not None else load_lab_params()
        self.cfg = _load_merged_species_cfg(species_cfg)

        # Reference wild-pond beta_sf scale at 28 C (links lab shape to field scale)
        ft = self.cfg["fish"]["thermal"]
        v28_cfg = float(
            briere(28.0, float(ft["beta_sf_briere_k"]), float(ft["T_min"]), float(ft["T_max"]))
        ) * float(ft.get("beta_sf_scale", 1.50))
        fi = self.lab["fish_infection"]
        v28_lab = float(briere(28.0, float(fi["k"]), float(fi["t0"]), float(fi["tm"])))
        self._beta_sf_field_scale = (v28_cfg / v28_lab) if v28_lab > 1e-12 else 1.0

    # ── Snail thermal curves ──────────────────────────────────────────────────

    def f_s_species(self, temp_c: np.ndarray | float, sp: str) -> np.ndarray:
        """Relative snail infection rate ``f_s(T)`` for taxon ``sp`` (1.0 at species ref T)."""
        t = np.asarray(temp_c, dtype=np.float64)
        delta_t = float(self.cfg["species"][sp]["thermal"].get("delta_T_opt_from_Bsg", 0.0))
        t_eff = t - delta_t  # cooler-adapted Bf sees warm air as hotter
        fs_p = self.lab["snail_infection_fs"]
        c, t0, tm = float(fs_p["c"]), float(fs_p["t0"]), float(fs_p["tm"])
        t_ref = float(fs_p.get("t_ref", 28.0))
        v_ref = float(briere(t_ref, c, t0, tm))
        val = briere(t_eff, c, t0, tm)
        out = val / max(v_ref, 1e-12)
        return np.clip(np.where(np.isfinite(out), out, 0.0), 0.0, 4.0)

    def mu_s_species(self, temp_c: np.ndarray | float, sp: str) -> np.ndarray:
        """Finite daily snail mortality ``mu_s(T)`` (/day) for taxon ``sp``."""
        t = np.asarray(temp_c, dtype=np.float64)
        sp_th = self.cfg["species"][sp]["thermal"]
        delta_t = float(sp_th.get("delta_T_opt_from_Bsg", 0.0))
        m_scale = float(sp_th.get("mortality_scale", 1.0))
        t_eff = t - delta_t
        sm = self.lab["snail_mortality"]
        mu = m_scale * exp_mortality(
            t_eff, float(sm["a"]), float(sm["b"]), t_ref=float(sm.get("t_ref", 28.0))
        )
        return np.clip(np.where(np.isfinite(mu), mu, 0.015), 1e-4, 0.95)

    def aestivation_prob(
        self,
        temp_c: np.ndarray | float,
        prec_monthly_mm: np.ndarray | float,
        sp: str,
    ) -> np.ndarray:
        """
        Combined thermal dormancy (heat aestivation + cold torpor from lab
        ``Snail_Aestivation.csv``) and dry-season drought aestivation in ``[0, 0.95]``.
        """
        t = np.asarray(temp_c, dtype=np.float64)
        p = np.maximum(np.asarray(prec_monthly_mm, dtype=np.float64), 0.0)

        sp_th = self.cfg["species"][sp]["thermal"]
        delta_t = float(sp_th.get("delta_T_opt_from_Bsg", 0.0))
        t_eff = t - delta_t

        # Lab-calibrated thermal aestivation / torpor (air-temperature branch)
        aes = self.lab["snail_aestivation"].get("air_temp", self.lab["snail_aestivation"].get("water_temp", {}))
        # Shift high threshold smoothly toward field air aestivation onset (~32.5 C for Bsg)
        t50_high_lab = float(aes.get("t50_high", 30.2))
        t50_high_cfg = float(sp_th.get("aestivation_T_thresh", 32.5))
        t50_high = 0.5 * (t50_high_lab + t50_high_cfg)
        k_high = float(sp_th.get("aestivation_steepness", aes.get("k_high", 0.55)))
        t50_low = float(aes.get("t50_low", 20.1))
        k_low = float(aes.get("k_low", 0.65))

        p_heat = logistic_inc(t_eff, k_high, t50_high)
        p_cold = logistic_dec(t_eff, k_low, t50_low)
        p_thermal = 1.0 - (1.0 - p_heat) * (1.0 - p_cold)

        # Dry-season rainfall drought aestivation (Bsg aestivates strongly in dry season)
        rain_thresh = float(sp_th.get("aestivation_rain_thresh_mm", 35.0))
        drought_strength = 0.65 if sp == "Bsg" else (0.45 if sp == "Bss" else 0.25)
        p_drought = drought_strength / (
            1.0 + np.exp(np.clip((p - rain_thresh) / max(rain_thresh * 0.35, 5.0), -30.0, 30.0))
        )

        p_total = 1.0 - (1.0 - p_thermal) * (1.0 - p_drought)
        return np.clip(np.where(np.isfinite(p_total), p_total, 0.0), 0.0, 0.95)

    def active_fraction(
        self,
        temp_c: np.ndarray | float,
        prec_monthly_mm: np.ndarray | float,
        sp: str,
    ) -> np.ndarray:
        """Fraction of snails actively foraging and shedding cercariae ``(1 - aestivation)``."""
        return np.clip(1.0 - self.aestivation_prob(temp_c, prec_monthly_mm, sp), 0.05, 1.0)

    # ── Fish thermal curves ───────────────────────────────────────────────────

    def beta_sf(self, temp_c: np.ndarray | float) -> np.ndarray:
        """Cercaria-to-fish daily infection rate ``beta_sf(T)`` (/day)."""
        fi = self.lab["fish_infection"]
        raw = briere(temp_c, float(fi["k"]), float(fi["t0"]), float(fi["tm"]))
        out = raw * self._beta_sf_field_scale
        return np.clip(np.where(np.isfinite(out), out, 0.0), 0.0, 0.5)

    def mu_f(self, temp_c: np.ndarray | float) -> np.ndarray:
        """Wild Cyprinid daily mortality ``mu_f(T)`` scaled by lab thermal stress."""
        fm = self.lab["fish_mortality"]
        base_mu_f = float(self.cfg["fish"]["thermal"].get("mu_f_daily_base", 1.0 / 365.0))
        lab_mu = u_shaped_mortality(
            temp_c,
            float(fm["mu_min"]),
            float(fm["c_cold"]),
            float(fm["c_hot"]),
            float(fm["t_opt"]),
        )
        ref_28 = max(float(fm.get("mu_f_ref_28", fm["mu_min"])), 1e-6)
        rel_mult = np.clip(lab_mu / ref_28, 0.6, 4.0)
        out = base_mu_f * rel_mult
        return np.clip(np.where(np.isfinite(out), out, base_mu_f), 1e-4, 0.2)

    # ── Thermal Transmission Index (KT) ───────────────────────────────────────

    def compute_kt(
        self,
        temp_c: np.ndarray | float,
        prec_monthly_mm: np.ndarray | float,
        h_dict: dict[str, np.ndarray | float] | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute species-specific ``KT_Bsg``, ``KT_Bf``, ``KT_Bss`` and ``KT_eff``."""
        t = np.asarray(temp_c, dtype=np.float64)
        n = int(t.size) if t.ndim >= 1 else 1
        t_arr = np.broadcast_to(t, (n,)) if t.ndim <= 1 else t
        p_arr = np.broadcast_to(np.asarray(prec_monthly_mm, dtype=np.float64), t_arr.shape)

        h_arrs = _as_h_arrays(h_dict, t_arr.shape[-1])
        b_sf = self.beta_sf(t_arr)

        res: dict[str, np.ndarray] = {}
        kt_eff = np.zeros_like(t_arr, dtype=np.float64)
        for sp in SPECIES_KEYS:
            fs = self.f_s_species(t_arr, sp)
            mu = self.mu_s_species(t_arr, sp)
            act = self.active_fraction(t_arr, p_arr, sp)
            # Scale by 10x to remain comparable to V1 KT magnitude (~0 to 12)
            kt_sp = 10.0 * h_arrs[sp] * act * fs * b_sf / np.maximum(mu, 1e-5)
            kt_sp = np.where(np.isfinite(kt_sp), np.maximum(kt_sp, 0.0), 0.0)
            res[f"KT_{sp}"] = kt_sp
            res[f"active_{sp}"] = act
            w_sp = float(self.cfg["species"][sp].get("transmission_weight", 1.0))
            kt_eff += w_sp * kt_sp

        res["KT_eff"] = kt_eff
        return res

    # ── Daily step & rolling trajectory ───────────────────────────────────────

    def _human_multipliers(
        self, n: int, regions: np.ndarray | list[str] | None = None
    ) -> np.ndarray:
        """Return per-Tambon fish-to-human behavioral multiplier (raw fish consumption)."""
        if regions is None:
            return np.ones(n, dtype=np.float64)
        reg_map = self.cfg["human"].get("regional_raw_fish_multiplier", {})
        return np.array([float(reg_map.get(str(r), 0.8)) for r in regions], dtype=np.float64)

    def _mda_daily_clearance(self, mda_coverage: float) -> float:
        """Convert annual MDA coverage ``[0, 0.95]`` to additional daily human clearance."""
        mda_cfg = self.cfg["human"]["mda"]
        cov = float(np.clip(mda_coverage, 0.0, float(mda_cfg.get("max_coverage", 0.95))))
        eff = float(mda_cfg.get("praziquantel_efficacy", 0.92))
        boost = float(mda_cfg.get("clearance_boost_per_coverage", 0.0085))
        return cov * eff * boost

    def step_once(
        self,
        state: dict[str, np.ndarray],
        temp_c: np.ndarray,
        prec_monthly_mm: np.ndarray,
        h_arrs: dict[str, np.ndarray],
        dt: float = 1.0,
        mda_coverage: float = 0.0,
        raw_fish_mult: np.ndarray | float = 1.0,
    ) -> dict[str, np.ndarray]:
        """Advance all 5 coupled host compartments by ``dt`` days."""
        hum = self.cfg["human"]
        beta_hs0 = float(hum["beta_hs0_daily_base"])
        beta_fh = float(hum["beta_fh_daily_base"]) * np.asarray(raw_fish_mult, dtype=np.float64)
        loss_h = (
            float(hum["gamma_h_daily"])
            + float(hum["mu_h_daily"])
            + self._mda_daily_clearance(mda_coverage)
        )

        i_h = state["I_human"]
        i_f = state["I_fish"]
        next_state: dict[str, np.ndarray] = {}

        # 1. Update each Bithynia taxon and accumulate effective cercarial shedding
        s_eff = np.zeros_like(i_h)
        for sp in SPECIES_KEYS:
            w_sp = float(self.cfg["species"][sp].get("transmission_weight", 1.0))
            fs = self.f_s_species(temp_c, sp)
            mu_s = self.mu_s_species(temp_c, sp)
            act = self.active_fraction(temp_c, prec_monthly_mm, sp)
            lam_hs = beta_hs0 * w_sp * h_arrs[sp] * act * fs * i_h
            i_s_new = _exp_euler_step(state[f"I_{sp}"], lam_hs, mu_s, dt)
            next_state[f"I_{sp}"] = i_s_new
            s_eff += w_sp * h_arrs[sp] * act * i_s_new

        # 2. Update Cyprinid fish
        lam_sf = self.beta_sf(temp_c) * s_eff
        mu_f_val = self.mu_f(temp_c)
        i_f_new = _exp_euler_step(i_f, lam_sf, mu_f_val, dt)
        next_state["I_fish"] = i_f_new

        # 3. Update Human compartment
        lam_fh = beta_fh * i_f_new
        i_h_new = _exp_euler_step(i_h, lam_fh, np.full_like(i_h, loss_h), dt)
        next_state["I_human"] = i_h_new

        return next_state

    def simulate_daily_trajectory(
        self,
        init_state: dict[str, np.ndarray | float] | None,
        temp_seq: np.ndarray,
        prec_seq: np.ndarray,
        H_dict: dict[str, np.ndarray | float] | None,
        mda_coverage: float = 0.0,
        regions: np.ndarray | list[str] | None = None,
        prec_is_monthly: bool = False,
    ) -> dict[str, np.ndarray]:
        """
        Simulate daily 5-compartment trajectories over ``T_days`` (e.g., 1..180 days)
        across ``N`` Tambons simultaneously.

        Parameters
        ----------
        init_state : dict or None
            Initial proportions for ``I_Bsg, I_Bf, I_Bss, I_fish, I_human``.
            If ``None``, initialized from a modest endemic seed (or day-0 equilibrium).
        temp_seq : ndarray
            Shape ``(T_days,)`` or ``(T_days, N)`` daily mean temperatures (C).
        prec_seq : ndarray
            Shape ``(T_days,)`` or ``(T_days, N)`` daily precipitation (mm/day)
            unless ``prec_is_monthly=True``.
        H_dict : dict
            ``{"H_Bsg": ..., "H_Bf": ..., "H_Bss": ...}`` of shape ``(N,)`` or ``(T_days, N)``.
        mda_coverage : float
            Annual Praziquantel MDA coverage fraction in ``[0, 0.95]``.
        """
        t_arr = np.asarray(temp_seq, dtype=np.float64)
        p_arr = np.asarray(prec_seq, dtype=np.float64)
        if t_arr.ndim == 1:
            t_arr = t_arr[:, np.newaxis]
        if p_arr.ndim == 1:
            p_arr = p_arr[:, np.newaxis]
        if p_arr.shape != t_arr.shape:
            p_arr = np.broadcast_to(p_arr, t_arr.shape).copy()

        # Convert daily rainfall (mm/day) to 30-day rolling monthly equivalent for aestivation
        if not prec_is_monthly:
            p_monthly = np.empty_like(p_arr)
            csum = np.cumsum(np.maximum(p_arr, 0.0), axis=0)
            for d in range(t_arr.shape[0]):
                win = min(d + 1, 30)
                if d < 30:
                    p_monthly[d] = (csum[d] / win) * 30.0
                else:
                    p_monthly[d] = csum[d] - csum[d - 30]
        else:
            p_monthly = np.maximum(p_arr, 0.0)

        t_days, n = t_arr.shape
        raw_fish_mult = self._human_multipliers(n, regions)

        # Support static (N,) or time-varying (T_days, N) H_dict
        h_static: dict[str, np.ndarray] | None = None
        h_dynamic: dict[str, np.ndarray] | None = None
        if H_dict is not None and any(
            np.asarray(H_dict.get(f"H_{sp}", H_dict.get(sp, 0.3))).ndim == 2 for sp in SPECIES_KEYS
        ):
            h_dynamic = {}
            for sp in SPECIES_KEYS:
                raw_h = np.asarray(H_dict.get(f"H_{sp}", H_dict.get(sp, 0.3)), dtype=np.float64)
                h_dynamic[sp] = np.clip(np.broadcast_to(raw_h, (t_days, n)).copy(), 0.0, 1.0)
        else:
            h_static = _as_h_arrays(H_dict, n)

        if init_state is None:
            state = {
                "I_Bsg": np.full(n, 0.02, dtype=np.float64),
                "I_Bf": np.full(n, 0.01, dtype=np.float64),
                "I_Bss": np.full(n, 0.01, dtype=np.float64),
                "I_fish": np.full(n, 0.08, dtype=np.float64),
                "I_human": np.full(n, 0.12, dtype=np.float64),
            }
        else:
            state = {}
            for k in STATE_KEYS:
                val = init_state.get(k, 0.05)
                arr = np.broadcast_to(np.asarray(val, dtype=np.float64), (n,)).copy()
                state[k] = np.clip(np.where(np.isfinite(arr), arr, 0.0), 0.0, 1.0)

        out: dict[str, np.ndarray] = {
            k: np.empty((t_days, n), dtype=np.float64)
            for k in (
                "I_Bsg",
                "I_Bf",
                "I_Bss",
                "I_fish",
                "I_human",
                "KT_Bsg",
                "KT_Bf",
                "KT_Bss",
                "KT_eff",
                "active_Bsg",
                "active_Bf",
                "active_Bss",
            )
        }

        for d in range(t_days):
            h_cur = (
                {sp: h_dynamic[sp][d] for sp in SPECIES_KEYS}
                if h_dynamic is not None
                else h_static  # type: ignore[assignment]
            )
            state = self.step_once(
                state=state,
                temp_c=t_arr[d],
                prec_monthly_mm=p_monthly[d],
                h_arrs=h_cur,
                dt=1.0,
                mda_coverage=mda_coverage,
                raw_fish_mult=raw_fish_mult,
            )
            kt_d = self.compute_kt(t_arr[d], p_monthly[d], h_cur)
            for k in STATE_KEYS:
                out[k][d] = state[k]
            for sp in SPECIES_KEYS:
                out[f"KT_{sp}"][d] = kt_d[f"KT_{sp}"]
                out[f"active_{sp}"][d] = kt_d[f"active_{sp}"]
            out["KT_eff"][d] = kt_d["KT_eff"]

        return out

    # ── Seasonal / Annual Equilibrium Solver ──────────────────────────────────

    def solve_equilibrium(
        self,
        temp_monthly: np.ndarray,
        prec_monthly: np.ndarray,
        H_dict: dict[str, np.ndarray | float] | None,
        mda_coverage: float = 0.0,
        regions: np.ndarray | list[str] | None = None,
        max_years: int = 40,
        tol: float = 1e-6,
    ) -> dict[str, np.ndarray]:
        """
        Solve periodic seasonal equilibrium across ``N`` Tambons simultaneously
        (for 2020–2150 CMIP6 projections and What-If scenario simulations).

        Parameters
        ----------
        temp_monthly : ndarray
            Shape ``(12, N)``, ``(N, 12)``, or ``(N,)`` (broadcast to 12 months).
        prec_monthly : ndarray
            Monthly precipitation (mm/month), same shape convention as ``temp_monthly``.
        H_dict : dict
            ``{"H_Bsg": ..., "H_Bf": ..., "H_Bss": ...}`` of shape ``(N,)``.
        mda_coverage : float
            Annual Praziquantel MDA coverage fraction in ``[0, 0.95]``.
        """
        t_m = np.asarray(temp_monthly, dtype=np.float64)
        p_m = np.asarray(prec_monthly, dtype=np.float64)

        if t_m.ndim == 0:
            t_m = np.full((12, 1), float(t_m), dtype=np.float64)
        elif t_m.ndim == 1:
            t_m = np.tile(t_m[np.newaxis, :], (12, 1))
        elif t_m.shape[0] != 12 and t_m.shape[1] == 12:
            t_m = t_m.T

        if p_m.ndim == 0:
            p_m = np.full(t_m.shape, float(p_m), dtype=np.float64)
        elif p_m.ndim == 1:
            p_m = np.tile(p_m[np.newaxis, :], (12, 1))
        elif p_m.shape[0] != 12 and p_m.shape[1] == 12:
            p_m = p_m.T

        n = t_m.shape[1]
        p_m = np.maximum(np.broadcast_to(p_m, (12, n)), 0.0)
        h_arrs = _as_h_arrays(H_dict, n)
        raw_fish_mult = self._human_multipliers(n, regions)

        # Start from non-trivial endemic seed so supercritical Tambons converge cleanly
        state: dict[str, np.ndarray] = {
            "I_Bsg": np.full(n, 0.03, dtype=np.float64),
            "I_Bf": np.full(n, 0.02, dtype=np.float64),
            "I_Bss": np.full(n, 0.02, dtype=np.float64),
            "I_fish": np.full(n, 0.12, dtype=np.float64),
            "I_human": np.full(n, 0.18, dtype=np.float64),
        }

        annual_accum = {k: np.zeros(n, dtype=np.float64) for k in STATE_KEYS}
        for _yr in range(max_years):
            prev_h = state["I_human"].copy()
            for k in STATE_KEYS:
                annual_accum[k].fill(0.0)

            for m_idx in range(12):
                # Two half-month substeps for high seasonal accuracy
                dt_half = MONTH_DAYS[m_idx] * 0.5
                state = self.step_once(
                    state, t_m[m_idx], p_m[m_idx], h_arrs, dt_half, mda_coverage, raw_fish_mult
                )
                state = self.step_once(
                    state, t_m[m_idx], p_m[m_idx], h_arrs, dt_half, mda_coverage, raw_fish_mult
                )
                for k in STATE_KEYS:
                    annual_accum[k] += state[k] * (MONTH_DAYS[m_idx] / 365.0)

            if float(np.max(np.abs(state["I_human"] - prev_h))) < tol:
                break

        # Compute annual-mean KT components across the 12 months
        kt_accum = {k: np.zeros(n, dtype=np.float64) for k in ("KT_Bsg", "KT_Bf", "KT_Bss", "KT_eff")}
        for m_idx in range(12):
            kt_m = self.compute_kt(t_m[m_idx], p_m[m_idx], h_arrs)
            w = MONTH_DAYS[m_idx] / 365.0
            for k in kt_accum:
                kt_accum[k] += kt_m[k] * w

        # Annual-mean R0 proxy across the 3 snail species
        hum = self.cfg["human"]
        loss_h = (
            float(hum["gamma_h_daily"])
            + float(hum["mu_h_daily"])
            + self._mda_daily_clearance(mda_coverage)
        )
        t_mean = np.mean(t_m, axis=0)
        p_mean = np.mean(p_m, axis=0)
        b_sf_mean = self.beta_sf(t_mean)
        mu_f_mean = self.mu_f(t_mean)
        snail_chain = np.zeros(n, dtype=np.float64)
        for sp in SPECIES_KEYS:
            w_sp = float(self.cfg["species"][sp].get("transmission_weight", 1.0))
            act_m = self.active_fraction(t_mean, p_mean, sp)
            fs_m = self.f_s_species(t_mean, sp)
            mu_m = self.mu_s_species(t_mean, sp)
            snail_chain += (w_sp * h_arrs[sp] * act_m) ** 2 * fs_m / np.maximum(mu_m, 1e-5)
        r0_proxy = (
            (float(hum["beta_hs0_daily_base"]) * snail_chain)
            * (b_sf_mean / np.maximum(mu_f_mean, 1e-5))
            * (float(hum["beta_fh_daily_base"]) * raw_fish_mult / max(loss_h, 1e-6))
        )

        result: dict[str, np.ndarray] = {}
        for k in STATE_KEYS:
            result[k] = np.clip(np.where(np.isfinite(annual_accum[k]), annual_accum[k], 0.0), 0.0, 1.0)
        for k, v in kt_accum.items():
            result[k] = np.where(np.isfinite(v), np.maximum(v, 0.0), 0.0)
        result["snail_pressure"] = np.clip(
            result["I_Bsg"] + result["I_Bf"] + result["I_Bss"], 0.0, 3.0
        )
        result["fish_pressure"] = result["I_fish"]
        result["R0_proxy"] = np.where(np.isfinite(r0_proxy), np.maximum(r0_proxy, 0.0), 0.0)
        return result


# ---------------------------------------------------------------------------
# Module-level convenience functions (requested API)
# ---------------------------------------------------------------------------

_DEFAULT_ODE: CoupledMultiHostODE | None = None


def _get_default_ode() -> CoupledMultiHostODE:
    global _DEFAULT_ODE
    if _DEFAULT_ODE is None:
        _DEFAULT_ODE = CoupledMultiHostODE()
    return _DEFAULT_ODE


def compute_kt_components(
    temp_c: np.ndarray | float,
    prec_monthly_mm: np.ndarray | float,
    H_dict: dict[str, np.ndarray | float] | None = None,
) -> dict[str, np.ndarray]:
    """Compute ``KT_Bsg``, ``KT_Bf``, ``KT_Bss``, ``KT_eff`` using calibrated parameters."""
    return _get_default_ode().compute_kt(temp_c, prec_monthly_mm, H_dict)


def simulate_daily_trajectory(
    init_state: dict[str, np.ndarray | float] | None,
    temp_seq: np.ndarray,
    prec_seq: np.ndarray,
    H_dict: dict[str, np.ndarray | float] | None,
    mda_coverage: float = 0.0,
    regions: np.ndarray | list[str] | None = None,
    prec_is_monthly: bool = False,
) -> dict[str, np.ndarray]:
    """Run the 5-compartment daily mechanistic trajectory for 1..180+ days."""
    return _get_default_ode().simulate_daily_trajectory(
        init_state=init_state,
        temp_seq=temp_seq,
        prec_seq=prec_seq,
        H_dict=H_dict,
        mda_coverage=mda_coverage,
        regions=regions,
        prec_is_monthly=prec_is_monthly,
    )


def solve_equilibrium(
    temp_monthly: np.ndarray,
    prec_monthly: np.ndarray,
    H_dict: dict[str, np.ndarray | float] | None,
    mda_coverage: float = 0.0,
    regions: np.ndarray | list[str] | None = None,
    max_years: int = 40,
    tol: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Solve the 5-compartment periodic seasonal equilibrium for CMIP6 / What-If scenarios."""
    return _get_default_ode().solve_equilibrium(
        temp_monthly=temp_monthly,
        prec_monthly=prec_monthly,
        H_dict=H_dict,
        mda_coverage=mda_coverage,
        regions=regions,
        max_years=max_years,
        tol=tol,
    )
