"""
Component 5: Multi-Host Biology Core for OV-GeoAI-v3.

Exports laboratory thermal calibration, 3-species *Bithynia* Hybrid SDM
(``Bsg``, ``Bf``, ``Bss``), and the vectorized 5-compartment coupled ODE model.
"""

from src.biology.coupled_ode import (
    CoupledMultiHostODE,
    STATE_KEYS,
    compute_kt_components,
    simulate_daily_trajectory,
    solve_equilibrium,
)
from src.biology.lab_calibration import (
    DEFAULT_LAB_PARAMS,
    calibrate_lab_parameters,
    load_lab_params,
)
from src.biology.snail_sdm import (
    SPECIES_KEYS,
    compute_niche_priors,
    load_snail_sdm,
    predict_dynamic_suitability,
    train_snail_sdm,
)

__all__ = [
    "DEFAULT_LAB_PARAMS",
    "SPECIES_KEYS",
    "STATE_KEYS",
    "CoupledMultiHostODE",
    "calibrate_lab_parameters",
    "compute_kt_components",
    "compute_niche_priors",
    "load_lab_params",
    "load_snail_sdm",
    "predict_dynamic_suitability",
    "simulate_daily_trajectory",
    "solve_equilibrium",
    "train_snail_sdm",
]
