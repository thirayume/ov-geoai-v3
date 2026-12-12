"""
Component 7: Early Warning (1–180d), CMIP6 Projections (2020–2150),
What-If Scenario Simulator, Outbreak Migration & Surveillance SOP Engine.
"""

from src.forecast.early_warning import (
    ALERT_THRESHOLDS,
    HORIZONS,
    classify_alert_level,
    get_early_warning,
    recommend_surveillance_action,
    run_early_warning_pipeline,
)
from src.forecast.scenario_simulator import (
    CMIP6_SCENARIOS,
    CMIP6_YEARS,
    compute_migration_metrics,
    run_cmip6_projections,
    run_what_if_scenario,
    summarize_migration_strategy,
)

__all__ = [
    "ALERT_THRESHOLDS",
    "CMIP6_SCENARIOS",
    "CMIP6_YEARS",
    "HORIZONS",
    "classify_alert_level",
    "compute_migration_metrics",
    "get_early_warning",
    "recommend_surveillance_action",
    "run_cmip6_projections",
    "run_early_warning_pipeline",
    "run_what_if_scenario",
    "summarize_migration_strategy",
]
