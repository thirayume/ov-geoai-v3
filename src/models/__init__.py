"""
OV-GeoAI-v3 Component 6: 6-Family Multi-Horizon Leakage-Free AI Benchmark
=========================================================================
Public API for spatiotemporal dataset construction, chronological + spatial
block splitting, 6-family (9-model) multi-horizon benchmarking, Split Conformal
uncertainty quantification, and ensemble inference.
"""
from __future__ import annotations

from src.models.dataset import (
    HORIZONS,
    HOST_RISK_COLS,
    BenchmarkDataset,
    build_benchmark_dataset,
    build_province_graph,
    mechanistic_forecast_horizons,
)
from src.models.benchmark import (
    diebold_mariano_test,
    friedman_nemenyi_ranks,
    load_ensemble_artifacts,
    predict_ensemble_with_uncertainty,
    run_benchmark,
)

__all__ = [
    "HORIZONS",
    "HOST_RISK_COLS",
    "BenchmarkDataset",
    "build_benchmark_dataset",
    "build_province_graph",
    "mechanistic_forecast_horizons",
    "run_benchmark",
    "load_ensemble_artifacts",
    "predict_ensemble_with_uncertainty",
    "diebold_mariano_test",
    "friedman_nemenyi_ranks",
]
