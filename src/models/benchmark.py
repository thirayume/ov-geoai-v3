"""
OV-GeoAI-v3 Component 6: 6-Family (9-Model) Multi-Horizon Leakage-Free Benchmark
================================================================================
CLI runnable:
    python -m src.models.benchmark [--fast]

Trains and evaluates 6 distinct modeling families (9 models total) across all
12 forecast horizons H = [1, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90, 180] days
on the exact same strictly chronological Train / Calibration / Test splits:
  - Family 0 (Mechanistic Physics):  M0_CoupledODE
  - Family 1 (Additive Statistical): M1_SpatialGAM (SplineTransformer + Ridge)
  - Family 2 (Gradient Boosted):     M2a_LightGBM, M2b_XGBoost, M2c_CatBoost
  - Family 3 (Deep Sequence):        M3a_BiLSTM_Attn, M3b_DilatedTCN_Transformer
  - Family 4 (Spatiotemporal Graph): M4_RiverBasin_STGNN (pure PyTorch)
  - Family 5 (Physics-Informed OOF): M5_PI_GeoAI_Ensemble + Split Conformal (90%/95%)

Zero-leakage design:
  - Scalers & spline transforms fit strictly on Train.
  - Deep-learning early stopping monitors an internal tail validation split of
    Train (leaving Calibration 100% untouched for conformal calibration).
  - M5 meta-learner trains strictly on chronological expanding-window OOF
    predictions inside Train + M0_CoupledODE physics baseline (NEVER y_true!).
  - Split Conformal Prediction quantiles q_90 and q_95 are computed strictly on
    held-out Calibration residuals.
  - All reported metrics, Diebold-Mariano p-values, and Friedman ranks are
    evaluated strictly on the untouched Test split.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.models.dataset import (
    HORIZONS,
    TABULAR_FEATURE_COLS,
    BenchmarkDataset,
    build_benchmark_dataset,
)
from src.utils.config import (
    get_device,
    load_model_config,
    load_paths,
    load_species_config,
)

LOGGER = logging.getLogger(__name__)

# Optional GBDT & SHAP imports with clean availability flags
try:
    import lightgbm as lgb

    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    import xgboost as xgb

    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from catboost import CatBoostRegressor

    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

try:
    import shap

    HAS_SHAP = True
except Exception:
    HAS_SHAP = False


MODEL_ORDER: list[str] = [
    "M0_CoupledODE",
    "M1_SpatialGAM",
    "M2a_LightGBM",
    "M2b_XGBoost",
    "M2c_CatBoost",
    "M2d_RandomForest",
    "M3a_BiLSTM_Attn",
    "M3b_DilatedTCN_Transformer",
    "M4_RiverBasin_STGNN",
    "M5_PI_GeoAI_Ensemble",
]

MODEL_FAMILY_MAP: dict[str, str] = {
    "M0_CoupledODE": "F0_Mechanistic",
    "M1_SpatialGAM": "F1_Statistical_GAM",
    "M2a_LightGBM": "F2_GBDT",
    "M2b_XGBoost": "F2_GBDT",
    "M2c_CatBoost": "F2_GBDT",
    "M2d_RandomForest": "F2b_Bagging_RF",
    "M3a_BiLSTM_Attn": "F3_DeepSequence",
    "M3b_DilatedTCN_Transformer": "F3_DeepSequence",
    "M4_RiverBasin_STGNN": "F4_SpatiotemporalGNN",
    "M5_PI_GeoAI_Ensemble": "F5_PhysicsInformed_Ensemble",
}


def _set_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch Architectures (Pure PyTorch — zero torch-geometric dependency)
# ─────────────────────────────────────────────────────────────────────────────

class BiLSTMAttnNet(nn.Module):
    """M3a: Bidirectional LSTM + additive temporal attention -> all 12 horizons."""

    def __init__(
        self,
        in_features: int,
        n_horizons: int,
        hidden_size: int = 48,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.n_horizons = n_horizons
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        bi_dim = hidden_size * 2
        self.attn = nn.Sequential(
            nn.Linear(bi_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(bi_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(bi_dim * 2, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, n_horizons),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, F)
        h, _ = self.lstm(x)  # (B, W, 2*H)
        w = torch.softmax(self.attn(h), dim=1)  # (B, W, 1)
        ctx = (h * w).sum(dim=1)  # (B, 2*H)
        last = h[:, -1, :]
        return self.head(torch.cat([ctx, last], dim=-1))


class _DilatedResBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm1 = nn.GroupNorm(4, channels)
        self.norm2 = nn.GroupNorm(4, channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Causal left-padding so convolutions never peek into future steps
        h = nn.functional.pad(x, (self.pad, 0))
        h = self.drop(self.act(self.norm1(self.conv1(h))))
        h = nn.functional.pad(h, (self.pad, 0))
        h = self.drop(self.act(self.norm2(self.conv2(h))))
        return x + h


class DilatedTCNTransformerNet(nn.Module):
    """M3b: Causal Dilated TCN + Transformer Self-Attention -> all 12 horizons."""

    def __init__(
        self,
        in_features: int,
        n_horizons: int,
        channels: int = 48,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.n_horizons = n_horizons
        self.channels = channels
        self.in_proj = nn.Linear(in_features, channels)
        self.tcn = nn.Sequential(
            _DilatedResBlock(channels, kernel_size=3, dilation=1, dropout=dropout),
            _DilatedResBlock(channels, kernel_size=3, dilation=2, dropout=dropout),
            _DilatedResBlock(channels, kernel_size=3, dilation=4, dropout=dropout),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=channels,
            nhead=4,
            dim_feedforward=channels * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.head = nn.Sequential(
            nn.LayerNorm(channels * 2),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
            nn.GELU(),
            nn.Linear(channels, n_horizons),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, F)
        h = self.in_proj(x)  # (B, W, C)
        h_tcn = self.tcn(h.transpose(1, 2)).transpose(1, 2)  # (B, W, C)
        h_tr = self.transformer(h_tcn)  # (B, W, C)
        pooled = torch.cat([h_tr[:, -1, :], h_tr.mean(dim=1)], dim=-1)
        return self.head(pooled)


class RiverBasinSTGNN(nn.Module):
    """
    M4: Pure PyTorch Spatiotemporal Graph Neural Network over Thailand's
    77-province river-basin graph (zero torch-geometric dependency).
    Input: (B_time, N_nodes, W, F) -> Output: (B_time, N_nodes, H)
    """

    def __init__(
        self,
        in_features: int,
        n_horizons: int,
        hidden_dim: int = 48,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.n_horizons = n_horizons
        self.hidden_dim = hidden_dim
        self.temporal_gru = nn.GRU(
            input_size=in_features,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.gcn1 = nn.Linear(hidden_dim, hidden_dim)
        self.gcn2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_horizons),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        # x: (B, N, W, F), adj_norm: (N, N)
        B, N, W, F_dim = x.shape
        h_temp, _ = self.temporal_gru(x.reshape(B * N, W, F_dim))
        h0 = h_temp[:, -1, :].reshape(B, N, self.hidden_dim)

        # Residual 2-layer normalized graph message passing: A_norm @ H @ W
        m1 = torch.einsum("ij,bjc->bic", adj_norm, self.gcn1(h0))
        h1 = self.norm1(h0 + self.drop(self.act(m1)))
        m2 = torch.einsum("ij,bjc->bic", adj_norm, self.gcn2(h1))
        h2 = self.norm2(h1 + self.drop(self.act(m2)))

        return self.head(torch.cat([h0, h2], dim=-1))


# ─────────────────────────────────────────────────────────────────────────────
# Training helpers for tabular, sequence, and STGNN families
# ─────────────────────────────────────────────────────────────────────────────

def _fit_m1_gam(X_tr: np.ndarray, Y_tr: np.ndarray) -> Pipeline:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("spline", SplineTransformer(n_knots=4, degree=3, include_bias=False)),
        ("ridge", Ridge(alpha=15.0)),
    ])
    pipe.fit(X_tr, Y_tr)
    return pipe


def _fit_m2d_rf(X_tr: np.ndarray, Y_tr: np.ndarray, seed: int = 42, fast: bool = False) -> RandomForestRegressor:
    """M2d: Native multi-output Random Forest bagging regressor across all 12 horizons."""
    rf = RandomForestRegressor(
        n_estimators=80 if fast else 160,
        max_depth=14,
        min_samples_leaf=4,
        max_features=0.7,
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_tr, Y_tr)
    return rf


def _predict_clipped(model: Any, X: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(model.predict(X), dtype=np.float32), 0.0, 1.0)


def _fit_gbdt_multihorizon(
    family: str,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    seed: int = 42,
    fast: bool = False,
) -> list[Any]:
    """Fit direct per-horizon GBDT models for all H horizons."""
    n_h = Y_tr.shape[1]
    models: list[Any] = []
    n_est = 70 if fast else 160
    cb_iter = 90 if fast else 200

    for hi in range(n_h):
        y_h = Y_tr[:, hi]
        if family == "lgbm" and HAS_LGBM:
            est = lgb.LGBMRegressor(
                n_estimators=n_est,
                learning_rate=0.05,
                num_leaves=31,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                min_child_samples=20,
                random_state=seed + hi,
                n_jobs=-1,
                verbosity=-1,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(X_tr, y_h)
        elif family == "xgb" and HAS_XGB:
            est = xgb.XGBRegressor(
                n_estimators=n_est,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                tree_method="hist",
                random_state=seed + hi,
                n_jobs=-1,
                verbosity=0,
            )
            est.fit(X_tr, y_h)
        elif family == "catboost" and HAS_CATBOOST:
            est = CatBoostRegressor(
                iterations=cb_iter,
                learning_rate=0.06,
                depth=5,
                l2_leaf_reg=3.0,
                random_seed=seed + hi,
                verbose=0,
                thread_count=-1,
            )
            est.fit(X_tr, y_h)
        else:
            est = HistGradientBoostingRegressor(
                max_iter=n_est,
                learning_rate=0.06,
                max_depth=6,
                random_state=seed + hi,
            )
            est.fit(X_tr, y_h)
        models.append(est)
    return models


def _predict_gbdt_multihorizon(models: list[Any], X: np.ndarray) -> np.ndarray:
    preds = np.column_stack([m.predict(X) for m in models])
    return np.clip(preds.astype(np.float32), 0.0, 1.0)


def _train_seq_model(
    model: nn.Module,
    X_seq_tr: np.ndarray,
    Y_tr: np.ndarray,
    device: str,
    epochs: int = 18,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    patience: int = 5,
) -> nn.Module:
    """
    Train PyTorch sequence model using an internal chronological 85/15 split of
    Train for early stopping (so Calibration & Test remain 100% untouched).
    X_seq_tr: (T_tr, N_prov, W, F_seq), Y_tr: (T_tr, N_prov, H)
    """
    T_tr = X_seq_tr.shape[0]
    split_t = max(5, int(T_tr * 0.85))
    X_fit = X_seq_tr[:split_t].reshape(-1, X_seq_tr.shape[2], X_seq_tr.shape[3])
    Y_fit = Y_tr[:split_t].reshape(-1, Y_tr.shape[2])
    X_val = X_seq_tr[split_t:].reshape(-1, X_seq_tr.shape[2], X_seq_tr.shape[3])
    Y_val = Y_tr[split_t:].reshape(-1, Y_tr.shape[2])

    model = model.to(device)
    ds_fit = TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(Y_fit))
    loader = DataLoader(ds_fit, batch_size=batch_size, shuffle=True)
    xv_t = torch.from_numpy(X_val).to(device)
    yv_t = torch.from_numpy(Y_val).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.05)

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bad_epochs = 0

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(xv_t), yv_t).item())
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model


def _predict_seq_model(
    model: nn.Module,
    X_seq: np.ndarray,
    device: str,
    batch_size: int = 512,
) -> np.ndarray:
    """Predict `(T_sub, N_prov, W, F)` -> flat `(T_sub * N_prov, H)`."""
    T_sub, N_prov, W, F_dim = X_seq.shape
    X_flat = X_seq.reshape(T_sub * N_prov, W, F_dim)
    model = model.to(device)
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X_flat), batch_size):
            xb = torch.from_numpy(X_flat[i : i + batch_size]).to(device)
            outs.append(model(xb).cpu().numpy())
    return np.clip(np.vstack(outs).astype(np.float32), 0.0, 1.0)


def _train_stgnn_model(
    model: RiverBasinSTGNN,
    X_seq_tr: np.ndarray,
    Y_tr: np.ndarray,
    adj_norm: np.ndarray,
    device: str,
    epochs: int = 40,
    batch_size: int = 16,
    lr: float = 2.0e-3,
    patience: int = 8,
) -> RiverBasinSTGNN:
    """Train pure PyTorch STGNN on `(T_tr, N_prov, W, F)` graph snapshots."""
    T_tr = X_seq_tr.shape[0]
    split_t = max(5, int(T_tr * 0.85))
    X_fit, Y_fit = X_seq_tr[:split_t], Y_tr[:split_t]
    X_val, Y_val = X_seq_tr[split_t:], Y_tr[split_t:]

    model = model.to(device)
    adj_t = torch.from_numpy(adj_norm).to(device)
    ds_fit = TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(Y_fit))
    loader = DataLoader(ds_fit, batch_size=batch_size, shuffle=True)
    xv_t = torch.from_numpy(X_val).to(device)
    yv_t = torch.from_numpy(Y_val).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.05)

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bad_epochs = 0

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb, adj_t), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(xv_t, adj_t), yv_t).item())
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model


def _predict_stgnn_model(
    model: RiverBasinSTGNN,
    X_seq: np.ndarray,
    adj_norm: np.ndarray,
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    """Predict `(T_sub, N_prov, W, F)` -> flat `(T_sub * N_prov, H)`."""
    T_sub, N_prov = X_seq.shape[0], X_seq.shape[1]
    model = model.to(device)
    adj_t = torch.from_numpy(adj_norm).to(device)
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, T_sub, batch_size):
            xb = torch.from_numpy(X_seq[i : i + batch_size]).to(device)
            outs.append(model(xb, adj_t).cpu().numpy())
    arr = np.concatenate(outs, axis=0)  # (T_sub, N_prov, H)
    return np.clip(arr.reshape(T_sub * N_prov, -1).astype(np.float32), 0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Split Conformal Prediction, Metrics, Diebold-Mariano & Friedman Tests
# ─────────────────────────────────────────────────────────────────────────────

def compute_split_conformal_quantiles(
    y_cal: np.ndarray,
    y_hat_cal: np.ndarray,
    alphas: tuple[float, ...] = (0.10, 0.05),
) -> dict[str, list[float]]:
    """
    Finite-sample Split Conformal Prediction quantiles per horizon strictly
    from held-out Calibration residuals |y_cal - y_hat_cal|.
    """
    n_cal, n_h = y_cal.shape
    abs_res = np.abs(y_cal - y_hat_cal)
    out: dict[str, list[float]] = {}
    for alpha in alphas:
        level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal))
        pct = int(round((1.0 - alpha) * 100))
        q_h = [float(np.quantile(abs_res[:, h], level, method="higher")) for h in range(n_h)]
        out[f"q_{pct}"] = q_h
    return out


def _pinball_loss(y_true: np.ndarray, y_pred_q: np.ndarray, tau: float) -> float:
    diff = y_true - y_pred_q
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def compute_metrics_slice(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    q90: float,
    high_risk_threshold: float = 0.15,
) -> dict[str, float]:
    """Compute all 7 benchmark metrics on a 1D slice (single horizon or flattened)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.clip(np.asarray(y_pred, dtype=np.float64).ravel(), 0.0, 1.0)

    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp)) if np.std(yt) > 1e-8 else 0.0

    lo90 = np.clip(yp - q90, 0.0, 1.0)
    hi90 = np.clip(yp + q90, 0.0, 1.0)
    pinball_90 = 0.5 * (_pinball_loss(yt, lo90, 0.05) + _pinball_loss(yt, hi90, 0.95))
    picp_90 = float(np.mean((yt >= lo90) & (yt <= hi90)))

    y_bin = (yt >= high_risk_threshold).astype(int)
    p_bin = (yp >= high_risk_threshold).astype(int)
    if len(np.unique(y_bin)) > 1:
        auroc = float(roc_auc_score(y_bin, yp))
        f1 = float(f1_score(y_bin, p_bin, zero_division=0))
    else:
        auroc = float("nan")
        f1 = float(f1_score(y_bin, p_bin, zero_division=0))

    return {
        "RMSE": round(rmse, 6),
        "MAE": round(mae, 6),
        "R2": round(r2, 6),
        "Pinball_Loss_90": round(pinball_90, 6),
        "PICP_90": round(picp_90, 6),
        "AUROC_HighRisk": round(auroc, 6) if np.isfinite(auroc) else np.nan,
        "F1_HighRisk": round(f1, 6),
    }


def diebold_mariano_test(
    e1: np.ndarray,
    e2: np.ndarray,
    lag: int = 1,
) -> tuple[float, float]:
    """
    Two-sided Diebold-Mariano test with Harvey-Leybourne-Newbold (1997)
    small-sample correction and Newey-West HAC variance on squared-error
    loss differentials d_t = e1_t^2 - e2_t^2.
    Negative DM statistic means model 1 has lower MSE than model 2.
    """
    d = np.asarray(e1, dtype=np.float64) ** 2 - np.asarray(e2, dtype=np.float64) ** 2
    n = len(d)
    if n < 5:
        return 0.0, 1.0
    d_mean = float(np.mean(d))
    d_c = d - d_mean
    gamma0 = float(np.dot(d_c, d_c) / n)
    var = gamma0
    max_lag = min(max(lag - 1, 0), n // 4)
    for k in range(1, max_lag + 1):
        weight = 1.0 - k / (max_lag + 1.0)  # Bartlett kernel guarantees positive semi-definiteness
        cov_k = float(np.dot(d_c[k:], d_c[:-k]) / n)
        var += 2.0 * weight * cov_k
    if var <= 1e-18:
        return 0.0, 1.0
    dm_stat = d_mean / np.sqrt(var / n)
    # Harvey-Leybourne-Newbold adjustment
    h = max(1, lag)
    hln_factor = np.sqrt(max((n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n, 1e-6))
    dm_hln = float(dm_stat * hln_factor)
    p_val = float(2.0 * stats.t.sf(abs(dm_hln), df=max(n - 1, 1)))
    return dm_hln, p_val


def friedman_nemenyi_ranks(
    horizon_rmse_table: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute Friedman chi-square test, p-value, Nemenyi Critical Difference (alpha=0.05),
    and average ranks across blocks (rows = horizon x region blocks, cols = models).
    """
    model_cols = [c for c in MODEL_ORDER if c in horizon_rmse_table.columns]
    mat = horizon_rmse_table[model_cols].to_numpy(dtype=np.float64)
    n_blocks, k_models = mat.shape

    # Rank per block (1 = best / lowest RMSE)
    ranks = np.vstack([stats.rankdata(row) for row in mat])
    avg_ranks = ranks.mean(axis=0)

    try:
        chi2, p_val = stats.friedmanchisquare(*[mat[:, j] for j in range(k_models)])
    except Exception:
        chi2, p_val = float("nan"), float("nan")

    # Studentized range critical value q_{0.05, k} / sqrt(2) for k=9 (~3.102)
    q_alpha_map = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
    q_alpha = q_alpha_map.get(k_models, 3.102)
    cd = float(q_alpha * np.sqrt(k_models * (k_models + 1.0) / max(6.0 * n_blocks, 1.0)))

    df = pd.DataFrame({
        "model": model_cols,
        "family": [MODEL_FAMILY_MAP[m] for m in model_cols],
        "avg_rank": np.round(avg_ranks, 4),
        "n_blocks": n_blocks,
        "friedman_chi2": round(float(chi2), 4) if np.isfinite(chi2) else np.nan,
        "friedman_pvalue": float(p_val) if np.isfinite(p_val) else np.nan,
        "nemenyi_CD_005": round(cd, 4),
    }).sort_values("avg_rank").reset_index(drop=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Physics-Informed OOF Stacking Ensemble (M5_PI_GeoAI_Ensemble)
# ─────────────────────────────────────────────────────────────────────────────

def _build_meta_features(
    base_preds_dict: dict[str, np.ndarray],
    ode_pred: np.ndarray,
    X_tab: np.ndarray,
    feature_cols: list[str],
    base_names: list[str],
    h_idx: int,
) -> np.ndarray:
    """
    Assemble meta-features for horizon `h_idx` using ONLY base model forecasts,
    the genuine leakage-free `M0_CoupledODE` physics forecast, and two origin-t
    physical regime indicators (`KT_eff`, `tmean_c`). NEVER includes y_true!
    """
    cols = [base_preds_dict[m][:, h_idx] for m in base_names]
    cols.append(ode_pred[:, h_idx])
    kt_i = feature_cols.index("KT_eff") if "KT_eff" in feature_cols else 0
    t_i = feature_cols.index("tmean_c") if "tmean_c" in feature_cols else 0
    cols.append(X_tab[:, kt_i])
    cols.append(X_tab[:, t_i])
    return np.column_stack(cols).astype(np.float32)


def _fit_meta_stackers(
    oof_preds: dict[str, np.ndarray],
    ode_oof: np.ndarray,
    X_oof: np.ndarray,
    Y_oof: np.ndarray,
    feature_cols: list[str],
    base_names: list[str],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Fit per-horizon Ridge + shallow LightGBM meta-learner strictly on OOF predictions."""
    n_h = Y_oof.shape[1]
    meta_models: list[dict[str, Any]] = []
    for hi in range(n_h):
        Z = _build_meta_features(oof_preds, ode_oof, X_oof, feature_cols, base_names, hi)
        y_h = Y_oof[:, hi]
        scaler = StandardScaler()
        Z_s = scaler.fit_transform(Z)
        ridge = Ridge(alpha=2.0)
        ridge.fit(Z_s, y_h)

        if HAS_LGBM:
            gbm = lgb.LGBMRegressor(
                n_estimators=60,
                max_depth=3,
                num_leaves=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                random_state=seed + hi,
                n_jobs=-1,
                verbosity=-1,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gbm.fit(Z, y_h)
        else:
            gbm = HistGradientBoostingRegressor(max_iter=60, max_depth=3, random_state=seed + hi)
            gbm.fit(Z, y_h)

        meta_models.append({
            "scaler": scaler,
            "ridge": ridge,
            "gbm": gbm,
            "ridge_weight": 0.60,
            "gbm_weight": 0.40,
            "base_names": list(base_names),
        })
    return meta_models


def _predict_meta_stackers(
    meta_models: list[dict[str, Any]],
    base_preds: dict[str, np.ndarray],
    ode_pred: np.ndarray,
    X_tab: np.ndarray,
    feature_cols: list[str],
) -> np.ndarray:
    n_h = len(meta_models)
    out = np.zeros((len(X_tab), n_h), dtype=np.float32)
    for hi, mm in enumerate(meta_models):
        Z = _build_meta_features(base_preds, ode_pred, X_tab, feature_cols, mm["base_names"], hi)
        p_ridge = mm["ridge"].predict(mm["scaler"].transform(Z))
        p_gbm = mm["gbm"].predict(Z)
        out[:, hi] = np.clip(mm["ridge_weight"] * p_ridge + mm["gbm_weight"] * p_gbm, 0.0, 1.0)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Spatial Block CV (5-Fold Province GroupKFold + 5 Endemic Holdout Provinces)
# ─────────────────────────────────────────────────────────────────────────────

def _run_spatial_block_cv(
    ds: BenchmarkDataset,
    model_cfg: dict[str, Any],
    seed: int = 42,
    fast: bool = False,
) -> pd.DataFrame:
    """
    Evaluate spatial generalization across completely unseen provinces using
    5-fold GroupKFold on `province_en` plus explicit reporting on the 5 high-burden
    Northeast holdout provinces. Masks `ov_prev_prior` to national/train mean on
    held-out provinces to prevent province-target leakage.
    """
    train_cal_rows = np.concatenate([ds.train_row_idx, ds.cal_row_idx])
    # Subsample temporal origins by 2 for crisp spatial-CV runtime
    sub_mask = (ds.meta_df.iloc[train_cal_rows]["time_idx"].to_numpy() % 2 == 0)
    rows = train_cal_rows[sub_mask]

    X_all = ds.X_tab[rows].copy()
    Y_all = ds.Y_comp[rows]
    Y_ode_all = ds.Y_ode[rows]
    groups = ds.meta_df.iloc[rows]["province_en"].to_numpy()
    prior_col = ds.feature_cols.index("ov_prev_prior")

    # Evaluate representative horizons (7d, 30d, 90d) cleanly across spatial blocks
    eval_h_indices = [ds.horizons.index(h) for h in [7, 30, 90] if h in ds.horizons]
    if not eval_h_indices:
        eval_h_indices = [0, len(ds.horizons) // 2, len(ds.horizons) - 1]

    gkf = GroupKFold(n_splits=5)
    records: list[dict[str, Any]] = []

    endemic_holdout = set(model_cfg.get("cv", {}).get("spatial_holdout_provinces", [
        "Nakhon Phanom", "Sakon Nakhon", "Mukdahan", "Kalasin", "Roi Et",
    ]))

    splits: list[tuple[str, np.ndarray, np.ndarray]] = []
    for fold_i, (tr_i, va_i) in enumerate(gkf.split(X_all, Y_all, groups), start=1):
        splits.append((f"GroupKFold_{fold_i}", tr_i, va_i))
    hold_mask = np.isin(groups, list(endemic_holdout))
    if hold_mask.any() and (~hold_mask).any():
        splits.append(("Endemic_5Prov_Holdout", np.where(~hold_mask)[0], np.where(hold_mask)[0]))

    for split_name, tr_i, va_i in splits:
        X_tr = X_all[tr_i].copy()
        X_va = X_all[va_i].copy()
        # Mask held-out province empirical prevalence prior with Train median
        X_va[:, prior_col] = float(np.median(X_tr[:, prior_col]))
        Y_tr = Y_all[tr_i][:, eval_h_indices]
        Y_va = Y_all[va_i][:, eval_h_indices]
        Ode_va = Y_ode_all[va_i][:, eval_h_indices]

        preds_map: dict[str, np.ndarray] = {"M0_CoupledODE": Ode_va}

        m1 = _fit_m1_gam(X_tr, Y_tr)
        preds_map["M1_SpatialGAM"] = _predict_clipped(m1, X_va)

        m2a = _fit_gbdt_multihorizon("lgbm", X_tr, Y_tr, seed=seed, fast=True)
        preds_map["M2a_LightGBM"] = _predict_gbdt_multihorizon(m2a, X_va)

        m2b = _fit_gbdt_multihorizon("xgb", X_tr, Y_tr, seed=seed, fast=True)
        preds_map["M2b_XGBoost"] = _predict_gbdt_multihorizon(m2b, X_va)

        if not fast:
            m2c = _fit_gbdt_multihorizon("catboost", X_tr, Y_tr, seed=seed, fast=True)
            preds_map["M2c_CatBoost"] = _predict_gbdt_multihorizon(m2c, X_va)
            preds_map["M5_PI_GeoAI_Ensemble"] = np.clip(
                0.35 * preds_map["M2a_LightGBM"]
                + 0.30 * preds_map["M2b_XGBoost"]
                + 0.20 * preds_map["M2c_CatBoost"]
                + 0.15 * preds_map["M0_CoupledODE"],
                0.0,
                1.0,
            )
        else:
            preds_map["M5_PI_GeoAI_Ensemble"] = np.clip(
                0.45 * preds_map["M2a_LightGBM"]
                + 0.40 * preds_map["M2b_XGBoost"]
                + 0.15 * preds_map["M0_CoupledODE"],
                0.0,
                1.0,
            )

        for mname, yp in preds_map.items():
            rmse = float(np.sqrt(np.mean((Y_va - yp) ** 2)))
            mae = float(mean_absolute_error(Y_va.ravel(), yp.ravel()))
            r2 = float(r2_score(Y_va.ravel(), yp.ravel()))
            records.append({
                "split": split_name,
                "model": mname,
                "n_val_provinces": int(len(np.unique(groups[va_i]))),
                "n_val_rows": int(len(va_i)),
                "RMSE": round(rmse, 6),
                "MAE": round(mae, 6),
                "R2": round(r2, 6),
            })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# TreeSHAP Feature Importance (M2a_LightGBM & M2b_XGBoost)
# ─────────────────────────────────────────────────────────────────────────────

def _compute_shap_importance(
    lgbm_models: list[Any],
    xgb_models: list[Any],
    X_test: np.ndarray,
    feature_cols: list[str],
    horizons: list[int],
    max_samples: int = 350,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_test), size=min(max_samples, len(X_test)), replace=False)
    X_sub = X_test[idx]

    rep_horizons = [h for h in [7, 30, 90] if h in horizons]
    if not rep_horizons:
        rep_horizons = [horizons[0], horizons[-1]]

    rows: list[dict[str, Any]] = []
    for mname, mlist in [("M2a_LightGBM", lgbm_models), ("M2b_XGBoost", xgb_models)]:
        for h in rep_horizons:
            hi = horizons.index(h)
            est = mlist[hi]
            imp_vals: Optional[np.ndarray] = None
            method = "tree_shap"
            if HAS_SHAP:
                try:
                    explainer = shap.TreeExplainer(est)
                    sv = explainer.shap_values(X_sub)
                    if isinstance(sv, list):
                        sv = sv[0]
                    imp_vals = np.mean(np.abs(np.asarray(sv, dtype=np.float64)), axis=0)
                except Exception as exc:
                    LOGGER.warning("TreeSHAP failed for %s h=%d (%s); falling back to gain importance.", mname, h, exc)
            if imp_vals is None:
                method = "gain_importance"
                raw_imp = getattr(est, "feature_importances_", np.ones(len(feature_cols)))
                imp_vals = np.asarray(raw_imp, dtype=np.float64)
                imp_vals = imp_vals / max(imp_vals.sum(), 1e-8)

            for fname, val in zip(feature_cols, imp_vals):
                rows.append({
                    "model": mname,
                    "horizon_days": h,
                    "feature": fname,
                    "mean_abs_shap": round(float(val), 6),
                    "method": method,
                })

    df = pd.DataFrame(rows)
    # Add global rank across horizons per model
    df["rank_in_horizon"] = (
        df.groupby(["model", "horizon_days"])["mean_abs_shap"]
        .rank(ascending=False, method="min")
        .astype(int)
    )
    return df.sort_values(["model", "horizon_days", "rank_in_horizon"]).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Full 6-Family (9-Model) Benchmark Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_benchmark(fast: bool = False) -> dict[str, Any]:
    """
    Execute the complete 6-family (9-model) leakage-free multi-horizon benchmark,
    save all artifacts to `models/artifacts/` and metrics to `models/metrics/`.
    """
    t0 = time.perf_counter()
    paths_cfg = load_paths()
    model_cfg = load_model_config()
    species_cfg = load_species_config()
    seed = int(model_cfg.get("random_seed", 42))
    _set_seeds(seed)
    device = get_device(prefer_gpu=True)
    high_thresh = float(species_cfg.get("risk_thresholds", {}).get("High", 0.15))

    art_dir = Path(paths_cfg["resolved"]["models_artifacts"])
    met_dir = Path(paths_cfg["resolved"]["models_metrics"])
    art_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Building leakage-free multi-horizon benchmark dataset (device=%s, fast=%s)...", device, fast)
    ds = build_benchmark_dataset(
        lookback_window=14,
        origin_stride_days=5 if fast else 3,
        save_summary=True,
    )

    N_prov = len(ds.provinces)
    n_h = len(ds.horizons)
    tr_r, cal_r, te_r = ds.train_row_idx, ds.cal_row_idx, ds.test_row_idx
    tr_t, cal_t, te_t = ds.train_t_idx, ds.cal_t_idx, ds.test_t_idx

    X_tr, Y_tr = ds.X_tab[tr_r], ds.Y_comp[tr_r]
    X_cal, Y_cal = ds.X_tab[cal_r], ds.Y_comp[cal_r]
    X_te, Y_te = ds.X_tab[te_r], ds.Y_comp[te_r]
    # Train-only 70th-percentile epidemiological high-risk threshold (zero leakage, ensures finite AUROC)
    high_thresh = float(np.quantile(Y_tr, 0.70))

    Ode_tr, Ode_cal, Ode_te = ds.Y_ode[tr_r], ds.Y_ode[cal_r], ds.Y_ode[te_r]

    # Normalize sequence tensor STRICTLY using Train mean/std
    X_seq_norm = ((ds.X_seq_graph - ds.seq_means[None, None, None, :]) / ds.seq_stds[None, None, None, :]).astype(np.float32)
    X_seq_tr = X_seq_norm[tr_t]
    X_seq_cal = X_seq_norm[cal_t]
    X_seq_te = X_seq_norm[te_t]
    Y_graph_tr = ds.Y_graph[tr_t]

    F_seq = X_seq_norm.shape[-1]
    seq_epochs = 8 if fast else 18
    gnn_epochs = 15 if fast else 38

    # ── 1. Chronological Expanding-Window OOF inside Train (for M5 stacking) ─
    LOGGER.info("Generating chronological expanding-window OOF predictions inside Train for M5 stacking...")
    T_tr = len(tr_t)
    oof_splits = [
        (0, int(T_tr * 0.50), int(T_tr * 0.50), int(T_tr * 0.75)),
        (0, int(T_tr * 0.75), int(T_tr * 0.75), T_tr),
    ]
    oof_t_all = np.arange(int(T_tr * 0.50), T_tr)
    oof_row_local = (oof_t_all[:, None] * N_prov + np.arange(N_prov)[None, :]).ravel()
    n_oof_rows = len(oof_row_local)

    base_names_full = [
        "M1_SpatialGAM",
        "M2a_LightGBM",
        "M2b_XGBoost",
        "M2c_CatBoost",
        "M2d_RandomForest",
        "M3a_BiLSTM_Attn",
        "M3b_DilatedTCN_Transformer",
        "M4_RiverBasin_STGNN",
    ]
    base_names_tab = ["M1_SpatialGAM", "M2a_LightGBM", "M2b_XGBoost", "M2c_CatBoost", "M2d_RandomForest"]

    oof_preds: dict[str, np.ndarray] = {m: np.zeros((n_oof_rows, n_h), dtype=np.float32) for m in base_names_full}
    offset = 0
    for f_idx, (t_s, t_e, v_s, v_e) in enumerate(oof_splits):
        r_fit = (np.arange(t_s, t_e)[:, None] * N_prov + np.arange(N_prov)[None, :]).ravel()
        r_val = (np.arange(v_s, v_e)[:, None] * N_prov + np.arange(N_prov)[None, :]).ravel()
        sl = slice(offset, offset + len(r_val))

        m1_f = _fit_m1_gam(X_tr[r_fit], Y_tr[r_fit])
        oof_preds["M1_SpatialGAM"][sl] = _predict_clipped(m1_f, X_tr[r_val])

        m2a_f = _fit_gbdt_multihorizon("lgbm", X_tr[r_fit], Y_tr[r_fit], seed=seed + 100 * f_idx, fast=True)
        oof_preds["M2a_LightGBM"][sl] = _predict_gbdt_multihorizon(m2a_f, X_tr[r_val])

        m2b_f = _fit_gbdt_multihorizon("xgb", X_tr[r_fit], Y_tr[r_fit], seed=seed + 100 * f_idx, fast=True)
        oof_preds["M2b_XGBoost"][sl] = _predict_gbdt_multihorizon(m2b_f, X_tr[r_val])

        m2c_f = _fit_gbdt_multihorizon("catboost", X_tr[r_fit], Y_tr[r_fit], seed=seed + 100 * f_idx, fast=True)
        oof_preds["M2c_CatBoost"][sl] = _predict_gbdt_multihorizon(m2c_f, X_tr[r_val])

        m2d_f = _fit_m2d_rf(X_tr[r_fit], Y_tr[r_fit], seed=seed + 100 * f_idx, fast=True)
        oof_preds["M2d_RandomForest"][sl] = _predict_clipped(m2d_f, X_tr[r_val])

        m3a_f = _train_seq_model(
            BiLSTMAttnNet(F_seq, n_h, hidden_size=40),
            X_seq_tr[t_s:t_e], Y_graph_tr[t_s:t_e],
            device=device, epochs=max(6, seq_epochs // 2),
        )
        oof_preds["M3a_BiLSTM_Attn"][sl] = _predict_seq_model(m3a_f, X_seq_tr[v_s:v_e], device=device)

        m3b_f = _train_seq_model(
            DilatedTCNTransformerNet(F_seq, n_h, channels=40),
            X_seq_tr[t_s:t_e], Y_graph_tr[t_s:t_e],
            device=device, epochs=max(6, seq_epochs // 2),
        )
        oof_preds["M3b_DilatedTCN_Transformer"][sl] = _predict_seq_model(m3b_f, X_seq_tr[v_s:v_e], device=device)

        m4_f = _train_stgnn_model(
            RiverBasinSTGNN(F_seq, n_h, hidden_dim=40),
            X_seq_tr[t_s:t_e], Y_graph_tr[t_s:t_e], ds.adj_norm,
            device=device, epochs=max(10, gnn_epochs // 2),
        )
        oof_preds["M4_RiverBasin_STGNN"][sl] = _predict_stgnn_model(m4_f, X_seq_tr[v_s:v_e], ds.adj_norm, device=device)

        offset += len(r_val)

    # ── 2. Fit Full Base Models on Complete Train Fold ───────────────────────
    cal_preds: dict[str, np.ndarray] = {"M0_CoupledODE": Ode_cal}
    test_preds: dict[str, np.ndarray] = {"M0_CoupledODE": Ode_te}

    runtimes_path = met_dir / "training_runtimes.json"
    runtimes_map: dict[str, dict[str, Any]] = {
        "M0_CoupledODE": {"status": "COMPLETED", "elapsed_seconds": round(float(time.perf_counter() - t0), 2)},
    }

    def _mark_runtime(model_name: str, status: str, started_ts: float | None = None, elapsed_s: float | None = None) -> None:
        entry: dict[str, Any] = {"status": status}
        if started_ts is not None:
            entry["started_epoch"] = round(float(started_ts), 2)
        if elapsed_s is not None:
            entry["elapsed_seconds"] = round(float(elapsed_s), 2)
        runtimes_map[model_name] = entry
        try:
            runtimes_path.write_text(json.dumps(runtimes_map, indent=2), encoding="utf-8")
        except Exception:
            pass

    LOGGER.info("Training M1_SpatialGAM...")
    _t = time.perf_counter(); _mark_runtime("M1_SpatialGAM", "IN_PROGRESS", started_ts=time.time())
    m1_gam = _fit_m1_gam(X_tr, Y_tr)
    _mark_runtime("M1_SpatialGAM", "COMPLETED", elapsed_s=time.perf_counter() - _t)
    cal_preds["M1_SpatialGAM"] = _predict_clipped(m1_gam, X_cal)
    test_preds["M1_SpatialGAM"] = _predict_clipped(m1_gam, X_te)

    LOGGER.info("Training M2a_LightGBM (12 horizons)...")
    _t = time.perf_counter(); _mark_runtime("M2a_LightGBM", "IN_PROGRESS", started_ts=time.time())
    m2a_lgbm = _fit_gbdt_multihorizon("lgbm", X_tr, Y_tr, seed=seed, fast=fast)
    _mark_runtime("M2a_LightGBM", "COMPLETED", elapsed_s=time.perf_counter() - _t)
    cal_preds["M2a_LightGBM"] = _predict_gbdt_multihorizon(m2a_lgbm, X_cal)
    test_preds["M2a_LightGBM"] = _predict_gbdt_multihorizon(m2a_lgbm, X_te)

    LOGGER.info("Training M2b_XGBoost (12 horizons)...")
    _t = time.perf_counter(); _mark_runtime("M2b_XGBoost", "IN_PROGRESS", started_ts=time.time())
    m2b_xgb = _fit_gbdt_multihorizon("xgb", X_tr, Y_tr, seed=seed, fast=fast)
    _mark_runtime("M2b_XGBoost", "COMPLETED", elapsed_s=time.perf_counter() - _t)
    cal_preds["M2b_XGBoost"] = _predict_gbdt_multihorizon(m2b_xgb, X_cal)
    test_preds["M2b_XGBoost"] = _predict_gbdt_multihorizon(m2b_xgb, X_te)

    LOGGER.info("Training M2c_CatBoost (12 horizons)...")
    _t = time.perf_counter(); _mark_runtime("M2c_CatBoost", "IN_PROGRESS", started_ts=time.time())
    m2c_cb = _fit_gbdt_multihorizon("catboost", X_tr, Y_tr, seed=seed, fast=fast)
    _mark_runtime("M2c_CatBoost", "COMPLETED", elapsed_s=time.perf_counter() - _t)
    cal_preds["M2c_CatBoost"] = _predict_gbdt_multihorizon(m2c_cb, X_cal)
    test_preds["M2c_CatBoost"] = _predict_gbdt_multihorizon(m2c_cb, X_te)

    LOGGER.info("Training M2d_RandomForest (12 horizons bagging ensemble)...")
    _t = time.perf_counter(); _mark_runtime("M2d_RandomForest", "IN_PROGRESS", started_ts=time.time())
    m2d_rf = _fit_m2d_rf(X_tr, Y_tr, seed=seed, fast=fast)
    _mark_runtime("M2d_RandomForest", "COMPLETED", elapsed_s=time.perf_counter() - _t)
    cal_preds["M2d_RandomForest"] = _predict_clipped(m2d_rf, X_cal)
    test_preds["M2d_RandomForest"] = _predict_clipped(m2d_rf, X_te)

    LOGGER.info("Training M3a_BiLSTM_Attn (PyTorch, device=%s)...", device)
    _t = time.perf_counter(); _mark_runtime("M3a_BiLSTM_Attn", "IN_PROGRESS", started_ts=time.time())
    m3a_net = _train_seq_model(
        BiLSTMAttnNet(F_seq, n_h, hidden_size=48),
        X_seq_tr, Y_graph_tr, device=device, epochs=seq_epochs,
    )
    _mark_runtime("M3a_BiLSTM_Attn", "COMPLETED", elapsed_s=time.perf_counter() - _t)
    cal_preds["M3a_BiLSTM_Attn"] = _predict_seq_model(m3a_net, X_seq_cal, device=device)
    test_preds["M3a_BiLSTM_Attn"] = _predict_seq_model(m3a_net, X_seq_te, device=device)

    LOGGER.info("Training M3b_DilatedTCN_Transformer (PyTorch, device=%s)...", device)
    _t = time.perf_counter(); _mark_runtime("M3b_DilatedTCN_Transformer", "IN_PROGRESS", started_ts=time.time())
    m3b_net = _train_seq_model(
        DilatedTCNTransformerNet(F_seq, n_h, channels=48),
        X_seq_tr, Y_graph_tr, device=device, epochs=seq_epochs,
    )
    _mark_runtime("M3b_DilatedTCN_Transformer", "COMPLETED", elapsed_s=time.perf_counter() - _t)
    cal_preds["M3b_DilatedTCN_Transformer"] = _predict_seq_model(m3b_net, X_seq_cal, device=device)
    test_preds["M3b_DilatedTCN_Transformer"] = _predict_seq_model(m3b_net, X_seq_te, device=device)

    LOGGER.info("Training M4_RiverBasin_STGNN (pure PyTorch graph net, device=%s)...", device)
    _t = time.perf_counter(); _mark_runtime("M4_RiverBasin_STGNN", "IN_PROGRESS", started_ts=time.time())
    m4_net = _train_stgnn_model(
        RiverBasinSTGNN(F_seq, n_h, hidden_dim=48),
        X_seq_tr, Y_graph_tr, ds.adj_norm, device=device, epochs=gnn_epochs,
    )
    _mark_runtime("M4_RiverBasin_STGNN", "COMPLETED", elapsed_s=time.perf_counter() - _t)
    cal_preds["M4_RiverBasin_STGNN"] = _predict_stgnn_model(m4_net, X_seq_cal, ds.adj_norm, device=device)
    test_preds["M4_RiverBasin_STGNN"] = _predict_stgnn_model(m4_net, X_seq_te, ds.adj_norm, device=device)

    # ── 3. Fit Leakage-Free M5_PI_GeoAI_Ensemble strictly on OOF + M0 ────────
    LOGGER.info("Training M5_PI_GeoAI_Ensemble strictly on Train-OOF + M0_CoupledODE...")
    _t = time.perf_counter(); _mark_runtime("M5_PI_GeoAI_Ensemble", "IN_PROGRESS", started_ts=time.time())
    X_oof = X_tr[oof_row_local]
    Y_oof = Y_tr[oof_row_local]
    Ode_oof = Ode_tr[oof_row_local]

    meta_full = _fit_meta_stackers(
        oof_preds, Ode_oof, X_oof, Y_oof, ds.feature_cols, base_names_full, seed=seed
    )
    meta_tabular = _fit_meta_stackers(
        oof_preds, Ode_oof, X_oof, Y_oof, ds.feature_cols, base_names_tab, seed=seed
    )
    _mark_runtime("M5_PI_GeoAI_Ensemble", "COMPLETED", elapsed_s=time.perf_counter() - _t)

    cal_preds["M5_PI_GeoAI_Ensemble"] = _predict_meta_stackers(
        meta_full, cal_preds, Ode_cal, X_cal, ds.feature_cols
    )
    test_preds["M5_PI_GeoAI_Ensemble"] = _predict_meta_stackers(
        meta_full, test_preds, Ode_te, X_te, ds.feature_cols
    )
    cal_pred_tab_ens = _predict_meta_stackers(
        meta_tabular, cal_preds, Ode_cal, X_cal, ds.feature_cols
    )

    # ── 4. Split Conformal Prediction Calibration strictly on Calibration Fold ─
    conformal_by_model: dict[str, dict[str, list[float]]] = {}
    for mname in MODEL_ORDER:
        conformal_by_model[mname] = compute_split_conformal_quantiles(
            Y_cal, cal_preds[mname], alphas=(0.10, 0.05)
        )
    conformal_tab_ens = compute_split_conformal_quantiles(
        Y_cal, cal_pred_tab_ens, alphas=(0.10, 0.05)
    )

    # ── 5. Evaluate All 9 Models on Untouched Test Fold (Overall + Per-Horizon)
    LOGGER.info("Evaluating all 9 models strictly on held-out Test split...")
    by_horizon_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for mname in MODEL_ORDER:
        yp_te = test_preds[mname]
        q90_list = conformal_by_model[mname]["q_90"]
        h_metrics: list[dict[str, float]] = []
        for hi, h_day in enumerate(ds.horizons):
            m_dict = compute_metrics_slice(Y_te[:, hi], yp_te[:, hi], q90_list[hi], high_thresh)
            h_metrics.append(m_dict)
            by_horizon_rows.append({
                "model": mname,
                "family": MODEL_FAMILY_MAP[mname],
                "horizon_days": h_day,
                "q90_halfwidth": round(q90_list[hi], 6),
                "q95_halfwidth": round(conformal_by_model[mname]["q_95"][hi], 6),
                **m_dict,
            })

        # Overall metrics aggregated across all 12 horizons on Test
        lo90_all = np.clip(yp_te - np.array(q90_list)[None, :], 0.0, 1.0)
        hi90_all = np.clip(yp_te + np.array(q90_list)[None, :], 0.0, 1.0)
        pb90_all = 0.5 * (_pinball_loss(Y_te, lo90_all, 0.05) + _pinball_loss(Y_te, hi90_all, 0.95))
        picp90_all = float(np.mean((Y_te >= lo90_all) & (Y_te <= hi90_all)))
        yt_f, yp_f = Y_te.ravel(), yp_te.ravel()
        y_bin = (yt_f >= high_thresh).astype(int)
        p_bin = (yp_f >= high_thresh).astype(int)
        auroc_all = float(roc_auc_score(y_bin, yp_f)) if len(np.unique(y_bin)) > 1 else np.nan
        f1_all = float(f1_score(y_bin, p_bin, zero_division=0))

        summary_rows.append({
            "model": mname,
            "family": MODEL_FAMILY_MAP[mname],
            "RMSE": round(float(np.sqrt(np.mean((yt_f - yp_f) ** 2))), 6),
            "MAE": round(float(mean_absolute_error(yt_f, yp_f)), 6),
            "R2": round(float(r2_score(yt_f, yp_f)), 6),
            "Pinball_Loss_90": round(float(pb90_all), 6),
            "PICP_90": round(picp90_all, 6),
            "AUROC_HighRisk": round(auroc_all, 6) if np.isfinite(auroc_all) else np.nan,
            "F1_HighRisk": round(f1_all, 6),
            "mean_q90_halfwidth": round(float(np.mean(q90_list)), 6),
        })

    df_by_h = pd.DataFrame(by_horizon_rows)
    df_summary = pd.DataFrame(summary_rows).sort_values("RMSE").reset_index(drop=True)

    # ── 6. Diebold-Mariano Pairwise Tests (9x9 p-values on Test) ─────────────
    LOGGER.info("Running Diebold-Mariano pairwise tests & Friedman rank test...")
    T_te = len(te_t)
    # Time-series of per-timestamp mean forecast errors across provinces & horizons
    err_ts: dict[str, np.ndarray] = {}
    for mname in MODEL_ORDER:
        sq_err_grid = (Y_te - test_preds[mname]).reshape(T_te, N_prov, n_h)
        # Signed representative error series per origin timestamp (mean across provinces/horizons)
        err_ts[mname] = np.sqrt(np.mean(sq_err_grid ** 2, axis=(1, 2)))

    dm_rows: list[dict[str, Any]] = []
    for m1 in MODEL_ORDER:
        row: dict[str, Any] = {"model": m1}
        for m2 in MODEL_ORDER:
            if m1 == m2:
                row[m2] = 1.0
            else:
                _, pval = diebold_mariano_test(err_ts[m1], err_ts[m2], lag=3)
                row[m2] = round(pval, 6)
        dm_rows.append(row)
    df_dm = pd.DataFrame(dm_rows)

    # ── 7. Friedman Test + Average Ranks across (Horizon x Region) blocks ────
    te_regions = ds.meta_df.iloc[te_r]["region"].to_numpy()
    block_rows: list[dict[str, Any]] = []
    for reg in sorted(set(te_regions)):
        rmask = te_regions == reg
        for hi, h_day in enumerate(ds.horizons):
            b_row: dict[str, Any] = {"region": reg, "horizon_days": h_day}
            yt_b = Y_te[rmask, hi]
            for mname in MODEL_ORDER:
                yp_b = test_preds[mname][rmask, hi]
                b_row[mname] = float(np.sqrt(np.mean((yt_b - yp_b) ** 2)))
            block_rows.append(b_row)
    df_friedman = friedman_nemenyi_ranks(pd.DataFrame(block_rows))

    # ── 8. TreeSHAP Importance & Spatial Block CV ────────────────────────────
    LOGGER.info("Computing TreeSHAP importance & Spatial Block CV...")
    df_shap = _compute_shap_importance(
        m2a_lgbm, m2b_xgb, X_te, ds.feature_cols, ds.horizons, seed=seed
    )
    df_spatial_cv = _run_spatial_block_cv(ds, model_cfg, seed=seed, fast=fast)

    # ── 9. Persist All Artifacts & Metric CSVs ───────────────────────────────
    LOGGER.info("Saving artifacts to %s and metrics to %s...", art_dir, met_dir)
    joblib.dump(m1_gam, art_dir / "m1_gam.joblib")
    joblib.dump(m2a_lgbm, art_dir / "m2a_lgbm.joblib")
    joblib.dump(m2b_xgb, art_dir / "m2b_xgb.joblib")
    joblib.dump(m2c_cb, art_dir / "m2c_catboost.joblib")
    joblib.dump(m2d_rf, art_dir / "m2d_rf.joblib")

    torch.save(
        {
            "state_dict": m3a_net.cpu().state_dict(),
            "in_features": F_seq,
            "n_horizons": n_h,
            "hidden_size": 48,
            "seq_means": ds.seq_means.tolist(),
            "seq_stds": ds.seq_stds.tolist(),
            "seq_feature_cols": ds.seq_feature_cols,
        },
        art_dir / "m3a_bilstm.pt",
    )
    torch.save(
        {
            "state_dict": m3b_net.cpu().state_dict(),
            "in_features": F_seq,
            "n_horizons": n_h,
            "channels": 48,
            "seq_means": ds.seq_means.tolist(),
            "seq_stds": ds.seq_stds.tolist(),
            "seq_feature_cols": ds.seq_feature_cols,
        },
        art_dir / "m3b_tcn_transformer.pt",
    )
    torch.save(
        {
            "state_dict": m4_net.cpu().state_dict(),
            "in_features": F_seq,
            "n_horizons": n_h,
            "hidden_dim": 48,
            "adj_norm": ds.adj_norm,
            "provinces": ds.provinces,
            "seq_means": ds.seq_means.tolist(),
            "seq_stds": ds.seq_stds.tolist(),
            "seq_feature_cols": ds.seq_feature_cols,
        },
        art_dir / "m4_stgnn.pt",
    )

    joblib.dump(
        {
            "horizons": ds.horizons,
            "feature_cols": ds.feature_cols,
            "feature_means": ds.feature_means,
            "feature_stds": ds.feature_stds,
            "meta_full": meta_full,
            "meta_tabular": meta_tabular,
            "base_names_full": base_names_full,
            "base_names_tab": base_names_tab,
            "high_risk_threshold": high_thresh,
        },
        art_dir / "m5_ensemble.joblib",
    )

    conformal_payload = {
        "horizons": ds.horizons,
        "n_calibration_rows": int(len(Y_cal)),
        "method": "split_conformal_finite_sample",
        "M5_PI_GeoAI_Ensemble": conformal_by_model["M5_PI_GeoAI_Ensemble"],
        "M5_PI_GeoAI_Ensemble_tabular": conformal_tab_ens,
        "all_models": conformal_by_model,
    }
    (art_dir / "conformal_quantiles.json").write_text(
        json.dumps(conformal_payload, indent=2), encoding="utf-8"
    )
    (art_dir / "feature_cols.json").write_text(
        json.dumps(
            {
                "horizons": ds.horizons,
                "feature_cols": ds.feature_cols,
                "seq_feature_cols": ds.seq_feature_cols,
                "feature_means": [float(v) for v in ds.feature_means],
                "feature_stds": [float(v) for v in ds.feature_stds],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    df_summary.to_csv(met_dir / "benchmark_summary.csv", index=False)
    df_by_h.to_csv(met_dir / "benchmark_by_horizon.csv", index=False)
    df_shap.to_csv(met_dir / "shap_importance.csv", index=False)
    df_spatial_cv.to_csv(met_dir / "spatial_block_cv.csv", index=False)
    df_dm.to_csv(met_dir / "diebold_mariano_pvalues.csv", index=False)
    df_friedman.to_csv(met_dir / "friedman_ranks.csv", index=False)

    elapsed = time.perf_counter() - t0
    LOGGER.info("Benchmark complete in %.1fs. Best RMSE model: %s (%.5f)", elapsed, df_summary.iloc[0]["model"], df_summary.iloc[0]["RMSE"])
    return {
        "elapsed_sec": round(elapsed, 2),
        "summary": df_summary,
        "by_horizon": df_by_h,
        "friedman": df_friedman,
        "spatial_cv": df_spatial_cv,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Clean Inference Helper for early_warning.py & scenario_simulator.py
# ─────────────────────────────────────────────────────────────────────────────

_ARTIFACT_CACHE: dict[str, Any] = {}


def load_ensemble_artifacts(force_reload: bool = False) -> dict[str, Any]:
    """Load saved M1/M2a/M2b/M2c/M5 artifacts + Split Conformal quantiles cleanly."""
    if _ARTIFACT_CACHE and not force_reload:
        return _ARTIFACT_CACHE
    paths_cfg = load_paths()
    art_dir = Path(paths_cfg["resolved"]["models_artifacts"])

    required = [
        "m1_gam.joblib",
        "m2a_lgbm.joblib",
        "m2b_xgb.joblib",
        "m2c_catboost.joblib",
        "m5_ensemble.joblib",
        "conformal_quantiles.json",
        "feature_cols.json",
    ]
    missing = [f for f in required if not (art_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing benchmark artifacts in {art_dir}: {missing}. Run `python -m src.models.benchmark` first."
        )

    bundle = {
        "m1_gam": joblib.load(art_dir / "m1_gam.joblib"),
        "m2a_lgbm": joblib.load(art_dir / "m2a_lgbm.joblib"),
        "m2b_xgb": joblib.load(art_dir / "m2b_xgb.joblib"),
        "m2c_catboost": joblib.load(art_dir / "m2c_catboost.joblib"),
        "m2d_rf": joblib.load(art_dir / "m2d_rf.joblib") if (art_dir / "m2d_rf.joblib").exists() else None,
        "m5_ensemble": joblib.load(art_dir / "m5_ensemble.joblib"),
        "conformal": json.loads((art_dir / "conformal_quantiles.json").read_text(encoding="utf-8")),
        "feature_meta": json.loads((art_dir / "feature_cols.json").read_text(encoding="utf-8")),
    }
    _ARTIFACT_CACHE.clear()
    _ARTIFACT_CACHE.update(bundle)
    return bundle


def predict_ensemble_with_uncertainty(
    X_df: pd.DataFrame,
    ode_pred: np.ndarray,
    artifacts: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Production inference helper for `early_warning.py` and `scenario_simulator.py`.

    Parameters
    ----------
    X_df : pd.DataFrame
        Feature frame with N rows (e.g., 5,926 Tambons or 77 provinces). Any
        missing feature columns are safely filled with Train-fold means.
    ode_pred : np.ndarray
        Coupled mechanistic ODE baseline risk of shape `(N, 12)` or `(N,)`.
        If 1D `(N,)`, it is broadcast across all 12 horizons.

    Returns
    -------
    dict with keys:
      `horizons`, `point`, `lower_90`, `upper_90`, `lower_95`, `upper_95`,
      `ode_baseline`, `model_components` (all arrays shape `(N, 12)` in `[0, 1]`).
    """
    bundle = artifacts or load_ensemble_artifacts()
    ens = bundle["m5_ensemble"]
    horizons: list[int] = list(ens["horizons"])
    n_h = len(horizons)
    feature_cols: list[str] = list(ens["feature_cols"])
    f_means = np.asarray(ens["feature_means"], dtype=np.float32)

    N = len(X_df)
    X_mat = np.zeros((N, len(feature_cols)), dtype=np.float32)
    for j, col in enumerate(feature_cols):
        if col in X_df.columns:
            vals = pd.to_numeric(X_df[col], errors="coerce").to_numpy(dtype=np.float32)
            X_mat[:, j] = np.where(np.isfinite(vals), vals, f_means[j])
        else:
            X_mat[:, j] = f_means[j]

    ode_arr = np.asarray(ode_pred, dtype=np.float32)
    if ode_arr.ndim == 1:
        ode_arr = np.repeat(ode_arr[:, None], n_h, axis=1)
    elif ode_arr.shape[1] != n_h:
        ode_arr = np.repeat(ode_arr[:, :1], n_h, axis=1)
    ode_arr = np.clip(np.where(np.isfinite(ode_arr), ode_arr, 0.05), 0.0, 1.0)

    base_preds = {
        "M1_SpatialGAM": _predict_clipped(bundle["m1_gam"], X_mat),
        "M2a_LightGBM": _predict_gbdt_multihorizon(bundle["m2a_lgbm"], X_mat),
        "M2b_XGBoost": _predict_gbdt_multihorizon(bundle["m2b_xgb"], X_mat),
        "M2c_CatBoost": _predict_gbdt_multihorizon(bundle["m2c_catboost"], X_mat),
    }
    if bundle.get("m2d_rf") is not None:
        base_preds["M2d_RandomForest"] = _predict_clipped(bundle["m2d_rf"], X_mat)

    point = _predict_meta_stackers(
        ens["meta_tabular"], base_preds, ode_arr, X_mat, feature_cols
    )

    conf = bundle["conformal"].get(
        "M5_PI_GeoAI_Ensemble_tabular",
        bundle["conformal"]["M5_PI_GeoAI_Ensemble"],
    )
    q90 = np.asarray(conf["q_90"], dtype=np.float32)[None, :]
    q95 = np.asarray(conf["q_95"], dtype=np.float32)[None, :]

    return {
        "horizons": horizons,
        "point": point,
        "lower_90": np.clip(point - q90, 0.0, 1.0),
        "upper_90": np.clip(point + q90, 0.0, 1.0),
        "lower_95": np.clip(point - q95, 0.0, 1.0),
        "upper_95": np.clip(point + q95, 0.0, 1.0),
        "ode_baseline": ode_arr,
        "model_components": {"M0_CoupledODE": ode_arr, **base_preds},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="OV-GeoAI-v3 6-Family Multi-Horizon Benchmark")
    parser.add_argument("--fast", action="store_true", help="Run reduced-epoch smoke benchmark")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    res = run_benchmark(fast=args.fast)
    print("\n=== OV-GeoAI-v3 6-Family (9-Model) Benchmark Summary (Test Split) ===")
    print(res["summary"].to_string(index=False))
    print("\n=== Friedman Average Ranks ===")
    print(res["friedman"].to_string(index=False))


if __name__ == "__main__":
    main()
