"""XGBoost Benchmark Gatekeeper for Colin's Saved Generations Vault.

Trains a deterministic XGBoost regressor/classifier across the exact same purged
walk-forward splits and cost-adjusted features used by PyTorch generations, and
registers the out-of-sample metrics as the mandatory `benchmark_floor` in the Vault.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from colin_quant.data_pipeline import (
    PreparedDataset,
    WalkForwardFold,
    apply_standard_scaler,
    fit_standard_scaler,
)
from colin_quant.metrics import (
    BacktestMetrics,
    compute_backtest_metrics,
    compute_regime_metrics,
)
from colin_quant.vault import (
    ArtifactManifest,
    GenerationsVault,
    compute_feature_schema_hash,
    sha256_bytes,
    sha256_file,
)


@dataclass
class BenchmarkResult:
    artifact_id: str
    metrics_1x: BacktestMetrics
    metrics_2x: BacktestMetrics
    regime_metrics_1x: dict[str, BacktestMetrics]
    regime_metrics_2x: dict[str, BacktestMetrics]
    oos_positions: list[float]
    oos_bar_returns: list[float]
    oos_spreads: list[float]
    oos_regimes: list[str]
    backend_used: str


def _dataset_hash(dataset: PreparedDataset) -> str:
    # Hash metadata + summary of values so same-timestamp price mutations never collide
    ret_digest = round(sum(dataset.bar_return_1), 10)
    spr_digest = round(sum(dataset.spread_bps), 8)
    lbl_digest = round(sum(dataset.y_fwd_ret_net), 10)
    feat_digest = round(sum(sum(row) for row in dataset.X), 8)
    payload = json.dumps(
        {
            "symbol": dataset.symbol,
            "rows": len(dataset.X),
            "first": dataset.timestamps[0] if dataset.timestamps else "",
            "last": dataset.timestamps[-1] if dataset.timestamps else "",
            "ret_sum": ret_digest,
            "spr_sum": spr_digest,
            "lbl_sum": lbl_digest,
            "feat_sum": feat_digest,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256_bytes(payload)


def _scores_to_positions(
    scores: Sequence[float],
    can_enter: Sequence[bool],
    entry_threshold: float,
    max_hold_bars: int = 24,
) -> list[float]:
    """Convert expected net return predictions into bounded positions.

    Enforces:
      - Non-finite score flattening
      - Session close cutoff (`can_enter == False` forces flat)
      - Hard maximum holding period (`max_hold_bars`, default 24 = 2h on 5m bars)
      - Hysteresis band (`0.5 * entry_threshold`) to suppress micro-churn
    """
    if not (math.isfinite(entry_threshold) and entry_threshold >= 0.0):
        raise ValueError("entry_threshold must be a finite non-negative number.")
    if max_hold_bars < 1:
        raise ValueError("max_hold_bars must be >= 1.")

    positions: list[float] = []
    prev = 0.0
    bars_held = 0
    for s, ok_enter in zip(scores, can_enter):
        if not math.isfinite(s):
            pos = 0.0
        elif not ok_enter:
            pos = 0.0  # Enforce 2h session close flat cutoff
        elif prev != 0.0 and bars_held >= max_hold_bars:
            pos = 0.0  # Enforce hard 2-hour max hold cap
        elif s > entry_threshold:
            pos = 1.0
        elif s < -entry_threshold:
            pos = -1.0
        else:
            # Hysteresis: keep flat if weak signal
            pos = 0.0 if abs(s) < entry_threshold * 0.5 else prev

        if pos == 0.0:
            bars_held = 0
        elif pos == prev:
            bars_held += 1
        else:
            bars_held = 1

        positions.append(pos)
        prev = pos
    return positions


def _train_xgb_fold(
    X_tr: list[list[float]],
    y_tr: list[float],
    X_va: list[list[float]],
    y_va: list[float],
    hyperparams: dict,
    seed: int,
):
    import numpy as np
    import xgboost as xgb

    model = xgb.XGBRegressor(
        n_estimators=int(hyperparams.get("n_estimators", 300)),
        max_depth=int(hyperparams.get("max_depth", 3)),
        learning_rate=float(hyperparams.get("learning_rate", 0.04)),
        subsample=float(hyperparams.get("subsample", 0.8)),
        colsample_bytree=float(hyperparams.get("colsample_bytree", 0.8)),
        reg_lambda=float(hyperparams.get("reg_lambda", 2.0)),
        early_stopping_rounds=30,
        tree_method="hist",
        random_state=seed,
        n_jobs=int(hyperparams.get("n_jobs", 2)),
    )
    arr_Xtr = np.asarray(X_tr, dtype=np.float32)
    arr_ytr = np.asarray(y_tr, dtype=np.float32)
    arr_Xva = np.asarray(X_va, dtype=np.float32)
    arr_yva = np.asarray(y_va, dtype=np.float32)
    model.fit(arr_Xtr, arr_ytr, eval_set=[(arr_Xva, arr_yva)], verbose=False)
    preds = model.predict(arr_Xva).tolist()
    return model, preds


def run_xgboost_benchmark(
    dataset: PreparedDataset,
    folds: list[WalkForwardFold],
    vault: GenerationsVault,
    hyperparams: dict | None = None,
    commission_bps: float = 1.0,
    slippage_bps: float = 1.5,
    entry_threshold: float = 0.0002,
    seed: int = 42,
) -> BenchmarkResult:
    """Train deterministic XGBoost across purged walk-forward splits and save as `benchmark_floor`."""
    hp = hyperparams or {
        "n_estimators": 300,
        "max_depth": 3,
        "learning_rate": 0.04,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 2.0,
    }

    oos_positions: list[float] = []
    oos_bar_returns: list[float] = []
    oos_spreads: list[float] = []
    oos_regimes: list[str] = []

    last_model = None
    last_scaler: tuple[list[float], list[float]] | None = None

    for fold in folds:
        X_tr_raw = [dataset.X[i] for i in fold.train_idx]
        y_tr = [dataset.y_fwd_ret_net[i] for i in fold.train_idx]
        X_va_raw = [dataset.X[i] for i in fold.val_idx]
        y_va = [dataset.y_fwd_ret_net[i] for i in fold.val_idx]

        # Scaler strictly fit on fold training data (zero lookahead leakage)
        means, stds = fit_standard_scaler(X_tr_raw)
        X_tr = apply_standard_scaler(X_tr_raw, means, stds)
        X_va = apply_standard_scaler(X_va_raw, means, stds)

        model, preds = _train_xgb_fold(X_tr, y_tr, X_va, y_va, hp, seed + fold.fold_id)
        fold_can_enter = [dataset.can_enter[i] for i in fold.val_idx]
        pos = _scores_to_positions(
            preds,
            fold_can_enter,
            entry_threshold=entry_threshold,
            max_hold_bars=dataset.horizon_bars,
        )

        oos_positions.extend(pos)
        oos_bar_returns.extend(dataset.bar_return_1[i] for i in fold.val_idx)
        oos_spreads.extend(dataset.spread_bps[i] for i in fold.val_idx)
        oos_regimes.extend(fold.val_regimes)

        last_model = model
        last_scaler = (means, stds)

    metrics_1x = compute_backtest_metrics(
        oos_positions,
        oos_bar_returns,
        oos_spreads,
        asset_class=dataset.asset_class,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        fee_multiplier=1.0,
    )
    metrics_2x = compute_backtest_metrics(
        oos_positions,
        oos_bar_returns,
        oos_spreads,
        asset_class=dataset.asset_class,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        fee_multiplier=2.0,
    )
    reg_1x = compute_regime_metrics(
        oos_positions, oos_bar_returns, oos_spreads, oos_regimes,
        asset_class=dataset.asset_class, commission_bps=commission_bps, slippage_bps=slippage_bps, fee_multiplier=1.0,
    )
    reg_2x = compute_regime_metrics(
        oos_positions, oos_bar_returns, oos_spreads, oos_regimes,
        asset_class=dataset.asset_class, commission_bps=commission_bps, slippage_bps=slippage_bps, fee_multiplier=2.0,
    )

    artifact_id, artifact_dir = vault.allocate_artifact_dir(generation=0, backend="xgboost")
    weights_path = artifact_dir / "model.ubj"
    assert last_model is not None and last_scaler is not None
    last_model.save_model(weights_path)  # Safe native XGBoost binary (no pickle)

    scaler_path = artifact_dir / "scaler.json"
    scaler_path.write_text(
        json.dumps({"means": last_scaler[0], "stds": last_scaler[1]}, indent=2),
        encoding="utf-8",
    )

    manifest = ArtifactManifest(
        artifact_id=artifact_id,
        generation=0,
        backend="xgboost",
        stage="benchmark_floor",
        symbol=dataset.symbol,
        asset_class=dataset.asset_class,
        feature_names=dataset.feature_names,
        feature_schema_hash=compute_feature_schema_hash(dataset.feature_names),
        hyperparams=hp,
        dataset_sha256=_dataset_hash(dataset),
        split_summary={"n_folds": len(folds), "oos_bars": len(oos_positions), "horizon_bars": dataset.horizon_bars},
        metrics_1x=metrics_1x.to_dict(),
        metrics_2x=metrics_2x.to_dict(),
        regime_metrics_1x={k: v.to_dict() for k, v in reg_1x.items()},
        regime_metrics_2x={k: v.to_dict() for k, v in reg_2x.items()},
        weights_file=weights_path.name,
        weights_sha256=sha256_file(weights_path),
        scaler_file=scaler_path.name,
        promotion_decision={"promoted": True, "reasons": ["Registered mandatory XGBoost benchmark floor."]},
    )
    vault.register(artifact_dir, manifest)

    return BenchmarkResult(
        artifact_id=artifact_id,
        metrics_1x=metrics_1x,
        metrics_2x=metrics_2x,
        regime_metrics_1x=reg_1x,
        regime_metrics_2x=reg_2x,
        oos_positions=oos_positions,
        oos_bar_returns=oos_bar_returns,
        oos_spreads=oos_spreads,
        oos_regimes=oos_regimes,
        backend_used="xgboost",
    )
