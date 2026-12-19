"""Headless PyTorch orchestrator with strict 2x fee stress-test & multi-regime promotion gate.

Builds networks strictly from validated config dictionaries (no exec(), no pickle).
Enforces subprocess CPU/RAM guardrails when invoking isolated workers.
"""

from __future__ import annotations

import json
import math
import os
import resource
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from colin_quant.baseline_xgb import _dataset_hash, _scores_to_positions
from colin_quant.data_pipeline import (
    PreparedDataset,
    WalkForwardFold,
    apply_standard_scaler,
    fit_standard_scaler,
)
from colin_quant.metrics import (
    BacktestMetrics,
    PromotionDecision,
    compute_backtest_metrics,
    compute_regime_metrics,
    evaluate_promotion_gate,
)
from colin_quant.vault import (
    ArtifactManifest,
    GenerationsVault,
    compute_feature_schema_hash,
    sha256_file,
)

ALLOWED_ACTIVATIONS = ("relu", "tanh", "gelu", "silu")


@dataclass(frozen=True)
class CandidateConfig:
    generation: int
    hidden: tuple[int, ...]
    activation: str = "gelu"
    dropout: float = 0.15
    lr: float = 1e-3
    weight_decay: float = 1e-3
    epochs: int = 80
    entry_threshold: float = 0.0002
    seed: int = 42

    def validate(self) -> None:
        if not self.hidden or len(self.hidden) > 6:
            raise ValueError("hidden must contain between 1 and 6 layers.")
        if any(not isinstance(h, int) or h < 4 or h > 512 for h in self.hidden):
            raise ValueError("Each hidden layer width must be an integer in [4, 512].")
        if self.activation not in ALLOWED_ACTIVATIONS:
            raise ValueError(f"Unsupported activation: {self.activation}")
        if not (math.isfinite(self.dropout) and 0.0 <= self.dropout <= 0.6):
            raise ValueError("dropout must be in [0.0, 0.6].")
        if not (math.isfinite(self.lr) and 1e-6 <= self.lr <= 0.1):
            raise ValueError("lr must be in [1e-6, 0.1].")
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0.0):
            raise ValueError("weight_decay must be finite and non-negative.")
        if not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError("epochs must be an integer >= 1.")
        if not (math.isfinite(self.entry_threshold) and self.entry_threshold >= 0.0):
            raise ValueError("entry_threshold must be finite and non-negative.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "hidden": list(self.hidden),
            "activation": self.activation,
            "dropout": self.dropout,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "entry_threshold": self.entry_threshold,
            "seed": self.seed,
        }


@dataclass
class GenerationResult:
    artifact_id: str
    generation: int
    stage: str
    metrics_1x: BacktestMetrics
    metrics_2x: BacktestMetrics
    promotion: PromotionDecision


def build_torch_mlp(in_dim: int, hidden: Sequence[int], act_name: str, dropout: float):
    """Safely instantiate a PyTorch MLP from allowlisted config values (zero exec())."""
    import torch.nn as nn

    act_map = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
    }
    if act_name not in act_map:
        raise ValueError(f"Activation '{act_name}' not in allowlist.")

    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        layers.append(nn.Linear(d, int(h)))
        layers.append(nn.LayerNorm(int(h)))
        layers.append(act_map[act_name]())
        if dropout > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        d = int(h)
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def _train_torch_fold(
    X_tr: list[list[float]],
    y_tr: list[float],
    X_va: list[list[float]],
    y_va: list[float],
    cfg: CandidateConfig,
    seed: int,
):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    model = build_torch_mlp(len(X_tr[0]), cfg.hidden, cfg.activation, cfg.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.HuberLoss(delta=0.01)

    t_Xtr = torch.tensor(X_tr, dtype=torch.float32)
    t_ytr = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(-1)
    t_Xva = torch.tensor(X_va, dtype=torch.float32)
    t_yva = torch.tensor(y_va, dtype=torch.float32).unsqueeze(-1)

    best_loss = float("inf")
    best_state = None
    patience = 0

    for _ in range(cfg.epochs):
        model.train()
        opt.zero_grad()
        pred = model(t_Xtr)
        loss = loss_fn(pred, t_ytr)
        if not math.isfinite(float(loss.item())):
            break
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            vloss = float(loss_fn(model(t_Xva), t_yva).item())
        if math.isfinite(vloss) and vloss < best_loss - 1e-7:
            best_loss = vloss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 12:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = model(t_Xva).squeeze(-1).tolist()
    return model, preds


def run_sandboxed_command(
    cmd: list[str],
    timeout_s: int = 120,
    max_ram_mb: int = 2048,
    max_cpu_s: int = 110,
) -> subprocess.CompletedProcess[str]:
    """Execute a training worker command with strict POSIX RAM/CPU/wall-clock kill-switches."""
    def _limits() -> None:
        ram_bytes = max_ram_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (ram_bytes, ram_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (max_cpu_s, max_cpu_s))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))

    env = {
        "PATH": os.environ.get("PATH", ""),
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
    }
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        preexec_fn=_limits,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise TimeoutError(f"Sandboxed worker killed after {timeout_s}s timeout.")
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def _dict_to_metrics(d: dict[str, Any]) -> BacktestMetrics:
    return BacktestMetrics(
        sharpe=float(d["sharpe"]),
        sortino=float(d["sortino"]),
        max_drawdown=float(d["max_drawdown"]),
        profit_factor=float(d["profit_factor"]),
        win_rate=float(d["win_rate"]),
        total_return=float(d["total_return"]),
        avg_turnover=float(d["avg_turnover"]),
        trade_count=int(d["trade_count"]),
        fee_multiplier=float(d["fee_multiplier"]),
    )


def evaluate_and_register_generation(
    dataset: PreparedDataset,
    folds: list[WalkForwardFold],
    vault: GenerationsVault,
    cfg: CandidateConfig,
    oos_predictions_override: list[list[float]] | None = None,
    commission_bps: float = 1.0,
    slippage_bps: float = 1.5,
    min_regimes_beaten: int = 2,
    min_trades: int = 20,
) -> GenerationResult:
    """Train/evaluate a PyTorch generation across walk-forward splits and run the 2x fee gate."""
    cfg.validate()
    benchmark = vault.get_benchmark_floor(dataset.symbol)
    if benchmark is None:
        raise RuntimeError(
            f"No XGBoost benchmark_floor found in vault for symbol '{dataset.symbol}'. "
            "Run baseline_xgb.py before evaluating neural generations."
        )
    bm_manifest, _ = benchmark

    oos_positions: list[float] = []
    oos_bar_returns: list[float] = []
    oos_spreads: list[float] = []
    oos_regimes: list[str] = []

    last_model = None
    last_scaler: tuple[list[float], list[float]] | None = None

    for idx, fold in enumerate(folds):
        X_tr_raw = [dataset.X[i] for i in fold.train_idx]
        y_tr = [dataset.y_fwd_ret_net[i] for i in fold.train_idx]
        X_va_raw = [dataset.X[i] for i in fold.val_idx]
        y_va = [dataset.y_fwd_ret_net[i] for i in fold.val_idx]

        # Strictly per-fold scaler fit on training slice only
        means, stds = fit_standard_scaler(X_tr_raw)
        X_tr = apply_standard_scaler(X_tr_raw, means, stds)
        X_va = apply_standard_scaler(X_va_raw, means, stds)

        if oos_predictions_override is not None:
            if len(oos_predictions_override) != len(folds):
                raise ValueError(
                    f"oos_predictions_override length ({len(oos_predictions_override)}) "
                    f"does not match fold count ({len(folds)})."
                )
            preds = oos_predictions_override[idx]
            if len(preds) != len(fold.val_idx):
                raise ValueError(
                    f"Fold {idx} override predictions length ({len(preds)}) "
                    f"does not match validation slice length ({len(fold.val_idx)})."
                )
        else:
            last_model, preds = _train_torch_fold(X_tr, y_tr, X_va, y_va, cfg, cfg.seed + fold.fold_id)

        fold_can_enter = [dataset.can_enter[i] for i in fold.val_idx]
        pos = _scores_to_positions(
            preds,
            fold_can_enter,
            entry_threshold=cfg.entry_threshold,
            max_hold_bars=dataset.horizon_bars,
        )

        oos_positions.extend(pos)
        oos_bar_returns.extend(dataset.bar_return_1[i] for i in fold.val_idx)
        oos_spreads.extend(dataset.spread_bps[i] for i in fold.val_idx)
        oos_regimes.extend(fold.val_regimes)
        last_scaler = (means, stds)

    metrics_1x = compute_backtest_metrics(
        oos_positions, oos_bar_returns, oos_spreads,
        asset_class=dataset.asset_class, commission_bps=commission_bps, slippage_bps=slippage_bps, fee_multiplier=1.0,
    )
    metrics_2x = compute_backtest_metrics(
        oos_positions, oos_bar_returns, oos_spreads,
        asset_class=dataset.asset_class, commission_bps=commission_bps, slippage_bps=slippage_bps, fee_multiplier=2.0,
    )
    reg_1x = compute_regime_metrics(
        oos_positions, oos_bar_returns, oos_spreads, oos_regimes,
        asset_class=dataset.asset_class, commission_bps=commission_bps, slippage_bps=slippage_bps, fee_multiplier=1.0,
    )
    reg_2x = compute_regime_metrics(
        oos_positions, oos_bar_returns, oos_spreads, oos_regimes,
        asset_class=dataset.asset_class, commission_bps=commission_bps, slippage_bps=slippage_bps, fee_multiplier=2.0,
    )

    bm_1x = _dict_to_metrics(bm_manifest.metrics_1x)
    bm_2x = _dict_to_metrics(bm_manifest.metrics_2x)
    bm_reg_2x = {k: _dict_to_metrics(v) for k, v in bm_manifest.regime_metrics_2x.items()}

    decision = evaluate_promotion_gate(
        candidate_1x=metrics_1x,
        candidate_2x=metrics_2x,
        candidate_regimes_2x=reg_2x,
        baseline_1x=bm_1x,
        baseline_2x=bm_2x,
        baseline_regimes_2x=bm_reg_2x,
        min_regimes_beaten=min_regimes_beaten,
        min_trades=min_trades,
    )
    stage = "promoted" if decision.promoted else "rejected"

    artifact_id, artifact_dir = vault.allocate_artifact_dir(cfg.generation, "torch_mlp")
    if last_model is not None:
        import torch

        weights_path = artifact_dir / "model_state.pt"
        torch.save(last_model.state_dict(), weights_path)
    else:
        # Used in synthetic/gate unit tests where override predictions are supplied
        weights_path = artifact_dir / "model_meta.json"
        weights_path.write_text(json.dumps({"config": cfg.to_dict(), "mode": "override"}), encoding="utf-8")

    assert last_scaler is not None
    scaler_path = artifact_dir / "scaler.json"
    scaler_path.write_text(
        json.dumps({"means": last_scaler[0], "stds": last_scaler[1]}, indent=2),
        encoding="utf-8",
    )

    manifest = ArtifactManifest(
        artifact_id=artifact_id,
        generation=cfg.generation,
        backend="torch_mlp",
        stage=stage,
        symbol=dataset.symbol,
        asset_class=dataset.asset_class,
        feature_names=dataset.feature_names,
        feature_schema_hash=compute_feature_schema_hash(dataset.feature_names),
        hyperparams=cfg.to_dict(),
        dataset_sha256=_dataset_hash(dataset),
        split_summary={"n_folds": len(folds), "oos_bars": len(oos_positions), "horizon_bars": dataset.horizon_bars},
        metrics_1x=metrics_1x.to_dict(),
        metrics_2x=metrics_2x.to_dict(),
        regime_metrics_1x={k: v.to_dict() for k, v in reg_1x.items()},
        regime_metrics_2x={k: v.to_dict() for k, v in reg_2x.items()},
        weights_file=weights_path.name,
        weights_sha256=sha256_file(weights_path),
        scaler_file=scaler_path.name,
        promotion_decision=decision.to_dict(),
    )
    vault.register(artifact_dir, manifest)

    return GenerationResult(
        artifact_id=artifact_id,
        generation=cfg.generation,
        stage=stage,
        metrics_1x=metrics_1x,
        metrics_2x=metrics_2x,
        promotion=decision,
    )
