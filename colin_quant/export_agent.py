"""Portable exporter and Live/Sim execution wrapper for PROMOTED Vault generations only.

Refuses to export `rejected`, `candidate`, or tampered artifacts. Exports TorchScript (.pt)
and ONNX (.onnx) alongside exact scaler, feature schema hash, regime metadata, and report.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from colin_quant.headless_trainer import build_torch_mlp
from colin_quant.vault import GenerationsVault, compute_feature_schema_hash, sha256_file


@dataclass
class RiskLimits:
    max_position: float = 1.0
    max_hold_bars: int = 24          # Hard 2-hour cap on 5-minute bars
    daily_loss_limit: float = -0.03  # Instant kill-switch at -3% daily PnL
    max_spread_bps: float = 25.0     # Liquidity circuit breaker


class LiveAgentWrapper:
    """Drop-in execution wrapper enforcing schema check, NaN guard, spread cap, and 2h max hold."""

    def __init__(self, bundle_dir: Path | str, limits: RiskLimits | None = None):
        self.bundle_dir = Path(bundle_dir).resolve()
        self.limits = limits or RiskLimits()
        if not verify_bundle_integrity(self.bundle_dir):
            raise RuntimeError(f"Exported bundle failed SHA-256 integrity check: {self.bundle_dir}")
        self.schema = json.loads((self.bundle_dir / "feature_schema.json").read_text(encoding="utf-8"))
        self.scaler = json.loads((self.bundle_dir / "scaler.json").read_text(encoding="utf-8"))
        self.expected_hash = self.schema["feature_schema_hash"]
        self.expected_dim = len(self.schema["feature_names"])
        if len(self.scaler.get("means", [])) != self.expected_dim or len(self.scaler.get("stds", [])) != self.expected_dim:
            raise ValueError("Scaler dimensions do not match feature_schema.json.")
        thr = float(self.schema.get("entry_threshold", 0.0002))
        if not math.isfinite(thr) or thr < 0.0:
            raise ValueError("Invalid entry_threshold in feature_schema.json.")
        self.entry_threshold = thr
        self.current_position = 0.0
        self.bars_held = 0
        self.daily_pnl = 0.0
        self.killed = False

    def record_pnl(self, pnl_delta: float) -> None:
        """Update cumulative daily PnL and trigger kill-switch on non-finite or breach."""
        if not math.isfinite(pnl_delta):
            self.killed = True
            self.current_position = 0.0
            self.bars_held = 0
            return
        self.daily_pnl += float(pnl_delta)
        if self.daily_pnl <= self.limits.daily_loss_limit:
            self.killed = True
            self.current_position = 0.0
            self.bars_held = 0

    def reset_daily_state(self) -> None:
        self.current_position = 0.0
        self.bars_held = 0
        self.daily_pnl = 0.0
        self.killed = False

    def _normalize(self, raw_features: Sequence[float]) -> list[float]:
        if len(raw_features) != self.expected_dim:
            raise ValueError(f"Feature dimension mismatch: got {len(raw_features)}, expected {self.expected_dim}.")
        means = self.scaler["means"]
        stds = self.scaler["stds"]
        out: list[float] = []
        for x, m, s in zip(raw_features, means, stds):
            if not math.isfinite(x):
                raise ValueError("Non-finite input feature detected.")
            denom = s if (math.isfinite(s) and s > 1e-8) else 1.0
            out.append(max(-8.0, min(8.0, (float(x) - float(m)) / denom)))
        return out

    def predict_and_decide(
        self,
        raw_features: Sequence[float],
        feature_names: list[str],
        spread_bps: float,
        can_enter: bool,
        infer_fn: Callable[[list[float]], float],
    ) -> float:
        """Normalize causal features, invoke model inference, and apply live risk limits."""
        if compute_feature_schema_hash(feature_names) != self.expected_hash:
            raise ValueError("Live feature schema hash does not match exported model manifest.")
        norm = self._normalize(raw_features)
        score = float(infer_fn(norm))
        return self.decide_position(raw_features, feature_names, spread_bps, can_enter, score)

    def decide_position(
        self,
        raw_features: Sequence[float],
        feature_names: list[str],
        spread_bps: float,
        can_enter: bool,
        model_score: float,
    ) -> float:
        """Apply strict execution risk checks around a raw model prediction score."""
        if self.killed or self.daily_pnl <= self.limits.daily_loss_limit:
            self.killed = True
            self.current_position = 0.0
            self.bars_held = 0
            return 0.0

        # Schema hash guard prevents silent feature ordering drift
        if compute_feature_schema_hash(feature_names) != self.expected_hash:
            raise ValueError("Live feature schema hash does not match exported model manifest.")

        # Validate features are finite & properly scaled
        self._normalize(raw_features)

        # Reject NaN/Inf/negative spread as well as spread > max_spread_bps
        if (
            not math.isfinite(model_score)
            or not math.isfinite(spread_bps)
            or spread_bps < 0.0
            or spread_bps > self.limits.max_spread_bps
        ):
            self.current_position = 0.0
            self.bars_held = 0
            return 0.0

        if not can_enter or self.bars_held >= self.limits.max_hold_bars:
            self.current_position = 0.0
            self.bars_held = 0
            return 0.0

        if model_score > self.entry_threshold:
            target = self.limits.max_position
        elif model_score < -self.entry_threshold:
            target = -self.limits.max_position
        else:
            target = 0.0

        if target != 0.0 and target == self.current_position:
            self.bars_held += 1
        elif target != 0.0:
            self.current_position = target
            self.bars_held = 1
        else:
            self.current_position = 0.0
            self.bars_held = 0
        return self.current_position


def verify_bundle_integrity(bundle_dir: Path | str) -> bool:
    """Verify every file recorded in bundle_manifest.json matches its SHA-256 checksum."""
    root = Path(bundle_dir).resolve()
    manifest_path = root / "bundle_manifest.json"
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checksums = manifest.get("checksums", {})
        if not isinstance(checksums, dict) or not checksums:
            return False
        for rel_name, expected_hash in checksums.items():
            target = (root / rel_name).resolve()
            if not target.is_relative_to(root) or not target.exists():
                return False
            if sha256_file(target) != expected_hash:
                return False
        return True
    except (OSError, ValueError, TypeError):
        return False


def _extract_portable_linear_or_mlp(weights_path: Path, model: object | None = None) -> dict | None:
    """Serialize executable linear/MLP float weights to plain JSON for vanilla JS TTSky execution."""
    if weights_path.suffix == ".json":
        try:
            raw = json.loads(weights_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if isinstance(raw, dict) and "weights" in raw and isinstance(raw["weights"], list):
            return {
                "kind": "linear",
                "weights": [float(v) for v in raw["weights"]],
                "bias": float(raw.get("bias", 0.0)),
            }
        if isinstance(raw, dict) and raw.get("kind") in ("linear", "mlp"):
            return raw
        return None

    if model is not None:
        try:
            import torch.nn as nn

            layers: list[dict] = []
            pending: dict | None = None
            for module in model.modules():  # type: ignore[attr-defined]
                if isinstance(module, nn.Sequential):
                    continue
                if isinstance(module, nn.Linear):
                    if pending is not None:
                        layers.append(pending)
                    pending = {
                        "weight": module.weight.detach().cpu().tolist(),
                        "bias": module.bias.detach().cpu().tolist() if module.bias is not None else [0.0] * module.out_features,
                        "layernorm": None,
                        "activation": "identity",
                    }
                elif pending is not None and isinstance(module, nn.LayerNorm):
                    pending["layernorm"] = {
                        "weight": module.weight.detach().cpu().tolist() if module.weight is not None else None,
                        "bias": module.bias.detach().cpu().tolist() if module.bias is not None else None,
                        "eps": float(module.eps),
                    }
                elif pending is not None:
                    cls_name = module.__class__.__name__.lower()
                    if cls_name == "gelu":
                        approx = getattr(module, "approximate", "none")
                        pending["activation"] = "gelu_tanh" if approx == "tanh" else "gelu"
                    elif cls_name in ("relu", "tanh", "sigmoid", "silu"):
                        pending["activation"] = cls_name
            if pending is not None:
                layers.append(pending)
            if layers:
                return {"kind": "mlp", "layers": layers}
        except Exception:
            return None
    return None


def build_ttsky_transfer_payload(
    schema_payload: dict,
    scaler_payload: dict | None,
    regime_payload: dict | None,
    report_payload: dict | None,
    model_file: str,
    portable_model: dict | None = None,
    limits: RiskLimits | None = None,
) -> tuple[dict, dict]:
    """Build exact TTSky camelCase manifest + self-contained cross-language transfer JSON."""
    lim = limits or RiskLimits()
    metrics_2x = (report_payload or {}).get("metrics_2x") or {}
    win_rate = float(metrics_2x.get("win_rate", 0.0))
    validation_score = round(max(0.0, min(100.0, win_rate * 100.0 if win_rate <= 1.0 else win_rate)), 1)
    generation_id = str(schema_payload.get("artifact_id") or f"colin_gen_{schema_payload.get('generation', 0)}")
    symbol = str(schema_payload.get("symbol") or "QQQ")
    manifest_camel = {
        "generationId": generation_id[:64],
        "version": f"{int(schema_payload.get('generation', 0))}.0.0",
        "modelFile": model_file,
        "trainingEra": "2000-2026",
        "validationScore": validation_score,
        "expectedAssets": [symbol],
        "timeframeRules": ["5m", "15m", "1h", "1d"],
        "bridgeContract": "ttsky-v1.2-colin",
        "featureSchemaHash": schema_payload.get("feature_schema_hash", ""),
        "weightsSha256": schema_payload.get("weights_sha256", ""),
    }
    transfer_payload = {
        "bridgeContract": "ttsky-v1.2-colin",
        "manifest": manifest_camel,
        "artifactId": schema_payload.get("artifact_id", ""),
        "generation": schema_payload.get("generation", 0),
        "backend": schema_payload.get("backend", ""),
        "symbol": symbol,
        "assetClass": schema_payload.get("asset_class", "equities"),
        "featureNames": list(schema_payload.get("feature_names", [])),
        "featureSchemaHash": schema_payload.get("feature_schema_hash", ""),
        "entryThreshold": float(schema_payload.get("entry_threshold", 0.0002)),
        "weightsSha256": schema_payload.get("weights_sha256", ""),
        "scaler": scaler_payload or {"means": [], "stds": []},
        "riskLimits": {
            "max_position": lim.max_position,
            "max_hold_bars": lim.max_hold_bars,
            "daily_loss_limit": lim.daily_loss_limit,
            "max_spread_bps": lim.max_spread_bps,
        },
        "portableModel": portable_model,
        "regimeSummary": (regime_payload or {}).get("promotion_decision", {}),
    }
    return manifest_camel, transfer_payload


def export_promoted_agent(
    vault: GenerationsVault,
    artifact_id: str,
    export_root: Path | str = "exported_agents",
) -> Path:
    """Export a PROMOTED Vault generation into portable TorchScript (.pt) + ONNX (.onnx) + TTSky transfer bundle."""
    manifest, artifact_dir = vault.load_manifest(artifact_id)
    if manifest.stage != "promoted":
        raise PermissionError(
            f"Export blocked: artifact '{artifact_id}' has stage='{manifest.stage}' (only 'promoted' allowed)."
        )
    if not vault.verify_integrity(artifact_id):
        raise RuntimeError(f"Export blocked: SHA-256 integrity check failed for '{artifact_id}'.")

    bundle_dir = (Path(export_root).resolve() / artifact_id)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # Copy scaler if present (confined to artifact_dir)
    scaler_payload: dict | None = None
    if manifest.scaler_file:
        src_scaler = (artifact_dir / manifest.scaler_file).resolve()
        if not src_scaler.is_relative_to(artifact_dir.resolve()):
            raise ValueError("Scaler path escaped artifact directory.")
        if src_scaler.exists():
            shutil.copy2(src_scaler, bundle_dir / "scaler.json")
            scaler_payload = json.loads((bundle_dir / "scaler.json").read_text(encoding="utf-8"))

    schema_payload = {
        "artifact_id": manifest.artifact_id,
        "generation": manifest.generation,
        "backend": manifest.backend,
        "symbol": manifest.symbol,
        "asset_class": manifest.asset_class,
        "feature_names": manifest.feature_names,
        "feature_schema_hash": manifest.feature_schema_hash,
        "entry_threshold": manifest.hyperparams.get("entry_threshold", 0.0002),
        "weights_sha256": manifest.weights_sha256,
    }
    (bundle_dir / "feature_schema.json").write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")

    regime_payload = {
        "regime_metrics_1x": manifest.regime_metrics_1x,
        "regime_metrics_2x": manifest.regime_metrics_2x,
        "promotion_decision": manifest.promotion_decision,
    }
    (bundle_dir / "regime_metadata.json").write_text(json.dumps(regime_payload, indent=2), encoding="utf-8")

    report_payload = {
        "artifact_id": manifest.artifact_id,
        "stage": manifest.stage,
        "metrics_1x": manifest.metrics_1x,
        "metrics_2x": manifest.metrics_2x,
        "split_summary": manifest.split_summary,
        "dataset_sha256": manifest.dataset_sha256,
    }
    (bundle_dir / "backtest_report.json").write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    exported_files: dict[str, str] = {}
    weights_path = (artifact_dir / manifest.weights_file).resolve()
    if not weights_path.is_relative_to(artifact_dir.resolve()):
        raise ValueError("Weights path escaped artifact directory.")

    # Export TorchScript (.pt) & ONNX (.onnx) when real PyTorch weights are present
    parity_verified: dict[str, float] = {}
    portable_model: dict | None = None
    if weights_path.suffix == ".pt":
        import torch

        hp = manifest.hyperparams
        model = build_torch_mlp(
            in_dim=len(manifest.feature_names),
            hidden=hp["hidden"],
            act_name=hp["activation"],
            dropout=0.0,
        )
        # weights_only=True prevents arbitrary code execution during load
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        portable_model = _extract_portable_linear_or_mlp(weights_path, model=model)

        torch.manual_seed(0)
        sample_input = torch.randn(4, len(manifest.feature_names), dtype=torch.float32)
        with torch.no_grad():
            eager_out = model(sample_input)

        # TorchScript export + round-trip parity verification (1e-5 tolerance)
        traced = torch.jit.trace(model, sample_input)
        ts_path = bundle_dir / "agent_torchscript.pt"
        traced.save(str(ts_path))
        loaded_ts = torch.jit.load(str(ts_path), map_location="cpu")
        loaded_ts.eval()
        with torch.no_grad():
            ts_out = loaded_ts(sample_input)
        ts_max_diff = float((eager_out - ts_out).abs().max().item())
        if ts_max_diff > 1e-5:
            raise RuntimeError(f"TorchScript parity check failed: max diff {ts_max_diff:.3e} > 1e-5")
        parity_verified["torchscript_max_abs_diff"] = ts_max_diff
        exported_files["torchscript"] = ts_path.name

        # ONNX export + round-trip parity check when onnxruntime is installed
        onnx_path = bundle_dir / "agent.onnx"
        torch.onnx.export(
            model,
            sample_input[:1],
            str(onnx_path),
            input_names=["features"],
            output_names=["expected_net_return"],
            dynamic_axes={"features": {0: "batch"}, "expected_net_return": {0: "batch"}},
            opset_version=17,
        )
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            onnx_out = sess.run(None, {"features": sample_input.numpy()})[0]
            onnx_max_diff = float(abs(eager_out.numpy() - onnx_out).max())
            if onnx_max_diff > 1e-5:
                raise RuntimeError(f"ONNX parity check failed: max diff {onnx_max_diff:.3e} > 1e-5")
            parity_verified["onnx_max_abs_diff"] = onnx_max_diff
        except ImportError:
            pass
        exported_files["onnx"] = onnx_path.name
    else:
        # Preserve metadata checksum reference for stdlib/override verification bundles
        shutil.copy2(weights_path, bundle_dir / weights_path.name)
        exported_files["meta"] = weights_path.name
        portable_model = _extract_portable_linear_or_mlp(weights_path)

    primary_model_file = exported_files.get("onnx") or exported_files.get("torchscript") or exported_files.get("meta", manifest.weights_file)
    ttsky_manifest, ttsky_transfer = build_ttsky_transfer_payload(
        schema_payload=schema_payload,
        scaler_payload=scaler_payload,
        regime_payload=regime_payload,
        report_payload=report_payload,
        model_file=primary_model_file,
        portable_model=portable_model,
    )
    (bundle_dir / "ttsky_manifest.json").write_text(json.dumps(ttsky_manifest, indent=2), encoding="utf-8")
    (bundle_dir / "ttsky_transfer.json").write_text(json.dumps(ttsky_transfer, indent=2), encoding="utf-8")

    checksum_targets = [
        *exported_files.values(),
        "feature_schema.json",
        "regime_metadata.json",
        "backtest_report.json",
        "ttsky_manifest.json",
        "ttsky_transfer.json",
    ]
    if (bundle_dir / "scaler.json").exists():
        checksum_targets.append("scaler.json")

    bundle_manifest = {
        "artifact_id": manifest.artifact_id,
        "exported_files": exported_files,
        "parity_verified": parity_verified,
        "ttsky_manifest": "ttsky_manifest.json",
        "ttsky_transfer": "ttsky_transfer.json",
        "portable_model_ready": portable_model is not None,
        "checksums": {
            name: sha256_file(bundle_dir / name)
            for name in checksum_targets
        },
    }
    (bundle_dir / "bundle_manifest.json").write_text(json.dumps(bundle_manifest, indent=2), encoding="utf-8")
    return bundle_dir
