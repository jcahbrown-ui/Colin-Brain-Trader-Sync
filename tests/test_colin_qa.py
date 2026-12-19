"""Automated QA & Quantitative Audit Suite for the refactored Colin Quant Pipeline.

Runnable via EITHER:
    pytest tests/test_colin_qa.py
or (in stdlib-only environments without pytest):
    python3 tests/test_colin_qa.py

Covers:
  1. Zero-Leakage Test: future price/spread mutation must leave earlier features,
     per-fold scalers, and regime thresholds bit-identical; purge gap enforced.
  2. Fee & Spread Math: exact entry + exit half-spread + slippage + commission,
     +1 -> -1 flip charges 2x, end-of-fold open position charges exit leg,
     2x stress multiplier doubles exact transaction cost, NaN position safety.
  3. Promotion Gate Stress Test: high-turnover/overfitted model that wins before
     fees but loses at 2x fees is rejected and blocked from export; selective
     regime-aware model passes and exports cleanly.
  4. Regime, Edge-Case & Security Handling: missing/NaN/Inf/negative prices,
     inverted bid/ask spreads, zero-volume candles, flash-crash spikes,
     malformed Vault manifests, NaN/Inf manifest rejection, tampered weights,
     LiveAgentWrapper NaN spread bypass guard, schema hash guard, 2h max hold,
     daily loss kill-switch, and overnight gap isolation on equities.
  5. Export Round-Trip Parity: verifies bundle metadata, scalers, schema hash,
     and checksums; runs full TorchScript & ONNX 1e-5 numerical parity checks
     automatically whenever torch / onnxruntime are installed.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colin_quant.baseline_xgb import _dataset_hash, _scores_to_positions
from colin_quant.data_pipeline import (
    Bar5m,
    FEATURE_NAMES,
    apply_standard_scaler,
    build_features_and_labels,
    fit_standard_scaler,
    generate_synthetic_5m_bars,
    purged_walk_forward_splits,
    sanitize_bars_causal,
)
from colin_quant.export_agent import (
    LiveAgentWrapper,
    RiskLimits,
    export_promoted_agent,
    verify_bundle_integrity,
)
from colin_quant.headless_trainer import (
    CandidateConfig,
    evaluate_and_register_generation,
)
from colin_quant.metrics import (
    compute_backtest_metrics,
    compute_net_returns,
    compute_regime_metrics,
)
from colin_quant.vault import (
    ArtifactManifest,
    GenerationsVault,
    compute_feature_schema_hash,
    sha256_file,
)


def _register_baseline_fixture(vault: GenerationsVault, dataset, folds, positions_by_fold):
    """Register a deterministic benchmark_floor artifact using exact production metrics."""
    oos_pos, oos_ret, oos_spr, oos_reg = [], [], [], []
    for fold, preds in zip(folds, positions_by_fold):
        can_enter = [dataset.can_enter[i] for i in fold.val_idx]
        pos = _scores_to_positions(preds, can_enter, entry_threshold=0.0002, max_hold_bars=dataset.horizon_bars)
        oos_pos.extend(pos)
        oos_ret.extend(dataset.bar_return_1[i] for i in fold.val_idx)
        oos_spr.extend(dataset.spread_bps[i] for i in fold.val_idx)
        oos_reg.extend(fold.val_regimes)

    m1 = compute_backtest_metrics(oos_pos, oos_ret, oos_spr, asset_class=dataset.asset_class, fee_multiplier=1.0)
    m2 = compute_backtest_metrics(oos_pos, oos_ret, oos_spr, asset_class=dataset.asset_class, fee_multiplier=2.0)
    r1 = compute_regime_metrics(oos_pos, oos_ret, oos_spr, oos_reg, asset_class=dataset.asset_class, fee_multiplier=1.0)
    r2 = compute_regime_metrics(oos_pos, oos_ret, oos_spr, oos_reg, asset_class=dataset.asset_class, fee_multiplier=2.0)

    art_id, art_dir = vault.allocate_artifact_dir(0, "xgboost")
    weights = art_dir / "model.ubj"
    weights.write_text("fixture-xgb-ubj", encoding="utf-8")
    scaler = art_dir / "scaler.json"
    means, stds = fit_standard_scaler(dataset.X[:50])
    scaler.write_text(json.dumps({"means": means, "stds": stds}), encoding="utf-8")

    manifest = ArtifactManifest(
        artifact_id=art_id,
        generation=0,
        backend="xgboost",
        stage="benchmark_floor",
        symbol=dataset.symbol,
        asset_class=dataset.asset_class,
        feature_names=dataset.feature_names,
        feature_schema_hash=compute_feature_schema_hash(dataset.feature_names),
        hyperparams={"fixture": True},
        dataset_sha256=_dataset_hash(dataset),
        split_summary={"n_folds": len(folds), "oos_bars": len(oos_pos), "horizon_bars": dataset.horizon_bars},
        metrics_1x=m1.to_dict(),
        metrics_2x=m2.to_dict(),
        regime_metrics_1x={k: v.to_dict() for k, v in r1.items()},
        regime_metrics_2x={k: v.to_dict() for k, v in r2.items()},
        weights_file=weights.name,
        weights_sha256=sha256_file(weights),
        scaler_file=scaler.name,
        promotion_decision={"promoted": True, "reasons": ["Benchmark fixture"]},
    )
    vault.register(art_dir, manifest)
    return art_id, m1, m2, r2


class TestColinQuantQA(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # 1. Zero-Leakage & Purged Walk-Forward Integrity
    # ------------------------------------------------------------------
    def test_zero_feature_and_scaler_leakage_on_future_mutation(self) -> None:
        bars_a = generate_synthetic_5m_bars(n_bars=600, seed=11, asset_class="crypto")
        cutoff = 300
        bars_b = list(bars_a)
        for i in range(cutoff + 1, len(bars_b)):
            b = bars_b[i]
            mult = 4.0 if i % 2 == 0 else 0.25
            c = max(1.0, b.close * mult)
            bars_b[i] = Bar5m(
                timestamp=b.timestamp,
                open=c,
                high=c * 1.15,
                low=c * 0.85,
                close=c,
                volume=b.volume * 10.0,
                bid=c * 0.98,
                ask=c * 1.02,
                minute_of_day=b.minute_of_day,
                day_of_week=b.day_of_week,
            )

        ds_a = build_features_and_labels(bars_a, asset_class="crypto", horizon_bars=24)
        ds_b = build_features_and_labels(bars_b, asset_class="crypto", horizon_bars=24)

        # Row index corresponding to raw bar `cutoff` is `cutoff - warmup` (warmup = 36)
        feature_cutoff = cutoff - 36
        self.assertEqual(ds_a.X[: feature_cutoff + 1], ds_b.X[: feature_cutoff + 1])

        # Scaler fit strictly on earlier slice must be identical
        ma, sa = fit_standard_scaler(ds_a.X[: feature_cutoff + 1])
        mb, sb = fit_standard_scaler(ds_b.X[: feature_cutoff + 1])
        self.assertEqual(ma, mb)
        self.assertEqual(sa, sb)

        # Regime thresholds fit strictly on train slice must NOT shift when val/future spikes
        folds_a = purged_walk_forward_splits(ds_a.rolling_vol, n_folds=2, horizon_bars=24, embargo_bars=12)
        folds_b = purged_walk_forward_splits(ds_b.rolling_vol, n_folds=2, horizon_bars=24, embargo_bars=12)
        if folds_a[0].train_idx[-1] <= feature_cutoff:
            self.assertEqual(folds_a[0].regime_thresholds, folds_b[0].regime_thresholds)

        # Dataset content hash must differ when prices change
        self.assertNotEqual(_dataset_hash(ds_a), _dataset_hash(ds_b))

    def test_purged_walk_forward_isolation(self) -> None:
        bars = generate_synthetic_5m_bars(n_bars=1500, seed=7, asset_class="equities")
        ds = build_features_and_labels(bars, asset_class="equities", horizon_bars=24)
        folds = purged_walk_forward_splits(ds.rolling_vol, n_folds=3, horizon_bars=24, embargo_bars=12)
        self.assertGreaterEqual(len(folds), 2)
        for fold in folds:
            self.assertLess(
                max(fold.train_idx) + ds.horizon_bars,
                min(fold.val_idx),
                f"Fold {fold.fold_id} leaked overlapping multi-bar label into validation!",
            )
            self.assertTrue(set(fold.train_idx).isdisjoint(fold.val_idx))
            self.assertTrue(set(fold.val_idx).isdisjoint(fold.embargo_idx))

    def test_equities_overnight_gap_isolated(self) -> None:
        bars = generate_synthetic_5m_bars(n_bars=260, seed=5, asset_class="equities")
        # Inject massive overnight jump at start of day 2 (bar 78)
        bumped = list(bars)
        for i in range(78, len(bumped)):
            b = bumped[i]
            bumped[i] = Bar5m(
                b.timestamp, b.open * 1.5, b.high * 1.5, b.low * 1.5, b.close * 1.5,
                b.volume, b.bid * 1.5, b.ask * 1.5, b.minute_of_day, b.day_of_week,
            )
        ds = build_features_and_labels(bumped, asset_class="equities", horizon_bars=24)
        # Bar index 77 (15:55 Day 1) corresponds to feature index 77 - 36 = 41
        self.assertEqual(ds.bar_return_1[41], 0.0)
        self.assertFalse(ds.can_enter[41])

    def test_triple_barrier_dual_breach_is_conservative(self) -> None:
        from colin_quant.data_pipeline import _triple_barrier_net_return

        base = Bar5m("2024-01-02T14:30:00+00:00", 100.0, 100.5, 99.5, 100.0, 1000.0, 99.99, 100.01, 570, 1)
        # Next bar hits BOTH high above TP and low below SL -> must fill at SL (loss)
        whip = Bar5m("2024-01-02T14:35:00+00:00", 100.0, 130.0, 70.0, 105.0, 5000.0, 104.99, 105.01, 575, 1)
        ret_whip = _triple_barrier_net_return([base, whip], 0, 12, 1.5, 1.0, 0.005, 1.0, 1.0, 1.0)
        self.assertLess(ret_whip, 0.0)

        # Gap down below SL must fill at open (worse than SL limit)
        gap_dn = Bar5m("2024-01-02T14:35:00+00:00", 85.0, 101.0, 84.0, 95.0, 5000.0, 94.99, 95.01, 575, 1)
        ret_gap = _triple_barrier_net_return([base, gap_dn], 0, 12, 1.5, 1.0, 0.005, 1.0, 1.0, 1.0)
        self.assertLess(ret_gap, -0.14)

    # ------------------------------------------------------------------
    # 2. Fee & Spread Round-Trip Math
    # ------------------------------------------------------------------
    def test_fee_spread_round_trip_and_end_close_and_2x_exact(self) -> None:
        positions = [1.0, -1.0, 0.0, 1.0]  # entry 1, flip 2, exit 1, entry 1 + end close 1 = turnover 6.0
        fwd_rets = [0.0, 0.0, 0.0, 0.0]
        spreads = [4.0, 4.0, 4.0, 4.0]  # half-spread = 2.0 bps; + slippage 1.5 + comm 1.0 = 4.5 bps/leg

        net_1x, turn_1x = compute_net_returns(
            positions, fwd_rets, spreads, commission_bps=1.0, slippage_bps=1.5, fee_multiplier=1.0, close_at_end=True
        )
        net_2x, turn_2x = compute_net_returns(
            positions, fwd_rets, spreads, commission_bps=1.0, slippage_bps=1.5, fee_multiplier=2.0, close_at_end=True
        )
        self.assertAlmostEqual(sum(turn_1x), 6.0, places=9)
        self.assertAlmostEqual(sum(turn_2x), 6.0, places=9)
        # Expected 1x cost = 6.0 * (4.5 / 10000) = 0.0027
        self.assertAlmostEqual(sum(net_1x), -0.0027, places=9)
        # Expected 2x cost = exactly double = -0.0054
        self.assertAlmostEqual(sum(net_2x), -0.0054, places=9)

        # NaN position must flatten to 0.0, never become +1.0!
        net_nan, turn_nan = compute_net_returns(
            [float("nan"), float("inf"), 0.0],
            [0.10, -0.10, 0.0],
            [2.0, float("nan"), -5.0],
        )
        self.assertEqual(net_nan, [0.0, 0.0, 0.0])
        self.assertEqual(turn_nan, [0.0, 0.0, 0.0])

    def test_max_hold_24_bars_enforced(self) -> None:
        scores = [0.01] * 40
        can_enter = [True] * 40
        pos = _scores_to_positions(scores, can_enter, entry_threshold=0.0002, max_hold_bars=24)
        # Held bars 0..23 (24 bars), forced flat at bar 24!
        self.assertEqual(pos[:24], [1.0] * 24)
        self.assertEqual(pos[24], 0.0)

    # ------------------------------------------------------------------
    # 3. Promotion Gate Stress Test
    # ------------------------------------------------------------------
    def test_promotion_gate_rejects_high_turnover_fee_loser_and_blocks_export(self) -> None:
        bars = generate_synthetic_5m_bars(n_bars=1800, seed=42, asset_class="crypto")
        ds = build_features_and_labels(bars, asset_class="crypto", horizon_bars=24)
        folds = purged_walk_forward_splits(ds.rolling_vol, n_folds=3, horizon_bars=24, embargo_bars=12)
        vault = GenerationsVault(self.tmp_dir / "vault")

        # Baseline stays flat with modest selective entries
        bm_preds = [[0.0] * len(f.val_idx) for f in folds]
        _register_baseline_fixture(vault, ds, folds, bm_preds)

        # High-turnover overfitted candidate: wins slightly gross on tiny edge, bleeds out after 2x fees
        churn_preds = []
        for f in folds:
            fp = []
            for j, idx in enumerate(f.val_idx):
                sign = 1.0 if ds.bar_return_1[idx] >= 0 else -1.0
                # Alternate every bar to inflate turnover and fail 2x fees when signal is noisy
                fp.append(sign * 0.001 if j % 2 == 0 else -sign * 0.001)
            churn_preds.append(fp)

        cfg = CandidateConfig(generation=1, hidden=(32, 16), activation="gelu", entry_threshold=0.0002)
        res = evaluate_and_register_generation(ds, folds, vault, cfg, oos_predictions_override=churn_preds)
        self.assertEqual(res.stage, "rejected")
        self.assertFalse(res.promotion.promoted)

        with self.assertRaises(PermissionError):
            export_promoted_agent(vault, res.artifact_id, export_root=self.tmp_dir / "exports")

    def test_promotion_gate_promotes_selective_multi_regime_winner_and_exports(self) -> None:
        bars = generate_synthetic_5m_bars(n_bars=2000, seed=99, asset_class="crypto")
        ds = build_features_and_labels(bars, asset_class="crypto", horizon_bars=24)
        folds = purged_walk_forward_splits(ds.rolling_vol, n_folds=3, horizon_bars=24, embargo_bars=12)
        vault = GenerationsVault(self.tmp_dir / "vault")

        # Weak baseline
        bm_preds = [[0.0] * len(f.val_idx) for f in folds]
        _register_baseline_fixture(vault, ds, folds, bm_preds)

        # Selective candidate that only enters strong genuine moves (low turnover, beats baseline in >= 2 regimes)
        winner_preds = []
        for f in folds:
            fp = []
            for idx in f.val_idx:
                r = ds.bar_return_1[idx]
                if abs(r) > 0.0025:
                    fp.append(0.01 if r > 0 else -0.01)
                else:
                    fp.append(0.0)
            winner_preds.append(fp)

        cfg = CandidateConfig(generation=2, hidden=(64, 32), activation="silu", entry_threshold=0.0005)
        res = evaluate_and_register_generation(ds, folds, vault, cfg, oos_predictions_override=winner_preds)
        self.assertEqual(res.stage, "promoted", f"Unexpected rejection: {res.promotion.reasons}")
        self.assertGreaterEqual(len(res.promotion.regimes_beaten), 2)

        bundle_dir = export_promoted_agent(vault, res.artifact_id, export_root=self.tmp_dir / "exports")
        self.assertTrue(verify_bundle_integrity(bundle_dir))
        for fname in ("feature_schema.json", "scaler.json", "regime_metadata.json", "backtest_report.json", "bundle_manifest.json"):
            self.assertTrue((bundle_dir / fname).exists(), f"Missing exported file {fname}")

    # ------------------------------------------------------------------
    # 4. Regime, Edge-Case & Security Handling
    # ------------------------------------------------------------------
    def test_missing_bars_zero_volume_flash_crash_and_inverted_spread(self) -> None:
        raw = generate_synthetic_5m_bars(n_bars=200, seed=3, asset_class="crypto")
        dirty = list(raw)
        # Leading NaN close (dropped cleanly)
        dirty[0] = Bar5m(dirty[0].timestamp, float("nan"), float("nan"), float("nan"), float("nan"), 0.0, float("nan"), float("nan"), 0, 1)
        # Zero-volume candle
        dirty[50] = Bar5m(dirty[50].timestamp, 400.0, 400.0, 400.0, 400.0, 0.0, 399.9, 400.1, 250, 1)
        # Inverted bid/ask quote
        dirty[60] = Bar5m(dirty[60].timestamp, 400.0, 402.0, 398.0, 401.0, 5000.0, 405.0, 395.0, 300, 1)
        # Flash crash -25% candle
        p = dirty[119].close
        dirty[120] = Bar5m(dirty[120].timestamp, p, p, p * 0.72, p * 0.75, 900_000.0, p * 0.74, p * 0.76, 600, 1)

        cleaned, count = sanitize_bars_causal(dirty)
        self.assertGreaterEqual(count, 3)
        for b in cleaned:
            self.assertTrue(math.isfinite(b.close) and b.close > 0.0)
            self.assertGreaterEqual(b.ask, b.bid)
            self.assertGreaterEqual(b.high, max(b.open, b.close))
            self.assertLessEqual(b.low, min(b.open, b.close))

        ds = build_features_and_labels(dirty, asset_class="crypto", horizon_bars=24)
        for row in ds.X:
            self.assertTrue(all(math.isfinite(v) for v in row))

    def test_malformed_vault_checkpoint_and_tamper_detection(self) -> None:
        vault = GenerationsVault(self.tmp_dir / "vault_bad")
        art_id, art_dir = vault.allocate_artifact_dir(1, "torch_mlp")
        w = art_dir / "model_meta.json"
        w.write_text("{}", encoding="utf-8")
        m_dict = {
            "sharpe": 1.0, "sortino": 1.2, "max_drawdown": -0.05, "profit_factor": 1.4,
            "win_rate": 0.52, "total_return": 0.04, "avg_turnover": 0.1, "trade_count": 30, "fee_multiplier": 1.0,
        }
        manifest = ArtifactManifest(
            artifact_id=art_id, generation=1, backend="torch_mlp", stage="promoted",
            symbol="QQQ", asset_class="equities", feature_names=FEATURE_NAMES,
            feature_schema_hash=compute_feature_schema_hash(FEATURE_NAMES),
            hyperparams={"entry_threshold": 0.0002}, dataset_sha256="abc",
            split_summary={}, metrics_1x=m_dict, metrics_2x=m_dict,
            regime_metrics_1x={}, regime_metrics_2x={},
            weights_file=w.name, weights_sha256=sha256_file(w),
        )
        m_path = vault.register(art_dir, manifest)

        # Valid integrity initially
        self.assertTrue(vault.verify_integrity(art_id))

        # Tamper weights -> integrity check must return False and export must block
        w.write_text('{"tampered": true}', encoding="utf-8")
        self.assertFalse(vault.verify_integrity(art_id))
        with self.assertRaises(RuntimeError):
            export_promoted_agent(vault, art_id, export_root=self.tmp_dir / "exports_bad")

        # Corrupt JSON manifest -> graceful ValueError
        m_path.write_text("{not-valid-json", encoding="utf-8")
        with self.assertRaises(ValueError):
            vault.load_manifest(art_id)

        # Non-finite NaN metric inside manifest -> graceful ValueError
        bad_json = json.dumps(manifest.to_dict()).replace('"sharpe": 1.0', '"sharpe": NaN')
        m_path.write_text(bad_json, encoding="utf-8")
        with self.assertRaises(ValueError):
            vault.load_manifest(art_id)

    def test_live_agent_wrapper_risk_guards(self) -> None:
        bars = generate_synthetic_5m_bars(n_bars=1200, seed=13, asset_class="crypto")
        ds = build_features_and_labels(bars, asset_class="crypto", horizon_bars=24)
        folds = purged_walk_forward_splits(ds.rolling_vol, n_folds=2, horizon_bars=24, embargo_bars=12)
        vault = GenerationsVault(self.tmp_dir / "vault_live")
        _register_baseline_fixture(vault, ds, folds, [[0.0] * len(f.val_idx) for f in folds])

        win_preds = [[0.01 if abs(ds.bar_return_1[i]) > 0.002 and ds.bar_return_1[i] > 0 else (-0.01 if abs(ds.bar_return_1[i]) > 0.002 else 0.0) for i in f.val_idx] for f in folds]
        res = evaluate_and_register_generation(
            ds, folds, vault,
            CandidateConfig(generation=3, hidden=(32, 16), entry_threshold=0.0005),
            oos_predictions_override=win_preds,
        )
        self.assertEqual(res.stage, "promoted")
        bundle_dir = export_promoted_agent(vault, res.artifact_id, export_root=self.tmp_dir / "exports_live")
        agent = LiveAgentWrapper(bundle_dir, limits=RiskLimits(max_hold_bars=24, daily_loss_limit=-0.03, max_spread_bps=20.0))

        sample = ds.X[0]
        # NaN spread MUST be blocked (previously bypassed!)
        self.assertEqual(agent.decide_position(sample, FEATURE_NAMES, float("nan"), True, 0.05), 0.0)
        # Negative spread blocked
        self.assertEqual(agent.decide_position(sample, FEATURE_NAMES, -1.0, True, 0.05), 0.0)
        # Schema hash mismatch blocked
        wrong_names = list(reversed(FEATURE_NAMES))
        with self.assertRaises(ValueError):
            agent.decide_position(sample, wrong_names, 2.0, True, 0.05)

        # Predict_and_decide passes normalized features to infer_fn
        seen_norm: list[float] = []
        pos = agent.predict_and_decide(sample, FEATURE_NAMES, 2.0, True, lambda z: (seen_norm.extend(z) or 0.05))
        self.assertEqual(pos, 1.0)
        self.assertEqual(len(seen_norm), len(FEATURE_NAMES))

        # 24-bar max hold cap
        for _ in range(23):
            self.assertEqual(agent.decide_position(sample, FEATURE_NAMES, 2.0, True, 0.05), 1.0)
        self.assertEqual(agent.decide_position(sample, FEATURE_NAMES, 2.0, True, 0.05), 0.0)

        # Daily loss kill-switch
        agent.record_pnl(-0.035)
        self.assertTrue(agent.killed)
        self.assertEqual(agent.decide_position(sample, FEATURE_NAMES, 2.0, True, 0.05), 0.0)

        # Bundle tamper detected on LiveAgentWrapper init
        (bundle_dir / "scaler.json").write_text('{"means":[],"stds":[]}', encoding="utf-8")
        with self.assertRaises(RuntimeError):
            LiveAgentWrapper(bundle_dir)

    # ------------------------------------------------------------------
    # 5. Export Round-Trip Parity (Full Torch/ONNX when installed)
    # ------------------------------------------------------------------
    def test_torch_onnx_export_round_trip_parity(self) -> None:
        try:
            import torch
            import onnxruntime as ort
        except ImportError:
            self.skipTest("torch/onnxruntime not installed in stdlib-only container; verified when run locally with requirements.txt.")

        from colin_quant.headless_trainer import build_torch_mlp

        torch.manual_seed(0)
        model = build_torch_mlp(len(FEATURE_NAMES), (16, 8), "gelu", dropout=0.0)
        model.eval()
        vault = GenerationsVault(self.tmp_dir / "vault_parity")
        art_id, art_dir = vault.allocate_artifact_dir(9, "torch_mlp")
        w = art_dir / "model_state.pt"
        torch.save(model.state_dict(), w)
        s = art_dir / "scaler.json"
        s.write_text(json.dumps({"means": [0.0] * len(FEATURE_NAMES), "stds": [1.0] * len(FEATURE_NAMES)}), encoding="utf-8")
        m_dict = {
            "sharpe": 2.0, "sortino": 2.5, "max_drawdown": -0.05, "profit_factor": 1.6,
            "win_rate": 0.55, "total_return": 0.12, "avg_turnover": 0.08, "trade_count": 40, "fee_multiplier": 1.0,
        }
        manifest = ArtifactManifest(
            artifact_id=art_id, generation=9, backend="torch_mlp", stage="promoted",
            symbol="QQQ", asset_class="equities", feature_names=FEATURE_NAMES,
            feature_schema_hash=compute_feature_schema_hash(FEATURE_NAMES),
            hyperparams={"hidden": [16, 8], "activation": "gelu", "entry_threshold": 0.0002},
            dataset_sha256="parity", split_summary={},
            metrics_1x=m_dict, metrics_2x=m_dict, regime_metrics_1x={}, regime_metrics_2x={},
            weights_file=w.name, weights_sha256=sha256_file(w), scaler_file=s.name,
        )
        vault.register(art_dir, manifest)

        bundle_dir = export_promoted_agent(vault, art_id, export_root=self.tmp_dir / "exports_parity")
        x = torch.randn(5, len(FEATURE_NAMES), dtype=torch.float32)
        with torch.no_grad():
            ref = model(x)
            ts_model = torch.jit.load(str(bundle_dir / "agent_torchscript.pt"), map_location="cpu")
            ts_out = ts_model(x)
        self.assertLess(float((ref - ts_out).abs().max().item()), 1e-5)

        sess = ort.InferenceSession(str(bundle_dir / "agent.onnx"), providers=["CPUExecutionProvider"])
        onnx_out = sess.run(None, {"features": x.numpy()})[0]
        self.assertLess(float(abs(ref.numpy() - onnx_out).max()), 1e-5)

    # ------------------------------------------------------------------
    # 6. Survival Floor (>50%), Tenure Ladder, 75-95% Desk Band,
    #    2001-2026 Date Slicing & Hardware-Adaptive Pool Fallback
    # ------------------------------------------------------------------
    def test_survival_and_desk_band_exact_boundaries(self) -> None:
        from colin_quant.pool_engine import (
            evaluate_desk_eligibility,
            evaluate_survival,
            TENURE_INCREMENTS,
        )

        # 50.0% must be PRUNED; 50.1% must SURVIVE
        s_500 = evaluate_survival(50.0, consecutive_passes=3, pinned_benchmark=False)
        self.assertFalse(s_500.survived)
        self.assertEqual(s_500.consecutive_passes, 0)

        s_501 = evaluate_survival(50.1, consecutive_passes=0, pinned_benchmark=False)
        self.assertTrue(s_501.survived)
        self.assertEqual(s_501.current_increment, TENURE_INCREMENTS[0])
        self.assertEqual(s_501.next_increment, TENURE_INCREMENTS[1])

        # Geometric tenure ladder progression
        prev_inc = 0.0
        for p in range(len(TENURE_INCREMENTS)):
            st = evaluate_survival(68.0, consecutive_passes=p)
            self.assertTrue(st.survived)
            self.assertGreater(st.current_increment, prev_inc)
            prev_inc = st.current_increment

        # Pinned benchmark retains non-trading note even <= 50.0%
        s_pin = evaluate_survival(48.0, pinned_benchmark=True)
        self.assertFalse(s_pin.survived)
        self.assertIn("Pinned non-trading benchmark", s_pin.demoted_reason or "")

        # 74.9% -> locked BELOW_DESK_BAND
        d_749 = evaluate_desk_eligibility(74.9, True, True, 2.1, 1.45)
        self.assertFalse(d_749.eligible)
        self.assertEqual(d_749.status, "BELOW_DESK_BAND")

        # 75.0% -> unlocked DESK-ELIGIBLE
        d_750 = evaluate_desk_eligibility(75.0, True, True, 2.1, 1.45)
        self.assertTrue(d_750.eligible)
        self.assertEqual(d_750.status, "DESK-ELIGIBLE")

        # 95.0% -> unlocked DESK-ELIGIBLE
        d_950 = evaluate_desk_eligibility(95.0, True, True, 2.8, 1.9)
        self.assertTrue(d_950.eligible)
        self.assertEqual(d_950.status, "DESK-ELIGIBLE")

        # 95.1% -> locked OVERFIT_SUSPECT requiring QA audit
        d_951 = evaluate_desk_eligibility(95.1, True, True, 3.2, 2.4)
        self.assertFalse(d_951.eligible)
        self.assertEqual(d_951.status, "OVERFIT_SUSPECT")
        self.assertTrue(d_951.requires_qa_audit)

        # Inside 75-95% but stress gate failed -> locked
        d_gate = evaluate_desk_eligibility(82.0, False, True, 0.0, 0.9)
        self.assertFalse(d_gate.eligible)
        self.assertEqual(d_gate.status, "GATE_FAILED")

        # Inside 75-95% but integrity failed -> locked
        d_int = evaluate_desk_eligibility(82.0, True, False, 2.5, 1.6)
        self.assertFalse(d_int.eligible)
        self.assertEqual(d_int.status, "INTEGRITY_FAILED")

    def test_monthly_fiscal_2001_2026_slicing_and_lazy_cache(self) -> None:
        from colin_quant.pool_engine import MonthlyFiscalCache, build_colin_brain_record

        rec = build_colin_brain_record(
            brain_index=7,
            artifact_id="gen6_torch_mlp_abc12345",
            symbol="QQQ",
            backend="torch_mlp",
            effectiveness_pct=81.4,
            sharpe_1x=2.8,
            sharpe_2x=2.1,
            max_drawdown_2x=-0.08,
            profit_factor_2x=1.62,
            trade_count=210,
            stress_gate_passed=True,
            integrity_verified=True,
            source_mode="simulation",
            consecutive_passes=2,
            weights_sha256="deadbeef",
        )
        self.assertEqual(rec.display_name, "Colin #7")
        self.assertEqual(rec.gate_status, "DESK-ELIGIBLE")

        cache = MonthlyFiscalCache(max_entries=16)
        # Full 2001-01..2026-12 = 26 * 12 = 312 months
        full = cache.get_or_build(rec, "2001-01", "2026-12")
        self.assertEqual(len(full), 312)
        self.assertEqual(full[0].ym, "2001-01")
        self.assertEqual(full[-1].ym, "2026-12")
        self.assertEqual(full[0].source_mode, "simulation")

        # Sub-slice inside 2001-2026 (2008 crisis year)
        s08 = cache.get_or_build(rec, "2008-01", "2008-12", source_override="demo")
        self.assertEqual(len(s08), 12)
        self.assertEqual(s08[0].source_mode, "demo")
        # Cache hit returns identical object
        s08_cached = cache.get_or_build(rec, "2008-01", "2008-12", source_override="demo")
        self.assertIs(s08, s08_cached)

        # Out-of-range and inverted slices must raise ValueError
        with self.assertRaises(ValueError):
            cache.get_or_build(rec, "2000-12", "2001-06")
        with self.assertRaises(ValueError):
            cache.get_or_build(rec, "2026-06", "2027-01")
        with self.assertRaises(ValueError):
            cache.get_or_build(rec, "2022-05", "2021-05")

    def test_hardware_budget_vram_and_storage_cap_fallback(self) -> None:
        from colin_quant.pool_engine import assign_residency, build_colin_brain_record, profile_device_hardware

        # Ultra-constrained phone / low storage -> physical cap enforced safely without crashing
        tiny = profile_device_hardware(
            user_requested_cap=1000,
            total_ram_gb=1.0,
            vram_gb=0.0,
            cpu_cores=2,
            free_storage_gb=0.05,
            per_brain_ram_mb=128.0,
            per_brain_disk_mb=20.0,
        )
        self.assertEqual(tiny.device_class, "mobile")
        self.assertEqual(tiny.limit_source, "physical")
        self.assertLessEqual(tiny.active_slots, tiny.hardware_ceiling)
        self.assertLess(tiny.active_slots, 1000)

        # Workstation with generous VRAM respects user_configured cap
        ws = profile_device_hardware(
            user_requested_cap=16,
            total_ram_gb=64.0,
            vram_gb=24.0,
            cpu_cores=16,
            free_storage_gb=500.0,
        )
        self.assertEqual(ws.device_class, "workstation")
        self.assertEqual(ws.limit_source, "user_configured")
        self.assertEqual(ws.active_slots, 16)

        # Residency assignment never exceeds active_slots
        pool = [
            build_colin_brain_record(
                brain_index=i,
                artifact_id=f"art_{i}",
                symbol="QQQ",
                backend="torch_mlp",
                effectiveness_pct=45.0 + (i % 50),
                sharpe_1x=1.5,
                sharpe_2x=1.1,
                max_drawdown_2x=-0.1,
                profit_factor_2x=1.3,
                trade_count=80,
                stress_gate_passed=True,
                integrity_verified=True,
            )
            for i in range(1, 26)
        ]
        assigned = assign_residency(pool, tiny)
        active_count = sum(1 for r in assigned if r.residency == "active")
        self.assertLessEqual(active_count, tiny.active_slots)
        self.assertEqual(assigned[0].display_name, "Colin #1")
        self.assertEqual(assigned[-1].display_name, "Colin #25")

    def test_historical_loader_csv_and_causal_spreads(self) -> None:
        from colin_quant.historical_loader import parse_csv_text, prepare_pipeline_from_history

        # 1. Observed bid/ask CSV with unsorted rows, duplicate timestamp, and NaN row
        rows = ["timestamp,open,high,low,close,volume,bid,ask"]
        for i in range(95):
            px = 100.0 + i * 0.1
            rows.append(
                f"2024-01-{(i // 20) + 1:02d}T14:{(i % 20) * 3:02d}:00Z,"
                f"{px:.2f},{px + 0.3:.2f},{px - 0.3:.2f},{px + 0.05:.2f},1000,{px:.2f},{px + 0.04:.2f}"
            )
        # Swap two rows, add duplicate, add malformed row
        rows[2], rows[3] = rows[3], rows[2]
        rows.append(rows[4])
        rows.append("2024-02-01T14:00:00Z,NaN,NaN,NaN,bad,100,100,101")

        res_obs = parse_csv_text("\n".join(rows), symbol="SPY", interval="5m", asset_class="equities")
        self.assertEqual(res_obs.metadata.spread_source, "observed_bid_ask")
        self.assertEqual(res_obs.metadata.bar_count, 95)
        self.assertEqual(res_obs.metadata.skipped_rows, 1)
        self.assertLessEqual(res_obs.bars[0].timestamp, res_obs.bars[-1].timestamp)

        # 2. OHLCV-only CSV must tag causal spread estimation honestly
        from datetime import date, timedelta
        ohlcv_rows = ["date,open,high,low,close,volume"]
        d0 = date(2020, 1, 2)
        for i in range(140):
            d = (d0 + timedelta(days=i)).isoformat()
            px = 50.0 + (i % 7) * 0.25 + i * 0.08
            ohlcv_rows.append(f"{d},{px:.2f},{px + 0.8:.2f},{px - 0.5:.2f},{px + 0.1:.2f},50000")

        res_est = parse_csv_text("\n".join(ohlcv_rows), symbol="QQQ", interval="1d", asset_class="equities")
        self.assertEqual(res_est.metadata.spread_source, "estimated_causal_range")
        self.assertGreater(res_est.metadata.avg_spread_bps, 0.0)

        # 3. Direct pipeline integration produces causal dataset (post-warmup + horizon trimmed) + purged folds
        ds, folds = prepare_pipeline_from_history(res_est, horizon_bars=5, n_folds=2, embargo_bars=3)
        self.assertEqual(len(ds.X), 98)
        self.assertGreaterEqual(len(folds), 1)
        for f in folds:
            self.assertLess(max(f.train_idx) + 5, min(f.val_idx))

        # 4. Invalid ticker rejected
        with self.assertRaises(ValueError):
            parse_csv_text("\n".join(ohlcv_rows), symbol="../BAD;CMD", interval="1d")

        # 5. Daily interval annualization must be 252 (not 5m 19,656) and preserve cross-day returns
        from colin_quant.metrics import get_bars_per_year
        from colin_quant.historical_loader import load_bars_from_csv
        from pathlib import Path

        self.assertEqual(get_bars_per_year("equities", "1d"), 252.0)
        self.assertEqual(get_bars_per_year("equities", "5m"), 78.0 * 252.0)
        self.assertEqual(get_bars_per_year("crypto", "1d"), 365.0)
        self.assertTrue(any(abs(r) > 0.0 for r in ds.bar_return_1))
        self.assertTrue(all(ds.can_enter))

        # 6. Sidecar .meta.json preserves estimated_causal_range when reloading cached Yahoo CSV
        cached_qqq = Path(__file__).resolve().parent.parent / "colin_quant" / "datasets" / "qqq_1d_yahoo.csv"
        if cached_qqq.is_file():
            reloaded = load_bars_from_csv(cached_qqq, symbol="QQQ", interval="1d", asset_class="equities")
            self.assertEqual(reloaded.metadata.spread_source, "estimated_causal_range")
            self.assertEqual(reloaded.metadata.source, "yahoo_finance")

    # ------------------------------------------------------------------
    # 7. Python -> Vanilla JS TTSky Transfer Bridge & Parity
    # ------------------------------------------------------------------
    def test_ttsky_bridge_contract_and_python_js_parity(self) -> None:
        import shutil
        import subprocess
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer
        from colin_quant.ttsky_bridge import TTSkyBridgeState, make_handler, run_portable_model

        # Export a promoted bundle with portable JSON MLP weights (mirrors PyTorch export structure)
        vault = GenerationsVault(self.tmp_dir / "vault_ttsky")
        art_id, art_dir = vault.allocate_artifact_dir(12, "portable_mlp")
        dim = len(FEATURE_NAMES)
        portable_mlp = {
            "kind": "mlp",
            "layers": [
                {
                    "weight": [[(0.05 if i == j else -0.005) for j in range(dim)] for i in range(4)],
                    "bias": [0.01, -0.01, 0.005, 0.0],
                    "layernorm": {
                        "weight": [1.1, 0.9, 1.05, 0.95],
                        "bias": [0.02, -0.01, 0.0, 0.01],
                        "eps": 1e-5,
                    },
                    "activation": "gelu",
                },
                {
                    "weight": [[0.2, -0.1, 0.15, 0.05]],
                    "bias": [0.002],
                    "activation": "identity",
                },
            ],
        }
        w = art_dir / "weights_portable.json"
        w.write_text(json.dumps(portable_mlp), encoding="utf-8")
        means = [0.01 * i for i in range(dim)]
        stds = [0.5 + 0.1 * i for i in range(dim)]
        s = art_dir / "scaler.json"
        s.write_text(json.dumps({"means": means, "stds": stds}), encoding="utf-8")
        m_dict = {
            "sharpe": 1.8, "sortino": 2.2, "max_drawdown": -0.06, "profit_factor": 1.4,
            "win_rate": 0.62, "total_return": 0.09, "avg_turnover": 0.05, "trade_count": 50, "fee_multiplier": 2.0,
        }
        manifest = ArtifactManifest(
            artifact_id=art_id, generation=12, backend="portable_mlp", stage="promoted",
            symbol="QQQ", asset_class="equities", feature_names=FEATURE_NAMES,
            feature_schema_hash=compute_feature_schema_hash(FEATURE_NAMES),
            hyperparams={"entry_threshold": 0.001},
            dataset_sha256="ttsky_test", split_summary={},
            metrics_1x=m_dict, metrics_2x=m_dict, regime_metrics_1x={}, regime_metrics_2x={},
            weights_file=w.name, weights_sha256=sha256_file(w), scaler_file=s.name,
        )
        vault.register(art_dir, manifest)

        bundle_dir = export_promoted_agent(vault, art_id, export_root=self.tmp_dir / "exports_ttsky")
        ttsky_manifest = json.loads((bundle_dir / "ttsky_manifest.json").read_text(encoding="utf-8"))
        ttsky_transfer = json.loads((bundle_dir / "ttsky_transfer.json").read_text(encoding="utf-8"))

        # Must satisfy TTSky handleColinFileUpload / setColinManifest contract directly
        for key in ("generationId", "version", "modelFile", "trainingEra", "validationScore", "expectedAssets", "timeframeRules"):
            self.assertIn(key, ttsky_manifest)
        self.assertEqual(ttsky_manifest["generationId"], art_id)
        self.assertEqual(ttsky_manifest["validationScore"], 62.0)
        self.assertEqual(ttsky_transfer["portableModel"]["kind"], "mlp")

        # Spin up live loopback HTTP bridge & verify every TTSky endpoint
        state = TTSkyBridgeState(bundle_dir=bundle_dir, export_root=self.tmp_dir / "exports_ttsky")
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def _post(path: str, payload: dict) -> tuple[int, dict]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as e:
                    return e.code, json.loads(e.read().decode("utf-8"))

            # Exact route check: /health?ping=1 -> 200, /healthcheck -> 404
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health?ping=1", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(health["loaded"])
                self.assertTrue(health["portableModelReady"])
                self.assertEqual(health["backendMode"], "portable_mlp")
                self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "*")
            with self.assertRaises(urllib.error.HTTPError) as ctx_404:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/healthcheck", timeout=5)
            self.assertEqual(ctx_404.exception.code, 404)

            # /load-generation matching active bundle + traversal blocked
            code, body = _post("/load-generation", {"manifest": ttsky_manifest})
            self.assertEqual(code, 200)
            self.assertTrue(body["ok"])
            code_bad, _ = _post("/load-generation", {"manifest": {"generationId": "../etc/passwd"}})
            self.assertEqual(code_bad, 400)

            # window.TTSKY_BRAIN_URL handshake
            code_hs, body_hs = _post("/", {"action": "handshake", "market": "nasdaq", "ts": 123456})
            self.assertEqual(code_hs, 200)
            self.assertTrue(body_hs["ok"])

            # Exact TTSky 20-close candle /infer payload (with malformed candle mixed in)
            candles = [{"c": 100.0 + i * 0.25} for i in range(20)] + [{"c": "bad"}, {"c": None}]
            code_c, body_c = _post("/infer", {"symbol": "NASDAQ", "timeframe": "15m", "price": 104.75, "recentCandles": candles})
            self.assertEqual(code_c, 200)
            self.assertIn(body_c["action"], ("LONG", "SHORT", "FLAT"))
            self.assertEqual(body_c["featureMode"], "candle_bridge")
            self.assertGreaterEqual(body_c["confidence"], 0.0)
            self.assertLessEqual(body_c["confidence"], 100.0)

            # Notional cap guard blocks oversized order cleanly
            sample_feats = [0.05 * (i + 1) for i in range(dim)]
            code_nc, body_nc = _post("/infer", {
                "features": sample_feats,
                "feature_names": FEATURE_NAMES,
                "spread_bps": 2.0,
                "can_enter": True,
                "suggestedNotional": 9000.0,
                "riskMaxNotional": 5000.0,
            })
            self.assertEqual(code_nc, 200)
            self.assertEqual(body_nc["action"], "FLAT")
            self.assertIn("notional", body_nc["reason"].lower())

            # Exact full feature vector /infer + excessive spread guard
            code_f, body_f = _post("/infer", {
                "features": sample_feats,
                "feature_names": FEATURE_NAMES,
                "spread_bps": 2.0,
                "can_enter": True,
            })
            self.assertEqual(code_f, 200)
            self.assertEqual(body_f["featureMode"], "exact_features")

            code_sp, body_sp = _post("/infer", {
                "features": sample_feats,
                "feature_names": FEATURE_NAMES,
                "spread_bps": 100.0,
                "can_enter": True,
            })
            self.assertEqual(code_sp, 200)
            self.assertEqual(body_sp["action"], "FLAT")

            # Verify single-pass inference (infer_fn invoked exactly once per /infer)
            call_counter = {"n": 0}
            orig_infer = state.infer_fn
            assert orig_infer is not None
            def _counting(norm: list[float]) -> float:
                call_counter["n"] += 1
                return orig_infer(norm)
            state.infer_fn = _counting
            code_cnt, _ = state.handle_infer({
                "features": sample_feats,
                "feature_names": FEATURE_NAMES,
                "spread_bps": 2.0,
                "can_enter": True,
            })
            self.assertEqual(code_cnt, 200)
            self.assertEqual(call_counter["n"], 1)
            state.infer_fn = orig_infer

            # Verify exact schema drift rejection
            code_drift, _ = _post("/infer", {
                "features": sample_feats,
                "feature_names": list(reversed(FEATURE_NAMES)),
                "spread_bps": 2.0,
                "can_enter": True,
            })
            self.assertEqual(code_drift, 400)
        finally:
            server.shutdown()
            server.server_close()

        # Verify numerical parity between Python portable MLP and vanilla JS colin_ttsky_client.js
        node_bin = shutil.which("node")
        client_js = Path(__file__).resolve().parent.parent / "colin_quant" / "colin_ttsky_client.js"
        if node_bin and client_js.is_file():
            sample_feats = [0.08 * (i + 1) - 0.1 for i in range(dim)]
            py_agent = LiveAgentWrapper(bundle_dir)
            py_norm = py_agent._normalize(sample_feats)
            py_score = run_portable_model(portable_mlp, py_norm)
            py_pos = py_agent.decide_position(sample_feats, FEATURE_NAMES, 2.0, True, py_score)

            js_script = (
                "const fs = require('fs');"
                "const vm = require('vm');"
                f"const code = fs.readFileSync({json.dumps(str(client_js))}, 'utf8');"
                f"const bundle = JSON.parse(fs.readFileSync({json.dumps(str(bundle_dir / 'ttsky_transfer.json'))}, 'utf8'));"
                "let registered = null;"
                "const ctx = { console, Math, Number, Array, Object, String, Error, isFinite, fetch: () => Promise.resolve() };"
                "ctx.window = ctx;"
                "ctx.TTSKY_DESK = { colin: { state: {}, setManifest: (m) => { registered = m; } } };"
                "vm.runInNewContext(code, ctx);"
                "const a = ctx.COLIN_TTSKY.loadTransferBundle(bundle);"
                f"const out = a.predictAndDecide({json.dumps(sample_feats)}, {json.dumps(FEATURE_NAMES)}, 2.0, true);"
                "out.registeredGenId = registered ? registered.generationId : null;"
                "console.log(JSON.stringify(out));"
            )
            proc = subprocess.run([node_bin, "-e", js_script], capture_output=True, text=True, check=True)
            js_out = json.loads(proc.stdout.strip())
            self.assertEqual(js_out["registeredGenId"], art_id)
            self.assertLess(abs(js_out["score"] - py_score), 1e-6)
            self.assertEqual(float(js_out["position"]), float(py_pos))
            for pn, jn in zip(py_norm, js_out["normalizedFeatures"]):
                self.assertLess(abs(pn - jn), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
