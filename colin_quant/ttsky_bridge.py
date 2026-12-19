"""Stdlib-only Python HTTP bridge connecting exported Colin generations to TTSky.

Matches the exact contract in:
  public/assets/aistudio/ttsky_scalp_city_standalone_65f2d8c3.html
    - Runner URL endpoints:
        POST /load-generation   { manifest: { generationId, version, modelFile, ... } }
        POST /infer             { symbol, timeframe, price, recentCandles, ... }
                                -> { action: "LONG"|"SHORT"|"FLAT", confidence: 0-100, latencyMs, ... }
    - External brain URL endpoint (window.TTSKY_BRAIN_URL):
        POST /                  { action: "handshake", market, ts }
        POST /                  { event, market, deskState }
    - Diagnostics:
        GET  /health
        GET  /contract

Usage:
  python3 -m colin_quant.ttsky_bridge --bundle exported_agents/<artifact_id> --port 8787
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from colin_quant.export_agent import LiveAgentWrapper, RiskLimits


def _activate(x: float, name: str) -> float:
    key = (name or "identity").lower()
    if key == "relu":
        return x if x > 0.0 else 0.0
    if key == "tanh":
        return math.tanh(x)
    if key == "sigmoid":
        c = max(-60.0, min(60.0, x))
        return 1.0 / (1.0 + math.exp(-c))
    if key in ("silu", "swish"):
        c = max(-60.0, min(60.0, x))
        return x / (1.0 + math.exp(-c))
    if key == "gelu":
        # Exact PyTorch nn.GELU(approximate='none') using math.erf
        return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))
    if key == "gelu_tanh":
        # Matches PyTorch nn.GELU(approximate='tanh')
        return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))
    return x


def _apply_layernorm(vec: list[float], ln: dict[str, Any] | None) -> list[float]:
    if not isinstance(ln, dict) or not vec:
        return vec
    eps = float(ln.get("eps", 1e-5))
    mean = sum(vec) / len(vec)
    var = sum((v - mean) ** 2 for v in vec) / len(vec)
    inv_std = 1.0 / math.sqrt(max(var, 0.0) + max(eps, 0.0))
    gamma = ln.get("weight")
    beta = ln.get("bias")
    out: list[float] = []
    for i, v in enumerate(vec):
        g = float(gamma[i]) if isinstance(gamma, list) and i < len(gamma) else 1.0
        b = float(beta[i]) if isinstance(beta, list) and i < len(beta) else 0.0
        out.append(((v - mean) * inv_std) * g + b)
    return out


def run_portable_model(portable_model: dict[str, Any], norm_features: list[float]) -> float:
    """Execute a plain-JSON linear or MLP (+ optional LayerNorm) forward pass using stdlib only."""
    kind = portable_model.get("kind")
    if kind == "linear":
        weights = portable_model.get("weights", [])
        if len(weights) != len(norm_features):
            raise ValueError(f"Linear weight dimension mismatch: {len(weights)} vs {len(norm_features)}")
        total = float(portable_model.get("bias", 0.0))
        for w, x in zip(weights, norm_features):
            wf = float(w)
            if not math.isfinite(wf):
                raise ValueError("Non-finite linear weight encountered.")
            total += wf * float(x)
        return total

    if kind == "mlp":
        layers = portable_model.get("layers", [])
        if not layers:
            raise ValueError("MLP layers list is empty.")
        vec = [float(v) for v in norm_features]
        for idx, layer in enumerate(layers):
            weight = layer.get("weight", [])
            bias = layer.get("bias", [])
            act = str(layer.get("activation", "identity"))
            pre_act: list[float] = []
            for r, row in enumerate(weight):
                if len(row) != len(vec):
                    raise ValueError(f"Layer {idx} row {r} dim mismatch: {len(row)} vs {len(vec)}")
                acc = float(bias[r]) if r < len(bias) else 0.0
                for w, x in zip(row, vec):
                    wf = float(w)
                    if not math.isfinite(wf):
                        raise ValueError(f"Non-finite weight at layer {idx}, row {r}.")
                    acc += wf * x
                pre_act.append(acc)
            normed = _apply_layernorm(pre_act, layer.get("layernorm"))
            vec = [_activate(v, act) for v in normed]
        return vec[0] if vec else 0.0

    raise ValueError(f"Unsupported portableModel kind: {kind!r}")


def _build_infer_fn(bundle_dir: Path, transfer: dict[str, Any]) -> tuple[Callable[[list[float]], float] | None, str]:
    """Select the highest-fidelity available runtime backend inside the bundle."""
    portable = transfer.get("portableModel")
    if isinstance(portable, dict) and portable.get("kind") in ("linear", "mlp"):
        return (lambda norm: run_portable_model(portable, norm)), f"portable_{portable['kind']}"

    onnx_path = bundle_dir / "agent.onnx"
    if onnx_path.is_file():
        try:
            import onnxruntime as ort  # type: ignore

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

            def _onnx_infer(norm: list[float]) -> float:
                out = sess.run(None, {"features": [norm]})[0]
                return float(out[0][0] if hasattr(out[0], "__len__") else out[0])

            return _onnx_infer, "onnxruntime"
        except ImportError:
            pass

    ts_path = bundle_dir / "agent_torchscript.pt"
    if ts_path.is_file():
        try:
            import torch  # type: ignore

            ts_model = torch.jit.load(str(ts_path), map_location="cpu")
            ts_model.eval()

            def _ts_infer(norm: list[float]) -> float:
                t = torch.tensor([norm], dtype=torch.float32)
                with torch.no_grad():
                    return float(ts_model(t).squeeze().item())

            return _ts_infer, "torchscript"
        except ImportError:
            pass

    return None, "metadata_only"


def _compute_rsi_14(closes: list[float]) -> float:
    if len(closes) < 15:
        return 50.0
    window = closes[-15:]
    gains = 0.0
    losses = 0.0
    for i in range(1, len(window)):
        delta = window[i] - window[i - 1]
        if delta > 0.0:
            gains += delta
        else:
            losses += -delta
    avg_gain = gains / 14.0
    avg_loss = losses / 14.0
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 0.0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _causal_close_only_features(closes: list[float], feature_names: list[str]) -> list[float]:
    """Map TTSky's close-only candle slice into exact causal inputs matching FEATURE_NAMES."""
    if len(closes) < 2:
        return [0.0] * len(feature_names)
    rets = [math.log(max(closes[i], 1e-9) / max(closes[i - 1], 1e-9)) for i in range(1, len(closes))]

    def _sum_tail(k: int) -> float:
        return sum(rets[-k:]) if len(rets) >= k else sum(rets)

    def _std_tail(k: int) -> float:
        sl = rets[-k:]
        if len(sl) < 2:
            return 0.0
        m = sum(sl) / len(sl)
        return math.sqrt(sum((v - m) ** 2 for v in sl) / len(sl))

    r1 = rets[-1]
    r3 = _sum_tail(3)
    r6 = _sum_tail(6)
    r12 = _sum_tail(12)
    v12 = _std_tail(12)
    v36 = _std_tail(36)
    rsi14 = _compute_rsi_14(closes)

    out: list[float] = []
    for name in feature_names:
        low = name.lower()
        if low == "ret_1":
            out.append(r1)
        elif low == "ret_3":
            out.append(r3)
        elif low == "ret_6":
            out.append(r6)
        elif low == "ret_12":
            out.append(r12)
        elif low == "vol_12":
            out.append(v12)
        elif low == "vol_36":
            out.append(v36)
        elif low == "rsi_14":
            out.append(rsi14)
        else:
            out.append(0.0)
    return out


def _safe_float(val: Any) -> float | None:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


class TTSkyBridgeState:
    """Thread-safe container holding the active verified Colin bundle & risk wrapper."""

    def __init__(self, bundle_dir: Path | str | None = None, export_root: Path | str = "exported_agents"):
        self.lock = threading.Lock()
        self.export_root = Path(export_root).resolve()
        self.bundle_dir: Path | None = None
        self.agent: LiveAgentWrapper | None = None
        self.transfer: dict[str, Any] = {}
        self.manifest: dict[str, Any] = {}
        self.infer_fn: Callable[[list[float]], float] | None = None
        self.backend_mode: str = "unloaded"
        if bundle_dir is not None:
            self.load_bundle(bundle_dir)

    def _health_unlocked(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "colin-ttsky-bridge",
            "contract": "ttsky-v1.2-colin",
            "loaded": self.agent is not None,
            "generationId": self.manifest.get("generationId"),
            "artifactId": self.agent.schema.get("artifact_id") if self.agent else None,
            "backendMode": self.backend_mode,
            "portableModelReady": self.infer_fn is not None,
            "featureSchemaHash": self.agent.expected_hash if self.agent else None,
            "weightsSha256": self.agent.schema.get("weights_sha256") if self.agent else None,
            "killed": self.agent.killed if self.agent else False,
            "barsHeld": self.agent.bars_held if self.agent else 0,
        }

    def load_bundle(self, bundle_dir: Path | str) -> dict[str, Any]:
        target = Path(bundle_dir).resolve()
        agent = LiveAgentWrapper(target)
        transfer_path = target / "ttsky_transfer.json"
        if transfer_path.is_file():
            transfer = json.loads(transfer_path.read_text(encoding="utf-8"))
        else:
            transfer = {
                "bridgeContract": "ttsky-v1.2-colin",
                "featureNames": agent.schema["feature_names"],
                "featureSchemaHash": agent.expected_hash,
                "entryThreshold": agent.entry_threshold,
                "scaler": agent.scaler,
                "portableModel": None,
                "manifest": {
                    "generationId": agent.schema["artifact_id"],
                    "version": f"{agent.schema.get('generation', 0)}.0.0",
                    "modelFile": "agent.onnx",
                    "trainingEra": "2000-2026",
                    "validationScore": 0.0,
                    "expectedAssets": [agent.schema.get("symbol", "QQQ")],
                    "timeframeRules": ["5m", "15m", "1h", "1d"],
                },
            }
        infer_fn, backend_mode = _build_infer_fn(target, transfer)
        with self.lock:
            self.bundle_dir = target
            self.agent = agent
            self.transfer = transfer
            self.manifest = transfer.get("manifest", {})
            self.infer_fn = infer_fn
            self.backend_mode = backend_mode
            return self._health_unlocked()

    def health(self) -> dict[str, Any]:
        with self.lock:
            return self._health_unlocked()

    def handle_load_generation(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        manifest = body.get("manifest") if isinstance(body, dict) else None
        if not isinstance(manifest, dict) or not manifest.get("generationId"):
            return 400, {"ok": False, "error": "manifest.generationId is required."}

        gen_id = str(manifest["generationId"])
        with self.lock:
            if self.agent is not None and gen_id in (self.manifest.get("generationId"), self.agent.schema.get("artifact_id")):
                return 200, {"ok": True, "matchedActive": True, **self._health_unlocked()}

        # Otherwise only permit safe lookup strictly inside export_root (no path traversal)
        if not all(c.isalnum() or c in "-_." for c in gen_id) or ".." in gen_id:
            return 400, {"ok": False, "error": "Invalid generationId characters."}
        candidate = (self.export_root / gen_id).resolve()
        if not candidate.is_relative_to(self.export_root) or not candidate.is_dir():
            return 404, {"ok": False, "error": f"Bundle '{gen_id}' not found under export_root."}
        try:
            health = self.load_bundle(candidate)
            return 200, {"ok": True, "matchedActive": False, **health}
        except Exception as exc:
            return 422, {"ok": False, "error": str(exc)}

    def handle_infer(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        t0 = time.perf_counter()
        with self.lock:
            if self.agent is None:
                return 200, {
                    "action": "FLAT",
                    "confidence": 0.0,
                    "latencyMs": round((time.perf_counter() - t0) * 1000.0, 2),
                    "score": 0.0,
                    "reason": "No Colin bundle loaded on bridge.",
                    "riskApproved": False,
                    "backendMode": self.backend_mode,
                }

            feature_names_expected = list(self.agent.schema["feature_names"])
            has_explicit_features = isinstance(body.get("features"), list) and isinstance(body.get("feature_names"), list)
            if has_explicit_features:
                parsed_feats: list[float] = []
                for v in body["features"]:
                    num = _safe_float(v)
                    if num is None:
                        return 400, {
                            "action": "FLAT",
                            "confidence": 0.0,
                            "latencyMs": round((time.perf_counter() - t0) * 1000.0, 2),
                            "score": 0.0,
                            "reason": "Non-finite or non-numeric feature value.",
                            "riskApproved": False,
                            "featureMode": "exact_features",
                            "backendMode": self.backend_mode,
                        }
                    parsed_feats.append(num)
                raw_features = parsed_feats
                live_names = [str(n) for n in body["feature_names"]]
                spread_raw = _safe_float(body.get("spread_bps", 0.0))
                spread_bps = float("nan") if spread_raw is None else spread_raw
                can_enter = bool(body.get("can_enter", True))
                feature_mode = "exact_features"
            else:
                candles = body.get("recentCandles")
                closes: list[float] = []
                if isinstance(candles, list):
                    for c in candles:
                        if isinstance(c, dict):
                            px = _safe_float(c.get("c"))
                            if px is not None and px > 0.0:
                                closes.append(px)
                if not closes:
                    px = _safe_float(body.get("price"))
                    if px is not None and px > 0.0:
                        closes = [px]
                raw_features = _causal_close_only_features(closes, feature_names_expected)
                live_names = feature_names_expected
                spread_raw = _safe_float(body.get("spread_bps", 0.0))
                spread_bps = float("nan") if spread_raw is None else spread_raw
                can_enter = bool(body.get("can_enter", True))
                feature_mode = "candle_bridge"

            if self.infer_fn is None:
                return 200, {
                    "action": "FLAT",
                    "confidence": 0.0,
                    "latencyMs": round((time.perf_counter() - t0) * 1000.0, 2),
                    "score": 0.0,
                    "reason": "No executable weights loaded (metadata-only bundle).",
                    "riskApproved": False,
                    "featureMode": feature_mode,
                    "backendMode": self.backend_mode,
                    "artifactId": self.agent.schema.get("artifact_id"),
                    "generationId": self.manifest.get("generationId"),
                }

            # Sync optional daily PnL kill-switch from TTSky RiskGuard payload
            daily_pnl_raw = body.get("dailyPnl")
            risk_max_daily_raw = body.get("riskMaxDailyLoss")
            if daily_pnl_raw is not None and risk_max_daily_raw is not None:
                dp = _safe_float(daily_pnl_raw)
                md = _safe_float(risk_max_daily_raw)
                if dp is None or md is None or dp <= md:
                    self.agent.killed = True

            # Capture model score in a single forward pass (avoid double inference)
            last_score = 0.0
            infer_fn_local = self.infer_fn

            def _single_pass(norm: list[float]) -> float:
                nonlocal last_score
                last_score = float(infer_fn_local(norm))
                return last_score

            try:
                pos = self.agent.predict_and_decide(
                    raw_features=raw_features,
                    feature_names=live_names,
                    spread_bps=spread_bps,
                    can_enter=can_enter,
                    infer_fn=_single_pass,
                )
            except Exception as exc:
                return 400, {
                    "action": "FLAT",
                    "confidence": 0.0,
                    "latencyMs": round((time.perf_counter() - t0) * 1000.0, 2),
                    "score": 0.0,
                    "reason": str(exc),
                    "riskApproved": False,
                    "featureMode": feature_mode,
                    "backendMode": self.backend_mode,
                }

            suggested = _safe_float(body.get("suggestedNotional"))
            max_notional = _safe_float(body.get("riskMaxNotional"))
            notional_exceeded = (
                suggested is not None
                and max_notional is not None
                and max_notional > 0.0
                and suggested > max_notional
            )
            if notional_exceeded:
                pos = 0.0
                self.agent.current_position = 0.0
                self.agent.bars_held = 0

            action = "LONG" if pos > 0 else ("SHORT" if pos < 0 else "FLAT")
            thr = self.agent.entry_threshold
            edge_ratio = (abs(last_score) / thr) if thr > 1e-12 else abs(last_score) * 100.0
            confidence = 50.0 if pos == 0.0 else round(max(50.0, min(95.0, 50.0 + edge_ratio * 12.0)), 1)
            reason = (
                "Kill-switch engaged" if self.agent.killed
                else "Suggested notional exceeds riskMaxNotional" if notional_exceeded
                else ("No edge above entry threshold" if pos == 0.0 else f"{action} via {self.backend_mode} ({feature_mode})")
            )
            return 200, {
                "action": action,
                "position": pos,
                "confidence": confidence,
                "latencyMs": round((time.perf_counter() - t0) * 1000.0, 2),
                "score": round(last_score, 8) if math.isfinite(last_score) else 0.0,
                "entryThreshold": thr,
                "reason": reason,
                "riskApproved": pos != 0.0 and not self.agent.killed,
                "killed": self.agent.killed,
                "barsHeld": self.agent.bars_held,
                "featureMode": feature_mode,
                "backendMode": self.backend_mode,
                "artifactId": self.agent.schema.get("artifact_id"),
                "generationId": self.manifest.get("generationId"),
                "featureSchemaHash": self.agent.expected_hash,
                "weightsSha256": self.agent.schema.get("weights_sha256"),
            }

    def handle_brain_post(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if body.get("action") == "handshake":
            return 200, {
                "ok": True,
                "market": body.get("market"),
                "ts": body.get("ts"),
                **self.health(),
            }
        evt = body.get("event") if isinstance(body.get("event"), dict) else {}
        with self.lock:
            active_gen = self.manifest.get("generationId")
            backend = self.backend_mode
        return 200, {
            "ok": True,
            "verdict": "NON_DIRECTIONAL_TELEMETRY" if evt.get("txKind") == "TRANSFER" else "USE_INFER_ENDPOINT",
            "eventId": evt.get("id"),
            "market": body.get("market"),
            "activeGeneration": active_gen,
            "backendMode": backend,
            "note": "Colin executes strictly through verified /infer payloads with RiskGuard & schema checks.",
        }


def make_handler(state: TTSkyBridgeState) -> type[BaseHTTPRequestHandler]:
    class BridgeHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0") or "0"
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header.") from exc
            if length < 0 or length > 2 * 1024 * 1024:
                raise ValueError("Request body exceeds 2 MB limit.")
            if length == 0:
                return {}
            data = self.rfile.read(length)
            parsed = json.loads(data.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {}

        def _route_path(self) -> str:
            return urlsplit(self.path).path.rstrip("/") or "/"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._send_json(200, {"ok": True})

        def do_GET(self) -> None:  # noqa: N802
            route = self._route_path()
            if route == "/health":
                self._send_json(200, state.health())
                return
            if route == "/contract":
                self._send_json(
                    200,
                    {
                        "contract": "ttsky-v1.2-colin",
                        "target": "ttsky_scalp_city_standalone (single-file vanilla HTML/JS)",
                        "endpoints": {
                            "GET /health": "Bridge status, SHA-256 checksums, active backend",
                            "POST /load-generation": "Accepts TTSky manifest { generationId, version, modelFile, ... }",
                            "POST /infer": "Accepts TTSky { symbol, timeframe, price, recentCandles } or exact { features, feature_names, spread_bps, can_enter }",
                            "POST /": "Accepts window.TTSKY_BRAIN_URL handshake & event payloads",
                        },
                        "riskLimits": {
                            "max_position": RiskLimits.max_position,
                            "max_hold_bars": RiskLimits.max_hold_bars,
                            "daily_loss_limit": RiskLimits.daily_loss_limit,
                            "max_spread_bps": RiskLimits.max_spread_bps,
                        },
                    },
                )
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_json()
            except ValueError as exc:
                self._send_json(400, {"error": f"Invalid request: {exc}"})
                return

            route = self._route_path()
            if route == "/load-generation":
                code, payload = state.handle_load_generation(body)
                self._send_json(code, payload)
                return
            if route == "/infer":
                code, payload = state.handle_infer(body)
                self._send_json(code, payload)
                return
            if route in ("/", "/brain"):
                code, payload = state.handle_brain_post(body)
                self._send_json(code, payload)
                return
            self._send_json(404, {"error": "Not found"})

    return BridgeHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve an exported Colin generation to TTSky over localhost HTTP.")
    parser.add_argument("--bundle", type=str, required=True, help="Path to exported bundle directory.")
    parser.add_argument("--export-root", type=str, default="exported_agents", help="Safe root for /load-generation.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default loopback 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8787, help="Bind port (default 8787).")
    args = parser.parse_args()

    state = TTSkyBridgeState(bundle_dir=args.bundle, export_root=args.export_root)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[colin-ttsky-bridge] Serving {state.manifest.get('generationId')} ({state.backend_mode}) on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
