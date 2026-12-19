/* Zero-dependency vanilla JS bridge for loading Python Colin generations in TTSky.
 *
 * Compatible with public/assets/aistudio/ttsky_scalp_city_standalone_65f2d8c3.html
 * (window.TTSKY_DESK & window.TTSKY_BRAIN_URL) and works in both browsers and Node.js.
 *
 * Two transfer modes:
 *   1. Standalone (zero Python server): load `ttsky_transfer.json` with exported float
 *      weights + scaler and run the exact same causal normalization, MLP/linear forward
 *      pass, and risk guards directly inside browser JavaScript.
 *   2. Live Python runner: connect TTSky to `colin_quant/ttsky_bridge.py` over localhost
 *      HTTP (`/load-generation`, `/infer`, and `/` brain handshake).
 */
(function (root, factory) {
  var api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.COLIN_TTSKY = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function () {
  "use strict";

  var DEFAULT_LIMITS = {
    max_position: 1.0,
    max_hold_bars: 24,
    daily_loss_limit: -0.03,
    max_spread_bps: 25.0
  };

  function isFiniteNum(v) {
    return typeof v === "number" && isFinite(v);
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function erf(x) {
    // Abramowitz & Stegun 7.1.26 approximation (max abs error < 1.5e-7)
    var sign = x < 0 ? -1 : 1;
    var ax = Math.abs(x);
    var t = 1 / (1 + 0.3275911 * ax);
    var y = 1 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * Math.exp(-ax * ax);
    return sign * y;
  }

  function activate(x, name) {
    switch ((name || "identity").toLowerCase()) {
      case "relu":
        return x > 0 ? x : 0;
      case "tanh":
        return Math.tanh ? Math.tanh(x) : (Math.exp(2 * x) - 1) / (Math.exp(2 * x) + 1);
      case "sigmoid":
        return 1 / (1 + Math.exp(-clamp(x, -60, 60)));
      case "silu":
      case "swish":
        return x / (1 + Math.exp(-clamp(x, -60, 60)));
      case "gelu":
        // Exact PyTorch nn.GELU(approximate='none')
        return 0.5 * x * (1 + erf(x / Math.SQRT2));
      case "gelu_tanh":
        // Matches PyTorch nn.GELU(approximate='tanh')
        return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
      case "identity":
      case "linear":
      case "none":
      default:
        return x;
    }
  }

  function applyLayerNorm(vec, ln) {
    if (!ln || typeof ln !== "object" || !vec.length) return vec;
    var eps = isFiniteNum(ln.eps) && ln.eps >= 0 ? ln.eps : 1e-5;
    var sum = 0;
    for (var i = 0; i < vec.length; i++) sum += vec[i];
    var mean = sum / vec.length;
    var vsum = 0;
    for (var j = 0; j < vec.length; j++) {
      var d = vec[j] - mean;
      vsum += d * d;
    }
    var invStd = 1 / Math.sqrt(Math.max(0, vsum / vec.length) + eps);
    var gamma = Array.isArray(ln.weight) ? ln.weight : null;
    var beta = Array.isArray(ln.bias) ? ln.bias : null;
    var out = new Array(vec.length);
    for (var k = 0; k < vec.length; k++) {
      var g = gamma && k < gamma.length && isFiniteNum(gamma[k]) ? gamma[k] : 1;
      var b = beta && k < beta.length && isFiniteNum(beta[k]) ? beta[k] : 0;
      out[k] = ((vec[k] - mean) * invStd) * g + b;
    }
    return out;
  }

  function normalizeFeatures(rawFeatures, means, stds) {
    if (!Array.isArray(rawFeatures) || rawFeatures.length !== means.length || means.length !== stds.length) {
      throw new Error("Feature dimension mismatch: got " + (rawFeatures ? rawFeatures.length : 0) + ", expected " + means.length + ".");
    }
    var out = new Array(rawFeatures.length);
    for (var i = 0; i < rawFeatures.length; i++) {
      var x = Number(rawFeatures[i]);
      var m = Number(means[i]);
      var s = Number(stds[i]);
      if (!isFiniteNum(x)) {
        throw new Error("Non-finite input feature at index " + i + ".");
      }
      var denom = isFiniteNum(s) && s > 1e-8 ? s : 1.0;
      out[i] = clamp((x - (isFiniteNum(m) ? m : 0)) / denom, -8.0, 8.0);
    }
    return out;
  }

  function runPortableModel(portableModel, normalizedFeatures) {
    if (!portableModel || !portableModel.kind) {
      throw new Error("No executable portableModel weights found in transfer bundle.");
    }
    if (portableModel.kind === "linear") {
      var w = portableModel.weights;
      if (!Array.isArray(w) || w.length !== normalizedFeatures.length) {
        throw new Error("Linear weight dimension mismatch.");
      }
      var sum = isFiniteNum(portableModel.bias) ? Number(portableModel.bias) : 0.0;
      for (var i = 0; i < w.length; i++) {
        var wf = Number(w[i]);
        if (!isFiniteNum(wf)) throw new Error("Non-finite linear weight at index " + i + ".");
        sum += wf * normalizedFeatures[i];
      }
      return sum;
    }
    if (portableModel.kind === "mlp") {
      var layers = portableModel.layers;
      if (!Array.isArray(layers) || !layers.length) {
        throw new Error("MLP layers missing in portableModel.");
      }
      var vec = normalizedFeatures.slice();
      for (var l = 0; l < layers.length; l++) {
        var layer = layers[l];
        var mat = layer.weight; // shape [out_dim][in_dim]
        var bias = layer.bias || [];
        var preAct = new Array(mat.length);
        for (var r = 0; r < mat.length; r++) {
          var row = mat[r];
          if (row.length !== vec.length) {
            throw new Error("Layer " + l + " row " + r + " input dim mismatch.");
          }
          var acc = isFiniteNum(bias[r]) ? Number(bias[r]) : 0.0;
          for (var c = 0; c < vec.length; c++) {
            var mw = Number(row[c]);
            if (!isFiniteNum(mw)) throw new Error("Non-finite weight at layer " + l + ", row " + r + ".");
            acc += mw * vec[c];
          }
          preAct[r] = acc;
        }
        var normed = applyLayerNorm(preAct, layer.layernorm);
        var next = new Array(normed.length);
        for (var n = 0; n < normed.length; n++) {
          next[n] = activate(normed[n], layer.activation);
        }
        vec = next;
      }
      return vec.length ? vec[0] : 0.0;
    }
    throw new Error("Unsupported portableModel kind: " + portableModel.kind);
  }

  function toManifest(payload) {
    if (!payload || typeof payload !== "object") {
      throw new Error("Transfer payload must be a JSON object.");
    }
    if (payload.manifest && payload.manifest.generationId) {
      return payload.manifest;
    }
    if (payload.generationId) {
      return {
        generationId: String(payload.generationId).slice(0, 64),
        version: String(payload.version || "1.0.0").slice(0, 32),
        modelFile: String(payload.modelFile || payload.generationId + ".onnx"),
        trainingEra: String(payload.trainingEra || "2000-2026"),
        validationScore: Number(payload.validationScore) || 0,
        expectedAssets: Array.isArray(payload.expectedAssets) ? payload.expectedAssets : ["QQQ"],
        timeframeRules: Array.isArray(payload.timeframeRules) ? payload.timeframeRules : ["5m", "15m", "1h"]
      };
    }
    // Convert raw Python feature_schema.json format to TTSky manifest format
    var genNum = payload.generation != null ? payload.generation : 0;
    var artifactId = payload.artifact_id || ("colin_gen_" + genNum);
    return {
      generationId: String(artifactId).slice(0, 64),
      version: String(genNum) + ".0.0",
      modelFile: String(payload.weights_file || artifactId + ".onnx"),
      trainingEra: "2000-2026",
      validationScore: 0,
      expectedAssets: [payload.symbol || "QQQ"],
      timeframeRules: ["5m", "15m", "1h", "1d"]
    };
  }

  function createAgent(transferBundle, overrideLimits) {
    if (!transferBundle || typeof transferBundle !== "object") {
      throw new Error("Invalid transfer bundle.");
    }
    var featureNames = Array.isArray(transferBundle.featureNames) ? transferBundle.featureNames.slice() : [];
    var scaler = transferBundle.scaler || {};
    var means = Array.isArray(scaler.means) ? scaler.means : [];
    var stds = Array.isArray(scaler.stds) ? scaler.stds : [];
    if (!featureNames.length || means.length !== featureNames.length || stds.length !== featureNames.length) {
      throw new Error("Transfer bundle featureNames/scaler dimension mismatch.");
    }
    var entryThreshold = Number(transferBundle.entryThreshold);
    if (!isFiniteNum(entryThreshold) || entryThreshold < 0) {
      throw new Error("Invalid entryThreshold in transfer bundle.");
    }
    var bundleLimits = transferBundle.riskLimits || {};
    var limits = {
      max_position: isFiniteNum(overrideLimits && overrideLimits.max_position) ? overrideLimits.max_position : (isFiniteNum(bundleLimits.max_position) ? bundleLimits.max_position : DEFAULT_LIMITS.max_position),
      max_hold_bars: isFiniteNum(overrideLimits && overrideLimits.max_hold_bars) ? overrideLimits.max_hold_bars : (isFiniteNum(bundleLimits.max_hold_bars) ? bundleLimits.max_hold_bars : DEFAULT_LIMITS.max_hold_bars),
      daily_loss_limit: isFiniteNum(overrideLimits && overrideLimits.daily_loss_limit) ? overrideLimits.daily_loss_limit : (isFiniteNum(bundleLimits.daily_loss_limit) ? bundleLimits.daily_loss_limit : DEFAULT_LIMITS.daily_loss_limit),
      max_spread_bps: isFiniteNum(overrideLimits && overrideLimits.max_spread_bps) ? overrideLimits.max_spread_bps : (isFiniteNum(bundleLimits.max_spread_bps) ? bundleLimits.max_spread_bps : DEFAULT_LIMITS.max_spread_bps)
    };

    var state = {
      currentPosition: 0.0,
      barsHeld: 0,
      dailyPnl: 0.0,
      killed: false
    };

    function verifyFeatureNames(liveNames) {
      if (!Array.isArray(liveNames) || liveNames.length !== featureNames.length) {
        throw new Error("Live featureNames length mismatch.");
      }
      for (var i = 0; i < featureNames.length; i++) {
        if (liveNames[i] !== featureNames[i]) {
          throw new Error("Feature ordering drift at index " + i + ": got " + liveNames[i] + ", expected " + featureNames[i] + ".");
        }
      }
    }

    function decidePosition(rawFeatures, liveFeatureNames, spreadBps, canEnter, modelScore) {
      if (state.killed || state.dailyPnl <= limits.daily_loss_limit) {
        state.killed = true;
        state.currentPosition = 0.0;
        state.barsHeld = 0;
        return 0.0;
      }
      verifyFeatureNames(liveFeatureNames);
      normalizeFeatures(rawFeatures, means, stds);
      if (!isFiniteNum(modelScore) || !isFiniteNum(spreadBps) || spreadBps < 0 || spreadBps > limits.max_spread_bps) {
        state.currentPosition = 0.0;
        state.barsHeld = 0;
        return 0.0;
      }
      if (!canEnter || state.barsHeld >= limits.max_hold_bars) {
        state.currentPosition = 0.0;
        state.barsHeld = 0;
        return 0.0;
      }
      var target = 0.0;
      if (modelScore > entryThreshold) target = limits.max_position;
      else if (modelScore < -entryThreshold) target = -limits.max_position;

      if (target !== 0.0 && target === state.currentPosition) {
        state.barsHeld += 1;
      } else if (target !== 0.0) {
        state.currentPosition = target;
        state.barsHeld = 1;
      } else {
        state.currentPosition = 0.0;
        state.barsHeld = 0;
      }
      return state.currentPosition;
    }

    return {
      manifest: toManifest(transferBundle),
      featureNames: featureNames,
      featureSchemaHash: transferBundle.featureSchemaHash || "",
      weightsSha256: transferBundle.weightsSha256 || "",
      entryThreshold: entryThreshold,
      limits: limits,
      state: state,
      normalize: function (rawFeatures) {
        return normalizeFeatures(rawFeatures, means, stds);
      },
      predictScore: function (rawFeatures, liveFeatureNames) {
        verifyFeatureNames(liveFeatureNames);
        var norm = normalizeFeatures(rawFeatures, means, stds);
        return runPortableModel(transferBundle.portableModel, norm);
      },
      decidePosition: decidePosition,
      predictAndDecide: function (rawFeatures, liveFeatureNames, spreadBps, canEnter) {
        verifyFeatureNames(liveFeatureNames);
        var norm = normalizeFeatures(rawFeatures, means, stds);
        var score = runPortableModel(transferBundle.portableModel, norm);
        var position = decidePosition(rawFeatures, liveFeatureNames, spreadBps, canEnter, score);
        var action = position > 0 ? "LONG" : (position < 0 ? "SHORT" : "FLAT");
        var edgeRatio = entryThreshold > 1e-12 ? Math.abs(score) / entryThreshold : Math.abs(score) * 100;
        var confidence = position === 0 ? 50.0 : Math.round(clamp(50.0 + edgeRatio * 12.0, 50.0, 95.0) * 10) / 10;
        return {
          action: action,
          position: position,
          score: score,
          confidence: confidence,
          normalizedFeatures: norm,
          killed: state.killed,
          barsHeld: state.barsHeld
        };
      },
      recordPnl: function (pnlDelta) {
        if (!isFiniteNum(pnlDelta)) {
          state.killed = true;
          state.currentPosition = 0.0;
          state.barsHeld = 0;
          return;
        }
        state.dailyPnl += pnlDelta;
        if (state.dailyPnl <= limits.daily_loss_limit) {
          state.killed = true;
          state.currentPosition = 0.0;
          state.barsHeld = 0;
        }
      },
      resetDailyState: function () {
        state.currentPosition = 0.0;
        state.barsHeld = 0;
        state.dailyPnl = 0.0;
        state.killed = false;
      }
    };
  }

  function loadTransferBundle(transferBundle) {
    var agent = createAgent(transferBundle);
    if (typeof window !== "undefined" && window.TTSKY_DESK && window.TTSKY_DESK.colin && typeof window.TTSKY_DESK.colin.setManifest === "function") {
      window.TTSKY_DESK.colin.setManifest(agent.manifest, agent.manifest.modelFile, 0);
    }
    return agent;
  }

  function decodeFloat16Value(h) {
    var s = (h & 0x8000) >> 15;
    var e = (h & 0x7c00) >> 10;
    var f = h & 0x03ff;
    if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  function encodeFloat16Value(val) {
    if (!isFiniteNum(val)) return val !== val ? 0x7e00 : (val < 0 ? 0xfc00 : 0x7c00);
    var f32 = new Float32Array(1);
    var u32 = new Uint32Array(f32.buffer);
    f32[0] = val;
    var x = u32[0];
    var sign = (x >> 16) & 0x8000;
    var exp = ((x >> 23) & 0xff) - 127 + 15;
    var mant = x & 0x007fffff;
    if (exp <= 0) {
      if (exp < -10) return sign;
      mant = (mant | 0x00800000) >> (1 - exp);
      return sign | ((mant + 0x00001000) >> 13);
    }
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | ((mant + 0x00001000) >> 13);
  }

  function quantizeToInt8(values) {
    var maxAbs = 0;
    for (var i = 0; i < values.length; i++) {
      var v = Math.abs(Number(values[i]) || 0);
      if (v > maxAbs) maxAbs = v;
    }
    var scale = maxAbs > 1e-12 ? maxAbs / 127 : 1;
    var q = new Int8Array(values.length);
    for (var j = 0; j < values.length; j++) {
      q[j] = clamp(Math.round((Number(values[j]) || 0) / scale), -127, 127);
    }
    return { format: "i8", scale: scale, data: Array.prototype.slice.call(q) };
  }

  function dequantizeWeights(encoded) {
    if (!encoded) return null;
    if (Array.isArray(encoded)) return encoded;
    if (encoded.format === "i8" && Array.isArray(encoded.data)) {
      var scale = isFiniteNum(encoded.scale) ? encoded.scale : 1;
      var out = new Array(encoded.data.length);
      for (var i = 0; i < encoded.data.length; i++) {
        out[i] = Number(encoded.data[i]) * scale;
      }
      return out;
    }
    if (encoded.format === "f16" && Array.isArray(encoded.data)) {
      var out16 = new Array(encoded.data.length);
      for (var j = 0; j < encoded.data.length; j++) {
        out16[j] = decodeFloat16Value(Number(encoded.data[j]) & 0xffff);
      }
      return out16;
    }
    return null;
  }

  function decodeQuantizedPortableModel(model) {
    if (!model || typeof model !== "object") return model;
    if (model.kind === "linear" && (model.weightFormat === "i8" || model.weightFormat === "f16")) {
      return {
        kind: "linear",
        weights: dequantizeWeights(model.weights),
        bias: model.bias || 0
      };
    }
    if (model.kind === "mlp" && Array.isArray(model.layers)) {
      var decodedLayers = new Array(model.layers.length);
      for (var i = 0; i < model.layers.length; i++) {
        var l = model.layers[i];
        var rawW = l.weight;
        var decodedW = rawW;
        if (rawW && !Array.isArray(rawW) && (rawW.format === "i8" || rawW.format === "f16") && Array.isArray(rawW.shape)) {
          var flat = dequantizeWeights(rawW);
          var rows = rawW.shape[0];
          var cols = rawW.shape[1];
          decodedW = new Array(rows);
          for (var r = 0; r < rows; r++) {
            decodedW[r] = flat.slice(r * cols, (r + 1) * cols);
          }
        }
        decodedLayers[i] = {
          weight: decodedW,
          bias: Array.isArray(l.bias) ? l.bias : dequantizeWeights(l.bias) || [],
          layernorm: l.layernorm || null,
          activation: l.activation || "identity"
        };
      }
      return { kind: "mlp", layers: decodedLayers };
    }
    return model;
  }

  /**
   * Optional wrapper for `onnxruntime-web` sessions that explicitly calls `.dispose()`
   * on every input and output `ort.Tensor` after every inference pass to prevent WASM leaks.
   */
  function createOnnxRunner(ortModule, modelSource, inputName, outputName) {
    if (
      !ortModule ||
      !ortModule.InferenceSession ||
      typeof ortModule.InferenceSession.create !== "function" ||
      typeof ortModule.Tensor !== "function"
    ) {
      throw new Error("Valid onnxruntime-web module required.");
    }
    var sessionPromise = ortModule.InferenceSession.create(modelSource, {
      executionProviders: ["wasm"]
    });
    var inKey = inputName || "features";
    var outKey = outputName || "expected_net_return";

    return {
      run: function (normalizedFeatures) {
        return sessionPromise.then(function (session) {
          var arr = Float32Array.from(normalizedFeatures);
          var inputTensor = new ortModule.Tensor("float32", arr, [1, arr.length]);
          var feeds = {};
          feeds[inKey] = inputTensor;
          var outputTensor = null;
          return session.run(feeds).then(function (results) {
            outputTensor = results[outKey] || results[Object.keys(results)[0]];
            var val = outputTensor && outputTensor.data ? Number(outputTensor.data[0]) : 0;
            return isFiniteNum(val) ? val : 0;
          }).finally(function () {
            if (inputTensor && typeof inputTensor.dispose === "function") inputTensor.dispose();
            if (outputTensor && typeof outputTensor.dispose === "function") outputTensor.dispose();
          });
        });
      },
      release: function () {
        return sessionPromise.then(function (session) {
          if (session && typeof session.release === "function") return session.release();
        });
      }
    };
  }

  function connectRunner(runnerUrl) {
    var clean = String(runnerUrl || "").trim().replace(/\/+$/, "");
    if (!/^https?:\/\//i.test(clean)) {
      throw new Error("Runner URL must start with http:// or https://");
    }
    if (typeof window !== "undefined") {
      window.TTSKY_BRAIN_URL = clean;
      if (window.TTSKY_DESK && window.TTSKY_DESK.colin && window.TTSKY_DESK.colin.state) {
        window.TTSKY_DESK.colin.state.runnerUrl = clean;
      }
      var input = typeof document !== "undefined" ? document.getElementById("colinRunnerInput") : null;
      if (input) input.value = clean;
      var brainInput = typeof document !== "undefined" ? document.getElementById("brainUrlInput") : null;
      if (brainInput) brainInput.value = clean;
    }
    return fetch(clean + "/health").then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    });
  }

  return {
    version: "1.1.0",
    normalizeFeatures: normalizeFeatures,
    runPortableModel: runPortableModel,
    decodeFloat16Value: decodeFloat16Value,
    encodeFloat16Value: encodeFloat16Value,
    quantizeToInt8: quantizeToInt8,
    dequantizeWeights: dequantizeWeights,
    decodeQuantizedPortableModel: decodeQuantizedPortableModel,
    createOnnxRunner: createOnnxRunner,
    toManifest: toManifest,
    createAgent: function (transferBundle, overrideLimits) {
      var normalized = transferBundle && transferBundle.portableModel
        ? Object.assign({}, transferBundle, {
            portableModel: decodeQuantizedPortableModel(transferBundle.portableModel)
          })
        : transferBundle;
      return createAgent(normalized, overrideLimits);
    },
    loadTransferBundle: loadTransferBundle,
    connectRunner: connectRunner
  };
});
