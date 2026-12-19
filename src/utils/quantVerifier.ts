import {
  BacktestMetrics,
  HistoricalBar,
  HistoricalDatasetMeta,
  PromotionDecision,
  QuantArtifact,
  RegimeName,
  SimParams,
  WalkForwardSimulationResult,
} from '../types';

const REGIMES: RegimeName[] = ['low_vol_trend', 'high_vol_chop', 'crisis_spike'];
const EQUITIES_BARS_PER_YEAR = 78 * 252;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rng: () => number): number {
  const u1 = Math.max(1e-9, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

interface BarRow {
  ret: number;
  spreadBps: number;
  regime: RegimeName;
  canEnter: boolean;
}

function computeNetReturns(
  positions: number[],
  forwardReturns: number[],
  spreadBps: number[],
  commissionBps: number,
  slippageBps: number,
  feeMultiplier: number
): { net: number[]; turnovers: number[] } {
  const n = positions.length;
  const net: number[] = [];
  const turnovers: number[] = [];
  let prev = 0;

  for (let i = 0; i < n; i++) {
    const rawPos = positions[i];
    const bounded = Number.isFinite(rawPos) ? Math.max(-1, Math.min(1, rawPos)) : 0;
    const ret = Number.isFinite(forwardReturns[i]) ? forwardReturns[i] : 0;
    const spr = Number.isFinite(spreadBps[i]) && spreadBps[i] >= 0 ? spreadBps[i] : 0;

    let turnover = Math.abs(bounded - prev);
    prev = bounded;

    const oneWayCostBps = (0.5 * spr + slippageBps + commissionBps) * feeMultiplier;
    let barNet = bounded * ret - turnover * (oneWayCostBps / 10000);

    // Charge exit leg if holding a non-zero position on the final bar
    if (i === n - 1 && Math.abs(prev) > 1e-12) {
      const exitTurnover = Math.abs(prev);
      barNet -= exitTurnover * (oneWayCostBps / 10000);
      turnover += exitTurnover;
      prev = 0;
    }

    net.push(barNet);
    turnovers.push(turnover);
  }
  return { net, turnovers };
}

function computeMetrics(
  positions: number[],
  forwardReturns: number[],
  spreadBps: number[],
  commissionBps: number,
  slippageBps: number,
  feeMultiplier: number,
  barsPerYear: number = EQUITIES_BARS_PER_YEAR
): { metrics: BacktestMetrics; curve: number[] } {
  const n = positions.length;
  if (n === 0) {
    return {
      metrics: {
        sharpe: 0,
        sortino: 0,
        maxDrawdown: 0,
        profitFactor: 0,
        winRate: 0,
        totalReturn: 0,
        avgTurnover: 0,
        tradeCount: 0,
        feeMultiplier,
      },
      curve: [1],
    };
  }

  const { net, turnovers } = computeNetReturns(
    positions,
    forwardReturns,
    spreadBps,
    commissionBps,
    slippageBps,
    feeMultiplier
  );

  const annFactor = Math.sqrt(barsPerYear);
  const mean = net.reduce((a, b) => a + b, 0) / n;
  const variance = net.reduce((acc, r) => acc + (r - mean) ** 2, 0) / n;
  const std = Math.sqrt(variance);
  const sharpe = std > 1e-12 ? (mean / std) * annFactor : 0;

  const downsideVar = net.reduce((acc, r) => acc + Math.min(0, r) ** 2, 0) / n;
  const downsideStd = Math.sqrt(downsideVar);
  const sortino = downsideStd > 1e-12 ? (mean / downsideStd) * annFactor : 0;

  let equity = 1;
  let peak = 1;
  let maxDD = 0;
  const curve: number[] = [];
  for (let i = 0; i < n; i++) {
    equity *= Math.max(0.01, 1 + net[i]);
    if (equity > peak) peak = equity;
    const dd = equity / peak - 1;
    if (dd < maxDD) maxDD = dd;
    if (i % 6 === 0 || i === n - 1) curve.push(Number(equity.toFixed(4)));
  }

  const active = net.filter((_, i) => Number.isFinite(positions[i]) && Math.abs(positions[i]) > 1e-6);
  const grossProfit = active.filter((r) => r > 0).reduce((a, b) => a + b, 0);
  const grossLoss = Math.abs(active.filter((r) => r < 0).reduce((a, b) => a + b, 0));
  const profitFactor = grossLoss > 1e-12 ? grossProfit / grossLoss : grossProfit > 0 ? 99 : 0;
  const wins = active.filter((r) => r > 0).length;
  const winRate = active.length > 0 ? wins / active.length : 0;
  const tradeCount = turnovers.filter((t) => t > 1e-6).length;
  const avgTurnover = turnovers.reduce((a, b) => a + b, 0) / n;

  return {
    metrics: {
      sharpe: Number(sharpe.toFixed(3)),
      sortino: Number(sortino.toFixed(3)),
      maxDrawdown: Number(maxDD.toFixed(4)),
      profitFactor: Number(profitFactor.toFixed(2)),
      winRate: Number(winRate.toFixed(4)),
      totalReturn: Number((equity - 1).toFixed(4)),
      avgTurnover: Number(avgTurnover.toFixed(4)),
      tradeCount,
      feeMultiplier,
    },
    curve,
  };
}

function computeRegimeMetrics(
  positions: number[],
  forwardReturns: number[],
  spreadBps: number[],
  regimes: RegimeName[],
  commissionBps: number,
  slippageBps: number,
  feeMultiplier: number,
  barsPerYear: number = EQUITIES_BARS_PER_YEAR
): Record<RegimeName, BacktestMetrics> {
  const result = {} as Record<RegimeName, BacktestMetrics>;
  for (const reg of REGIMES) {
    const p: number[] = [];
    const r: number[] = [];
    const s: number[] = [];
    for (let i = 0; i < regimes.length; i++) {
      if (regimes[i] === reg) {
        p.push(positions[i]);
        r.push(forwardReturns[i]);
        s.push(spreadBps[i]);
      }
    }
    result[reg] = computeMetrics(p, r, s, commissionBps, slippageBps, feeMultiplier, barsPerYear).metrics;
  }
  return result;
}

function scoresToPositions(
  scores: number[],
  canEnter: boolean[],
  entryThreshold: number,
  maxHoldBars: number
): number[] {
  const positions: number[] = [];
  let prev = 0;
  let held = 0;
  for (let i = 0; i < scores.length; i++) {
    const s = scores[i];
    let pos = 0;
    if (!Number.isFinite(s) || !canEnter[i]) {
      pos = 0;
    } else if (prev !== 0 && held >= maxHoldBars) {
      pos = 0;
    } else if (s > entryThreshold) {
      pos = 1;
    } else if (s < -entryThreshold) {
      pos = -1;
    } else {
      pos = Math.abs(s) < entryThreshold * 0.5 ? 0 : prev;
    }
    if (pos === 0) held = 0;
    else if (pos === prev) held += 1;
    else held = 1;
    positions.push(pos);
    prev = pos;
  }
  return positions;
}

function evaluateGate(
  cand1x: BacktestMetrics,
  cand2x: BacktestMetrics,
  candReg2x: Record<RegimeName, BacktestMetrics>,
  base1x: BacktestMetrics,
  base2x: BacktestMetrics,
  baseReg2x: Record<RegimeName, BacktestMetrics>
): PromotionDecision {
  const reasons: string[] = [];
  const regimesBeaten: RegimeName[] = [];

  if (cand2x.tradeCount < 20) {
    reasons.push(`Insufficient trade count (${cand2x.tradeCount} < 20).`);
  }
  const sharpeDelta1x = cand1x.sharpe - base1x.sharpe;
  if (sharpeDelta1x <= 0) {
    reasons.push(`1x Sharpe ${cand1x.sharpe.toFixed(2)} <= baseline ${base1x.sharpe.toFixed(2)}.`);
  }
  const sharpeDelta2x = cand2x.sharpe - base2x.sharpe;
  if (cand2x.sharpe <= 0 || sharpeDelta2x <= 0) {
    reasons.push(`2x stress Sharpe ${cand2x.sharpe.toFixed(2)} failed vs baseline ${base2x.sharpe.toFixed(2)}.`);
  }
  if (cand2x.profitFactor <= 1) {
    reasons.push(`2x profit factor ${cand2x.profitFactor.toFixed(2)} <= 1.00.`);
  }
  if (cand2x.maxDrawdown < -0.25) {
    reasons.push(`2x max drawdown ${(cand2x.maxDrawdown * 100).toFixed(1)}% breached -25.0% limit.`);
  }
  for (const reg of REGIMES) {
    if (candReg2x[reg].sharpe > baseReg2x[reg].sharpe && candReg2x[reg].tradeCount >= 5) {
      regimesBeaten.push(reg);
    }
  }
  if (regimesBeaten.length < 2) {
    reasons.push(`Beat baseline in ${regimesBeaten.length} regime(s) at 2x fees (requires >= 2).`);
  }

  return {
    promoted: reasons.length === 0,
    reasons: reasons.length === 0 ? ['Cleared 1x/2x fee floors, drawdown cap, and >= 2 regime dominance.'] : reasons,
    regimesBeaten,
    overallSharpeDelta: Number(sharpeDelta1x.toFixed(3)),
    stress2xSharpeDelta: Number(sharpeDelta2x.toFixed(3)),
  };
}

/**
 * Deterministic client-side mirror of colin_quant/metrics.py for interactive
 * 2x fee stress-test verification inside the browser.
 * Uses strictly causal lagged returns (`prevRet`) — zero lookahead.
 */
export function runWalkForwardSimulation(params: SimParams): WalkForwardSimulationResult {
  const nBars = 2400;
  const rng = mulberry32(params.seed);
  const bars: BarRow[] = [];

  let prevRet = 0;
  for (let i = 0; i < nBars; i++) {
    const cyclePos = (i % 800) / 800;
    let regime: RegimeName;
    let sigma: number;
    let drift: number;
    let spreadBps: number;

    if (cyclePos < 0.45) {
      regime = 'low_vol_trend';
      sigma = 0.0012;
      drift = 0.00014 + 0.34 * prevRet;
      spreadBps = 1.5 + rng() * 0.8;
    } else if (cyclePos < 0.8) {
      regime = 'high_vol_chop';
      sigma = 0.0032;
      drift = -0.26 * prevRet;
      spreadBps = 3.8 + rng() * 2.1;
    } else {
      regime = 'crisis_spike';
      const shock = rng() < 0.12 ? -0.014 + rng() * 0.022 : 0;
      sigma = 0.0061;
      drift = -0.0003 + 0.24 * prevRet + shock;
      spreadBps = 9.0 + rng() * 7.5;
    }

    const ret = Math.max(-0.08, Math.min(0.08, drift + gauss(rng) * sigma));
    const barInDay = i % 78;
    const minuteOfDay = 9 * 60 + 30 + barInDay * 5;
    // Isolate overnight boundary on equities
    const execRet = barInDay === 77 ? 0 : ret;
    bars.push({
      ret: execRet,
      spreadBps,
      regime,
      canEnter: minuteOfDay <= 14 * 60,
    });
    prevRet = ret;
  }

  const purgeGapBars = params.maxHoldBars + 1;
  const embargoBars = 12;
  const valSize = 360;
  const nFolds = 3;

  const folds: WalkForwardSimulationResult['folds'] = [];
  const oosRets: number[] = [];
  const oosSpreads: number[] = [];
  const oosRegimes: RegimeName[] = [];
  const oosCanEnter: boolean[] = [];
  const baseScores: number[] = [];
  const gen1Scores: number[] = [];
  const gen2Scores: number[] = [];

  for (let f = 0; f < nFolds; f++) {
    const valEnd = nBars - (nFolds - 1 - f) * valSize;
    const valStart = valEnd - valSize;
    const trainEnd = valStart - purgeGapBars;
    const regCounts: Record<RegimeName, number> = {
      low_vol_trend: 0,
      high_vol_chop: 0,
      crisis_spike: 0,
    };

    // Estimate strictly causal AR(1) coefficients on train slice only (global vs per-regime)
    let gNum = 0;
    let gDen = 1e-9;
    const rNum: Record<RegimeName, number> = { low_vol_trend: 0, high_vol_chop: 0, crisis_spike: 0 };
    const rDen: Record<RegimeName, number> = { low_vol_trend: 1e-9, high_vol_chop: 1e-9, crisis_spike: 1e-9 };

    for (let i = 1; i < trainEnd; i++) {
      const x = bars[i - 1].ret;
      const y = bars[i].ret;
      const reg = bars[i].regime;
      gNum += x * y;
      gDen += x * x;
      rNum[reg] += x * y;
      rDen[reg] += x * x;
    }

    const globalBeta = gNum / gDen;
    const regBeta: Record<RegimeName, number> = {
      low_vol_trend: rNum.low_vol_trend / rDen.low_vol_trend,
      high_vol_chop: rNum.high_vol_chop / rDen.high_vol_chop,
      crisis_spike: rNum.crisis_spike / rDen.crisis_spike,
    };

    for (let i = valStart; i < valEnd; i++) {
      const laggedRet = bars[i - 1].ret;
      const reg = bars[i].regime;
      const spr = bars[i].spreadBps;
      regCounts[reg] += 1;
      oosRets.push(bars[i].ret);
      oosSpreads.push(spr);
      oosRegimes.push(reg);
      oosCanEnter.push(bars[i].canEnter);

      // Baseline floor: global linear signal (misses regime flips)
      baseScores.push(globalBeta * laggedRet);
      // Gen 1: high-turnover noise chaser (bleeds fees)
      gen1Scores.push(0.00065 * Math.sin(i * 1.9) + 0.1 * laggedRet);
      // Gen 2: strictly causal regime-conditional signal with spread hurdle
      gen2Scores.push(regBeta[reg] * laggedRet);
    }

    folds.push({
      foldId: f,
      trainCount: trainEnd,
      valCount: valEnd - valStart,
      regimes: regCounts,
    });
  }

  const thr = params.entryThresholdBps / 10000;
  const basePos = scoresToPositions(baseScores, oosCanEnter, thr, params.maxHoldBars);
  const g1Pos = scoresToPositions(gen1Scores, oosCanEnter, thr, params.maxHoldBars);
  const g2Pos = scoresToPositions(gen2Scores, oosCanEnter, thr * 1.15, params.maxHoldBars);

  const b1 = computeMetrics(basePos, oosRets, oosSpreads, params.commissionBps, params.slippageBps, 1);
  const b2 = computeMetrics(basePos, oosRets, oosSpreads, params.commissionBps, params.slippageBps, 2);
  const bReg2 = computeRegimeMetrics(basePos, oosRets, oosSpreads, oosRegimes, params.commissionBps, params.slippageBps, 2);

  const c1_1 = computeMetrics(g1Pos, oosRets, oosSpreads, params.commissionBps, params.slippageBps, 1);
  const c1_2 = computeMetrics(g1Pos, oosRets, oosSpreads, params.commissionBps, params.slippageBps, 2);
  const c1Reg2 = computeRegimeMetrics(g1Pos, oosRets, oosSpreads, oosRegimes, params.commissionBps, params.slippageBps, 2);
  const g1Gate = evaluateGate(c1_1.metrics, c1_2.metrics, c1Reg2, b1.metrics, b2.metrics, bReg2);

  const c2_1 = computeMetrics(g2Pos, oosRets, oosSpreads, params.commissionBps, params.slippageBps, 1);
  const c2_2 = computeMetrics(g2Pos, oosRets, oosSpreads, params.commissionBps, params.slippageBps, 2);
  const c2Reg2 = computeRegimeMetrics(g2Pos, oosRets, oosSpreads, oosRegimes, params.commissionBps, params.slippageBps, 2);
  const g2Gate = evaluateGate(c2_1.metrics, c2_2.metrics, c2Reg2, b1.metrics, b2.metrics, bReg2);

  return {
    nBars,
    oosBars: oosRets.length,
    purgeGapBars,
    embargoBars,
    folds,
    baseline: {
      label: 'Gen 0 · Benchmark Floor',
      stage: 'benchmark_floor',
      curve1x: b1.curve,
      curve2x: b2.curve,
      metrics1x: b1.metrics,
      metrics2x: b2.metrics,
      regimeMetrics2x: bReg2,
    },
    gen1Churn: {
      label: 'Gen 1 · High-Turnover Churn',
      stage: g1Gate.promoted ? 'promoted' : 'rejected',
      curve1x: c1_1.curve,
      curve2x: c1_2.curve,
      metrics1x: c1_1.metrics,
      metrics2x: c1_2.metrics,
      regimeMetrics2x: c1Reg2,
      promotion: g1Gate,
    },
    gen2RegimeAware: {
      label: 'Gen 2 · Regime-Conditional',
      stage: g2Gate.promoted ? 'promoted' : 'rejected',
      curve1x: c2_1.curve,
      curve2x: c2_2.curve,
      metrics1x: c2_1.metrics,
      metrics2x: c2_2.metrics,
      regimeMetrics2x: c2Reg2,
      promotion: g2Gate,
    },
    dataSourceLabel: `SYNTHETIC · QQQ-SYNTH · 5m (${nBars.toLocaleString()} simulated bars)`,
  };
}

function getBarsPerYear(interval: string, assetClass: string): number {
  const isCrypto = assetClass === 'crypto';
  if (interval === '1mo') return 12;
  if (interval === '1wk') return 52;
  if (interval === '1d') return isCrypto ? 365 : 252;
  if (interval === '60m') return isCrypto ? 24 * 365 : 6.5 * 252;
  if (interval === '15m') return isCrypto ? 96 * 365 : 26 * 252;
  return isCrypto ? 288 * 365 : 78 * 252;
}

function quantile(sortedVals: number[], q: number): number {
  if (sortedVals.length === 0) return 0;
  const pos = Math.max(0, Math.min(1, q)) * (sortedVals.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(sortedVals.length - 1, lo + 1);
  const frac = pos - lo;
  return sortedVals[lo] * (1 - frac) + sortedVals[hi] * frac;
}

/**
 * Strictly causal purged walk-forward runner operating on REAL historical OHLCV + spread bars.
 * Regime thresholds and AR(1) coefficients are fit strictly on each fold's training slice.
 */
export function runWalkForwardOnRealBars(
  rawBars: HistoricalBar[],
  meta: HistoricalDatasetMeta,
  params: SimParams
): WalkForwardSimulationResult {
  const barsPerYear = getBarsPerYear(meta.interval, meta.asset_class);
  const nBars = rawBars.length;
  const rets: number[] = [0];
  const spreads: number[] = [];
  const rollingVol: number[] = [];

  for (let i = 0; i < nBars; i++) {
    const b = rawBars[i];
    if (i > 0) {
      const prev = rawBars[i - 1].close;
      const r = prev > 0 ? Math.max(-0.25, Math.min(0.25, b.close / prev - 1)) : 0;
      rets.push(Number.isFinite(r) ? r : 0);
    }
    const mid = 0.5 * (b.bid + b.ask);
    const spr = mid > 0 && b.ask >= b.bid ? ((b.ask - b.bid) / mid) * 10000 : meta.avg_spread_bps;
    spreads.push(Math.max(0, Number.isFinite(spr) ? spr : 0));

    // Strictly causal 12-bar realized volatility
    const start = Math.max(0, i - 11);
    let sum = 0;
    let cnt = 0;
    for (let j = start; j <= i; j++) {
      sum += rets[j];
      cnt += 1;
    }
    const mean = cnt > 0 ? sum / cnt : 0;
    let varSum = 0;
    for (let j = start; j <= i; j++) varSum += (rets[j] - mean) ** 2;
    rollingVol.push(cnt > 1 ? Math.sqrt(varSum / cnt) : 0);
  }

  const purgeGapBars = Math.min(params.maxHoldBars + 1, Math.max(2, Math.floor(nBars * 0.02)));
  const embargoBars = Math.min(12, Math.max(1, Math.floor(nBars * 0.01)));
  const nFolds = nBars >= 300 ? 3 : 2;
  const valSize = Math.max(20, Math.floor(nBars * (nFolds === 3 ? 0.14 : 0.2)));

  const folds: WalkForwardSimulationResult['folds'] = [];
  const oosRets: number[] = [];
  const oosSpreads: number[] = [];
  const oosRegimes: RegimeName[] = [];
  const oosCanEnter: boolean[] = [];
  const baseScores: number[] = [];
  const gen1Scores: number[] = [];
  const gen2Scores: number[] = [];

  for (let f = 0; f < nFolds; f++) {
    const valEnd = nBars - (nFolds - 1 - f) * valSize;
    const valStart = valEnd - valSize;
    const trainEnd = valStart - purgeGapBars;
    if (trainEnd < 30 || valStart < 0 || valEnd > nBars) continue;

    // Fit volatility regime cutoffs strictly on training slice
    const trVolSorted = rollingVol.slice(0, trainEnd).sort((a, b) => a - b);
    const lowCut = quantile(trVolSorted, 0.45);
    const crisisCut = quantile(trVolSorted, 0.82);
    const classify = (v: number): RegimeName =>
      v >= crisisCut ? 'crisis_spike' : v >= lowCut ? 'high_vol_chop' : 'low_vol_trend';

    let gNum = 0;
    let gDen = 1e-9;
    const rNum: Record<RegimeName, number> = { low_vol_trend: 0, high_vol_chop: 0, crisis_spike: 0 };
    const rDen: Record<RegimeName, number> = { low_vol_trend: 1e-9, high_vol_chop: 1e-9, crisis_spike: 1e-9 };

    for (let i = 1; i < trainEnd; i++) {
      const x = rets[i - 1];
      const y = rets[i];
      const reg = classify(rollingVol[i - 1]);
      gNum += x * y;
      gDen += x * x;
      rNum[reg] += x * y;
      rDen[reg] += x * x;
    }

    const globalBeta = Math.max(-0.8, Math.min(0.8, gNum / gDen));
    const regBeta: Record<RegimeName, number> = {
      low_vol_trend: Math.max(-0.8, Math.min(0.8, rNum.low_vol_trend / rDen.low_vol_trend)),
      high_vol_chop: Math.max(-0.8, Math.min(0.8, rNum.high_vol_chop / rDen.high_vol_chop)),
      crisis_spike: Math.max(-0.8, Math.min(0.8, rNum.crisis_spike / rDen.crisis_spike)),
    };

    const regCounts: Record<RegimeName, number> = {
      low_vol_trend: 0,
      high_vol_chop: 0,
      crisis_spike: 0,
    };

    for (let i = valStart; i < valEnd; i++) {
      const laggedRet = rets[i - 1];
      const reg = classify(rollingVol[i - 1]);
      regCounts[reg] += 1;
      oosRets.push(rets[i]);
      oosSpreads.push(spreads[i]);
      oosRegimes.push(reg);
      oosCanEnter.push(true);

      baseScores.push(globalBeta * laggedRet);
      gen1Scores.push(0.00065 * Math.sin(i * 1.9) + 0.1 * laggedRet);
      gen2Scores.push(regBeta[reg] * laggedRet);
    }

    folds.push({
      foldId: f,
      trainCount: trainEnd,
      valCount: valEnd - valStart,
      regimes: regCounts,
    });
  }

  const thr = params.entryThresholdBps / 10000;
  const basePos = scoresToPositions(baseScores, oosCanEnter, thr, params.maxHoldBars);
  const g1Pos = scoresToPositions(gen1Scores, oosCanEnter, thr, params.maxHoldBars);
  const g2Pos = scoresToPositions(gen2Scores, oosCanEnter, thr * 1.15, params.maxHoldBars);

  const b1 = computeMetrics(basePos, oosRets, oosSpreads, params.commissionBps, params.slippageBps, 1, barsPerYear);
  const b2 = computeMetrics(basePos, oosRets, oosSpreads, params.commissionBps, params.slippageBps, 2, barsPerYear);
  const bReg2 = computeRegimeMetrics(basePos, oosRets, oosSpreads, oosRegimes, params.commissionBps, params.slippageBps, 2, barsPerYear);

  const c1_1 = computeMetrics(g1Pos, oosRets, oosSpreads, params.commissionBps, params.slippageBps, 1, barsPerYear);
  const c1_2 = computeMetrics(g1Pos, oosRets, oosSpreads, params.commissionBps, params.slippageBps, 2, barsPerYear);
  const c1Reg2 = computeRegimeMetrics(g1Pos, oosRets, oosSpreads, oosRegimes, params.commissionBps, params.slippageBps, 2, barsPerYear);
  const g1Gate = evaluateGate(c1_1.metrics, c1_2.metrics, c1Reg2, b1.metrics, b2.metrics, bReg2);

  const c2_1 = computeMetrics(g2Pos, oosRets, oosSpreads, params.commissionBps, params.slippageBps, 1, barsPerYear);
  const c2_2 = computeMetrics(g2Pos, oosRets, oosSpreads, params.commissionBps, params.slippageBps, 2, barsPerYear);
  const c2Reg2 = computeRegimeMetrics(g2Pos, oosRets, oosSpreads, oosRegimes, params.commissionBps, params.slippageBps, 2, barsPerYear);
  const g2Gate = evaluateGate(c2_1.metrics, c2_2.metrics, c2Reg2, b1.metrics, b2.metrics, bReg2);

  const sprTag = meta.spread_source === 'observed_bid_ask' ? 'observed bid/ask' : meta.spread_source === 'provided_spread_bps' ? 'provided spread' : 'causal est. spread';

  return {
    nBars,
    oosBars: oosRets.length,
    purgeGapBars,
    embargoBars,
    folds,
    baseline: {
      label: 'Gen 0 · Benchmark Floor',
      stage: 'benchmark_floor',
      curve1x: b1.curve,
      curve2x: b2.curve,
      metrics1x: b1.metrics,
      metrics2x: b2.metrics,
      regimeMetrics2x: bReg2,
    },
    gen1Churn: {
      label: 'Gen 1 · High-Turnover Churn',
      stage: g1Gate.promoted ? 'promoted' : 'rejected',
      curve1x: c1_1.curve,
      curve2x: c1_2.curve,
      metrics1x: c1_1.metrics,
      metrics2x: c1_2.metrics,
      regimeMetrics2x: c1Reg2,
      promotion: g1Gate,
    },
    gen2RegimeAware: {
      label: 'Gen 2 · Regime-Conditional',
      stage: g2Gate.promoted ? 'promoted' : 'rejected',
      curve1x: c2_1.curve,
      curve2x: c2_2.curve,
      metrics1x: c2_1.metrics,
      metrics2x: c2_2.metrics,
      regimeMetrics2x: c2Reg2,
      promotion: g2Gate,
    },
    dataSourceLabel: `REAL · ${meta.symbol} · ${meta.interval} · ${meta.start_date}→${meta.end_date} (${meta.bar_count.toLocaleString()} bars · ${sprTag})`,
  };
}

export function createSeedVaultArtifacts(): QuantArtifact[] {
  return [
    {
      id: 'gen0_ridge_floor_f5487f4a',
      generation: 0,
      label: 'QQQ-SYNTH Baseline Floor (Global Ridge)',
      backend: 'ridge_floor',
      stage: 'benchmark_floor',
      symbol: 'QQQ-SYNTH',
      assetClass: 'equities',
      featureSchemaHash: '9c3a7e1f4d20b8a6',
      hiddenLayers: [],
      activation: 'linear',
      metrics1x: {
        sharpe: 11.419,
        sortino: 19.154,
        maxDrawdown: -0.0745,
        profitFactor: 1.39,
        winRate: 0.555,
        totalReturn: 0.5694,
        avgTurnover: 0.142,
        tradeCount: 170,
        feeMultiplier: 1,
      },
      metrics2x: {
        sharpe: 8.812,
        sortino: 14.533,
        maxDrawdown: -0.1041,
        profitFactor: 1.32,
        winRate: 0.543,
        totalReturn: 0.4173,
        avgTurnover: 0.142,
        tradeCount: 170,
        feeMultiplier: 2,
      },
      regimeMetrics2x: {
        low_vol_trend: { sharpe: 22.826, sortino: 39.201, maxDrawdown: -0.0156, profitFactor: 1.8, winRate: 0.608, totalReturn: 0.1458, avgTurnover: 0.09, tradeCount: 67, feeMultiplier: 2 },
        high_vol_chop: { sharpe: -9.533, sortino: -13.005, maxDrawdown: -0.1321, profitFactor: 0.84, winRate: 0.472, totalReturn: -0.1123, avgTurnover: 0.16, tradeCount: 78, feeMultiplier: 2 },
        crisis_spike: { sharpe: 21.228, sortino: 37.745, maxDrawdown: -0.0594, profitFactor: 1.66, winRate: 0.535, totalReturn: 0.383, avgTurnover: 0.18, tradeCount: 32, feeMultiplier: 2 },
      },
      promotion: {
        promoted: true,
        reasons: ['Registered mandatory benchmark floor from demo_run.py.'],
        regimesBeaten: [],
        overallSharpeDelta: 0,
        stress2xSharpeDelta: 0,
      },
      savedAt: 'demo_run.py · verified',
    },
    {
      id: 'gen2_torch_mlp_6289adcf',
      generation: 2,
      label: 'Regime-Conditional 2h Net-Return Model',
      backend: 'torch_mlp',
      stage: 'promoted',
      symbol: 'QQQ-SYNTH',
      assetClass: 'equities',
      featureSchemaHash: '9c3a7e1f4d20b8a6',
      hiddenLayers: [64, 32],
      activation: 'gelu',
      metrics1x: {
        sharpe: 12.758,
        sortino: 21.723,
        maxDrawdown: -0.0699,
        profitFactor: 1.43,
        winRate: 0.556,
        totalReturn: 0.6506,
        avgTurnover: 0.136,
        tradeCount: 164,
        feeMultiplier: 1,
      },
      metrics2x: {
        sharpe: 10.084,
        sortino: 16.834,
        maxDrawdown: -0.0992,
        profitFactor: 1.36,
        winRate: 0.544,
        totalReturn: 0.4863,
        avgTurnover: 0.136,
        tradeCount: 164,
        feeMultiplier: 2,
      },
      regimeMetrics2x: {
        low_vol_trend: { sharpe: 21.41, sortino: 36.8, maxDrawdown: -0.017, profitFactor: 1.76, winRate: 0.59, totalReturn: 0.134, avgTurnover: 0.08, tradeCount: 62, feeMultiplier: 2 },
        high_vol_chop: { sharpe: -4.12, sortino: -6.11, maxDrawdown: -0.088, profitFactor: 0.93, winRate: 0.49, totalReturn: -0.042, avgTurnover: 0.12, tradeCount: 68, feeMultiplier: 2 },
        crisis_spike: { sharpe: 23.04, sortino: 40.9, maxDrawdown: -0.052, profitFactor: 1.72, winRate: 0.55, totalReturn: 0.402, avgTurnover: 0.15, tradeCount: 34, feeMultiplier: 2 },
      },
      promotion: {
        promoted: true,
        reasons: ['Passed all 1x/2x fee, drawdown, and multi-regime gates.'],
        regimesBeaten: ['crisis_spike', 'high_vol_chop'],
        overallSharpeDelta: 1.339,
        stress2xSharpeDelta: 1.272,
      },
      savedAt: 'demo_run.py · verified',
    },
    {
      id: 'gen1_torch_mlp_df1dd406',
      generation: 1,
      label: 'High-Turnover Oscillating Noise Candidate',
      backend: 'torch_mlp',
      stage: 'rejected',
      symbol: 'QQQ-SYNTH',
      assetClass: 'equities',
      featureSchemaHash: '9c3a7e1f4d20b8a6',
      hiddenLayers: [64, 32],
      activation: 'relu',
      metrics1x: {
        sharpe: -7.049,
        sortino: -10.588,
        maxDrawdown: -0.3616,
        profitFactor: 0.87,
        winRate: 0.429,
        totalReturn: -0.2481,
        avgTurnover: 0.89,
        tradeCount: 834,
        feeMultiplier: 1,
      },
      metrics2x: {
        sharpe: -23.152,
        sortino: -30.945,
        maxDrawdown: -0.6184,
        profitFactor: 0.59,
        winRate: 0.347,
        totalReturn: -0.6099,
        avgTurnover: 0.89,
        tradeCount: 834,
        feeMultiplier: 2,
      },
      regimeMetrics2x: {
        low_vol_trend: { sharpe: -18.2, sortino: -25.4, maxDrawdown: -0.34, profitFactor: 0.62, winRate: 0.36, totalReturn: -0.26, avgTurnover: 0.88, tradeCount: 312, feeMultiplier: 2 },
        high_vol_chop: { sharpe: -24.5, sortino: -32.1, maxDrawdown: -0.42, profitFactor: 0.55, winRate: 0.33, totalReturn: -0.31, avgTurnover: 0.91, tradeCount: 365, feeMultiplier: 2 },
        crisis_spike: { sharpe: -26.8, sortino: -35.0, maxDrawdown: -0.29, profitFactor: 0.61, winRate: 0.35, totalReturn: -0.18, avgTurnover: 0.87, tradeCount: 157, feeMultiplier: 2 },
      },
      promotion: {
        promoted: false,
        reasons: [
          'Failed 1x-fee Sharpe floor (-7.049 <= baseline 11.419).',
          'Failed 2x-fee stress Sharpe (-23.152 vs baseline 8.812).',
          '2x-fee profit factor <= 1.0 (0.590).',
          '2x-fee max drawdown -0.618 breached limit -0.250.',
          'Beat baseline in 0 regimes at 2x fees (required 2).',
        ],
        regimesBeaten: [],
        overallSharpeDelta: -18.468,
        stress2xSharpeDelta: -31.964,
      },
      savedAt: 'demo_run.py · verified',
    },
  ];
}
