/**
 * Shared zero-dependency types for the 24-Engine Quantitative Mathematical Matrix
 * and QuantKnowledgePacket unified tensor (`BASE_MATRIX_FEATURE_COUNT = 48`).
 */

export type RegimeClusterId = 0 | 1 | 2;
export type RegimeClusterLabel =
  | 'CLUSTER_0_LOW_VOL_TREND'
  | 'CLUSTER_1_HIGH_VOL_CHOP'
  | 'CLUSTER_2_CRISIS_SPIKE';

export type SessionPhaseLabel =
  | 'OPEN_AUCTION'
  | 'MIDDAY_LULL'
  | 'POWER_HOUR'
  | 'CLOSE_CUTOFF'
  | 'CRYPTO_24_7_ACTIVE'
  | 'CRYPTO_24_7_QUIET';

export interface MatrixSnapshot {
  // Engine 1: 1D Kalman State-Space Filter
  kalmanLevel: number;
  kalmanVelocity: number;
  kalmanInnovationZ: number;
  kalmanSnr: number;

  // Engine 2: Savitzky-Golay Causal Quadratic Smoother
  sgFiltered: number;
  sgSlope: number;
  sgBreakoutZ: number;

  // Engine 3: Gram-Schmidt Orthogonalizer
  orthoRet1: number;
  orthoRet3: number;
  orthoRet6: number;
  orthoRet12: number;

  // Engine 4: Order-Flow Imbalance & Amihud Illiquidity
  ofi: number;
  amihudIlliquidity: number;

  // Engine 5: VPIN Toxicity & Roll Effective Spread
  vpin: number;
  rollEffectiveSpreadBps: number;

  // Engine 6: Kyle's Lambda & Square-Root Execution Impact
  kyleLambda: number;
  sqrtImpactBps: number;

  // Engine 7: K-Means (k=3) Regime Clusterer
  clusterId: RegimeClusterId;
  clusterLabel: RegimeClusterLabel;
  vol12: number;
  vol36: number;

  // Engine 8: GARCH(1,1) & Yang-Zhang Volatility
  garchVol: number;
  yangZhangVol: number;

  // Engine 9: HAR-RV Heterogeneous Autoregressive Volatility
  harRvVol: number;
  harIntradayVar: number;
  harWeeklyVar: number;
  harMonthlyVar: number;

  // Engine 10: 3x3 Markov Transition Matrix & Viterbi HMM
  pBull: number;
  pChop: number;
  pCrisis: number;
  meanStayBars: number;

  // Engine 11: Bayesian Online Change-Point Detector (Adams & MacKay)
  changePointProb: number;
  runLengthMode: number;

  // Engine 12: 1D Hawkes Self-Exciting Point Process & BNS Jump-Diffusion
  hawkesIntensity: number;
  hawkesCascadeAlert: boolean;
  realizedVariance: number;
  bipowerVariation: number;
  jumpRatio: number;
  jumpDetected: boolean;

  // Engine 13: Hurst Exponent & Ornstein-Uhlenbeck Half-Life
  hurstExponent: number;
  ouHalfLifeBars: number;

  // Engine 14: Fractal Roughness (Katz Path Fractal Dimension [1.0, 2.0])
  fractalDimension: number;

  // Engine 15: Multi-Timeframe (5m / 1h / 1d) Confluence Aligner
  mtfConfluence: number;
  mtfTrend1h: number;
  mtfTrend1d: number;

  // Engine 16: Dominant-Cycle Spectral Analyzer (Goertzel/DFT)
  spectralCyclePower: number;
  spectralCyclePhase: number;

  // Engine 17: Rolling Shannon / Permutation Entropy
  shannonEntropy: number;
  permutationEntropy: number;

  // Engine 18: Cross-Asset Engle DCC & Lead-Lag
  dccCorrelation: number;
  crossAssetLeadLagZ: number;
  tailContagionScore: number;

  // Engine 19: Kalman Cointegration Spread Z-Score
  cointegrationSpreadZ: number;
  hedgeRatio: number;

  // Engine 20: Directional Transfer Entropy & Omega Tail Ratio
  transferEntropy: number;
  transferLeader: string;
  omegaRatio: number;

  // Engine 21: Recursive Skewness & Excess Kurtosis
  skewness: number;
  excessKurtosis: number;

  // Engine 22: Intraday Session & 24/7 Microstructure Encoder
  sessionSin: number;
  sessionCos: number;
  sessionPhase: SessionPhaseLabel;
}

export interface EngineLatencyEntry {
  engineNumber: number;
  name: string;
  totalMs: number;
  perBarUs: number;
}

export interface QuantKnowledgePacket {
  /** Pre-allocated fixed-width feature vector [BASE_MATRIX_FEATURE_COUNT + MAX_CUSTOM_FACTORS] */
  features: Float32Array;
  /** Number of active elements (BASE_MATRIX_FEATURE_COUNT + customFactorCount) */
  activeWidth: number;
  /** Locked deterministic schema hash tying model weights to exact engine + custom factor layout */
  featureSchemaHash: string;
  /** Always 24 when full matrix is fused */
  engineCoverage: number;
  /** Live human-readable diagnostic snapshot from all 24 engines */
  snapshot: MatrixSnapshot;
}

export const BASE_MATRIX_FEATURE_COUNT = 48;
export const MATRIX_ENGINE_COUNT = 24;

export const ENGINE_NAMES: readonly string[] = [
  '1D Kalman State-Space Filter',
  'Savitzky-Golay Causal Smoother',
  'Gram-Schmidt Orthogonalizer',
  'Order-Flow Imbalance & Amihud',
  'VPIN Toxicity & Roll Spread',
  'Kyle Lambda & Sqrt Impact',
  'K-Means (k=3) Regime Clusterer',
  'GARCH(1,1) & Yang-Zhang Vol',
  'HAR-RV Realized Volatility',
  '3x3 Markov Matrix & Viterbi HMM',
  'Bayesian Change-Point Detector',
  'Hawkes Cascade & BNS Jump-Diff',
  'Hurst Exponent & OU Half-Life',
  'Katz Fractal Roughness Dim',
  'Multi-Timeframe Confluence',
  'Goertzel Spectral Cycle Analyzer',
  'Shannon & Permutation Entropy',
  'Engle Cross-Asset DCC',
  'Kalman Cointegration Spread',
  'Transfer Entropy & Omega Ratio',
  'Recursive Skew & Excess Kurtosis',
  'Session Microstructure Encoder',
  'Logistic Meta-Label Filter',
  'Cornish-Fisher Sizer & Drift',
];
