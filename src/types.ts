export type VaultStage = 'benchmark_floor' | 'promoted' | 'rejected' | 'candidate';
export type AssetClass = 'equities' | 'fx' | 'crypto';
export type RegimeName = 'low_vol_trend' | 'high_vol_chop' | 'crisis_spike';

export type SourceMode = 'simulation' | 'self_train' | 'demo';
export type GateStatus = 'PROBATION' | 'SURVIVING' | 'DESK-ELIGIBLE' | 'PRUNED';
export type TenureStage = 'Rookie' | 'Validated' | 'Tenured' | 'Senior' | 'Desk-Veteran';
export type ResidencyTier = 'active' | 'resident' | 'vaulted';
export type DeskEligibilityStatus =
  | 'DESK-ELIGIBLE'
  | 'BELOW_SURVIVAL'
  | 'BELOW_DESK_BAND'
  | 'OVERFIT_SUSPECT'
  | 'GATE_FAILED'
  | 'INTEGRITY_FAILED';

export interface HardwareBudget {
  deviceClass: 'workstation' | 'desktop' | 'tablet' | 'mobile';
  totalRamGb: number;
  vramGb: number;
  cpuCores: number;
  freeStorageGb: number;
  perBrainRamMb: number;
  perBrainDiskMb: number;
  hardwareCeiling: number;
  activeSlots: number;
  residentLimit: number;
  vaultLimit: number;
  limitSource: 'physical' | 'user_configured';
}

export interface SurvivalState {
  survived: boolean;
  effectivenessPct: number;
  tenureStage: TenureStage;
  tenureLevel: number;
  currentIncrement: number;
  nextIncrement: number | null;
  consecutivePasses: number;
  demotedReason: string | null;
}

export interface MonthlyFiscalPoint {
  ym: string; // "YYYY-MM" inside 2001-01..2026-12
  pnl: number;
  cumReturn: number;
  drawdown: number;
  winRate: number;
  trades: number;
  sourceMode: SourceMode;
}

export interface DeskExportEligibility {
  eligible: boolean;
  status: DeskEligibilityStatus;
  reason: string;
  requiresQaAudit: boolean;
}

export interface ColinBrainRecord {
  artifactId: string;
  brainIndex: number; // 1-based sequential index
  displayName: string; // Canonical: "Colin #1", "Colin #2", ...
  lineageHash: string; // Immutable SHA-256 prefix tying back to vault artifact
  sourceMode: SourceMode;
  symbol: string;
  backend: 'xgboost' | 'torch_mlp' | 'ridge_floor';
  effectivenessPct: number; // Win-efficiency % [0..100]
  sharpe1x: number;
  sharpe2x: number;
  maxDrawdown2x: number;
  profitFactor2x: number;
  tradeCount: number;
  stressGatePassed: boolean;
  integrityVerified: boolean;
  pinnedBenchmark: boolean;
  residency: ResidencyTier;
  gateStatus: GateStatus;
  survival: SurvivalState;
  deskExport: DeskExportEligibility;
  dataStartYm: string;
  dataEndYm: string;
  createdAt: string;
}

export interface BacktestMetrics {
  sharpe: number;
  sortino: number;
  maxDrawdown: number;
  profitFactor: number;
  winRate: number;
  totalReturn: number;
  avgTurnover: number;
  tradeCount: number;
  feeMultiplier: number;
}

export interface PromotionDecision {
  promoted: boolean;
  reasons: string[];
  regimesBeaten: RegimeName[];
  overallSharpeDelta: number;
  stress2xSharpeDelta: number;
}

export interface QuantArtifact {
  id: string;
  generation: number;
  label: string;
  backend: 'xgboost' | 'torch_mlp' | 'ridge_floor';
  stage: VaultStage;
  symbol: string;
  assetClass: AssetClass;
  featureSchemaHash: string;
  hiddenLayers: number[];
  activation: string;
  metrics1x: BacktestMetrics;
  metrics2x: BacktestMetrics;
  regimeMetrics2x: Record<RegimeName, BacktestMetrics>;
  promotion: PromotionDecision;
  savedAt: string;
}

export interface QuantFileMeta {
  key: string;
  label: string;
  role: string;
  bytes: number;
  lines: number;
}

export interface QuantFileDetail extends QuantFileMeta {
  content: string;
}

export interface SimParams {
  commissionBps: number;
  slippageBps: number;
  maxHoldBars: number;
  entryThresholdBps: number;
  seed: number;
}

export interface EquitySeries {
  label: string;
  stage: VaultStage;
  curve1x: number[];
  curve2x: number[];
  metrics1x: BacktestMetrics;
  metrics2x: BacktestMetrics;
  regimeMetrics2x: Record<RegimeName, BacktestMetrics>;
  promotion?: PromotionDecision;
}

export interface WalkForwardSimulationResult {
  nBars: number;
  oosBars: number;
  purgeGapBars: number;
  embargoBars: number;
  folds: Array<{
    foldId: number;
    trainCount: number;
    valCount: number;
    regimes: Record<RegimeName, number>;
  }>;
  baseline: EquitySeries;
  gen1Churn: EquitySeries;
  gen2RegimeAware: EquitySeries;
  dataSourceLabel?: string;
}

export interface HistoricalBar {
  timestamp: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  bid: number;
  ask: number;
}

export interface HistoricalDatasetMeta {
  dataset_id: string;
  symbol: string;
  interval: string;
  asset_class: AssetClass;
  source: string;
  spread_source: string;
  bar_count: number;
  skipped_rows: number;
  sanitized_count: number;
  start_date: string;
  end_date: string;
  avg_spread_bps: number;
  sha256: string;
  csv_path: string;
}

export interface LoadedHistoricalDataset {
  metadata: HistoricalDatasetMeta;
  bars: HistoricalBar[];
}

