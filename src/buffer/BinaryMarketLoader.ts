/**
 * Real-World Historical Market Loader — 19-Asset Global Macro & Crypto Catalog (2000–2026).
 *
 * ZERO SYNTHETIC FALLBACK:
 * - Only genuinely bundled Yahoo Finance historical CSV files (`qqq_5m_yahoo`, `qqq_1d_yahoo`,
 *   `spy_1d_yahoo`) are served from `/api/quant/history/datasets/*`.
 * - All remaining 16 global macro, FX, commodity, rates/vol, and crypto assets are strictly
 *   marked `bundled: false` (upload real CSV/JSON) — never replaced with synthetic random walks.
 */
import { HistoricalBar, HistoricalDatasetMeta } from '../types';
import { IngestedBar, IngestedDataset, ingestUploadedFileText } from './CustomDatasetIngestor';

export type MacroAssetGroup =
  | 'equities'
  | 'rates_vol'
  | 'commodities'
  | 'fx'
  | 'crypto';

export interface MarketCatalogEntry {
  datasetId: string;
  symbol: string;
  name: string;
  interval: string;
  assetClass: 'equities' | 'crypto' | 'fx';
  group: MacroAssetGroup;
  bundled: boolean;
  note: string;
}

export const MACRO_GROUP_LABELS: Record<MacroAssetGroup, string> = {
  equities: 'UK, EU & US Equities (5)',
  rates_vol: 'Rates, Credit & Vol (4)',
  commodities: 'Commodities & Hedges (3)',
  fx: 'G10 FX & Dollar (4)',
  crypto: 'Crypto Majors (3)',
};

/**
 * Exact 19-Asset Global Macro & Crypto Real-World Dataset Catalog (2000–2026).
 */
export const MARKET_ASSET_CATALOG: readonly MarketCatalogEntry[] = [
  // 1. UK, European & US Equities (5)
  {
    datasetId: 'ftse_100_upload',
    symbol: '^FTSE',
    name: 'FTSE 100 UK/London',
    interval: '1d/5m',
    assetClass: 'equities',
    group: 'equities',
    bundled: false,
    note: 'Upload real ^FTSE CSV/JSON (zero synthetic fallback)',
  },
  {
    datasetId: 'dax_40_upload',
    symbol: '^GDAXI',
    name: 'DAX 40 Eurozone',
    interval: '1d/5m',
    assetClass: 'equities',
    group: 'equities',
    bundled: false,
    note: 'Upload real ^GDAXI CSV/JSON (zero synthetic fallback)',
  },
  {
    datasetId: 'qqq_1d_yahoo',
    symbol: 'QQQ',
    name: 'Nasdaq-100 ETF',
    interval: '1d',
    assetClass: 'equities',
    group: 'equities',
    bundled: true,
    note: 'Real Yahoo Finance 2000–2026 daily bars (bundled)',
  },
  {
    datasetId: 'spy_1d_yahoo',
    symbol: 'SPY',
    name: 'S&P 500 ETF',
    interval: '1d',
    assetClass: 'equities',
    group: 'equities',
    bundled: true,
    note: 'Real Yahoo Finance 2000–2026 daily bars (bundled)',
  },
  {
    datasetId: 'iwm_upload',
    symbol: 'IWM',
    name: 'Russell 2000 Small-Cap',
    interval: '1d/5m',
    assetClass: 'equities',
    group: 'equities',
    bundled: false,
    note: 'Upload real IWM CSV/JSON (zero synthetic fallback)',
  },

  // 2. Sovereign Rates, Credit & Volatility Macro (4)
  {
    datasetId: 'tlt_upload',
    symbol: 'TLT',
    name: '20+Y US Treasuries',
    interval: '1d/5m',
    assetClass: 'equities',
    group: 'rates_vol',
    bundled: false,
    note: 'Upload real TLT CSV/JSON (zero synthetic fallback)',
  },
  {
    datasetId: 'ief_upload',
    symbol: 'IEF',
    name: '7–10Y US Treasuries',
    interval: '1d/5m',
    assetClass: 'equities',
    group: 'rates_vol',
    bundled: false,
    note: 'Upload real IEF CSV/JSON (zero synthetic fallback)',
  },
  {
    datasetId: 'hyg_upload',
    symbol: 'HYG',
    name: 'High-Yield Credit',
    interval: '1d/5m',
    assetClass: 'equities',
    group: 'rates_vol',
    bundled: false,
    note: 'Upload real HYG CSV/JSON (zero synthetic fallback)',
  },
  {
    datasetId: 'vix_upload',
    symbol: '^VIX',
    name: 'CBOE Volatility Index',
    interval: '1d/5m',
    assetClass: 'equities',
    group: 'rates_vol',
    bundled: false,
    note: 'Upload real ^VIX CSV/JSON (zero synthetic fallback)',
  },

  // 3. Commodities & Inflation Hedges (3)
  {
    datasetId: 'gld_upload',
    symbol: 'GLD',
    name: 'Gold Spot/ETF',
    interval: '1d/5m',
    assetClass: 'equities',
    group: 'commodities',
    bundled: false,
    note: 'Upload real GLD CSV/JSON (zero synthetic fallback)',
  },
  {
    datasetId: 'clf_upload',
    symbol: 'CL=F',
    name: 'WTI Crude Oil',
    interval: '1d/5m',
    assetClass: 'equities',
    group: 'commodities',
    bundled: false,
    note: 'Upload real CL=F CSV/JSON (zero synthetic fallback)',
  },
  {
    datasetId: 'hgf_upload',
    symbol: 'HG=F',
    name: 'Copper Industrial',
    interval: '1d/5m',
    assetClass: 'equities',
    group: 'commodities',
    bundled: false,
    note: 'Upload real HG=F CSV/JSON (zero synthetic fallback)',
  },

  // 4. G10 FX & Dollar Liquidity (4)
  {
    datasetId: 'dxy_upload',
    symbol: 'DX-Y.NYB',
    name: 'US Dollar Index (DXY)',
    interval: '1d/5m',
    assetClass: 'fx',
    group: 'fx',
    bundled: false,
    note: 'Upload real DXY CSV/JSON (zero synthetic fallback)',
  },
  {
    datasetId: 'gbpusd_upload',
    symbol: 'GBPUSD=X',
    name: 'GBP/USD Cable',
    interval: '1d/5m',
    assetClass: 'fx',
    group: 'fx',
    bundled: false,
    note: 'Upload real GBPUSD=X CSV/JSON (zero synthetic fallback)',
  },
  {
    datasetId: 'eurusd_upload',
    symbol: 'EURUSD=X',
    name: 'EUR/USD Spot',
    interval: '1d/5m',
    assetClass: 'fx',
    group: 'fx',
    bundled: false,
    note: 'Upload real EURUSD=X CSV/JSON (zero synthetic fallback)',
  },
  {
    datasetId: 'usdjpy_upload',
    symbol: 'USDJPY=X',
    name: 'USD/JPY Carry',
    interval: '1d/5m',
    assetClass: 'fx',
    group: 'fx',
    bundled: false,
    note: 'Upload real USDJPY=X CSV/JSON (zero synthetic fallback)',
  },

  // 5. Blue-Chip Crypto Majors (3 — 24/7 liquidity rules)
  {
    datasetId: 'btc_usd_upload',
    symbol: 'BTC-USD',
    name: 'Bitcoin (24/7)',
    interval: '5m/1d',
    assetClass: 'crypto',
    group: 'crypto',
    bundled: false,
    note: 'Upload real BTC-USD CSV/JSON (zero synthetic fallback)',
  },
  {
    datasetId: 'eth_usd_upload',
    symbol: 'ETH-USD',
    name: 'Ethereum (24/7)',
    interval: '5m/1d',
    assetClass: 'crypto',
    group: 'crypto',
    bundled: false,
    note: 'Upload real ETH-USD CSV/JSON (zero synthetic fallback)',
  },
  {
    datasetId: 'sol_usd_upload',
    symbol: 'SOL-USD',
    name: 'Solana (24/7)',
    interval: '5m/1d',
    assetClass: 'crypto',
    group: 'crypto',
    bundled: false,
    note: 'Upload real SOL-USD CSV/JSON (zero synthetic fallback)',
  },
];

/** Extra bundled intraday 5m feed linked to QQQ for rapid scalping simulations. */
export const BUNDLED_INTRADAY_FEEDS: readonly MarketCatalogEntry[] = [
  {
    datasetId: 'qqq_5m_yahoo',
    symbol: 'QQQ',
    name: 'Nasdaq-100 Intraday 5m',
    interval: '5m',
    assetClass: 'equities',
    group: 'equities',
    bundled: true,
    note: 'Real Yahoo Finance 5m intraday bars (bundled)',
  },
];

export const ALL_BUNDLED_DATASET_IDS = ['qqq_1d_yahoo', 'qqq_5m_yahoo', 'spy_1d_yahoo'] as const;

export function convertHistoricalBarsToIngested(
  meta: HistoricalDatasetMeta,
  bars: HistoricalBar[]
): IngestedDataset {
  const converted: IngestedBar[] = [];
  let spreadSum = 0;
  for (let i = 0; i < bars.length; i++) {
    const b = bars[i];
    const ms = Date.parse(b.timestamp);
    if (!Number.isFinite(ms) || !Number.isFinite(b.close) || b.close <= 0) continue;
    const bid = Number.isFinite(b.bid) && b.bid > 0 ? b.bid : b.close;
    const ask = Number.isFinite(b.ask) && b.ask >= bid ? b.ask : bid;
    const mid = 0.5 * (bid + ask);
    spreadSum += mid > 0 ? ((ask - bid) / mid) * 10000 : 0;
    converted.push({
      timestampMs: ms,
      timestampIso: b.timestamp,
      open: Number.isFinite(b.open) && b.open > 0 ? b.open : b.close,
      high: Math.max(b.high || b.close, b.open || b.close, b.close),
      low: Math.min(b.low || b.close, b.open || b.close, b.close),
      close: b.close,
      volume: Number.isFinite(b.volume) && b.volume >= 0 ? b.volume : 0,
      bid,
      ask,
      customFactors: [],
    });
  }
  return {
    datasetId: meta.dataset_id,
    symbol: meta.symbol,
    interval: meta.interval,
    assetClass: meta.asset_class,
    source: 'bundled_real',
    barCount: converted.length,
    skippedRows: meta.skipped_rows,
    sanitizedCount: meta.sanitized_count,
    startDate: meta.start_date,
    endDate: meta.end_date,
    avgSpreadBps: converted.length > 0 ? Number((spreadSum / converted.length).toFixed(3)) : meta.avg_spread_bps,
    customFactorNames: [],
    sha256: meta.sha256,
    bars: converted,
  };
}

export async function loadBundledRealDataset(datasetId: string): Promise<IngestedDataset> {
  const res = await fetch(`/api/quant/history/datasets/${encodeURIComponent(datasetId)}`);
  if (!res.ok) {
    throw new Error(`Unable to load real dataset '${datasetId}' (HTTP ${res.status}).`);
  }
  const contentType = res.headers.get('content-type') || '';
  if (!contentType.includes('application/json')) {
    throw new Error(`Real dataset endpoint '${datasetId}' returned non-JSON response (${contentType || 'unknown'}).`);
  }
  const payload = (await res.json()) as { metadata: HistoricalDatasetMeta; bars: HistoricalBar[] };
  if (!payload || !payload.metadata || !Array.isArray(payload.bars) || payload.bars.length === 0) {
    throw new Error(`Real dataset '${datasetId}' returned empty OHLCV bars.`);
  }
  return convertHistoricalBarsToIngested(payload.metadata, payload.bars);
}

export async function loadUserUploadedFile(
  file: File,
  symbolOverride?: string,
  intervalOverride?: string
): Promise<IngestedDataset> {
  const text = await file.text();
  return ingestUploadedFileText(file.name, text, symbolOverride, intervalOverride);
}

export function indexCrossAssetCloseSeries(dataset: IngestedDataset): Float64Array {
  const out = new Float64Array(dataset.bars.length);
  for (let i = 0; i < dataset.bars.length; i++) out[i] = dataset.bars[i].close;
  return out;
}
