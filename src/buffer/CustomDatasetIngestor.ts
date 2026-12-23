/**
 * Custom CSV / JSON Dataset & Factor Column Ingestor.
 *
 * Parses user-uploaded OHLCV files plus up to 16 custom factor columns,
 * sanitizes NaN/Inf/inverted spreads, and computes a real SHA-256 checksum
 * (WebCrypto in browser with pure-JS deterministic SHA-256 fallback).
 */
import { MAX_CUSTOM_FACTORS } from './CausalRingBuffer';

export interface IngestedBar {
  timestampMs: number;
  timestampIso: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  bid: number;
  ask: number;
  customFactors: number[];
}

export interface IngestedDataset {
  datasetId: string;
  symbol: string;
  interval: string;
  assetClass: 'equities' | 'crypto' | 'fx';
  source: 'bundled_real' | 'user_upload';
  barCount: number;
  skippedRows: number;
  sanitizedCount: number;
  startDate: string;
  endDate: string;
  avgSpreadBps: number;
  customFactorNames: string[];
  sha256: string;
  bars: IngestedBar[];
}

const STANDARD_COLS = new Set([
  'timestamp',
  'date',
  'datetime',
  'time',
  'open',
  'high',
  'low',
  'close',
  'adj close',
  'adj_close',
  'volume',
  'bid',
  'ask',
]);

/** Fast synchronous SHA-256 fallback (FIPS 180-4) so Node/sync tests & restricted WebViews work identically. */
export function sha256HexSync(input: string): string {
  const bytes = new TextEncoder().encode(input);
  const K = new Uint32Array([
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
  ]);
  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;

  const bitLen = bytes.length * 8;
  const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64;
  const buf = new Uint8Array(paddedLen);
  buf.set(bytes);
  buf[bytes.length] = 0x80;
  const view = new DataView(buf.buffer);
  view.setUint32(paddedLen - 8, Math.floor(bitLen / 0x100000000), false);
  view.setUint32(paddedLen - 4, bitLen >>> 0, false);

  const w = new Uint32Array(64);
  const rotr = (x: number, n: number) => (x >>> n) | (x << (32 - n));

  for (let i = 0; i < paddedLen; i += 64) {
    for (let t = 0; t < 16; t++) w[t] = view.getUint32(i + t * 4, false);
    for (let t = 16; t < 64; t++) {
      const s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >>> 3);
      const s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >>> 10);
      w[t] = (w[t - 16] + s0 + w[t - 7] + s1) >>> 0;
    }
    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;
    for (let t = 0; t < 64; t++) {
      const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + K[t] + w[t]) >>> 0;
      const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;
      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }
    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  return [h0, h1, h2, h3, h4, h5, h6, h7]
    .map((x) => x.toString(16).padStart(8, '0'))
    .join('');
}

function inferAssetClass(symbol: string): 'equities' | 'crypto' | 'fx' {
  const s = symbol.toUpperCase();
  if (s.includes('BTC') || s.includes('ETH') || s.includes('SOL') || s.endsWith('-USD')) return 'crypto';
  if (s.includes('EUR') || s.includes('JPY') || s.includes('GBP')) return 'fx';
  return 'equities';
}

function parseTimestamp(raw: unknown): { ms: number; iso: string } {
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    const ms = raw > 1e12 ? raw : raw * 1000;
    return { ms, iso: new Date(ms).toISOString() };
  }
  const str = String(raw ?? '').trim();
  const num = Number(str);
  if (str && Number.isFinite(num) && /^\d+(\.\d+)?$/.test(str)) {
    const ms = num > 1e12 ? num : num * 1000;
    return { ms, iso: new Date(ms).toISOString() };
  }
  const parsed = Date.parse(str);
  if (Number.isFinite(parsed)) {
    return { ms: parsed, iso: new Date(parsed).toISOString() };
  }
  return { ms: NaN, iso: '' };
}

function buildSanitizedBar(
  rawTs: unknown,
  rawO: unknown,
  rawH: unknown,
  rawL: unknown,
  rawC: unknown,
  rawV: unknown,
  rawBid: unknown,
  rawAsk: unknown,
  rawFactors: unknown[]
): { bar: IngestedBar | null; sanitized: number } {
  let sanitized = 0;
  const ts = parseTimestamp(rawTs);
  if (!Number.isFinite(ts.ms)) return { bar: null, sanitized: 0 };

  const c = Number(rawC);
  if (!Number.isFinite(c) || c <= 0) return { bar: null, sanitized: 0 };

  let o = Number(rawO);
  if (!Number.isFinite(o) || o <= 0) {
    o = c;
    sanitized += 1;
  }
  let h = Number(rawH);
  if (!Number.isFinite(h) || h <= 0) {
    h = Math.max(o, c);
    sanitized += 1;
  }
  let l = Number(rawL);
  if (!Number.isFinite(l) || l <= 0) {
    l = Math.min(o, c);
    sanitized += 1;
  }
  if (h < Math.max(o, c, l)) {
    h = Math.max(o, c, l);
    sanitized += 1;
  }
  if (l > Math.min(o, c, h)) {
    l = Math.min(o, c, h);
    sanitized += 1;
  }

  let v = Number(rawV);
  if (!Number.isFinite(v) || v < 0) {
    v = 0;
    sanitized += 1;
  }

  const rangeFrac = Math.min(0.005, Math.max(0.0001, (h - l) / Math.max(c, 1e-8) * 0.08));
  let b = Number(rawBid);
  let a = Number(rawAsk);
  if (!Number.isFinite(b) || b <= 0 || !Number.isFinite(a) || a <= 0) {
    b = c * (1 - rangeFrac * 0.5);
    a = c * (1 + rangeFrac * 0.5);
    sanitized += 1;
  } else if (a < b) {
    const mid = 0.5 * (a + b);
    b = mid * (1 - 0.00005);
    a = mid * (1 + 0.00005);
    sanitized += 1;
  }

  const customFactors: number[] = [];
  for (let i = 0; i < Math.min(MAX_CUSTOM_FACTORS, rawFactors.length); i++) {
    const fv = Number(rawFactors[i]);
    if (!Number.isFinite(fv)) {
      customFactors.push(0);
      sanitized += 1;
    } else {
      customFactors.push(fv);
    }
  }

  return {
    bar: {
      timestampMs: ts.ms,
      timestampIso: ts.iso,
      open: o,
      high: h,
      low: l,
      close: c,
      volume: v,
      bid: b,
      ask: a,
      customFactors,
    },
    sanitized,
  };
}

export function ingestCustomCsv(
  csvText: string,
  meta: { datasetId?: string; symbol: string; interval?: string; source?: 'bundled_real' | 'user_upload' }
): IngestedDataset {
  const lines = csvText.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  const firstNonEmpty = lines.findIndex((ln) => ln.trim().length > 0);
  if (firstNonEmpty < 0) {
    throw new Error('CSV dataset is empty.');
  }
  const headers = lines[firstNonEmpty].split(',').map((h) => h.trim().replace(/^"|"$/g, ''));
  const lower = headers.map((h) => h.toLowerCase());

  const idxTs = lower.findIndex((h) => h === 'timestamp' || h === 'date' || h === 'datetime' || h === 'time');
  const idxO = lower.indexOf('open');
  const idxH = lower.indexOf('high');
  const idxL = lower.indexOf('low');
  let idxC = lower.indexOf('close');
  if (idxC < 0) idxC = lower.indexOf('adj close');
  if (idxC < 0) idxC = lower.indexOf('adj_close');
  const idxV = lower.indexOf('volume');
  const idxBid = lower.indexOf('bid');
  const idxAsk = lower.indexOf('ask');

  if (idxTs < 0 || idxC < 0) {
    throw new Error('CSV must include timestamp/date and close columns.');
  }

  const factorIndices: number[] = [];
  const customFactorNames: string[] = [];
  for (let c = 0; c < headers.length; c++) {
    if (!STANDARD_COLS.has(lower[c]) && headers[c].length > 0 && customFactorNames.length < MAX_CUSTOM_FACTORS) {
      factorIndices.push(c);
      customFactorNames.push(headers[c]);
    }
  }

  const bars: IngestedBar[] = [];
  let skippedRows = 0;
  let sanitizedCount = 0;
  let spreadSum = 0;

  for (let r = firstNonEmpty + 1; r < lines.length; r++) {
    const line = lines[r].trim();
    if (!line) continue;
    const cols = line.split(',');
    const rawFactors = factorIndices.map((fi) => cols[fi] ?? '0');
    const { bar, sanitized } = buildSanitizedBar(
      cols[idxTs],
      idxO >= 0 ? cols[idxO] : cols[idxC],
      idxH >= 0 ? cols[idxH] : cols[idxC],
      idxL >= 0 ? cols[idxL] : cols[idxC],
      cols[idxC],
      idxV >= 0 ? cols[idxV] : 0,
      idxBid >= 0 ? cols[idxBid] : NaN,
      idxAsk >= 0 ? cols[idxAsk] : NaN,
      rawFactors
    );
    if (!bar) {
      skippedRows += 1;
      continue;
    }
    sanitizedCount += sanitized;
    const mid = 0.5 * (bar.bid + bar.ask);
    spreadSum += mid > 0 ? ((bar.ask - bar.bid) / mid) * 10000 : 0;
    bars.push(bar);
  }

  if (bars.length === 0) {
    throw new Error('No valid OHLCV rows parsed from CSV.');
  }
  bars.sort((a, b) => a.timestampMs - b.timestampMs);

  const symbol = meta.symbol.toUpperCase().trim() || 'CUSTOM';
  return {
    datasetId: meta.datasetId || `upload_${symbol.toLowerCase().replace(/[^a-z0-9]/g, '_')}_${bars.length}`,
    symbol,
    interval: meta.interval || '5m',
    assetClass: inferAssetClass(symbol),
    source: meta.source ?? 'user_upload',
    barCount: bars.length,
    skippedRows,
    sanitizedCount,
    startDate: bars[0].timestampIso.slice(0, 10),
    endDate: bars[bars.length - 1].timestampIso.slice(0, 10),
    avgSpreadBps: Number((spreadSum / bars.length).toFixed(3)),
    customFactorNames,
    sha256: sha256HexSync(csvText),
    bars,
  };
}

export function ingestCustomJson(
  jsonText: string,
  meta: { datasetId?: string; symbol: string; interval?: string; source?: 'bundled_real' | 'user_upload' }
): IngestedDataset {
  const parsed = JSON.parse(jsonText) as unknown;
  const rows = Array.isArray(parsed)
    ? parsed
    : (parsed as { bars?: unknown[] })?.bars;
  if (!Array.isArray(rows) || rows.length === 0) {
    throw new Error('JSON must be an array of bar objects or { bars: [...] }.');
  }

  const firstObj = rows[0] as Record<string, unknown>;
  const keys = Object.keys(firstObj || {});
  const customFactorNames: string[] = [];
  for (const k of keys) {
    if (!STANDARD_COLS.has(k.toLowerCase()) && customFactorNames.length < MAX_CUSTOM_FACTORS) {
      customFactorNames.push(k);
    }
  }

  const bars: IngestedBar[] = [];
  let skippedRows = 0;
  let sanitizedCount = 0;
  let spreadSum = 0;

  for (const item of rows) {
    const obj = item as Record<string, unknown>;
    if (!obj || typeof obj !== 'object') {
      skippedRows += 1;
      continue;
    }
    const rawTs = obj.timestamp ?? obj.date ?? obj.datetime ?? obj.time;
    const rawC = obj.close ?? obj.adj_close;
    const rawFactors = customFactorNames.map((k) => obj[k]);
    const { bar, sanitized } = buildSanitizedBar(
      rawTs,
      obj.open ?? rawC,
      obj.high ?? rawC,
      obj.low ?? rawC,
      rawC,
      obj.volume ?? 0,
      obj.bid ?? NaN,
      obj.ask ?? NaN,
      rawFactors
    );
    if (!bar) {
      skippedRows += 1;
      continue;
    }
    sanitizedCount += sanitized;
    const mid = 0.5 * (bar.bid + bar.ask);
    spreadSum += mid > 0 ? ((bar.ask - bar.bid) / mid) * 10000 : 0;
    bars.push(bar);
  }

  if (bars.length === 0) {
    throw new Error('No valid OHLCV rows parsed from JSON.');
  }
  bars.sort((a, b) => a.timestampMs - b.timestampMs);

  const symbol = meta.symbol.toUpperCase().trim() || 'CUSTOM';
  return {
    datasetId: meta.datasetId || `upload_${symbol.toLowerCase().replace(/[^a-z0-9]/g, '_')}_${bars.length}`,
    symbol,
    interval: meta.interval || '5m',
    assetClass: inferAssetClass(symbol),
    source: meta.source ?? 'user_upload',
    barCount: bars.length,
    skippedRows,
    sanitizedCount,
    startDate: bars[0].timestampIso.slice(0, 10),
    endDate: bars[bars.length - 1].timestampIso.slice(0, 10),
    avgSpreadBps: Number((spreadSum / bars.length).toFixed(3)),
    customFactorNames,
    sha256: sha256HexSync(jsonText),
    bars,
  };
}

export function ingestUploadedFileText(
  filename: string,
  text: string,
  symbolOverride?: string,
  intervalOverride?: string
): IngestedDataset {
  const baseName = filename.replace(/\.[^.]+$/, '');
  const guessedSymbol = symbolOverride?.trim() || baseName.split('_')[0] || 'CUSTOM';
  const isJson = filename.toLowerCase().endsWith('.json') || text.trim().startsWith('[') || text.trim().startsWith('{');
  return isJson
    ? ingestCustomJson(text, { symbol: guessedSymbol, interval: intervalOverride || '5m' })
    : ingestCustomCsv(text, { symbol: guessedSymbol, interval: intervalOverride || '5m' });
}
