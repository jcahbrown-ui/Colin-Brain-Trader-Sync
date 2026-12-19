import express from 'express';
import { createServer as createViteServer } from 'vite';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import http from 'http';
import type { Duplex } from 'stream';
import { GoogleGenAI } from '@google/genai';

dotenv.config();

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ALLOWED_MODES = new Set(['trading', 'audit', 'general']);
const MAX_PROMPT_LENGTH = 8000;

interface QuantFileEntry {
  key: string;
  label: string;
  relPath: string;
  role: string;
}

const QUANT_FILE_ALLOWLIST: QuantFileEntry[] = [
  { key: 'historical_loader', label: 'colin_quant/historical_loader.py', relPath: 'colin_quant/historical_loader.py', role: '2000–present real historical OHLCV fetcher (Yahoo v8) & local 5m bid/ask CSV ingestion with causal spreads' },
  { key: 'pool_engine', label: 'colin_quant/pool_engine.py', relPath: 'colin_quant/pool_engine.py', role: 'Hardware-adaptive Colin #N pool, >50% tenure ladder, 2001–2026 lazy fiscal cache, 75–95% desk gate' },
  { key: 'data_pipeline', label: 'colin_quant/data_pipeline.py', relPath: 'colin_quant/data_pipeline.py', role: '5m OHLCV + spread ingestion, causal features, triple-barrier labeling, purged walk-forward splits' },
  { key: 'metrics', label: 'colin_quant/metrics.py', relPath: 'colin_quant/metrics.py', role: 'Round-trip fee/spread math, end-of-fold close costs, Sharpe/Sortino/PF, 2x fee promotion gate' },
  { key: 'vault', label: 'colin_quant/vault.py', relPath: 'colin_quant/vault.py', role: 'SQLite-indexed Saved Generations Vault, SHA-256 checksums, paginated 1,000+ roster queries' },
  { key: 'baseline_xgb', label: 'colin_quant/baseline_xgb.py', relPath: 'colin_quant/baseline_xgb.py', role: 'Deterministic XGBoost benchmark_floor gatekeeper with 24-bar max hold cap' },
  { key: 'headless_trainer', label: 'colin_quant/headless_trainer.py', relPath: 'colin_quant/headless_trainer.py', role: 'Headless PyTorch trainer, POSIX rlimit sandbox, automated 2x fee gate' },
  { key: 'export_agent', label: 'colin_quant/export_agent.py', relPath: 'colin_quant/export_agent.py', role: 'Promoted-only TorchScript (.pt), ONNX (.onnx), and TTSky JSON transfer exporter with LiveAgentWrapper risk guards' },
  { key: 'ttsky_bridge', label: 'colin_quant/ttsky_bridge.py', relPath: 'colin_quant/ttsky_bridge.py', role: 'Stdlib-only Python HTTP runner matching TTSky /load-generation, /infer, and window.TTSKY_BRAIN_URL contracts' },
  { key: 'colin_ttsky_client', label: 'colin_quant/colin_ttsky_client.js', relPath: 'colin_quant/colin_ttsky_client.js', role: 'Zero-dependency vanilla JS drop-in matching TTSky window.TTSKY_DESK & running exported float weights directly in browser' },
  { key: 'requirements', label: 'colin_quant/requirements.txt', relPath: 'colin_quant/requirements.txt', role: 'Pinned Python dependencies for local GPU/CPU execution' },
  { key: 'qa_tests', label: 'tests/test_colin_qa.py', relPath: 'tests/test_colin_qa.py', role: 'Automated QA suite (zero-leakage, 2x fee stress, 50/75/95% bands, CSV loader, TTSky bridge & Python-JS parity)' },
  { key: 'demo_run', label: 'demo_run.py', relPath: 'demo_run.py', role: 'End-to-end runnable terminal demo across low-vol, high-vol, and crisis regimes' },
];

const QUANT_FILE_MAP = new Map<string, QuantFileEntry>(QUANT_FILE_ALLOWLIST.map((f) => [f.key, f]));

function readAllowlistedQuantFile(entry: QuantFileEntry): { content: string; bytes: number; lines: number } {
  const root = path.resolve(__dirname);
  const resolved = path.resolve(root, entry.relPath);
  if (!resolved.startsWith(root + path.sep)) {
    throw new Error('Resolved path escaped workspace root.');
  }
  const content = fs.readFileSync(resolved, 'utf-8');
  return {
    content,
    bytes: Buffer.byteLength(content, 'utf-8'),
    lines: content.split(/\r?\n/).length,
  };
}

function getArgValue(flag: string): string | undefined {
  const idx = process.argv.indexOf(flag);
  if (idx !== -1 && idx + 1 < process.argv.length) {
    return process.argv[idx + 1];
  }
  return undefined;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '64kb' }));

  // Lazy Gemini client initializer (server-side only for optional external assistant portal)
  let cachedAi: GoogleGenAI | null = null;
  const getAiClient = (): GoogleGenAI | null => {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) return null;
    if (!cachedAi) {
      cachedAi = new GoogleGenAI({
        apiKey,
        httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
      });
    }
    return cachedAi;
  };

  // Health endpoint for URL & Server Portal connectivity checks
  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      service: 'colin-quant-server',
      aiConfigured: Boolean(process.env.GEMINI_API_KEY),
    });
  });

  // Allowlisted metadata listing for Colin Quant Python pipeline & QA files
  app.get('/api/quant/files', (_req, res) => {
    const items = QUANT_FILE_ALLOWLIST.map((entry) => {
      try {
        const meta = readAllowlistedQuantFile(entry);
        return {
          key: entry.key,
          label: entry.label,
          role: entry.role,
          bytes: meta.bytes,
          lines: meta.lines,
        };
      } catch {
        return {
          key: entry.key,
          label: entry.label,
          role: entry.role,
          bytes: 0,
          lines: 0,
        };
      }
    });
    res.json({ files: items });
  });

  // Allowlisted file read for a specific Colin Quant Python module
  app.get('/api/quant/files/:key', (req, res) => {
    const entry = QUANT_FILE_MAP.get(req.params.key);
    if (!entry) {
      res.status(404).json({ error: 'Unknown quant module key.' });
      return;
    }
    try {
      const data = readAllowlistedQuantFile(entry);
      res.json({
        key: entry.key,
        label: entry.label,
        role: entry.role,
        bytes: data.bytes,
        lines: data.lines,
        content: data.content,
      });
    } catch (error: unknown) {
      const message = error instanceof Error ? error.message : 'Unable to read module.';
      res.status(500).json({ error: message });
    }
  });

  // Portable ZIP bundle exporter (pure TypeScript + Node zlib, zero external deps or shell exec)
  const zlibMod = await import('zlib');
  const bundleCrypto = await import('crypto');

  const CRC32_TABLE = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    CRC32_TABLE[i] = c >>> 0;
  }

  function crc32(buf: Buffer): number {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i++) {
      c = CRC32_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    }
    return (c ^ 0xffffffff) >>> 0;
  }

  function buildZipBuffer(entries: Array<{ name: string; data: Buffer }>): Buffer {
    const localParts: Buffer[] = [];
    const centralParts: Buffer[] = [];
    let offset = 0;

    for (const entry of entries) {
      const nameBuf = Buffer.from(entry.name.replace(/\\/g, '/'), 'utf-8');
      const crc = crc32(entry.data);
      const compressed = zlibMod.deflateRawSync(entry.data, { level: 6 });

      const localHeader = Buffer.alloc(30);
      localHeader.writeUInt32LE(0x04034b50, 0);
      localHeader.writeUInt16LE(20, 4); // version needed
      localHeader.writeUInt16LE(0x0800, 6); // UTF-8 flag
      localHeader.writeUInt16LE(8, 8); // DEFLATE
      localHeader.writeUInt16LE(0, 10); // mod time
      localHeader.writeUInt16LE(0x5901, 12); // mod date
      localHeader.writeUInt32LE(crc, 14);
      localHeader.writeUInt32LE(compressed.length, 18);
      localHeader.writeUInt32LE(entry.data.length, 22);
      localHeader.writeUInt16LE(nameBuf.length, 26);
      localHeader.writeUInt16LE(0, 28);

      localParts.push(localHeader, nameBuf, compressed);

      const centralHeader = Buffer.alloc(46);
      centralHeader.writeUInt32LE(0x02014b50, 0);
      centralHeader.writeUInt16LE(20, 4); // version made by
      centralHeader.writeUInt16LE(20, 6); // version needed
      centralHeader.writeUInt16LE(0x0800, 8); // UTF-8 flag
      centralHeader.writeUInt16LE(8, 10); // DEFLATE
      centralHeader.writeUInt16LE(0, 12);
      centralHeader.writeUInt16LE(0x5901, 14);
      centralHeader.writeUInt32LE(crc, 16);
      centralHeader.writeUInt32LE(compressed.length, 20);
      centralHeader.writeUInt32LE(entry.data.length, 24);
      centralHeader.writeUInt16LE(nameBuf.length, 28);
      centralHeader.writeUInt16LE(0, 30);
      centralHeader.writeUInt16LE(0, 32);
      centralHeader.writeUInt16LE(0, 34);
      centralHeader.writeUInt16LE(0, 36);
      centralHeader.writeUInt32LE(0, 38);
      centralHeader.writeUInt32LE(offset, 42);

      centralParts.push(centralHeader, nameBuf);
      offset += localHeader.length + nameBuf.length + compressed.length;
    }

    const centralBuf = Buffer.concat(centralParts);
    const eocd = Buffer.alloc(22);
    eocd.writeUInt32LE(0x06054b50, 0);
    eocd.writeUInt16LE(0, 4);
    eocd.writeUInt16LE(0, 6);
    eocd.writeUInt16LE(entries.length, 8);
    eocd.writeUInt16LE(entries.length, 10);
    eocd.writeUInt32LE(centralBuf.length, 12);
    eocd.writeUInt32LE(offset, 16);
    eocd.writeUInt16LE(0, 20);

    return Buffer.concat([...localParts, centralBuf, eocd]);
  }

  function collectSrcFiles(rootDir: string, currentRel: string, out: string[]) {
    const abs = path.resolve(rootDir, currentRel);
    if (!abs.startsWith(rootDir + path.sep) || !fs.existsSync(abs)) return;
    for (const item of fs.readdirSync(abs, { withFileTypes: true })) {
      const nextRel = path.posix.join(currentRel.replace(/\\/g, '/'), item.name);
      if (item.isDirectory()) {
        if (item.name === 'node_modules' || item.name === 'dist' || item.name.startsWith('.')) continue;
        collectSrcFiles(rootDir, nextRel, out);
      } else if (item.isFile()) {
        if (/\.(ts|tsx|css|json|svg|png)$/i.test(item.name)) {
          out.push(nextRel);
        }
      }
    }
  }

  app.get('/api/quant/bundle', (req, res) => {
    try {
      const rawScope = String(req.query.scope || 'pipeline');
      const scope = rawScope === 'app' ? 'app' : rawScope === 'ttsky' ? 'ttsky' : 'pipeline';
      const includeData = req.query.includeData === '1' || req.query.includeData === 'true';
      const root = path.resolve(__dirname);
      const relPaths = new Set<string>(['colin_quant/__init__.py']);

      if (scope === 'ttsky') {
        for (const p of [
          'colin_quant/export_agent.py',
          'colin_quant/ttsky_bridge.py',
          'colin_quant/colin_ttsky_client.js',
          'colin_quant/vault.py',
          'colin_quant/headless_trainer.py',
          'colin_quant/data_pipeline.py',
          'colin_quant/metrics.py',
          'colin_quant/requirements.txt',
          'tests/test_colin_qa.py',
        ]) {
          relPaths.add(p);
        }
      } else {
        for (const entry of QUANT_FILE_ALLOWLIST) {
          relPaths.add(entry.relPath);
        }
      }

      if (scope === 'app') {
        for (const topFile of [
          'package.json',
          'tsconfig.json',
          'vite.config.ts',
          'index.html',
          'server.ts',
          'metadata.json',
          'capacitor.config.ts',
        ]) {
          if (fs.existsSync(path.resolve(root, topFile))) {
            relPaths.add(topFile);
          }
        }
        const srcList: string[] = [];
        collectSrcFiles(root, 'src', srcList);
        for (const p of srcList) relPaths.add(p);
        const androidDir = path.resolve(root, 'android-native');
        if (fs.existsSync(androidDir)) {
          for (const f of fs.readdirSync(androidDir)) {
            if (/^[a-zA-Z0-9._-]+$/.test(f)) relPaths.add(`android-native/${f}`);
          }
        }
      }

      if (includeData) {
        const dsDir = path.resolve(root, 'colin_quant', 'datasets');
        if (fs.existsSync(dsDir)) {
          for (const fname of fs.readdirSync(dsDir)) {
            if (/^[a-z0-9._-]+\.(csv|meta\.json)$/i.test(fname)) {
              relPaths.add(`colin_quant/datasets/${fname}`);
            }
          }
        }
      }

      const entries: Array<{ name: string; data: Buffer }> = [];
      const manifestFiles: Array<{ path: string; bytes: number; sha256: string }> = [];

      for (const rel of Array.from(relPaths).sort()) {
        const abs = path.resolve(root, rel);
        if (!abs.startsWith(root + path.sep) || !fs.existsSync(abs) || !fs.statSync(abs).isFile()) {
          continue;
        }
        // Extra safety check: never include .env files or private keys
        const base = path.basename(abs).toLowerCase();
        if (base === '.env' || base.startsWith('.env.') || /\.(pem|key)$/i.test(base)) {
          continue;
        }
        const data = fs.readFileSync(abs);
        entries.push({ name: rel, data });
        manifestFiles.push({
          path: rel,
          bytes: data.length,
          sha256: bundleCrypto.createHash('sha256').update(data).digest('hex'),
        });
      }

      const readme = [
        '# Colin Portable Export Bundle',
        '',
        `Scope: ${
          scope === 'app'
            ? 'Full Web App + Python Quant Pipeline + TTSky Bridge'
            : scope === 'ttsky'
            ? 'Python → TTSky (Vanilla HTML/JS) Transfer Pack'
            : 'Python Quant Pipeline Only'
        }`,
        `Cached CSV Datasets Included: ${includeData ? 'Yes' : 'No'}`,
        `Files Packed: ${manifestFiles.length}`,
        '',
        '## Transferring a Promoted Python Generation into TTSky',
        'TTSky (`ttsky_scalp_city_standalone_*.html`) is a single-file vanilla HTML/JavaScript desk.',
        'Every promoted Python export bundle now emits both:',
        '- `ttsky_manifest.json` (matches `handleColinFileUpload` / `window.TTSKY_DESK.colin.setManifest` directly)',
        '- `ttsky_transfer.json` (scaler + feature schema hash + risk limits + portable float weights)',
        '',
        '### Option A: Live Python Runner (matches TTSky Runner URL & `window.TTSKY_BRAIN_URL`)',
        '```bash',
        'python3 -m colin_quant.ttsky_bridge --bundle exported_agents/<artifact_id> --port 8787',
        '```',
        'Paste `http://127.0.0.1:8787` into TTSky’s Colin Runner URL input (or call `COLIN_TTSKY.connectRunner("http://127.0.0.1:8787")`).',
        '',
        '### Option B: Zero-Server Browser JS (Vanilla JS drop-in)',
        'Include `colin_quant/colin_ttsky_client.js` and pass `ttsky_transfer.json` to `window.COLIN_TTSKY.loadTransferBundle(json)`.',
        '',
        '## Quick Start (Python Pipeline)',
        '```bash',
        'pip install -r colin_quant/requirements.txt   # Optional for full torch/xgboost/onnx runs',
        'python3 tests/test_colin_qa.py                # Automated QA suite',
        'python3 demo_run.py                           # End-to-end synthetic demo',
        'python3 -m colin_quant.historical_loader fetch --symbol QQQ --interval 1d --start 2000-01-01',
        'python3 -m colin_quant.historical_loader eval --csv colin_quant/datasets/qqq_1d_yahoo.csv --symbol QQQ --interval 1d',
        '```',
        ...(scope === 'app'
          ? [
              '',
              '## Quick Start (Web Console)',
              '```bash',
              'npm install',
              'npm run dev   # starts on http://localhost:3000',
              '```',
              'Note: Optional Audit Notes AI requires setting GEMINI_API_KEY in your local environment. No secrets are included in this bundle.',
            ]
          : []),
        '',
      ].join('\n');

      const manifestBuf = Buffer.from(
        JSON.stringify(
          {
            bundle: 'colin-portable-export',
            scope,
            bridgeContract: 'ttsky-v1.2-colin',
            includeData,
            generatedAt: new Date().toISOString(),
            fileCount: manifestFiles.length,
            files: manifestFiles,
          },
          null,
          2
        ),
        'utf-8'
      );

      entries.push({ name: 'PORT_README.md', data: Buffer.from(readme, 'utf-8') });
      entries.push({ name: 'PORT_MANIFEST.json', data: manifestBuf });

      const zipBuf = buildZipBuffer(entries);
      const filename =
        scope === 'app'
          ? includeData
            ? 'colin_full_app_with_data.zip'
            : 'colin_full_app.zip'
          : scope === 'ttsky'
          ? 'colin_ttsky_transfer_pack.zip'
          : includeData
          ? 'colin_pipeline_with_data.zip'
          : 'colin_pipeline.zip';

      res.setHeader('Content-Type', 'application/zip');
      res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
      res.setHeader('Content-Length', String(zipBuf.length));
      res.send(zipBuf);
    } catch (error: unknown) {
      const message = error instanceof Error ? error.message : 'Unable to generate portable bundle.';
      res.status(500).json({ error: message });
    }
  });

  // --- Real Historical Market Data Ingestion (2000-present Yahoo v8 + local CSV) ---
  const crypto = await import('crypto');
  const DATASETS_DIR = path.resolve(__dirname, 'colin_quant', 'datasets');
  const SYMBOL_RE = /^[A-Za-z0-9.^=-]{1,16}$/;
  const DATASET_ID_RE = /^[a-z0-9._-]{1,80}$/;
  const ALLOWED_INTERVALS = new Set(['5m', '15m', '60m', '1d', '1wk', '1mo']);
  const ALLOWED_ASSET_CLASSES = new Set(['equities', 'fx', 'crypto']);
  const SPREAD_BOUNDS: Record<string, [number, number]> = {
    equities: [1.0, 25.0],
    fx: [0.8, 20.0],
    crypto: [2.5, 60.0],
  };

  interface StoredBar {
    timestamp: string;
    open: number;
    high: number;
    low: number;
    close: number;
    volume: number;
    bid: number;
    ask: number;
  }

  interface StoredMeta {
    dataset_id: string;
    symbol: string;
    interval: string;
    asset_class: string;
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

  function safeDatasetFile(filename: string): string {
    fs.mkdirSync(DATASETS_DIR, { recursive: true });
    const resolved = path.resolve(DATASETS_DIR, filename);
    if (!resolved.startsWith(DATASETS_DIR + path.sep)) {
      throw new Error('Dataset path escaped storage directory.');
    }
    return resolved;
  }

  function estimateCausalSpreadBps(high: number, low: number, close: number, assetClass: string): number {
    const [lo, hi] = SPREAD_BOUNDS[assetClass] || [1.0, 25.0];
    if (!Number.isFinite(close) || close <= 0 || high < low) return lo;
    const rangeBps = ((high - low) / close) * 10000;
    return Math.max(lo, Math.min(hi, lo + 0.04 * Math.max(0, rangeBps)));
  }

  function parseTimestampIso(raw: string): string | null {
    const text = raw.trim();
    if (!text) return null;
    if (/^\d{10,13}(\.\d+)?$/.test(text)) {
      let num = Number(text);
      if (num > 1e11) num /= 1000;
      const d = new Date(num * 1000);
      return Number.isNaN(d.getTime()) ? null : d.toISOString();
    }
    const norm = /^\d{4}-\d{2}-\d{2}$/.test(text) ? `${text}T00:00:00Z` : text.replace(' ', 'T');
    const d = new Date(norm.endsWith('Z') || /[+-]\d{2}:\d{2}$/.test(norm) ? norm : `${norm}Z`);
    return Number.isNaN(d.getTime()) ? null : d.toISOString();
  }

  function readCanonicalCsv(csvText: string): StoredBar[] {
    const lines = csvText.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) return [];
    const out: StoredBar[] = [];
    for (let i = 1; i < lines.length; i++) {
      const p = lines[i].split(',');
      if (p.length < 8) continue;
      const close = Number(p[4]);
      const bid = Number(p[6]);
      const ask = Number(p[7]);
      if (!Number.isFinite(close) || close <= 0) continue;
      const safeBid = Number.isFinite(bid) && bid > 0 ? bid : close;
      const safeAsk = Number.isFinite(ask) && ask >= safeBid ? ask : Math.max(safeBid, close);
      out.push({
        timestamp: p[0],
        open: Number(p[1]) || close,
        high: Number(p[2]) || close,
        low: Number(p[3]) || close,
        close,
        volume: Math.max(0, Number(p[5]) || 0),
        bid: safeBid,
        ask: safeAsk,
      });
    }
    return out;
  }

  function writeDatasetFiles(meta: Omit<StoredMeta, 'sha256' | 'csv_path'>, bars: StoredBar[]): StoredMeta {
    const header = 'timestamp,open,high,low,close,volume,bid,ask\n';
    const csvPayload =
      header +
      bars
        .map((b) => `${b.timestamp},${b.open},${b.high},${b.low},${b.close},${b.volume},${b.bid},${b.ask}`)
        .join('\n') +
      '\n';
    const sha256 = crypto.createHash('sha256').update(csvPayload, 'utf-8').digest('hex');
    const csvFile = safeDatasetFile(`${meta.dataset_id}.csv`);
    const metaFile = safeDatasetFile(`${meta.dataset_id}.meta.json`);
    const fullMeta: StoredMeta = { ...meta, sha256, csv_path: path.relative(__dirname, csvFile) };
    fs.writeFileSync(csvFile, csvPayload, 'utf-8');
    fs.writeFileSync(metaFile, JSON.stringify(fullMeta, null, 2), 'utf-8');
    return fullMeta;
  }

  app.get('/api/quant/history/datasets', (_req, res) => {
    try {
      fs.mkdirSync(DATASETS_DIR, { recursive: true });
      const files = fs.readdirSync(DATASETS_DIR).filter((f) => f.endsWith('.meta.json'));
      const datasets: StoredMeta[] = [];
      for (const f of files) {
        try {
          const parsed = JSON.parse(fs.readFileSync(safeDatasetFile(f), 'utf-8')) as StoredMeta;
          if (parsed && DATASET_ID_RE.test(parsed.dataset_id)) {
            datasets.push({ ...parsed, csv_path: `colin_quant/datasets/${parsed.dataset_id}.csv` });
          }
        } catch {
          // Ignore malformed metadata files
        }
      }
      datasets.sort((a, b) => a.dataset_id.localeCompare(b.dataset_id));
      res.json({ datasets });
    } catch (error: unknown) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Unable to list datasets.' });
    }
  });

  app.get('/api/quant/history/datasets/:id', (req, res) => {
    const id = req.params.id;
    if (!DATASET_ID_RE.test(id)) {
      res.status(400).json({ error: 'Invalid dataset ID.' });
      return;
    }
    try {
      const metaFile = safeDatasetFile(`${id}.meta.json`);
      const csvFile = safeDatasetFile(`${id}.csv`);
      if (!fs.existsSync(metaFile) || !fs.existsSync(csvFile)) {
        res.status(404).json({ error: 'Dataset not found.' });
        return;
      }
      const meta = JSON.parse(fs.readFileSync(metaFile, 'utf-8')) as StoredMeta;
      const bars = readCanonicalCsv(fs.readFileSync(csvFile, 'utf-8'));
      res.json({ metadata: { ...meta, csv_path: `colin_quant/datasets/${id}.csv` }, bars });
    } catch (error: unknown) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Unable to read dataset.' });
    }
  });

  app.post('/api/quant/history/fetch', async (req, res) => {
    const rawSymbol = String(req.body?.symbol || '').trim().toUpperCase();
    const interval = String(req.body?.interval || '1d').trim();
    const assetClass = String(req.body?.assetClass || 'equities').trim();
    const startDate = String(req.body?.startDate || '2000-01-01').trim();

    if (!SYMBOL_RE.test(rawSymbol)) {
      res.status(400).json({ error: 'Invalid ticker symbol (use letters, digits, ., ^, =, -).' });
      return;
    }
    if (!ALLOWED_INTERVALS.has(interval)) {
      res.status(400).json({ error: 'Unsupported interval.' });
      return;
    }
    if (!ALLOWED_ASSET_CLASSES.has(assetClass)) {
      res.status(400).json({ error: 'Unsupported asset class.' });
      return;
    }

    try {
      const params = new URLSearchParams({ interval });
      if (interval === '5m' || interval === '15m') {
        params.set('range', '60d');
      } else if (interval === '60m') {
        params.set('range', '730d');
      } else {
        const startIso = parseTimestampIso(startDate);
        if (!startIso) {
          res.status(400).json({ error: 'Invalid start date (expected YYYY-MM-DD).' });
          return;
        }
        const p1 = Math.floor(new Date(startIso).getTime() / 1000);
        const p2 = Math.floor(Date.now() / 1000) + 86400;
        params.set('period1', String(p1));
        params.set('period2', String(p2));
      }

      const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(rawSymbol)}?${params.toString()}`;
      const upstream = await fetch(url, {
        headers: { 'User-Agent': 'Mozilla/5.0' },
        signal: AbortSignal.timeout(15000),
      });
      if (!upstream.ok) {
        res.status(502).json({ error: `Upstream market feed returned HTTP ${upstream.status} for ${rawSymbol}.` });
        return;
      }
      const doc = (await upstream.json()) as {
        chart?: {
          result?: Array<{
            timestamp?: number[];
            indicators?: { quote?: Array<Record<string, Array<number | null>>> };
          }>;
          error?: { description?: string };
        };
      };
      const result = doc.chart?.result?.[0];
      if (!result || !result.timestamp?.length) {
        res.status(404).json({ error: doc.chart?.error?.description || `No data returned for ${rawSymbol}.` });
        return;
      }

      const q = result.indicators?.quote?.[0] || {};
      const dedup = new Map<string, StoredBar>();
      let skipped = 0;
      let spreadSum = 0;

      for (let i = 0; i < result.timestamp.length; i++) {
        const ts = result.timestamp[i];
        const c = q.close?.[i];
        if (typeof ts !== 'number' || typeof c !== 'number' || !Number.isFinite(c) || c <= 0) {
          skipped += 1;
          continue;
        }
        const oRaw = q.open?.[i];
        const hRaw = q.high?.[i];
        const lRaw = q.low?.[i];
        const vRaw = q.volume?.[i];
        const o = typeof oRaw === 'number' && Number.isFinite(oRaw) && oRaw > 0 ? oRaw : c;
        const h = Math.max(typeof hRaw === 'number' && Number.isFinite(hRaw) && hRaw > 0 ? hRaw : c, o, c);
        const l = Math.max(1e-6, Math.min(typeof lRaw === 'number' && Number.isFinite(lRaw) && lRaw > 0 ? lRaw : c, o, c));
        const v = typeof vRaw === 'number' && Number.isFinite(vRaw) && vRaw >= 0 ? vRaw : 0;
        const spr = estimateCausalSpreadBps(h, l, c, assetClass);
        const half = c * (spr / 20000);
        const iso = new Date(ts * 1000).toISOString();
        dedup.set(iso, {
          timestamp: iso,
          open: Number(o.toFixed(6)),
          high: Number(h.toFixed(6)),
          low: Number(l.toFixed(6)),
          close: Number(c.toFixed(6)),
          volume: Number(v.toFixed(2)),
          bid: Number(Math.max(1e-6, c - half).toFixed(6)),
          ask: Number((c + half).toFixed(6)),
        });
      }

      const bars = Array.from(dedup.values()).sort((a, b) => a.timestamp.localeCompare(b.timestamp));
      if (bars.length < 40) {
        res.status(400).json({ error: `Insufficient valid bars returned (${bars.length} < 40).` });
        return;
      }
      for (const b of bars) {
        const mid = 0.5 * (b.bid + b.ask);
        spreadSum += mid > 0 ? ((b.ask - b.bid) / mid) * 10000 : 0;
      }

      const slug = rawSymbol.toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '');
      const dataset_id = `${slug}_${interval}_yahoo`;
      const metadata = writeDatasetFiles(
        {
          dataset_id,
          symbol: rawSymbol,
          interval,
          asset_class: assetClass,
          source: 'yahoo_finance',
          spread_source: 'estimated_causal_range',
          bar_count: bars.length,
          skipped_rows: skipped,
          sanitized_count: 0,
          start_date: bars[0].timestamp.slice(0, 10),
          end_date: bars[bars.length - 1].timestamp.slice(0, 10),
          avg_spread_bps: Number((spreadSum / bars.length).toFixed(3)),
        },
        bars
      );
      res.json({ metadata, bars });
    } catch (error: unknown) {
      res.status(502).json({ error: error instanceof Error ? error.message : 'Failed to fetch historical data.' });
    }
  });

  app.post('/api/quant/history/upload', express.json({ limit: '15mb' }), (req, res) => {
    const csvText = typeof req.body?.csvText === 'string' ? req.body.csvText : '';
    const rawSymbol = String(req.body?.symbol || 'CUSTOM').trim().toUpperCase();
    const interval = String(req.body?.interval || '5m').trim();
    const assetClass = String(req.body?.assetClass || 'equities').trim();

    if (!csvText.trim()) {
      res.status(400).json({ error: 'CSV content is empty.' });
      return;
    }
    if (!SYMBOL_RE.test(rawSymbol)) {
      res.status(400).json({ error: 'Invalid ticker symbol.' });
      return;
    }
    if (!ALLOWED_INTERVALS.has(interval)) {
      res.status(400).json({ error: 'Unsupported interval.' });
      return;
    }
    if (!ALLOWED_ASSET_CLASSES.has(assetClass)) {
      res.status(400).json({ error: 'Unsupported asset class.' });
      return;
    }

    const lines = csvText.split(/\r?\n/).filter((l: string) => l.trim().length > 0);
    if (lines.length < 2) {
      res.status(400).json({ error: 'CSV must include a header row and data rows.' });
      return;
    }

    const headers = lines[0].split(',').map((h: string) => h.trim().toLowerCase().replace(/[\s-]+/g, '_'));
    const findIdx = (names: string[]) => headers.findIndex((h: string) => names.includes(h));
    const tsIdx = findIdx(['timestamp', 'datetime', 'date', 'time', 'ts', 'utc_time']);
    const oIdx = findIdx(['open', 'o']);
    const hIdx = findIdx(['high', 'h']);
    const lIdx = findIdx(['low', 'l']);
    const cIdx = findIdx(['close', 'c', 'adj_close', 'adjclose']);
    const vIdx = findIdx(['volume', 'vol', 'v']);
    const bidIdx = findIdx(['bid', 'bid_price', 'best_bid']);
    const askIdx = findIdx(['ask', 'ask_price', 'best_ask']);
    const sprIdx = findIdx(['spread_bps', 'spread']);

    if (tsIdx < 0 || oIdx < 0 || hIdx < 0 || lIdx < 0 || cIdx < 0) {
      res.status(400).json({ error: 'CSV requires timestamp/date, open, high, low, close columns.' });
      return;
    }

    const dedup = new Map<string, StoredBar>();
    let skipped = 0;
    let obsQuotes = 0;
    let provSpreads = 0;
    let estSpreads = 0;

    for (let i = 1; i < lines.length; i++) {
      const cols = lines[i].split(',');
      const iso = parseTimestampIso(cols[tsIdx] || '');
      const c = Number((cols[cIdx] || '').trim());
      if (!iso || !Number.isFinite(c) || c <= 0) {
        skipped += 1;
        continue;
      }
      const oRaw = Number((cols[oIdx] || '').trim());
      const hRaw = Number((cols[hIdx] || '').trim());
      const lRaw = Number((cols[lIdx] || '').trim());
      const vRaw = vIdx >= 0 ? Number((cols[vIdx] || '').trim()) : 0;
      const o = Number.isFinite(oRaw) && oRaw > 0 ? oRaw : c;
      const h = Math.max(Number.isFinite(hRaw) && hRaw > 0 ? hRaw : c, o, c);
      const l = Math.max(1e-6, Math.min(Number.isFinite(lRaw) && lRaw > 0 ? lRaw : c, o, c));
      const v = Number.isFinite(vRaw) && vRaw >= 0 ? vRaw : 0;

      const rawBid = bidIdx >= 0 ? Number((cols[bidIdx] || '').trim()) : NaN;
      const rawAsk = askIdx >= 0 ? Number((cols[askIdx] || '').trim()) : NaN;
      const rawSpr = sprIdx >= 0 ? Number((cols[sprIdx] || '').trim()) : NaN;

      let bid: number;
      let ask: number;
      if (Number.isFinite(rawBid) && Number.isFinite(rawAsk) && rawAsk >= rawBid && rawBid > 0) {
        bid = rawBid;
        ask = rawAsk;
        obsQuotes += 1;
      } else if (Number.isFinite(rawSpr) && rawSpr >= 0) {
        const half = c * (rawSpr / 20000);
        bid = Math.max(1e-6, c - half);
        ask = c + half;
        provSpreads += 1;
      } else {
        const half = c * (estimateCausalSpreadBps(h, l, c, assetClass) / 20000);
        bid = Math.max(1e-6, c - half);
        ask = c + half;
        estSpreads += 1;
      }

      dedup.set(iso, {
        timestamp: iso,
        open: Number(o.toFixed(6)),
        high: Number(h.toFixed(6)),
        low: Number(l.toFixed(6)),
        close: Number(c.toFixed(6)),
        volume: Number(v.toFixed(2)),
        bid: Number(bid.toFixed(6)),
        ask: Number(ask.toFixed(6)),
      });
    }

    const bars = Array.from(dedup.values()).sort((a, b) => a.timestamp.localeCompare(b.timestamp));
    if (bars.length < 40) {
      res.status(400).json({ error: `CSV must contain at least 40 valid bars (parsed ${bars.length}).` });
      return;
    }

    let spreadSum = 0;
    for (const b of bars) {
      const mid = 0.5 * (b.bid + b.ask);
      spreadSum += mid > 0 ? ((b.ask - b.bid) / mid) * 10000 : 0;
    }
    const spread_source =
      obsQuotes > 0 && estSpreads === 0 && provSpreads === 0
        ? 'observed_bid_ask'
        : obsQuotes > 0
        ? 'mixed_bid_ask_and_estimated'
        : provSpreads > 0 && estSpreads === 0
        ? 'provided_spread_bps'
        : 'estimated_causal_range';

    const digest8 = crypto.createHash('sha256').update(csvText, 'utf-8').digest('hex').slice(0, 8);
    const slug = rawSymbol.toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '');
    const dataset_id = `${slug}_${interval}_csv_${digest8}`;

    try {
      const metadata = writeDatasetFiles(
        {
          dataset_id,
          symbol: rawSymbol,
          interval,
          asset_class: assetClass,
          source: 'local_csv',
          spread_source,
          bar_count: bars.length,
          skipped_rows: skipped,
          sanitized_count: 0,
          start_date: bars[0].timestamp.slice(0, 10),
          end_date: bars[bars.length - 1].timestamp.slice(0, 10),
          avg_spread_bps: Number((spreadSum / bars.length).toFixed(3)),
        },
        bars
      );
      res.json({ metadata, bars });
    } catch (error: unknown) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Unable to save uploaded CSV.' });
    }
  });

  // Optional external LLM assistant endpoint (separate from Colin's quantitative models)
  app.post('/api/colin/ai', async (req, res) => {
    try {
      const ai = getAiClient();
      if (!ai) {
        res.status(503).json({ error: 'GEMINI_API_KEY is not configured on the server.' });
        return;
      }

      const rawPrompt = req.body?.prompt;
      const rawMode = req.body?.mode;

      if (typeof rawPrompt !== 'string' || !rawPrompt.trim()) {
        res.status(400).json({ error: 'Prompt must be a non-empty string.' });
        return;
      }
      if (rawPrompt.length > MAX_PROMPT_LENGTH) {
        res.status(400).json({ error: `Prompt exceeds maximum length of ${MAX_PROMPT_LENGTH} characters.` });
        return;
      }

      const mode = typeof rawMode === 'string' && ALLOWED_MODES.has(rawMode) ? rawMode : 'general';

      let systemInstruction =
        'You are a Principal Quantitative Systems Architect reviewing a 5-minute bar algorithmic research pipeline. Be concise, mathematically grounded, and skeptical of unverified backtest claims.';
      if (mode === 'trading') {
        systemInstruction =
          'You are a Quantitative Finance Specialist focusing on 5-minute OHLCV + bid/ask spread execution, 2-hour max-hold intraday strategies, transaction-cost drag, and regime-aware risk limits.';
      } else if (mode === 'audit') {
        systemInstruction =
          'You are a Principal QA Engineer and Quantitative Systems Auditor checking for lookahead bias, data leakage, embargo violations, rounding/sign errors in fee accounting, and serialization parity defects.';
      }

      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        input: rawPrompt.trim(),
        system_instruction: systemInstruction,
        generation_config: {
          thinking_level: 'low',
        },
        store: false,
      });

      res.json({ output: interaction.output_text || 'No response generated.' });
    } catch (error: unknown) {
      const message = error instanceof Error ? error.message : 'Failed to generate response.';
      console.error('Assistant endpoint error:', message);
      res.status(500).json({ error: message });
    }
  });

  // --- Zero-dependency RFC 6455 WebSocket Swarm Relay state (registered before SPA fallback) ---
  const MAX_WS_FRAME_BYTES = 16 * 1024;
  const ROOM_ID_RE = /^[a-zA-Z0-9_-]{1,48}$/;

  interface SwarmClient {
    socket: Duplex;
    room: string;
    peerInfo: Record<string, unknown> | null;
    peerId: string | null;
    buffer: Buffer;
  }

  const swarmRooms = new Map<string, Set<SwarmClient>>();
  const swarmSeenDeltas = new Map<string, Set<string>>();

  app.get('/api/swarm/status', (_req, res) => {
    const rooms: Array<{ room: string; peers: number }> = [];
    for (const [room, set] of swarmRooms.entries()) {
      rooms.push({ room, peers: set.size });
    }
    res.json({ status: 'ok', wsPath: '/ws/swarm', maxDeltaBytes: MAX_WS_FRAME_BYTES, rooms });
  });

  // Serve Vite in dev or built dist/ in production
  const isProd = process.env.NODE_ENV === 'production';
  if (isProd) {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  const cliPort = getArgValue('--port');
  const cliHost = getArgValue('--host');
  const port = Number(process.env.PORT || cliPort) || 3000;
  const host = process.env.HOST || cliHost || '0.0.0.0';

  // --- Zero-dependency RFC 6455 WebSocket Swarm Relay (/ws/swarm?room=...) ---

  function encodeWsTextFrame(text: string): Buffer {
    const payload = Buffer.from(text, 'utf-8');
    const len = payload.length;
    if (len < 126) {
      return Buffer.concat([Buffer.from([0x81, len]), payload]);
    }
    const header = Buffer.alloc(4);
    header[0] = 0x81;
    header[1] = 126;
    header.writeUInt16BE(len, 2);
    return Buffer.concat([header, payload]);
  }

  function encodeWsPongFrame(payload: Buffer): Buffer {
    const safe = payload.subarray(0, 125);
    return Buffer.concat([Buffer.from([0x8a, safe.length]), safe]);
  }

  function sendWsJson(client: SwarmClient, obj: unknown): void {
    if (client.socket.destroyed) return;
    try {
      client.socket.write(encodeWsTextFrame(JSON.stringify(obj)));
    } catch {
      // Ignore write failures during socket teardown
    }
  }

  function broadcastRoomPeers(room: string): void {
    const set = swarmRooms.get(room);
    if (!set) return;
    const peers = Array.from(set)
      .map((c) => c.peerInfo)
      .filter((p): p is Record<string, unknown> => p !== null);
    for (const c of set) {
      sendWsJson(c, { type: 'room_peers', peers });
    }
  }

  function removeSwarmClient(client: SwarmClient): void {
    const set = swarmRooms.get(client.room);
    if (!set) return;
    set.delete(client);
    if (client.peerId) {
      for (const other of set) {
        sendWsJson(other, { type: 'peer_left', peerId: client.peerId });
      }
    }
    if (set.size === 0) {
      swarmRooms.delete(client.room);
      swarmSeenDeltas.delete(client.room);
    } else {
      broadcastRoomPeers(client.room);
    }
  }

  function handleWsMessage(client: SwarmClient, rawText: string): void {
    if (rawText.length > MAX_WS_FRAME_BYTES) return;
    let msg: Record<string, unknown>;
    try {
      const parsed = JSON.parse(rawText);
      if (!parsed || typeof parsed !== 'object') return;
      msg = parsed as Record<string, unknown>;
    } catch {
      return;
    }

    const set = swarmRooms.get(client.room);
    if (!set) return;

    if (msg.type === 'peer_hello' && msg.peer && typeof msg.peer === 'object') {
      const peer = msg.peer as Record<string, unknown>;
      client.peerInfo = peer;
      if (typeof peer.peerId === 'string') client.peerId = peer.peerId;
      for (const other of set) {
        if (other !== client) sendWsJson(other, { type: 'peer_hello', peer });
      }
      broadcastRoomPeers(client.room);
      return;
    }

    if (msg.type === 'ping') {
      sendWsJson(client, { type: 'pong', ts: msg.ts });
      return;
    }

    if (msg.type === 'elite_delta' && typeof msg.lineageHash === 'string') {
      let seen = swarmSeenDeltas.get(client.room);
      if (!seen) {
        seen = new Set<string>();
        swarmSeenDeltas.set(client.room, seen);
      }
      // Idempotent deduplication per room
      if (seen.has(msg.lineageHash)) return;
      seen.add(msg.lineageHash);
      if (seen.size > 512) {
        const oldest = seen.values().next().value;
        if (oldest) seen.delete(oldest);
      }
      for (const other of set) {
        if (other !== client) sendWsJson(other, msg);
      }
    }
  }

  function consumeWsFrames(client: SwarmClient): void {
    while (client.buffer.length >= 2) {
      const byte0 = client.buffer[0];
      const byte1 = client.buffer[1];
      const opcode = byte0 & 0x0f;
      const masked = (byte1 & 0x80) !== 0;
      let payloadLen = byte1 & 0x7f;
      let offset = 2;

      if (payloadLen === 126) {
        if (client.buffer.length < 4) return;
        payloadLen = client.buffer.readUInt16BE(2);
        offset = 4;
      } else if (payloadLen === 127) {
        // Reject frames > 16 KB (prevents OOM floods on relay)
        client.socket.destroy();
        return;
      }
      if (payloadLen > MAX_WS_FRAME_BYTES) {
        client.socket.destroy();
        return;
      }
      const maskLen = masked ? 4 : 0;
      if (client.buffer.length < offset + maskLen + payloadLen) return;

      const mask = masked ? client.buffer.subarray(offset, offset + 4) : null;
      const body = Buffer.from(client.buffer.subarray(offset + maskLen, offset + maskLen + payloadLen));
      if (mask) {
        for (let i = 0; i < body.length; i++) body[i] ^= mask[i & 3];
      }
      client.buffer = client.buffer.subarray(offset + maskLen + payloadLen);

      if (opcode === 0x08) {
        client.socket.end();
        return;
      }
      if (opcode === 0x09) {
        client.socket.write(encodeWsPongFrame(body));
        continue;
      }
      if (opcode === 0x01) {
        handleWsMessage(client, body.toString('utf-8'));
      }
    }
  }

  const server = http.createServer(app);
  server.on('upgrade', (req, socket, head) => {
    try {
      const parsed = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);
      if (parsed.pathname !== '/ws/swarm') {
        socket.destroy();
        return;
      }
      const key = req.headers['sec-websocket-key'];
      if (typeof key !== 'string' || !key) {
        socket.destroy();
        return;
      }
      const rawRoom = parsed.searchParams.get('room') || 'colin-lan-1';
      const room = ROOM_ID_RE.test(rawRoom) ? rawRoom : 'colin-lan-1';
      const accept = crypto
        .createHash('sha1')
        .update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`)
        .digest('base64');

      socket.write(
        [
          'HTTP/1.1 101 Switching Protocols',
          'Upgrade: websocket',
          'Connection: Upgrade',
          `Sec-WebSocket-Accept: ${accept}`,
          '\r\n',
        ].join('\r\n')
      );

      const client: SwarmClient = {
        socket,
        room,
        peerInfo: null,
        peerId: null,
        buffer: head && head.length ? Buffer.from(head) : Buffer.alloc(0),
      };
      let set = swarmRooms.get(room);
      if (!set) {
        set = new Set<SwarmClient>();
        swarmRooms.set(room, set);
      }
      set.add(client);
      if (client.buffer.length) consumeWsFrames(client);

      socket.on('data', (chunk: Buffer) => {
        client.buffer = Buffer.concat([client.buffer, chunk]);
        consumeWsFrames(client);
      });
      socket.on('close', () => removeSwarmClient(client));
      socket.on('error', () => removeSwarmClient(client));
    } catch {
      socket.destroy();
    }
  });

  server.listen(port, host, () => {
    console.log(`Colin Quant Console server listening on http://${host}:${port} (WS relay: /ws/swarm)`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start Colin Quant Console server:', err);
  process.exit(1);
});
