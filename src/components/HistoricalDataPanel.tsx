import React, { useEffect, useState } from 'react';
import { Database, Download, Loader2, Play, Upload } from 'lucide-react';
import { AssetClass, HistoricalDatasetMeta, LoadedHistoricalDataset } from '../types';

interface HistoricalDataPanelProps {
  activeDatasetId: string | null;
  onLoadDataset: (dataset: LoadedHistoricalDataset) => void;
  onClearToSynthetic: () => void;
}

const INTERVALS = [
  { value: '1d', label: '1d (2000–present)' },
  { value: '1wk', label: '1wk (2000–present)' },
  { value: '1mo', label: '1mo (2000–present)' },
  { value: '60m', label: '60m (last ~730d)' },
  { value: '15m', label: '15m (last ~60d)' },
  { value: '5m', label: '5m (last ~60d)' },
];

export const HistoricalDataPanel: React.FC<HistoricalDataPanelProps> = ({
  activeDatasetId,
  onLoadDataset,
  onClearToSynthetic,
}) => {
  const [datasets, setDatasets] = useState<HistoricalDatasetMeta[]>([]);
  const [loadingList, setLoadingList] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  // Automated fetcher form
  const [fetchSymbol, setFetchSymbol] = useState('SPY');
  const [fetchInterval, setFetchInterval] = useState('1d');
  const [fetchAssetClass, setFetchAssetClass] = useState<AssetClass>('equities');
  const [fetchStartDate, setFetchStartDate] = useState('2000-01-01');
  const [fetching, setFetching] = useState(false);

  // Local CSV upload form
  const [uploadSymbol, setUploadSymbol] = useState('QQQ');
  const [uploadInterval, setUploadInterval] = useState('5m');
  const [uploadAssetClass, setUploadAssetClass] = useState<AssetClass>('equities');
  const [uploading, setUploading] = useState(false);
  const [loadingId, setLoadingId] = useState<string | null>(null);

  const refreshDatasets = async () => {
    setLoadingList(true);
    try {
      const res = await fetch('/api/quant/history/datasets');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setDatasets(Array.isArray(data?.datasets) ? data.datasets : []);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Unable to load saved datasets.');
    } finally {
      setLoadingList(false);
    }
  };

  useEffect(() => {
    refreshDatasets();
  }, []);

  const handleFetch = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setStatusMsg(null);
    setFetching(true);
    try {
      const res = await fetch('/api/quant/history/fetch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          symbol: fetchSymbol.trim().toUpperCase(),
          interval: fetchInterval,
          assetClass: fetchAssetClass,
          startDate: fetchStartDate,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.error || `HTTP ${res.status}`);
      setStatusMsg(
        `Fetched ${data.metadata.symbol} (${data.metadata.interval}): ${data.metadata.bar_count.toLocaleString()} real bars (${data.metadata.start_date} → ${data.metadata.end_date}).`
      );
      await refreshDatasets();
      onLoadDataset(data as LoadedHistoricalDataset);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to fetch market history.');
    } finally {
      setFetching(false);
    }
  };

  const handleCsvFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    setStatusMsg(null);
    setUploading(true);
    try {
      const csvText = await file.text();
      const res = await fetch('/api/quant/history/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          filename: file.name,
          symbol: uploadSymbol.trim().toUpperCase() || 'CUSTOM',
          interval: uploadInterval,
          assetClass: uploadAssetClass,
          csvText,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.error || `HTTP ${res.status}`);
      setStatusMsg(
        `Uploaded ${data.metadata.symbol}: ${data.metadata.bar_count.toLocaleString()} bars (${data.metadata.spread_source}).`
      );
      await refreshDatasets();
      onLoadDataset(data as LoadedHistoricalDataset);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to parse CSV file.');
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  const handleActivate = async (id: string) => {
    setError(null);
    setLoadingId(id);
    try {
      const res = await fetch(`/api/quant/history/datasets/${encodeURIComponent(id)}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data?.error || `HTTP ${res.status}`);
      onLoadDataset(data as LoadedHistoricalDataset);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Unable to load dataset.');
    } finally {
      setLoadingId(null);
    }
  };

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Automated Historical Fetcher */}
        <form
          onSubmit={handleFetch}
          className="border border-slate-800/90 bg-slate-900/60 rounded-xl p-5 space-y-4"
        >
          <div>
            <h2 className="text-sm font-bold text-slate-100 flex items-center gap-2">
              <Download className="w-4 h-4 text-emerald-400" />
              Automated Historical Loader (2000–Present)
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              Pulls real OHLCV history from Yahoo Finance v8 (no API key) and caches canonical CSVs under{' '}
              <span className="font-mono text-slate-300">colin_quant/datasets/</span>. Spreads are estimated causally from bar range when quotes aren&apos;t supplied.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <label className="space-y-1">
              <span className="text-slate-400 block">Ticker</span>
              <input
                type="text"
                value={fetchSymbol}
                onChange={(e) => setFetchSymbol(e.target.value.toUpperCase())}
                placeholder="SPY, QQQ, BTC-USD"
                className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-slate-100 font-mono focus:outline-none focus:border-emerald-500"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400 block">Asset Class</span>
              <select
                value={fetchAssetClass}
                onChange={(e) => setFetchAssetClass(e.target.value as AssetClass)}
                className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-slate-100 focus:outline-none"
              >
                <option value="equities">Equities / ETF</option>
                <option value="fx">FX</option>
                <option value="crypto">Crypto</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-slate-400 block">Interval</span>
              <select
                value={fetchInterval}
                onChange={(e) => setFetchInterval(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-slate-100 focus:outline-none"
              >
                {INTERVALS.map((iv) => (
                  <option key={iv.value} value={iv.value}>
                    {iv.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-slate-400 block">Start Date</span>
              <input
                type="date"
                value={fetchStartDate}
                min="1990-01-01"
                disabled={fetchInterval === '5m' || fetchInterval === '15m' || fetchInterval === '60m'}
                onChange={(e) => setFetchStartDate(e.target.value || '2000-01-01')}
                className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-slate-100 font-mono disabled:opacity-40"
              />
            </label>
          </div>

          <button
            type="submit"
            disabled={fetching || !fetchSymbol.trim()}
            className="w-full py-2.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold flex items-center justify-center gap-2 disabled:opacity-50 transition-colors"
          >
            {fetching ? <Loader2 className="w-4 h-4 animate-spin" /> : <Download className="w-4 h-4" />}
            {fetching ? 'Fetching & Caching...' : 'Fetch Real History & Load into Gate'}
          </button>
        </form>

        {/* Local CSV Upload */}
        <div className="border border-slate-800/90 bg-slate-900/60 rounded-xl p-5 space-y-4">
          <div>
            <h2 className="text-sm font-bold text-slate-100 flex items-center gap-2">
              <Upload className="w-4 h-4 text-emerald-400" />
              Local CSV Ingestion (5m Bid/Ask or OHLCV)
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              Accepts <span className="font-mono text-slate-300">timestamp/date, open, high, low, close</span> plus optional{' '}
              <span className="font-mono text-slate-300">volume, bid, ask</span> or <span className="font-mono text-slate-300">spread_bps</span>.
              Deduplicates timestamps, sorts chronologically, and tags spread provenance honestly.
            </p>
          </div>

          <div className="grid grid-cols-3 gap-3 text-xs">
            <label className="space-y-1">
              <span className="text-slate-400 block">Symbol</span>
              <input
                type="text"
                value={uploadSymbol}
                onChange={(e) => setUploadSymbol(e.target.value.toUpperCase())}
                className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-slate-100 font-mono focus:outline-none focus:border-emerald-500"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400 block">Interval</span>
              <select
                value={uploadInterval}
                onChange={(e) => setUploadInterval(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-slate-100 focus:outline-none"
              >
                {INTERVALS.map((iv) => (
                  <option key={iv.value} value={iv.value}>
                    {iv.value}
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-slate-400 block">Class</span>
              <select
                value={uploadAssetClass}
                onChange={(e) => setUploadAssetClass(e.target.value as AssetClass)}
                className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-slate-100 focus:outline-none"
              >
                <option value="equities">Equities</option>
                <option value="fx">FX</option>
                <option value="crypto">Crypto</option>
              </select>
            </label>
          </div>

          <label className="block border border-dashed border-slate-700 hover:border-emerald-500/60 bg-slate-950/70 rounded-xl p-5 text-center cursor-pointer transition-colors">
            <input
              type="file"
              accept=".csv,.txt,text/csv"
              onChange={handleCsvFile}
              disabled={uploading}
              className="hidden"
            />
            <div className="flex flex-col items-center gap-1.5 text-xs">
              {uploading ? (
                <Loader2 className="w-5 h-5 text-emerald-400 animate-spin" />
              ) : (
                <Upload className="w-5 h-5 text-slate-400" />
              )}
              <span className="font-semibold text-slate-200">
                {uploading ? 'Parsing & Validating CSV...' : 'Choose CSV File (max 15 MB)'}
              </span>
              <span className="text-[11px] text-slate-500">
                Min 40 valid bars · observed bid/ask preserved · CLI also available via python3 -m colin_quant.historical_loader
              </span>
            </div>
          </label>
        </div>
      </div>

      {statusMsg && (
        <div className="px-4 py-2.5 rounded-lg border border-emerald-500/40 bg-emerald-950/40 text-xs font-mono text-emerald-300">
          {statusMsg}
        </div>
      )}
      {error && (
        <div className="px-4 py-2.5 rounded-lg border border-rose-500/40 bg-rose-950/40 text-xs font-mono text-rose-300">
          {error}
        </div>
      )}

      {/* Cached Real Historical Datasets */}
      <div className="border border-slate-800/90 bg-slate-900/60 rounded-xl divide-y divide-slate-800/80">
        <div className="px-5 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
              <Database className="w-4 h-4 text-emerald-400" />
              Cached Historical Datasets ({datasets.length})
            </h3>
            <p className="text-[11px] text-slate-400 mt-0.5">
              Load any real dataset into Walk-Forward &amp; 2× Gate. Existing Vault efficiency ratings remain untouched.
            </p>
          </div>
          {activeDatasetId && (
            <button
              type="button"
              onClick={onClearToSynthetic}
              className="text-xs text-slate-300 hover:text-white border border-slate-700 px-3 py-1.5 rounded-lg self-start sm:self-center"
            >
              Revert to Synthetic Demo
            </button>
          )}
        </div>

        {loadingList ? (
          <div className="p-8 text-center text-xs text-slate-400 flex items-center justify-center gap-2">
            <Loader2 className="w-4 h-4 animate-spin" /> Loading cached datasets...
          </div>
        ) : datasets.length === 0 ? (
          <div className="p-8 text-center text-xs text-slate-400">
            No cached datasets yet. Fetch a ticker or upload a CSV above.
          </div>
        ) : (
          datasets.map((ds) => {
            const isActive = ds.dataset_id === activeDatasetId;
            return (
              <div
                key={ds.dataset_id}
                className="p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 hover:bg-slate-800/20 transition-colors"
              >
                <div className="space-y-1 min-w-0">
                  <div className="flex flex-wrap items-baseline gap-2">
                    <span className="text-sm font-bold text-slate-100">
                      {ds.symbol} · {ds.interval}
                    </span>
                    <span className="text-[11px] font-mono uppercase text-emerald-400">
                      {ds.source.replace('_', ' ')}
                    </span>
                    {isActive && (
                      <span className="text-[11px] font-semibold uppercase text-amber-300">
                        ACTIVE IN GATE
                      </span>
                    )}
                  </div>
                  <div className="text-xs font-mono tabular-nums text-slate-300 flex flex-wrap gap-x-4 gap-y-0.5">
                    <span>
                      {ds.start_date} &rarr; {ds.end_date}
                    </span>
                    <span>{ds.bar_count.toLocaleString()} bars</span>
                    <span>Avg spr {ds.avg_spread_bps.toFixed(2)} bps</span>
                    <span className="text-slate-400">{ds.spread_source}</span>
                  </div>
                  <div className="text-[11px] font-mono text-slate-500">
                    sha256 {ds.sha256.slice(0, 12)} · {ds.csv_path}
                    {ds.skipped_rows > 0 ? ` · skipped ${ds.skipped_rows}` : ''}
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() => handleActivate(ds.dataset_id)}
                  disabled={loadingId === ds.dataset_id}
                  className={`px-3.5 py-2 rounded-lg text-xs font-semibold border inline-flex items-center gap-1.5 shrink-0 transition-colors ${
                    isActive
                      ? 'border-emerald-500/60 bg-emerald-950/40 text-emerald-300'
                      : 'border-slate-700 bg-slate-950 hover:border-emerald-500/60 text-slate-200'
                  }`}
                >
                  {loadingId === ds.dataset_id ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Play className="w-3.5 h-3.5" />
                  )}
                  {isActive ? 'Reload in Gate' : 'Load into Gate'}
                </button>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
