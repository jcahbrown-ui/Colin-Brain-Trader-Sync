import React, { useEffect, useState } from 'react';
import { Check, Copy, Download, FileCode2, Loader2, Package } from 'lucide-react';
import { QuantFileDetail, QuantFileMeta } from '../types';

export const QuantFileInspector: React.FC = () => {
  const [files, setFiles] = useState<QuantFileMeta[]>([]);
  const [selectedKey, setSelectedKey] = useState<string>('data_pipeline');
  const [detail, setDetail] = useState<QuantFileDetail | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'blocked'>('idle');
  const [includeData, setIncludeData] = useState(false);
  const [packingScope, setPackingScope] = useState<'pipeline' | 'app' | 'ttsky' | null>(null);
  const [bundleError, setBundleError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetch('/api/quant/files')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data) => {
        if (!active) return;
        const list = Array.isArray(data?.files) ? (data.files as QuantFileMeta[]) : [];
        setFiles(list);
        if (list.length > 0 && !list.some((f) => f.key === selectedKey)) {
          setSelectedKey(list[0].key);
        }
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Could not load module list.');
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    fetch(`/api/quant/files/${encodeURIComponent(selectedKey)}`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data: QuantFileDetail) => {
        if (!active) return;
        setDetail(data);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Unable to fetch source file.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedKey]);

  const handleCopy = async () => {
    if (!detail?.content) return;
    try {
      await navigator.clipboard.writeText(detail.content);
      setCopyState('copied');
      window.setTimeout(() => setCopyState('idle'), 1800);
    } catch {
      setCopyState('blocked');
      window.setTimeout(() => setCopyState('idle'), 2600);
    }
  };

  const handleDownload = () => {
    if (!detail) return;
    const filename = detail.label.split('/').pop() || `${detail.key}.py`;
    const blob = new Blob([detail.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const handleDownloadBundle = async (scope: 'pipeline' | 'app' | 'ttsky') => {
    setBundleError(null);
    setPackingScope(scope);
    try {
      const url = `/api/quant/bundle?scope=${scope}&includeData=${includeData ? '1' : '0'}`;
      const res = await fetch(url);
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody?.error || `HTTP ${res.status}`);
      }
      const blob = await res.blob();
      const disp = res.headers.get('Content-Disposition') || '';
      const match = /filename="([^"]+)"/.exec(disp);
      const fallback =
        scope === 'app'
          ? 'colin_full_app.zip'
          : scope === 'ttsky'
          ? 'colin_ttsky_transfer_pack.zip'
          : 'colin_pipeline.zip';
      const filename = match ? match[1] : fallback;
      const objUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = objUrl;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(objUrl);
    } catch (err: unknown) {
      setBundleError(err instanceof Error ? err.message : 'Unable to download bundle.');
    } finally {
      setPackingScope(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-800/80 pb-5">
        <p className="text-xs font-medium text-slate-400">
          Live Workspace Source · Read-Only Allowlisted Endpoints
        </p>
        <h2 className="text-xl font-bold tracking-tight text-slate-100 mt-1 flex items-center gap-2">
          <FileCode2 className="w-5 h-5 text-emerald-400" /> Python Pipeline &amp; QA Suite
        </h2>
        <p className="text-xs text-slate-400 mt-1">
          Inspect or download the audited production modules under <span className="font-mono text-slate-300">colin_quant/</span>, the Python-to-TTSky (vanilla JS) bridge, the QA suite, and the demo script.
        </p>

        {/* Portable ZIP Bundle Export Controls */}
        <div className="mt-4 p-4 rounded-xl border border-slate-800 bg-slate-900/70 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="space-y-1">
            <div className="text-xs font-semibold text-slate-100 flex items-center gap-1.5">
              <Package className="w-4 h-4 text-emerald-400" /> Portable Export Bundle (.zip)
            </div>
            <label className="inline-flex items-center gap-2 text-[11px] text-slate-400 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={includeData}
                onChange={(e) => setIncludeData(e.target.checked)}
                className="accent-emerald-500 rounded"
              />
              Include cached CSV datasets (QQQ/SPY under colin_quant/datasets/)
            </label>
            {bundleError && <div className="text-[11px] font-mono text-rose-400">{bundleError}</div>}
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => handleDownloadBundle('ttsky')}
              disabled={packingScope !== null}
              className="px-3 py-2 rounded-lg border border-sky-500/40 bg-sky-950/50 hover:border-sky-400 text-xs font-medium text-sky-200 inline-flex items-center gap-1.5 disabled:opacity-50"
            >
              {packingScope === 'ttsky' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
              TTSky Bridge (.zip)
            </button>
            <button
              type="button"
              onClick={() => handleDownloadBundle('pipeline')}
              disabled={packingScope !== null}
              className="px-3 py-2 rounded-lg border border-slate-700 bg-slate-950 hover:border-emerald-500/60 text-xs font-medium text-slate-200 inline-flex items-center gap-1.5 disabled:opacity-50"
            >
              {packingScope === 'pipeline' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
              Pipeline Only (.zip)
            </button>
            <button
              type="button"
              onClick={() => handleDownloadBundle('app')}
              disabled={packingScope !== null}
              className="px-3 py-2 rounded-lg border border-emerald-500/50 bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white inline-flex items-center gap-1.5 disabled:opacity-50"
            >
              {packingScope === 'app' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
              Full App (.zip)
            </button>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-4 divide-y divide-slate-800/80 border border-slate-800/90 bg-slate-900/60 rounded-xl h-fit">
          {files.map((f) => {
            const active = f.key === selectedKey;
            return (
              <button
                key={f.key}
                type="button"
                onClick={() => setSelectedKey(f.key)}
                className={`w-full text-left px-4 py-3.5 transition-colors ${
                  active ? 'bg-slate-800/80 text-white' : 'text-slate-300 hover:bg-slate-800/40'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs font-semibold truncate">{f.label}</span>
                  <span className="text-[11px] font-mono tabular-nums text-slate-500 shrink-0">{f.lines}L</span>
                </div>
                <p className="text-[11px] text-slate-400 mt-1 leading-snug">{f.role}</p>
              </button>
            );
          })}
        </div>

        <div className="lg:col-span-8 border border-slate-800/90 bg-slate-900/60 rounded-xl overflow-hidden flex flex-col">
          <div className="px-4 py-3 border-b border-slate-800/90 flex items-center justify-between gap-3">
            <div className="min-w-0">
              <div className="font-mono text-xs font-semibold text-slate-100 truncate">
                {detail?.label || selectedKey}
              </div>
              {detail && (
                <div className="text-[11px] text-slate-400 font-mono">
                  {detail.lines} lines · {(detail.bytes / 1024).toFixed(1)} KB
                </div>
              )}
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={handleCopy}
                disabled={!detail}
                className="px-2.5 py-1.5 rounded-lg border border-slate-700 hover:border-slate-500 text-xs text-slate-200 flex items-center gap-1 disabled:opacity-50"
              >
                {copyState === 'copied' ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                {copyState === 'copied' ? 'Copied' : copyState === 'blocked' ? 'Use Download' : 'Copy'}
              </button>
              <button
                type="button"
                onClick={handleDownload}
                disabled={!detail}
                className="px-2.5 py-1.5 rounded-lg border border-slate-700 hover:border-slate-500 text-xs text-slate-200 flex items-center gap-1 disabled:opacity-50"
              >
                <Download className="w-3.5 h-3.5" /> Download
              </button>
            </div>
          </div>

          <div className="bg-slate-950 overflow-auto max-h-[620px]">
            {loading ? (
              <div className="p-8 flex items-center justify-center gap-2 text-xs text-slate-400">
                <Loader2 className="w-4 h-4 animate-spin" /> Loading module source...
              </div>
            ) : error ? (
              <div className="p-6 text-xs text-rose-400 font-mono">Error: {error}</div>
            ) : (
              <pre className="p-4 text-[11px] font-mono leading-relaxed text-slate-300 whitespace-pre overflow-x-auto">
                {detail?.content}
              </pre>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
