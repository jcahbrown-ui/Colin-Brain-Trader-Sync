import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Check,
  Copy,
  Download,
  ExternalLink,
  Play,
  Radio,
  ShieldCheck,
  Upload,
} from 'lucide-react';
import { ColinBrainRecord } from '../types';
import {
  TTSKY_PORTAL_CHANNEL,
  TTSkySimulationSummary,
  TTSkyTransferBundle,
  buildDemoBrainRecords,
  buildQuantizedTransferBundle,
  dispatchBrainToTTSkyApp,
  downloadTransferBundleJson,
  simulateBundleInTTSky,
} from '../utils/appPortal';
import { CapabilityBenchmark } from '../utils/capabilityMode';
import { OfflineStoreStats } from '../utils/offlineStore';

interface TTSkyDeskTabProps {
  deskReadyBrains: ColinBrainRecord[];
  activeBundle: TTSkyTransferBundle | null;
  onSelectBundle: (bundle: TTSkyTransferBundle) => void;
  onSendToExternalApp: (bundle: TTSkyTransferBundle) => void;
  capability: CapabilityBenchmark;
  offlineStats: OfflineStoreStats;
  swarmConnected: boolean;
  onShowToast: (kind: 'ok' | 'err', text: string) => void;
}

export const TTSkyDeskTab: React.FC<TTSkyDeskTabProps> = ({
  deskReadyBrains,
  activeBundle,
  onSelectBundle,
  onSendToExternalApp,
  capability,
  offlineStats,
  swarmConnected,
  onShowToast,
}) => {
  const demoEntries = useMemo(() => buildDemoBrainRecords(), []);
  const currentBundle = activeBundle ?? demoEntries[0].bundle;

  const [simResult, setSimResult] = useState<TTSkySimulationSummary | null>(null);
  const [running, setRunning] = useState(false);
  const [copiedToken, setCopiedToken] = useState(false);
  const [lastPortalInfo, setLastPortalInfo] = useState<{
    uriPreview: string;
    payloadBytes: number;
    broadcastSent: boolean;
    oversized: boolean;
  } | null>(null);
  const [demoMatrix, setDemoMatrix] = useState<TTSkySimulationSummary[] | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Listen to same-device BroadcastChannel portal deliveries
  useEffect(() => {
    if (typeof BroadcastChannel === 'undefined') return;
    let ch: BroadcastChannel | null = null;
    try {
      ch = new BroadcastChannel(TTSKY_PORTAL_CHANNEL);
      ch.onmessage = (evt: MessageEvent) => {
        const msg = evt.data as { type?: string; bundle?: TTSkyTransferBundle } | null;
        if (msg?.type === 'portal_brain' && msg.bundle?.portableModel) {
          onSelectBundle(msg.bundle);
          onShowToast('ok', `Received ${msg.bundle.displayName} over BroadcastChannel.`);
        }
      };
    } catch {
      ch = null;
    }
    return () => {
      ch?.close();
    };
  }, [onSelectBundle, onShowToast]);

  const handleRunSim = (bundle: TTSkyTransferBundle = currentBundle) => {
    setRunning(true);
    try {
      const res = simulateBundleInTTSky(bundle, 140);
      setSimResult(res);
      onShowToast(
        'ok',
        `TTSky simulated ${res.barsEvaluated} bars (${res.trades} trades · ${res.avgLatencyMs.toFixed(3)} ms avg · ~${res.estRamMb} MB).`
      );
    } finally {
      setRunning(false);
    }
  };

  const handleRunAllThreeDemos = () => {
    const results = demoEntries.map((d) => simulateBundleInTTSky(d.bundle, 140));
    setDemoMatrix(results);
    setSimResult(results[0]);
    onShowToast('ok', 'Executed all 3 Desk-Eligible CNB demo brains inside built-in TTSky.');
  };

  const handleSendPortal = (triggerProtocolLink: boolean) => {
    const res = dispatchBrainToTTSkyApp(currentBundle, { triggerProtocolLink });
    setLastPortalInfo({
      uriPreview: `${res.deepLinkUri.slice(0, 68)}...`,
      payloadBytes: res.payloadBytes,
      broadcastSent: res.broadcastSent,
      oversized: res.oversizedForUri,
    });
    if (triggerProtocolLink) {
      onSendToExternalApp(currentBundle);
    }
  };

  const handleCopyToken = async () => {
    const res = dispatchBrainToTTSkyApp(currentBundle, { triggerProtocolLink: false });
    setLastPortalInfo({
      uriPreview: `${res.deepLinkUri.slice(0, 68)}...`,
      payloadBytes: res.payloadBytes,
      broadcastSent: res.broadcastSent,
      oversized: res.oversizedForUri,
    });
    try {
      await navigator.clipboard.writeText(res.token);
      setCopiedToken(true);
      onShowToast('ok', `Copied base64url brain token (${res.payloadBytes.toLocaleString()} bytes).`);
      window.setTimeout(() => setCopiedToken(false), 2000);
    } catch {
      onShowToast('err', 'Clipboard permission blocked — use .json Download fallback.');
    }
  };

  const handleImportFile = (evt: React.ChangeEvent<HTMLInputElement>) => {
    const file = evt.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result)) as TTSkyTransferBundle;
        if (!parsed || !parsed.portableModel || !Array.isArray(parsed.portableModel.layers)) {
          throw new Error('File is not a valid ttsky_transfer.json bundle.');
        }
        onSelectBundle(parsed);
        setSimResult(simulateBundleInTTSky(parsed, 140));
        onShowToast('ok', `Imported ${parsed.displayName || file.name} (${parsed.portableModel.quantization.toUpperCase()}).`);
      } catch (err: unknown) {
        onShowToast('err', err instanceof Error ? err.message : 'Unable to parse brain JSON.');
      } finally {
        if (fileInputRef.current) fileInputRef.current.value = '';
      }
    };
    reader.readAsText(file);
  };

  const topVaultCandidates = deskReadyBrains.slice(0, 6);

  return (
    <div className="space-y-5">
      {/* Header & Runtime Strip */}
      <div className="border border-slate-800/90 bg-slate-900/70 rounded-xl p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-base font-bold text-slate-100">Built-In TTSky Quantized Desk</h2>
            <span className="px-2 py-0.5 rounded-md border border-emerald-500/40 bg-emerald-950/40 text-[11px] font-mono text-emerald-300">
              colin_ttsky_client.js v1.1.0
            </span>
            <span className="px-2 py-0.5 rounded-md border border-sky-500/40 bg-sky-950/40 text-[11px] font-mono text-sky-300">
              {capability.shortTitle}
            </span>
          </div>
          <p className="text-xs text-slate-400">
            Executes quantized <span className="font-mono text-slate-200">Int8 / Float16</span> neural
            weights natively in mobile RAM with zero external browser windows. Syncs automatically over{' '}
            <span className="font-mono text-slate-300">BroadcastChannel(&apos;cnb_ttsky_portal&apos;)</span>,{' '}
            <span className="font-mono text-slate-300">ttsky://portal-brain</span> deep-link, or{' '}
            <span className="font-mono text-slate-300">
              {swarmConnected ? 'active swarm peer' : `IndexedDB (${offlineStats.outboxPendingCount} queued)`}
            </span>.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={handleRunAllThreeDemos}
            className="px-3 py-1.5 rounded-lg border border-sky-500/50 bg-sky-950/40 hover:bg-sky-900/50 text-xs font-medium text-sky-200 flex items-center gap-1.5"
          >
            <Activity className="w-3.5 h-3.5" /> Run 3-Brain Demo Suite
          </button>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-950 hover:border-slate-500 text-xs font-medium text-slate-200 flex items-center gap-1.5"
          >
            <Upload className="w-3.5 h-3.5" /> Import JSON
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="application/json,.json"
            onChange={handleImportFile}
            className="hidden"
          />
        </div>
      </div>

      {/* 3 Canonical Desk-Eligible Demo Brains */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {demoEntries.map(({ spec, bundle }) => {
          const isSelected = currentBundle.lineageHash === bundle.lineageHash;
          const matrixRow = demoMatrix?.find((m) => m.generationId === bundle.generationId);
          return (
            <button
              key={spec.id}
              type="button"
              onClick={() => {
                onSelectBundle(bundle);
                handleRunSim(bundle);
              }}
              className={`text-left rounded-xl border p-4 transition-colors space-y-2 ${
                isSelected
                  ? 'border-emerald-500/70 bg-emerald-950/25'
                  : 'border-slate-800 bg-slate-900/60 hover:border-slate-600'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-mono font-bold text-slate-100">
                  Brain #{spec.brainIndex - 100} · {spec.symbol}
                </span>
                <span className="text-[10px] font-mono uppercase px-1.5 py-0.5 rounded bg-emerald-950/60 text-emerald-300 border border-emerald-500/30">
                  DESK-ELIGIBLE
                </span>
              </div>
              <div className="text-sm font-semibold text-white">{spec.strategyProfile}</div>
              <div className="text-[11px] font-mono tabular-nums text-slate-300 flex flex-wrap gap-x-3 gap-y-0.5">
                <span>Surv {spec.survivalRatePct.toFixed(1)}%</span>
                <span className="text-emerald-400">Eff {spec.efficiencyPct.toFixed(1)}%</span>
                <span>2× Shp {spec.sharpe2x.toFixed(2)}</span>
              </div>
              {matrixRow && (
                <div className="pt-1.5 border-t border-slate-800/80 text-[11px] font-mono text-sky-300 flex flex-wrap gap-x-3 gap-y-0.5">
                  <span>{matrixRow.trades} trades</span>
                  <span>{matrixRow.netReturnPct >= 0 ? '+' : ''}{matrixRow.netReturnPct}%</span>
                  <span>{matrixRow.avgLatencyMs.toFixed(3)} ms</span>
                  <span>{matrixRow.estRamMb} MB</span>
                </div>
              )}
            </button>
          );
        })}
      </div>

      {/* Loaded Brain Inspector + Tandem Portal Controls */}
      <div className="grid grid-cols-1 lg:grid-cols-5 gap-4">
        <div className="lg:col-span-3 border border-slate-800/90 bg-slate-900/60 rounded-xl p-4 space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <div className="text-[11px] font-mono uppercase text-slate-400">Active Loaded Brain</div>
              <div className="text-lg font-bold text-white flex items-center gap-2">
                {currentBundle.displayName}
                <span className="text-xs font-mono text-emerald-400">
                  {currentBundle.validationScore.toFixed(1)}%
                </span>
              </div>
              <div className="text-xs text-slate-400">
                {currentBundle.strategyProfile} · {currentBundle.symbol} ·{' '}
                {currentBundle.portableModel.quantization.toUpperCase()} quantized · #{currentBundle.lineageHash}
              </div>
            </div>
            <button
              type="button"
              onClick={() => handleRunSim(currentBundle)}
              disabled={running}
              className="px-3.5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white flex items-center gap-1.5 disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5" /> {running ? 'Running...' : 'Run 140-Bar Sim'}
            </button>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs font-mono tabular-nums">
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
              <div className="text-[10px] text-slate-500 font-sans">Survival Rate</div>
              <div className="text-slate-100 font-semibold">{currentBundle.survivalRatePct.toFixed(1)}%</div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
              <div className="text-[10px] text-slate-500 font-sans">Desk Efficiency</div>
              <div className="text-emerald-400 font-semibold">{currentBundle.validationScore.toFixed(1)}%</div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
              <div className="text-[10px] text-slate-500 font-sans">Est. Model RAM</div>
              <div className="text-sky-300 font-semibold">
                {simResult ? `${simResult.estRamMb} MB` : '~0.26 MB'}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
              <div className="text-[10px] text-slate-500 font-sans">Avg Latency</div>
              <div className="text-amber-300 font-semibold">
                {simResult ? `${simResult.avgLatencyMs.toFixed(3)} ms` : '—'}
              </div>
            </div>
          </div>

          {simResult && (
            <div className="space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-slate-300">
                <span>
                  Sim Output ({simResult.barsEvaluated} bars · 2× stress friction):{' '}
                  <strong className="text-slate-100">{simResult.trades} trades</strong> · Win{' '}
                  <strong className="text-emerald-400">{simResult.winRatePct}%</strong> · Net{' '}
                  <strong className={simResult.netReturnPct >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                    {simResult.netReturnPct >= 0 ? '+' : ''}{simResult.netReturnPct}%
                  </strong>
                </span>
                <span className="text-slate-500">p95 {simResult.p95LatencyMs.toFixed(3)} ms</span>
              </div>
              <div className="max-h-44 overflow-y-auto rounded-lg border border-slate-800 bg-slate-950/70 divide-y divide-slate-800/60 text-[11px] font-mono">
                {simResult.signals.map((sig) => (
                  <div key={`${sig.bar}-${sig.action}`} className="px-3 py-1.5 flex items-center justify-between gap-2">
                    <span className="text-slate-500">Bar {sig.bar}</span>
                    <span className="text-slate-200">${sig.price.toFixed(2)}</span>
                    <span
                      className={
                        sig.action === 'BUY'
                          ? 'text-emerald-400 font-semibold'
                          : sig.action === 'SELL'
                          ? 'text-rose-400 font-semibold'
                          : 'text-slate-500'
                      }
                    >
                      {sig.action}
                    </span>
                    <span className="text-slate-400">{sig.score.toFixed(5)}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Tandem Portal Panel */}
        <div className="lg:col-span-2 border border-slate-800/90 bg-slate-900/60 rounded-xl p-4 space-y-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <Radio className="w-4 h-4 text-emerald-400" />
            Tandem Portal to TTSky Android App
          </div>
          <p className="text-xs text-slate-400">
            Packages <span className="font-mono text-slate-200">ttsky-v1.2-colin</span> quantized{' '}
            <span className="font-mono text-slate-200">Int8</span> weights for same-device deep-link or
            multi-device swarm handoff.
          </p>

          <div className="space-y-2">
            <button
              type="button"
              onClick={() => handleSendPortal(true)}
              className="w-full px-3 py-2.5 rounded-lg bg-emerald-600/90 hover:bg-emerald-500 text-xs font-semibold text-white flex items-center justify-center gap-2"
            >
              <ExternalLink className="w-3.5 h-3.5" /> Send Brain to TTSky App (ttsky://)
            </button>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => void handleCopyToken()}
                className="px-3 py-2 rounded-lg border border-slate-700 bg-slate-950 hover:border-slate-500 text-xs font-medium text-slate-200 flex items-center justify-center gap-1.5"
              >
                {copiedToken ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                {copiedToken ? 'Copied' : 'Copy Token'}
              </button>
              <button
                type="button"
                onClick={() => {
                  downloadTransferBundleJson(currentBundle);
                  onShowToast('ok', `Downloaded ${currentBundle.generationId}_ttsky_transfer.json`);
                }}
                className="px-3 py-2 rounded-lg border border-slate-700 bg-slate-950 hover:border-slate-500 text-xs font-medium text-slate-200 flex items-center justify-center gap-1.5"
              >
                <Download className="w-3.5 h-3.5" /> Download JSON
              </button>
            </div>
          </div>

          {lastPortalInfo && (
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 text-[11px] font-mono space-y-1">
              <div className="text-emerald-300 flex items-center gap-1.5">
                <ShieldCheck className="w-3.5 h-3.5" />
                Payload: {lastPortalInfo.payloadBytes.toLocaleString()} bytes · BC{' '}
                {lastPortalInfo.broadcastSent ? 'SENT' : 'N/A'}
              </div>
              <div className="text-slate-500 break-all">{lastPortalInfo.uriPreview}</div>
              {lastPortalInfo.oversized && (
                <div className="text-amber-300">Oversized for URI — use .json Download fallback.</div>
              )}
            </div>
          )}

          {topVaultCandidates.length > 0 && (
            <div className="pt-2 border-t border-slate-800/80 space-y-1.5">
              <div className="text-[11px] text-slate-400">Load from Vault (75%–95% Desk-Ready):</div>
              <div className="flex flex-wrap gap-1.5">
                {topVaultCandidates.map((b) => (
                  <button
                    key={b.artifactId}
                    type="button"
                    onClick={() => {
                      const bundle = buildQuantizedTransferBundle(b);
                      onSelectBundle(bundle);
                      handleRunSim(bundle);
                    }}
                    className="px-2 py-1 rounded-md border border-slate-800 bg-slate-950 hover:border-emerald-500/50 text-[11px] font-mono text-slate-300"
                  >
                    {b.displayName} ({b.effectivenessPct.toFixed(1)}%)
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
