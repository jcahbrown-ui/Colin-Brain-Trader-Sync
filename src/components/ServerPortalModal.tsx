import React, { useState, useEffect } from 'react';
import {
  Wifi,
  Server,
  Globe,
  X,
  CheckCircle2,
  XCircle,
  Loader2,
  Copy,
  Check,
  Download,
  Code2,
  Plug,
  Cpu,
  Radio,
  Send,
} from 'lucide-react';
import {
  PortalConfig,
  PortalMode,
  PortalHealthResult,
  validatePortalUrl,
  checkPortalConnection,
  generatePortalFetchSnippet,
  generateLocalWifiServerPython,
} from '../utils/aiPortal';
import { MemoryBudget } from '../utils/memoryBudget';
import { SwarmSnapshot, buildDefaultSwarmWsUrl } from '../utils/swarmCoordinator';
import { WakeLockSnapshot } from '../utils/wakeLock';
import { WorkerPoolTelemetry } from '../utils/workerPool';
import { SwarmTelemetryBar } from './SwarmTelemetryBar';

interface ServerPortalModalProps {
  isOpen: boolean;
  onClose: () => void;
  config: PortalConfig;
  onSaveConfig: (next: PortalConfig) => void;
  initialTab?: 'settings' | 'swarm' | 'code';
  memoryBudget?: MemoryBudget;
  workerTelemetry?: WorkerPoolTelemetry;
  swarm?: SwarmSnapshot;
  wakeLock?: WakeLockSnapshot;
  onToggleWakeLock?: () => void;
  onConnectLanSwarm?: (wsUrl: string, roomId: string) => void;
  onCreateP2POffer?: () => Promise<string>;
  onAcceptP2POffer?: (offerToken: string) => Promise<string>;
  onCompleteP2PAnswer?: (answerToken: string) => Promise<void>;
  onDisconnectSwarm?: () => void;
  onBroadcastEliteDelta?: () => void;
}

const MODE_OPTIONS: Array<{
  id: PortalMode;
  title: string;
  subtitle: string;
  icon: React.ReactNode;
}> = [
  {
    id: 'hosted',
    title: 'Hosted Server',
    subtitle: 'Uses Colin’s built-in /api/colin/ai backend',
    icon: <Server className="w-4 h-4 text-indigo-400" />,
  },
  {
    id: 'custom_colin',
    title: 'Custom Colin URL (Wi-Fi / LAN)',
    subtitle: 'Connects to colin_wifi_server.py on your network',
    icon: <Wifi className="w-4 h-4 text-emerald-400" />,
  },
  {
    id: 'openai_compat',
    title: 'Local / Wi-Fi LLM Server',
    subtitle: 'Ollama, LM Studio, or llama.cpp (/v1/chat/completions)',
    icon: <Globe className="w-4 h-4 text-amber-400" />,
  },
];

export const ServerPortalModal: React.FC<ServerPortalModalProps> = ({
  isOpen,
  onClose,
  config,
  onSaveConfig,
  initialTab = 'settings',
  memoryBudget,
  workerTelemetry,
  swarm,
  wakeLock,
  onToggleWakeLock,
  onConnectLanSwarm,
  onCreateP2POffer,
  onAcceptP2POffer,
  onCompleteP2PAnswer,
  onDisconnectSwarm,
  onBroadcastEliteDelta,
}) => {
  const [tab, setTab] = useState<'settings' | 'swarm' | 'code'>(initialTab);
  const [draft, setDraft] = useState<PortalConfig>(config);
  const [urlError, setUrlError] = useState<string>('');
  const [testing, setTesting] = useState(false);
  const [healthResult, setHealthResult] = useState<PortalHealthResult | null>(null);
  const [copiedTarget, setCopiedTarget] = useState<'fetch' | 'python' | 'token' | 'cap' | null>(null);

  const [swarmRoom, setSwarmRoom] = useState(swarm?.roomId || 'colin-lan-1');
  const [swarmWsUrl, setSwarmWsUrl] = useState(swarm?.wsUrl || buildDefaultSwarmWsUrl('colin-lan-1'));
  const [p2pRemoteToken, setP2pRemoteToken] = useState('');
  const [p2pLocalToken, setP2pLocalToken] = useState('');
  const [p2pError, setP2pError] = useState('');
  const [p2pBusy, setP2pBusy] = useState(false);

  useEffect(() => {
    if (isOpen) {
      setDraft(config);
      setTab(initialTab);
      setUrlError('');
      setHealthResult(null);
      setP2pError('');
      if (swarm?.roomId) setSwarmRoom(swarm.roomId);
      if (swarm?.wsUrl) setSwarmWsUrl(swarm.wsUrl);
      if (swarm?.localToken) setP2pLocalToken(swarm.localToken);
    }
  }, [isOpen, config, initialTab, swarm?.roomId, swarm?.wsUrl, swarm?.localToken]);

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const isCustom = draft.mode !== 'hosted';

  const handleTestConnection = async () => {
    setUrlError('');
    setHealthResult(null);
    let targetDraft = draft;
    if (isCustom) {
      const check = validatePortalUrl(draft.serverUrl);
      if (!check.valid) {
        setUrlError(check.error || 'Invalid URL.');
        return;
      }
      targetDraft = { ...draft, serverUrl: check.normalized };
      setDraft(targetDraft);
    }
    setTesting(true);
    try {
      const res = await checkPortalConnection(targetDraft);
      setHealthResult(res);
    } finally {
      setTesting(false);
    }
  };

  const handleSave = () => {
    setUrlError('');
    if (isCustom) {
      const check = validatePortalUrl(draft.serverUrl);
      if (!check.valid) {
        setUrlError(check.error || 'Invalid URL.');
        return;
      }
      onSaveConfig({
        mode: draft.mode,
        serverUrl: check.normalized,
        modelName: draft.modelName.trim() || 'llama3.2',
      });
    } else {
      onSaveConfig({ ...draft, mode: 'hosted' });
    }
    onClose();
  };

  const handleCopy = async (text: string, target: 'fetch' | 'python' | 'token' | 'cap') => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedTarget(target);
      window.setTimeout(() => setCopiedTarget(null), 2000);
    } catch {
      // Clipboard API may be restricted in some iframes
    }
  };

  const capacitorCmds = [
    '# 1. Install Capacitor Android + optional ForegroundService plugin',
    'npm install @capacitor/core @capacitor/cli @capacitor/android @capawesome-team/capacitor-android-foreground-service',
    '',
    '# 2. Build web bundle & sync Android project (capacitor.config.ts already included)',
    'npm run build',
    'npx cap add android',
    'npx cap sync android',
    '',
    '# 3. Apply Wake-Lock & ForegroundService snippets from android-native/ into:',
    '#    - android/app/src/main/AndroidManifest.xml (see android-native/AndroidManifest.xml.patch)',
    '#    - android/app/src/main/java/com/colin/quantdesk/MainActivity.java (see android-native/MainActivity.java.snippet)',
    '',
    '# 4. Optional ONNX Runtime Web (for agent.onnx with explicit tensor.dispose()):',
    'npm install onnxruntime-web',
  ].join('\n');

  const handleDownloadPython = () => {
    const script = generateLocalWifiServerPython();
    const blob = new Blob([script], { type: 'text/x-python;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'colin_wifi_server.py';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const fetchSnippet = generatePortalFetchSnippet(draft);
  const pythonScript = generateLocalWifiServerPython();

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/85 backdrop-blur-sm flex items-center justify-center p-4"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="URL and AI Server Portal"
    >
      <div
        className="max-w-2xl w-full bg-slate-900 border border-slate-800 rounded-2xl shadow-2xl flex flex-col overflow-hidden max-h-[90vh]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-slate-950/70">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-emerald-500 to-indigo-600 flex items-center justify-center shadow-md">
              <Wifi className="w-5 h-5 text-white" />
            </div>
            <div>
              <h3 className="text-base font-bold text-white">URL &amp; AI Server Portal</h3>
              <p className="text-[11px] text-slate-400">
                Route Colin to the hosted server, a local Wi-Fi server, or a local LLM
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-2 rounded-xl text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
            aria-label="Close portal modal"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Tabs */}
        <div className="px-6 pt-3 border-b border-slate-800 flex gap-2 bg-slate-950/40 overflow-x-auto">
          <button
            type="button"
            onClick={() => setTab('settings')}
            className={`px-4 py-2 text-xs font-bold border-b-2 transition-colors flex items-center gap-1.5 whitespace-nowrap ${
              tab === 'settings'
                ? 'border-indigo-500 text-white'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            <Plug className="w-3.5 h-3.5" /> Connection Settings
          </button>
          <button
            type="button"
            onClick={() => setTab('swarm')}
            className={`px-4 py-2 text-xs font-bold border-b-2 transition-colors flex items-center gap-1.5 whitespace-nowrap ${
              tab === 'swarm'
                ? 'border-emerald-400 text-white'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            <Cpu className="w-3.5 h-3.5" /> Two-Device Swarm
          </button>
          <button
            type="button"
            onClick={() => setTab('code')}
            className={`px-4 py-2 text-xs font-bold border-b-2 transition-colors flex items-center gap-1.5 whitespace-nowrap ${
              tab === 'code'
                ? 'border-indigo-500 text-white'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            <Code2 className="w-3.5 h-3.5" /> Server &amp; APK Code
          </button>
        </div>

        <div className="p-6 overflow-y-auto space-y-5">
          {tab === 'swarm' ? (
            <div className="space-y-4">
              {memoryBudget && workerTelemetry && swarm && wakeLock && onToggleWakeLock && (
                <SwarmTelemetryBar
                  memoryBudget={memoryBudget}
                  workerTelemetry={workerTelemetry}
                  swarm={swarm}
                  wakeLock={wakeLock}
                  onToggleWakeLock={onToggleWakeLock}
                  onOpenSwarmModal={() => {}}
                  compact
                />
              )}

              {/* Partition summary */}
              {swarm && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px] font-mono tabular-nums">
                  <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800">
                    <div className="text-slate-500 font-sans">Local Shard</div>
                    <div className="text-slate-100 font-semibold">
                      {swarm.allocation.localPct}% ({swarm.allocation.localPopulationCount})
                    </div>
                  </div>
                  <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800">
                    <div className="text-slate-500 font-sans">Peer Shard</div>
                    <div className="text-slate-100 font-semibold">
                      {swarm.allocation.peerPct}% ({swarm.allocation.peerPopulationCount})
                    </div>
                  </div>
                  <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800">
                    <div className="text-slate-500 font-sans">Deltas Tx / Rx</div>
                    <div className="text-emerald-400 font-semibold">
                      {swarm.deltasSent} / {swarm.deltasReceived}
                    </div>
                  </div>
                  <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800">
                    <div className="text-slate-500 font-sans">Merged Vault</div>
                    <div className="text-sky-300 font-semibold">{swarm.deltasMerged}</div>
                  </div>
                </div>
              )}

              {/* Mode A: Server-Relayed LAN / Cloud WebSocket Swarm */}
              <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-bold text-white flex items-center gap-1.5">
                      <Wifi className="w-3.5 h-3.5 text-emerald-400" /> Mode A · LAN / Cloud WebSocket Swarm
                    </div>
                    <div className="text-[11px] text-slate-400">
                      Pair Desktop + Pixel over local Wi-Fi or Tailscale via <span className="font-mono">/ws/swarm</span> (delta-only sync, max 16 KB).
                    </div>
                  </div>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                  <input
                    type="text"
                    value={swarmRoom}
                    onChange={(e) => {
                      const nextRoom = e.target.value;
                      setSwarmRoom(nextRoom);
                      setSwarmWsUrl(buildDefaultSwarmWsUrl(nextRoom || 'colin-lan-1'));
                    }}
                    placeholder="Room ID"
                    className="bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs font-mono text-white"
                  />
                  <input
                    type="text"
                    value={swarmWsUrl}
                    onChange={(e) => setSwarmWsUrl(e.target.value)}
                    placeholder="ws://192.168.1.50:3000/ws/swarm"
                    className="sm:col-span-2 bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs font-mono text-white"
                  />
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => onConnectLanSwarm?.(swarmWsUrl, swarmRoom)}
                    className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white"
                  >
                    Connect LAN Swarm
                  </button>
                  {onBroadcastEliteDelta && swarm?.status === 'connected' && (
                    <button
                      type="button"
                      onClick={onBroadcastEliteDelta}
                      className="px-3 py-1.5 rounded-lg border border-sky-500/40 bg-sky-950/50 text-sky-200 text-xs font-semibold inline-flex items-center gap-1.5"
                    >
                      <Send className="w-3.5 h-3.5" /> Broadcast Elite Delta
                    </button>
                  )}
                  {swarm && swarm.mode !== 'standalone' && (
                    <button
                      type="button"
                      onClick={() => onDisconnectSwarm?.()}
                      className="px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-900 text-xs text-slate-300"
                    >
                      Switch to Offline
                    </button>
                  )}
                </div>
              </div>

              {/* Mode B: Server-Free Direct P2P WebRTC */}
              <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-3">
                <div>
                  <div className="text-xs font-bold text-white flex items-center gap-1.5">
                    <Radio className="w-3.5 h-3.5 text-sky-400" /> Mode B · Server-Free Direct P2P (WebRTC DataChannel)
                  </div>
                  <div className="text-[11px] text-slate-400">
                    Pair two Android phones (or phone + browser) directly over Wi-Fi using a compact SDP handshake token—zero server required.
                  </div>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    disabled={p2pBusy || !onCreateP2POffer}
                    onClick={async () => {
                      if (!onCreateP2POffer) return;
                      setP2pBusy(true);
                      setP2pError('');
                      try {
                        const tok = await onCreateP2POffer();
                        setP2pLocalToken(tok);
                      } catch (e: unknown) {
                        setP2pError(e instanceof Error ? e.message : 'Offer creation failed.');
                      } finally {
                        setP2pBusy(false);
                      }
                    }}
                    className="px-3 py-1.5 rounded-lg border border-sky-500/40 bg-sky-950/50 hover:border-sky-400 text-xs font-semibold text-sky-200 disabled:opacity-50"
                  >
                    1. Create Offer Token (Host)
                  </button>
                  <button
                    type="button"
                    disabled={p2pBusy || !p2pRemoteToken.trim() || !onAcceptP2POffer}
                    onClick={async () => {
                      if (!onAcceptP2POffer) return;
                      setP2pBusy(true);
                      setP2pError('');
                      try {
                        const ans = await onAcceptP2POffer(p2pRemoteToken);
                        setP2pLocalToken(ans);
                      } catch (e: unknown) {
                        setP2pError(e instanceof Error ? e.message : 'Invalid offer token.');
                      } finally {
                        setP2pBusy(false);
                      }
                    }}
                    className="px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-900 hover:border-sky-400 text-xs text-slate-200 disabled:opacity-50"
                  >
                    Accept Offer → Answer (Joiner)
                  </button>
                  <button
                    type="button"
                    disabled={p2pBusy || !p2pRemoteToken.trim() || !onCompleteP2PAnswer}
                    onClick={async () => {
                      if (!onCompleteP2PAnswer) return;
                      setP2pBusy(true);
                      setP2pError('');
                      try {
                        await onCompleteP2PAnswer(p2pRemoteToken);
                      } catch (e: unknown) {
                        setP2pError(e instanceof Error ? e.message : 'Invalid answer token.');
                      } finally {
                        setP2pBusy(false);
                      }
                    }}
                    className="px-3 py-1.5 rounded-lg border border-emerald-500/40 bg-emerald-950/40 text-xs text-emerald-300 disabled:opacity-50"
                  >
                    2. Apply Answer Token (Host)
                  </button>
                </div>

                {p2pLocalToken && (
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[11px] text-slate-400">
                      <span>Your Handshake Token (share with peer):</span>
                      <button
                        type="button"
                        onClick={() => handleCopy(p2pLocalToken, 'token')}
                        className="text-emerald-400 inline-flex items-center gap-1"
                      >
                        {copiedTarget === 'token' ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                        {copiedTarget === 'token' ? 'Copied' : 'Copy Token'}
                      </button>
                    </div>
                    <textarea
                      readOnly
                      value={p2pLocalToken}
                      rows={2}
                      className="w-full bg-slate-900 border border-slate-800 rounded-lg p-2 text-[10px] font-mono text-emerald-300"
                    />
                  </div>
                )}

                <textarea
                  value={p2pRemoteToken}
                  onChange={(e) => setP2pRemoteToken(e.target.value)}
                  placeholder="Paste peer's Offer or Answer handshake token here..."
                  rows={2}
                  className="w-full bg-slate-900 border border-slate-800 rounded-lg p-2 text-[10px] font-mono text-slate-200"
                />

                {(p2pError || swarm?.lastError) && (
                  <div className="text-[11px] font-mono text-rose-400">{p2pError || swarm?.lastError}</div>
                )}
              </div>
            </div>
          ) : tab === 'settings' ? (
            <>
              <div className="space-y-2.5">
                <label className="text-xs uppercase tracking-wider text-slate-400 font-semibold block">
                  Active AI Brain Portal
                </label>
                <div className="grid grid-cols-1 gap-2.5">
                  {MODE_OPTIONS.map((opt) => {
                    const active = draft.mode === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => {
                          setDraft((prev) => ({ ...prev, mode: opt.id }));
                          setHealthResult(null);
                          setUrlError('');
                        }}
                        className={`text-left p-3.5 rounded-xl border transition-all flex items-center gap-3 ${
                          active
                            ? 'bg-indigo-950/50 border-indigo-500 text-white'
                            : 'bg-slate-950 border-slate-800 text-slate-300 hover:border-slate-700'
                        }`}
                      >
                        <div className="w-9 h-9 rounded-lg bg-slate-900 border border-slate-800 flex items-center justify-center shrink-0">
                          {opt.icon}
                        </div>
                        <div className="flex-1 min-w-0">
                          <div className="text-sm font-bold">{opt.title}</div>
                          <div className="text-xs text-slate-400">{opt.subtitle}</div>
                        </div>
                        <div
                          className={`w-4 h-4 rounded-full border-2 shrink-0 ${
                            active ? 'border-indigo-400 bg-indigo-500' : 'border-slate-600'
                          }`}
                        />
                      </button>
                    );
                  })}
                </div>
              </div>

              {isCustom && (
                <div className="space-y-3 bg-slate-950 border border-slate-800 rounded-xl p-4">
                  <div>
                    <label className="text-xs uppercase tracking-wider text-slate-400 font-semibold block mb-1.5">
                      Server URL (http:// or https://)
                    </label>
                    <input
                      type="url"
                      value={draft.serverUrl}
                      onChange={(e) => {
                        setDraft((prev) => ({ ...prev, serverUrl: e.target.value }));
                        setUrlError('');
                        setHealthResult(null);
                      }}
                      placeholder={
                        draft.mode === 'openai_compat'
                          ? 'http://192.168.1.50:11434'
                          : 'http://192.168.1.50:8000'
                      }
                      className="w-full bg-slate-900 border border-slate-800 rounded-xl px-4 py-2.5 text-sm font-mono text-white focus:outline-none focus:border-indigo-500"
                    />
                    {urlError && <p className="text-xs text-rose-400 mt-1.5">{urlError}</p>}
                  </div>

                  {draft.mode === 'openai_compat' && (
                    <div>
                      <label className="text-xs uppercase tracking-wider text-slate-400 font-semibold block mb-1.5">
                        Model Name
                      </label>
                      <input
                        type="text"
                        value={draft.modelName}
                        onChange={(e) => setDraft((prev) => ({ ...prev, modelName: e.target.value }))}
                        placeholder="llama3.2"
                        className="w-full bg-slate-900 border border-slate-800 rounded-xl px-4 py-2.5 text-sm font-mono text-white focus:outline-none focus:border-indigo-500"
                      />
                    </div>
                  )}

                  <p className="text-[11px] text-slate-400 leading-relaxed">
                    Custom URLs are called directly from your browser so local Wi-Fi addresses work on your own network.
                    If this page is loaded over HTTPS, browsers may block plain HTTP local URLs unless you run the app
                    locally over HTTP or use an HTTPS tunnel.
                  </p>
                </div>
              )}

              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  onClick={handleTestConnection}
                  disabled={testing}
                  className="px-4 py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-100 font-bold text-xs flex items-center gap-2 transition-colors disabled:opacity-60"
                >
                  {testing ? <Loader2 className="w-4 h-4 animate-spin" /> : <Wifi className="w-4 h-4 text-emerald-400" />}
                  {testing ? 'Testing...' : 'Test Connection'}
                </button>
                <div className="flex-1" />
                <button
                  type="button"
                  onClick={onClose}
                  className="px-4 py-2.5 rounded-xl bg-slate-900 border border-slate-800 hover:bg-slate-800 text-slate-300 font-bold text-xs transition-colors"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={handleSave}
                  className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-purple-600 hover:from-indigo-500 hover:to-purple-500 text-white font-bold text-xs shadow-lg shadow-indigo-600/30 transition-all"
                >
                  Save Portal Settings
                </button>
              </div>

              {healthResult && (
                <div
                  className={`p-3 rounded-xl border text-xs font-mono flex items-center gap-2 ${
                    healthResult.ok
                      ? 'bg-emerald-950/40 border-emerald-500/40 text-emerald-300'
                      : 'bg-rose-950/40 border-rose-500/40 text-rose-300'
                  }`}
                >
                  {healthResult.ok ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                  ) : (
                    <XCircle className="w-4 h-4 text-rose-400 shrink-0" />
                  )}
                  <span>{healthResult.message}</span>
                </div>
              )}
            </>
          ) : (
            <div className="space-y-5">
              {/* Portal Fetch Snippet */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs uppercase tracking-wider text-slate-400 font-semibold">
                    Client Portal Connector (TypeScript)
                  </span>
                  <button
                    type="button"
                    onClick={() => handleCopy(fetchSnippet, 'fetch')}
                    className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-[11px] font-bold flex items-center gap-1"
                  >
                    {copiedTarget === 'fetch' ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                    {copiedTarget === 'fetch' ? 'Copied' : 'Copy'}
                  </button>
                </div>
                <pre className="bg-slate-950 border border-slate-800 rounded-xl p-4 text-[11px] font-mono text-cyan-300 overflow-x-auto leading-relaxed">
                  {fetchSnippet}
                </pre>
              </div>

              {/* Standalone Local Wi-Fi Server */}
              <div className="space-y-2">
                <div className="flex items-center justify-between flex-wrap gap-2">
                  <span className="text-xs uppercase tracking-wider text-slate-400 font-semibold">
                    Standalone Wi-Fi AI Server (colin_wifi_server.py)
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => handleCopy(pythonScript, 'python')}
                      className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-[11px] font-bold flex items-center gap-1"
                    >
                      {copiedTarget === 'python' ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                      {copiedTarget === 'python' ? 'Copied' : 'Copy'}
                    </button>
                    <button
                      type="button"
                      onClick={handleDownloadPython}
                      className="px-3 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-bold flex items-center gap-1"
                    >
                      <Download className="w-3.5 h-3.5" /> Download .py
                    </button>
                  </div>
                </div>
                <pre className="bg-slate-950 border border-slate-800 rounded-xl p-4 text-[11px] font-mono text-emerald-300 overflow-auto max-h-64 leading-relaxed">
                  {pythonScript}
                </pre>
              </div>
              {/* Capacitor Android APK Sync Commands */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs uppercase tracking-wider text-slate-400 font-semibold">
                    Capacitor Android APK &amp; Foreground Service Setup
                  </span>
                  <button
                    type="button"
                    onClick={() => handleCopy(capacitorCmds, 'cap')}
                    className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-[11px] font-bold flex items-center gap-1"
                  >
                    {copiedTarget === 'cap' ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                    {copiedTarget === 'cap' ? 'Copied' : 'Copy'}
                  </button>
                </div>
                <pre className="bg-slate-950 border border-slate-800 rounded-xl p-4 text-[11px] font-mono text-sky-300 overflow-x-auto leading-relaxed">
                  {capacitorCmds}
                </pre>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
