import React, { useState } from 'react';
import { Sparkles, X, Bot, Loader2, Wifi } from 'lucide-react';
import { PortalConfig, getPortalLabel, sendPortalQuery } from '../utils/aiPortal';

interface GeminiAssistantModalProps {
  isOpen: boolean;
  onClose: () => void;
  initialPrompt: string;
  mode: string;
  portalConfig: PortalConfig;
  onOpenPortalSettings: () => void;
}

export const GeminiAssistantModal: React.FC<GeminiAssistantModalProps> = ({
  isOpen,
  onClose,
  initialPrompt,
  mode,
  portalConfig,
  onOpenPortalSettings,
}) => {
  const [prompt, setPrompt] = useState(initialPrompt);
  const [response, setResponse] = useState('');
  const [loading, setLoading] = useState(false);

  React.useEffect(() => {
    if (isOpen) {
      setPrompt(initialPrompt);
      if (initialPrompt) {
        handleGenerate(initialPrompt);
      }
    }
  }, [isOpen, initialPrompt]);

  React.useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, onClose]);

  const handleGenerate = async (queryToRun?: string) => {
    const q = queryToRun ?? prompt;
    if (!q.trim()) return;
    setLoading(true);
    setResponse('');

    try {
      const output = await sendPortalQuery(portalConfig, q, mode);
      setResponse(output);
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Connection failed.';
      setResponse(`Error: ${message}`);
    } finally {
      setLoading(false);
    }
  };

  if (!isOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Audit Notes Assistant"
    >
      <div
        className="max-w-xl w-full bg-slate-900 border border-slate-800 rounded-2xl shadow-2xl flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-slate-950/60">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-xl bg-gradient-to-tr from-indigo-600 to-purple-600 flex items-center justify-center shadow-md shrink-0">
              <Bot className="w-4 h-4 text-white" />
            </div>
            <div className="min-w-0">
              <h3 className="text-base font-bold text-white">AI Brain Assistant</h3>
              <p className="text-[11px] text-slate-400 uppercase tracking-wider truncate">
                Mode: {mode} · {getPortalLabel(portalConfig)}
              </p>
            </div>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={onOpenPortalSettings}
              className="px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-emerald-300 text-[11px] font-bold flex items-center gap-1 transition-colors"
              title="Configure URL & AI Server Portal"
            >
              <Wifi className="w-3.5 h-3.5" /> Portal
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close Audit Notes"
              className="p-2 rounded-xl text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        <div className="p-6 space-y-4 max-h-[60vh] overflow-y-auto">
          <div>
            <label className="text-xs uppercase tracking-wider text-slate-400 font-semibold block mb-1.5">Prompt</label>
            <textarea
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              rows={3}
              className="w-full bg-slate-950 border border-slate-800 rounded-xl p-3 text-sm text-white focus:outline-none focus:border-indigo-500 font-sans"
            />
          </div>

          <button
            type="button"
            onClick={() => handleGenerate()}
            disabled={loading || !prompt.trim()}
            className="w-full py-3 rounded-xl bg-gradient-to-r from-indigo-600 to-purple-600 text-white font-bold shadow-lg shadow-indigo-600/30 hover:from-indigo-500 hover:to-purple-500 transition-all flex items-center justify-center gap-2 disabled:opacity-60"
          >
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
            {loading ? 'Consulting AI Brain...' : 'Generate AI Analysis'}
          </button>

          {response && (
            <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 text-sm text-slate-200 leading-relaxed font-sans whitespace-pre-wrap shadow-inner">
              {response}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
