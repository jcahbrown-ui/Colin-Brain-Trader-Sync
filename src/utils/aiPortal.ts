export type PortalMode = 'hosted' | 'custom_colin' | 'openai_compat';

export interface PortalConfig {
  mode: PortalMode;
  serverUrl: string;
  modelName: string;
}

export interface PortalHealthResult {
  ok: boolean;
  latencyMs: number;
  message: string;
}

export const DEFAULT_PORTAL_CONFIG: PortalConfig = {
  mode: 'hosted',
  serverUrl: 'http://192.168.1.50:8000',
  modelName: 'llama3.2',
};

const STORAGE_KEY = 'colin_portal_config';
const REQUEST_TIMEOUT_MS = 12000;
const HEALTH_TIMEOUT_MS = 5000;

export function validatePortalUrl(rawUrl: string): { valid: boolean; normalized: string; error?: string } {
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    return { valid: false, normalized: '', error: 'Enter a server URL (e.g. http://192.168.1.50:8000).' };
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return { valid: false, normalized: '', error: 'URL must start with http:// or https://.' };
    }
    const cleanPath = parsed.pathname.replace(/\/+$/, '');
    const normalized = `${parsed.origin}${cleanPath}`;
    return { valid: true, normalized };
  } catch {
    return { valid: false, normalized: '', error: 'Invalid URL format. Example: http://192.168.1.50:8000' };
  }
}

export function loadPortalConfig(): PortalConfig {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_PORTAL_CONFIG;
    const parsed = JSON.parse(raw) as Partial<PortalConfig>;
    const mode: PortalMode =
      parsed.mode === 'custom_colin' || parsed.mode === 'openai_compat' ? parsed.mode : 'hosted';
    const serverUrl = typeof parsed.serverUrl === 'string' ? parsed.serverUrl : DEFAULT_PORTAL_CONFIG.serverUrl;
    const modelName = typeof parsed.modelName === 'string' && parsed.modelName.trim()
      ? parsed.modelName.trim()
      : DEFAULT_PORTAL_CONFIG.modelName;
    return { mode, serverUrl, modelName };
  } catch {
    return DEFAULT_PORTAL_CONFIG;
  }
}

export function savePortalConfig(config: PortalConfig): void {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(config));
}

export function getPortalLabel(config: PortalConfig): string {
  if (config.mode === 'hosted') return 'Hosted Server (/api/colin/ai)';
  if (config.mode === 'custom_colin') return `Custom Colin URL (${config.serverUrl})`;
  return `Local LLM (${config.serverUrl})`;
}

async function fetchWithTimeout(url: string, init: RequestInit, timeoutMs: number): Promise<Response> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    window.clearTimeout(timer);
  }
}

export async function checkPortalConnection(config: PortalConfig): Promise<PortalHealthResult> {
  const start = performance.now();
  let healthUrl = '/api/health';

  if (config.mode !== 'hosted') {
    const check = validatePortalUrl(config.serverUrl);
    if (!check.valid) {
      return { ok: false, latencyMs: 0, message: check.error || 'Invalid URL.' };
    }
    healthUrl =
      config.mode === 'custom_colin'
        ? `${check.normalized}/api/health`
        : `${check.normalized}/v1/models`;
  }

  try {
    const res = await fetchWithTimeout(healthUrl, { method: 'GET' }, HEALTH_TIMEOUT_MS);
    const latencyMs = Math.round(performance.now() - start);
    if (!res.ok) {
      return {
        ok: false,
        latencyMs,
        message: `Server responded with HTTP ${res.status} at ${healthUrl}.`,
      };
    }
    return {
      ok: true,
      latencyMs,
      message: `Connected (${latencyMs} ms) via ${healthUrl}.`,
    };
  } catch (err: unknown) {
    const latencyMs = Math.round(performance.now() - start);
    const isAbort = err instanceof Error && err.name === 'AbortError';
    return {
      ok: false,
      latencyMs,
      message: isAbort
        ? `Timed out waiting for ${healthUrl}.`
        : `Could not reach ${healthUrl}. Check Wi-Fi, IP, CORS, or HTTPS settings.`,
    };
  }
}

function buildSystemInstruction(mode: string): string {
  if (mode === 'cipher') {
    return "You are Colin's Cryptographic Cipher Specialist. Analyze ciphertext, solve substitution/Caesar/Vigenere ciphers, and explain decryption logic clearly.";
  }
  if (mode === 'trading') {
    return 'You are Colin, a quantitative reasoning assistant. Analyze patterns, risk management, and algorithmic strategies clearly.';
  }
  return 'You are Colin, a self-rewriting neural network assistant explaining puzzles, architecture evolution, and pattern recognition clearly.';
}

export async function sendPortalQuery(
  config: PortalConfig,
  prompt: string,
  mode: string
): Promise<string> {
  const cleanPrompt = prompt.trim();
  if (!cleanPrompt) {
    throw new Error('Prompt cannot be empty.');
  }

  if (config.mode === 'hosted') {
    const res = await fetchWithTimeout(
      '/api/colin/ai',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: cleanPrompt, mode }),
      },
      REQUEST_TIMEOUT_MS
    );
    const data = await res.json();
    if (!res.ok || data.error) {
      throw new Error(data.error || `Server error (HTTP ${res.status})`);
    }
    return String(data.output || 'No response generated.');
  }

  const check = validatePortalUrl(config.serverUrl);
  if (!check.valid) {
    throw new Error(check.error || 'Invalid server URL.');
  }

  if (config.mode === 'custom_colin') {
    const res = await fetchWithTimeout(
      `${check.normalized}/api/colin/ai`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: cleanPrompt, mode }),
      },
      REQUEST_TIMEOUT_MS
    );
    const data = await res.json();
    if (!res.ok || data.error) {
      throw new Error(data.error || `Custom server error (HTTP ${res.status})`);
    }
    return String(data.output || 'No response generated.');
  }

  // OpenAI-compatible local/Wi-Fi AI server (e.g., Ollama, LM Studio, llama.cpp)
  const res = await fetchWithTimeout(
    `${check.normalized}/v1/chat/completions`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: config.modelName.trim() || 'llama3.2',
        messages: [
          { role: 'system', content: buildSystemInstruction(mode) },
          { role: 'user', content: cleanPrompt },
        ],
        stream: false,
      }),
    },
    REQUEST_TIMEOUT_MS
  );
  const data = await res.json();
  if (!res.ok || data.error) {
    const msg =
      typeof data.error === 'string'
        ? data.error
        : data.error?.message || `Local AI server error (HTTP ${res.status})`;
    throw new Error(msg);
  }
  const content = data.choices?.[0]?.message?.content;
  return typeof content === 'string' && content.trim() ? content : 'No response generated.';
}

export function generatePortalFetchSnippet(config: PortalConfig): string {
  if (config.mode === 'hosted') {
    return [
      `// Colin Hosted Portal Request (same-origin backend)`,
      `async function askColinPortal(prompt: string, mode = "cipher") {`,
      `  const res = await fetch("/api/colin/ai", {`,
      `    method: "POST",`,
      `    headers: { "Content-Type": "application/json" },`,
      `    body: JSON.stringify({ prompt, mode }),`,
      `  });`,
      `  if (!res.ok) throw new Error(\`HTTP \${res.status}\`);`,
      `  const data = await res.json();`,
      `  return data.output as string;`,
      `}`,
    ].join('\n');
  }

  const check = validatePortalUrl(config.serverUrl);
  const base = check.valid ? check.normalized : 'http://192.168.1.50:8000';

  if (config.mode === 'custom_colin') {
    return [
      `// Colin Custom Wi-Fi / LAN Server Portal`,
      `const COLIN_SERVER_URL = ${JSON.stringify(base)};`,
      ``,
      `async function askColinPortal(prompt: string, mode = "cipher") {`,
      `  const res = await fetch(\`\${COLIN_SERVER_URL}/api/colin/ai\`, {`,
      `    method: "POST",`,
      `    headers: { "Content-Type": "application/json" },`,
      `    body: JSON.stringify({ prompt, mode }),`,
      `  });`,
      `  if (!res.ok) throw new Error(\`HTTP \${res.status}\`);`,
      `  const data = await res.json();`,
      `  return data.output as string;`,
      `}`,
    ].join('\n');
  }

  return [
    `// Local / Wi-Fi OpenAI-Compatible AI Portal (Ollama / LM Studio / llama.cpp)`,
    `const AI_SERVER_URL = ${JSON.stringify(base)};`,
    `const MODEL_NAME = ${JSON.stringify(config.modelName.trim() || 'llama3.2')};`,
    ``,
    `async function askColinPortal(prompt: string) {`,
    `  const res = await fetch(\`\${AI_SERVER_URL}/v1/chat/completions\`, {`,
    `    method: "POST",`,
    `    headers: { "Content-Type": "application/json" },`,
    `    body: JSON.stringify({`,
    `      model: MODEL_NAME,`,
    `      messages: [{ role: "user", content: prompt }],`,
    `    }),`,
    `  });`,
    `  if (!res.ok) throw new Error(\`HTTP \${res.status}\`);`,
    `  const data = await res.json();`,
    `  return data.choices?.[0]?.message?.content ?? "";`,
    `}`,
  ].join('\n');
}

export function generateLocalWifiServerPython(): string {
  return [
    `# colin_wifi_server.py -- Run Colin's AI Portal locally or over Wi-Fi`,
    `# Zero extra packages required (uses Python 3 standard library).`,
    `#`,
    `# Run on your PC / laptop / Raspberry Pi:`,
    `#   python3 colin_wifi_server.py`,
    `#`,
    `# Optional environment variables:`,
    `#   PORT=8000`,
    `#   ALLOWED_ORIGIN=http://localhost:3000`,
    `#   LOCAL_MODEL_URL=http://127.0.0.1:11434/v1/chat/completions`,
    `#   LOCAL_MODEL_NAME=llama3.2`,
    ``,
    `import json`,
    `import os`,
    `import socket`,
    `import urllib.request`,
    `from http.server import BaseHTTPRequestHandler, HTTPServer`,
    ``,
    `PORT = int(os.environ.get("PORT", "8000"))`,
    `ALLOWED_ORIGIN = os.environ.get("ALLOWED_ORIGIN", "").strip()`,
    `LOCAL_MODEL_URL = os.environ.get("LOCAL_MODEL_URL", "").strip()`,
    `LOCAL_MODEL_NAME = os.environ.get("LOCAL_MODEL_NAME", "llama3.2").strip()`,
    `MAX_BODY_BYTES = 65536`,
    ``,
    ``,
    `def get_lan_ip():`,
    `    try:`,
    `        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:`,
    `            s.connect(("8.8.8.8", 80))`,
    `            return s.getsockname()[0]`,
    `    except OSError:`,
    `        return "127.0.0.1"`,
    ``,
    ``,
    `def call_local_model(prompt, mode):`,
    `    if not LOCAL_MODEL_URL:`,
    `        return (`,
    `            f"[Colin Local Server | mode={mode}] Received: {prompt}\\n"`,
    `            "Set LOCAL_MODEL_URL to forward requests to Ollama, LM Studio, or llama.cpp."`,
    `        )`,
    `    payload = json.dumps({`,
    `        "model": LOCAL_MODEL_NAME,`,
    `        "messages": [`,
    `            {"role": "system", "content": f"You are Colin AI Brain (mode: {mode})."},`,
    `            {"role": "user", "content": prompt},`,
    `        ],`,
    `        "stream": False,`,
    `    }).encode("utf-8")`,
    `    req = urllib.request.Request(`,
    `        LOCAL_MODEL_URL,`,
    `        data=payload,`,
    `        headers={"Content-Type": "application/json"},`,
    `        method="POST",`,
    `    )`,
    `    with urllib.request.urlopen(req, timeout=30) as resp:`,
    `        body = json.loads(resp.read().decode("utf-8"))`,
    `    return body.get("choices", [{}])[0].get("message", {}).get("content", "No output.")`,
    ``,
    ``,
    `class ColinPortalHandler(BaseHTTPRequestHandler):`,
    `    def _set_headers(self, status=200):`,
    `        self.send_response(status)`,
    `        self.send_header("Content-Type", "application/json")`,
    `        origin = self.headers.get("Origin", "")`,
    `        if ALLOWED_ORIGIN and origin == ALLOWED_ORIGIN:`,
    `            self.send_header("Access-Control-Allow-Origin", ALLOWED_ORIGIN)`,
    `            self.send_header("Vary", "Origin")`,
    `        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")`,
    `        self.send_header("Access-Control-Allow-Headers", "Content-Type")`,
    `        self.end_headers()`,
    ``,
    `    def do_OPTIONS(self):`,
    `        self._set_headers(204)`,
    ``,
    `    def do_GET(self):`,
    `        if self.path == "/api/health":`,
    `            self._set_headers(200)`,
    `            self.wfile.write(json.dumps({`,
    `                "status": "ok",`,
    `                "service": "colin-wifi-portal",`,
    `                "model_connected": bool(LOCAL_MODEL_URL),`,
    `            }).encode("utf-8"))`,
    `            return`,
    `        self._set_headers(404)`,
    `        self.wfile.write(json.dumps({"error": "Not found"}).encode("utf-8"))`,
    ``,
    `    def do_POST(self):`,
    `        if self.path != "/api/colin/ai":`,
    `            self._set_headers(404)`,
    `            self.wfile.write(json.dumps({"error": "Not found"}).encode("utf-8"))`,
    `            return`,
    `        try:`,
    `            length = int(self.headers.get("Content-Length", "0"))`,
    `        except ValueError:`,
    `            self._set_headers(400)`,
    `            self.wfile.write(json.dumps({"error": "Invalid Content-Length"}).encode("utf-8"))`,
    `            return`,
    `        if length <= 0 or length > MAX_BODY_BYTES:`,
    `            self._set_headers(400)`,
    `            self.wfile.write(json.dumps({"error": "Invalid request size"}).encode("utf-8"))`,
    `            return`,
    `        try:`,
    `            data = json.loads(self.rfile.read(length).decode("utf-8"))`,
    `            prompt = str(data.get("prompt", "")).strip()`,
    `            mode = str(data.get("mode", "general")).strip()`,
    `            if not prompt:`,
    `                self._set_headers(400)`,
    `                self.wfile.write(json.dumps({"error": "Prompt is required"}).encode("utf-8"))`,
    `                return`,
    `            output = call_local_model(prompt, mode)`,
    `            self._set_headers(200)`,
    `            self.wfile.write(json.dumps({"output": output}).encode("utf-8"))`,
    `        except Exception as exc:`,
    `            self._set_headers(500)`,
    `            self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))`,
    ``,
    ``,
    `if __name__ == "__main__":`,
    `    ip = get_lan_ip()`,
    `    print(f"Colin Wi-Fi Portal running:")`,
    `    print(f"  Local : http://127.0.0.1:{PORT}")`,
    `    print(f"  Wi-Fi : http://{ip}:{PORT}")`,
    `    HTTPServer(("0.0.0.0", PORT), ColinPortalHandler).serve_forever()`,
    ``,
  ].join('\n');
}
