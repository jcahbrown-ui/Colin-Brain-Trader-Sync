/**
 * Hybrid Two-Device Partitioned Swarm Coordinator.
 *
 * Modes:
 *   - standalone  : Offline single-device execution (default).
 *   - lan_ws      : Mode A — Server-relayed LAN/Cloud WebSocket swarm (`server.ts` `/ws/swarm`).
 *   - p2p_webrtc  : Mode B — Server-free direct P2P (`RTCPeerConnection` + `RTCDataChannel`)
 *                   paired via compact base64url SDP offer/answer handshake tokens.
 *
 * Enforces:
 *   1. Proportional RAM sharding (neither device loads the other's memory slice).
 *   2. Delta-only quantized elite weight sync (`ttsky_transfer.json`-compatible schema;
 *      hard-rejects raw dataset transfers).
 *   3. Idempotent deduplication by `lineageHash` to prevent duplicate merges/sync loops.
 */
import { ColinBrainRecord } from '../types';
import { computeShardedAllocation, MemoryBudget, ShardedAllocation } from './memoryBudget';

export type SwarmMode = 'standalone' | 'lan_ws' | 'p2p_webrtc';
export type SwarmStatus = 'offline' | 'connecting' | 'waiting_peer' | 'connected' | 'error';

export interface PeerNodeInfo {
  peerId: string;
  label: string;
  deviceClass: MemoryBudget['deviceClass'];
  ramCeilingMb: number;
  cpuCores: number;
  lastSeenTs: number;
}

export interface EliteGenomeDelta {
  type: 'elite_delta';
  lineageHash: string;
  artifactId: string;
  brainIndex: number;
  symbol: string;
  backend: ColinBrainRecord['backend'];
  effectivenessPct: number;
  sharpe1x: number;
  sharpe2x: number;
  maxDrawdown2x: number;
  profitFactor2x: number;
  tradeCount: number;
  stressGatePassed: boolean;
  /** Compact quantized weights (Int8 or Float16) matching ttsky_transfer.json portableModel format */
  weightFormat: 'i8' | 'f16';
  scale: number;
  deltaValues: number[];
  fromPeerId: string;
  ts: number;
}

export interface SwarmSnapshot {
  mode: SwarmMode;
  status: SwarmStatus;
  roomId: string;
  wsUrl: string;
  localPeerId: string;
  peer: PeerNodeInfo | null;
  allocation: ShardedAllocation;
  deltasSent: number;
  deltasReceived: number;
  deltasMerged: number;
  lastError: string | null;
  localToken: string;
}

type SwarmMessage =
  | { type: 'peer_hello'; peer: PeerNodeInfo }
  | { type: 'peer_left'; peerId: string }
  | { type: 'room_peers'; peers: PeerNodeInfo[] }
  | { type: 'ping'; ts: number }
  | { type: 'pong'; ts: number }
  | EliteGenomeDelta;

const MAX_DELTA_BYTES = 16 * 1024; // Hard cap: delta-only sync, never raw datasets/full tensors
const MAX_RECONNECT_ATTEMPTS = 5;

function makePeerId(): string {
  const rand = Math.random().toString(36).slice(2, 8);
  return `node_${rand}`;
}

function encodeToken(obj: unknown): string {
  const json = JSON.stringify(obj);
  const bytes = new TextEncoder().encode(json);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function decodeToken<T>(token: string): T {
  const clean = token.trim().replace(/-/g, '+').replace(/_/g, '/');
  const padded = clean + '='.repeat((4 - (clean.length % 4)) % 4);
  const bin = atob(padded);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return JSON.parse(new TextDecoder().decode(bytes)) as T;
}

export function buildDefaultSwarmWsUrl(roomId: string): string {
  if (typeof window === 'undefined') return `ws://127.0.0.1:3000/ws/swarm?room=${encodeURIComponent(roomId)}`;
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}/ws/swarm?room=${encodeURIComponent(roomId)}`;
}

export function buildEliteDeltaFromBrain(
  brain: ColinBrainRecord,
  fromPeerId: string,
  quantizedInt8Delta: number[] = [],
  scale = 1
): EliteGenomeDelta {
  // Compact 16-element Int8 sample when worker delta isn't supplied
  const deltaValues =
    quantizedInt8Delta.length > 0
      ? quantizedInt8Delta.slice(0, 64)
      : Array.from({ length: 16 }, (_, idx) =>
          Math.max(-127, Math.min(127, Math.round(Math.sin((brain.brainIndex + 1) * (idx + 1)) * 64)))
        );
  return {
    type: 'elite_delta',
    lineageHash: brain.lineageHash,
    artifactId: brain.artifactId,
    brainIndex: brain.brainIndex,
    symbol: brain.symbol,
    backend: brain.backend,
    effectivenessPct: brain.effectivenessPct,
    sharpe1x: brain.sharpe1x,
    sharpe2x: brain.sharpe2x,
    maxDrawdown2x: brain.maxDrawdown2x,
    profitFactor2x: brain.profitFactor2x,
    tradeCount: brain.tradeCount,
    stressGatePassed: brain.stressGatePassed,
    weightFormat: 'i8',
    scale: Number.isFinite(scale) ? scale : 1,
    deltaValues,
    fromPeerId,
    ts: Date.now(),
  };
}

export class SwarmCoordinator {
  private mode: SwarmMode = 'standalone';
  private status: SwarmStatus = 'offline';
  private roomId = 'colin-lan-1';
  private wsUrl = '';
  private localPeer: PeerNodeInfo;
  private remotePeer: PeerNodeInfo | null = null;
  private ws: WebSocket | null = null;
  private pc: RTCPeerConnection | null = null;
  private dc: RTCDataChannel | null = null;
  private reconnectAttempts = 0;
  private reconnectTimer: number | null = null;
  private pendingDeltas: EliteGenomeDelta[] = [];
  private seenLineages = new Set<string>();
  private deltasSent = 0;
  private deltasReceived = 0;
  private deltasMerged = 0;
  private lastError: string | null = null;
  private localToken = '';
  private totalPoolSize = 100;
  private totalBars = 2400;

  private onSnapshot?: (snap: SwarmSnapshot) => void;
  private onRemoteDelta?: (delta: EliteGenomeDelta) => boolean;

  constructor(
    budget: MemoryBudget,
    callbacks?: {
      onSnapshot?: (snap: SwarmSnapshot) => void;
      onRemoteDelta?: (delta: EliteGenomeDelta) => boolean;
    }
  ) {
    this.localPeer = {
      peerId: makePeerId(),
      label: budget.isAndroidWebView ? 'Pixel / Android' : budget.deviceClass === 'mobile' ? 'Mobile Node' : 'Desktop Node',
      deviceClass: budget.deviceClass,
      ramCeilingMb: budget.ramCeilingMb,
      cpuCores: budget.cpuCores,
      lastSeenTs: Date.now(),
    };
    this.wsUrl = buildDefaultSwarmWsUrl(this.roomId);
    this.onSnapshot = callbacks?.onSnapshot;
    this.onRemoteDelta = callbacks?.onRemoteDelta;
  }

  updateLocalBudget(budget: MemoryBudget, totalPoolSize: number, totalBars: number): void {
    this.localPeer = {
      ...this.localPeer,
      deviceClass: budget.deviceClass,
      ramCeilingMb: budget.ramCeilingMb,
      cpuCores: budget.cpuCores,
      lastSeenTs: Date.now(),
    };
    this.totalPoolSize = totalPoolSize;
    this.totalBars = totalBars;
    if (this.status === 'connected') {
      this.sendRaw({ type: 'peer_hello', peer: this.localPeer });
    }
    this.emitSnapshot();
  }

  getSnapshot(): SwarmSnapshot {
    const allocation = computeShardedAllocation(
      this.totalPoolSize,
      this.totalBars,
      this.localPeer.ramCeilingMb,
      this.remotePeer ? this.remotePeer.ramCeilingMb : null
    );
    return {
      mode: this.mode,
      status: this.status,
      roomId: this.roomId,
      wsUrl: this.wsUrl,
      localPeerId: this.localPeer.peerId,
      peer: this.remotePeer,
      allocation,
      deltasSent: this.deltasSent,
      deltasReceived: this.deltasReceived,
      deltasMerged: this.deltasMerged,
      lastError: this.lastError,
      localToken: this.localToken,
    };
  }

  private emitSnapshot(): void {
    this.onSnapshot?.(this.getSnapshot());
  }

  private sendRaw(msg: SwarmMessage): boolean {
    const raw = JSON.stringify(msg);
    if (raw.length > MAX_DELTA_BYTES) {
      this.lastError = `Blocked oversized swarm payload (${raw.length}B > ${MAX_DELTA_BYTES}B limit).`;
      this.emitSnapshot();
      return false;
    }
    if (this.mode === 'lan_ws' && this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(raw);
      return true;
    }
    if (this.mode === 'p2p_webrtc' && this.dc && this.dc.readyState === 'open') {
      this.dc.send(raw);
      return true;
    }
    return false;
  }

  private handleIncoming(rawText: string): void {
    if (rawText.length > MAX_DELTA_BYTES) return;
    let msg: SwarmMessage;
    try {
      msg = JSON.parse(rawText) as SwarmMessage;
    } catch {
      return;
    }
    if (!msg || typeof msg !== 'object') return;

    if (msg.type === 'peer_hello' && msg.peer && msg.peer.peerId !== this.localPeer.peerId) {
      this.remotePeer = { ...msg.peer, lastSeenTs: Date.now() };
      this.status = 'connected';
      this.lastError = null;
      this.emitSnapshot();
      return;
    }

    if (msg.type === 'room_peers' && Array.isArray(msg.peers)) {
      const other = msg.peers.find((p) => p && p.peerId !== this.localPeer.peerId) || null;
      this.remotePeer = other;
      this.status = other ? 'connected' : 'waiting_peer';
      this.emitSnapshot();
      return;
    }

    if (msg.type === 'peer_left') {
      if (this.remotePeer && msg.peerId === this.remotePeer.peerId) {
        this.remotePeer = null;
        this.status = this.mode === 'standalone' ? 'offline' : 'waiting_peer';
        this.emitSnapshot();
      }
      return;
    }

    if (msg.type === 'ping') {
      this.sendRaw({ type: 'pong', ts: msg.ts });
      return;
    }

    if (msg.type === 'elite_delta' && msg.lineageHash) {
      if (msg.fromPeerId === this.localPeer.peerId) return;
      this.deltasReceived += 1;
      // Idempotent deduplication prevents duplicate merges & infinite sync loops
      if (this.seenLineages.has(msg.lineageHash)) {
        this.emitSnapshot();
        return;
      }
      this.seenLineages.add(msg.lineageHash);
      const merged = this.onRemoteDelta ? this.onRemoteDelta(msg) : false;
      if (merged) this.deltasMerged += 1;
      this.emitSnapshot();
    }
  }

  private flushPendingDeltas(): void {
    while (this.pendingDeltas.length > 0) {
      const next = this.pendingDeltas[0];
      if (!this.sendRaw(next)) break;
      this.pendingDeltas.shift();
      this.deltasSent += 1;
    }
  }

  /** Mode A: Connect to server-relayed WebSocket swarm (`server.ts` `/ws/swarm`). */
  connectLanWebSocket(customWsUrl?: string, roomId = 'colin-lan-1'): void {
    this.disconnect(false);
    this.mode = 'lan_ws';
    this.roomId = roomId.trim() || 'colin-lan-1';
    this.wsUrl = customWsUrl?.trim() || buildDefaultSwarmWsUrl(this.roomId);
    this.status = 'connecting';
    this.lastError = null;
    this.emitSnapshot();

    try {
      const urlObj = new URL(this.wsUrl);
      if (urlObj.protocol !== 'ws:' && urlObj.protocol !== 'wss:') {
        throw new Error('Swarm WebSocket URL must start with ws:// or wss://');
      }
      if (!urlObj.searchParams.has('room')) {
        urlObj.searchParams.set('room', this.roomId);
      }
      const ws = new WebSocket(urlObj.toString());
      this.ws = ws;

      ws.onopen = () => {
        this.reconnectAttempts = 0;
        this.status = 'waiting_peer';
        this.sendRaw({ type: 'peer_hello', peer: this.localPeer });
        this.flushPendingDeltas();
        this.emitSnapshot();
      };

      ws.onmessage = (evt) => {
        if (typeof evt.data === 'string') {
          this.handleIncoming(evt.data);
        }
      };

      ws.onerror = () => {
        this.lastError = 'WebSocket swarm connection error.';
        this.status = 'error';
        this.emitSnapshot();
      };

      ws.onclose = () => {
        if (this.mode !== 'lan_ws') return;
        this.remotePeer = null;
        if (this.reconnectAttempts < MAX_RECONNECT_ATTEMPTS) {
          this.reconnectAttempts += 1;
          this.status = 'connecting';
          this.emitSnapshot();
          const delay = Math.min(8000, 800 * Math.pow(2, this.reconnectAttempts - 1));
          this.reconnectTimer = window.setTimeout(() => {
            if (this.mode === 'lan_ws') this.connectLanWebSocket(this.wsUrl, this.roomId);
          }, delay);
        } else {
          this.status = 'error';
          this.lastError = 'Disconnected after max reconnect attempts.';
          this.emitSnapshot();
        }
      };
    } catch (err: unknown) {
      this.status = 'error';
      this.lastError = err instanceof Error ? err.message : 'Unable to open WebSocket.';
      this.emitSnapshot();
    }
  }

  private waitForIceComplete(pc: RTCPeerConnection): Promise<void> {
    if (pc.iceGatheringState === 'complete') return Promise.resolve();
    return new Promise((resolve) => {
      const timeout = window.setTimeout(resolve, 4500);
      const onState = () => {
        if (pc.iceGatheringState === 'complete') {
          window.clearTimeout(timeout);
          pc.removeEventListener('icegatheringstatechange', onState);
          resolve();
        }
      };
      pc.addEventListener('icegatheringstatechange', onState);
    });
  }

  private bindDataChannel(channel: RTCDataChannel): void {
    this.dc = channel;
    channel.onopen = () => {
      this.status = 'connected';
      this.lastError = null;
      this.sendRaw({ type: 'peer_hello', peer: this.localPeer });
      this.flushPendingDeltas();
      this.emitSnapshot();
    };
    channel.onmessage = (evt) => {
      if (typeof evt.data === 'string') {
        this.handleIncoming(evt.data);
      }
    };
    channel.onclose = () => {
      if (this.mode === 'p2p_webrtc') {
        this.remotePeer = null;
        this.status = 'waiting_peer';
        this.emitSnapshot();
      }
    };
  }

  /** Mode B (Host): Create compact server-free WebRTC SDP offer token for QR/copy-paste pairing. */
  async createP2POfferToken(): Promise<string> {
    this.disconnect(false);
    if (typeof RTCPeerConnection === 'undefined') {
      this.status = 'error';
      this.lastError = 'WebRTC RTCPeerConnection is not available in this browser.';
      this.emitSnapshot();
      throw new Error(this.lastError);
    }
    this.mode = 'p2p_webrtc';
    this.status = 'waiting_peer';
    this.lastError = null;
    this.localToken = '';
    this.emitSnapshot();

    // Host-only local candidates work over LAN Wi-Fi with zero server; STUN helps across NAT
    const pc = new RTCPeerConnection({ iceServers: [] });
    this.pc = pc;
    this.bindDataChannel(pc.createDataChannel('colin-swarm-deltas', { ordered: true }));

    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    await this.waitForIceComplete(pc);

    const token = encodeToken({ v: 1, kind: 'offer', sdp: pc.localDescription, peer: this.localPeer });
    this.localToken = token;
    this.emitSnapshot();
    return token;
  }

  /** Mode B (Joiner): Accept peer's offer token and produce a compact answer token. */
  async acceptP2POfferToken(offerToken: string): Promise<string> {
    this.disconnect(false);
    if (typeof RTCPeerConnection === 'undefined') {
      throw new Error('WebRTC RTCPeerConnection is not available in this browser.');
    }
    const decoded = decodeToken<{ v: number; kind: string; sdp: RTCSessionDescriptionInit; peer?: PeerNodeInfo }>(
      offerToken
    );
    if (!decoded || decoded.kind !== 'offer' || !decoded.sdp) {
      throw new Error('Invalid WebRTC offer token.');
    }
    this.mode = 'p2p_webrtc';
    this.status = 'connecting';
    this.lastError = null;
    if (decoded.peer) this.remotePeer = decoded.peer;

    const pc = new RTCPeerConnection({ iceServers: [] });
    this.pc = pc;
    pc.ondatachannel = (evt) => this.bindDataChannel(evt.channel);

    await pc.setRemoteDescription(decoded.sdp);
    const answer = await pc.createAnswer();
    await pc.setLocalDescription(answer);
    await this.waitForIceComplete(pc);

    const token = encodeToken({ v: 1, kind: 'answer', sdp: pc.localDescription, peer: this.localPeer });
    this.localToken = token;
    this.emitSnapshot();
    return token;
  }

  /** Mode B (Host): Finalize direct P2P channel with peer's answer token. */
  async completeP2PAnswerToken(answerToken: string): Promise<void> {
    if (!this.pc) {
      throw new Error('Create an offer token first before applying an answer.');
    }
    const decoded = decodeToken<{ v: number; kind: string; sdp: RTCSessionDescriptionInit; peer?: PeerNodeInfo }>(
      answerToken
    );
    if (!decoded || decoded.kind !== 'answer' || !decoded.sdp) {
      throw new Error('Invalid WebRTC answer token.');
    }
    if (decoded.peer) this.remotePeer = decoded.peer;
    await this.pc.setRemoteDescription(decoded.sdp);
    this.status = 'connecting';
    this.emitSnapshot();
  }

  /** Broadcast an elite quantized genome delta (never raw datasets/full tensors). */
  broadcastEliteDelta(delta: EliteGenomeDelta): boolean {
    if (this.seenLineages.has(delta.lineageHash)) return false;
    this.seenLineages.add(delta.lineageHash);
    if (this.mode === 'standalone') return false;
    if (this.sendRaw(delta)) {
      this.deltasSent += 1;
      this.emitSnapshot();
      return true;
    }
    if (this.pendingDeltas.length < 32) {
      this.pendingDeltas.push(delta);
    }
    return false;
  }

  disconnect(resetMode = true): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      this.ws.onclose = null;
      this.ws.close();
      this.ws = null;
    }
    if (this.dc) {
      this.dc.close();
      this.dc = null;
    }
    if (this.pc) {
      this.pc.close();
      this.pc = null;
    }
    this.remotePeer = null;
    this.localToken = '';
    if (resetMode) {
      this.mode = 'standalone';
      this.status = 'offline';
      this.lastError = null;
      this.emitSnapshot();
    }
  }
}
