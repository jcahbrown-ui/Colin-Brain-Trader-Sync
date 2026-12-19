/**
 * Dropout-Proof Offline Resilience — IndexedDB Store-and-Forward.
 *
 * Auto-checkpoints every generation shard locally and queues outbound elite genome
 * deltas in an IndexedDB Outbox whenever Wi-Fi/internet/peer drops. Falls back
 * seamlessly to an in-memory store in restricted WebViews or non-browser environments.
 */
import { EliteGenomeDelta } from './swarmCoordinator';

export interface ShardCheckpoint {
  id: string;
  step: number;
  seed: number;
  evaluatedCount: number;
  generationsPerSec: number;
  eliteLineageHash: string;
  eliteScore: number;
  deviceClass: string;
  createdAt: string;
}

export interface OutboxEntry {
  lineageHash: string;
  delta: EliteGenomeDelta;
  queuedAt: number;
  attempts: number;
}

export interface OfflineStoreStats {
  backend: 'indexeddb' | 'memory';
  checkpointCount: number;
  outboxPendingCount: number;
  lastCheckpointAt: string | null;
}

const DB_NAME = 'cnb_offline_db';
const DB_VERSION = 1;
const STORE_CHECKPOINTS = 'checkpoints';
const STORE_OUTBOX = 'outbox';
const MAX_CHECKPOINTS = 40;

const memCheckpoints = new Map<string, ShardCheckpoint>();
const memOutbox = new Map<string, OutboxEntry>();

function openDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_CHECKPOINTS)) {
          db.createObjectStore(STORE_CHECKPOINTS, { keyPath: 'id' });
        }
        if (!db.objectStoreNames.contains(STORE_OUTBOX)) {
          db.createObjectStore(STORE_OUTBOX, { keyPath: 'lineageHash' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
      req.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function saveShardCheckpoint(cp: ShardCheckpoint): Promise<void> {
  const db = await openDb();
  if (!db) {
    memCheckpoints.set(cp.id, cp);
    if (memCheckpoints.size > MAX_CHECKPOINTS) {
      const oldest = memCheckpoints.keys().next().value;
      if (oldest) memCheckpoints.delete(oldest);
    }
    return;
  }
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_CHECKPOINTS, 'readwrite');
      const store = tx.objectStore(STORE_CHECKPOINTS);
      store.put(cp);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        resolve();
      };
    } catch {
      db.close();
      resolve();
    }
  });
}

export async function getLatestCheckpoints(limit = 10): Promise<ShardCheckpoint[]> {
  const db = await openDb();
  if (!db) {
    return Array.from(memCheckpoints.values())
      .sort((a, b) => b.step - a.step)
      .slice(0, limit);
  }
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_CHECKPOINTS, 'readonly');
      const req = tx.objectStore(STORE_CHECKPOINTS).getAll();
      req.onsuccess = () => {
        const list = (req.result as ShardCheckpoint[]) || [];
        list.sort((a, b) => b.step - a.step);
        db.close();
        resolve(list.slice(0, limit));
      };
      req.onerror = () => {
        db.close();
        resolve([]);
      };
    } catch {
      db.close();
      resolve([]);
    }
  });
}

export async function enqueueOutboxDelta(delta: EliteGenomeDelta): Promise<void> {
  const entry: OutboxEntry = {
    lineageHash: delta.lineageHash,
    delta,
    queuedAt: Date.now(),
    attempts: 0,
  };
  const db = await openDb();
  if (!db) {
    memOutbox.set(entry.lineageHash, entry);
    return;
  }
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_OUTBOX, 'readwrite');
      tx.objectStore(STORE_OUTBOX).put(entry);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        resolve();
      };
    } catch {
      db.close();
      resolve();
    }
  });
}

export async function getPendingOutboxDeltas(): Promise<OutboxEntry[]> {
  const db = await openDb();
  if (!db) {
    return Array.from(memOutbox.values()).sort((a, b) => a.queuedAt - b.queuedAt);
  }
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_OUTBOX, 'readonly');
      const req = tx.objectStore(STORE_OUTBOX).getAll();
      req.onsuccess = () => {
        const list = (req.result as OutboxEntry[]) || [];
        list.sort((a, b) => a.queuedAt - b.queuedAt);
        db.close();
        resolve(list);
      };
      req.onerror = () => {
        db.close();
        resolve([]);
      };
    } catch {
      db.close();
      resolve([]);
    }
  });
}

export async function markOutboxFlushed(lineageHashes: string[]): Promise<void> {
  if (lineageHashes.length === 0) return;
  const db = await openDb();
  if (!db) {
    for (const h of lineageHashes) memOutbox.delete(h);
    return;
  }
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_OUTBOX, 'readwrite');
      const store = tx.objectStore(STORE_OUTBOX);
      for (const h of lineageHashes) store.delete(h);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        resolve();
      };
    } catch {
      db.close();
      resolve();
    }
  });
}

export async function getOfflineStoreStats(): Promise<OfflineStoreStats> {
  const db = await openDb();
  if (!db) {
    const cps = Array.from(memCheckpoints.values()).sort((a, b) => b.step - a.step);
    return {
      backend: 'memory',
      checkpointCount: memCheckpoints.size,
      outboxPendingCount: memOutbox.size,
      lastCheckpointAt: cps[0]?.createdAt ?? null,
    };
  }
  return new Promise((resolve) => {
    try {
      const tx = db.transaction([STORE_CHECKPOINTS, STORE_OUTBOX], 'readonly');
      const cpReq = tx.objectStore(STORE_CHECKPOINTS).getAll();
      const obReq = tx.objectStore(STORE_OUTBOX).count();
      let cps: ShardCheckpoint[] = [];
      let obCount = 0;
      cpReq.onsuccess = () => {
        cps = (cpReq.result as ShardCheckpoint[]) || [];
      };
      obReq.onsuccess = () => {
        obCount = Number(obReq.result) || 0;
      };
      tx.oncomplete = () => {
        cps.sort((a, b) => b.step - a.step);
        db.close();
        resolve({
          backend: 'indexeddb',
          checkpointCount: cps.length,
          outboxPendingCount: obCount,
          lastCheckpointAt: cps[0]?.createdAt ?? null,
        });
      };
      tx.onerror = () => {
        db.close();
        resolve({
          backend: 'indexeddb',
          checkpointCount: 0,
          outboxPendingCount: 0,
          lastCheckpointAt: null,
        });
      };
    } catch {
      db.close();
      resolve({
        backend: 'indexeddb',
        checkpointCount: 0,
        outboxPendingCount: 0,
        lastCheckpointAt: null,
      });
    }
  });
}

export async function clearOfflineStore(): Promise<void> {
  memCheckpoints.clear();
  memOutbox.clear();
  const db = await openDb();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction([STORE_CHECKPOINTS, STORE_OUTBOX], 'readwrite');
      tx.objectStore(STORE_CHECKPOINTS).clear();
      tx.objectStore(STORE_OUTBOX).clear();
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        resolve();
      };
    } catch {
      db.close();
      resolve();
    }
  });
}
