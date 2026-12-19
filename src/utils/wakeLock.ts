/**
 * Android Screen Wake-Lock, Background ForegroundService Hook & Battery Safety Guard.
 *
 * Keeps Pixel / Android WebView CPU threads alive during multi-generation runs
 * via navigator.wakeLock (with automatic visibilitychange re-acquisition) and
 * optionally invokes Capacitor's ForegroundService plugin when packaged as an APK.
 * Automatically pauses generation if device battery falls below 15% (discharging).
 */

export interface WakeLockSnapshot {
  supported: boolean;
  enabled: boolean;
  active: boolean;
  nativeForegroundActive: boolean;
  batteryPct: number | null;
  batteryCharging: boolean | null;
  safetyPaused: boolean;
  reason: string | null;
}

interface BatteryManagerLike extends EventTarget {
  level: number;
  charging: boolean;
}

interface NavigatorWithExtras {
  wakeLock?: {
    request(type: 'screen'): Promise<{
      released: boolean;
      release(): Promise<void>;
      addEventListener(type: 'release', listener: () => void): void;
    }>;
  };
  getBattery?: () => Promise<BatteryManagerLike>;
}

interface CapacitorForegroundPlugin {
  startForegroundService?: (opts: {
    id: number;
    title: string;
    body: string;
    smallIcon?: string;
  }) => Promise<void>;
  stopForegroundService?: () => Promise<void>;
}

const BATTERY_SAFETY_FLOOR_PCT = 15;

export class WakeLockController {
  private enabled = false;
  private sentinel: {
    released: boolean;
    release(): Promise<void>;
    addEventListener(type: 'release', listener: () => void): void;
  } | null = null;
  private nativeForegroundActive = false;
  private batteryPct: number | null = null;
  private batteryCharging: boolean | null = null;
  private safetyPaused = false;
  private reason: string | null = null;
  private batteryRef: BatteryManagerLike | null = null;
  private onChange?: (snap: WakeLockSnapshot) => void;

  private handleVisibility = () => {
    if (document.visibilityState === 'visible' && this.enabled && !this.safetyPaused) {
      void this.acquireScreenLock();
    }
  };

  private handleBatteryUpdate = () => {
    if (!this.batteryRef) return;
    this.batteryPct = Math.round(this.batteryRef.level * 100);
    this.batteryCharging = this.batteryRef.charging;
    if (this.batteryPct < BATTERY_SAFETY_FLOOR_PCT && !this.batteryCharging) {
      this.safetyPaused = true;
      this.reason = `Battery safety pause (${this.batteryPct}% < ${BATTERY_SAFETY_FLOOR_PCT}%). Connect charger to resume.`;
      if (this.sentinel && !this.sentinel.released) {
        void this.sentinel.release().catch(() => {});
      }
      void this.stopNativeForegroundService();
    } else if (this.safetyPaused && (this.batteryCharging || this.batteryPct >= BATTERY_SAFETY_FLOOR_PCT)) {
      this.safetyPaused = false;
      this.reason = null;
      if (this.enabled) {
        void this.acquireScreenLock();
        void this.startNativeForegroundService();
      }
    }
    this.emit();
  };

  constructor(onChange?: (snap: WakeLockSnapshot) => void) {
    this.onChange = onChange;
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.handleVisibility);
    }
    void this.attachBatteryMonitor();
  }

  private getNativePlugin(): CapacitorForegroundPlugin | null {
    if (typeof window === 'undefined') return null;
    const cap = (
      window as unknown as {
        Capacitor?: {
          isNativePlatform?: () => boolean;
          Plugins?: { ForegroundService?: CapacitorForegroundPlugin };
        };
      }
    ).Capacitor;
    if (cap?.isNativePlatform?.() && cap.Plugins?.ForegroundService) {
      return cap.Plugins.ForegroundService;
    }
    return null;
  }

  private async attachBatteryMonitor(): Promise<void> {
    if (typeof navigator === 'undefined') return;
    const nav = navigator as NavigatorWithExtras;
    if (typeof nav.getBattery !== 'function') return;
    try {
      const mgr = await nav.getBattery();
      this.batteryRef = mgr;
      mgr.addEventListener('levelchange', this.handleBatteryUpdate);
      mgr.addEventListener('chargingchange', this.handleBatteryUpdate);
      this.handleBatteryUpdate();
    } catch {
      // Battery Status API may be unavailable on desktop Safari/iOS
    }
  }

  private async acquireScreenLock(): Promise<void> {
    if (typeof navigator === 'undefined') return;
    const nav = navigator as NavigatorWithExtras;
    if (!nav.wakeLock) {
      this.reason = 'Screen Wake Lock API unavailable in this browser.';
      this.emit();
      return;
    }
    if (this.sentinel && !this.sentinel.released) return;
    try {
      const s = await nav.wakeLock.request('screen');
      this.sentinel = s;
      this.reason = null;
      s.addEventListener('release', () => {
        if (this.sentinel === s) {
          this.sentinel = null;
          this.emit();
        }
      });
    } catch (err: unknown) {
      this.reason = err instanceof Error ? err.message : 'Wake-lock request declined.';
    }
    this.emit();
  }

  private async startNativeForegroundService(): Promise<void> {
    const plugin = this.getNativePlugin();
    if (!plugin?.startForegroundService) return;
    try {
      await plugin.startForegroundService({
        id: 4201,
        title: 'Colin Swarm Active',
        body: 'Running off-thread generation shard within device RAM ceiling',
      });
      this.nativeForegroundActive = true;
    } catch {
      this.nativeForegroundActive = false;
    }
    this.emit();
  }

  private async stopNativeForegroundService(): Promise<void> {
    const plugin = this.getNativePlugin();
    if (!plugin?.stopForegroundService || !this.nativeForegroundActive) {
      this.nativeForegroundActive = false;
      return;
    }
    try {
      await plugin.stopForegroundService();
    } finally {
      this.nativeForegroundActive = false;
    }
  }

  async setEnabled(next: boolean): Promise<WakeLockSnapshot> {
    this.enabled = next;
    if (next && !this.safetyPaused) {
      await this.acquireScreenLock();
      await this.startNativeForegroundService();
    } else if (!next) {
      if (this.sentinel && !this.sentinel.released) {
        await this.sentinel.release().catch(() => {});
      }
      this.sentinel = null;
      await this.stopNativeForegroundService();
      if (!this.safetyPaused) this.reason = null;
    }
    this.emit();
    return this.getSnapshot();
  }

  getSnapshot(): WakeLockSnapshot {
    const supported =
      typeof navigator !== 'undefined' && typeof (navigator as NavigatorWithExtras).wakeLock !== 'undefined';
    return {
      supported,
      enabled: this.enabled,
      active: Boolean(this.sentinel && !this.sentinel.released),
      nativeForegroundActive: this.nativeForegroundActive,
      batteryPct: this.batteryPct,
      batteryCharging: this.batteryCharging,
      safetyPaused: this.safetyPaused,
      reason: this.reason,
    };
  }

  private emit(): void {
    this.onChange?.(this.getSnapshot());
  }

  destroy(): void {
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.handleVisibility);
    }
    if (this.batteryRef) {
      this.batteryRef.removeEventListener('levelchange', this.handleBatteryUpdate);
      this.batteryRef.removeEventListener('chargingchange', this.handleBatteryUpdate);
    }
    if (this.sentinel && !this.sentinel.released) {
      void this.sentinel.release().catch(() => {});
    }
    void this.stopNativeForegroundService();
  }
}
