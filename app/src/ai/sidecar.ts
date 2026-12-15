// Offline TrackMap sources: the in-browser offline worker, and the optional Python sidecar (librosa + earshot).

import type { TrackMap } from './trackmap';

export function requestTrackMap(L: Float32Array, R: Float32Array, sampleRate: number, onProgress: (p: number) => void): Promise<TrackMap> {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL('../dsp/offline.worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'progress') onProgress(m.p);
      else if (m.type === 'done') { w.terminate(); resolve(m.map); }
      else if (m.type === 'error') { w.terminate(); reject(new Error(m.message)); }
    };
    w.onerror = (e) => { w.terminate(); reject(e); };
    w.postMessage({ L, R, sampleRate }, [L.buffer, R.buffer]);
  });
}

const BASE = 'http://127.0.0.1:8765';

export class SidecarClient {
  online = false;
  earshot = '';

  async ping(): Promise<void> {
    try {
      const r = await fetch(`${BASE}/health`, { signal: AbortSignal.timeout(800) });
      this.online = r.ok;
      if (r.ok) this.earshot = `earshot: ${(await r.json()).earshot}`;
    } catch {
      this.online = false;
    }
  }

  /** Uploads the file; the sidecar answers with a librosa TrackMap and keeps earshot running in the background. */
  async analyse(file: File): Promise<TrackMap | null> {
    await this.ping();
    if (!this.online) return null;
    try {
      const r = await fetch(`${BASE}/analyse?name=${encodeURIComponent(file.name)}`, { method: 'POST', body: file });
      if (!r.ok) return null;
      return (await r.json()) as TrackMap;
    } catch {
      return null;
    }
  }

  /** polls the earshot background job (it takes ~1.5 min per minute of audio) and hands back its events */
  pollEvents(map: TrackMap & { hash?: string; earshot?: string }, onEvents: (e: { t: number; tag: string; level?: number }[]) => void): void {
    if (!map.hash || map.earshot !== 'available') return;
    const tick = async () => {
      try {
        const r = await fetch(`${BASE}/events?hash=${map.hash}`);
        const j = await r.json();
        if (j.pending) { setTimeout(tick, 10000); return; }
        if (j.error) { this.earshot = 'earshot: failed'; return; }
        const raw = (j.events ?? j.timeline?.events ?? []) as Record<string, unknown>[];
        onEvents(raw.map((e) => ({ t: Number(e.t ?? e.time ?? e.start ?? 0), tag: String(e.tag ?? e.label ?? ''), level: Number(e.level ?? e.db ?? 0) })));
        this.earshot = `earshot: ${raw.length} events`;
      } catch {
        setTimeout(tick, 15000);
      }
    };
    setTimeout(tick, 5000);
  }
}
