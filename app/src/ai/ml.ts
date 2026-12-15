// Main-thread handle for the ML tagging worker.

import type { AudioEngine } from '../audio/engine';

export class MlTagger {
  tags: Record<string, number> | null = null;
  status = 'off';
  private worker: Worker | null = null;

  attach(engine: AudioEngine): void {
    if (this.worker) return;
    this.status = 'loading';
    this.worker = new Worker(new URL('./ml.worker.ts', import.meta.url), { type: 'module' });
    this.worker.onmessage = (e) => {
      if (e.data.type === 'status') this.status = e.data.status;
      else if (e.data.type === 'tags') this.tags = e.data.tags;
    };
    this.worker.onerror = (e) => (this.status = 'error: ' + e.message);
    this.worker.postMessage({ type: 'init', audioSab: engine.audioSab, sampleRate: engine.ctx.sampleRate });
  }

  summary(): string {
    if (!this.tags) return this.status;
    return Object.entries(this.tags)
      .map(([k, v]) => `${k} ${v.toFixed(2)}`)
      .join(' · ');
  }
}
