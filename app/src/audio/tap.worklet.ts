// AudioWorklet tap: copies every render quantum (L/R) into a SharedArrayBuffer ring and wakes the analysis worker.
// Self-contained on purpose (worklet scope has no module graph from the app).

declare const currentFrame: number;
declare function registerProcessor(name: string, ctor: unknown): void;
declare class AudioWorkletProcessor {
  constructor(options?: unknown);
}

class TapProcessor extends AudioWorkletProcessor {
  private hdr: Int32Array;
  private hdr64: Float64Array;
  private L: Float32Array;
  private R: Float32Array;
  private mask: number;
  private started = false;

  constructor(options: { processorOptions: { sab: SharedArrayBuffer } }) {
    super();
    const sab = options.processorOptions.sab;
    this.hdr = new Int32Array(sab, 0, 8);
    const cap = this.hdr[2];
    this.mask = cap - 1;
    this.hdr64 = new Float64Array(sab, 32, 2);
    this.L = new Float32Array(sab, 64, cap);
    this.R = new Float32Array(sab, 64 + cap * 4, cap);
  }

  process(inputs: Float32Array[][]): boolean {
    const w = Atomics.load(this.hdr, 0);
    if (!this.started) {
      this.hdr64[0] = currentFrame - w;
      this.started = true;
    }
    const inp = inputs[0];
    const l = inp && inp[0];
    const r = inp && (inp[1] || inp[0]);
    const n = l ? l.length : 128;
    const m = this.mask;
    if (l && r) {
      for (let i = 0; i < n; i++) {
        const idx = (w + i) & m;
        this.L[idx] = l[i];
        this.R[idx] = r[i];
      }
    } else {
      for (let i = 0; i < n; i++) {
        const idx = (w + i) & m;
        this.L[idx] = 0;
        this.R[idx] = 0;
      }
    }
    Atomics.store(this.hdr, 0, (w + n) | 0);
    Atomics.notify(this.hdr, 0);
    return true;
  }
}

registerProcessor('cymatics-tap', TapProcessor);
