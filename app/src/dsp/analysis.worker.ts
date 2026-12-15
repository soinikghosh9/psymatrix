// Real-time analysis worker: waits on the audio ring, runs FeatureExtractor once per HOP and publishes
// timestamped feature frames into the feature ring.

import { audioRingViews, featureRingViews, FLEN, FRAMES, HOP, N_LONG, N_SHORT, type AudioRingViews } from '../audio/layout';
import { FeatureExtractor } from './extractor';

let ring: AudioRingViews;
let feat: ReturnType<typeof featureRingViews>;
let ex: FeatureExtractor;
let readPos = 0;
let sampleRate = 48000;
const L = new Float32Array(N_SHORT);
const R = new Float32Array(N_SHORT);
const long = new Float32Array(N_LONG);
let running = false;

function copyWindow(end: number): void {
  const m = ring.cap - 1;
  for (let i = 0; i < N_SHORT; i++) {
    const idx = (end - N_SHORT + i) & m;
    L[i] = ring.L[idx];
    R[i] = ring.R[idx];
  }
  for (let i = 0; i < N_LONG; i++) {
    const idx = (end - N_LONG + i) & m;
    long[i] = (ring.L[idx] + ring.R[idx]) * 0.5;
  }
}

function publish(frame: Float32Array): void {
  const n = Atomics.load(feat.hdr, 0);
  feat.data.set(frame, (n % FRAMES) * FLEN);
  Atomics.store(feat.hdr, 0, n + 1);
}

function pump(): void {
  let w = Atomics.load(ring.hdr, 0);
  let avail = (w - readPos) | 0;
  if (avail > ring.cap / 2) {
    // fell behind (tab was throttled): jump to the newest audio
    readPos = (w - N_LONG) | 0;
    avail = N_LONG;
  }
  while (((w - readPos) | 0) >= HOP) {
    readPos = (readPos + HOP) | 0;
    copyWindow(readPos);
    const t = (ring.hdr64[0] + readPos - N_SHORT / 2) / sampleRate;
    publish(ex.process(L, R, long, t));
    w = Atomics.load(ring.hdr, 0);
  }
}

async function loop(): Promise<void> {
  running = true;
  while (running) {
    pump();
    const w = Atomics.load(ring.hdr, 0);
    const res = Atomics.waitAsync(ring.hdr, 0, w, 100);
    if (res.async) await res.value;
  }
}

self.onmessage = (e: MessageEvent) => {
  const msg = e.data;
  if (msg.type === 'init') {
    ring = audioRingViews(msg.audioSab);
    feat = featureRingViews(msg.featSab);
    sampleRate = msg.sampleRate;
    ex = new FeatureExtractor({ sampleRate });
    readPos = Atomics.load(ring.hdr, 0);
    if (!running) loop();
  } else if (msg.type === 'reset') {
    ex = new FeatureExtractor({ sampleRate });
    readPos = Atomics.load(ring.hdr, 0);
  }
};
