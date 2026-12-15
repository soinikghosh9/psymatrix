// In-browser ML tags: Essentia.js MusiCNN-based mood/danceability classifiers (MTG, trained on MSD).
// Reads the live audio ring, resamples to 16 kHz, computes the 96-band mel input (512/256) and runs one model
// every ~1 s in rotation; tags are smoothed over ~10 s and posted to the main thread.

import * as tf from '@tensorflow/tfjs';
import { EssentiaWASM } from 'essentia.js/dist/essentia-wasm.es.js';
import { EssentiaTFInputExtractor, TensorflowMusiCNN } from 'essentia.js/dist/essentia.js-model.es.js';
import { audioRingViews, type AudioRingViews } from '../audio/layout';

const MODELS = ['mood_happy', 'mood_sad', 'mood_relaxed', 'mood_aggressive', 'mood_party', 'danceability'];
const TARGET_SR = 16000;
const SECONDS = 3.2;

let ring: AudioRingViews;
let sr = 48000;
let extractor: EssentiaTFInputExtractor;
const nets: Record<string, TensorflowMusiCNN> = {};
const tags: Record<string, number> = {};
const post = (m: unknown) => (self as unknown as Worker).postMessage(m);

function grab16k(): Float32Array {
  const n = Math.floor(SECONDS * TARGET_SR);
  const out = new Float32Array(n);
  const w = Atomics.load(ring.hdr, 0);
  const span = Math.ceil(SECONDS * sr) + 8;
  const m = ring.cap - 1;
  const ratio = sr / TARGET_SR;
  // 2-pole average as a cheap anti-alias before linear-interpolation resampling
  for (let i = 0; i < n; i++) {
    const x = w - span + i * ratio;
    const i0 = Math.floor(x);
    const fr = x - i0;
    let a = 0, b = 0;
    for (let k = -1; k <= 1; k++) {
      a += ring.L[(i0 + k) & m] + ring.R[(i0 + k) & m];
      b += ring.L[(i0 + 1 + k) & m] + ring.R[(i0 + 1 + k) & m];
    }
    out[i] = ((1 - fr) * a + fr * b) / 6;
  }
  return out;
}

async function init(): Promise<void> {
  try {
    await tf.setBackend('webgl');
  } catch {
    await tf.setBackend('cpu');
  }
  await tf.ready();
  extractor = new EssentiaTFInputExtractor(EssentiaWASM, 'musicnn', false);
  for (const name of MODELS) {
    const net = new TensorflowMusiCNN(tf, `/models/${name}-musicnn-msd-2/model.json`, false);
    await net.initialize();
    nets[name] = net;
    post({ type: 'status', status: `loaded ${Object.keys(nets).length}/${MODELS.length}` });
  }
  post({ type: 'status', status: `ready (${tf.getBackend()})` });
  loop();
}

async function loop(): Promise<void> {
  let k = 0;
  for (;;) {
    const audio = grab16k();
    let e = 0;
    for (let i = 0; i < audio.length; i++) e += audio[i] * audio[i];
    if (e / audio.length > 1e-6) {
      const t0 = performance.now();
      const feats = extractor.computeFrameWise(audio, 256);
      const name = MODELS[k++ % MODELS.length];
      const pred = (await nets[name].predict(feats, true)) as number[][];
      const p = pred.reduce((s, row) => s + row[0], 0) / pred.length;
      const key = name.replace('mood_', '');
      tags[key] = tags[key] === undefined ? p : tags[key] + 0.35 * (p - tags[key]);
      post({ type: 'tags', tags: { ...tags }, ms: performance.now() - t0 });
    }
    await new Promise((r) => setTimeout(r, 900));
  }
}

self.onmessage = (e: MessageEvent) => {
  if (e.data.type === 'init') {
    ring = audioRingViews(e.data.audioSab);
    sr = e.data.sampleRate;
    init().catch((err) => post({ type: 'status', status: 'error: ' + String(err?.message ?? err) }));
  }
};
