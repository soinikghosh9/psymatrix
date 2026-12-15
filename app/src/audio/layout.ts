// Shared memory layouts used by the main thread, the tap worklet and the analysis worker.

export const HOP = 512;
export const N_SHORT = 2048;
export const N_LONG = 8192;

// ---- Audio ring (written by the tap worklet) ----
// Int32 header[8]: [0] total frames written (wraps), [1] sampleRate, [2] capacity, [3] generation (bumped on source change)
// Float64 header[2] at byte 32: [0] context frame index of ring sample 0
// Float32 L[cap] at byte 64, R[cap] after it.
export const RING_CAP = 1 << 17; // 2.7 s at 48 kHz, power of two

export function makeAudioRing(sampleRate: number): SharedArrayBuffer {
  const sab = new SharedArrayBuffer(64 + RING_CAP * 4 * 2);
  const h = new Int32Array(sab, 0, 8);
  h[1] = sampleRate;
  h[2] = RING_CAP;
  return sab;
}

export interface AudioRingViews {
  hdr: Int32Array;
  hdr64: Float64Array;
  L: Float32Array;
  R: Float32Array;
  cap: number;
}

export function audioRingViews(sab: SharedArrayBuffer): AudioRingViews {
  const hdr = new Int32Array(sab, 0, 8);
  const cap = hdr[2];
  return {
    hdr,
    hdr64: new Float64Array(sab, 32, 2),
    L: new Float32Array(sab, 64, cap),
    R: new Float32Array(sab, 64 + cap * 4, cap),
    cap,
  };
}

// ---- Feature frame layout ----
export const F = {
  TIME: 0, // context time (s) of the frame centre
  RMS: 1,
  PEAK: 2,
  LUFS: 3, // momentary loudness (BS.1770, 400 ms)
  LEVEL: 4, // auto-gain-normalised loudness, ~0..1.2
  CENTROID: 5, // Hz
  SPREAD: 6, // Hz
  FLATNESS: 7, // 0 (tonal) .. 1 (noise)
  ROLLOFF: 8, // Hz, 85 % energy
  CREST: 9,
  FLUX: 10, // normalised onset strength 0..1
  ONSET: 11, // 1 on a detected onset
  KICK: 12, SNARE: 13, HAT: 14, // per-band onset strength 0..1
  KICK_HIT: 15, SNARE_HIT: 16, HAT_HIT: 17,
  BPM: 18,
  BEAT_PHASE: 19, // 0..1
  BEAT_CONF: 20,
  BEAT_HIT: 21,
  F0: 22, F0_CONF: 23,
  P1_HZ: 24, P1_A: 25, P2_HZ: 26, P2_A: 27, P3_HZ: 28, P3_A: 29,
  KEY: 30, // 0 = C .. 11 = B
  MODE: 31, // 1 major, 0 minor
  KEY_CONF: 32,
  CONSONANCE: 33, // 0..1 for the two strongest pitch classes
  INTERVAL: 34, // semitones from strongest to second pitch class, 0..11
  CORR: 35, WIDTH: 36, BALANCE: 37,
  NOVELTY: 38, NOVELTY_HIT: 39,
  DSP_MS: 40,
  BANDS: 41, // 6 named bands (sub, bass, lowmid, mid, highmid, air), AGC'd 0..1
  LOG32: 47, // 32 log-spaced bands, AGC'd 0..1
  CHROMA: 79, // 12 pitch classes, 0..1 (max-normalised)
  BEAT_ENV: 91, // onset envelope used for tempo/beat tracking (kick/snare weighted)
} as const;
export const FLEN = 96;
export const N_BANDS = 6;
export const N_LOG = 32;

// ---- Feature ring (written by the analysis worker, read by the render thread) ----
// Int32 header[4] = [write count, ...]; then FRAMES * FLEN float32.
export const FRAMES = 128;
export function makeFeatureRing(): SharedArrayBuffer {
  return new SharedArrayBuffer(16 + FRAMES * FLEN * 4);
}
export function featureRingViews(sab: SharedArrayBuffer) {
  return { hdr: new Int32Array(sab, 0, 4), data: new Float32Array(sab, 16, FRAMES * FLEN) };
}
