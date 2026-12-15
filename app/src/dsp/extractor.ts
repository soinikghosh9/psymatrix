// FeatureExtractor: one hop in, one feature frame out. Used by the real-time worker and the offline worker,
// so live and pre-analysed features are computed identically.

import { FFT, hann } from './fft';
import { F, FLEN, HOP, N_LONG, N_SHORT, N_BANDS, N_LOG } from '../audio/layout';

const KK_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const KK_MINOR = [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
// Perceived consonance of the interval (semitones 0..11) between the two strongest pitch classes.
const INTERVAL_CONSONANCE = [1.0, 0.1, 0.35, 0.7, 0.75, 0.85, 0.15, 0.9, 0.7, 0.75, 0.35, 0.2];
const BAND_EDGES = [20, 60, 250, 500, 2000, 4000, 16000];

const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);
const db = (p: number) => 10 * Math.log10(p + 1e-12);

// z-scored, unit-norm KK profiles (major, minor)
const PROFILES = [KK_MAJOR, KK_MINOR].map((prof) => {
  const m = prof.reduce((a, b) => a + b) / 12;
  const z = prof.map((v) => v - m);
  const n = Math.hypot(...z);
  return Float32Array.from(z.map((v) => v / n));
});

/** Krumhansl-Kessler key of a 12-bin chroma (Pearson correlation over 24 keys). mode 1 = major, 0 = minor. */
export function keyOfChroma(c: ArrayLike<number>): { key: number; mode: number; conf: number } {
  let m = 0;
  for (let i = 0; i < 12; i++) m += c[i];
  m /= 12;
  let nrm = 0;
  for (let i = 0; i < 12; i++) nrm += (c[i] - m) ** 2;
  nrm = Math.sqrt(nrm) + 1e-9;
  let best = -2, second = -2, bk = 0, bm = 1;
  for (let mode = 0; mode < 2; mode++) {
    const prof = PROFILES[mode];
    for (let k = 0; k < 12; k++) {
      let r = 0;
      for (let i = 0; i < 12; i++) r += ((c[i] - m) / nrm) * prof[(i - k + 12) % 12];
      if (r > best) { second = best; best = r; bk = k; bm = mode === 0 ? 1 : 0; }
      else if (r > second) second = r;
    }
  }
  return { key: bk, mode: bm, conf: clamp01((best - second) * 5) * clamp01(best) };
}

// Transposed direct-form II biquad.
class Biquad {
  z1 = 0;
  z2 = 0;
  constructor(public b0: number, public b1: number, public b2: number, public a1: number, public a2: number) {}
  process(x: number): number {
    const y = this.b0 * x + this.z1;
    this.z1 = this.b1 * x - this.a1 * y + this.z2;
    this.z2 = this.b2 * x - this.a2 * y;
    return y;
  }
}

// ITU-R BS.1770 K-weighting for an arbitrary sample rate (coefficients as derived in pyloudnorm).
function kWeighting(fs: number): [Biquad, Biquad] {
  let G = 3.999843853973347, f0 = 1681.974450955533, Q = 0.7071752369554196;
  let K = Math.tan((Math.PI * f0) / fs);
  const Vh = Math.pow(10, G / 20);
  const Vb = Math.pow(Vh, 0.4996667741545416);
  let a0 = 1 + K / Q + K * K;
  const shelf = new Biquad(
    (Vh + (Vb * K) / Q + K * K) / a0, (2 * (K * K - Vh)) / a0, (Vh - (Vb * K) / Q + K * K) / a0,
    (2 * (K * K - 1)) / a0, (1 - K / Q + K * K) / a0,
  );
  f0 = 38.13547087602444; Q = 0.5003270373238773;
  K = Math.tan((Math.PI * f0) / fs);
  a0 = 1 + K / Q + K * K;
  const hp = new Biquad(1, -2, 1, (2 * (K * K - 1)) / a0, (1 - K / Q + K * K) / a0);
  return [shelf, hp];
}

// Automatic gain: tracks a slowly falling peak in dB and maps the last `range` dB below it to 0..1.
class Agc {
  ref = -60;
  constructor(private range = 36, private fallDbPerS = 1.5, private floorDb = -60) {}
  norm(v: number, dt: number): number {
    if (v > this.ref) this.ref = v;
    else this.ref = Math.max(this.floorDb, this.ref - this.fallDbPerS * dt);
    return clamp01((v - (this.ref - this.range)) / this.range);
  }
}

// Causal peak picker on an onset-strength stream (detects the peak one hop late).
class OnsetDetector {
  private v0 = 0;
  private v1 = 0;
  private mean = 0;
  private max = 1e-6;
  private last = -1;
  constructor(private minGap: number, private ratio = 1.5) {}
  push(v: number, t: number, dt: number): { s: number; hit: boolean } {
    this.max = Math.max(v, this.max * Math.exp(-dt / 4));
    const v2 = v;
    const isPeak =
      this.v1 > this.v0 && this.v1 >= v2 &&
      this.v1 > this.mean * this.ratio + 0.06 * this.max &&
      t - this.last > this.minGap;
    if (isPeak) this.last = t;
    this.mean += (dt / 0.4) * (v - this.mean);
    this.v0 = this.v1;
    this.v1 = v2;
    return { s: clamp01(v / (this.max + 1e-9)), hit: isPeak };
  }
}

export interface ExtractorOptions {
  sampleRate: number;
  light?: boolean; // skip YIN (offline analysis does not need f0)
}

export class FeatureExtractor {
  readonly sr: number;
  readonly fr: number; // feature frames per second
  readonly dt: number;
  readonly out = new Float32Array(FLEN);
  private light: boolean;
  private hopCount = 0;

  // short FFT
  private fftS = new FFT(N_SHORT);
  private winS = hann(N_SHORT);
  private reS = new Float32Array(N_SHORT);
  private imS = new Float32Array(N_SHORT);
  private powS = new Float32Array(N_SHORT / 2 + 1);
  private binHzS: number;
  // long FFT
  private fftL = new FFT(N_LONG);
  private winL = hann(N_LONG);
  private reL = new Float32Array(N_LONG);
  private imL = new Float32Array(N_LONG);
  private magL = new Float32Array(N_LONG / 2 + 1);
  private binHzL: number;
  private pcOfBin: Int8Array;

  // band maps
  private bandLo: Int32Array;
  private bandHi: Int32Array;
  private logLo: Int32Array;
  private logHi: Int32Array;
  private bandAgc = Array.from({ length: N_BANDS }, () => new Agc(36, 1.5, -70));
  private logAgc = Array.from({ length: N_LOG }, () => new Agc(36, 1.5, -80));
  private levelAgc = new Agc(30, 0.6, -55);
  private peakAgc = new Agc(40, 1.5, -70);

  // loudness
  private kL: [Biquad, Biquad];
  private kR: [Biquad, Biquad];
  private msHist: Float32Array;
  private msIdx = 0;

  // onsets (SuperFlux-style)
  private kMax: number;
  private logHist: Float32Array[];
  private histIdx = 0;
  private kLowHi: number;
  private kMidLo: number;
  private kMidHi: number;
  private kHighLo: number;
  private odFull = new OnsetDetector(0.06);
  private odLow = new OnsetDetector(0.12, 1.6);
  private odMid = new OnsetDetector(0.1, 1.6);
  private odHigh = new OnsetDetector(0.05, 1.5);

  // tempo
  private oenv: Float32Array;
  private penv: Float32Array;
  private oIdx = 0;
  private oMean = 0;
  private fMean = 0;
  private bpm = 120;
  private bpmCand = 120;
  private bpmCandCount = 0;
  private beatConf = 0;
  private phase = 0;
  private phaseTarget = -1;

  // pitch & harmony
  private f0 = 0;
  private f0Conf = 0;
  private yinBuf = new Float32Array(1024);
  private peaks = new Float32Array(6);
  private chroma = new Float32Array(12);
  private chromaShort = new Float32Array(12);
  private chromaLong = new Float32Array(12);
  private key = 0;
  private mode = 1;
  private keyConf = 0;
  private consonance = 1;
  private interval = 0;

  // novelty
  private novShort = new Float32Array(N_LOG + 12);
  private novLong = new Float32Array(N_LOG + 12);
  private novMean = 0;
  private novVar = 0.0004;
  private novLast = -10;
  private log32Out = new Float32Array(N_LOG);

  constructor(opts: ExtractorOptions) {
    this.sr = opts.sampleRate;
    this.light = !!opts.light;
    this.fr = this.sr / HOP;
    this.dt = HOP / this.sr;
    this.binHzS = this.sr / N_SHORT;
    this.binHzL = this.sr / N_LONG;

    const binOf = (f: number) => Math.round(f / this.binHzS);
    this.bandLo = new Int32Array(N_BANDS);
    this.bandHi = new Int32Array(N_BANDS);
    for (let b = 0; b < N_BANDS; b++) {
      this.bandLo[b] = Math.max(1, binOf(BAND_EDGES[b]));
      this.bandHi[b] = Math.max(this.bandLo[b], binOf(BAND_EDGES[b + 1]) - 1);
    }
    this.logLo = new Int32Array(N_LOG);
    this.logHi = new Int32Array(N_LOG);
    const ratio = Math.pow(16000 / 30, 1 / N_LOG);
    for (let b = 0; b < N_LOG; b++) {
      const lo = 30 * Math.pow(ratio, b);
      const hi = lo * ratio;
      this.logLo[b] = Math.max(1, Math.floor(lo / this.binHzS));
      this.logHi[b] = Math.max(this.logLo[b], Math.ceil(hi / this.binHzS) - 1);
    }

    this.kL = kWeighting(this.sr);
    this.kR = kWeighting(this.sr);
    this.msHist = new Float32Array(Math.round((0.4 * this.sr) / HOP));

    this.kMax = Math.min(N_SHORT / 2, Math.round(16000 / this.binHzS));
    this.logHist = [0, 1, 2].map(() => new Float32Array(this.kMax + 1));
    this.kLowHi = Math.round(150 / this.binHzS);
    this.kMidLo = Math.round(200 / this.binHzS);
    this.kMidHi = Math.round(4000 / this.binHzS);
    this.kHighLo = Math.round(6000 / this.binHzS);

    this.oenv = new Float32Array(512);
    this.penv = new Float32Array(512);

    this.pcOfBin = new Int8Array(N_LONG / 2 + 1).fill(-1);
    for (let k = 1; k <= N_LONG / 2; k++) {
      const f = k * this.binHzL;
      if (f < 55 || f > 5000) continue;
      const midi = 69 + 12 * Math.log2(f / 440);
      this.pcOfBin[k] = ((Math.round(midi) % 12) + 12) % 12;
    }
  }

  /**
   * @param L,R   latest N_SHORT samples per channel (oldest first)
   * @param long  latest N_LONG mono samples (oldest first)
   * @param hopL,hopR  the HOP newest samples (for sample-wise loudness filtering)
   * @param t     context time of the frame centre (s)
   */
  process(L: Float32Array, R: Float32Array, long: Float32Array, t: number): Float32Array {
    const t0 = performance.now();
    const o = this.out;
    const dt = this.dt;
    this.hopCount++;
    o.fill(0);
    o[F.TIME] = t;

    // ---- time domain: RMS, peak, stereo, loudness ----
    let ssL = 0, ssR = 0, sLR = 0, pk = 0, msK = 0;
    const start = N_SHORT - HOP;
    for (let i = 0; i < N_SHORT; i++) {
      const l = L[i], r = R[i];
      ssL += l * l; ssR += r * r; sLR += l * r;
    }
    for (let i = start; i < N_SHORT; i++) {
      const l = L[i], r = R[i];
      const a = Math.abs(l + r) * 0.5;
      if (a > pk) pk = a;
      const kl = this.kL[1].process(this.kL[0].process(l));
      const kr = this.kR[1].process(this.kR[0].process(r));
      msK += kl * kl + kr * kr;
    }
    const rms = Math.sqrt((ssL + ssR) / (2 * N_SHORT));
    this.msHist[this.msIdx++ % this.msHist.length] = msK / HOP;
    let ms = 0;
    for (let i = 0; i < this.msHist.length; i++) ms += this.msHist[i];
    ms /= this.msHist.length;
    const lufs = Math.max(-90, -0.691 + 10 * Math.log10(ms + 1e-12));
    o[F.RMS] = rms;
    o[F.PEAK] = pk;
    o[F.LUFS] = lufs;
    o[F.LEVEL] = lufs < -70 ? 0 : this.levelAgc.norm(lufs, dt);
    const corr = sLR / Math.sqrt(ssL * ssR + 1e-12);
    o[F.CORR] = ssL + ssR > 1e-9 ? corr : 1;
    o[F.WIDTH] = clamp01((1 - o[F.CORR]) * 0.5);
    o[F.BALANCE] = (ssR - ssL) / (ssR + ssL + 1e-12);

    // ---- short FFT (mono) ----
    const reS = this.reS, imS = this.imS, winS = this.winS;
    for (let i = 0; i < N_SHORT; i++) {
      reS[i] = (L[i] + R[i]) * 0.5 * winS[i];
      imS[i] = 0;
    }
    this.fftS.forward(reS, imS);
    const norm = 4 / N_SHORT; // 2/sum(hann) for a one-sided amplitude spectrum
    const powS = this.powS;
    const half = N_SHORT / 2;
    let pSum = 0, pMax = 0, fpSum = 0, logSum = 0, nFlat = 0;
    const kLo = Math.round(30 / this.binHzS);
    for (let k = 0; k <= half; k++) {
      const m = Math.hypot(reS[k], imS[k]) * norm;
      const p = m * m;
      powS[k] = p;
      if (k >= kLo && k <= this.kMax) {
        pSum += p;
        fpSum += p * k * this.binHzS;
        if (p > pMax) pMax = p;
        logSum += Math.log(p + 1e-14);
        nFlat++;
      }
    }
    const centroid = pSum > 0 ? fpSum / pSum : 0;
    let spreadAcc = 0, roll = 0, rollF = 0;
    for (let k = kLo; k <= this.kMax; k++) {
      const f = k * this.binHzS;
      spreadAcc += powS[k] * (f - centroid) * (f - centroid);
      roll += powS[k];
      if (rollF === 0 && roll >= 0.85 * pSum) rollF = f;
    }
    const meanP = pSum / Math.max(1, nFlat);
    o[F.CENTROID] = centroid;
    o[F.SPREAD] = pSum > 0 ? Math.sqrt(spreadAcc / pSum) : 0;
    o[F.FLATNESS] = meanP > 1e-12 ? clamp01(Math.exp(logSum / nFlat) / meanP) : 1;
    o[F.ROLLOFF] = rollF;
    o[F.CREST] = meanP > 0 ? pMax / meanP : 0;

    for (let b = 0; b < N_BANDS; b++) {
      let e = 0;
      for (let k = this.bandLo[b]; k <= this.bandHi[b]; k++) e += powS[k];
      o[F.BANDS + b] = this.bandAgc[b].norm(db(e), dt);
    }
    for (let b = 0; b < N_LOG; b++) {
      let e = 0;
      for (let k = this.logLo[b]; k <= this.logHi[b]; k++) e += powS[k];
      const v = this.logAgc[b].norm(db(e), dt);
      o[F.LOG32 + b] = v;
      this.log32Out[b] = v;
    }

    // ---- onsets: log-compressed spectrum, max-filter over frequency on the lag-2 frame ----
    const cur = this.logHist[this.histIdx % 3];
    const prev2 = this.logHist[(this.histIdx + 1) % 3]; // written two hops ago
    for (let k = 0; k <= this.kMax; k++) cur[k] = Math.log10(1 + 1000 * Math.sqrt(powS[k]));
    let fx = 0, fxL = 0, fxM = 0, fxH = 0;
    if (this.hopCount > 2) {
      for (let k = 1; k < this.kMax; k++) {
        const ref = Math.max(prev2[k - 1], prev2[k], prev2[k + 1]);
        const d = cur[k] - ref;
        if (d > 0) {
          fx += d;
          if (k <= this.kLowHi) fxL += d;
          else if (k >= this.kMidLo && k <= this.kMidHi) fxM += d;
          else if (k >= this.kHighLo) fxH += d;
        }
      }
    }
    this.histIdx++;
    const full = this.odFull.push(fx, t, dt);
    const low = this.odLow.push(fxL, t, dt);
    const mid = this.odMid.push(fxM, t, dt);
    const high = this.odHigh.push(fxH, t, dt);
    const gate = o[F.LEVEL] > 0.05 ? 1 : 0;
    o[F.FLUX] = full.s * gate;
    o[F.ONSET] = full.hit && gate ? 1 : 0;
    o[F.KICK] = low.s * gate;
    o[F.SNARE] = mid.s * gate;
    o[F.HAT] = high.s * gate;
    o[F.KICK_HIT] = low.hit && gate ? 1 : 0;
    o[F.SNARE_HIT] = mid.hit && gate ? 1 : 0;
    o[F.HAT_HIT] = high.hit && gate ? 1 : 0;

    // ---- tempo & beat phase ----
    // beat envelope: low (kick) and mid (snare) onsets weigh more than broadband flux, so off-beat hats
    // do not capture the beat phase
    const be = full.s * 0.15 + low.s * 1.5 + mid.s * 0.8;
    this.oMean += (dt / 1.0) * (be - this.oMean);
    const oe = Math.max(0, be - this.oMean);
    // tempo also sees broadband flux above its 1 s mean, so beats without a kick count; phase uses the kick/snare
    // envelope alone, because off-beat hats in the broadband flux would capture it
    this.fMean += (dt / 1.0) * (full.s - this.fMean);
    this.penv[this.oIdx % this.penv.length] = oe;
    this.oenv[this.oIdx++ % this.oenv.length] = oe + 0.5 * Math.max(0, full.s - this.fMean);
    o[F.BEAT_ENV] = oe;
    if (this.hopCount % 8 === 0) this.updateTempo();
    const beatLen = (this.fr * 60) / this.bpm; // frames per beat
    this.phase += 1 / beatLen;
    if (this.phaseTarget >= 0) {
      let e = this.phaseTarget - this.phase;
      e -= Math.round(e);
      this.phase += 0.12 * e;
      this.phaseTarget += 1 / beatLen;
    }
    let beatHit = 0;
    if (this.phase >= 1) {
      this.phase -= Math.floor(this.phase);
      beatHit = 1;
    } else if (this.phase < 0) this.phase += 1;
    o[F.BPM] = this.bpm;
    o[F.BEAT_PHASE] = this.phase;
    o[F.BEAT_CONF] = this.beatConf * gate;
    o[F.BEAT_HIT] = beatHit && gate ? 1 : 0;

    // ---- pitch & harmony (alternate hops to spread the cost) ----
    if (this.hopCount % 2 === 0) this.updateSpectralPitch(long);
    else if (!this.light) this.updateYin(L, R);
    o[F.F0] = this.f0;
    o[F.F0_CONF] = this.f0Conf * gate;
    for (let i = 0; i < 6; i++) o[F.P1_HZ + i] = this.peaks[i];
    for (let i = 0; i < 12; i++) o[F.CHROMA + i] = this.chroma[i];
    o[F.KEY] = this.key;
    o[F.MODE] = this.mode;
    o[F.KEY_CONF] = this.keyConf;
    o[F.CONSONANCE] = this.consonance;
    o[F.INTERVAL] = this.interval;

    // ---- novelty (short vs long timbre/harmony context) ----
    const aS = dt / 0.6, aL = dt / 10;
    let dotp = 0, nS = 0, nL = 0;
    for (let i = 0; i < N_LOG + 12; i++) {
      const v = i < N_LOG ? this.log32Out[i] : this.chroma[i - N_LOG] * 0.5;
      this.novShort[i] += aS * (v - this.novShort[i]);
      this.novLong[i] += aL * (v - this.novLong[i]);
      dotp += this.novShort[i] * this.novLong[i];
      nS += this.novShort[i] ** 2;
      nL += this.novLong[i] ** 2;
    }
    const nov = nS > 0 && nL > 0 ? 1 - dotp / Math.sqrt(nS * nL) : 0;
    const aN = dt / 20;
    const dev = nov - this.novMean;
    const hitNov = gate && nov > 0.04 && dev > 3 * Math.sqrt(this.novVar) && t - this.novLast > 6;
    if (hitNov) this.novLast = t;
    this.novMean += aN * dev;
    this.novVar += aN * (dev * dev - this.novVar);
    o[F.NOVELTY] = nov;
    o[F.NOVELTY_HIT] = hitNov ? 1 : 0;

    o[F.DSP_MS] = performance.now() - t0;
    return o;
  }

  private updateTempo(): void {
    const env = this.oenv;
    const n = env.length;
    const end = this.oIdx;
    const fr = this.fr;
    const lagMin = Math.floor((fr * 60) / 200);
    const lagMax = Math.ceil((fr * 60) / 60);
    // linearised view, oldest first
    const x = new Float32Array(n);
    for (let i = 0; i < n; i++) x[i] = env[(end + i) % n];
    let e0 = 0;
    for (let i = 0; i < n; i++) e0 += x[i] * x[i];
    if (e0 < 1e-9) { this.beatConf *= 0.9; return; }
    // lags up to 3x the slowest beat, for the harmonic support below
    const acN = Math.min(n - 1, 3 * lagMax + 1);
    const ac = new Float32Array(acN + 1);
    let acMean = 0;
    for (let L = lagMin; L <= acN; L++) {
      let s = 0;
      for (let i = L; i < n; i++) s += x[i] * x[i - L];
      ac[L] = s / (n - L);
      if (L <= lagMax) acMean += ac[L];
    }
    acMean /= lagMax - lagMin + 1;
    let best = lagMin, bestV = -Infinity;
    for (let L = lagMin; L <= lagMax; L++) {
      const bpm = (60 * fr) / L;
      const z = Math.log2(bpm / 120) / 0.9;
      // harmonic support from 2L and 3L: the beat level that also explains the bar wins over sub-beats and bars
      const v = (ac[L] + (ac[2 * L] || 0) + 0.5 * (ac[3 * L] || 0)) * Math.exp(-0.5 * z * z);
      if (v > bestV) { bestV = v; best = L; }
    }
    let lag = best;
    if (best > lagMin && best < lagMax) {
      const a = ac[best - 1], b = ac[best], c = ac[best + 1];
      const den = a - 2 * b + c;
      if (den < 0) lag = best + (0.5 * (a - c)) / den;
    }
    const cand = (60 * fr) / lag;
    const conf = clamp01((ac[best] - acMean) / ((e0 / n) + 1e-9) * 2);
    this.beatConf += 0.3 * (conf - this.beatConf);

    if (Math.abs(cand - this.bpm) / this.bpm < 0.04) {
      this.bpm += 0.25 * (cand - this.bpm);
      this.bpmCandCount = 0;
    } else if (Math.abs(cand - this.bpmCand) / this.bpmCand < 0.04) {
      if (++this.bpmCandCount >= 3) { this.bpm = cand; this.bpmCandCount = 0; }
    } else {
      this.bpmCand = cand;
      this.bpmCandCount = 1;
    }

    // phase: comb filter over the window finds frames since the last beat
    for (let i = 0; i < n; i++) x[i] = this.penv[(end + i) % n];
    const P = (60 * fr) / this.bpm;
    const Pi = Math.round(P);
    let bestOff = 0, bestS = -1;
    for (let off = 0; off < Pi; off++) {
      let s = 0;
      for (let k = 0; ; k++) {
        const idx = n - 1 - off - Math.round(k * P);
        if (idx < 0) break;
        s += x[idx] * (1 - 0.08 * k);
      }
      if (s > bestS) { bestS = s; bestOff = off; }
    }
    this.phaseTarget = bestOff / P;
  }

  private updateSpectralPitch(long: Float32Array): void {
    const re = this.reL, im = this.imL, w = this.winL;
    for (let i = 0; i < N_LONG; i++) { re[i] = long[i] * w[i]; im[i] = 0; }
    this.fftL.forward(re, im);
    const mag = this.magL;
    const half = N_LONG / 2;
    const norm = 4 / N_LONG;
    for (let k = 0; k <= half; k++) mag[k] = Math.hypot(re[k], im[k]) * norm;

    // chroma from spectral peaks only: summing every bin lets window leakage and the dense low-frequency bins
    // (5.9 Hz wide, wider than a semitone below ~100 Hz) smear energy into neighbouring pitch classes
    const c = this.chroma;
    c.fill(0);
    let pmax = 0;
    for (let k = 1; k < half; k++) if (this.pcOfBin[k] >= 0 && mag[k] > pmax) pmax = mag[k];
    const pthr = 0.1 * pmax;
    for (let k = 1; k < half; k++) {
      const pc = this.pcOfBin[k];
      const v = mag[k];
      if (pc >= 0 && v > pthr && v > mag[k - 1] && v >= mag[k + 1]) c[pc] += v;
    }
    let cmax = 0;
    for (let i = 0; i < 12; i++) cmax = Math.max(cmax, c[i]);
    const silent = cmax < 1e-5;
    for (let i = 0; i < 12; i++) c[i] = silent ? 0 : c[i] / cmax;
    const dt2 = this.dt * 2;
    for (let i = 0; i < 12; i++) {
      this.chromaShort[i] += (dt2 / 0.4) * (c[i] - this.chromaShort[i]);
      if (!silent) this.chromaLong[i] += (dt2 / 6) * (c[i] - this.chromaLong[i]);
    }

    // key (Krumhansl-Kessler, Pearson correlation over 24 keys)
    const kr = keyOfChroma(this.chromaLong);
    this.key = kr.key;
    this.mode = kr.mode;
    this.keyConf = kr.conf;

    // interval & consonance between the two strongest pitch classes
    let i1 = 0;
    for (let i = 1; i < 12; i++) if (this.chromaShort[i] > this.chromaShort[i1]) i1 = i;
    let i2 = -1;
    for (let i = 0; i < 12; i++) if (i !== i1 && (i2 < 0 || this.chromaShort[i] > this.chromaShort[i2])) i2 = i;
    if (this.chromaShort[i1] > 1e-3 && this.chromaShort[i2] > 0.35 * this.chromaShort[i1]) {
      this.interval = (i2 - i1 + 12) % 12;
      this.consonance = INTERVAL_CONSONANCE[this.interval];
    } else {
      this.interval = 0;
      this.consonance = 1;
    }

    // top-3 spectral peaks in 40..5000 Hz, parabolic interpolation on log magnitude
    const kA = Math.ceil(40 / this.binHzL), kB = Math.floor(5000 / this.binHzL);
    let meanM = 0;
    for (let k = kA; k <= kB; k++) meanM += mag[k];
    meanM /= kB - kA + 1;
    const cands: { k: number; m: number }[] = [];
    for (let k = kA + 2; k <= kB - 2; k++) {
      const v = mag[k];
      if (v > 4 * meanM && v > mag[k - 1] && v >= mag[k + 1] && v > mag[k - 2] && v >= mag[k + 2]) cands.push({ k, m: v });
    }
    cands.sort((a, b) => b.m - a.m);
    const chosen: { f: number; m: number }[] = [];
    for (const cd of cands) {
      const a = Math.log(mag[cd.k - 1] + 1e-12), b = Math.log(cd.m + 1e-12), cc = Math.log(mag[cd.k + 1] + 1e-12);
      const den = a - 2 * b + cc;
      const p = den < 0 ? (0.5 * (a - cc)) / den : 0;
      const f = (cd.k + p) * this.binHzL;
      if (chosen.every((ch) => Math.abs(12 * Math.log2(f / ch.f)) > 0.6)) chosen.push({ f, m: cd.m });
      if (chosen.length === 3) break;
    }
    this.peaks.fill(0);
    if (chosen.length) {
      const a1 = this.peakAgc.norm(20 * Math.log10(chosen[0].m + 1e-12), dt2);
      for (let i = 0; i < chosen.length; i++) {
        this.peaks[i * 2] = chosen[i].f;
        this.peaks[i * 2 + 1] = a1 * (chosen[i].m / chosen[0].m);
      }
    }
  }

  // YIN fundamental-frequency estimate on the mono short frame.
  private updateYin(L: Float32Array, R: Float32Array): void {
    const W = 1024;
    const tauMin = Math.floor(this.sr / 1000);
    const tauMax = Math.min(W - 1, Math.floor(this.sr / 55));
    const x = this.yinBuf.length >= W + tauMax ? this.yinBuf : (this.yinBuf = new Float32Array(W + tauMax + 1));
    const off = N_SHORT - (W + tauMax);
    for (let i = 0; i < W + tauMax; i++) x[i] = (L[off + i] + R[off + i]) * 0.5;
    let run = 0;
    let found = -1;
    let prevD = 1, prevPrevD = 1;
    const d = new Float32Array(tauMax + 2);
    for (let tau = 1; tau <= tauMax + 1; tau++) {
      let s = 0;
      for (let j = 0; j < W; j++) {
        const diff = x[j] - x[j + tau];
        s += diff * diff;
      }
      run += s;
      d[tau] = run > 0 ? (s * tau) / run : 1;
      if (found < 0 && tau > tauMin + 1 && prevD < 0.15 && prevD <= d[tau] && prevD <= prevPrevD) {
        found = tau - 1;
        break;
      }
      prevPrevD = prevD;
      prevD = d[tau];
    }
    if (found > 1) {
      const a = d[found - 1], b = d[found], c = d[found + 1];
      const den = a - 2 * b + c;
      const p = den > 0 ? (0.5 * (a - c)) / den : 0;
      const f = this.sr / (found + p);
      this.f0 = this.f0Conf > 0.3 ? this.f0 + 0.5 * (f - this.f0) : f;
      this.f0Conf = clamp01(1 - b);
    } else {
      this.f0Conf *= 0.8;
    }
  }
}
