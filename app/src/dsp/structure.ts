// Offline structure analysis of a decoded file, using the same FeatureExtractor as the live path.
// Beat tracking: dynamic programming (Ellis 2007). Sections: Foote novelty on a beat-synchronous self-similarity
// matrix of chroma + timbre, boundaries snapped to downbeats, labels by prototype similarity.

import { F, HOP, N_LOG, N_LONG, N_SHORT } from '../audio/layout';
import type { Section, TrackMap } from '../ai/trackmap';
import { FeatureExtractor, keyOfChroma } from './extractor';

export function analyse(Lc: Float32Array, Rc: Float32Array, sr: number, progress: (p: number) => void): TrackMap {
  const ex = new FeatureExtractor({ sampleRate: sr, light: true });
  const nHops = Math.floor((Lc.length - N_SHORT) / HOP);
  const fr = sr / HOP;
  const env = new Float32Array(nHops);
  const flux = new Float32Array(nHops);
  const kick = new Float32Array(nHops);
  const lufs = new Float32Array(nHops);
  const centroid = new Float32Array(nHops);
  const chroma = new Float32Array(nHops * 12);
  const timbre = new Float32Array(nHops * N_LOG);
  const Ls = new Float32Array(N_SHORT), Rs = new Float32Array(N_SHORT), long = new Float32Array(N_LONG);
  for (let h = 0; h < nHops; h++) {
    const end = h * HOP + N_SHORT;
    Ls.set(Lc.subarray(end - N_SHORT, end));
    Rs.set(Rc.subarray(end - N_SHORT, end));
    const ls = Math.max(0, end - N_LONG);
    long.fill(0);
    for (let i = ls; i < end; i++) long[N_LONG - (end - i)] = (Lc[i] + Rc[i]) * 0.5;
    const o = ex.process(Ls, Rs, long, (end - N_SHORT / 2) / sr);
    env[h] = o[F.BEAT_ENV];
    flux[h] = o[F.FLUX];
    kick[h] = o[F.KICK];
    lufs[h] = o[F.LUFS];
    centroid[h] = o[F.CENTROID];
    chroma.set(o.subarray(F.CHROMA, F.CHROMA + 12), h * 12);
    timbre.set(o.subarray(F.LOG32, F.LOG32 + N_LOG), h * N_LOG);
    if (h % 2000 === 0) progress(0.8 * (h / nHops));
  }
  // ---- file-level key: one KK match on the chroma averaged over non-silent frames ----
  const cMean = new Float64Array(12);
  for (let h = 0; h < nHops; h++) {
    let mx = 0;
    for (let i = 0; i < 12; i++) mx = Math.max(mx, chroma[h * 12 + i]);
    if (mx > 0) for (let i = 0; i < 12; i++) cMean[i] += chroma[h * 12 + i];
  }
  const kr = keyOfChroma(cMean);
  const key = kr.key + (kr.mode ? 0 : 12);
  const tOf = (h: number) => (h * HOP + N_SHORT / 2) / sr;

  // ---- tempo envelope: kick/snare-weighted live envelope plus broadband flux above its 1 s moving mean, each
  // scaled to unit std; the broadband part keeps the beats that carry no kick (waltz 2-3, off-kick hip-hop).
  // Beat phase (DP) and downbeats keep the kick/snare envelope: off-beat hats in the broadband flux capture it ----
  const std = (x: Float32Array) => {
    const m = x.reduce((a, b) => a + b, 0) / x.length;
    return Math.sqrt(x.reduce((a, b) => a + (b - m) ** 2, 0) / x.length) + 1e-9;
  };
  const sE = std(env), sF = std(flux);
  const W = Math.round(fr); // ~1 s box, centred
  const tenv = new Float32Array(nHops);
  let run = 0;
  for (let i = 0; i < Math.min(nHops, W - (W >> 1)); i++) run += flux[i];
  for (let h = 0; h < nHops; h++) {
    const add = h + W - (W >> 1), drop = h - (W >> 1) - 1;
    if (h > 0 && add - 1 < nHops) run += flux[add - 1];
    if (drop >= 0) run -= flux[drop];
    tenv[h] = env[h] / sE + Math.max(0, flux[h] - run / W) / sF;
  }

  // ---- global tempo: onset autocorrelation with harmonic support (lags 2L, 3L, so the beat level that also
  // explains the bar is preferred over a sub-beat or a whole bar) and a log-Gaussian prior around 120 BPM ----
  const om = tenv.reduce((a, b) => a + b, 0) / nHops;
  const oc = tenv.map((v) => v - om);
  const lagMin = Math.floor((fr * 60) / 200), lagMax = Math.ceil((fr * 60) / 55);
  const ac = new Float64Array(3 * lagMax + 1);
  for (let L = lagMin; L <= 3 * lagMax && L < nHops; L++) {
    let s = 0;
    for (let i = L; i < nHops; i++) s += oc[i] * oc[i - L];
    ac[L] = s / (nHops - L);
  }
  let bestLag = lagMin, bestV = -Infinity;
  for (let L = lagMin; L <= lagMax; L++) {
    const z = Math.log2((60 * fr) / L / 120) / 0.9;
    const v = (ac[L] + ac[2 * L] + 0.5 * ac[3 * L]) * Math.exp(-0.5 * z * z);
    if (v > bestV) { bestV = v; bestLag = L; }
  }
  const period = bestLag;
  const onset = env;
  const bpm = (60 * fr) / period;
  progress(0.85);

  // ---- beat tracking by dynamic programming ----
  const tight = 100;
  const score = new Float32Array(nHops);
  const back = new Int32Array(nHops).fill(-1);
  const norm = Math.max(1e-6, Math.sqrt(onset.reduce((a, b) => a + b * b, 0) / nHops));
  for (let t = 0; t < nHops; t++) {
    let best = 0, arg = -1;
    const lo = Math.max(0, t - 2 * period), hi = t - Math.round(period / 2);
    for (let tau = lo; tau <= hi; tau++) {
      const r = Math.log((t - tau) / period);
      const v = score[tau] - tight * r * r;
      if (v > best || arg < 0) { best = v; arg = tau; }
    }
    score[t] = onset[t] / norm + (arg >= 0 ? best : 0);
    back[t] = arg;
  }
  let end = nHops - 1;
  for (let t = nHops - 1; t > nHops - 1 - period && t > 0; t--) if (score[t] > score[end]) end = t;
  const beatIdx: number[] = [];
  for (let t = end; t >= 0; t = back[t]) {
    beatIdx.push(t);
    if (back[t] < 0) break;
  }
  beatIdx.reverse();
  // trim leading/trailing beats in silence
  const loud = (h: number) => lufs[h] > -50;
  while (beatIdx.length && !loud(beatIdx[0])) beatIdx.shift();
  while (beatIdx.length && !loud(beatIdx[beatIdx.length - 1])) beatIdx.pop();
  const beats = beatIdx.map(tOf);

  // ---- downbeats (assume 4/4): phase with the strongest low-band onsets ----
  let bestPh = 0, bestS = -1;
  for (let ph = 0; ph < 4; ph++) {
    let s = 0;
    for (let i = ph; i < beatIdx.length; i += 4) s += kick[beatIdx[i]] + 0.5 * onset[beatIdx[i]];
    if (s > bestS) { bestS = s; bestPh = ph; }
  }
  const downIdx = beatIdx.map((_, i) => i).filter((i) => i % 4 === bestPh);
  const downbeats = downIdx.map((i) => beats[i]);
  progress(0.9);

  // ---- beat-synchronous features and self-similarity ----
  const B = beatIdx.length;
  const D = 12 + N_LOG;
  const feats: Float32Array[] = [];
  for (let b = 0; b < B; b++) {
    const h0 = beatIdx[b], h1 = b + 1 < B ? beatIdx[b + 1] : Math.min(nHops, h0 + period);
    const v = new Float32Array(D);
    for (let h = h0; h < h1; h++) {
      for (let i = 0; i < 12; i++) v[i] += chroma[h * 12 + i];
      for (let i = 0; i < N_LOG; i++) v[12 + i] += timbre[h * N_LOG + i] * 0.8;
    }
    let n = 0;
    for (let i = 0; i < D; i++) n += v[i] * v[i];
    n = Math.sqrt(n) || 1;
    for (let i = 0; i < D; i++) v[i] /= n;
    feats.push(v);
  }
  const sim = (a: number, b: number) => {
    let s = 0;
    for (let i = 0; i < D; i++) s += feats[a][i] * feats[b][i];
    return s;
  };
  const K = 16; // kernel half-width in beats
  const nov = new Float32Array(B);
  for (let c = K; c < B - K; c++) {
    let s = 0;
    for (let i = -K; i < K; i++) {
      for (let j = -K; j < K; j++) {
        const sign = (i < 0) === (j < 0) ? 1 : -1;
        const g = Math.exp(-((i + 0.5) ** 2 + (j + 0.5) ** 2) / (2 * (K * 0.5) ** 2));
        s += sign * g * sim(c + i, c + j);
      }
    }
    nov[c] = Math.max(0, s);
  }
  const nm = nov.reduce((a, b) => a + b, 0) / Math.max(1, B);
  const ns = Math.sqrt(nov.reduce((a, b) => a + (b - nm) ** 2, 0) / Math.max(1, B));
  const bounds: number[] = [0];
  for (let c = 1; c < B - 1; c++) {
    if (nov[c] > nov[c - 1] && nov[c] >= nov[c + 1] && nov[c] > nm + 0.5 * ns) {
      // snap to the nearest downbeat within 2 beats
      let snapped = c;
      for (const d of downIdx) if (Math.abs(d - c) <= 2) { snapped = d; break; }
      if (snapped - bounds[bounds.length - 1] >= 8) bounds.push(snapped);
      else if (nov[c] > nov[bounds[bounds.length - 1]] && bounds.length > 1) bounds[bounds.length - 1] = snapped;
    }
  }
  progress(0.95);

  // ---- sections, labels, energy ----
  const secT = bounds.map((b, i) => (i === 0 ? 0 : beats[b]));
  const dur = Lc.length / sr;
  secT.push(dur);
  const raw: { start: number; end: number; proto: Float32Array; loud: number; cen: number }[] = [];
  for (let i = 0; i < secT.length - 1; i++) {
    const h0 = Math.floor(secT[i] * fr), h1 = Math.min(nHops, Math.floor(secT[i + 1] * fr));
    const proto = new Float32Array(D);
    const b0 = i === 0 ? 0 : bounds[i], b1 = i + 1 < bounds.length ? bounds[i + 1] : B;
    for (let b = b0; b < b1; b++) for (let k = 0; k < D; k++) proto[k] += feats[b][k];
    let n = 0;
    for (let k = 0; k < D; k++) n += proto[k] ** 2;
    n = Math.sqrt(n) || 1;
    for (let k = 0; k < D; k++) proto[k] /= n;
    let ms = 0, cs = 0, cnt = 0;
    for (let h = h0; h < h1; h++) { ms += Math.pow(10, lufs[h] / 10); cs += centroid[h]; cnt++; }
    raw.push({ start: secT[i], end: secT[i + 1], proto, loud: 10 * Math.log10(ms / Math.max(1, cnt) + 1e-12), cen: cs / Math.max(1, cnt) });
  }
  const louds = raw.map((r) => r.loud), cens = raw.map((r) => r.cen);
  const lmin = Math.min(...louds), lmax = Math.max(...louds);
  const cmin = Math.min(...cens), cmax = Math.max(...cens);
  const protos: { label: string; v: Float32Array }[] = [];
  const sections: Section[] = raw.map((r) => {
    let label = '';
    let best = -1;
    for (const p of protos) {
      let s = 0;
      for (let k = 0; k < D; k++) s += p.v[k] * r.proto[k];
      if (s > 0.985 && s > best) { best = s; label = p.label; }
    }
    if (!label) {
      label = String.fromCharCode(65 + protos.length);
      protos.push({ label, v: r.proto });
    }
    return {
      start: r.start,
      end: r.end,
      label,
      energy: lmax - lmin > 0.5 ? (r.loud - lmin) / (lmax - lmin) : 0.5,
      brightness: cmax - cmin > 1 ? (r.cen - cmin) / (cmax - cmin) : 0.5,
    };
  });

  // ---- 10 Hz energy curve ----
  const step = Math.round(fr / 10);
  const sorted = Array.from(lufs).filter((v) => v > -70).sort((a, b) => a - b);
  const p95 = sorted.length ? sorted[Math.floor(sorted.length * 0.95)] : -20;
  const values: number[] = [];
  for (let h = 0; h < nHops; h += step) {
    let m = -90;
    for (let k = h; k < Math.min(nHops, h + step); k++) m = Math.max(m, lufs[k]);
    values.push(Math.max(0, Math.min(1, (m - (p95 - 30)) / 30)));
  }
  progress(1);
  return { source: 'browser', duration: dur, bpm, key, beats, downbeats, sections, energy: { hop: step / fr, values } };
}
