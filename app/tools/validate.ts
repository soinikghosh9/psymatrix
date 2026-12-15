// Validation against synthetic ground truth (run with: npm run validate).
// Scores the live extractor (onsets, beat phase, key, pitch peaks, DSP cost) and the offline TrackMap
// (tempo, beats, downbeats, section boundaries, labels).
import { readFileSync, writeFileSync } from 'node:fs';
import { F, HOP, N_LONG, N_SHORT } from '../src/audio/layout';
import { FeatureExtractor } from '../src/dsp/extractor';
import { analyse } from '../src/dsp/structure';

const dir = process.argv[2];
const truth = JSON.parse(readFileSync(`${dir}/truth.json`, 'utf8'));

function readWav(path: string): { L: Float32Array; R: Float32Array; sr: number } {
  const b = readFileSync(path);
  let o = 12, sr = 48000, ch = 2, bits = 16, fmt = 1;
  while (o < b.length) {
    const id = b.toString('ascii', o, o + 4), size = b.readUInt32LE(o + 4);
    if (id === 'fmt ') { fmt = b.readUInt16LE(o + 8); ch = b.readUInt16LE(o + 10); sr = b.readUInt32LE(o + 12); bits = b.readUInt16LE(o + 22); }
    if (id === 'data') {
      const n = size / (bits / 8) / ch;
      const L = new Float32Array(n), R = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const at = (c: number) => o + 8 + (i * ch + c) * (bits / 8);
        const rd = (c: number) => (fmt === 3 ? b.readFloatLE(at(c)) : b.readInt16LE(at(c)) / 32768);
        L[i] = rd(0); R[i] = ch > 1 ? rd(1) : L[i];
      }
      return { L, R, sr };
    }
    o += 8 + size + (size % 2);
  }
  throw new Error('no data chunk');
}

function fMeasure(est: number[], ref: number[], tol: number): { f: number; p: number; r: number } {
  const used = new Set<number>();
  let hit = 0;
  for (const e of est) {
    let best = -1, bd = tol;
    ref.forEach((r, j) => { const d = Math.abs(e - r); if (d <= bd && !used.has(j)) { bd = d; best = j; } });
    if (best >= 0) { used.add(best); hit++; }
  }
  const p = est.length ? hit / est.length : 0, r = ref.length ? hit / ref.length : 0;
  return { f: p + r ? (2 * p * r) / (p + r) : 0, p, r };
}

function runLive(L: Float32Array, R: Float32Array, sr: number) {
  const ex = new FeatureExtractor({ sampleRate: sr });
  const frames: Float32Array[] = [];
  const Ls = new Float32Array(N_SHORT), Rs = new Float32Array(N_SHORT), long = new Float32Array(N_LONG);
  for (let end = N_LONG; end <= L.length; end += HOP) {
    Ls.set(L.subarray(end - N_SHORT, end)); Rs.set(R.subarray(end - N_SHORT, end));
    for (let i = 0; i < N_LONG; i++) long[i] = (L[end - N_LONG + i] + R[end - N_LONG + i]) * 0.5;
    frames.push(ex.process(Ls, Rs, long, (end - N_SHORT / 2) / sr).slice());
  }
  return frames;
}

const report: Record<string, unknown> = {};
const KEYS = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'];

{ // ---- structure.wav ----
  const { L, R, sr } = readWav(`${dir}/structure.wav`);
  const T = truth['structure.wav'];
  const t0 = performance.now();
  const frames = runLive(L, R, sr);
  const liveMs = performance.now() - t0;
  const dsp = frames.reduce((a, f) => a + f[F.DSP_MS], 0) / frames.length;
  const onsets = frames.filter((f) => f[F.ONSET]).map((f) => f[F.TIME]);
  const kicks = frames.filter((f) => f[F.KICK_HIT]).map((f) => f[F.TIME]);
  const beatHits = frames.filter((f) => f[F.BEAT_HIT] && f[F.TIME] > 8).map((f) => f[F.TIME]);
  const refBeats = (T.beats as number[]).filter((b) => b > 8);
  const drumBeats = (T.beats as number[]).filter((b) => (b >= 16 && b < 32) || b >= 48);
  const bpmLate = frames.filter((f) => f[F.TIME] > 20).map((f) => f[F.BPM]);
  const keyAt = (t: number) => { const f = frames[Math.min(frames.length - 1, Math.floor((t * sr) / HOP))]; return `${KEYS[f[F.KEY]]}${f[F.MODE] ? '' : 'm'}`; };
  report.structure_live = {
    dsp_ms_per_hop: +dsp.toFixed(3),
    realtime_factor: +((L.length / sr) / (liveMs / 1000)).toFixed(1),
    onset_vs_all_events_F: fMeasure(onsets, [...T.beats, ...T.beats.map((b: number) => b + 0.25)], 0.05),
    kick_vs_drum_beats_F: fMeasure(kicks, drumBeats, 0.05),
    beat_F_after_8s: fMeasure(beatHits, refBeats, 0.07),
    bpm_median_after_20s: bpmLate.sort((a, b) => a - b)[Math.floor(bpmLate.length / 2)],
    key_at_section_ends: (T.sections as { end: number; key: string }[]).map((s) => ({ truth: s.key, est: keyAt(s.end - 0.5) })),
  };
  const map = analyse(L.slice(), R.slice(), sr, () => {});
  report.structure_offline = {
    bpm: +map.bpm.toFixed(2),
    beat_F: fMeasure(map.beats, T.beats, 0.07),
    beat_F_drum_sections: fMeasure(map.beats.filter((b) => (b >= 16 && b < 32) || b >= 48), (T.beats as number[]).filter((b) => (b >= 16 && b < 32) || b >= 48), 0.07),
    beat_F_A_sections: fMeasure(map.beats.filter((b) => b < 16 || (b >= 32 && b < 48)), (T.beats as number[]).filter((b) => b < 16 || (b >= 32 && b < 48)), 0.07),
    downbeat_F: fMeasure(map.downbeats, T.downbeats, 0.07),
    boundaries_est: map.sections.slice(1).map((s) => +s.start.toFixed(2)),
    boundary_F_2s: fMeasure(map.sections.slice(1).map((s) => s.start), T.boundaries, 2.0),
    labels: map.sections.map((s) => `${s.label}@${s.start.toFixed(1)} e=${s.energy.toFixed(2)}`),
  };
}

{ // ---- tones.wav ----
  const { L, R, sr } = readWav(`${dir}/tones.wav`);
  const frames = runLive(L, R, sr);
  const errPeak: number[] = [], errF0: number[] = [];
  for (const tn of truth['tones.wav'].tones as { t0: number; t1: number; hz: number }[]) {
    const mid = frames.filter((f) => f[F.TIME] > tn.t0 + 0.4 && f[F.TIME] < tn.t1 - 0.2);
    for (const f of mid) {
      if (f[F.P1_HZ] > 0) errPeak.push(Math.abs(1200 * Math.log2(f[F.P1_HZ] / tn.hz)));
      if (f[F.F0_CONF] > 0.5) errF0.push(Math.abs(1200 * Math.log2(f[F.F0] / tn.hz)));
    }
  }
  const med = (a: number[]) => a.sort((x, y) => x - y)[Math.floor(a.length / 2)];
  const p95 = (a: number[]) => a.sort((x, y) => x - y)[Math.floor(a.length * 0.95)];
  report.tones = {
    peak_cents_median: +med(errPeak).toFixed(2), peak_cents_p95: +p95(errPeak).toFixed(2), peak_frames: errPeak.length,
    f0_cents_median: +med(errF0).toFixed(2), f0_cents_p95: +p95(errF0).toFixed(2), f0_frames: errF0.length,
  };
}
console.log(JSON.stringify(report, null, 1));
writeFileSync(`${dir}/validation.json`, JSON.stringify(report, null, 1));
