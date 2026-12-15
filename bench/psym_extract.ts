// Runs Psymatrix's live FeatureExtractor and offline TrackMap (structure.ts) over one audio file
// and prints raw estimates as JSON. Input: raw float32 interleaved stereo at the given sample rate.
// Usage: node .psym_extract.cjs <in.f32> <sampleRate> <out.json>
import { readFileSync, writeFileSync } from 'node:fs';
import { F, HOP, N_LONG, N_SHORT } from '../app/src/audio/layout';
import { FeatureExtractor } from '../app/src/dsp/extractor';
import { analyse } from '../app/src/dsp/structure';

const [inPath, srArg, outPath] = process.argv.slice(2);
const sr = Number(srArg);
const buf = readFileSync(inPath);
const x = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
const n = x.length / 2;
const L = new Float32Array(n), R = new Float32Array(n);
for (let i = 0; i < n; i++) { L[i] = x[2 * i]; R[i] = x[2 * i + 1]; }

// live: same framing as app/tools/validate.ts (and the analysis worker)
const ex = new FeatureExtractor({ sampleRate: sr });
const Ls = new Float32Array(N_SHORT), Rs = new Float32Array(N_SHORT), long = new Float32Array(N_LONG);
const onsets: number[] = [], beats: number[] = [], bpm: number[] = [], bpmT: number[] = [];
const keyVotes = new Float64Array(24);
// optional per-hop feature dump for offline prototyping (PSYM_DUMP=<path>): float32 rows of DUMP_IDX
const DUMP_IDX = [F.TIME, F.LUFS, F.LEVEL, F.FLUX, F.KICK, F.SNARE, F.HAT, F.BEAT_ENV, ...Array.from({ length: 12 }, (_, i) => F.CHROMA + i)];
const dumpPath = process.env.PSYM_DUMP;
const dump: number[] = [];
let lastKey = -1;
const t0 = performance.now();
for (let end = N_LONG; end <= n; end += HOP) {
  Ls.set(L.subarray(end - N_SHORT, end)); Rs.set(R.subarray(end - N_SHORT, end));
  for (let i = 0; i < N_LONG; i++) long[i] = (L[end - N_LONG + i] + R[end - N_LONG + i]) * 0.5;
  const f = ex.process(Ls, Rs, long, (end - N_SHORT / 2) / sr);
  const t = f[F.TIME];
  if (f[F.ONSET]) onsets.push(t);
  if (f[F.BEAT_HIT]) beats.push(t);
  bpm.push(f[F.BPM]); bpmT.push(t);
  lastKey = f[F.KEY] + (f[F.MODE] ? 0 : 12);
  keyVotes[lastKey] += 1;
  if (dumpPath) for (const i of DUMP_IDX) dump.push(f[i]);
}
if (dumpPath) writeFileSync(dumpPath, Buffer.from(Float32Array.from(dump).buffer));
const liveMs = performance.now() - t0;
const t1 = performance.now();
const map = analyse(L, R, sr, () => {});
const offMs = performance.now() - t1;

const dur = n / sr;
const late = bpm.filter((_, i) => bpmT[i] >= dur / 2).sort((a, b) => a - b);
let keyMaj = 0;
for (let k = 1; k < 24; k++) if (keyVotes[k] > keyVotes[keyMaj]) keyMaj = k;

writeFileSync(outPath, JSON.stringify({
  duration: dur,
  live: {
    onsets, beats,
    bpm_median_second_half: late.length ? late[Math.floor(late.length / 2)] : 0,
    key_majority: keyMaj, key_last: lastKey, // 0-11 major C..B, 12-23 minor
    ms: liveMs,
  },
  offline: { bpm: map.bpm, beats: map.beats, downbeats: map.downbeats, key: map.key ?? -1, ms: offMs },
}));
