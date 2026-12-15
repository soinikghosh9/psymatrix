// TrackMap: offline structure of a song (beat grid, sections, energy arc), produced by the in-browser offline worker
// or by the Python sidecar (librosa / earshot). The Director uses it to anticipate rather than only react.

export interface Section {
  start: number;
  end: number;
  label: string; // 'A', 'B', ... (same letter = similar material)
  energy: number; // 0..1 relative to the track
  brightness: number; // 0..1 relative spectral centroid
}

export interface TrackMap {
  source: 'browser' | 'librosa' | 'earshot';
  duration: number;
  bpm: number;
  key?: number; // file-level key: 0-11 major C..B, 12-23 minor (browser analysis only)
  beats: number[]; // seconds
  downbeats: number[];
  sections: Section[];
  energy: { hop: number; values: number[] }; // ~10 Hz loudness curve 0..1
  events?: { t: number; tag: string; level?: number }[]; // earshot events
  tags?: Record<string, number>;
}

export function sectionAt(map: TrackMap, t: number): number {
  const s = map.sections;
  for (let i = 0; i < s.length; i++) if (t >= s[i].start && t < s[i].end) return i;
  return s.length - 1;
}

/** beat phase (0..1) and index from the beat grid at time t, or null outside the grid */
export function beatPhaseAt(map: TrackMap, t: number): { phase: number; index: number; downbeat: boolean } | null {
  const b = map.beats;
  if (b.length < 2 || t < b[0] || t >= b[b.length - 1]) return null;
  let lo = 0, hi = b.length - 1;
  while (hi - lo > 1) {
    const m = (lo + hi) >> 1;
    if (b[m] <= t) lo = m;
    else hi = m;
  }
  const phase = (t - b[lo]) / (b[lo + 1] - b[lo]);
  const db = map.downbeats;
  const downbeat = db.some((d) => Math.abs(d - b[lo]) < 0.02);
  return { phase, index: lo, downbeat };
}
