import type { PlateModel } from '../gfx/plate';
// Director: turns analysis features (+ TrackMap + ML tags) into the uniform block the shaders read.
// Physics layer: dominant spectral peaks -> plate eigenmodes. Art layer: palette, motion, symmetry, scene changes.

import { F, N_LOG } from '../audio/layout';
import { besselZeros } from '../gfx/bessel';
import { U } from '../gfx/common';
import { beatPhaseAt, sectionAt, type TrackMap } from './trackmap';
import { Lag, OneEuro, Speed, Trigger } from './chops';
import { Choreographer } from './choreo';
import { writeShapes, writeSwarm } from './swarm';

export type Geometry = 'square' | 'circle' | 'free';

// Symmetry order suggested by the interval between the two strongest pitch classes (unison .. major 7th).
// Loosely follows two-frequency Faraday forcing, where simple ratios give low-order lattices and
// "richer" ratios give quasipatterns (e.g. 4:5 forcing -> 12-fold, Edwards & Fauve 1993).
const SYM_BY_INTERVAL = [6, 7, 9, 10, 12, 8, 7, 6, 10, 10, 9, 7];

export const PALETTES: Record<string, number[][]> = {
  cymascope: [[0.55, 0.65, 0.8], [0.35, 0.3, 0.25], [1, 1, 1], [0.0, 0.05, 0.1]],
  neon: [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [1, 1, 1], [0.0, 0.33, 0.67]],
  ember: [[0.6, 0.4, 0.25], [0.45, 0.35, 0.25], [1, 0.9, 0.7], [0.0, 0.1, 0.25]],
  aurora: [[0.4, 0.6, 0.55], [0.4, 0.4, 0.45], [1, 1, 1], [0.3, 0.5, 0.75]],
  deep: [[0.45, 0.3, 0.6], [0.45, 0.35, 0.4], [1, 1, 1], [0.6, 0.75, 0.9]],
};

interface Mode4 { p: number; q: number; amp: number; kind: number }

const env = (cur: number, target: number, dt: number, atk: number, rel: number) =>
  cur + (target - cur) * (1 - Math.exp(-dt / (target > cur ? atk : rel)));

export class Director {
  // user-facing settings
  plateF0 = 2.5; // square plate: f = f0 (m² + n²)
  circleF0 = 0.4; // circular plate: f = f0 j_ns²
  intensity = 0.6;
  palette = 'auto';
  variant = 0;
  geometry: Geometry = 'square';
  autoScenes = true;
  /** physical Kirchhoff plate (forced modal response) instead of the single-mode classic patterns */
  physicalPlate = true;
  /** set per look by the app: the physical plate applies to the looks that show a vibrating plate */
  plateLook = false;
  plate: PlateModel | null = null;
  /** palette the current visual mode looks best in, used by 'auto' when the ML mood is not decisive */
  modePalette = 'cymascope';
  // state
  private zeros = besselZeros(16, 10, 60);
  private t = 0;
  private level = 0;
  bass = 0; private mid = 0; private high = 0; private sub = 0; private air = 0;
  kick = 0; private snare = 0; private hat = 0; private flux = 0;
  private beatPulse = 0;
  flow = 0;
  private ch = {
    level: new OneEuro(2.5, 0.8), sub: new OneEuro(3, 1.2), bass: new OneEuro(3, 1.2), mid: new OneEuro(3, 1),
    high: new OneEuro(4, 1), air: new OneEuro(4, 1), flux: new OneEuro(6, 1.5),
    kick: new Trigger(0.004, 0.16, 0, 0.1), snare: new Trigger(0.004, 0.12, 0, 0.08), hat: new Trigger(0.002, 0.05, 0, 0.04),
    beat: new Trigger(0.008, 0.2, 0, 0.12), zoom: new Lag(0.03, 0.35), flow: new Speed(),
  };
  drop = 0;
  build = 0;
  private hue = 0;
  private hueTarget = 0;
  private sat = 0.7;
  private rot = 0;
  private rotDir = 1;
  private zoom = 1;
  private sym = 6;
  private symHeld = 6;
  private symSince = 0;
  private modes: Mode4[] = [{ p: 3, q: 2, amp: 1, kind: 0 }, { p: 0, q: 0, amp: 0, kind: 0 }, { p: 0, q: 0, amp: 0, kind: 0 }];
  private prevModes: Mode4[] = this.modes.map((m) => ({ ...m }));
  private blend = 1;
  private lastPitch = 0;
  private pal: number[][] = PALETTES.cymascope.map((v) => [...v]);
  private lastSection = -1;
  private beatCount = 0;
  sceneChange = false; // set for one frame when the director wants the next scene
  modeChanged = false;
  private physHz = 0;
  // tempo lock for the sand and water figures: a new figure may only land on the beat grid, every 1, 2 or 4 beats
  // depending on tempo and energy; figGate counts the open gates
  private beatTick = 0;
  private gateTick = -1;
  private gateT = 0;
  private waveT = 0;
  private barCount = 0;
  figGate = 0; // sand: grains need ~1.2 s to gather, so its grid is never finer than that
  waveGate = 0; // water: standing waves form in ~0.3 s, so it may follow every beat
  /** 0 = slow, calm flow .. 1 = fast, driving (arousal with tempo) */
  pace = 0.4;
  /** beats per figure change currently in use (inspector) */
  figBeats = 2; // set for one frame when the plate mode set changed
  kickHit = 0; // strength of a kick this frame (for water drops)
  trackMap: TrackMap | null = null;
  mlTags: Record<string, number> | null = null;
  readonly log = new Float32Array(N_LOG);
  /** per-band accents: how far each log band jumps above its own recent level (0..1), the small musical events */
  readonly accent = new Float32Array(N_LOG);
  private logSlow = new Float32Array(N_LOG);
  /** running counts of snare and hat hits (the swarm uses them for flips and twinkles) */
  snareCount = 0;
  hatCount = 0;
  readonly chroma = new Float32Array(12);
  bpm = 0;
  keyName = '';

  /** human-readable description of the dominant plate mode */
  get modeLabel(): string {
    const m = this.modes[0];
    if (m.amp <= 0.01) return '–';
    if (m.kind === 4 && this.plate) {
      const i = this.plate.info;
      return `Kirchhoff plate · λ ${i.lambda.toFixed(1)}${i.folded ? ` (−${i.folded} oct)` : ''} · nearest mode λ ${i.nearest.toFixed(1)} · ${this.plate.activeModes} modes`;
    }
    if (m.kind === 0 || m.kind === 1) return `square (${m.p}, ${m.q}) ${m.kind ? 'sym' : 'antisym'}`;
    if (m.kind === 2) return `circular n=${m.p}, j=${m.q.toFixed(1)}`;
    return `Faraday ${m.p} waves, k=${m.q.toFixed(1)}`;
  }

  update(f: Float32Array, dt: number, mediaTime: number | null, out: Float32Array, res: [number, number]): void {
    this.t += dt;
    this.sceneChange = false;
    this.modeChanged = false;
    const B = F.BANDS;
    // TD-style control chain: continuous channels through One Euro filters (low jitter when steady, low lag
    // when moving), onsets through ADSR triggers, energy integrated by Speed operators into motion phases.
    const ch = this.ch;
    this.level = ch.level.cook(f[F.LEVEL], dt);
    this.sub = ch.sub.cook(f[B], dt);
    this.bass = ch.bass.cook(Math.max(f[B], f[B + 1]), dt);
    this.mid = ch.mid.cook(0.5 * (f[B + 2] + f[B + 3]), dt);
    this.high = ch.high.cook(f[B + 4], dt);
    this.air = ch.air.cook(f[B + 5], dt);
    this.flux = ch.flux.cook(f[F.FLUX], dt);
    this.kickHit = f[F.KICK_HIT] ? Math.max(0.3, f[F.KICK]) : 0;
    if (this.kickHit) ch.kick.fire(this.kickHit);
    this.snareHit = f[F.SNARE_HIT] ? Math.max(0.3, f[F.SNARE]) : 0;
    if (f[F.SNARE_HIT]) { ch.snare.fire(Math.max(0.3, f[F.SNARE])); this.snareAge = 0; }
    if (f[F.HAT_HIT]) { ch.hat.fire(Math.max(0.2, f[F.HAT])); this.hatAge = 0; }
    if (this.kickHit) this.kickAge = 0;
    this.kick = ch.kick.cook(dt);
    this.snare = ch.snare.cook(dt);
    this.hat = ch.hat.cook(dt);
    for (let i = 0; i < N_LOG; i++) {
      const v = f[F.LOG32 + i];
      this.log[i] = env(this.log[i], v, dt, 0.02, 0.15);
      this.logSlow[i] = env(this.logSlow[i], v, dt, 0.25, 0.25);
      this.accent[i] = env(this.accent[i], Math.min(1, Math.max(0, (v - this.logSlow[i]) * 3)), dt, 0.008, 0.12);
    }
    if (f[F.SNARE_HIT]) this.snareCount++;
    if (f[F.HAT_HIT]) this.hatCount++;
    this.hatHit = f[F.HAT_HIT] ? Math.max(0.2, f[F.HAT]) : 0;
    for (let i = 0; i < 12; i++) this.chroma[i] = env(this.chroma[i], f[F.CHROMA + i], dt, 0.05, 0.3);

    // ---- beat: grid from the TrackMap when available, else the live PLL ----
    let phase = f[F.BEAT_PHASE];
    let conf = f[F.BEAT_CONF];
    this.bpm = f[F.BPM];
    const map = this.trackMap;
    if (map && mediaTime !== null) {
      const bp = beatPhaseAt(map, mediaTime);
      if (bp) {
        if (bp.index !== this.beatCount) {
          this.beatCount = bp.index;
          this.ch.beat.fire(bp.downbeat ? 1.0 : 0.7);
          this.beatAge = 0;
          this.beatTick++;
          if (bp.downbeat) this.barBeat = 0; else this.barBeat++;
        }
        phase = bp.phase;
        conf = 1;
        this.bpm = map.bpm;
      }
    } else if (f[F.BEAT_HIT] && conf > 0.25) {
      this.ch.beat.fire(0.5 + 0.5 * conf);
      this.beatAge = 0;
      this.beatTick++;
      this.barBeat++;
    }
    this.beatPulse = this.ch.beat.cook(dt);

    // ---- structure: sections, build-ups, drops ----
    if (map && mediaTime !== null && map.sections.length) {
      const si = sectionAt(map, mediaTime);
      const s = map.sections[si];
      const next = map.sections[si + 1];
      if (si !== this.lastSection) {
        if (this.lastSection >= 0) {
          const prevE = map.sections[this.lastSection]?.energy ?? s.energy;
          if (s.energy - prevE > 0.18) this.drop = 1;
          this.sceneChange = true;
        }
        this.lastSection = si;
      }
      if (next && next.energy - s.energy > 0.15) {
        const tt = next.start - mediaTime;
        this.build = env(this.build, Math.max(0, 1 - tt / 8), dt, 0.2, 0.5);
      } else this.build = env(this.build, 0, dt, 0.2, 0.5);
    } else {
      this.build = env(this.build, 0, dt, 0.2, 0.5);
      if (f[F.NOVELTY_HIT]) {
        this.sceneChange = true;
        if (this.level > 0.6) this.drop = 0.8;
      }
    }
    this.drop *= Math.exp(-dt / 0.6);

    // ---- harmony -> hue (key on the circle of fifths), tonalness -> saturation ----
    if (f[F.KEY_CONF] > 0.05) {
      const fifths = ((f[F.KEY] * 7) % 12) / 12;
      this.hueTarget = fifths + (f[F.MODE] ? 0 : 0.08);
    }
    let dh = this.hueTarget - this.hue;
    dh -= Math.round(dh);
    this.hue += dh * (1 - Math.exp(-dt / 3));
    this.hue += dt * 0.004;
    const tonal = 1 - Math.min(1, f[F.FLATNESS] * 2.5);
    this.sat = env(this.sat, 0.35 + 0.65 * tonal, dt, 0.5, 1.5);

    // ---- symmetry order, held for at least 2.5 s ----
    const symT = SYM_BY_INTERVAL[f[F.INTERVAL] | 0];
    if (symT !== this.symHeld) {
      this.symHeld = symT;
      this.symSince = this.t;
    } else if (this.t - this.symSince > 2.5 && symT !== this.sym && this.choreo.beats % 4 < 0.2) {
      // symmetry changes land on a bar line, like a new figure in a dance
      this.sym = symT;
    }

    // ---- physics: dominant peaks -> plate eigenmodes ----
    this.updateModes(f, dt);

    // ---- motion ----
    if (this.sceneChange) this.rotDir = -this.rotDir;
    // dance: tempo-locked, eased moves at 1/4..2 per beat chosen from the mood (see choreo.ts)
    const c = this.choreo;
    c.update({ dt, phase, bpm: this.bpm, conf, level: this.level, flux: this.flux, build: this.build, drop: this.drop,
      major: !!f[F.MODE], tags: this.mlTags, sectionChange: this.sceneChange });
    this.rot += dt * this.rotDir * (0.012 + 0.03 * this.level) + dt * f[F.BALANCE] * 0.1; // slow drift
    // turn steps: half a kaleidoscope segment per step, so each step lands on a new symmetric pose
    this.rotTurn += (c.turn - this.lastTurn) * (Math.PI / Math.max(3, this.sym)) * c.groove * c.turnDir;
    this.lastTurn = c.turn;
    const zoomT = 1 + 0.08 * c.groove * c.bounce * (0.4 + c.arousal) + 0.04 * c.lift + 0.12 * this.build + 0.08 * this.drop;
    this.zoom = this.ch.zoom.cook(zoomT, dt);
    // Speed CHOP: musical energy sets how fast the visuals flow; the bounce gives it a pulse on every move
    this.flow = this.ch.flow.cook(0.2 + 1.1 * this.level + 0.7 * c.bounce * c.groove + 0.8 * this.build + 2.0 * this.drop, dt);

    // ---- palette ----
    const fam = this.palette === 'auto' ? this.autoPalette() : this.palette;
    const target = PALETTES[fam] ?? PALETTES.neon;
    const a = 1 - Math.exp(-dt / 2);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 3; j++) this.pal[i][j] += (target[i][j] - this.pal[i][j]) * a;

    const names = ['C', 'C♯', 'D', 'E♭', 'E', 'F', 'F♯', 'G', 'A♭', 'A', 'B♭', 'B'];
    this.keyName = f[F.KEY_CONF] > 0.05 ? `${names[f[F.KEY] | 0]} ${f[F.MODE] ? 'major' : 'minor'}` : '-';

    // ---- write uniforms ----
    const w = (slot: number, x: number, y: number, z: number, v: number) => {
      out[slot * 4] = x; out[slot * 4 + 1] = y; out[slot * 4 + 2] = z; out[slot * 4 + 3] = v;
    };
    w(U.A, res[0], res[1], this.t, dt);
    w(U.B, this.level, this.bass, this.mid, this.high);
    w(U.C, this.kick, this.snare, this.hat, this.flux);
    w(U.D, phase, this.beatPulse, this.bpm, f[F.NOVELTY]);
    w(U.E, this.hue, this.sat, Math.min(1, f[F.CENTROID] / 5000), f[F.FLATNESS]);
    w(U.F, f[F.WIDTH], f[F.BALANCE], f[F.CONSONANCE], this.intensity);
    this.blend = Math.min(1, this.blend + dt / (0.12 + 0.3 * (1 - this.flux)));
    for (let i = 0; i < 3; i++) {
      const m = this.modes[i], pm = this.prevModes[i];
      w(U.M0 + i, m.p, m.q, m.amp, m.kind);
      w(U.PM0 + i, pm.p, pm.q, pm.amp, pm.kind);
    }
    w(U.G, this.sym, this.geometry === 'circle' ? 1 : 0, this.drop, this.build);
    w(U.PAL_A, this.pal[0][0], this.pal[0][1], this.pal[0][2], 0);
    w(U.PAL_B, this.pal[1][0], this.pal[1][1], this.pal[1][2], 0);
    w(U.PAL_C, this.pal[2][0], this.pal[2][1], this.pal[2][2], 0);
    w(U.PAL_D, this.pal[3][0], this.pal[3][1], this.pal[3][2], 0);
    w(U.H, this.sub, 0.5 * (f[B + 2] || 0), f[B + 4], this.air);
    w(U.K, this.rot + this.rotTurn, this.zoom, 0.3 + this.flux * 0.5 + this.build, Math.min(2, 0.4 * c.bounce * c.groove + 0.3 * this.kick + this.drop * 2));
    w(U.L, this.blend, this.variant, Math.random(), 0);
    w(U.N, this.flow, 0, 0, Math.min(1, f[F.CENTROID] / 5000));
    for (const k of ['kickAge', 'snareAge', 'hatAge', 'beatAge'] as const) this[k] = Math.min(10, this[k] + dt);
    w(U.R, this.kickAge, this.snareAge, this.hatAge, this.beatAge);
    // pitch hue: the tracked dominant pitch class on the circle of fifths (related notes get related colours)
    const hp = this.heldPeaks[0]?.hz ?? 0;
    if (hp > 0) {
      const pc = ((Math.round(12 * Math.log2(hp / 440)) % 12) + 12 + 9) % 12; // 0 = C
      let d = (pc * 7 % 12) / 12 - this.pitchHue;
      d -= Math.round(d);
      this.pitchHue = (this.pitchHue + d * (1 - Math.exp(-dt / 0.25)) + 1) % 1;
    }
    this.tonal = env(this.tonal, hp > 0 ? 1 - Math.min(1, f[F.FLATNESS] * 2.5) : 0, dt, 0.1, 0.6);
    const bar = (Math.max(0, this.barBeat) % 4 + Math.min(1, Math.max(0, phase))) / 4;
    w(U.S, this.pitchHue, this.tonal, Math.max(this.kick, 0.8 * this.snare), bar);
    w(U.DANCE, c.bounce * c.groove, c.sway * c.groove, c.lift, c.rate);
    w(U.MOOD, c.arousal, c.valence, c.groove, c.beats);
    {
      // physics for the sand and the water dish: driving frequency, plate acceleration (physical plate: its
      // resonant response; classic mapping: loudness), and the grain hop scale. A grain leaves the plate with
      // v ~ a / w, so its hop ~ v^2 / g falls as 1 / f^2: bass notes make the sand fly, high notes make it shiver.
      const pl = this.plate;
      const phys = this.physicalPlate && pl?.ready && this.modes[0].kind === 4;
      const hz = phys ? pl!.domHz : this.lastPitch;
      if (hz > 0) this.physHz = hz;
      // flow: arousal blended with tempo (60 bpm -> 0, 160 bpm -> 1)
      const tempo = this.bpm > 40 ? Math.min(1, Math.max(0, (this.bpm - 60) / 100)) : 0.4;
      this.pace = env(this.pace, 0.55 * c.arousal + 0.45 * tempo, dt, 1.5, 3);
      // target time between figures: ~2.6 s for a slow ballad down to ~0.5 s for fast dance music, snapped to the
      // beat grid (1, 2 or 4 beats; 4 = once a bar, landing on the downbeat)
      // slow music: a figure per bar or two; fast music: per beat or two (never faster than the medium can form one)
      const interval = 3.4 - 2.6 * this.pace;
      const beatsFor = (secs: number): number => {
        // smallest musical grid (1, 2, 4 or 8 beats) that lasts at least ~secs
        const raw = (secs * this.bpm) / 60;
        for (const nb of [1, 2, 4]) if (nb >= raw * 0.9) return nb;
        return 8;
      };
      const onGrid = (nb: number, bb: number): boolean => nb === 1 || bb % nb === 0;
      this.gateT += dt;
      this.waveT += dt;
      if (this.bpm > 40 && this.beatAge < (60 / this.bpm) * 1.5) {
        const nbS = beatsFor(Math.max(1.2, interval));
        const nbW = beatsFor(Math.max(0.4, interval * 0.75));
        this.figBeats = nbS;
        if (this.beatTick !== this.gateTick) {
          this.gateTick = this.beatTick;
          // position in a two-bar phrase (bar beats 0-3, plus 4 on odd bars) so 8-beat figures start on a downbeat
          const b4 = Math.max(0, this.barBeat) % 4;
          if (b4 === 0) this.barCount++;
          const bb = b4 + 4 * (this.barCount % 2);
          if (onGrid(nbS, bb)) { this.figGate++; this.gateT = 0; }
          if (onGrid(nbW, bb)) { this.waveGate++; this.waveT = 0; }
        }
      } else {
        // no beat: time grid
        if (this.gateT >= Math.max(1.2, interval)) { this.figGate++; this.gateT = 0; }
        if (this.waveT >= Math.max(0.4, interval * 0.75)) { this.waveGate++; this.waveT = 0; }
      }
      // shaking follows the groove: each beat accents the shaker (punchy in fast, energetic music, nearly steady in
      // slow music), build-ups raise it, drops spike it
      const accent = 0.15 + 0.85 * this.pace * this.pace;
      const shake = (0.8 + 0.4 * this.pace) * (1 + accent * this.beatPulse) * (1 + 0.3 * this.build + 0.5 * this.drop);
      const acc = (phys ? pl!.accel : 0.6 + 0.8 * this.level) * shake;
      const hop = this.physHz > 0 ? Math.min(2.5, Math.max(0.3, (220 / this.physHz) ** 2)) : 1;
      w(U.PHYS, this.physHz, acc, hop, this.waveGate);
    }
    w(U.SHAPE, c.shapeA, c.shapeB, c.morph * c.morph * (3 - 2 * c.morph), 0);
    writeSwarm(out, U.SWARM * 4, U.MEMBER * 4, c, this.rot + this.rotTurn, this);
    writeShapes(out, U.SOLIDS * 4, c.shapeA, c.shapeB);
    for (let i = 0; i < 8; i++) w(U.LOG + i, this.log[i * 4], this.log[i * 4 + 1], this.log[i * 4 + 2], this.log[i * 4 + 3]);
    for (let i = 0; i < 3; i++) w(U.CHROMA + i, this.chroma[i * 4], this.chroma[i * 4 + 1], this.chroma[i * 4 + 2], this.chroma[i * 4 + 3]);
  }

  private autoPalette(): string {
    const m = this.mlTags;
    if (m) {
      const agg = (m.aggressive ?? 0) + (m.party ?? 0) * 0.7;
      const relaxed = m.relaxed ?? 0;
      const sad = m.sad ?? 0;
      const happy = m.happy ?? 0;
      const best = Math.max(agg, relaxed, sad, happy);
      if (best === agg && agg > 0.4) return 'neon';
      if (best === sad && sad > 0.4) return 'deep';
      if (best === happy && happy > 0.4) return 'aurora';
      if (best === relaxed) return 'cymascope';
    }
    if (this.level > 0.8 && this.flux > 0.45 && this.modePalette !== 'cymascope') return 'neon';
    return this.modePalette;
  }

  /** square plate: m² + n² ≈ f / f0 (octave-folded into a drawable range) */
  private squareMode(f: number): { p: number; q: number } {
    let S = f / this.plateF0;
    while (S > 220) S /= 2;
    while (S < 5) S *= 2;
    let best = { p: 2, q: 1 }, bestE = Infinity;
    for (let m = 1; m <= 16; m++) {
      for (let n = 0; n < m; n++) {
        const e = Math.abs(m * m + n * n - S);
        if (e < bestE) { bestE = e; best = { p: m, q: n }; }
      }
    }
    return best;
  }

  /** circular plate: j_ns² ≈ f / f0; among near-degenerate modes (within 3 %) prefer n near the harmonic symmetry */
  private circleMode(f: number): { p: number; q: number } {
    let lam = Math.sqrt(f / this.circleF0);
    while (lam > 42) lam /= Math.SQRT2;
    while (lam < 6) lam *= Math.SQRT2;
    const cands: { n: number; j: number; e: number }[] = [];
    this.zeros.forEach((zs, n) => zs.forEach((j) => cands.push({ n, j, e: Math.abs(j - lam) / lam })));
    cands.sort((a, b) => a.e - b.e);
    const tol = cands[0].e + 0.03;
    const near = cands.filter((c) => c.e <= tol);
    near.sort((a, b) => Math.abs(a.n - this.sym) - Math.abs(b.n - this.sym));
    return { p: near[0].n, q: near[0].j };
  }

  // Partial tracker for the physical plate. A plate driven by a drum hit rings in all modes for a moment and
  // settles back; only a sustained pitch builds a standing figure. So the plate follows partials that have held
  // their pitch (within 0.6 semitone) for 60 ms, or 220 ms for low partials right after a kick (kick drums are
  // pitch sweeps with a 40-80 Hz tail). Between notes, during drum hits, the last sustained set keeps driving.
  private partials: { hz: number; amp: number; age: number; gap: number }[] = [];
  private heldPeaks: { hz: number; amp: number }[] = [];
  private sinceKick = 9;
  snareHit = 0;
  hatHit = 0;
  kickAge = 10; snareAge = 10; hatAge = 10; beatAge = 10;
  private barBeat = -1;
  private rotTurn = 0;
  private lastTurn = 0;
  readonly choreo = new Choreographer();
  pitchHue = 0;
  tonal = 0;
  private trackPartials(f: Float32Array, dt: number): { hz: number; amp: number }[] {
    const ps = this.partials;
    this.sinceKick = f[F.KICK] > 0.35 || f[F.KICK_HIT] > 0.5 ? 0 : this.sinceKick + dt;
    for (const p of ps) p.gap += dt;
    let any = false;
    for (let i = 0; i < 3; i++) {
      const hz = f[F.P1_HZ + i * 2], amp = f[F.P1_A + i * 2];
      if (!(hz > 0) || amp <= 0.02) continue;
      any = true;
      let best: (typeof ps)[number] | null = null, bd = 0.6;
      for (const p of ps) { const d = Math.abs(12 * Math.log2(hz / p.hz)); if (d < bd) { bd = d; best = p; } }
      if (best) {
        best.hz += (hz - best.hz) * 0.5;
        best.amp += (amp - best.amp) * Math.min(1, dt / 0.05);
        if (best.gap > 0) best.age += best.gap;
        best.gap = 0;
      } else ps.push({ hz, amp, age: 0, gap: 0 });
    }
    this.partials = ps.filter((p) => p.gap < 0.12);
    if (!any) { this.heldPeaks = []; return []; } // silence: the plate rings down
    const live = this.partials.filter((p) => p.gap < 0.05 && p.age >= (p.hz < 160 && this.sinceKick < 0.35 ? 0.22 : 0.06));
    // the bass sits on the plate's first few modes (sparse figures); when melody or chords are present they lead
    const hasHigh = live.some((p) => p.hz >= 110);
    const w = (p: { hz: number; amp: number }) => p.amp * (hasHigh && p.hz < 110 ? 0.45 : 1);
    const ok = live.sort((a, b) => w(b) - w(a)).slice(0, 3);
    if (ok.length) {
      const a0 = w(ok[0]);
      this.heldPeaks = ok.map((p) => ({ hz: p.hz, amp: w(p) / a0 }));
    }
    return this.heldPeaks;
  }

  private modesGeo: Geometry | null = null;
  private modesVariant = -1;

  private updateModes(f: Float32Array, dt: number): void {
    const plate = this.plate;
    const peaks = this.trackPartials(f, dt);
    if (this.physicalPlate && this.plateLook && plate?.ready && this.geometry !== 'free') {
      plate.setGeometry(this.geometry === 'circle' ? 'circle' : 'square');
      plate.update(peaks, dt, this.figGate, this.pace);
      if (this.modes[0].kind !== 4) {
        this.prevModes = this.modes.map((m) => ({ ...m }));
        this.blend = 0;
        this.modes = [{ p: 0, q: 0, amp: 1, kind: 4 }, { p: 0, q: 0, amp: 0, kind: 0 }, { p: 0, q: 0, amp: 0, kind: 0 }];
      }
      // no re-sprinkling: the sand already on the plate migrates to the new figure, as on a real plate
      return;
    }
    if (this.modes[0].kind === 4) {
      // leaving the physical plate: fall back to the classic mapping on the next pitch
      this.prevModes = this.modes.map((m) => ({ ...m }));
      this.blend = 0;
      this.modes = [{ p: 3, q: 2, amp: 1, kind: 0 }, { p: 0, q: 0, amp: 0, kind: 0 }, { p: 0, q: 0, amp: 0, kind: 0 }];
      this.lastPitch = 0;
    }
    if (this.geometry !== this.modesGeo || this.variant !== this.modesVariant) {
      // plate shape changed: re-derive the eigenmodes from the current spectrum right away
      this.modesGeo = this.geometry;
      this.modesVariant = this.variant;
      this.lastPitch = 0;
    }
    // classic mapping, driven by the same sustained partials (a kick's pitch sweep never re-shapes the pattern)
    const p1 = peaks.length ? peaks[0].hz : 0;
    if (p1 <= 0) {
      for (const m of this.modes) m.amp *= Math.exp(-dt / 1.5);
      return;
    }
    const semis = this.lastPitch > 0 ? Math.abs(12 * Math.log2(p1 / this.lastPitch)) : 99;
    if (semis < 0.7) {
      for (let i = 0; i < 3; i++) this.modes[i].amp = env(this.modes[i].amp, peaks[i]?.amp ?? 0, dt, 0.05, 0.6);
      return;
    }
    this.lastPitch = p1;
    this.prevModes = this.modes.map((m) => ({ ...m }));
    this.blend = 0;
    this.modeChanged = true;
    const geo = this.geometry;
    for (let i = 0; i < 3; i++) {
      const hz = peaks[i]?.hz ?? 0;
      const amp = peaks[i]?.amp ?? 0;
      if (hz <= 0) { this.modes[i] = { p: 0, q: 0, amp: 0, kind: 0 }; continue; }
      if (geo === 'square') {
        const m = this.squareMode(hz);
        this.modes[i] = { ...m, amp, kind: f[F.CONSONANCE] > 0.6 ? 1 : 0 };
      } else {
        const c = this.circleMode(hz);
        // variant 1+ on circular geometries uses Faraday quasipatterns for the secondary peaks
        if (this.variant >= 1 && i > 0) this.modes[i] = { p: Math.max(2, Math.round(this.sym / 2)), q: c.q, amp: amp * 0.8, kind: 3 };
        else this.modes[i] = { ...c, amp, kind: 2 };
      }
    }
  }
}
