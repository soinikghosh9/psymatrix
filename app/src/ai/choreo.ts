// Choreographer: turns the beat grid and the song's mood into smooth, tempo-locked dance moves.
//
// A phase-locked oscillator runs at the tempo and is pulled gently toward the measured beat phase, so the moves
// stay on the beat but never jump when the tracker jitters. Moves happen at a rate of 1/4, 1/2, 1 or 2 per beat,
// picked from the energy and mood and changed only on a bar line (like a dancer switching from half-time to
// double-time). Every move curve is smooth (C1 or better): bounce peaks on the beat, sway alternates sides,
// turn steps ease from one pose to the next. Shapes (for the geometry looks) change on phrase boundaries.

export type Mood = { arousal: number; valence: number };

const RATES = [0.25, 0.5, 1, 2];
const smoother = (x: number) => x * x * x * (x * (x * 6 - 15) + 10);

export class Choreographer {
  /** continuous beat count of the internal oscillator */
  beats = 0;
  bpm = 110;
  /** moves per beat */
  rate = 1;
  private rateIdx = 2;
  private xOff = 0;
  private lastBar = -1;
  private lastPhrase = -1;
  private locked = 0;
  arousal = 0.4;
  valence = 0.5;
  private levelSlow = 0;
  private fluxSlow = 0;
  private elapsed = 0;
  private levelLong = 0.5;
  private fluxLong = 0.3;
  /** energy relative to this song's own running average (0.5 = typical for the song); sets the move rate */
  drive = 0.5;
  /** continuous move count (beats x rate) */
  moves = 0;
  // collective formation of the swarm (geometry look): A -> B over one bar
  formA = 0;
  formB = 0;
  formMorph = 1;
  private formIdx = 0;
  // outputs
  bounce = 0; // 0..1, peaks on each move
  sway = 0; // -1..1, alternates every move
  lift = 0; // 0..1, slow 4-bar swell
  turn = 0; // pose index, eased between integers
  groove = 0; // how big the moves are (0..1)
  turnDir = 1;
  // shapes
  shapeA = 4;
  shapeB = 4;
  morph = 1;
  private shapeIdx = 0;

  update(o: {
    dt: number; phase: number; bpm: number; conf: number; level: number; flux: number;
    build: number; drop: number; major: boolean; tags: Record<string, number> | null; sectionChange: boolean;
  }): void {
    const dt = Math.min(o.dt, 0.1);
    if (o.bpm > 40 && o.bpm < 220) this.bpm += (o.bpm - this.bpm) * Math.min(1, dt * 2);
    // phase-locked oscillator: advance at tempo, nudge toward the measured phase (wrapped error, ~0.5 s time constant)
    this.beats += (dt * this.bpm) / 60;
    this.locked += ((o.conf > 0.25 ? 1 : 0) - this.locked) * Math.min(1, dt * 1.5);
    if (o.conf > 0.25 && o.phase >= 0) {
      let err = o.phase - (this.beats - Math.floor(this.beats));
      err -= Math.round(err);
      this.beats += err * Math.min(1, dt * 2.5);
    }

    // mood: arousal from loudness and onset density over a few seconds (plus the ML tags when the sidecar runs),
    // valence from major/minor and the tags
    const a = 1 - Math.exp(-dt / 3);
    this.levelSlow += (o.level - this.levelSlow) * a;
    this.fluxSlow += (o.flux - this.fluxSlow) * a;
    const t = o.tags;
    let ar = 0.55 * this.levelSlow + 0.6 * this.fluxSlow + 0.5 * o.build + 0.6 * o.drop;
    let va = o.major ? 0.62 : 0.38;
    if (t) {
      ar += 0.3 * ((t.aggressive ?? 0) + (t.party ?? 0)) - 0.25 * (t.relaxed ?? 0);
      va += 0.3 * (t.happy ?? 0) - 0.3 * (t.sad ?? 0);
    }
    this.arousal += (Math.min(1, Math.max(0, ar)) - this.arousal) * Math.min(1, dt / 1.5);
    // the input loudness is auto-levelled, so absolute energy says little; compare with a 30 s average instead
    // the average warms up fast (it starts from a guess), then settles to a 30 s window
    this.elapsed += dt;
    const L = 1 - Math.exp(-dt / Math.min(30, 2 + this.elapsed));
    this.levelLong += (o.level - this.levelLong) * L;
    this.fluxLong += (o.flux - this.fluxLong) * L;
    const dr = 0.5 + 1.6 * (this.levelSlow - this.levelLong) + 1.2 * (this.fluxSlow - this.fluxLong) + 0.45 * o.build + 0.6 * o.drop;
    this.drive += (Math.min(1, Math.max(0, dr)) - this.drive) * Math.min(1, dt / 1.0);
    this.valence += (Math.min(1, Math.max(0, va)) - this.valence) * Math.min(1, dt / 3);

    // bar line (4/4): choose the move rate, with hysteresis; at most ~2.7 moves per second
    const bar = Math.floor(this.beats / 4);
    if (bar !== this.lastBar) {
      this.lastBar = bar;
      // one move per beat for a typical passage; half-time when it thins out, double-time only when it lifts
      // clearly above the song's own average (build-ups, drops, choruses); faster tempos dance less often
      const e = this.drive + 0.1 * (this.valence - 0.5) - 0.002 * Math.max(0, this.bpm - 120);
      const up = [0.2, 0.36, 0.74], down = [0.14, 0.3, 0.62];
      let i = this.rateIdx;
      while (i < 3 && e > up[i]) i++;
      while (i > 0 && e < down[i - 1]) i--;
      // above ~2.7 moves per second the motion reads as jitter, so fast songs get bigger, sharper moves instead
      while (i > 0 && (RATES[i] * this.bpm) / 60 > 2.7) i--;
      if (this.locked < 0.5) i = Math.min(i, 1); // no confident beat: slow, floating moves only
      if (i !== this.rateIdx) {
        // keep the move count continuous (and on the grid) across the rate change
        this.xOff += Math.round((this.rate - RATES[i]) * this.beats);
        this.rateIdx = i;
        this.rate = RATES[i];
      }
      // phrase (8 bars) or new section: next shape
      const phrase = Math.floor(bar / 8);
      if ((phrase !== this.lastPhrase && this.lastPhrase >= 0) || o.sectionChange) this.nextShape();
      // every 4 bars (or on a new section) the swarm flies into a new formation
      if ((bar % 4 === 0 && this.lastPhrase >= 0) || o.sectionChange) this.nextForm();
      if (o.sectionChange) this.turnDir = -this.turnDir;
      this.lastPhrase = phrase;
    }
    // shape morph eases over one bar
    this.morph = Math.min(1, this.morph + (dt * this.bpm) / 60 / 4);
    this.formMorph = Math.min(1, this.formMorph + (dt * this.bpm) / 60 / 4);

    // moves (x counts moves; the rate only changes on bar lines, where x is continuous for all rates <= 1 per beat)
    const x = this.beats * this.rate + this.xOff;
    this.moves = x;
    const ph = x - Math.floor(x);
    // sharper bounce when the music is intense (or lifts above the song's average), a pure sine when calm
    const k = 1 + 2 * this.arousal + 2.5 * Math.max(0, this.drive - 0.5);
    this.bounce = Math.pow(0.5 + 0.5 * Math.cos(2 * Math.PI * ph), k);
    this.sway = Math.sin(Math.PI * x);
    this.lift = 0.5 - 0.5 * Math.cos((2 * Math.PI * this.beats) / 16);
    // a turn every two moves, eased over the first 70 % of the move (a step, then a hold)
    const tx = x / 2;
    const tp = tx - Math.floor(tx);
    this.turn = Math.floor(tx) + smoother(Math.min(1, tp / 0.7));
    const g = (0.25 + 0.75 * Math.min(1, o.level * 1.2)) * (0.4 + 0.6 * this.locked) * (0.8 + 0.5 * this.drive);
    this.groove += (g - this.groove) * Math.min(1, dt / 0.4);
  }

  private nextForm(): void {
    // 0 sphere, 1 ring, 2 double helix, 3 twin rings, 4 lattice, 5 flower; calm songs favour the open forms
    const calm = [0, 1, 5, 3], hot = [2, 4, 3, 0];
    const list = this.drive > 0.55 ? hot : calm;
    this.formIdx = (this.formIdx + 1) % list.length;
    const next = list[this.formIdx];
    if (next === this.formB) return;
    this.formA = this.formMorph >= 1 ? this.formB : this.formA;
    this.formB = next;
    this.formMorph = 0;
  }

  private nextShape(): void {
    // calm music walks the smooth solids, energetic music the spiky ones
    const calm = [4, 3, 6, 1], hot = [5, 2, 0, 7];
    const list = this.drive > 0.55 ? hot : calm;
    this.shapeIdx = (this.shapeIdx + 1) % list.length;
    const next = list[this.shapeIdx];
    if (next === this.shapeB) return;
    this.shapeA = this.morph >= 1 ? this.shapeB : this.shapeA;
    this.shapeB = next;
    this.morph = 0;
  }
}
