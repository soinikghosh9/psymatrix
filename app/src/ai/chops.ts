// Control-signal operators modelled on TouchDesigner CHOPs. Each is a tiny stateful filter cooked once per video
// frame with the real frame time, so behaviour is independent of frame rate (TD's time slicing serves the same goal).
//
//   TD operator        here          used for
//   Lag CHOP           Lag           separate attack / release smoothing
//   Filter CHOP (1€)   OneEuro       continuous channels: low jitter when steady, low lag when moving fast
//   Trigger CHOP       Trigger       ADSR envelope fired by onsets / beats (attack, peak, decay, sustain, release)
//   Speed CHOP         Speed         integrates a rate into a phase, so energy changes speed, never jumps position
//   Analyze/Limit      Normalize     running-max normalisation with slow decay (auto range)
//   Slope CHOP         Slope         first derivative (rising energy -> build-ups)

export class Lag {
  v = 0;
  constructor(public attack: number, public release: number) {}
  cook(x: number, dt: number): number {
    const tau = x > this.v ? this.attack : this.release;
    this.v += (x - this.v) * (tau <= 0 ? 1 : 1 - Math.exp(-dt / tau));
    return this.v;
  }
}

/** One Euro filter (Casiez, Roussel & Vogel, CHI 2012), as in TD's Filter CHOP "One Euro" type. */
export class OneEuro {
  private x = NaN;
  private dx = 0;
  constructor(public minCutoff = 1.5, public beta = 0.4, public dCutoff = 1.0) {}
  private static alpha(cutoff: number, dt: number): number {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }
  cook(x: number, dt: number): number {
    if (Number.isNaN(this.x)) { this.x = x; return x; }
    const d = (x - this.x) / Math.max(dt, 1e-4);
    this.dx += (d - this.dx) * OneEuro.alpha(this.dCutoff, dt);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    this.x += (x - this.x) * OneEuro.alpha(cutoff, dt);
    return this.x;
  }
  get value(): number { return Number.isNaN(this.x) ? 0 : this.x; }
}

/** ADSR envelope. fire(strength) starts the attack; sustain holds while `gate` stays true. Shapes are ease-out. */
export class Trigger {
  v = 0;
  private stage: 'idle' | 'attack' | 'decay' | 'sustain' | 'release' = 'idle';
  private t = 0;
  private peak = 1;
  constructor(public attack = 0.006, public decay = 0.14, public sustain = 0, public release = 0.12) {}
  fire(strength = 1): void {
    this.peak = Math.max(strength, this.stage === 'idle' ? 0 : this.v);
    this.stage = 'attack';
    this.t = 0;
  }
  cook(dt: number, gate = false): number {
    this.t += dt;
    const ease = (k: number) => 1 - (1 - k) * (1 - k);
    switch (this.stage) {
      case 'attack':
        this.v = this.peak * ease(Math.min(1, this.t / Math.max(this.attack, 1e-4)));
        if (this.t >= this.attack) { this.stage = 'decay'; this.t = 0; }
        break;
      case 'decay': {
        const s = this.sustain * this.peak;
        this.v = s + (this.peak - s) * (1 - ease(Math.min(1, this.t / this.decay)));
        if (this.t >= this.decay) { this.stage = this.sustain > 0 && gate ? 'sustain' : 'release'; this.t = 0; }
        break;
      }
      case 'sustain':
        if (!gate) { this.stage = 'release'; this.t = 0; }
        break;
      case 'release': {
        const from = this.v;
        this.v = from * Math.exp(-dt / Math.max(this.release * 0.35, 1e-4));
        if (this.v < 1e-3) { this.v = 0; this.stage = 'idle'; }
        break;
      }
      default:
        this.v = 0;
    }
    return this.v;
  }
}

export class Speed {
  v = 0;
  cook(rate: number, dt: number): number {
    this.v += rate * dt;
    if (Math.abs(this.v) > 1e5) this.v %= 1e4; // keep float precision in shaders
    return this.v;
  }
}

export class Normalize {
  private max = 1e-6;
  constructor(public fallPerS = 0.15, public floor = 1e-3) {}
  cook(x: number, dt: number): number {
    this.max = Math.max(x, this.floor, this.max * Math.exp(-this.fallPerS * dt));
    return Math.min(1, x / this.max);
  }
}

export class Slope {
  private last = NaN;
  v = 0;
  cook(x: number, dt: number): number {
    if (!Number.isNaN(this.last)) this.v = (x - this.last) / Math.max(dt, 1e-4);
    this.last = x;
    return this.v;
  }
}
