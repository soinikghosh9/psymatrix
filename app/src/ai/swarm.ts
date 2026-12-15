// Swarm for the geometry look: NS small solids that fly together between collective formations.
// Positions are computed here (cheap on the CPU) and passed as uniforms, so the ray marcher only measures distances.
//
// A formation change is staggered: each member starts its flight a little after the previous one and arcs outward
// mid-flight, so the swarm reorganises like a flock rather than sliding as one block. Each member bounces on the
// dance moves with a phase lag along the swarm, so every move travels through it as a wave.

import type { Choreographer } from './choreo';

export const NS = 24;

function formPos(f: number, i: number): [number, number, number] {
  const n = NS, u = (i + 0.5) / n, TAU = Math.PI * 2;
  switch (f) {
    case 0: { // Fibonacci sphere
      const z = 1 - 2 * u, r = Math.sqrt(1 - z * z), th = i * 2.39996323;
      return [r * Math.cos(th) * 1.35, z * 1.35, r * Math.sin(th) * 1.35];
    }
    case 1: { // ring with a standing wave of three crests
      const th = u * TAU;
      return [Math.cos(th) * 1.5, 0.28 * Math.sin(3 * th), Math.sin(th) * 1.5];
    }
    case 2: { // double helix
      const k = Math.floor(i / 2) / (n / 2), th = k * TAU * 1.25 + (i % 2) * Math.PI;
      return [Math.cos(th) * 0.75, (k - 0.46) * 2.7, Math.sin(th) * 0.75];
    }
    case 3: { // two interlocked rings
      const th = (Math.floor(i / 2) / (n / 2)) * TAU, R = 1.35;
      const x = Math.cos(th) * R, z = Math.sin(th) * R;
      return i % 2 ? [x, z * Math.sin(1.1), z * Math.cos(1.1)] : [x * Math.cos(0.5), x * Math.sin(0.5), z];
    }
    case 4: { // 2 x 3 x 4 lattice
      return [((i % 2) - 0.5) * 1.3, ((Math.floor(i / 2) % 3) - 1) * 1.0, (Math.floor(i / 6) - 1.5) * 0.8];
    }
    default: { // six-petal flower (rose curve) in the picture plane
      const th = u * TAU, r = 1.45 * Math.abs(Math.cos(3 * th)) + 0.3;
      return [Math.cos(th) * r, Math.sin(th) * r, 0.15 * Math.sin(6 * th)];
    }
  }
}

const smooth = (x: number) => x * x * (3 - 2 * x);

/** what the swarm needs from the director (band levels and accents, instrument counters) */
export interface SwarmInput {
  log: Float32Array; accent: Float32Array; bass: number; kick: number;
  snareCount: number; snareAge: number; hatCount: number; hatAge: number;
}

const hash = (n: number) => { const x = Math.sin(n * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };

/**
 * Writes NS vec4 (centre xyz, radius) at `base` and NS x (glow, spin) at `mBase`.
 * Every member listens to its own log-frequency band (low members to the bass, high ones to the cymbals):
 * the band's level sets its glow, its accents (jumps above the band's own recent level) make it pulse.
 * Instruments drive different parameters: kick = whole-swarm breathing, bass line = a wave through the formation,
 * snare = alternate members flip a quarter turn, hats = a random third of the members twinkle.
 */
export function writeSwarm(out: Float32Array, base: number, mBase: number, c: Choreographer, rot: number, m: SwarmInput): void {
  const tilt = 0.35 + 0.22 * c.sway * c.groove;
  const cy = Math.cos(rot), sy = Math.sin(rot), cx = Math.cos(tilt), sx = Math.sin(tilt);
  const k = 1 + 2 * c.arousal + 2.5 * Math.max(0, c.drive - 0.5);
  const snareEase = smooth(Math.min(1, m.snareAge / 0.18));
  const hatFlash = Math.exp(-m.hatAge * 10);
  for (let i = 0; i < NS; i++) {
    const u = i / NS;
    // members spread over log bands 3..28 (about the bass to the cymbals)
    const band = 3 + Math.round((i * 25) / (NS - 1));
    const lvl = m.log[band], acc = m.accent[band];
    // staggered flight between formations, arcing outward mid-way
    const mi = smooth(Math.min(1, Math.max(0, c.formMorph * 1.7 - u * 0.7)));
    const a = formPos(c.formA, i), b = formPos(c.formB, i);
    const arc = 1 + 0.35 * Math.sin(Math.PI * mi);
    let x = (a[0] + (b[0] - a[0]) * mi) * arc, y = (a[1] + (b[1] - a[1]) * mi) * arc, z = (a[2] + (b[2] - a[2]) * mi) * arc;
    // per-member bounce: the move travels through the swarm as a wave (half a move of lag end to end)
    const ph = c.moves - u * 0.5;
    const bi = Math.pow(0.5 + 0.5 * Math.cos(2 * Math.PI * (ph - Math.floor(ph))), k) * c.groove;
    // kick: whole-swarm breath; bass line: a slow wave running along the members
    const breathe = 1 + 0.08 * bi + 0.04 * c.lift + 0.05 * m.kick;
    x *= breathe; z *= breathe;
    y = y * breathe + 0.05 * bi + 0.1 * m.bass * Math.sin(u * Math.PI * 4 + c.beats * Math.PI);
    // its own band's accents nudge each member outward a little
    const push = 1 + 0.06 * acc;
    x *= push; y *= push; z *= push;
    // formation turn (dance steps) then tilt (sway)
    const x1 = cy * x + sy * z, z1 = -sy * x + cy * z;
    const y2 = cx * y - sx * z1, z2 = sx * y + cx * z1;
    const o = base + i * 4;
    out[o] = x1; out[o + 1] = y2; out[o + 2] = z2;
    out[o + 3] = 0.17 * (1 + 0.25 * bi + 0.45 * acc + 0.12 * lvl);
    // glow: band level + accent + hat twinkle on a random third; spin: quarter-turn flips on snares
    const twinkle = hash(i * 7 + m.hatCount) < 0.33 ? hatFlash : 0;
    // snares alternate between the odd and even members; the latest flip eases in over 180 ms (continuous)
    const n = m.snareCount, mine = i % 2 === n % 2;
    const done = i % 2 === 1 ? Math.ceil(n / 2) : Math.floor(n / 2);
    const flips = mine && n > 0 ? done - 1 + snareEase : done;
    const q = mBase + Math.floor(i / 2) * 4 + (i % 2) * 2;
    out[q] = 0.35 * lvl + 1.4 * acc + 1.2 * twinkle;
    out[q + 1] = flips * Math.PI * 0.5;
  }
}

// Face-plane radii per solid, for the branch-free shape function in the geometry shader (see shapeSd there).
// Two lobes of 6 families each: cube, octahedron, dodecahedron, icosahedron extra, tetrahedron, inverted
// tetrahedron. OFF disables a family (and a whole second lobe). All solids have circumradius 1.
const OFF = 1e3;
const lobe = (o: Partial<Record<'c' | 'o' | 'd' | 'i' | 't' | 'n', number>>) => [o.c ?? OFF, o.o ?? OFF, o.d ?? OFF, o.i ?? OFF, o.t ?? OFF, o.n ?? OFF];
const SOLIDS: number[][] = [
  [...lobe({ t: 1 / 3 }), ...lobe({})], // tetrahedron
  [...lobe({ c: 0.5774 }), ...lobe({})], // cube
  [...lobe({ o: 0.5774 }), ...lobe({})], // octahedron
  [...lobe({ d: 0.7947 }), ...lobe({})], // dodecahedron
  [...lobe({ o: 0.7947, i: 0.7947 }), ...lobe({})], // icosahedron
  [...lobe({ t: 1 / 3 }), ...lobe({ n: 1 / 3 })], // star tetrahedron (two interpenetrating tetrahedra)
  [...lobe({ c: 0.7071, o: 0.8165 }), ...lobe({})], // cuboctahedron
  [...lobe({ c: 0.5774 / 1.2 }), ...lobe({ o: 0.5774 / 0.85 })], // cube + octahedron compound
];

/** writes the radii of shapes A and B (3 vec4 each) starting at float index `base` */
export function writeShapes(out: Float32Array, base: number, a: number, b: number): void {
  for (const [k, s] of [a, b].entries()) out.set(SOLIDS[s] ?? SOLIDS[4], base + k * 12);
}
