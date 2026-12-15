// Mode 2: Cymascope-style water dish (60 mm diameter, 5 mm deep, water).
// Physics: damped 2D wave equation on a 768² grid with reflecting (Neumann, dh/dn = 0) dish walls, light contact-line
// loss at the wall, and a velocity-Laplacian viscosity whose damping grows as k² like real viscous damping 2νk².
// The spatial scale is real: the surface-wave wavenumber comes from the capillary-gravity dispersion relation
//     ω² = (g k + σ k³ / ρ) tanh(k h)
// at the frequency that actually drives the waves, mapped onto the grid through the dish radius. Time runs slowed
// (the grid's waves oscillate at a few to ~30 Hz instead of 50-1000 Hz) so the motion is visible.
//  - Dish modes: the dish is shaken at the played frequency f. The meniscus at the wall radiates waves at f, and the
//    forcing excites the dish eigenmode J_m(j'_mn r / R) cos(mθ) whose wavenumber is nearest k(f) (j'_mn: zeros of
//    J_m', the wall condition). How strongly it rings follows from the detuning, through the grid's own dispersion.
//  - Faraday: vertical shaking modulates gravity, so waves at f/2 grow by parametric (Mathieu) instability once the
//    shaking passes the threshold Γ_c ≈ 24 ν k ω / g (bulk viscous estimate ×3 for the bottom boundary layer and the
//    contact line). Γ_c rises steeply with pitch (~f^5/3): bass notes raise Faraday patterns, high notes only ripple.
//    The pattern grows from noise with a symmetry chosen by the dish, as in a real experiment.
// Optics (physically based, top view): Fresnel reflection (water F0 = 0.02) of a studio environment with two
// ring lights and a softbox, refraction of the dish floor at depth D, caustics on the floor from surface curvature
// I ≈ 1 / (1 + D(1 - 1/n)∇²h) evaluated for three IORs (dispersion), absorption, and the meniscus at the rim.

import { type Gpu, HDR, pass } from '../gpu';
import type { VisualMode } from './types';

const N = 768;
const MAX_SUB = 32;
const ROWS = 192, ROW0 = (N - ROWS) / 2;
const STEPS_PER_S = 1440; // fixed simulation rate, independent of display fps (TD cooks on a fixed timeline)
const WGSL = /* wgsl */ `
const N: i32 = ${N};
const RAD: f32 = ${(N / 2) * 0.97};
struct Sim { a: vec4f, b: vec4f, c: vec4f }; // a = (step, damping, mode gain, c²); b = (noise, ω per step, m, meniscus gain); c = (ring gain, crown order, crown gain, 0)
@group(1) @binding(0) var<storage, read> hPrev: array<f32>;
@group(1) @binding(1) var<storage, read> hCur: array<f32>;
@group(1) @binding(2) var<storage, read_write> hNext: array<f32>;
@group(1) @binding(3) var<uniform> sim: Sim;
@group(1) @binding(4) var<uniform> drop: vec4f;  // x, y (plate coords), amplitude, radius
@group(1) @binding(5) var<storage, read> radial: array<f32>; // [0,512): J_m(j'_mn r); [512,1024): J_0(j'_mn r)

fn inside(c: vec2i) -> bool {
  let d = vec2f(c) - vec2f(f32(N) * 0.5);
  return dot(d, d) < RAD * RAD;
}

@compute @workgroup_size(16, 16) fn step(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  if (c.x >= N || c.y >= N) { return; }
  let i = c.y * N + c.x;
  if (!inside(c)) { hNext[i] = 0.0; return; }
  let h = hCur[i];
  let v = h - hPrev[i];
  // Laplacians with mirrored neighbours outside the dish: dh/dn = 0 at the wall (water slides along it)
  var lap = 0.0;
  var lapV = 0.0;
  for (var q = 0; q < 4; q++) {
    let o = select(select(vec2i(0, 1), vec2i(0, -1), q == 3), select(vec2i(1, 0), vec2i(-1, 0), q == 1), q < 2);
    let cn = c + o;
    if (inside(cn)) {
      let jn = cn.y * N + cn.x;
      lap += hCur[jn] - h;
      lapV += (hCur[jn] - hPrev[jn]) - v;
    }
  }
  let p = (vec2f(c) - vec2f(f32(N) * 0.5)) / RAD;
  let rr = length(p);
  let t = sim.a.x;
  let osc = sin(sim.b.y * t);
  var force = 0.0;
  if (sim.a.z > 0.0) {
    let ri = min(rr, 1.0) * 511.0;
    let i0 = u32(floor(ri));
    let J = mix(radial[i0], radial[min(i0 + 1u, 511u)], fract(ri));
    let th = atan2(p.y, p.x);
    force += sim.a.z * J * cos(sim.b.z * th) * osc;
    // the shaken meniscus radiates axisymmetric waves; their forced standing response inside the dish is J_0(k r):
    // the concentric rings and central bullseye of CymaScope images
    let J0 = mix(radial[512u + i0], radial[min(513u + i0, 1023u)], fract(ri));
    force += sim.c.x * J0 * osc;
    // crown: short azimuthal waves trapped along the meniscus, where the forcing is strongest
    force += sim.c.z * exp(-pow((rr - 0.93) / 0.035, 2.0)) * cos(sim.c.y * th) * osc;
  }
  // meniscus: the wall's contact line moves with the dish and radiates waves at the drive frequency
  force += sim.b.w * exp(-pow((rr - 0.985) / 0.02, 2.0)) * osc;
  let dd = p - drop.xy;
  force += drop.z * exp(-dot(dd, dd) / (drop.w * drop.w));
  let damp = sim.a.y + 0.015 * smoothstep(0.95, 1.0, rr);
  let noise = (rnd(u32(i) * 2654435761u + u32(t) * 97u) - 0.5) * sim.b.x;
  let nx = h + v * (1.0 - damp) + sim.a.w * lap + 0.1 * lapV + force + noise;
  hNext[i] = 4.0 * tanh(nx * 0.25);
}
`;

const DRAW_WGSL = /* wgsl */ `
const N: i32 = ${N};
const RAD: f32 = ${(N / 2) * 0.97};
@group(1) @binding(0) var<storage, read> hCur: array<f32>;
@group(1) @binding(1) var<uniform> look: vec4f; // slope gain, 0, 0, 0

fn sampleH(q: vec2f) -> f32 {
  let x = clamp(q, vec2f(0.0), vec2f(f32(N) - 1.001));
  let i0 = vec2i(floor(x));
  let f = fract(x);
  let a = hCur[i0.y * N + i0.x];
  let b = hCur[i0.y * N + i0.x + 1];
  let cc = hCur[(i0.y + 1) * N + i0.x];
  let d = hCur[(i0.y + 1) * N + i0.x + 1];
  return mix(mix(a, b, f.x), mix(cc, d, f.x), f.y);
}

// studio environment seen in reflection: direction r (z up). Two overhead ring lights, a softbox, dark room.
fn env(r: vec3f, ring1: vec3f, ring2: vec3f) -> vec3f {
  let alpha = acos(clamp(r.z, -1.0, 1.0));
  let phi = atan2(r.y, r.x);
  var c = vec3f(0.004, 0.006, 0.009) * (0.5 + 0.5 * r.z);
  c += ring1 * exp(-pow((alpha - 0.22) / 0.03, 2.0)) * 28.0;
  c += ring2 * exp(-pow((alpha - 0.42) / 0.045, 2.0)) * 14.0;
  let sb = exp(-pow((alpha - 0.75) / 0.18, 2.0)) * exp(-pow(atan2(sin(phi - 2.4), cos(phi - 2.4)) / 0.5, 2.0));
  c += vec3f(1.0, 0.97, 0.93) * sb * 2.5;
  return c;
}

@fragment fn fs(i: VOut) -> @location(0) vec4f {
  let p = centred(i.uv) / 0.94; // fixed dish size
  let r = length(p);
  let q = p * RAD + vec2f(f32(N) * 0.5);
  let e = 1.5;
  let h0 = sampleH(q);
  let hxp = sampleH(q + vec2f(e, 0.0)); let hxm = sampleH(q - vec2f(e, 0.0));
  let hyp = sampleH(q + vec2f(0.0, e)); let hym = sampleH(q - vec2f(0.0, e));
  // the slope gain is auto-levelled; loudness and kicks then raise the relief on top, so dynamics stay visible
  let gain = look.x * (0.7 + uIntensity() * 0.5) * (0.65 + 0.3 * uLevel() + 0.25 * exp(-uKickAge() * 6.0));
  let gx = (hxp - hxm) / (2.0 * e) * gain;
  let gy = (hyp - hym) / (2.0 * e) * gain;
  let lap = (hxp + hxm + hyp + hym - 4.0 * h0) / (e * e) * gain;
  let n = normalize(vec3f(-gx, -gy, 1.0));
  let v = vec3f(0.0, 0.0, -1.0);
  let rv = reflect(v, n);
  let phi = atan2(rv.y, rv.x);

  // light colours by variant: 0 Cymascope white-blue, 1 spectral ring lights, 2 palette
  let variant = uVariant();
  var ring1 = vec3f(0.78, 0.9, 1.0);
  var ring2 = vec3f(0.42, 0.62, 1.0);
  if (variant > 0.5 && variant < 1.5) {
    ring1 = hsv(phi / TAU + uHue() + uPitchHue() * uTonal() * 0.5, 0.8, 1.0);
    ring2 = hsv(phi / TAU + uHue() + uPitchHue() * uTonal() * 0.5 + 0.33, 0.85, 1.0);
  } else if (variant >= 1.5) {
    ring1 = pal(phi / TAU * 2.0 + uHue());
    ring2 = pal(phi / TAU * 2.0 + uHue() + 0.5);
  }
  let energy = 0.55 + uLevel() * 0.6 + uBeatPulse() * 0.3 + 0.6 * exp(-uKickAge() * 8.0);
  ring1 *= energy; ring2 *= energy;

  // Fresnel (Schlick, water F0 = 0.02)
  let cosT = max(dot(n, -v), 0.0);
  let F = 0.02 + 0.98 * pow(1.0 - cosT, 5.0);
  let refl = env(rv, ring1, ring2) * F;

  // refraction to the dish floor and caustics, one IOR per colour channel (dispersion)
  let D = 0.06;
  var floorCol = vec3f(0.0);
  let iors = vec3f(1.331, 1.333, 1.337);
  let lightMix = mix(ring1, ring2, 0.4);
  for (var k = 0; k < 3; k++) {
    let eta = 1.0 - 1.0 / iors[k];
    let fp = p + vec2f(gx, gy) * D * eta * 3.0;
    let fr = length(fp);
    let caustic = clamp(1.0 / max(0.15, 1.0 + D * eta * lap * 900.0), 0.0, 6.0);
    let rings = 0.5 + 0.5 * sin(fr * 420.0);
    let floorAlb = 0.018 + 0.008 * rings;
    floorCol[k] = floorAlb * 0.4 + lightMix[k] * 0.06 * caustic * caustic * 0.35;
  }
  let absorb = vec3f(0.75, 0.88, 0.95);
  var col = refl + floorCol * absorb * (1.0 - F);
  col += pal(0.6 + uHue()) * 0.02 * exp(-r * r * 4.0) * (0.3 + uBass());

  // meniscus: the water climbs the wall and catches both ring lights
  let men = exp(-pow((r - 0.994) / 0.01, 2.0));
  col += mix(ring1, ring2, 0.5) * men * 0.55 * (0.6 + uKick() * 0.6);
  let wall = smoothstep(1.004, 1.03, r);
  let wallCol = vec3f(0.02, 0.022, 0.026) * exp(-(r - 1.0) * 14.0) + mix(ring1, ring2, 0.5) * 0.03 * exp(-(r - 1.0) * 40.0);
  col = mix(col, wallCol, wall);
  return vec4f(col, 1.0);
}
`;

export type WaterDrive = 'modal' | 'faraday';

// the dish and the liquid (SI units)
const DISH_R = 0.03, DEPTH = 0.005, SIGMA = 0.072, RHO = 1000, GRAV = 9.81, NU = 1e-6;
const RAD_CELLS = (N / 2) * 0.97;
const KR_MAX = 34; // largest kR shown (see updatePhysics)
const faraday0 = (d: string): boolean => d === 'faraday';
const K_MAX = (2 * Math.PI) / 9; // shortest wave the grid resolves cleanly: 9 cells

/** wavenumber (1/m) of a capillary-gravity wave of frequency f (Hz) on depth DEPTH */
export function waveK(f: number): number {
  const w2 = (2 * Math.PI * f) ** 2;
  let lo = 1e-2, hi = 1e6;
  for (let i = 0; i < 80; i++) {
    const k = Math.sqrt(lo * hi);
    if ((GRAV * k + (SIGMA / RHO) * k ** 3) * Math.tanh(k * DEPTH) > w2) hi = k; else lo = k;
  }
  return Math.sqrt(lo * hi);
}
/** Bessel J_m(x) by its integral (1/π)∫₀^π cos(mτ − x sin τ) dτ (trapezoid; converges fast for this integrand) */
export function besselJ(m: number, x: number): number {
  const n = Math.max(48, Math.ceil(Math.abs(x) * 1.5 + m * 1.5));
  let s = 0;
  for (let j = 0; j <= n; j++) {
    const tau = (Math.PI * j) / n;
    s += (j === 0 || j === n ? 0.5 : 1) * Math.cos(m * tau - x * Math.sin(tau));
  }
  return s / n;
}
const dJ = (m: number, x: number) => 0.5 * ((m === 0 ? -besselJ(1, x) : besselJ(m - 1, x)) - besselJ(m + 1, x));
/** the dish eigenmode (zero of J_m', the wall condition) whose wavenumber j'/R is nearest the target x = k R */
export function nearestDishMode(x: number): { m: number; j: number } {
  let best = { m: 0, j: x, d: 1e9 };
  // the operator tunes onto a nearby resonance with a clear petal symmetry, as in CymaScope images: m = 0/1
  // (plain rings, a lopsided slosh) only when nothing petalled is near (cost = detuning + order preference)
  const mMax = Math.min(16, Math.floor(x));
  for (let m = 0; m <= mMax; m++) {
    // zeros of J_m' near x: scan ±2 (zeros are ~π apart) and refine by bisection
    let x0 = Math.max(m + 0.5, x - 2), f0 = dJ(m, x0);
    for (let xx = x0 + 0.1; xx <= x + 2; xx += 0.1) {
      const f1 = dJ(m, xx);
      if (f0 * f1 < 0) {
        let a = xx - 0.1, b = xx, fa = f0;
        for (let it = 0; it < 30; it++) { const c = 0.5 * (a + b), fc = dJ(m, c); if (fa * fc <= 0) b = c; else { a = c; fa = fc; } }
        const z = 0.5 * (a + b);
        const cost = Math.abs(z - x) + (m < 2 ? 1.2 : m === 2 ? 0.4 : 0) + 0.04 * Math.abs(m - 7);
        if (cost < best.d) best = { m, j: z, d: cost };
      }
      x0 = xx; f0 = f1;
    }
  }
  return { m: best.m, j: best.j };
}
const C2 = 0.25; // grid wave speed² (stable below 0.5)
/** angular frequency per step of a grid wave with wavenumber k (rad/cell) */
const wSim = (k: number) => 2 * Math.asin(Math.min(1, Math.sqrt(C2) * Math.sin(k / 2)));

export class WaterMode implements VisualMode {
  readonly id = 'water';
  readonly name = 'Cymascope water';
  readonly feedback = 0.2;
  readonly geometry = 'circle' as const;
  drive: WaterDrive = 'modal';
  /** slope gain so the steepest ~10 % of the surface tilts ~0.12 rad (auto-exposure for the reflections) */
  slopeGain = 20;
  private bufs: GPUBuffer[] = [];
  private simBuf!: GPUBuffer;
  private dropBuf!: GPUBuffer;
  private lookBuf!: GPUBuffer;
  private readBuf!: GPUBuffer;
  private bgs: GPUBindGroup[] = [];
  private drawBgs: GPUBindGroup[] = [];
  private pStep!: GPUComputePipeline;
  private pDraw!: GPURenderPipeline;
  private stepIdx = 0;
  private pendingDrop = 0;
  private reading = false;
  private lastRead = 0;
  private dropX = 0;
  private dropY = 0;
  private acc = 0;
  private simData = new Float32Array(64 * MAX_SUB);
  private radialBuf!: GPUBuffer;
  private radial = new Float32Array(1024);
  private physHz = 0;
  private physDrive: WaterDrive | '' = '';
  private modeCache = new Map<number, { m: number; j: number }>();
  /** the current physics, for the inspector and tests */
  info = { hz: 0, waveHz: 0, lambdaMm: 0, kR: 0, m: 0, jmn: 0, gammaC: 0, gamma: 0, eps: 0, folded: 0 };
  private crownM = 48;
  private holdHz = 0; // candidate pitch waiting to become the new pattern
  private holdT = 0;
  private lastGate = -1;
  /** 0 = slow, calm music .. 1 = fast, driving (set by the app from the director) */
  pace = 0.4;
  private offT = 0;
  private clearT = 0; // after a pattern change the old standing wave is calmed for a moment
  private pulse = 0; // kick: the pattern breathes on the beat instead of a droplet ring crossing it
  private wDrive = 0.05; // ω per step of the drive (meniscus and dish mode)
  private wPar = 0.1; // parametric pump ω per step (Faraday: 2 ω of the f/2 wave)
  private kFar = 0.1; // Faraday wavenumber (rad/cell)
  private modeOn = false;
  private dropData = new Float32Array(4);
  private lookData = new Float32Array(4);

  async init(g: Gpu): Promise<void> {
    const S = GPUShaderStage;
    const ro = { type: 'read-only-storage' as const };
    const layout = g.layout([
      { binding: 0, visibility: S.COMPUTE, buffer: ro },
      { binding: 1, visibility: S.COMPUTE, buffer: ro },
      { binding: 2, visibility: S.COMPUTE, buffer: { type: 'storage' } },
      { binding: 3, visibility: S.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
      { binding: 4, visibility: S.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 5, visibility: S.COMPUTE, buffer: ro },
    ]);
    const drawLayout = g.layout([
      { binding: 0, visibility: S.FRAGMENT, buffer: ro },
      { binding: 1, visibility: S.FRAGMENT, buffer: { type: 'uniform' } },
    ]);
    for (let i = 0; i < 3; i++) {
      this.bufs.push(g.device.createBuffer({ size: N * N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC }));
    }
    this.simBuf = g.device.createBuffer({ size: 256 * MAX_SUB, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.radialBuf = g.device.createBuffer({ size: 1024 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.dropBuf = g.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.lookBuf = g.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.readBuf = g.device.createBuffer({ size: ROWS * N * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    // rotation r: prev = bufs[r], cur = bufs[r+1], next = bufs[r+2]
    for (let r = 0; r < 3; r++) {
      const [a, b, c] = [this.bufs[r], this.bufs[(r + 1) % 3], this.bufs[(r + 2) % 3]];
      this.bgs.push(g.device.createBindGroup({
        layout,
        entries: [
          { binding: 0, resource: { buffer: a } },
          { binding: 1, resource: { buffer: b } },
          { binding: 2, resource: { buffer: c } },
          { binding: 3, resource: { buffer: this.simBuf, size: 48 } },
          { binding: 4, resource: { buffer: this.dropBuf } },
          { binding: 5, resource: { buffer: this.radialBuf } },
        ],
      }));
      this.drawBgs.push(g.device.createBindGroup({
        layout: drawLayout,
        entries: [{ binding: 0, resource: { buffer: c } }, { binding: 1, resource: { buffer: this.lookBuf } }],
      }));
    }
    [this.pStep, this.pDraw] = await Promise.all([
      g.device.createComputePipelineAsync({ layout: g.pipelineLayout(layout), compute: { module: g.module(WGSL, 'water'), entryPoint: 'step' } }),
      g.fullscreenPipeline(DRAW_WGSL, 'water-draw', HDR, [drawLayout]),
    ]);
  }

  /** a droplet: kicks land near the centre (wide), snares mid-way, hats near the rim (small and sharp) */
  private dropW = 0.05;
  kick(strength: number, rMin = 0, rMax = 0.25, width = 0.05): void {
    if (this.modeOn) { this.pulse = Math.max(this.pulse, Math.min(1, strength) * (width >= 0.05 ? 1 : 0.35)); return; }
    if (strength * 0.05 < this.pendingDrop * this.dropW) return; // a stronger drop is already pending this frame
    this.pendingDrop = strength;
    this.dropW = width;
    const a = Math.random() * Math.PI * 2, rr = rMin + Math.random() * (rMax - rMin);
    this.dropX = Math.cos(a) * rr;
    this.dropY = Math.sin(a) * rr;
  }

  /** async readback of the height field, twice a second, to adapt the slope gain */
  private measure(g: Gpu, buf: GPUBuffer): void {
    const now = performance.now();
    if (this.reading || now - this.lastRead < 500) return;
    this.reading = true;
    this.lastRead = now;
    const enc = g.device.createCommandEncoder();
    // a central band of rows is representative and 4x cheaper to copy and map than the whole field
    enc.copyBufferToBuffer(buf, ROW0 * N * 4, this.readBuf, 0, ROWS * N * 4);
    g.device.queue.submit([enc.finish()]);
    this.readBuf.mapAsync(GPUMapMode.READ).then(() => {
      const h = new Float32Array(this.readBuf.getMappedRange());
      let g2 = 0, n = 0;
      for (let y = 1; y < ROWS - 1; y += 2) {
        for (let x = 64; x < N - 64; x += 3) {
          const i = y * N + x;
          const gx = (h[i + 1] - h[i - 1]) * 0.5, gy = (h[i + N] - h[i - N]) * 0.5;
          g2 += gx * gx + gy * gy;
          n++;
        }
      }
      this.readBuf.unmap();
      const rms = Math.sqrt(g2 / Math.max(1, n));
      const target = Math.min(120, Math.max(2, 0.12 / (rms * 1.6 + 1e-5)));
      this.slopeGain += (target - this.slopeGain) * 0.5;
      this.reading = false;
    }).catch(() => (this.reading = false));
  }

  /** recompute the wave physics when the driving pitch or the drive type changes */
  private updatePhysics(g: Gpu, hz: number): void {
    if (hz <= 0) return;
    if (this.physDrive === this.drive && this.physHz > 0 && Math.abs(12 * Math.log2(hz / this.physHz)) < 0.3) return;
    this.physHz = hz;
    this.physDrive = this.drive;
    const faraday = this.drive === 'faraday';
    // the frequency of the waves on the dish: f (meniscus, dish modes) and f/2 (Faraday)
    let f = hz, folded = 0;
    while ((waveK(f) * DISH_R) / RAD_CELLS > K_MAX) { f /= 2; folded++; } // beyond the grid: shown an octave down
    // legibility: beyond ~KR_MAX the standing wave has so many rings and petals that it reads as hatching, so high
    // notes are shown an octave (or more) down, i.e. as a proportionally smaller dish would show them
    while (waveK(faraday0(this.drive) ? f / 2 : f) * DISH_R > KR_MAX) { f /= 2; folded++; }
    const kM = (waveK(f) * DISH_R) / RAD_CELLS;
    this.wDrive = wSim(kM);
    const fw = faraday ? f / 2 : f;
    const kPhys = waveK(fw);
    const i = this.info;
    i.hz = hz; i.waveHz = fw; i.folded = folded; i.lambdaMm = ((2 * Math.PI) / kPhys) * 1000; i.kR = kPhys * DISH_R;
    if (faraday) {
      this.kFar = (kPhys * DISH_R) / RAD_CELLS;
      this.wPar = 2 * wSim(this.kFar);
      i.gammaC = (24 * NU * kPhys * 2 * Math.PI * fw) / GRAV;
    }
    {
      // dish modes: the eigenmode nearest k(f), forced at f. Faraday: a weak seed of the eigenmode nearest k(f/2) at
      // f/2 (a real dish's small imperfections pick it), which the parametric pump then amplifies
      const x = (faraday ? this.kFar : kM) * RAD_CELLS;
      const key = Math.round(x * 20);
      let md = this.modeCache.get(key);
      if (!md) { md = nearestDishMode(x); this.modeCache.set(key, md); }
      if (md.m !== i.m || Math.abs(md.j - i.jmn) > 1e-6) this.clearT = 0.18;
      i.m = md.m; i.jmn = md.j;
      // drive exactly on the mode's resonance so it builds one clean standing wave (no beating with off-resonant
      // waves); the meniscus then radiates at the same frequency and wavelength
      if (!faraday) this.wDrive = wSim(md.j / RAD_CELLS);
      for (let r = 0; r < 512; r++) this.radial[r] = besselJ(md.m, (md.j * r) / 511);
      let mx = 0;
      for (const v of this.radial) mx = Math.max(mx, Math.abs(v));
      for (let r = 0; r < 512; r++) this.radial[r] /= mx || 1;
      for (let r = 0; r < 512; r++) this.radial[512 + r] = besselJ(0, (md.j * r) / 511);
      this.crownM = Math.min(96, Math.round(md.j * 1.6 / Math.max(md.m, 1)) * Math.max(md.m, 1));
      g.device.queue.writeBuffer(this.radialBuf, 0, this.radial);
      this.modeOn = true;
    }
  }

  render(enc: GPUCommandEncoder, target: GPUTextureView, g: Gpu): void {
    const U = g.uniforms;
    const level = U[4];
    this.acc += Math.min(U[3], 0.1) * STEPS_PER_S;
    const sub = Math.min(MAX_SUB, Math.floor(this.acc));
    this.acc -= sub;
    const simData = this.simData;
    const faraday = this.drive === 'faraday';
    {
      // a new note takes over the dish when it has led for 0.1 s and the director opens the next beat-grid gate
      // (every 1-4 beats by tempo and energy), so patterns change in time with the music
      const hz = U[82 * 4], dt = Math.min(U[3], 0.1), gate = U[82 * 4 + 3];
      if (hz > 0 && this.physHz > 0 && this.physDrive === this.drive && Math.abs(12 * Math.log2(hz / this.physHz)) >= 0.3) {
        // (or after 4 s away from the current pattern's pitch if no gate opens)
        if (this.holdHz > 0 && Math.abs(12 * Math.log2(hz / this.holdHz)) < 0.5) this.holdT += dt; else { this.holdHz = hz; this.holdT = 0; }
        this.offT += dt;
        if ((this.holdT >= 0.03 && gate !== this.lastGate) || this.offT >= 4) { this.updatePhysics(g, hz); this.holdT = 0; this.offT = 0; this.lastGate = gate; }
      } else { this.updatePhysics(g, hz); this.offT = 0; }
      this.clearT = Math.max(0, this.clearT - dt);
      this.pulse *= Math.exp(-dt * (4 + 6 * this.pace));
    }
    // shaking amplitude in g. Dish modes: loudness times the amplifier setting (Intensity). Faraday: like a
    // CymaScope operator, the amplifier is ridden so the shaking sits just above the threshold of the note being
    // played (1.3-1.9 x Γ_c with loudness and Intensity): ordered patterns, not the chaos of a far overdriven dish
    const gamma = faraday
      ? this.info.gammaC * (1.08 + 0.12 * Math.min(1, level * 1.6) + 0.1 * U[5 * 4 + 3])
      : (1 + 7 * U[5 * 4 + 3]) * Math.min(1, level * 1.6);
    // slow music: glassy, long-lived standing waves; fast music: crisper, quicker to re-form
    const damp = this.clearT > 0 ? 0.03 : 0.004 * (0.6 + 0.9 * this.pace);
    let eps = 0;
    if (faraday && this.info.gammaC > 0) {
      // Mathieu threshold of the grid wave: eps_c = 2 δ / ω (δ = velocity loss per step incl. viscosity at k)
      const delta = damp + 0.1 * (2 - 2 * Math.cos(this.kFar));
      const epsC = (2 * delta) / Math.max(this.wPar / 2, 1e-3);
      eps = Math.min(0.6, epsC * (gamma / this.info.gammaC));
    }
    this.info.gamma = gamma;
    this.info.eps = eps;
    // the shaker accents each beat (strongly in energetic music, barely in slow music)
    const accent = 0.15 + 0.85 * this.pace * this.pace;
    const drv = 0.0015 * (0.3 + level * 1.4) * (1 + 0.8 * this.pulse) * (0.8 + 0.4 * this.pace) * (1 + 0.6 * accent * U[3 * 4 + 1]);
    for (let s = 0; s < sub; s++) {
      const t = this.stepIdx + s;
      const o = s * 64;
      simData[o] = t; simData[o + 1] = damp;
      simData[o + 2] = this.modeOn ? (faraday ? 0.35 : 2) * drv : 0;
      simData[o + 3] = faraday ? C2 * (1 + eps * Math.cos(this.wPar * t)) : C2;
      simData[o + 4] = faraday ? 4e-6 : 0; simData[o + 5] = faraday ? this.wPar / 2 : this.wDrive; simData[o + 6] = this.info.m; simData[o + 7] = drv * (faraday ? 0.05 : 0.15);
      simData[o + 8] = this.modeOn ? (faraday ? 0.08 : 0.9) * drv : 0; simData[o + 9] = this.crownM; simData[o + 10] = this.modeOn ? (faraday ? 0.15 : 0.6) * drv : 0;
    }
    if (sub > 0) g.device.queue.writeBuffer(this.simBuf, 0, simData, 0, 64 * sub);
    this.dropData[0] = this.dropX; this.dropData[1] = this.dropY; this.dropData[2] = sub > 0 ? (0.14 * this.pendingDrop * 8) / sub : 0; this.dropData[3] = this.dropW;
    g.device.queue.writeBuffer(this.dropBuf, 0, this.dropData);
    if (sub > 0) this.pendingDrop = 0;
    let r = (this.stepIdx + 2) % 3; // if no step runs this frame, draw the latest buffer
    const c = enc.beginComputePass();
    c.setPipeline(this.pStep);
    c.setBindGroup(0, g.shared);
    for (let s = 0; s < sub; s++) {
      r = this.stepIdx % 3;
      c.setBindGroup(1, this.bgs[r], [s * 256]);
      c.dispatchWorkgroups(N / 16, N / 16);
      this.stepIdx++;
    }
    c.end();
    this.lookData[0] = this.slopeGain;
    g.device.queue.writeBuffer(this.lookBuf, 0, this.lookData);
    this.measure(g, this.bufs[(r + 2) % 3]);
    const p = pass(enc, target);
    p.setPipeline(this.pDraw);
    p.setBindGroup(0, g.shared);
    p.setBindGroup(1, this.drawBgs[r]);
    p.draw(3);
    p.end();
  }
}
