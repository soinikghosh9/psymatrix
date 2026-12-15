// Physical Chladni plate: the forced response of a thin (Kirchhoff) plate with free edges, driven at its centre.
//
// Eigenmodes come from tools/plate_modes.py (square: Rayleigh-Ritz, Legendre basis, 269 modes to lambda = 3014;
// circle: exact J_n + I_n solution, 294 modes to lambda = 2126; both validated against Leissa 1969 within 0.4 %).
// A driver bolted near the centre (x0) shaking at frequency w produces, by modal superposition,
//     w(x) = sum_k phi_k(x) phi_k(x0) / (w_k^2 (1 + i eta) - w^2)
// so every mode contributes in proportion to its resonance curve and to how much the driver couples to it.
// Patterns morph continuously with frequency, snap onto clean figures near resonances, and centre drive selects
// the symmetric modes, as on a real plate. Frequencies are in real Hz through the plate's material and size:
//     w_k = lambda_k / a^2 * sqrt(D / (rho h)),   D = E h^3 / (12 (1 - nu^2)).
// The response field and its analytic gradient go to a 512^2 rgba16f texture (r = w, g = dw/dx, b = dw/dy) that
// every look samples through field() / fieldGrad() in common.ts.

import type { Gpu } from './gpu';

export const PLATE_RES = 512;

export interface PlatePreset { id: string; name: string; E: number; rho: number; h: number; size: number }
// size = side length (square) or diameter (circle), metres
export const PLATE_PRESETS: PlatePreset[] = [
  // large demonstration plates: musical pitches then excite rich high-order figures instead of the first few modes
  { id: 'steel', name: 'Steel 400 mm × 0.8 mm', E: 200e9, rho: 7850, h: 0.8e-3, size: 0.4 },
  { id: 'alu', name: 'Aluminium 500 mm × 1 mm', E: 69e9, rho: 2700, h: 1.0e-3, size: 0.5 },
  { id: 'brass', name: 'Brass 330 mm × 0.5 mm', E: 100e9, rho: 8500, h: 0.5e-3, size: 0.33 },
];

interface Meta {
  nu: number;
  square: { P: number; K: number; lambda: number[] };
  circle: { K: number; NR: number; n: number[]; lambda: number[] };
}

const MAX_ACTIVE = 96;

const SQ_PASS1 = /* wgsl */ `
// V[i][y] = sum_j B[i][j] P_j(y),  Vd[i][y] = sum_j B[i][j] P_j'(y)
@group(0) @binding(0) var<storage, read> B: array<f32>;        // P x P
@group(0) @binding(1) var<storage, read> leg: array<f32>;      // [2][P][N]: P_j(x_n), P_j'(x_n)
@group(0) @binding(2) var<storage, read_write> V: array<f32>;  // [2][P][N]
@group(0) @binding(3) var<uniform> dims: vec4u;                // P, N
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let P = dims.x; let N = dims.y;
  let y = g.x; let i = g.y;
  if (y >= N || i >= P) { return; }
  var v = 0.0; var vd = 0.0;
  for (var j = 0u; j < P; j++) {
    let b = B[i * P + j];
    v += b * leg[j * N + y];
    vd += b * leg[(P + j) * N + y];
  }
  V[i * N + y] = v;
  V[(P + i) * N + y] = vd;
}`;

const SQ_PASS2 = /* wgsl */ `
@group(0) @binding(1) var<storage, read> leg: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<uniform> dims: vec4u;
@group(0) @binding(4) var outTex: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let P = dims.x; let N = dims.y;
  if (g.x >= N || g.y >= N) { return; }
  var w = 0.0; var wx = 0.0; var wy = 0.0;
  for (var i = 0u; i < P; i++) {
    let px = leg[i * N + g.x];
    let dpx = leg[(P + i) * N + g.x];
    let v = V[i * N + g.y];
    w += px * v;
    wx += dpx * v;
    wy += px * V[(P + i) * N + g.y];
  }
  textureStore(outTex, vec2i(g.xy), vec4f(w, wx, wy, 1.0));
}`;

const CIRC_PASS = /* wgsl */ `
struct Act { idx: u32, n: f32, w: f32, pad: f32 };
@group(0) @binding(0) var<storage, read> R: array<f32>;      // [K][NR] radial profiles
@group(0) @binding(1) var<storage, read> act: array<Act>;
@group(0) @binding(3) var<uniform> dims: vec4u;              // count, N, NR
@group(0) @binding(4) var outTex: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let N = dims.y; let NR = dims.z;
  if (g.x >= N || g.y >= N) { return; }
  let p = (vec2f(g.xy) + 0.5) / f32(N) * 2.0 - 1.0;
  let r = length(p);
  let rc = min(r, 1.0);
  let th = atan2(p.y, p.x);
  let fr = rc * f32(NR - 1u);
  let i0 = min(u32(floor(fr)), NR - 2u);
  let t = fr - f32(i0);
  var w = 0.0; var dr = 0.0; var dth = 0.0;
  for (var k = 0u; k < dims.x; k++) {
    let a = act[k];
    let base = a.idx * NR;
    let r0 = R[base + i0]; let r1 = R[base + i0 + 1u];
    let Rv = mix(r0, r1, t);
    let dR = (r1 - r0) * f32(NR - 1u);
    let c = cos(a.n * th); let s = sin(a.n * th);
    w += a.w * Rv * c;
    dr += a.w * dR * c;
    dth += -a.w * a.n * Rv * s;
  }
  // polar -> cartesian gradient
  let ir = 1.0 / max(r, 1e-3);
  let ct = cos(th); let st = sin(th);
  let gx = dr * ct - dth * ir * st;
  let gy = dr * st + dth * ir * ct;
  textureStore(outTex, vec2i(g.xy), vec4f(w, gx, gy, 1.0));
}`;

/** Legendre polynomials P_0..P_{P-1} and derivatives at x (recurrence) */
function legendre(P: number, x: number, out: Float64Array, dout: Float64Array): void {
  out[0] = 1; dout[0] = 0;
  if (P > 1) { out[1] = x; dout[1] = 1; }
  for (let n = 1; n < P - 1; n++) {
    out[n + 1] = ((2 * n + 1) * x * out[n] - n * out[n - 1]) / (n + 1);
    dout[n + 1] = dout[n - 1] + (2 * n + 1) * out[n]; // P'_{n+1} = P'_{n-1} + (2n+1) P_n
  }
}

export class PlateModel {
  ready = false;
  geometry: 'square' | 'circle' = 'square';
  preset = PLATE_PRESETS[0];
  /** structural loss factor (bare steel ~0.002-0.01; sand loading and the bolted mount raise it) */
  eta = 0.008;
  /** drive point offset from the exact centre, as a fraction of the half-size (real mounts are never perfect) */
  offset = 0.03;
  /** plate frequency scale: 1 = the preset; >1 behaves like a smaller (stiffer) plate */
  scale = 1;
  /** diagnostics for the HUD / inspector */
  info = { lambda: 0, folded: 0, nearest: 0, gain: 0 };
  /**
   * Peak plate acceleration relative to the shaker setting: loudness against a slowly ridden reference, raised
   * when the played note sits right on the plate resonance (see update).
   */
  accel = 0;
  /** strongest driving frequency (Hz) */
  domHz = 0;
  private ampRef = 0.05;

  private meta!: Meta;
  private sq!: Float32Array; // [K][P][P]
  private R!: Float32Array; // [K][NR]
  private sqDrive!: Float64Array; // phi_k(x0) per square mode
  private ciDrive!: Float64Array; // R_k(r0) per circle mode
  private driveFor = '';
  // smoothed (ring-up) real modal weights, per geometry
  private wSq!: Float64Array;
  private wCi!: Float64Array;
  private target!: Float64Array;
  private Bm!: Float32Array;
  private actData = new Float32Array(MAX_ACTIVE * 4);
  private actU32 = new Uint32Array(this.actData.buffer);
  private dirty = true;
  // GPU
  private g!: Gpu;
  private bufB!: GPUBuffer; private bufLeg!: GPUBuffer; private bufV!: GPUBuffer; private bufDims!: GPUBuffer;
  private bufR!: GPUBuffer; private bufAct!: GPUBuffer; private bufDimsC!: GPUBuffer;
  private p1!: GPUComputePipeline; private p2!: GPUComputePipeline; private pc!: GPUComputePipeline;
  private bg1!: GPUBindGroup; private bg2!: GPUBindGroup; private bgc!: GPUBindGroup;
  private nActive = 0;

  async load(g: Gpu): Promise<void> {
    this.g = g;
    const [meta, sq, R] = await Promise.all([
      fetch('/plates/plates.json').then((r) => r.json() as Promise<Meta>),
      fetch('/plates/square.bin').then((r) => r.arrayBuffer()),
      fetch('/plates/circle.bin').then((r) => r.arrayBuffer()),
    ]);
    this.meta = meta;
    this.sq = new Float32Array(sq);
    this.R = new Float32Array(R);
    const { P, K } = meta.square;
    const KC = meta.circle.K, N = PLATE_RES;
    this.wSq = new Float64Array(K); this.wCi = new Float64Array(KC);
    this.target = new Float64Array(Math.max(K, KC));
    this.Bm = new Float32Array(P * P);

    // Legendre tables on the texel centres
    const leg = new Float32Array(2 * P * N);
    const v = new Float64Array(P), dv = new Float64Array(P);
    for (let n = 0; n < N; n++) {
      legendre(P, ((n + 0.5) / N) * 2 - 1, v, dv);
      for (let j = 0; j < P; j++) { leg[j * N + n] = v[j]; leg[(P + j) * N + n] = dv[j]; }
    }
    const d = g.device, S = GPUBufferUsage;
    const mk = (size: number, usage: number) => d.createBuffer({ size: Math.max(16, size), usage });
    this.bufB = mk(P * P * 4, S.STORAGE | S.COPY_DST);
    this.bufLeg = mk(leg.byteLength, S.STORAGE | S.COPY_DST);
    this.bufV = mk(2 * P * N * 4, S.STORAGE);
    this.bufDims = mk(16, S.UNIFORM | S.COPY_DST);
    this.bufR = mk(this.R.byteLength, S.STORAGE | S.COPY_DST);
    this.bufAct = mk(MAX_ACTIVE * 16, S.STORAGE | S.COPY_DST);
    this.bufDimsC = mk(16, S.UNIFORM | S.COPY_DST);
    d.queue.writeBuffer(this.bufLeg, 0, leg);
    d.queue.writeBuffer(this.bufR, 0, this.R as Float32Array<ArrayBuffer>);
    d.queue.writeBuffer(this.bufDims, 0, new Uint32Array([P, N, 0, 0]));

    const C = GPUShaderStage.COMPUTE;
    const ro = { type: 'read-only-storage' as const };
    const l1 = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: C, buffer: ro }, { binding: 1, visibility: C, buffer: ro },
      { binding: 2, visibility: C, buffer: { type: 'storage' } }, { binding: 3, visibility: C, buffer: { type: 'uniform' } },
    ] });
    const l2 = d.createBindGroupLayout({ entries: [
      { binding: 1, visibility: C, buffer: ro }, { binding: 2, visibility: C, buffer: ro },
      { binding: 3, visibility: C, buffer: { type: 'uniform' } },
      { binding: 4, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float' } },
    ] });
    const lc = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: C, buffer: ro }, { binding: 1, visibility: C, buffer: ro },
      { binding: 3, visibility: C, buffer: { type: 'uniform' } },
      { binding: 4, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float' } },
    ] });
    const pipe = (code: string, layout: GPUBindGroupLayout) => d.createComputePipelineAsync({
      layout: d.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module: d.createShaderModule({ code }), entryPoint: 'main' },
    });
    [this.p1, this.p2, this.pc] = await Promise.all([pipe(SQ_PASS1, l1), pipe(SQ_PASS2, l2), pipe(CIRC_PASS, lc)]);
    const view = g.plateTex.createView();
    this.bg1 = d.createBindGroup({ layout: l1, entries: [
      { binding: 0, resource: { buffer: this.bufB } }, { binding: 1, resource: { buffer: this.bufLeg } },
      { binding: 2, resource: { buffer: this.bufV } }, { binding: 3, resource: { buffer: this.bufDims } },
    ] });
    this.bg2 = d.createBindGroup({ layout: l2, entries: [
      { binding: 1, resource: { buffer: this.bufLeg } }, { binding: 2, resource: { buffer: this.bufV } },
      { binding: 3, resource: { buffer: this.bufDims } }, { binding: 4, resource: view },
    ] });
    this.bgc = d.createBindGroup({ layout: lc, entries: [
      { binding: 0, resource: { buffer: this.bufR } }, { binding: 1, resource: { buffer: this.bufAct } },
      { binding: 3, resource: { buffer: this.bufDimsC } }, { binding: 4, resource: view },
    ] });
    this.ready = true;
  }

  /** Hz per unit of the frequency parameter lambda for the current preset and geometry */
  hzPerLambda(): number {
    const p = this.preset, nu = this.meta?.nu ?? 0.3;
    const D = (p.E * p.h ** 3) / (12 * (1 - nu * nu));
    const a = this.geometry === 'square' ? p.size : p.size / 2; // lambda uses side (square) or radius (circle)
    return (Math.sqrt(D / (p.rho * p.h)) / (2 * Math.PI * a * a)) * this.scale;
  }

  setGeometry(g: 'square' | 'circle'): void {
    if (g !== this.geometry) { this.geometry = g; this.dirty = true; }
  }

  /** frequency (Hz) of the lowest elastic mode, for the UI */
  fundamentalHz(): number {
    if (!this.meta) return 0;
    const lam = (this.geometry === 'square' ? this.meta.square.lambda : this.meta.circle.lambda).find((l) => l > 0) ?? 0;
    return lam * this.hzPerLambda();
  }

  private ensureDrive(): void {
    const key = `${this.geometry}:${this.offset}:${this.eta}`;
    if (key === this.driveFor) return;
    this.shapeLam = -1; this.heldLam = 0; this.driveFor = key;
    const { P, K } = this.meta.square;
    // square: drive point on a slight diagonal from the centre
    const x0 = this.offset * 0.6, y0 = this.offset * 0.8;
    const px = new Float64Array(P), py = new Float64Array(P), tmp = new Float64Array(P);
    legendre(P, x0, px, tmp);
    legendre(P, y0, py, tmp);
    this.sqDrive = new Float64Array(K);
    for (let k = 0; k < K; k++) {
      let s = 0;
      const o = k * P * P;
      for (let i = 0; i < P; i++) { let r = 0; for (let j = 0; j < P; j++) r += this.sq[o + i * P + j] * py[j]; s += px[i] * r; }
      this.sqDrive[k] = s;
    }
    // circle: drive at radius r0 on the theta = 0 axis (the look rotates the whole plate, which is equivalent)
    const { K: KC, NR } = this.meta.circle;
    this.ciDrive = new Float64Array(KC);
    const fr = this.offset * (NR - 1), i0 = Math.min(NR - 2, Math.floor(fr)), t = fr - i0;
    for (let k = 0; k < KC; k++) this.ciDrive[k] = this.R[k * NR + i0] * (1 - t) + this.R[k * NR + i0 + 1] * t;
  }

  /** |acceleration| of the unnormalised forced response at lambda L (rms over the plate, arbitrary but fixed units) */
  private rawAccel(L: number, lam: number[], drive: Float64Array): number {
    let e = 0;
    for (let k = 0; k < lam.length; k++) {
      const l2 = lam[k] * lam[k];
      const dr = l2 - L * L, di = l2 * this.eta;
      e += (drive[k] * drive[k]) / (dr * dr + di * di + 1e-12);
    }
    return L * L * Math.sqrt(e);
  }

  /**
   * peaks: the analysed spectral peaks (Hz, linear amplitude), strongest first.
   * Figure: a rig operator tunes the shaker onto the plate resonance nearest the leading note, so the plate shows one
   * clean eigenfigure (with its degenerate partners) instead of the superposition of every note in the mix. The
   * resonance is the mode the driver excites most at that frequency, |phi_k(x0)| / |lam_k^2 (1 + i eta) - L^2|.
   * A new figure is taken when its resonance has led for HOLD_S and the director opens the next beat-grid gate
   * (every 1-4 beats by tempo and energy), so figures change in time with the music, not on every passing note.
   * Notes below the plate's first rich modes are folded up by octaves, notes above the computed spectrum down
   * (both visual choices, counted in info.folded).
   * Acceleration: the shaker gain rides the music's loudness; a note that sits right on the resonance shakes the
   * plate harder than one between resonances (up to ~1.8x).
   */
  private heldLam = 0;
  private candLam = 0;
  private candT = 0;
  private lastGate = -1;
  private shapeLam = -1;
  update(peaks: { hz: number; amp: number }[], dt: number, gate = 0, flow = 0.4): void {
    if (!this.ready) return;
    this.ensureDrive();
    const sqr = this.geometry === 'square';
    const lam = sqr ? this.meta.square.lambda : this.meta.circle.lambda;
    const drive = sqr ? this.sqDrive : this.ciDrive;
    const w = sqr ? this.wSq : this.wCi;
    const K = lam.length;
    const target = this.target;
    const hzl = this.hzPerLambda();
    const lamMax = lam[K - 1] * 0.92;
    // the first rich figures: below this the plate shows a bare cross or ring
    const nz = lam.filter((l) => l > 0);
    const lamMin = nz[Math.min(nz.length - 1, 36)] ?? 0;
    const area = sqr ? 4 : Math.PI;
    let amp2 = 0;
    let pk: { hz: number; amp: number } | null = null;
    for (const q of peaks) {
      if (!(q.hz > 0) || q.amp <= 0.02) continue;
      amp2 += q.amp * q.amp;
      if (!pk) pk = q;
    }
    if (!pk) {
      // silence: the plate rings down and the figure stays
      const a = Math.exp(-dt / 0.6);
      this.accel *= a;
      let any = false;
      for (let k = 0; k < K; k++) { w[k] *= a; any ||= Math.abs(w[k]) > 1e-4; }
      this.dirty ||= any;
      return;
    }
    let L = pk.hz / hzl, folded = 0;
    while (L > lamMax) { L /= 2; folded++; }
    while (L < lamMin && L > 0) { L *= 2; folded++; }
    this.info.folded = folded;
    this.info.lambda = L;
    this.domHz = pk.hz;
    // the resonance the driver excites most at this frequency
    let best = 0, kRes = 0;
    for (let k = 0; k < K; k++) {
      const l2 = lam[k] * lam[k];
      if (l2 <= 0) continue;
      const dr = l2 - L * L, di = l2 * this.eta;
      const m = (drive[k] * drive[k]) / (dr * dr + di * di + 1e-12);
      if (m > best) { best = m; kRes = k; }
    }
    const lr = lam[kRes];
    // hold: a new resonance must lead for HOLD_S before the figure changes
    const HOLD_S = 0.03; // the peaks are already age-filtered; a short hold keeps the change on the beat
    if (this.heldLam === 0 || Math.abs(lr - this.heldLam) < 1e-6 * lr) { this.heldLam = lr; this.candT = 0; }
    else if (Math.abs(lr - this.candLam) < 1e-6 * lr) { this.candT += dt; if (this.candT >= HOLD_S && gate !== this.lastGate) { this.heldLam = lr; this.candT = 0; this.lastGate = gate; } }
    else { this.candLam = lr; this.candT = 0; }
    const Lh = this.heldLam;
    this.info.nearest = Lh;
    if (this.shapeLam !== Lh) {
      // forced response at the resonance: c_k = phi_k(x0) / (lam_k^2 (1 + i eta) - Lh^2), real part at the phase
      // of peak excursion, normalised to rms 0.4
      this.shapeLam = Lh;
      const re = new Float64Array(K), im = new Float64Array(K);
      let sre = 0, sim = 0;
      for (let k = 0; k < K; k++) {
        const l2 = lam[k] * lam[k];
        // evaluated a little off the resonance (0.6 % above, i.e. within a typical half-power band of a real
        // bolted plate with sand, eta ~ 0.01-0.02), so neighbouring modes mix in: the loops and centre ring of
        // photographed Chladni figures, not a bare cos-cos lattice
        const Ls = Lh * 1.006;
        const dr = l2 - Ls * Ls, di = l2 * 0.015;
        const den = dr * dr + di * di + 1e-12;
        re[k] = (drive[k] * dr) / den;
        im[k] = (-drive[k] * di) / den;
        sre += re[k] * re[k] - im[k] * im[k];
        sim += 2 * re[k] * im[k];
      }
      const psi = 0.5 * Math.atan2(sim, sre);
      const c = Math.cos(psi), s = Math.sin(psi);
      let e = 0, w0 = 0;
      for (let k = 0; k < K; k++) { const r = re[k] * c + im[k] * s; re[k] = r; e += r * r; w0 += r * drive[k]; }
      const rms = Math.sqrt(e / area) || 1;
      for (let k = 0; k < K; k++) target[k] = (0.4 * re[k]) / rms;
      this.info.gain = rms / Math.max(Math.abs(w0), 1e-9);
    }
    // ring-up towards the figure with the plate's own time constant tau = 2 / (eta w), clamped for responsiveness
    const wDom = 2 * Math.PI * Lh * hzl;
    // slow music: the figure fades in gradually; fast music: it snaps in
    const tau = Math.min(0.35, Math.max(0.04, 2 / (this.eta * Math.max(wDom, 1)))) * (1.8 - 1.3 * flow);
    const a = 1 - Math.exp(-dt / tau);
    for (let k = 0; k < K; k++) w[k] += (target[k] - w[k]) * a;
    // shaker gain rides the loudness (10 s reference); on-resonance notes shake harder
    this.ampRef = Math.max(Math.sqrt(amp2), this.ampRef * Math.exp(-dt / 10), 0.02);
    const res = Math.min(1, this.rawAccel(L, lam, drive) / Math.max(this.rawAccel(Lh * 1.0005, lam, drive), 1e-12));
    const accT = (Math.sqrt(amp2) / this.ampRef) * (0.55 + 0.45 * Math.sqrt(res));
    this.accel += (accT - this.accel) * (1 - Math.exp(-dt / 0.06));
    this.dirty = true;
  }

  /** writes the response texture when the weights changed */
  encode(enc: GPUCommandEncoder): void {
    if (!this.ready || !this.dirty) return;
    this.dirty = false;
    const q = this.g.device.queue, N = PLATE_RES;
    if (this.geometry === 'square') {
      const { P, K } = this.meta.square;
      const B = this.Bm;
      B.fill(0);
      let wmax = 0;
      for (let k = 0; k < K; k++) wmax = Math.max(wmax, Math.abs(this.wSq[k]));
      const cut = wmax * 1e-3;
      this.nActive = 0;
      for (let k = 0; k < K; k++) {
        const wk = this.wSq[k];
        if (Math.abs(wk) <= cut) continue;
        this.nActive++;
        const o = k * P * P;
        for (let i = 0; i < P * P; i++) B[i] += wk * this.sq[o + i];
      }
      q.writeBuffer(this.bufB, 0, B as Float32Array<ArrayBuffer>);
      const p = enc.beginComputePass();
      p.setPipeline(this.p1); p.setBindGroup(0, this.bg1);
      p.dispatchWorkgroups(Math.ceil(N / 64), P);
      p.setPipeline(this.p2); p.setBindGroup(0, this.bg2);
      p.dispatchWorkgroups(N / 8, N / 8);
      p.end();
    } else {
      const { K, n } = this.meta.circle;
      // the strongest weights (centre drive makes most of them negligible)
      const idx: number[] = [];
      let wmax = 0;
      for (let k = 0; k < K; k++) wmax = Math.max(wmax, Math.abs(this.wCi[k]));
      for (let k = 0; k < K; k++) if (Math.abs(this.wCi[k]) > wmax * 1e-3) idx.push(k);
      idx.sort((a, b) => Math.abs(this.wCi[b]) - Math.abs(this.wCi[a]));
      const cnt = Math.min(MAX_ACTIVE, idx.length);
      for (let j = 0; j < cnt; j++) {
        const k = idx[j];
        this.actU32[j * 4] = k;
        this.actData[j * 4 + 1] = n[k];
        this.actData[j * 4 + 2] = this.wCi[k];
      }
      this.nActive = cnt;
      q.writeBuffer(this.bufAct, 0, this.actData as Float32Array<ArrayBuffer>, 0, Math.max(4, cnt * 4));
      q.writeBuffer(this.bufDimsC, 0, new Uint32Array([cnt, N, this.meta.circle.NR, 0]));
      const p = enc.beginComputePass();
      p.setPipeline(this.pc); p.setBindGroup(0, this.bgc);
      p.dispatchWorkgroups(N / 8, N / 8);
      p.end();
    }
  }

  get activeModes(): number {
    return this.nActive;
  }
}
