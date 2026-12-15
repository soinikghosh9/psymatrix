// Mode 1: Chladni sand plate.
// Physics: grains leave the plate where the local acceleration amplitude exceeds g, hop a random distance that grows
// with the excess and drift down ∇|z|; below 1 g they creep slowly downhill. Louder drive -> thinner lines.
// The acceleration is the plate's own forced response (plate.ts): large only when a note sits on a resonance, so
// figures form on resonant notes and freeze between them. Hop length scales as (a/w)^2/g, i.e. 1/f^2. A drum hit
// shakes the plate broadband (all modes at once, nearly uniform rms), so it scatters grains everywhere a little
// and the figure re-sharpens afterwards.
// Rendering: grains are splatted into a density texture; density -> pile height field -> lit sand (key light,
// screen-space self-shadow, ambient occlusion, specular glints) on a brushed anodised plate.

import { ADDITIVE, type Gpu, HDR, pass } from '../gpu';
import type { VisualMode } from './types';

const SIM_WGSL = /* wgsl */ `
struct P { pos: vec2f, vel: vec2f };
@group(1) @binding(0) var<storage, read_write> parts: array<P>;
@group(1) @binding(1) var<uniform> sim: vec4f; // count, frame, respawnFrac, substep

fn inPlate(p: vec2f) -> bool {
  if (uPlateShape() > 0.5) { return length(p) < 0.985; }
  return all(abs(p) < vec2f(0.985));
}
fn spawn(id: u32, f: u32) -> vec2f {
  let a = rnd(id * 7u + f * 1315423911u);
  let b = rnd(id * 13u + f * 2654435761u + 17u);
  if (uPlateShape() > 0.5) { let r = sqrt(a) * 0.98; let t = b * TAU; return vec2f(cos(t), sin(t)) * r; }
  return vec2f(a, b) * 1.96 - 0.98;
}

@compute @workgroup_size(256) fn simStep(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  if (id >= u32(sim.x)) { return; }
  let f = u32(sim.y) * 4u + u32(sim.w);
  var q = parts[id];
  if (rnd(id ^ (f * 9781u)) < sim.z || !inPlate(q.pos)) { q.pos = spawn(id, f); q.vel = vec2f(0.0); }
  let fg = fieldGrad(q.pos);
  let z = fg.x;
  let gz = fg.yz;
  // Peak acceleration at the antinodes, in g: the plate's resonant response times the shaker gain (Intensity).
  // The field is normalised to rms 0.4 (antinode |z| ~ 1.1).
  let ph = uPhys();
  let G = ph.y * (1.3 + 3.0 * uIntensity());
  // broadband drum transient: near-uniform shaking that decays within ~0.1 s
  let bb = 1.15 * exp(-uKickAge() * 10.0) * (0.4 + uIntensity()) * min(1.0, 0.3 + uKick());
  let gam = sqrt(pow(abs(z) * (1.0 / 1.1) * G, 2.0) + bb * bb); // local acceleration amplitude (units of g)
  let excess = max(gam - 1.0, 0.0);          // grains leave the plate above 1 g
  let r = vec2f(rnd(id * 3u + f * 7919u), rnd(id * 5u + f * 104729u)) - 0.5;
  let gl = length(gz);
  let dir = select(vec2f(0.0), -sign(z) * gz / gl, gl > 1e-4); // downhill in |z|
  // airborne grains: random hop that grows with the excess (saturating), biased downhill (net effect of many
  // bounces on a tilted, accelerating surface). Below 1 g a grain still creeps downhill: the plate's oscillating
  // tilt makes it slide a little each cycle, slower as the shaking fades towards the nodal line.
  let ex = min(excess, 3.0);
  let hs = ph.z;                             // (a / w)^2 / g relative to a 220 Hz note
  // real hops are far shorter than the nodal spacing, so each grain settles on its nearest nodal line
  let hop = r * ex * 0.0022 * hs;
  let bias = dir * (0.0022 * min(excess, 2.0) * sqrt(hs) + 0.0001 * min(abs(z) * G / 1.1, 1.0));
  let airborne = step(1e-5, excess);
  // grains keep jostling where they land (neighbours, plate texture), so the lines have a real width
  let r2 = vec2f(rnd(id * 11u + f * 4513u), rnd(id * 17u + f * 6967u)) - 0.5;
  let jit = r2 * 0.001 * (0.3 + min(gam, 1.0));
  q.vel = q.vel * mix(0.3, 0.6, airborne) + hop + bias + jit;
  q.vel = clamp(q.vel, vec2f(-0.02), vec2f(0.02));
  q.pos += q.vel;
  if (uPlateShape() > 0.5) {
    let l = length(q.pos);
    if (l > 0.98) { q.pos *= 0.98 / l; q.vel *= -0.3; }
  } else { q.pos = clamp(q.pos, vec2f(-0.98), vec2f(0.98)); }
  parts[id] = q;
}
`;

const DRAW_WGSL = /* wgsl */ `
struct P { pos: vec2f, vel: vec2f };
@group(1) @binding(0) var<storage, read> parts: array<P>;

struct PV { @builtin(position) pos: vec4f };
@vertex fn vsPart(@builtin(vertex_index) vi: u32) -> PV {
  let q = parts[vi];
  let r = uRes();
  let px = q.pos * min(r.x, r.y) * 0.46 / (0.5 * r); // fixed plate size: a physical plate does not zoom
  var o: PV;
  o.pos = vec4f(px.x, -px.y, 0.0, 1.0);
  return o;
}
@fragment fn fsPart() -> @location(0) vec4f { return vec4f(1.0, 0.0, 0.0, 1.0); }
`;

const SHADE_WGSL = /* wgsl */ `
@group(1) @binding(0) var dens: texture_2d<f32>;
@group(1) @binding(1) var smp: sampler;

fn H(uv: vec2f) -> f32 {
  let d = textureSampleLevel(dens, smp, uv, 0.0).r;
  return 1.0 - exp(-d * 0.11);   // saturating pile height from grain count
}
fn Hs(uv: vec2f, px: vec2f) -> f32 {
  return (H(uv) * 4.0 + H(uv + vec2f(px.x, 0.0)) + H(uv - vec2f(px.x, 0.0)) + H(uv + vec2f(0.0, px.y)) + H(uv - vec2f(0.0, px.y))) / 8.0;
}

@fragment fn fs(i: VOut) -> @location(0) vec4f {
  let res = uRes();
  let px = 1.0 / res;
  let p = centred(i.uv) / 0.92;
  let circ = uPlateShape() > 0.5;
  let dEdge = select(max(abs(p.x), abs(p.y)), length(p), circ);
  let L = normalize(vec3f(-0.55, -0.62, 0.56));
  let keyCol = vec3f(1.0, 0.95, 0.88);
  let rimCol = pal(0.55 + uHue());

  // ---- plate: dark anodised aluminium, brushed along x, faint shimmer at antinodes ----
  let z = field(p);
  let brush = vnoise(vec2f(p.x * 3.0, p.y * 900.0)) * 0.6 + vnoise(vec2f(p.x * 9.0, p.y * 2400.0)) * 0.4;
  let nPlate = normalize(vec3f(0.0, (brush - 0.5) * 0.05, 1.0) + vec3f(z * sin(uTime() * 40.0) * 0.004 * uLevel()));
  let hv = normalize(L + vec3f(0.0, 0.0, 1.0));
  let aniso = pow(max(dot(nPlate, hv), 0.0), 60.0) * (0.25 + 0.5 * brush);
  let plate = vec3f(0.028, 0.03, 0.034) * (0.8 + 0.4 * brush) + keyCol * aniso * 0.18 + rimCol * 0.012;

  // ---- sand height field ----
  // bilinear taps at 1.5 px already low-pass the grain density, so 5 taps replace the 25 of a blurred stencil
  let h = Hs(i.uv, px);
  let hx = H(i.uv + vec2f(px.x * 1.5, 0.0)) - H(i.uv - vec2f(px.x * 1.5, 0.0));
  let hy = H(i.uv + vec2f(0.0, px.y * 1.5)) - H(i.uv - vec2f(0.0, px.y * 1.5));
  let n = normalize(vec3f(-hx * 2.2, hy * 2.2, 1.0));
  // screen-space soft shadow: march toward the light and compare heights
  var sh = 1.0;
  let dir = normalize(vec2f(L.x, -L.y)) * px * 3.5;
  for (var s = 1; s <= 4; s++) {
    let hh = H(i.uv + dir * f32(s));
    sh = min(sh, 1.0 - clamp((hh - h - f32(s) * 0.02) * 3.0, 0.0, 0.7));
  }
  // ambient occlusion from the wider neighbourhood
  let wide = (H(i.uv + vec2f(6.0, 0.0) * px) + H(i.uv - vec2f(6.0, 0.0) * px) + H(i.uv + vec2f(0.0, 6.0) * px) + H(i.uv - vec2f(0.0, 6.0) * px)) * 0.25;
  let ao = clamp(1.0 - (wide - h) * 0.8, 0.55, 1.0);
  let albedo = mix(vec3f(0.80, 0.74, 0.62), pal(0.15 + length(p) * 0.4 + uHue()), uSat() * 0.3);
  let dif = max(dot(n, L) * 0.8 + 0.2, 0.0);
  let glintSeed = hash21(floor(i.uv * res) + floor(uTime() * 6.0));
  let glint = step(0.985, glintSeed) * pow(max(dot(n, hv), 0.0), 20.0) * 1.6;
  let rim = pow(1.0 - n.z, 2.0) * 0.6;
  var sand = albedo * (keyCol * dif * sh * 0.75 + vec3f(0.08)) * ao + rimCol * rim * 0.35 + keyCol * glint * h;
  sand *= 1.05 + 0.3 * uLevel();

  let cover = smoothstep(0.02, 0.22, h);
  var col = mix(plate * mix(1.0, 0.6, smoothstep(0.0, 0.3, wide)), sand, cover);
  let edge = smoothstep(0.985, 1.0, dEdge);
  col = mix(col, keyCol * 0.22 * (0.4 + uKick()), edge * (1.0 - step(1.0, dEdge)));
  // kick: a ring of light sweeps across the plate and the sand catches it; hats glint the grains
  let kr = shock(length(p), uKickAge(), 1.8, 0.09);
  col += (keyCol * 0.18 * (1.0 - cover) + albedo * 0.55 * cover) * kr;
  col += keyCol * glint * h * 2.0 * exp(-uHatAge() * 12.0);
  if (dEdge > 1.0) {
    col = pal(0.6 + uHue()) * exp(-(dEdge - 1.0) * 30.0) * (0.03 + uBass() * 0.08);
  }
  return vec4f(col, 1.0);
}
`;

export class SandMode implements VisualMode {
  readonly id = 'sand';
  readonly name = 'Chladni sand plate';
  readonly feedback = 0.0;
  readonly geometry = 'free' as const;
  count = 1_000_000;
  private frame = 0;
  private respawn = 0.00002;
  private g!: Gpu;
  private buf!: GPUBuffer;
  private simBuf!: GPUBuffer;
  private simLayout!: GPUBindGroupLayout;
  private drawLayout!: GPUBindGroupLayout;
  private shadeLayout!: GPUBindGroupLayout;
  private bg!: GPUBindGroup;
  private drawBg!: GPUBindGroup;
  private shadeBg!: GPUBindGroup;
  private pStep!: GPUComputePipeline;
  private pSplat!: GPURenderPipeline;
  private pShade!: GPURenderPipeline;
  private dens: GPUTexture | null = null;
  private sampler!: GPUSampler;
  private acc = 0;
  private simData = new Float32Array(64 * 5);
  private densView!: GPUTextureView;

  async init(g: Gpu): Promise<void> {
    this.g = g;
    const S = GPUShaderStage;
    this.simLayout = g.layout([
      { binding: 0, visibility: S.COMPUTE, buffer: { type: 'storage' } },
      { binding: 1, visibility: S.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
    ]);
    this.drawLayout = g.layout([{ binding: 0, visibility: S.VERTEX, buffer: { type: 'read-only-storage' } }]);
    this.shadeLayout = g.layout([
      { binding: 0, visibility: S.FRAGMENT, texture: {} },
      { binding: 1, visibility: S.FRAGMENT, sampler: {} },
    ]);
    this.sampler = g.device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.simBuf = g.device.createBuffer({ size: 256 * 5, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const draw = g.module(DRAW_WGSL, 'sand-splat');
    [this.pStep, this.pSplat, this.pShade] = await Promise.all([
      g.device.createComputePipelineAsync({ layout: g.pipelineLayout(this.simLayout), compute: { module: g.module(SIM_WGSL, 'sand-sim'), entryPoint: 'simStep' } }),
      g.device.createRenderPipelineAsync({
        layout: g.pipelineLayout(this.drawLayout),
        vertex: { module: draw, entryPoint: 'vsPart' },
        fragment: { module: draw, entryPoint: 'fsPart', targets: [{ format: 'r16float', blend: ADDITIVE }] },
        primitive: { topology: 'point-list' },
      }),
      g.fullscreenPipeline(SHADE_WGSL, 'sand-shade', HDR, [this.shadeLayout]),
    ]);
    this.setCount(this.count);
  }

  /** (re)allocate the grain buffer */
  setCount(n: number): void {
    const g = this.g;
    this.count = n;
    if (!this.pStep) return; // still compiling: init() allocates with this count when it finishes
    this.buf?.destroy();
    const init = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) {
      init[i * 4] = Math.random() * 1.96 - 0.98;
      init[i * 4 + 1] = Math.random() * 1.96 - 0.98;
    }
    this.buf = g.device.createBuffer({ size: init.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    g.device.queue.writeBuffer(this.buf, 0, init);
    this.bg = g.device.createBindGroup({ layout: this.simLayout, entries: [{ binding: 0, resource: { buffer: this.buf } }, { binding: 1, resource: { buffer: this.simBuf, size: 16 } }] });
    this.drawBg = g.device.createBindGroup({ layout: this.drawLayout, entries: [{ binding: 0, resource: { buffer: this.buf } }] });
  }

  private ensureDensity(): void {
    const g = this.g;
    if (this.dens && this.dens.width === g.rw && this.dens.height === g.rh) return;
    this.dens?.destroy();
    this.dens = g.device.createTexture({ size: [g.rw, g.rh], format: 'r16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.densView = this.dens.createView();
    this.shadeBg = g.device.createBindGroup({ layout: this.shadeLayout, entries: [{ binding: 0, resource: this.densView }, { binding: 1, resource: this.sampler }] });
  }

  reseed(frac: number): void {
    this.respawn = Math.max(this.respawn, frac);
  }

  render(enc: GPUCommandEncoder, target: GPUTextureView, g: Gpu): void {
    this.frame++;
    this.ensureDensity();
    // fixed 240 Hz physics, independent of display fps
    this.acc += Math.min(g.uniforms[3], 0.1) * 240;
    const SUB = Math.min(5, Math.floor(this.acc));
    this.acc -= SUB;
    const data = this.simData;
    for (let s = 0; s < SUB; s++) {
      const o = s * 64;
      data[o] = this.count; data[o + 1] = this.frame; data[o + 2] = s === 0 ? this.respawn : 0; data[o + 3] = s;
    }
    if (SUB > 0) {
      g.device.queue.writeBuffer(this.simBuf, 0, data, 0, 64 * SUB);
      this.respawn = Math.max(0.00002, this.respawn * 0.8);
      const c = enc.beginComputePass();
      c.setPipeline(this.pStep);
      c.setBindGroup(0, g.shared);
      for (let s = 0; s < SUB; s++) {
        c.setBindGroup(1, this.bg, [s * 256]);
        c.dispatchWorkgroups(Math.ceil(this.count / 256));
      }
      c.end();
    }
    const sp = enc.beginRenderPass({ colorAttachments: [{ view: this.densView, loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 0 }, storeOp: 'store' }] });
    sp.setPipeline(this.pSplat);
    sp.setBindGroup(0, g.shared);
    sp.setBindGroup(1, this.drawBg);
    sp.draw(this.count);
    sp.end();
    const p = pass(enc, target);
    p.setPipeline(this.pShade);
    p.setBindGroup(0, g.shared);
    p.setBindGroup(1, this.shadeBg);
    p.draw(3);
    p.end();
  }
}
