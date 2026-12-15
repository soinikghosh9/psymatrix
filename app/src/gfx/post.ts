// Post chain: mode cross-fade + feedback trails -> bloom (dual filter) -> tonemap, chromatic aberration, grain -> canvas.

import { Gpu, HDR, pass } from './gpu';

const POST_WGSL = /* wgsl */ `
@group(1) @binding(0) var t0: texture_2d<f32>;
@group(1) @binding(1) var t1: texture_2d<f32>;
@group(1) @binding(2) var t2: texture_2d<f32>;
@group(1) @binding(3) var smp: sampler;
@group(1) @binding(4) var<uniform> pp: vec4f;

// t0 = current scene, t1 = previous scene (transition), t2 = previous feedback frame
// pp = (sceneMix, feedbackAmount, fbZoom, fbRot)
@fragment fn combine(i: VOut) -> @location(0) vec4f {
  let a = textureSampleLevel(t0, smp, i.uv, 0.0).rgb;
  let b = textureSampleLevel(t1, smp, i.uv, 0.0).rgb;
  let scene = mix(b, a, pp.x);
  let r = uRes();
  var q = (i.uv - 0.5) * r;
  q = rot2(pp.w) * q / pp.z;
  let warp = vec2f(fbm(i.uv * 3.0 + uTime() * 0.1), fbm(i.uv * 3.0 - uTime() * 0.1)) - 0.5;
  let fuv = q / r + 0.5 + warp * uWarp() * 0.01;
  let prev = textureSampleLevel(t2, smp, fuv, 0.0).rgb;
  let col = max(scene, prev * pp.y) + scene * 0.0;
  return vec4f(col, 1.0);
}

// 13-tap downsample (Jimenez 2014); pp.x = 1 on the first level applies a soft threshold
@fragment fn down(i: VOut) -> @location(0) vec4f {
  let ts = 1.0 / vec2f(textureDimensions(t0));
  let uv = i.uv;
  let a = textureSampleLevel(t0, smp, uv + ts * vec2f(-2.0, -2.0), 0.0).rgb;
  let b = textureSampleLevel(t0, smp, uv + ts * vec2f(0.0, -2.0), 0.0).rgb;
  let c = textureSampleLevel(t0, smp, uv + ts * vec2f(2.0, -2.0), 0.0).rgb;
  let d = textureSampleLevel(t0, smp, uv + ts * vec2f(-2.0, 0.0), 0.0).rgb;
  let e = textureSampleLevel(t0, smp, uv, 0.0).rgb;
  let f = textureSampleLevel(t0, smp, uv + ts * vec2f(2.0, 0.0), 0.0).rgb;
  let g = textureSampleLevel(t0, smp, uv + ts * vec2f(-2.0, 2.0), 0.0).rgb;
  let h = textureSampleLevel(t0, smp, uv + ts * vec2f(0.0, 2.0), 0.0).rgb;
  let k = textureSampleLevel(t0, smp, uv + ts * vec2f(2.0, 2.0), 0.0).rgb;
  let l = textureSampleLevel(t0, smp, uv + ts * vec2f(-1.0, -1.0), 0.0).rgb;
  let m = textureSampleLevel(t0, smp, uv + ts * vec2f(1.0, -1.0), 0.0).rgb;
  let n = textureSampleLevel(t0, smp, uv + ts * vec2f(-1.0, 1.0), 0.0).rgb;
  let o = textureSampleLevel(t0, smp, uv + ts * vec2f(1.0, 1.0), 0.0).rgb;
  var col = e * 0.125 + (a + c + g + k) * 0.03125 + (b + d + f + h) * 0.0625 + (l + m + n + o) * 0.125;
  if (pp.x > 0.5) {
    let br = max(col.r, max(col.g, col.b));
    let knee = 0.5;
    let soft = clamp(br - 0.6 + knee, 0.0, 2.0 * knee);
    let w = max(soft * soft / (4.0 * knee + 1e-4), br - 0.6) / max(br, 1e-4);
    col = min(col * w, vec3f(40.0));
  }
  return vec4f(col, 1.0);
}

// 3x3 tent upsample, added onto the next-larger level (additive blend)
@fragment fn up(i: VOut) -> @location(0) vec4f {
  let ts = 1.0 / vec2f(textureDimensions(t0));
  var s = vec3f(0.0);
  s += textureSampleLevel(t0, smp, i.uv + ts * vec2f(-1.0, -1.0), 0.0).rgb;
  s += textureSampleLevel(t0, smp, i.uv + ts * vec2f(0.0, -1.0), 0.0).rgb * 2.0;
  s += textureSampleLevel(t0, smp, i.uv + ts * vec2f(1.0, -1.0), 0.0).rgb;
  s += textureSampleLevel(t0, smp, i.uv + ts * vec2f(-1.0, 0.0), 0.0).rgb * 2.0;
  s += textureSampleLevel(t0, smp, i.uv, 0.0).rgb * 4.0;
  s += textureSampleLevel(t0, smp, i.uv + ts * vec2f(1.0, 0.0), 0.0).rgb * 2.0;
  s += textureSampleLevel(t0, smp, i.uv + ts * vec2f(-1.0, 1.0), 0.0).rgb;
  s += textureSampleLevel(t0, smp, i.uv + ts * vec2f(0.0, 1.0), 0.0).rgb * 2.0;
  s += textureSampleLevel(t0, smp, i.uv + ts * vec2f(1.0, 1.0), 0.0).rgb;
  return vec4f(s / 16.0 * pp.x, 1.0);
}

fn aces(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

// t0 = feedback/scene, t1 = bloom; pp = (bloomStrength, exposure, grain, vignette)
@fragment fn finalPass(i: VOut) -> @location(0) vec4f {
  let dir = i.uv - 0.5;
  let ab = uAberr() * 0.006;
  let r = textureSampleLevel(t0, smp, i.uv - dir * ab, 0.0).r + textureSampleLevel(t1, smp, i.uv - dir * ab * 1.5, 0.0).r * pp.x;
  let g = textureSampleLevel(t0, smp, i.uv, 0.0).g + textureSampleLevel(t1, smp, i.uv, 0.0).g * pp.x;
  let b = textureSampleLevel(t0, smp, i.uv + dir * ab, 0.0).b + textureSampleLevel(t1, smp, i.uv + dir * ab * 1.5, 0.0).b * pp.x;
  var col = aces(vec3f(r, g, b) * pp.y);
  col *= 1.0 - pp.w * dot(dir, dir) * 1.6;
  let n = hash21(i.uv * uRes() + fract(uTime() * 13.1) * 100.0) - 0.5;
  col += n * pp.z;
  col = pow(max(col, vec3f(0.0)), vec3f(1.0 / 1.05));
  return vec4f(col, 1.0);
}
`;

const LEVELS = 6;

export class Post {
  private gpu: Gpu;
  private layout!: GPUBindGroupLayout;
  private sampler!: GPUSampler;
  private pCombine!: GPURenderPipeline;
  private pDown!: GPURenderPipeline;
  private pUp!: GPURenderPipeline;
  private pFinal!: GPURenderPipeline;
  sceneA!: GPUTexture;
  sceneB!: GPUTexture;
  viewA!: GPUTextureView;
  viewB!: GPUTextureView;
  private fb: GPUTexture[] = [];
  private fbIdx = 0;
  private mips: GPUTexture[] = [];
  private ubufs: GPUBuffer[] = [];
  private dummy!: GPUTexture;
  bloomStrength = 0.9;
  exposure = 1.0;
  grain = 0.025;
  vignette = 0.6;

  constructor(gpu: Gpu) {
    this.gpu = gpu;
  }

  async init(): Promise<void> {
    const g = this.gpu;
    const F = GPUShaderStage.FRAGMENT;
    this.layout = g.layout([
      { binding: 0, visibility: F, texture: {} },
      { binding: 1, visibility: F, texture: {} },
      { binding: 2, visibility: F, texture: {} },
      { binding: 3, visibility: F, sampler: {} },
      { binding: 4, visibility: F, buffer: { type: 'uniform' } },
    ]);
    this.sampler = g.device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    const module = g.module(POST_WGSL, 'post');
    const mk = (entry: string, format: GPUTextureFormat, blend?: GPUBlendState) =>
      g.device.createRenderPipelineAsync({
        layout: g.pipelineLayout(this.layout),
        vertex: { module, entryPoint: 'vsFull' },
        fragment: { module, entryPoint: entry, targets: [{ format, blend }] },
        primitive: { topology: 'triangle-list' },
      });
    [this.pCombine, this.pDown, this.pUp, this.pFinal] = await Promise.all([
      mk('combine', HDR),
      mk('down', HDR),
      mk('up', HDR, {
        color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
      }),
      mk('finalPass', g.format),
    ]);
    for (let i = 0; i < 2 + LEVELS * 2 + 1; i++) {
      this.ubufs.push(g.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    }
    this.dummy = g.texture(1, 1, HDR, 'dummy');
    this.resize();
  }

  resize(): void {
    const g = this.gpu;
    [this.sceneA, this.sceneB, ...this.fb, ...this.mips].forEach((t) => t?.destroy());
    this.groups.clear();
    this.views.clear();
    this.sceneA = g.texture(g.rw, g.rh, HDR, 'sceneA');
    this.sceneB = g.texture(g.rw, g.rh, HDR, 'sceneB');
    this.viewA = this.sceneA.createView();
    this.viewB = this.sceneB.createView();
    this.fb = [g.texture(g.rw, g.rh, HDR, 'fb0'), g.texture(g.rw, g.rh, HDR, 'fb1')];
    this.mips = [];
    let w = g.rw, h = g.rh;
    for (let i = 0; i < LEVELS; i++) {
      w = Math.max(1, w >> 1);
      h = Math.max(1, h >> 1);
      this.mips.push(g.texture(w, h, HDR, 'bloom' + i));
    }
    // clear feedback textures
    const enc = g.device.createCommandEncoder();
    for (const t of this.fb) pass(enc, t.createView()).end();
    g.device.queue.submit([enc.finish()]);
  }

  // bind groups depend only on the textures, so they are cached (rebuilt on resize); per-pass values go through a
  // reused Float32Array into each pass's own small uniform buffer
  private groups = new Map<string, GPUBindGroup>();
  private views = new Map<GPUTexture, GPUTextureView>();
  private vals = new Float32Array(4);
  private bind(a: GPUTexture, b: GPUTexture, c: GPUTexture, ub: number, v0: number, v1 = 0, v2 = 0, v3 = 0): GPUBindGroup {
    const buf = this.ubufs[ub];
    this.vals[0] = v0; this.vals[1] = v1; this.vals[2] = v2; this.vals[3] = v3;
    this.gpu.device.queue.writeBuffer(buf, 0, this.vals);
    const key = `${ub}|${a.label}|${b.label}|${c.label}`;
    let g = this.groups.get(key);
    if (!g) {
      g = this.gpu.device.createBindGroup({
        layout: this.layout,
        entries: [
          { binding: 0, resource: a.createView() },
          { binding: 1, resource: b.createView() },
          { binding: 2, resource: c.createView() },
          { binding: 3, resource: this.sampler },
          { binding: 4, resource: { buffer: buf } },
        ],
      });
      this.groups.set(key, g);
    }
    return g;
  }

  private draw(enc: GPUCommandEncoder, pipe: GPURenderPipeline, target: GPUTexture | GPUTextureView, bg: GPUBindGroup, clear = true): void {
    let view: GPUTextureView;
    if (target instanceof GPUTexture) {
      view = this.views.get(target) ?? target.createView();
      this.views.set(target, view);
    } else view = target;
    const p = pass(enc, view, clear ? { r: 0, g: 0, b: 0, a: 1 } : null);
    p.setPipeline(pipe);
    p.setBindGroup(0, this.gpu.shared);
    p.setBindGroup(1, bg);
    p.draw(3);
    p.end();
  }

  /** sceneMix: 1 = only sceneA. fb = (amount, zoom, rot) */
  run(enc: GPUCommandEncoder, sceneMix: number, fbAmount: number, fbZoom: number, fbRot: number): void {
    const prev = this.fb[this.fbIdx];
    const cur = this.fb[1 - this.fbIdx];
    this.fbIdx = 1 - this.fbIdx;
    this.draw(enc, this.pCombine, cur, this.bind(this.sceneA, this.sceneB, prev, 0, sceneMix, fbAmount, fbZoom, fbRot));

    let src = cur;
    for (let i = 0; i < LEVELS; i++) {
      this.draw(enc, this.pDown, this.mips[i], this.bind(src, this.dummy, this.dummy, 1 + i, i === 0 ? 1 : 0));
      src = this.mips[i];
    }
    for (let i = LEVELS - 1; i > 0; i--) {
      this.draw(enc, this.pUp, this.mips[i - 1], this.bind(this.mips[i], this.dummy, this.dummy, 1 + LEVELS + i, 1), false);
    }
    const view = this.gpu.ctx.getCurrentTexture().createView();
    this.draw(enc, this.pFinal, view, this.bind(cur, this.mips[0], this.dummy, 1 + 2 * LEVELS, this.bloomStrength, this.exposure, this.grain, this.vignette));
  }
}
