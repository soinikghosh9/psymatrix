// WebGPU device/canvas setup, the shared uniform + Bessel bind group, and small pipeline helpers.

import { besselLut } from './bessel';
import { COMMON_WGSL, U_VEC4 } from './common';
import { PLATE_RES } from './plate';

export const HDR: GPUTextureFormat = 'rgba16float';

export class Gpu {
  device!: GPUDevice;
  ctx!: GPUCanvasContext;
  format!: GPUTextureFormat;
  canvas: HTMLCanvasElement;
  sharedLayout!: GPUBindGroupLayout;
  shared!: GPUBindGroup;
  uniformBuf!: GPUBuffer;
  /** physical plate response (r = w, g = dw/dx, b = dw/dy), written by PlateModel, read by every look */
  plateTex!: GPUTexture;
  readonly uniforms = new Float32Array(U_VEC4 * 4);
  width = 1;
  height = 1;
  renderScale = 1;
  /** internal render size (scene textures) */
  rw = 1;
  rh = 1;
  private shaderCache = new Map<string, GPUShaderModule>();
  /** adapter description, e.g. "nvidia blackwell" or "intel xe-lpg" */
  adapterName = '';
  integrated = false;
  // GPU timing (Perform CHOP analogue): timestamp queries around the whole frame
  gpuMs = 0;
  private qs: GPUQuerySet | null = null;
  private qResolve!: GPUBuffer;
  private qRead!: GPUBuffer;
  private qPending = false;
  // async canvas snapshot (no main-thread GPU sync)
  private snapBuf: GPUBuffer | null = null;
  private snapPending = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  async init(): Promise<void> {
    if (!navigator.gpu) throw new Error('WebGPU is not available. Use Chrome or Edge 113+ with hardware acceleration on.');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter found.');
    const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
    this.adapterName = info ? `${info.vendor} ${info.architecture}`.trim() : 'unknown';
    this.integrated = !!info && /intel|qualcomm|apple/i.test(info.vendor) && !/nvidia/i.test(info.vendor);
    const ts = adapter.features.has('timestamp-query');
    this.device = await adapter.requestDevice({
      requiredFeatures: ts ? ['timestamp-query'] : [],
      requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize },
    });
    if (ts) {
      this.qs = this.device.createQuerySet({ type: 'timestamp', count: 2 });
      this.qResolve = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      this.qRead = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    this.device.lost.then((info) => console.error('WebGPU device lost:', info.message));
    let nErr = 0;
    this.device.addEventListener('uncapturederror', (e) => {
      if (nErr++ < 4) console.error('[gpu]', (e as GPUUncapturedErrorEvent).error.message);
    });
    this.ctx = this.canvas.getContext('webgpu') as GPUCanvasContext;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device: this.device, format: this.format, alphaMode: 'opaque', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });

    this.uniformBuf = this.device.createBuffer({ size: this.uniforms.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const lut = besselLut();
    const lutBuf = this.device.createBuffer({ size: lut.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(lutBuf, 0, lut as Float32Array<ArrayBuffer>);
    const all = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE;
    this.sharedLayout = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: all, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: all, texture: {} },
        { binding: 3, visibility: all, sampler: {} },
      ],
    });
    this.plateTex = this.device.createTexture({ size: [PLATE_RES, PLATE_RES], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC, label: 'plate' });
    const plateSmp = this.device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.shared = this.device.createBindGroup({
      layout: this.sharedLayout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: lutBuf } },
        { binding: 2, resource: this.plateTex.createView() },
        { binding: 3, resource: plateSmp },
      ],
    });
    this.resize();
  }

  /** returns true if the size changed */
  resize(): boolean {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const max = this.device ? Math.min(this.device.limits.maxTextureDimension2D, 4096) : 4096;
    const w = Math.max(1, Math.min(max, Math.floor(this.canvas.clientWidth * dpr)));
    const h = Math.max(1, Math.min(max, Math.floor(this.canvas.clientHeight * dpr)));
    const rw = Math.max(1, Math.floor(w * this.renderScale));
    const rh = Math.max(1, Math.floor(h * this.renderScale));
    if (w === this.width && h === this.height && rw === this.rw && rh === this.rh) return false;
    this.canvas.width = this.width = w;
    this.canvas.height = this.height = h;
    this.rw = rw;
    this.rh = rh;
    return true;
  }

  module(code: string, label: string): GPUShaderModule {
    const key = label + code.length;
    let m = this.shaderCache.get(key);
    if (!m) {
      m = this.device.createShaderModule({ code: COMMON_WGSL + code, label });
      m.getCompilationInfo().then((info) => {
        for (const msg of info.messages) {
          if (msg.type === 'error') console.error(`[${label}] ${msg.lineNum}:${msg.linePos} ${msg.message}`);
        }
      });
      this.shaderCache.set(key, m);
    }
    return m;
  }

  layout(entries: GPUBindGroupLayoutEntry[]): GPUBindGroupLayout {
    return this.device.createBindGroupLayout({ entries });
  }

  pipelineLayout(...groups: GPUBindGroupLayout[]): GPUPipelineLayout {
    return this.device.createPipelineLayout({ bindGroupLayouts: [this.sharedLayout, ...groups] });
  }

  // Pipelines are always created with the async variants: Dawn compiles them on worker threads, so the queue keeps
  // presenting frames (the sync variants compile on the GPU process's main thread and stall every submit behind them).
  fullscreenPipeline(code: string, label: string, format: GPUTextureFormat, groups: GPUBindGroupLayout[], blend?: GPUBlendState): Promise<GPURenderPipeline> {
    const module = this.module(code, label);
    return this.device.createRenderPipelineAsync({
      label,
      layout: this.pipelineLayout(...groups),
      vertex: { module, entryPoint: 'vsFull' },
      fragment: { module, entryPoint: 'fs', targets: [{ format, blend }] },
      primitive: { topology: 'triangle-list' },
    });
  }

  texture(w: number, h: number, format: GPUTextureFormat = HDR, label = ''): GPUTexture {
    return this.device.createTexture({
      label,
      size: [w, h],
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
  }

  /** empty compute passes carrying the frame's begin/end timestamps */
  timeBegin(enc: GPUCommandEncoder): void {
    if (!this.qs || this.qPending) return;
    enc.beginComputePass({ timestampWrites: { querySet: this.qs, beginningOfPassWriteIndex: 0 } }).end();
    this.timing = true;
  }
  private timing = false;
  timeEnd(enc: GPUCommandEncoder): void {
    if (!this.qs || !this.timing) return;
    enc.beginComputePass({ timestampWrites: { querySet: this.qs, endOfPassWriteIndex: 1 } }).end();
    enc.resolveQuerySet(this.qs, 0, 2, this.qResolve, 0);
    enc.copyBufferToBuffer(this.qResolve, 0, this.qRead, 0, 16);
  }
  afterSubmit(): void {
    if (!this.timing) return;
    this.timing = false;
    this.qPending = true;
    this.qRead.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigUint64Array(this.qRead.getMappedRange());
      const ms = Number(t[1] - t[0]) / 1e6;
      this.qRead.unmap();
      if (ms > 0 && ms < 1000) this.gpuMs += (ms - this.gpuMs) * 0.2;
      this.qPending = false;
    }).catch(() => (this.qPending = false));
  }

  /**
   * Encode a copy of the current canvas texture; after submit, resolves with a small JPEG data URL. Uses an async
   * buffer map instead of drawImage(canvas), which would stall the main thread waiting for the GPU.
   */
  snapshot(enc: GPUCommandEncoder, outW: number, outH: number): (() => Promise<string>) | null {
    if (this.snapPending) return null;
    const tex = this.ctx.getCurrentTexture();
    const w = tex.width, h = tex.height;
    const bpr = Math.ceil((w * 4) / 256) * 256;
    if (!this.snapBuf || this.snapBuf.size < bpr * h) {
      this.snapBuf?.destroy();
      this.snapBuf = this.device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    enc.copyTextureToBuffer({ texture: tex }, { buffer: this.snapBuf, bytesPerRow: bpr }, [w, h]);
    this.snapPending = true;
    const buf = this.snapBuf;
    const bgra = this.format === 'bgra8unorm';
    return async () => {
      try {
        await buf.mapAsync(GPUMapMode.READ);
        const src = new Uint8Array(buf.getMappedRange());
        const c = document.createElement('canvas');
        c.width = outW; c.height = outH;
        const g = c.getContext('2d')!;
        const img = g.createImageData(outW, outH);
        const crop = Math.min(w, h * (outW / outH)), cropH = crop * (outH / outW);
        const x0 = (w - crop) / 2, y0 = (h - cropH) / 2;
        for (let y = 0; y < outH; y++) {
          const sy = Math.floor(y0 + (y / outH) * cropH);
          for (let x = 0; x < outW; x++) {
            const sx = Math.floor(x0 + (x / outW) * crop);
            const si = sy * bpr + sx * 4, di = (y * outW + x) * 4;
            img.data[di] = src[si + (bgra ? 2 : 0)];
            img.data[di + 1] = src[si + 1];
            img.data[di + 2] = src[si + (bgra ? 0 : 2)];
            img.data[di + 3] = 255;
          }
        }
        buf.unmap();
        g.putImageData(img, 0, 0);
        return c.toDataURL('image/jpeg', 0.82);
      } finally {
        this.snapPending = false;
      }
    };
  }

  writeUniforms(): void {
    this.device.queue.writeBuffer(this.uniformBuf, 0, this.uniforms);
  }
}

export const ADDITIVE: GPUBlendState = {
  color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
  alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
};

export function pass(enc: GPUCommandEncoder, view: GPUTextureView, clear: GPUColor | null = { r: 0, g: 0, b: 0, a: 1 }): GPURenderPassEncoder {
  return enc.beginRenderPass({
    colorAttachments: [{ view, loadOp: clear ? 'clear' : 'load', clearValue: clear ?? undefined, storeOp: 'store' }],
  });
}
