// A visual mode that is a single fullscreen fragment shader over the shared uniforms.

import { type Gpu, HDR, pass } from '../gpu';
import type { VisualMode } from './types';

export class FragmentMode implements VisualMode {
  private pipe!: GPURenderPipeline;
  constructor(
    readonly id: string,
    readonly name: string,
    private wgsl: string,
    readonly feedback: number,
    readonly geometry: 'square' | 'circle' | 'free',
  ) {}

  async init(g: Gpu): Promise<void> {
    this.pipe = await g.fullscreenPipeline(this.wgsl, this.id, HDR, []);
  }

  render(enc: GPUCommandEncoder, target: GPUTextureView, g: Gpu): void {
    const p = pass(enc, target);
    p.setPipeline(this.pipe);
    p.setBindGroup(0, g.shared);
    p.draw(3);
    p.end();
  }
}
