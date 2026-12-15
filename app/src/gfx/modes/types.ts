import type { Gpu } from '../gpu';

export interface VisualMode {
  readonly id: string;
  readonly name: string;
  /** feedback trail amount this mode looks best with (0..1) */
  readonly feedback: number;
  /** plate geometry family preferred by the director: 'square' | 'circle' | 'free' */
  readonly geometry: 'square' | 'circle' | 'free';
  /** create resources and compile pipelines (async, so compiling never stalls the frames already being drawn) */
  init(gpu: Gpu): Promise<void>;
  /** draw one frame into the HDR target */
  render(enc: GPUCommandEncoder, target: GPUTextureView, gpu: Gpu): void;
  /** optional: particles etc. re-seed on big musical changes */
  kick?(strength: number, rMin?: number, rMax?: number, width?: number): void;
}
