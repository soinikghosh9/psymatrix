declare module 'essentia.js/dist/essentia-wasm.es.js' {
  export const EssentiaWASM: unknown;
}
declare module 'essentia.js/dist/essentia.js-model.es.js' {
  export class EssentiaTFInputExtractor {
    constructor(wasm: unknown, extractorType: string, verbose?: boolean);
    computeFrameWise(audio: Float32Array, hopSize?: number): unknown;
  }
  export class TensorflowMusiCNN {
    constructor(tf: unknown, modelUrl: string, verbose?: boolean);
    initialize(): Promise<void>;
    predict(features: unknown, zeroPadding?: boolean): Promise<number[][]>;
  }
}
