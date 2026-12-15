// Worker wrapper around the offline structure analysis.
import { analyse } from './structure';

self.onmessage = (e: MessageEvent) => {
  const { L, R, sampleRate } = e.data as { L: Float32Array; R: Float32Array; sampleRate: number };
  try {
    const map = analyse(L, R, sampleRate, (p) => (self as unknown as Worker).postMessage({ type: 'progress', p }));
    (self as unknown as Worker).postMessage({ type: 'done', map });
  } catch (err) {
    (self as unknown as Worker).postMessage({ type: 'error', message: String(err) });
  }
};
