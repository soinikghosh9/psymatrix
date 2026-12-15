import { defineConfig } from 'vite';

// Cross-origin isolation is required for SharedArrayBuffer (audio ring + feature ring).
// COEP "credentialless" still lets us fetch CORS-enabled CDN/model files.
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'credentialless',
};

export default defineConfig({
  server: { port: 5178, headers: isolation },
  preview: { port: 5179, headers: isolation },
  worker: { format: 'es' },
  build: { target: 'es2022' },
});
