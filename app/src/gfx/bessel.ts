// Bessel J_n lookup table (for the GPU) and the zeros j_{n,s} used to pick circular-plate modes.

export const BESSEL_ORDERS = 24;
export const BESSEL_SAMPLES = 2048;
export const BESSEL_XMAX = 64;

// J_n(x) = (1/π) ∫_0^π cos(nτ − x sin τ) dτ, Simpson's rule (accurate to ~1e-6 for x <= 64 with 400 panels).
export function besselJ(n: number, x: number, panels = 400): number {
  const h = Math.PI / panels;
  let s = 0;
  for (let i = 0; i <= panels; i++) {
    const t = i * h;
    const w = i === 0 || i === panels ? 1 : i % 2 ? 4 : 2;
    s += w * Math.cos(n * t - x * Math.sin(t));
  }
  return (s * h) / 3 / Math.PI;
}

export function besselLut(): Float32Array {
  const lut = new Float32Array(BESSEL_ORDERS * BESSEL_SAMPLES);
  for (let n = 0; n < BESSEL_ORDERS; n++) {
    for (let i = 0; i < BESSEL_SAMPLES; i++) {
      lut[n * BESSEL_SAMPLES + i] = besselJ(n, (i / (BESSEL_SAMPLES - 1)) * BESSEL_XMAX, 160);
    }
  }
  return lut;
}

/** zeros[n][s-1] = j_{n,s}, for n < orders, s <= count, all below xmax. */
export function besselZeros(orders = 16, count = 10, xmax = 60): number[][] {
  const zeros: number[][] = [];
  for (let n = 0; n < orders; n++) {
    const z: number[] = [];
    let x0 = 0.5, f0 = besselJ(n, x0, 200);
    for (let x = 0.55; x < xmax && z.length < count; x += 0.05) {
      const f1 = besselJ(n, x, 200);
      if (f0 * f1 < 0) {
        let a = x0, b = x, fa = f0;
        for (let it = 0; it < 30; it++) {
          const m = 0.5 * (a + b), fm = besselJ(n, m, 200);
          if (fa * fm <= 0) b = m;
          else { a = m; fa = fm; }
        }
        z.push(0.5 * (a + b));
      }
      x0 = x; f0 = f1;
    }
    zeros.push(z);
  }
  return zeros;
}
