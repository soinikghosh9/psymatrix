// Analysis panel: spectrum (32 log bands, AGC'd) with the three spectral peaks, chroma strip, onset lights,
// and mono readouts of the numbers that drive the visuals.

import { F, N_LOG } from '../audio/layout';
import type { Director } from '../ai/director';

const NOTE = ['C', 'C♯', 'D', 'E♭', 'E', 'F', 'F♯', 'G', 'A♭', 'A', 'B♭', 'B'];

export class Hud {
  visible = false;
  private ctx: CanvasRenderingContext2D;
  private lights: Record<string, HTMLElement> = {};
  private flash: Record<string, number> = { kick: 0, snare: 0, hat: 0, beat: 0 };
  private lastText = 0;

  constructor(private canvas: HTMLCanvasElement, private readouts: HTMLElement, onsets: HTMLElement, private fpsEl: HTMLElement) {
    this.ctx = canvas.getContext('2d')!;
    onsets.querySelectorAll<HTMLElement>('[data-k]').forEach((el) => (this.lights[el.dataset.k!] = el));
  }

  private accent = '';
  private muted = '';
  draw(f: Float32Array, d: Director, fps: number, perf = ''): void {
    const hits: Record<string, number> = { kick: f[F.KICK_HIT], snare: f[F.SNARE_HIT], hat: f[F.HAT_HIT], beat: f[F.BEAT_HIT] };
    for (const k in hits) {
      this.flash[k] = hits[k] ? 1 : this.flash[k] * 0.82;
      this.lights[k]?.classList.toggle('hit', this.flash[k] > 0.35);
    }
    if (!this.visible) return;
    const c = this.canvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(c.clientWidth * dpr), h = Math.floor(c.clientHeight * dpr);
    if (!w || !h) return;
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const g = this.ctx;
    if (!this.accent) {
      const css = getComputedStyle(document.documentElement);
      this.accent = css.getPropertyValue('--accent').trim() || '#6fd6be';
      this.muted = css.getPropertyValue('--muted').trim() || '#84918d';
    }
    const accent = this.accent, muted = this.muted;
    g.clearRect(0, 0, w, h);
    const chromaH = 7 * dpr, gap = 5 * dpr;
    const sh = h - chromaH - gap - 2 * dpr;
    const bw = w / N_LOG;
    g.fillStyle = muted;
    g.globalAlpha = 0.55;
    for (let i = 0; i < N_LOG; i++) {
      const v = d.log[i];
      g.fillRect(i * bw + dpr, sh - v * (sh - 4 * dpr), bw - 2 * dpr, v * (sh - 4 * dpr));
    }
    g.globalAlpha = 1;
    g.fillStyle = accent;
    const fx = (hz: number) => (Math.log(hz / 30) / Math.log(16000 / 30)) * w;
    for (let i = 0; i < 3; i++) {
      const hz = f[F.P1_HZ + i * 2];
      if (hz > 0) {
        g.globalAlpha = 1 - i * 0.3;
        g.fillRect(fx(hz) - dpr * 0.5, 2 * dpr, dpr, sh - 2 * dpr);
      }
    }
    g.globalAlpha = 1;
    const cw = w / 12;
    for (let i = 0; i < 12; i++) {
      g.fillStyle = accent;
      g.globalAlpha = 0.12 + 0.88 * d.chroma[i];
      g.fillRect(i * cw + dpr, h - chromaH, cw - 2 * dpr, chromaH);
    }
    g.globalAlpha = 1;

    const now = performance.now();
    if (now - this.lastText < 100) return;
    this.lastText = now;
    this.fpsEl.textContent = `${fps.toFixed(0)} fps`;
    const hz = (v: number) => (v > 0 ? `${v.toFixed(0)} Hz` : '–');
    const pk = f[F.P1_HZ] > 0 ? `${hz(f[F.P1_HZ])} · ${NOTE[(Math.round(12 * Math.log2(f[F.P1_HZ] / 440) + 69) % 12 + 12) % 12]}` : '–';
    const rows: [string, string][] = [
      ['Loudness', `${f[F.LUFS].toFixed(1)} LUFS`],
      ['Tempo', `${d.bpm.toFixed(1)} BPM · ${f[F.BEAT_CONF].toFixed(2)}`],
      ['Key', d.keyName],
      ['Dominant', pk],
      ['f0 (YIN)', f[F.F0_CONF] > 0.5 ? hz(f[F.F0]) : '–'],
      ['Centroid', hz(f[F.CENTROID])],
      ['Tonalness', (1 - f[F.FLATNESS]).toFixed(2)],
      ['Stereo width', f[F.WIDTH].toFixed(2)],
      ['Plate mode', d.modeLabel],
      ['DSP', `${f[F.DSP_MS].toFixed(2)} ms / hop`],
      ['Frame', perf],
    ];
    this.readouts.innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
  }
}
