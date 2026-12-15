// Scrubber that is also the structure timeline: sections (muted tints, same label = same tint), energy curve,
// downbeat ticks, played region and playhead. Click or drag to seek.

import type { TrackMap } from '../ai/trackmap';

const TINTS = ['#4f7f76', '#7a6a8f', '#8a7356', '#5d7896', '#6f8a5a', '#8f5f63'];

export class Timeline {
  private ctx: CanvasRenderingContext2D;
  private hoverX = -1;
  constructor(private canvas: HTMLCanvasElement, onSeek: (frac: number) => void, private getMap: () => TrackMap | null) {
    this.ctx = canvas.getContext('2d')!;
    let dragging = false;
    const seek = (e: PointerEvent) => {
      const r = canvas.getBoundingClientRect();
      onSeek(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)));
    };
    canvas.addEventListener('pointerdown', (e) => { dragging = true; canvas.setPointerCapture(e.pointerId); seek(e); });
    canvas.addEventListener('pointermove', (e) => {
      const r = canvas.getBoundingClientRect();
      this.hoverX = (e.clientX - r.left) / r.width;
      if (dragging) seek(e);
    });
    canvas.addEventListener('pointerup', () => (dragging = false));
    canvas.addEventListener('pointerleave', () => (this.hoverX = -1));
  }

  /** frac: playback position 0..1 (or -1 for a live source); level: live level for the meter */
  draw(frac: number, duration: number, level: number, status: string): void {
    const c = this.canvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(c.clientWidth * dpr), h = Math.floor(c.clientHeight * dpr);
    if (!w || !h) return;
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const g = this.ctx;
    g.clearRect(0, 0, w, h);
    g.font = `${11 * dpr}px Geist, system-ui, sans-serif`;
    g.textBaseline = 'middle';
    const map = this.getMap();
    if (frac < 0) {
      // live input: a level meter
      g.fillStyle = 'rgba(111,214,190,0.18)';
      g.fillRect(0, 0, w * Math.min(1, level), h);
      g.fillStyle = 'rgba(226,238,234,0.6)';
      g.fillText('Live input', 10 * dpr, h / 2);
      return;
    }
    if (map && duration > 0) {
      const X = (s: number) => (s / duration) * w;
      const labels = [...new Set(map.sections.map((s) => s.label))].sort();
      for (const s of map.sections) {
        g.fillStyle = TINTS[labels.indexOf(s.label) % TINTS.length];
        g.globalAlpha = 0.16 + 0.22 * s.energy;
        g.fillRect(X(s.start), 0, X(s.end) - X(s.start), h);
        g.globalAlpha = 0.9;
        g.fillRect(X(s.start), 0, dpr, h);
        g.globalAlpha = 0.75;
        g.fillStyle = '#e6ece9';
        if (X(s.end) - X(s.start) > 18 * dpr) g.fillText(s.label, X(s.start) + 5 * dpr, 9 * dpr);
      }
      g.globalAlpha = 1;
      g.strokeStyle = 'rgba(226,238,234,0.55)';
      g.lineWidth = dpr;
      g.beginPath();
      map.energy.values.forEach((v, i) => {
        const x = X(i * map.energy.hop), y = h - 3 * dpr - v * (h - 16 * dpr);
        if (i) g.lineTo(x, y);
        else g.moveTo(x, y);
      });
      g.stroke();
      g.fillStyle = 'rgba(226,238,234,0.28)';
      for (const b of map.downbeats) g.fillRect(X(b), h - 4 * dpr, dpr, 4 * dpr);
    } else if (status) {
      g.fillStyle = 'rgba(226,238,234,0.5)';
      g.fillText(status, 10 * dpr, h / 2);
    }
    // played region + playhead
    g.fillStyle = 'rgba(111,214,190,0.10)';
    g.fillRect(0, 0, frac * w, h);
    g.fillStyle = '#6fd6be';
    g.fillRect(frac * w - dpr, 0, 2 * dpr, h);
    if (this.hoverX >= 0) {
      g.fillStyle = 'rgba(226,238,234,0.35)';
      g.fillRect(this.hoverX * w, 0, dpr, h);
    }
  }
}
