// Hairline icons (16 px grid, 1.4 px stroke) and look glyphs.

const P: Record<string, string> = {
  grid: '<rect x="2.5" y="2.5" width="4.5" height="4.5" rx="1"/><rect x="9" y="2.5" width="4.5" height="4.5" rx="1"/><rect x="2.5" y="9" width="4.5" height="4.5" rx="1"/><rect x="9" y="9" width="4.5" height="4.5" rx="1"/>',
  sliders: '<path d="M2.5 4.5h7M12.5 4.5h1M2.5 11.5h1M6.5 11.5h7"/><circle cx="11" cy="4.5" r="1.5"/><circle cx="5" cy="11.5" r="1.5"/>',
  pulse: '<path d="M1.5 8.5h3l1.8-4.5 3 8 1.9-3.5h3.3"/>',
  keyboard: '<rect x="1.5" y="4" width="13" height="8.5" rx="1.5"/><path d="M4 7h.01M6.5 7h.01M9 7h.01M11.5 7h.01M5 10h6"/>',
  expand: '<path d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10"/>',
  close: '<path d="M4 4l8 8M12 4l-8 8"/>',
  play: '<path d="M5 3.2v9.6l8-4.8z" fill="currentColor" stroke="none"/>',
  pause: '<rect x="4" y="3" width="2.6" height="10" rx=".6" fill="currentColor" stroke="none"/><rect x="9.4" y="3" width="2.6" height="10" rx=".6" fill="currentColor" stroke="none"/>',
  mic: '<rect x="5.5" y="1.8" width="5" height="8" rx="2.5"/><path d="M3 7.5a5 5 0 0 0 10 0M8 12.5v2"/>',
  monitor: '<rect x="1.8" y="2.5" width="12.4" height="8.5" rx="1.3"/><path d="M5.5 13.8h5M8 11v2.8"/>',
  wave: '<path d="M2 8v0M4.4 6v4M6.8 3.5v9M9.2 5.2v5.6M11.6 6.6v2.8M14 8v0"/>',
};

export function icon(name: string): string {
  return `<svg class="i" viewBox="0 0 16 16" aria-hidden="true">${P[name] ?? ''}</svg>`;
}

/** Replace every [data-icon] element's content with its SVG. */
export function hydrateIcons(root: ParentNode = document): void {
  root.querySelectorAll<HTMLElement>('[data-icon]').forEach((el) => {
    el.innerHTML = icon(el.dataset.icon!) + (el.dataset.iconLabel ?? '');
  });
}

export function setIcon(el: HTMLElement, name: string): void {
  el.dataset.icon = name;
  el.innerHTML = icon(name);
}

// Look glyphs: small hairline drawings in the accent, shown until a live thumbnail exists.
const A = 'var(--accent)';
const T = 'var(--text-2)';
function svg(inner: string): string {
  return `<svg viewBox="0 0 120 80" fill="none" stroke-width="1" stroke-linecap="round">${inner}</svg>`;
}
function chladni(): string {
  let d = '';
  for (let i = 0; i <= 60; i++) {
    const x = 30 + i, t = i / 60;
    d += `${i ? 'L' : 'M'}${x},${40 + 22 * Math.sin(t * Math.PI * 3) * Math.cos(t * Math.PI)}`;
  }
  return svg(`<rect x="30" y="10" width="60" height="60" stroke="${T}" opacity=".5"/><path d="${d}" stroke="${A}"/><path d="M30,40 Q60,10 90,40 Q60,70 30,40" stroke="${A}" opacity=".6"/>`);
}
function petals(n: number, r: number): string {
  let s = '';
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    const x = 60 + Math.cos(a) * r, y = 40 + Math.sin(a) * r;
    s += `<ellipse cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" rx="4.5" ry="7" transform="rotate(${((a * 180) / Math.PI + 90).toFixed(0)} ${x.toFixed(1)} ${y.toFixed(1)})" stroke="${A}"/>`;
  }
  return s;
}
export const LOOK_GLYPHS: Record<string, string> = {
  sand: chladni(),
  water: svg(`<circle cx="60" cy="40" r="31" stroke="${T}" opacity=".5"/>${petals(12, 17)}<circle cx="60" cy="40" r="5" stroke="${A}"/>`),
  contour: svg([10, 16, 22, 28].map((r, i) => `<circle cx="60" cy="40" r="${r}" stroke="hsl(${i * 70 + 160} 45% 65%)"/>`).join('') + `<circle cx="60" cy="40" r="31" stroke="${T}" opacity=".5"/>`),
  psy: svg(Array.from({ length: 8 }, (_, i) => `<path d="M60,40 L${(60 + 30 * Math.cos((i * Math.PI) / 4)).toFixed(1)},${(40 + 30 * Math.sin((i * Math.PI) / 4)).toFixed(1)}" stroke="${A}" opacity=".7"/>`).join('') + `<circle cx="60" cy="40" r="14" stroke="${A}"/><circle cx="60" cy="40" r="26" stroke="${T}" opacity=".5"/>`),
  sacred: svg(`<path d="M60,10 L86,25 L86,55 L60,70 L34,55 L34,25 Z" stroke="${T}" opacity=".6"/><path d="M60,10 L60,70 M34,25 L86,55 M86,25 L34,55" stroke="${A}"/><circle cx="60" cy="40" r="12" stroke="${A}"/>`),
  lattice: svg(`<circle cx="60" cy="40" r="31" stroke="${T}" opacity=".5"/>` + [[60, 40, 8], [60, 18, 4], [79, 51, 4], [41, 51, 4], [79, 29, 3], [41, 29, 3], [60, 62, 3]].map(([x, y, r]) => `<circle cx="${x}" cy="${y}" r="${r}" stroke="${A}"/><circle cx="${x}" cy="${y}" r="${r / 3}" fill="${A}" stroke="none"/>`).join('')),
};
