import { AudioEngine } from './audio/engine';
import { F, FLEN } from './audio/layout';
import { Director, PALETTES } from './ai/director';
import type { TrackMap } from './ai/trackmap';
import { requestTrackMap, SidecarClient } from './ai/sidecar';
import { MlTagger } from './ai/ml';
import { Gpu } from './gfx/gpu';
import { Post } from './gfx/post';
import { PlateModel, PLATE_PRESETS } from './gfx/plate';
import { FragmentMode } from './gfx/modes/frag';
import { SandMode } from './gfx/modes/sand';
import { WaterMode, type WaterDrive } from './gfx/modes/water';
import { CONTOUR_WGSL, LATTICE_WGSL, PSY_WGSL, SACRED_WGSL } from './gfx/modes/shaders';
import type { VisualMode } from './gfx/modes/types';
import { Hud } from './ui/hud';
import { Timeline } from './ui/timeline';
import { Recorder } from './ui/recorder';
import { hydrateIcons, LOOK_GLYPHS, setIcon } from './ui/icons';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

// ---------------------------------------------------------------- state
const engine = new AudioEngine();
const gpu = new Gpu($('gfx') as HTMLCanvasElement);
const post = new Post(gpu);
const director = new Director();
const sidecar = new SidecarClient();
const ml = new MlTagger();
const recorder = new Recorder();
const hud = new Hud($('spec') as HTMLCanvasElement, $('readouts'), $('onsets'), $('fps'));
let trackMap: TrackMap | null = null;
let sidecarMap: TrackMap | null = null;
let mapStatus = '';

const sand = new SandMode();
const plate = new PlateModel();
const water = new WaterMode();
const modes: VisualMode[] = [
  sand,
  water,
  new FragmentMode('contour', 'Spectral contour mandala', CONTOUR_WGSL, 0.35, 'circle'),
  new FragmentMode('psy', 'Psychedelic fields', PSY_WGSL, 0.35, 'circle'),
  new FragmentMode('sacred', 'Sacred geometry', SACRED_WGSL, 0.3, 'circle'),
  new FragmentMode('lattice', 'Visionary lattice', LATTICE_WGSL, 0.2, 'circle'),
];
const LOOK_INFO: Record<string, { desc: string; tag: string }> = {
  sand: { desc: 'Grains hop off the moving plate and settle on its nodal lines.', tag: 'Plate eigenmodes · hop model' },
  water: { desc: 'A resonant water dish lit by two ring lights, with caustics on the floor.', tag: 'Wave equation · Fresnel optics' },
  contour: { desc: 'Every level of the vibration field traced in its own colour.', tag: 'Iso-contours of the field' },
  psy: { desc: 'Kaleidoscopic colour folding with the harmony and the bass.', tag: 'Domain warp · symmetry N' },
  sacred: { desc: 'A crystalline fractal folding in 3D, orbiting with the beat.', tag: 'Raymarched IFS' },
  lattice: { desc: 'A hyperbolic net of eyes flowing with the music.', tag: 'Poincaré disk {p, q}' },
};
const MODE_PALETTE: Record<string, string> = { sand: 'aurora', water: 'cymascope', contour: 'neon', psy: 'neon', sacred: 'deep', lattice: 'ember' };
const AUTO_ORDER = [1, 2, 0, 3, 5, 4];
let cur = 1;
let prev = -1;
let pendingMode = -1;
let transition = 1;
let lastSwitch = 0;
let plateShape: 'square' | 'circle' = 'square';
let started = false;
let trails = 1;
let aspect = 'fill';
const thumbs: Record<string, string> = {};
let modeSince = 0;

// ---------------------------------------------------------------- settings persistence
interface Settings { palette: string; variant: number; plate: string; f0: number; drive: WaterDrive; grains: number; intensity: number;
  trails: number; bloom: number; scale: number; av: number; auto: boolean; aspect: string; panels: string[];
  plateModel: string; material: string; eta: number; tune: number }
const DEFAULTS: Settings = { palette: 'auto', variant: 0, plate: 'square', f0: 2.5, drive: 'modal', grains: 1000000, intensity: 0.6,
  trails: 1, bloom: 0.9, scale: 1, av: 0, auto: true, aspect: 'fill', panels: [],
  plateModel: 'kirchhoff', material: 'steel', eta: 0.008, tune: 0 };
function loadSettings(): Settings {
  try {
    const saved = JSON.parse(localStorage.getItem('psymatrix.settings') || '{}');
    // v3.8: the old default loss factor (0.02) made the plate's modes overlap (rings round the driver, no figures)
    if (saved.eta === 0.02) delete saved.eta;
    if (saved.grains === 600000 && !saved.v39) delete saved.grains; // v3.9 raised the default to 1M
    return { ...DEFAULTS, ...saved };
  } catch { return { ...DEFAULTS }; }
}
const S = loadSettings();
function save(): void {
  try { localStorage.setItem('psymatrix.settings', JSON.stringify({ ...S, v39: true })); } catch { /* storage unavailable */ }
}
try { Object.assign(thumbs, JSON.parse(localStorage.getItem('psymatrix.thumbs') || '{}')); } catch { /* ignore */ }

// ---------------------------------------------------------------- helpers
const fmt = (s: number) => (isFinite(s) ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}` : '0:00');
let toastTimer = 0;
function toast(title: string, sub = ''): void {
  const t = $('toast');
  t.innerHTML = `${title}${sub ? `<small>${sub}</small>` : ''}`;
  t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => t.classList.remove('show'), 1400);
}
function notice(msg: string, actions: { label: string; run: () => void }[] = []): void {
  $('noticeText').textContent = msg;
  const box = $('noticeActions');
  box.innerHTML = '';
  for (const a of actions) {
    const b = document.createElement('button');
    b.textContent = a.label;
    b.onclick = () => { $('notice').hidden = true; a.run(); };
    box.appendChild(b);
  }
  $('notice').hidden = false;
}

// Windows' default input is often a virtual device (Waves SoundGrid, Stereo Mix, Voicemeeter...) that carries no
// signal. When the active input is silent, probe the other inputs and switch to the first one that has any.
let scanning = false;
async function findLiveInput(): Promise<void> {
  if (scanning) return;
  scanning = true;
  const silentName = engine.fileName;
  try {
    const all = await engine.listInputs();
    const current = engine.track?.getSettings().deviceId;
    const others = all.filter((d) => d.deviceId && !['default', 'communications'].includes(d.deviceId) && d.deviceId !== current);
    toast('Searching for a live input', `${others.length} other input${others.length === 1 ? '' : 's'}`);
    let best: { d: MediaDeviceInfo; db: number } | null = null;
    for (const d of others) {
      const db = await engine.probeInput(d.deviceId);
      console.info('[mic] probe', d.label, db.toFixed(1), 'dBFS');
      if (db > -100 && (!best || db > best.db)) best = { d, db };
    }
    if (best) {
      engine.micDeviceId = best.d.deviceId;
      await startSource('mic');
      notice(`${silentName} was silent, so Psymatrix switched to ${best.d.label || 'another input'} (peak ${best.db.toFixed(0)} dBFS). You can change it in Inspector > Input.`);
    } else {
      notice(`${silentName} is silent and no other input carried signal. Pick an input, or check Windows Settings > System > Sound > Input.`,
        others.map((d) => ({ label: d.label || 'Input', run: () => { engine.micDeviceId = d.deviceId; startSource('mic'); } })));
    }
  } finally {
    scanning = false;
  }
}
function showError(e: unknown): void {
  console.error(e);
  $('err').textContent = String((e as Error)?.message ?? e);
}
function segSet(id: string, value: string): void {
  $(id).querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.classList.toggle('on', (b.dataset.v ?? b.dataset.src) === value));
}
function segBind(id: string, fn: (v: string) => void): void {
  $(id).querySelectorAll<HTMLButtonElement>('button').forEach((b) => (b.onclick = () => fn(b.dataset.v ?? b.dataset.src!)));
}

// ---------------------------------------------------------------- modes and looks
function setMode(i: number, auto = false): void {
  if (i === cur) return;
  if (!modeLoaded[i]) {
    // still compiling in the background (only possible in the first seconds): switch as soon as it is ready
    loadOtherLooks();
    toast('Preparing look', modes[i].name);
    pendingMode = i;
    modeInit[i]!.then(() => { if (pendingMode === i) { pendingMode = -1; setMode(i, auto); } });
    return;
  }
  pendingMode = -1;
  prev = cur;
  cur = i;
  transition = 0;
  lastSwitch = performance.now();
  modeSince = performance.now();
  const m = modes[i];
  director.modePalette = MODE_PALETTE[m.id] ?? 'neon';
  director.geometry = m === sand ? plateShape : m.geometry === 'free' ? plateShape : m.geometry;
  if (auto) director.variant = Math.floor(Math.random() * 3);
  syncUi();
  if (started) toast(m.name, LOOK_INFO[m.id]?.tag ?? '');
}

function buildLooks(): void {
  const grid = $('lookGrid');
  grid.innerHTML = '';
  modes.forEach((m, i) => {
    const b = document.createElement('button');
    b.className = 'look';
    b.title = LOOK_INFO[m.id]?.desc ?? '';
    b.innerHTML = `<div class="thumb">${thumbs[m.id] ? `<img alt="" src="${thumbs[m.id]}">` : LOOK_GLYPHS[m.id] ?? ''}</div>
      <div class="meta"><div class="name">${m.name}</div><div class="tag mono">${LOOK_INFO[m.id]?.tag ?? ''}</div></div>
      <span class="key mono">${i + 1}</span>`;
    b.onclick = () => setMode(i);
    grid.appendChild(b);
  });
  syncUi();
}

// capture a live thumbnail of the current look once it has been on screen with sound for a few seconds
function maybeCaptureThumb(): void {
  const m = modes[cur];
  if (!started || thumbs[m.id + ':live'] || performance.now() - modeSince < 4000 || gpu.uniforms[4] < 0.25) return;
  thumbWanted = true; // the next frame encodes an async snapshot (no main-thread stall)
}

// ---------------------------------------------------------------- panels
type PanelId = 'looks' | 'inspector' | 'analysis' | 'keys';
const panelButtons: Record<string, string> = { looks: 'btnLooks', inspector: 'btnInspector', analysis: 'btnAnalysis', keys: 'btnKeys' };
function togglePanel(id: PanelId, force?: boolean): void {
  const el = $(id);
  const open = force ?? el.hidden;
  el.hidden = !open;
  if (id === 'looks') document.body.classList.toggle('looks-open', open);
  $(panelButtons[id])?.classList.toggle('on', open);
  if (id === 'analysis') hud.visible = open;
  if (id === 'looks' && open) buildLooks();
  if (id !== 'keys') {
    S.panels = (['looks', 'inspector', 'analysis'] as PanelId[]).filter((p) => !$(p).hidden);
    save();
  }
}
function anyPanelOpen(): boolean {
  // the docked Looks list may stay open while the chrome fades; only modal-ish panels keep the UI awake
  return (['inspector', 'keys'] as PanelId[]).some((p) => !$(p).hidden);
}

async function refreshInputs(): Promise<void> {
  try {
    const sel = $('micSelect') as HTMLSelectElement;
    const list = await engine.listInputs();
    sel.innerHTML = '<option value="">System default</option>' +
      list.filter((d) => d.deviceId && d.deviceId !== 'default').map((d, i) => `<option value="${d.deviceId}">${d.label || `Input ${i + 1}`}</option>`).join('');
    sel.value = [...sel.options].some((o) => o.value === engine.micDeviceId) ? engine.micDeviceId : '';
  } catch { /* enumerateDevices unavailable */ }
}

// ---------------------------------------------------------------- stage aspect
function applyAspect(): void {
  const st = $('stage');
  if (aspect === 'fill') {
    st.classList.remove('framed');
  } else {
    const [a, b] = aspect.split(':').map(Number);
    const W = window.innerWidth, H = window.innerHeight - (started ? 112 : 0);
    let w = W, h = (W * b) / a;
    if (h > H) { h = H; w = (H * a) / b; }
    st.classList.add('framed');
    st.style.setProperty('--sw', `${Math.floor(w)}px`);
    st.style.setProperty('--sh', `${Math.floor(h)}px`);
  }
  segSet('segAspect', aspect);
  if (gpu.device && gpu.resize()) post.resize();
}

// ---------------------------------------------------------------- sources
async function startSource(kind: string, file?: File): Promise<void> {
  try {
    await ready;
    if (!engine.ctx) throw new Error('The audio engine did not start. Reload the page; if it persists, check the console.');
    if (kind === 'file' && !file) { $('fileinput').click(); return; }
    if (kind === 'sample') {
      const b = await (await fetch('/test/structure.wav')).blob();
      file = new File([b], 'Test track (synthetic, 120 BPM).wav');
      kind = 'file';
    }
    if (kind === 'file' && file) {
      const el = await engine.playFile(file);
      el.onplay = el.onpause = () => setIcon($('play'), el.paused ? 'play' : 'pause');
      setIcon($('play'), 'pause');
      analyseFile(file);
    } else if (kind === 'mic') {
      await engine.useMic();
      refreshInputs();
      silenceWarned = false;
      $('notice').hidden = true;
      trackMap = sidecarMap = null; director.trackMap = null;
    } else if (kind === 'tab') {
      await engine.useTab();
      trackMap = sidecarMap = null; director.trackMap = null;
    }
    ml.attach(engine);
    $('trackName').textContent = engine.fileName;
    if (kind !== 'file') setIcon($('play'), 'pause');
    segSet('segSource', kind);
    if (!started) {
      started = true;
      for (const p of S.panels ?? []) togglePanel(p as PanelId, true);
      if (gpu.integrated) setTimeout(() => toast('Running on the integrated GPU', `${gpu.adapterName} · see Inspector › Performance`), 1800);
      document.body.classList.remove('pre');
      $('welcome').classList.add('out');
      setTimeout(() => ($('welcome').hidden = true), 700);
      applyAspect();
    }
    toast(modes[cur].name, LOOK_INFO[modes[cur].id]?.tag);
  } catch (e) {
    showError(e);
    notice(String((e as Error)?.message ?? e));
  }
}

async function analyseFile(file: File): Promise<void> {
  trackMap = sidecarMap = null;
  director.trackMap = null;
  mapStatus = 'Analysing structure…';
  // The in-browser map scored higher than librosa's defaults on the synthetic ground truth (beat F 0.75 vs 0.58,
  // boundary F 1.0 vs 0.67), so the sidecar map is only a fallback; earshot events merge into the active map.
  sidecar.analyse(file).then((m) => {
    if (!m || file.name !== engine.fileName) return;
    sidecarMap = m;
    if (!trackMap) { trackMap = m; director.trackMap = m; }
    sidecar.pollEvents(m, (events) => { if (trackMap) trackMap.events = events; });
  });
  try {
    const buf = await file.arrayBuffer();
    const audio = await engine.ctx.decodeAudioData(buf);
    const L = audio.getChannelData(0).slice();
    const R = (audio.numberOfChannels > 1 ? audio.getChannelData(1) : audio.getChannelData(0)).slice();
    const m = await requestTrackMap(L, R, audio.sampleRate, (p) => (mapStatus = `Analysing structure ${(p * 100).toFixed(0)}%`));
    if (file.name !== engine.fileName) return;
    m.events = (trackMap as TrackMap | null)?.events;
    trackMap = m;
    director.trackMap = m;
    mapStatus = '';
    $('trackMeta').textContent = `${m.bpm.toFixed(1)} BPM · ${m.sections.length} sections`;
  } catch (e) {
    mapStatus = 'Structure analysis failed';
    console.error(e);
  }
}

// play/pause: the file transport, or freeze/resume a live input
function togglePlay(): void {
  const el = engine.mediaElement;
  if (el) { el.paused ? el.play() : el.pause(); return; }
  if (engine.kind === 'mic' || engine.kind === 'tab') {
    engine.setLivePaused(!engine.livePaused);
    setIcon($('play'), engine.livePaused ? 'play' : 'pause');
    toast(engine.livePaused ? 'Input paused' : 'Input live');
  }
}

// a capture source that only delivers digital silence looks like a dead app: say so
let silentSecs = 0;
let silenceWarned = false;
let lastSilenceCheck = 0;
function silenceWatch(now: number): void {
  if (now - lastSilenceCheck < 1000) return;
  lastSilenceCheck = now;
  if (!started || engine.livePaused || (engine.kind !== 'mic' && engine.kind !== 'tab')) { silentSecs = 0; return; }
  silentSecs = engine.inputPeakDb(1) < -100 ? silentSecs + 1 : 0;
  if (silentSecs >= 3 && !silenceWarned) {
    silenceWarned = true;
    if (engine.kind === 'mic') findLiveInput();
    else notice('The shared tab is silent. Make sure Share tab audio was ticked and the tab is playing.');
  }
}

// ---------------------------------------------------------------- recording
let recBusy = false;
async function toggleRecord(): Promise<void> {
  const btn = $('rec');
  if (!recorder.active) {
    if (!started) return;
    if (recBusy) return;
    recBusy = true;
    try {
      const kind = await recorder.start(gpu.canvas, engine.audioStream());
      btn.classList.add('live');
      toast('Recording', kind);
    } catch (e) {
      showError(e);
      notice(`Recording could not start: ${(e as Error)?.message ?? e}`);
    } finally {
      recBusy = false;
    }
  } else {
    btn.classList.remove('live');
    $('recLabel').textContent = 'Saving…';
    try {
      const { url, name } = await recorder.stop(engine.fileName || 'psymatrix');
      const a = document.createElement('a');
      a.href = url; a.download = name; a.click();
      setTimeout(() => URL.revokeObjectURL(url), 60000);
      toast('Saved', name);
    } catch (e) {
      showError(e);
      notice(`The recording failed while encoding: ${(e as Error)?.message ?? e}`);
    }
    $('recLabel').textContent = 'Record';
  }
}

// ---------------------------------------------------------------- UI wiring
function syncUi(): void {
  document.querySelectorAll<HTMLButtonElement>('#lookGrid .look').forEach((b, i) => b.classList.toggle('on', i === cur));
  segSet('segVariant', String(director.variant));
  segSet('segPlate', plateShape);
  segSet('segModel', S.plateModel);
  segSet('segMaterial', S.material);
  $('inspector').dataset.model = S.plateModel;
  if (plate.ready) $('valTune').textContent = `${S.tune >= 0 ? '+' : ''}${S.tune.toFixed(1)} oct · f₁ ${Math.round(plate.fundamentalHz())} Hz`;
  segSet('segDrive', water.drive);
  segSet('segGrains', String(sand.count));
  segSet('segScale', String(gpu.renderScale));
  $('tglAuto').classList.toggle('on', director.autoScenes);
  document.querySelectorAll<HTMLButtonElement>('#swatches .swatch').forEach((b) => b.classList.toggle('on', b.dataset.v === director.palette));
  S.palette = director.palette; S.variant = director.variant; S.plate = plateShape; S.drive = water.drive; S.grains = sand.count;
  S.auto = director.autoScenes; S.scale = gpu.renderScale; S.aspect = aspect;
  save();
}

function range(id: string, valId: string, value: number, fmtV: (v: number) => string, fn: (v: number) => void): void {
  const r = $(id) as HTMLInputElement;
  r.value = String(value);
  $(valId).textContent = fmtV(value);
  r.oninput = () => { const v = +r.value; $(valId).textContent = fmtV(v); fn(v); save(); };
}

function buildUi(): void {
  hydrateIcons();
  const sw = $('swatches');
  const swatch = (name: string, cols: string[]) => {
    const b = document.createElement('button');
    b.className = 'swatch'; b.dataset.v = name;
    b.innerHTML = `<span class="dots">${cols.map((c) => `<i style="background:${c}"></i>`).join('')}</span>${name}`;
    b.onclick = () => { director.palette = name; syncUi(); };
    sw.appendChild(b);
  };
  const palCol = (p: number[][], t: number) => {
    const c = [0, 1, 2].map((k) => p[0][k] + p[1][k] * Math.cos(2 * Math.PI * (p[2][k] * t + p[3][k])));
    return `rgb(${c.map((v) => Math.round(Math.min(1, Math.max(0, v)) * 255)).join(',')})`;
  };
  swatch('auto', ['#84918d', '#b4c0bc', '#6fd6be']);
  for (const [name, p] of Object.entries(PALETTES)) swatch(name, [0.05, 0.35, 0.65].map((t) => palCol(p, t)));

  segBind('segVariant', (v) => { director.variant = +v; syncUi(); });
  segBind('segPlate', (v) => { plateShape = v as 'square' | 'circle'; if (modes[cur] === sand) director.geometry = plateShape; syncUi(); });
  segBind('segDrive', (v) => { water.drive = v as WaterDrive; syncUi(); });
  segBind('segGrains', (v) => { sand.setCount(+v); syncUi(); });
  segBind('segScale', (v) => { gpu.renderScale = +v; if (gpu.resize()) post.resize(); syncUi(); });
  segBind('segSource', (v) => startSource(v));
  segBind('segAspect', (v) => { aspect = v; applyAspect(); syncUi(); });
  $('tglAuto').onclick = () => { director.autoScenes = !director.autoScenes; syncUi(); };
  segBind('segModel', (v) => { S.plateModel = v; director.physicalPlate = v === 'kirchhoff'; save(); syncUi(); });
  segBind('segMaterial', (v) => { S.material = v; plate.preset = PLATE_PRESETS.find((p) => p.id === v) ?? PLATE_PRESETS[0]; save(); syncUi(); });
  range('rngEta', 'valEta', S.eta, (v) => v.toFixed(3), (v) => { plate.eta = v; S.eta = v; });
  range('rngTune', 'valTune', S.tune, (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)} oct`, (v) => { plate.scale = 2 ** v; S.tune = v; syncUi(); });
  range('rngF0', 'valF0', S.f0, (v) => v.toFixed(1), (v) => { director.plateF0 = v; S.f0 = v; });
  range('rngIntensity', 'valIntensity', S.intensity, (v) => v.toFixed(2), (v) => { director.intensity = v; S.intensity = v; });
  range('rngTrails', 'valTrails', S.trails, (v) => v.toFixed(2), (v) => { trails = v; S.trails = v; });
  range('rngBloom', 'valBloom', S.bloom, (v) => v.toFixed(2), (v) => { post.bloomStrength = v; S.bloom = v; });
  range('rngAv', 'valAv', S.av, (v) => `${v > 0 ? '+' : ''}${v} ms`, (v) => { engine.avOffsetMs = v; S.av = v; });

  document.querySelectorAll<HTMLButtonElement>('#welcome button[data-src]').forEach((b) => (b.onclick = () => startSource(b.dataset.src!)));
  ($('fileinput') as HTMLInputElement).onchange = (e) => {
    const f = (e.target as HTMLInputElement).files?.[0];
    if (f) startSource('file', f);
  };
  $('btnLooks').onclick = () => togglePanel('looks');
  $('btnInspector').onclick = () => togglePanel('inspector');
  $('btnAnalysis').onclick = () => togglePanel('analysis');
  $('btnKeys').onclick = () => togglePanel('keys');
  $('btnFull').onclick = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen());
  document.querySelectorAll<HTMLButtonElement>('[data-close]').forEach((b) => (b.onclick = () => togglePanel(b.dataset.close as PanelId, false)));
  $('keys').addEventListener('click', (e) => { if (e.target === $('keys')) togglePanel('keys', false); });
  $('play').onclick = () => togglePlay();
  $('noticeClose').onclick = () => ($('notice').hidden = true);
  $('rec').onclick = () => toggleRecord();
  ($('micSelect') as HTMLSelectElement).onchange = async (e) => {
    engine.micDeviceId = (e.target as HTMLSelectElement).value;
    if (engine.kind === 'mic' || !started) startSource('mic');
  };
  navigator.mediaDevices?.addEventListener?.('devicechange', () => refreshInputs());
  engine.onSourceEnded = (msg) => notice(`${msg}. Choose a source in the dock.`);

  window.addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('dragging'); });
  window.addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('dragging'); });
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    document.body.classList.remove('dragging');
    const f = e.dataTransfer?.files?.[0];
    if (f) startSource('file', f);
  });
  window.addEventListener('keydown', (e) => {
    if ((e.target as HTMLElement).tagName === 'INPUT') return;
    const k = e.key.toLowerCase();
    const el = engine.mediaElement;
    if (k >= '1' && k <= String(modes.length)) setMode(+k - 1);
    else if (k === 'v') { director.variant = (director.variant + 1) % 3; syncUi(); toast(`Variant ${'ABC'[director.variant]}`); }
    else if (k === 'p') {
      const names = ['auto', ...Object.keys(PALETTES)];
      director.palette = names[(names.indexOf(director.palette) + 1) % names.length];
      syncUi(); toast(`Palette · ${director.palette}`);
    } else if (k === 'g') {
      plateShape = plateShape === 'square' ? 'circle' : 'square';
      if (modes[cur] === sand) director.geometry = plateShape;
      syncUi(); toast(plateShape === 'square' ? 'Square plate' : 'Circular plate');
    } else if (k === 'a') { director.autoScenes = !director.autoScenes; syncUi(); toast(`Auto scenes ${director.autoScenes ? 'on' : 'off'}`); }
    else if (k === 'l') togglePanel('looks');
    else if (k === 'i') togglePanel('inspector');
    else if (k === 'h') togglePanel('analysis');
    else if (k === '?' || k === '/') togglePanel('keys');
    else if (k === 'r') toggleRecord();
    else if (k === 'f') document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
    else if (k === 'escape') (['looks', 'inspector', 'keys'] as PanelId[]).forEach((p) => togglePanel(p, false));
    else if (k === 'arrowright' && el) el.currentTime = Math.min(el.duration || 0, el.currentTime + 5);
    else if (k === 'arrowleft' && el) el.currentTime = Math.max(0, el.currentTime - 5);
    else if (k === ' ') { togglePlay(); e.preventDefault(); }
  });

  // chrome and cursor fade out when idle (not while a panel is open)
  let idle = 0;
  const wake = () => {
    document.body.classList.remove('idle');
    clearTimeout(idle);
    idle = window.setTimeout(() => {
      if (started && !anyPanelOpen()) document.body.classList.add('idle');
    }, 2800);
  };
  ['mousemove', 'keydown', 'pointerdown'].forEach((ev) => window.addEventListener(ev, wake));
  window.addEventListener('resize', () => { applyAspect(); if (gpu.resize()) post.resize(); });

  director.palette = S.palette; director.variant = S.variant; plateShape = S.plate as 'square' | 'circle';
  director.physicalPlate = S.plateModel === 'kirchhoff';
  plate.preset = PLATE_PRESETS.find((p) => p.id === S.material) ?? PLATE_PRESETS[0];
  plate.eta = S.eta; plate.scale = 2 ** S.tune;
  director.plateF0 = S.f0; director.intensity = S.intensity; director.autoScenes = S.auto;
  water.drive = S.drive; trails = S.trails; post.bloomStrength = S.bloom; gpu.renderScale = S.scale;
  engine.avOffsetMs = S.av; aspect = S.aspect;
  document.body.classList.add('pre');
}

function updateAiStatus(): void {
  const rows: [string, string][] = [
    ['Structure', trackMap ? `${trackMap.source} · ${trackMap.bpm.toFixed(1)} BPM · ${trackMap.sections.length} sections` : mapStatus || '–'],
    ['librosa', sidecarMap ? `${sidecarMap.bpm.toFixed(1)} BPM · ${sidecarMap.sections.length} sections` : sidecar.online ? 'on' : 'sidecar off'],
    ['earshot', sidecar.earshot.replace('earshot: ', '') || '–'],
    ['Mood model', ml.status],
    ['GPU', `${gpu.adapterName}${gpu.integrated ? ' (integrated)' : ''}`],
    ...(ml.tags ? Object.entries(ml.tags).map(([k, v]) => [k, v.toFixed(2)] as [string, string]) : []),
  ];
  $('aiStatus').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
  const perf: [string, string][] = [
    ['Frame rate', `${fps.toFixed(0)} fps`],
    ['CPU per frame', `${cpuMs.toFixed(1)} ms`],
    ['GPU per frame', gpu.gpuMs ? `${gpu.gpuMs.toFixed(1)} ms` : '–'],
    ['Canvas', `${gpu.width}×${gpu.height}`],
    ['Adapter', gpu.adapterName],
  ];
  $('perfInfo').innerHTML = perf.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
  $('gpuNote').hidden = !gpu.integrated;
}

// ---------------------------------------------------------------- hero demo drive
// Before a source is chosen, the hero shows the water dish driven by a slow drone: a new note every 4.5 s
// (a pentatonic walk), so the mandala keeps re-forming by resonance.
const demo = new Float32Array(FLEN);
const DEMO_NOTES = [220, 261.6, 293.7, 329.6, 392, 440, 523.3, 392, 329.6, 293.7];
let demoLastT = 0;
function demoFrame(t: number): Float32Array {
  demo.fill(0);
  const i = Math.floor(t / 4.5) % DEMO_NOTES.length;
  const hz = DEMO_NOTES[i];
  demo[F.TIME] = t;
  demo[F.LEVEL] = 0.5 + 0.08 * Math.sin(t * 0.7);
  demo[F.LUFS] = -18;
  demo[F.P1_HZ] = hz; demo[F.P1_A] = 0.9;
  demo[F.P2_HZ] = hz * 1.5; demo[F.P2_A] = 0.5;
  demo[F.FLATNESS] = 0.05;
  demo[F.CONSONANCE] = 0.9;
  demo[F.INTERVAL] = 7;
  demo[F.KEY] = 9; demo[F.MODE] = 0; demo[F.KEY_CONF] = 0.5;
  demo[F.BPM] = 60; demo[F.BEAT_PHASE] = t % 1; demo[F.BEAT_CONF] = 0.3;
  const beat = Math.floor(t) !== Math.floor(demoLastT);
  demo[F.BEAT_HIT] = beat ? 1 : 0;
  demo[F.KICK_HIT] = beat && Math.floor(t) % 4 === 0 ? 1 : 0;
  demo[F.KICK] = 0.4;
  demo[F.ONSET] = Math.floor(t / 4.5) !== Math.floor(demoLastT / 4.5) ? 1 : 0;
  for (let k = 0; k < 6; k++) demo[F.BANDS + k] = 0.35 + 0.1 * Math.sin(t * 0.5 + k);
  for (let k = 0; k < 32; k++) demo[F.LOG32 + k] = 0.3 * Math.exp(-((k - 14) ** 2) / 40);
  demoLastT = t;
  return demo;
}

// ---------------------------------------------------------------- frame loop
let lastT = performance.now();
let fps = 60;
let lastStatus = 0;
const timeline = new Timeline($('tl') as HTMLCanvasElement, (frac) => {
  const el = engine.mediaElement;
  if (el && el.duration) el.currentTime = frac * el.duration;
}, () => trackMap);

let cpuMs = 0;
let thumbWanted = false;
const lastText: Record<string, string> = {};
function setText(id: string, v: string): void {
  if (lastText[id] !== v) { lastText[id] = v; $(id).textContent = v; }
}

function frame(now: number): void {
  const t0 = performance.now();
  const dt = Math.min(0.1, (now - lastT) / 1000);
  lastT = now;
  fps += (1 / Math.max(dt, 1e-3) - fps) * 0.05;
  if (gpu.resize()) post.resize();

  const f = started ? engine.update() : demoFrame(now / 1000);
  const el = engine.mediaElement;
  director.mlTags = ml.tags;
  director.plateLook = modes[cur] === sand;
  director.update(f, dt, el && !el.paused ? el.currentTime : null, gpu.uniforms, [gpu.rw, gpu.rh]);
  gpu.writeUniforms();

  water.pace = director.pace;
  if (director.kickHit > 0) modes[cur].kick?.(director.kickHit);
  else if (director.snareHit > 0) modes[cur].kick?.(0.5 * director.snareHit, 0.3, 0.6, 0.035);
  else if (director.hatHit > 0) modes[cur].kick?.(0.5 * director.hatHit, 0.65, 0.92, 0.018);
  // camera-like response shared by every look: exposure punches on kicks and drops, lifts through a build-up
  post.exposure = 1 + 0.12 * director.choreo.bounce * director.choreo.groove + 0.08 * director.kick + 0.45 * director.drop + 0.12 * director.build;
  if (director.modeChanged && modes[cur] === sand) sand.reseed(0.01);
  if (director.autoScenes && director.sceneChange && now - lastSwitch > 15000 && started) {
    const pos = AUTO_ORDER.indexOf(cur);
    setMode(AUTO_ORDER[(pos + 1) % AUTO_ORDER.length], true);
  }

  const enc = gpu.device.createCommandEncoder();
  gpu.timeBegin(enc);
  plate.encode(enc);
  const pre = precookQueue.shift();
  if (pre !== undefined && pre !== cur) modes[pre].render(enc, post.viewB, gpu);
  modes[cur].render(enc, post.viewA, gpu);
  transition = Math.min(1, transition + dt / 1.2);
  if (transition < 1 && prev >= 0) modes[prev].render(enc, post.viewB, gpu);
  const m = modes[cur];
  // feedback decay is defined per 1/60 s and converted to this frame's dt, so trails last the same time at any fps
  const fb60 = Math.min(0.92, (m.feedback + 0.15 * director.intensity) * trails);
  const fb = Math.pow(fb60, dt * 60);
  const eased = 1 - Math.pow(1 - transition, 3);
  post.run(enc, eased, fb, 1 + (0.004 + 0.012 * gpu.uniforms[5] + 0.02 * director.choreo.bounce * director.choreo.groove) * dt * 60, 0.002 * dt * 60 * Math.sign(gpu.uniforms[18 * 4] || 1));
  // one hero frame per visit is kept as the poster shown instantly on the next load
  if (!started && !posterTaken && bootTimes.firstFrame && now - bootTimes.firstFrame > 3000) { posterTaken = true; posterWanted = true; }
  const snap = thumbWanted || posterWanted ? gpu.snapshot(enc, 640, 400) : null;
  gpu.timeEnd(enc);
  gpu.device.queue.submit([enc.finish()]);
  gpu.afterSubmit();
  recorder.frame(gpu.canvas, now);
  if (!firstFrameMarked) {
    firstFrameMarked = true;
    gpu.device.queue.onSubmittedWorkDone().then(() => {
      bootTimes.firstFrame = Math.round(performance.now());
      document.body.classList.add('gfx-live');
      setTimeout(() => document.documentElement.style.removeProperty('--poster'), 800);
      setTimeout(loadOtherLooks, 300);
    });
  }
  if (snap && posterWanted) {
    posterWanted = false;
    snap().then((url) => { try { localStorage.setItem('psymatrix.heroPoster', url); } catch { /* full */ } }).catch(() => {});
  } else if (snap) {
    thumbWanted = false;
    const id = modes[cur].id;
    snap().then((url) => {
      thumbs[id] = url;
      thumbs[id + ':live'] = '1';
      try { localStorage.setItem('psymatrix.thumbs', JSON.stringify(Object.fromEntries(Object.entries(thumbs).filter(([k]) => !k.endsWith(':live'))))); } catch { /* full */ }
      if (!$('looks').hidden) buildLooks();
    }).catch(() => {});
  }
  maybeCaptureThumb();
  silenceWatch(now);

  cpuMs += (performance.now() - t0 - cpuMs) * 0.1;
  hud.draw(f, director, fps, `CPU ${cpuMs.toFixed(1)} ms · GPU ${gpu.gpuMs ? gpu.gpuMs.toFixed(1) + ' ms' : '–'} · ${gpu.adapterName}`);
  if (started) {
    const dur = el?.duration || trackMap?.duration || 0;
    const t = el?.currentTime ?? 0;
    setText('tNow', el ? fmt(t) : 'live');
    setText('tDur', el ? fmt(dur) : '');
    timeline.draw(el ? (dur ? t / dur : 0) : -1, dur, f[F.LEVEL], mapStatus);
    if (recorder.active) setText('recLabel', `Stop · ${fmt(recorder.seconds)}`);
    if (now - lastStatus > 500) { lastStatus = now; if (!$('inspector').hidden) updateAiStatus(); }
  }
  requestAnimationFrame(frame);
}

const bootTimes: Record<string, number> = {};
let firstFrameMarked = false;
let posterTaken = false;
let posterWanted = false;
let resolveReady!: () => void;
const ready = new Promise<void>((r) => (resolveReady = r));
async function boot(): Promise<void> {
  buildUi();
  document.body.classList.add('booting');
  const tb = performance.now();
  const mark = (k: string) => (bootTimes[k] = Math.round(performance.now()));
  bootTimes.bootStart = Math.round(tb);
  // audio and GPU start together (independent); audio must be ready the moment a source button is clicked
  const audioUp = engine.init().then(() => mark('audio'), showError);
  try {
    await gpu.init();
    mark('gpu');
    // integrated GPU: start lighter (the user can raise it in the inspector)
    if (gpu.integrated && !localStorage.getItem('psymatrix.settings')) { S.grains = 600000; S.scale = 0.75; gpu.renderScale = 0.75; gpu.resize(); }
    sand.setCount(S.grains);
    // only the hero look and the post chain are compiled before the first frame; the other looks compile in the
    // background on Dawn's worker threads (async pipelines), so they never hold up or stall the hero
    modeInit[cur] = modes[cur].init(gpu);
    await Promise.all([post.init(), modeInit[cur]]);
    modeLoaded[cur] = true;
    mark('hero');
    post.bloomStrength = S.bloom;
    director.modePalette = 'cymascope';
    director.geometry = 'circle';
    requestAnimationFrame(frame);
    mark('loop');
  } catch (e) {
    showError(e);
  }
  await audioUp;
  sidecar.ping();
  refreshInputs();
  syncUi();
  document.body.classList.remove('booting');
  resolveReady();
}

// Background compile of the remaining looks, started once the hero is on screen. Each look is then drawn once
// off-screen (one per frame, in frame()) so the driver's first-use work is done before the user switches to it.
const modeInit: (Promise<void> | undefined)[] = [];
const modeLoaded: boolean[] = [];
const precookQueue: number[] = [];
let plateLoading = false;
function loadOtherLooks(): void {
  if (!plateLoading) {
    plateLoading = true;
    plate.load(gpu).then(() => { director.plate = plate; bootTimes.plate = Math.round(performance.now()); syncUi(); }, showError);
  }
  modes.forEach((m, i) => {
    if (modeInit[i]) return;
    modeInit[i] = m.init(gpu).then(() => { modeLoaded[i] = true; precookQueue.push(i); bootTimes['look' + i] = Math.round(performance.now()); }, showError);
  });
  Promise.all(modeInit).then(() => (bootTimes.allLooks = Math.round(performance.now())));
}
boot();

// debug handle for the console
const dbg = { bootTimes, engine, director, gpu, post, modes, setMode, startSource, ml, hud, get trackMap() { return trackMap; } };
(window as unknown as Record<string, unknown>).psy = dbg;
(window as unknown as Record<string, unknown>).cym = dbg;
