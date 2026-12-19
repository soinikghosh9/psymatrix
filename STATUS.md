# Psymatrix (project folder: Cymatics): status / handoff

_Last updated 2026-11-10._

## Run
- Double-click `start.cmd` (starts the sidecar minimised, the Vite dev server, and opens http://localhost:5178), or
  `cd app && npm run dev`. Needs Chrome/Edge (WebGPU). Sidecar is optional.
- Keys: 1-6 looks, Space play/pause, arrows seek, V variant, P palette, G plate shape, A auto scenes, L looks, I inspector,
  H analysis, R record, F fullscreen, ? shortcuts, Esc close panels.
- Sources: file (drag & drop), microphone/line-in, tab or system audio (share a tab, or "Entire screen" + "Share system audio").

## What exists (v1)
- `app/src/audio`: AudioContext, sources, tap AudioWorklet -> SharedArrayBuffer ring; feature ring read at the
  sample currently at the speaker (`getOutputTimestamp`) for A/V sync; A/V offset slider.
- `app/src/dsp`: FeatureExtractor (BS.1770 loudness, AGC'd bands, SuperFlux onsets with kick/snare/hat streams,
  tempo autocorrelation + comb phase PLL, YIN f0, top-3 spectral peaks, chroma, Krumhansl key, interval/consonance,
  stereo width/balance, novelty). `structure.ts`: offline beat DP, downbeats, Foote sections, labels, energy curve.
- `app/src/ai`: Director (peaks -> square-plate (m,n) / circular-plate (n, j_ns) eigenmodes, Faraday N-wave
  variant, key -> hue on circle of fifths, build-ups and drops from the TrackMap); ML worker (Essentia.js MusiCNN mood
  + danceability, models in `app/public/models`); sidecar client.
- `app/src/gfx`: raw WebGPU. Shared WGSL field library (Chladni square, Bessel LUT circular, Faraday), post chain
  (mode cross-fade, feedback trails, dual-filter bloom, ACES, chromatic aberration on transients).
  Modes: 1 sand (600k GPU particles), 2 Cymascope water (768² wave PDE, resonant Bessel forcing, ring-light
  reflection, auto slope gain), 3 spectral contour mandala, 4 psychedelic fields, 5 sacred geometry 3D (KIFS
  raymarch), 6 visionary lattice (hyperbolic {p,q} tiling, eye motifs, Möbius flow).
- `sidecar/server.py`: librosa TrackMap (cached by hash); earshot timeline in background when ffmpeg is present.

## v2 (2026-11-10): premium UI and realism phase 1
- Renamed **Psymatrix**. Hero kept as before (spaced light title, blue radial glow) with the live water cymatics running
  behind it on a slow pentatonic drone.
- UI in the Hridae Studio hairline language (Geist + Geist Mono, flat tinted charcoal, 1 px hairlines, one teal accent,
  exponential easing, reduced-motion fallback): top bar, dock with structure scrubber, looks gallery (live thumbnails),
  inspector (variant, palette swatches, plate, f0, water drive, grains, intensity, trails, bloom, render scale, A/V,
  AI status), analysis panel, shortcuts sheet, toasts, idle auto-hide, settings persisted in localStorage.
- Ideas taken (not copied) from Cinematix: looks gallery, aspect presets (Fill/16:9/9:16/1:1), in-browser recording
  (MediaRecorder, MP4/H.264 when Chrome supports it, else WebM) with the analysed audio.
- Sand: hop model (grains move only above a lift-off acceleration threshold), density -> height-field shading with
  key light, soft self-shadow, AO, glints, brushed anodised plate.
- Water: Fresnel (F0 0.02) reflection of a studio environment, refraction of the floor, curvature caustics with RGB
  dispersion, meniscus; Faraday parametric drive (c² modulated at 2ω0, weak modal seed) as an option.
- Verified in the browser pane: hero, chrome, inspector, analysis, looks gallery, 9:16 framing, sand, water (modal and
  Faraday). Not verified: the recording download, mic/tab sources, real songs.
- Realism phase 2 is planned in PLAN.md (capillary dispersion / FFT water, grain collisions, fluid mode, PBR sacred
  geometry, TAA, AgX, melody-driven looks).

## v3 (2026-11-10): real-time smoothness (TouchDesigner study)
Profiling showed the analysis was on time (the feature frame used is ~6 ms older than the heard sample; worker
latency ~27 ms, mostly the 21 ms half-window) but the frame loop was not:
- Bug: the stage grid sized the canvas from its own pixel buffer, so every resize multiplied it by the DPR (one session
  reached 618 × 26.9 M px). Fixed with an absolutely positioned canvas and a 4096 px clamp.
- The browser renders on the Intel iGPU (xe-lpg), not the RTX 5070: set Windows Settings › System › Display ›
  Graphics › Chrome/Edge › High performance. The app now detects this, warns once, and starts lighter on an iGPU.
- Simulations stepped per frame, so they ran slower at lower fps. Now fixed-rate: water 960 steps/s, sand 240 Hz,
  feedback trails and zoom converted to the frame's dt (TD's fixed timeline + time slicing).
- TD-style control layer (`app/src/ai/chops.ts`): One Euro filters for continuous channels (Filter CHOP), ADSR
  Trigger envelopes for kick/snare/hat/beat (Trigger CHOP), Speed integrator "flow" phase that drives shader motion
  (Speed CHOP), Lag for zoom. Faster mode reorganisation (60 ms hold, 0.12-0.42 s blend), water resonance 2x faster.
- Allocation-free frame: cached post bind groups and views, preallocated uniform arrays, DOM writes only on change,
  async GPU snapshot for thumbnails (no drawImage stall), pipelines pre-cooked at boot.
- Perform-CHOP-style monitor: CPU ms, GPU ms (timestamp queries), canvas size, adapter (Analysis + Inspector).
- Measured on the iGPU in the pane, 618×942: all looks p50 6.1 ms (display-capped 165 fps); GPU ms: shader looks
  1.9-2.9, water 2.6, sand 9.7 (1 M grains; was 42). Long tasks 54-71 ms only at source start.
- Mic: getUserMedia now runs before tearing down the current source, errors are explained per cause, input picker
  in Inspector, device unplug is announced. The Claude browser pane blocks capture; verified the pipeline with a
  synthetic stream (330.2 Hz detected). Real mic still to be tested in Chrome/Edge.
- Looks: compact docked left drawer (52×36 thumbnails), stays open beside the stage; panel states persist.

## v3.1 (2026-11-10): microphone fix
- Root cause (reproduced in a separate Chrome with a fake mic via puppeteer-core): on a fresh profile, compiling every
  look's shaders took ~4.6 s and the audio engine was initialised only after it. Clicking Microphone in that window
  threw "Cannot read properties of undefined (reading 'state')" and left the app half-started (panels and transport
  unresponsive).
- Fix: audio engine starts first (ready at ~90 ms), render loop at ~0.8 s, shader pre-cook runs in the background;
  source buttons wait for the engine; errors show in a persistent notice instead of a 1.4 s toast.
- Mic path: getUserMedia fallbacks (chosen device -> any device -> {audio: true}), per-cause messages, input picker,
  unplug/mute notices, digital-silence watchdog (3 s at < -100 dBFS -> notice about the mute key / Windows input).
- Play/pause in live mode now freezes and resumes the input instead of being disabled.
- Verified with the fake device: click during boot works, 88 analysis frames/s, pause/resume, all panels open,
  no console errors. Not verified with the user's real microphone.

## v3.2 (2026-11-10): silent default input
- User's Chrome screenshot: capture works, but the Windows default input is "Line In / Microphone (Waves SoundGrid)",
  a virtual driver that delivers digital silence. The silence watchdog caught it.
- New: when the active mic is silent for 3 s, Psymatrix probes every other input for ~0.9 s each (separate stream,
  current source untouched) and switches to the loudest one that carries signal; if none does, the notice lists the
  inputs as one-click buttons. Tested in Chrome with fake devices (silent file -> scan -> notice with buttons; beeping
  device -> probe reads +1 dBFS). Confirmed by the user on their laptop (2026-11-10): visuals now react to the live mic.

## v3.3 (2026-11-10): fast hero, phone-safe export
- **Hero load.** On a cold Chrome profile the first hero frame waited 6.5 s: all six looks compiled their pipelines
  synchronously, and the GPU process ran that ahead of the hero's first submit.
  - Now: audio and GPU start in parallel, and only the hero look plus post are compiled before the first frame.
  - All pipelines use `create*PipelineAsync`, so Dawn compiles them on worker threads. The other looks compile in
    the background after the first frame and are pre-drawn one per frame.
  - A look clicked before it is ready switches as soon as it compiles.
  - The canvas fades in, and the last hero frame (`psymatrix.heroPoster`, about 60 KB JPEG) shows instantly on the
    next load.
  - Measured (Intel iGPU, dev server):

    | | Before | After |
    |---|---|---|
    | First frame, cold | 6.47 s | 1.64 s |
    | First frame, warm | 1.25 s | 1.06 s |

  - While the other looks compile: worst frame gap 42 ms, p95 6 ms, 0 gaps over 50 ms.
  - The remaining ~0.7 s is `requestAdapter`/`requestDevice`. The poster covers it.
- **Export.**
  - Problem: MediaRecorder wrote fragmented MP4, variable frame rate, at canvas size (up to 4096 px, level 5.1, up to
    40 Mbps). Phones refused it.
  - New `ui/recorder.ts`: WebCodecs plus `mp4-muxer` 5.2.2.
    - H.264 High profile, 4:2:0, at most 1920×1080 or 1080×1920, even dimensions, 2 s GOP.
    - 60 fps on a hardware encoder, otherwise 30 fps.
    - AAC-LC 48 kHz stereo; faststart (moov before mdat); safe filename.
    - MediaRecorder remains as a no-timeslice fallback.
  - Verified on an 8 s take in real Chrome:
    - boxes ftyp → moov → mdat, no moof
    - avc1 profile 100, level 3.2, 1280×800, 30.0 fps, 4 keyframes
    - mp4a AOT 2 (ASC 0x1190), 48 kHz stereo
    - A/V durations 7.73 s and 7.77 s, 0 dropped frames
  - The sample is `testdata/export_sample.mp4`. **Not yet opened on a phone.**
  - Puppeteer Chrome reported no hardware H.264 encoder, so 60 fps export is untested.
- **Realism.** The physics-accurate plan is in PLAN.md › Phase 2 (modal plate solver, spectral capillary-gravity
  water, Faraday-Mathieu, piling sand, photon caustics, with validation targets). Not started.

## v3.4 (2026-11-10): physical Kirchhoff plate (realism step 1)
- **Mode data.** `tools/plate_modes.py` writes `app/public/plates/` (3.3 MB) and `tools/plate_validation.json`.
  - Square plate, free edges: Rayleigh-Ritz with a Legendre basis (P = 44). 269 modes up to λ = 3014, each converged
    to <0.2% between P = 32 and P = 44.
  - Circular plate, free edge: exact J_n + I_n solution, 294 modes. The set is complete up to λ = 2126 (n ≤ 43).
- **Validation against Leissa 1969.** The reference values are recalled from the literature, not re-read from the
  source.
  - Square, first 9 modes (ν = 0.3): within 0.04%.
  - Circle, 8 modes (ν = 0.33): within 0.34%.
- **Live model** (`gfx/plate.ts`).
  - Forced response w(x) = Σ φ_k(x) φ_k(x0) / (ω_k²(1 + iη) − ω²) for the top 3 spectral peaks.
  - The drive point sits 3% off-centre, and the frequencies are real Hz from the material and size:
    - steel 240 × 0.8 mm: f₁ = 45.5 Hz
    - aluminium 300 × 1 mm
    - brass 200 × 0.5 mm: f₁ = 27.8 Hz, matching a hand calculation
  - The field is rotated to its maximum-energy phase and rings up with τ = 2/(ηω), clamped to 0.04–0.5 s.
  - Above the computed spectrum, the drive folds down by octaves (shown in the mode label).
  - A 512² rgba16f texture holds w, ∂w/∂x and ∂w/∂y. Sand drifts on the analytic gradient through `fieldGrad()`.
  - GPU readback matches the CPU modal sum to ±0.003.
- **Scope.** Applies to the Chladni sand look only. Contour, water and the other looks keep the classic fields.
- **Controls.** Inspector › Physics: Plate model (Kirchhoff/Classic), Material, Damping η, Tuning (±2 oct, shows f₁).
- **Cost** (Intel iGPU): CPU 0.04 ms for the update, plus 0.23 ms building the square coefficients. The whole GPU
  frame is 2.9 ms with the plate pass included.
- **Sand on the nodal set.** Steel, a steady tone held 9 s, 100k grains, one run per condition. "On nodal" means
  |w| < 5% of max; "random" is the same measure for randomly placed sand.

  | Frequency | Square on nodal (random) | Circle on nodal (random) |
  |---|---|---|
  | ≥600 Hz | 98.8–99.7% (7–16%) | 99.5–99.8% (7–8%) |
  | 300 Hz | 89.9% | 65% |
  | 120 Hz | 68% | 70% |

  - At 120–300 Hz, nearly all the remaining grains (10–30%) rest where the acceleration is below lift-off.
  - The model ignores the ω² factor in acceleration, so low notes lift as much sand as high ones. That is an art
    choice, not physics.
  - An earlier circle run gave 48% and 56% at 120/300 Hz, so expect run-to-run variance of about 15 points.
- **Physics notes.** A centre-driven circle excites mostly axisymmetric modes (rings), with diameters only near
  non-axisymmetric resonances, through the 3% offset. This is physically correct but sparser than the classic
  circular look.
- **Not verified.** Real songs, side-by-side comparison with photographs, and the RTX GPU.

## v3.5 (2026-11-11): music sync and reactivity for all looks
- **Diagnosis.** On the test track, each kick drum briefly became the loudest spectral peak (a 137→50 Hz sweep
  lasting about 250 ms). That flipped every pattern and also reseeded the sand. At music volumes, sand stalled
  below lift-off within 0.6 s, so only 12–65% of it reached the nodal lines of a held chord.
- **Partial tracker** (`director.trackPartials`), shared by the physical plate and the classic mapping.
  - Patterns follow partials that hold their pitch within 0.6 semitone for 60 ms.
  - Partials below 160 Hz need 220 ms within 350 ms of a kick.
  - The last sustained set keeps driving through drum hits.
- **Sand drive.** The antinodes run at 3–18 g, rising with loudness, kicks and drops. Grains lift above 1 g, with
  saturating hops plus a downhill bias, and creep below 1 g.
- **Sand on the nodal set over the 64 s test track** (square plate, one run, auto scenes off; random scatter 9–15%):

  | Passage | Before | After |
  |---|---|---|
  | Held chords | 12–65% | 70–92%; 98–100% within 0.6–1.5 s of each chord |
  | Fast bass lines | – | 30–52% (the pattern changes about every 0.5 s) |

- **New shared signals** (uniform slots 21–22):
  - seconds since the last kick, snare, hat and beat
  - tracked pitch hue (circle of fifths) and tonal confidence
  - impact and bar phase
  - helper `shock(r, age, speed, w)`
- **Per look:**
  - Sand and contour: a kick shock ring of light; contour lines are also displaced by it.
  - Psychedelic fields: kicks lurch the tunnel; the field and sacred geometry glow carry their own kick rings.
  - Sacred geometry: kick dolly punch, snare twists the fold angle.
  - Visionary lattice: kicks push the Möbius flow, and a light wave travels tile generation by generation.
  - Hats: sparks, glints and band sharpening.
  - Snares: a rotation jolt in every look; water also takes droplets on snares.
  - Water: slope gain follows loudness and kicks, and drops are 1.75× stronger.
  - Contour, psychedelic fields and water: hue follows the tracked pitch class.
  - Every look: exposure punch on kicks and drops, plus trail zoom on kicks.
  - Psychedelic fields: base brightness lowered, because it was near white on loud passages.
- **Kick-locked response.** Mean frame difference within 150 ms of a kick, divided by the same measure more than
  0.4 s from one. One run per look; "hooks off" pins the new hit signals and exposure.

  | Look | Hooks off | v3.5 |
  |---|---|---|
  | Sand | 1.59 | 1.78 |
  | Water | 1.17 | 1.29 |
  | Contour | 1.77 | 1.78 |
  | Psychedelic fields | 1.54 | 1.44 |
  | Sacred geometry | 1.68 | 1.99 |
  | Visionary lattice | 1.72 | 2.24 |

  - Mean brightness on kicks rises: water from 28 to 47, contour from 51 to 75 (out of 255).
  - Psychedelic fields scores lower because snare twists add motion between kicks.
  - Hooks off is not the old build: the partial tracker and stronger sand drive stay in.
- **Not verified.** Real songs (only the synthetic test track), the classic sand model with the new drive, and
  run-to-run variance (n = 1 per number).

## v3.6 (2026-11-11): dance choreography, geometry swarm, instrument detail, fuller sand
- **Choreographer** (`ai/choreo.ts`).
  - A phase-locked oscillator runs at the tempo and is nudged toward the measured beat phase.
  - Moves happen at 1/4, 1/2, 1 or 2 per beat, chosen on bar lines from the song's energy relative to its own
    running average (warm-up, then 30 s). The rate is capped at 2.7 moves per second; louder passages make each
    move sharper and bigger instead.
  - Curves: bounce (peaks on the move, a pure sine when calm, sharper when intense), sway (alternating sides),
    turn steps (half a symmetry segment, eased over 70% of the move), and a 4-bar lift.
  - Mood: arousal and valence from loudness, onset density and major/minor, plus the ML tags when the sidecar runs.
  - Rotation, zoom, flow, aberration, exposure and trail zoom now follow these curves rather than exponential hit
    impulses. Symmetry changes land on bar lines.
- **Measured on the 64 s test track** (one run):
  - Beat alignment: median 2.8–3.6 ms, 90th percentile 6.8–9.4 ms across runs.
  - Move rate: 1/4 to 1/2 in the intro, then 1 per beat at 120 bpm.
  - Rotation speed: p50 0.34 rad/s, p99 1.7 rad/s. Zoom rate: p50 0.17/s, p99 1.0/s.
- **Sacred geometry rebuilt.**
  - The fractal broke into flickering clumps because its fold parameters followed bass, mid and snare every frame.
  - It is now a swarm of 24 Platonic solids: tetrahedron, cube, octahedron, dodecahedron, icosahedron, star
    tetrahedron, cuboctahedron, and the cube + octahedron compound.
  - Every 4 bars (and on section changes) the swarm flies into a new formation: sphere, ring, double helix, twin
    rings, lattice or flower. The flight is staggered and arcs outward.
  - The solids change shape every 8 bars; calm songs walk the smooth solids, energetic ones the spiky ones.
  - Variants: A glass crystals with lit edges, B wire frames, C a single grand figure (wire frame, dual inside,
    orbit rings). Wire shapes change by the old frame expanding and thinning while the new one spins in.
  - Shapes are one branch-free face-plane function, with radii from the CPU.
  - Cost: GPU 1.4–1.6 ms per frame on the iGPU at 640×400. Cold compile: ready 8.1–8.5 s after load (the hero
    shows at 1.4 s).
- **Instrument and frequency detail.**
  - Per-band accents: each log band's jump above its own 0.25 s level.
  - Swarm: each member follows one band (bass to cymbals) for glow and pulse. Kick: the swarm breathes. Bass line:
    a wave along the formation. Snare: alternate members flip a quarter turn. Hats: a random third twinkle.
  - Lattice: tile generations brighten with their bands, inner tiles low and outer tiles high.
  - Psychedelic fields: radius follows log-frequency band.
  - Water: kicks drop near the centre and wide, snares mid-radius, hats small and sharp near the rim.
- **Sand fuller.**
  - Bass notes were landing on the plate's first few modes (four arcs at the edges, an empty centre). The presets
    are now large demonstration plates: steel 400 × 0.8 mm (f₁ ≈ 16 Hz), aluminium 500 × 1 mm, brass 330 × 0.5 mm.
  - When melody or chords are present, the bass's weight in choosing the figure drops to 0.45.
  - Grains keep jostling at the lines, so the lines have width.
  - Sand on the nodal set over the test track (square, one run; random 11–19%): held chords 87–91% (was 70–92%),
    bass-line sections 62–64% (was 30–52%).
- **Response metrics** (one run per look; Pearson r between frame change and onset strength, and the max/min ratio
  of frame change across 8 beat-phase bins):

  | Look | r with onsets | Beat-phase modulation |
  |---|---|---|
  | Sand | 0.02 | 1.68 |
  | Water | 0.11 | 1.28 |
  | Contour | −0.12 | 2.03 |
  | Psychedelic fields | 0.37 | 2.30 |
  | Sacred geometry | 0.42 | 2.21 |
  | Visionary lattice | 0.29 | 2.22 |

  - Sand and water are driven physically, so their image change follows the pattern, not individual onsets.
  - Contour does not correlate with onsets on this measure; worth looking at next.
  - The v3.5 kick-only ratio is no longer meaningful, because motion now runs continuously with the dance.
- **Test harness note.** Headless Chrome needs `--disable-backgrounding-occluded-windows` (and related flags),
  otherwise rAF stops when the window is covered.
- **Not verified.** Real songs, and run-to-run variance. Contact sheet: `testdata/looks_v36.png`.

## Validation (synthetic ground truth, `cd app && npm run validate`; tracks from `tools/make_test_tracks.py`)
| check | result |
|---|---|
| DSP cost | 0.36 ms per hop (hop = 10.7 ms), ~29x real time in Node |
| key, 4 sections (C, Am, C, E) | 4/4 correct |
| spectral peak pitch (37 tones 110-880 Hz) | median 0.33 cents, p95 1.2 cents |
| YIN f0 | median 0.02 cents |
| tempo live / offline | 119.9 / 119.7 BPM (truth 120) |
| offline beats F (±70 ms) | 0.99 in drum sections, 0.50 in drumless sections (off-beat hats only), 0.75 overall |
| offline downbeats F | 0.76 |
| section boundaries (±2 s) | 3/3, labels A B A C correct |
| live beat F after 8 s | 0.69 |
| librosa defaults on same track | beat F 0.58, boundary F 0.67, labels A B C D (so the browser map is primary) |
- Render: 130-157 fps for all modes at 1600x1000 internal on the RTX 5070 laptop (rAF-capped).
- NOT yet tested: real songs, mic and tab capture, earshot (needs ffmpeg + ~1.1 GB models), ML tag sanity on real
  music, 1440p/4K fullscreen frame times, long-session stability.

## Known limits / next
- Beat phase is ambiguous when only off-beat hats carry the pulse (by design of the test; real music usually has kick).
- Sacred geometry 3D is the weakest look; candidates: Metatron/platonic wireframes, icosahedral fold, harmonograph trails.
- MSD genre model zip came down truncated; re-download `msd-musicnn-1-tfjs.zip` if genre tags are wanted.
- No WebGL2 fallback.
- Later pattern candidates: Gray-Scott reaction-diffusion, strange-attractor particles, phyllotaxis, ferrofluid.

## v3.7 (2026-11-11): contour reacts to the drums
- Problem: contour's motion came from the field morphing between notes plus a steady level scroll, so it moved *between* hits (correlation of frame change with onsets −0.12).
- Fix (`CONTOUR_WGSL` in `app/src/gfx/modes/shaders.ts`): exact hit envelopes (kick, snare and hat ages). The kick ring now pushes the contour levels outward as it passes, and the lines flash, thicken and desaturate on kicks, dimming between hits; the rim glows on the kick. Snares nudge the levels apart and flash the rose curve and the second line family. Hats add more sparks and brighten the circle lattice. The steady scroll is halved, and the circle lattice breathes with the dance bounce.
- Metric (synthetic sample, `micprobe/react.mjs`, 2 runs): correlation of frame change with onsets 0.26 / 0.28 (was −0.12); beat-phase modulation 2.15 / 1.76. Other looks unchanged within run-to-run noise (sand 0.10 / 0.05, water 0.05 / 0.09, psychedelic 0.41 / 0.40, sacred 0.41 / 0.38, lattice 0.26 / 0.41). Brightness on the kick is about 1.8× between hits.
- Frames: `testdata/contour_v37.png` (left between hits, right on the kick). Build passes.
- Not verified: real songs.

## v3.8 (2026-11-11): physically grounded sand plate and water dish
Plate and sand (`gfx/plate.ts`, `gfx/modes/sand.ts`):
- Loss factor default 0.02 → 0.008 (bare steel 0.002–0.01). At 0.02 the modes overlapped and the plate answered like an infinite sheet (rings round the driver, no figures). Saved settings holding exactly 0.02 are migrated.
- The sand's shaking now comes from the plate's own unnormalised forced response, a = ω²|W|, summed in power over the driving partials, because different frequencies beat. It is calibrated so 1 = the 70th percentile of the plate's response over its range, and the shaker gain follows loudness slowly (10 s). Notes near a resonance make the sand jump; between resonances the figure stays still. Loudness and kicks no longer set the lift directly.
- A drum hit is a broadband transient: near-uniform shaking for about 0.1 s, so grains scatter a little and the figure re-sharpens.
- Hop length scales as (a/ω)²/g, i.e. (220 Hz / f)², clamped 0.3–2.5. Hops are 3.6× shorter than before, much shorter than the line spacing, so each grain settles on its nearest nodal line instead of piling onto a few deep ones.
- No re-sprinkling on pitch changes: the sand on the plate migrates to the new figure.
- New uniform slot `U.PHYS` (82): drive Hz, plate acceleration, hop scale. U_VEC4 = 83.

Water dish (`gfx/modes/water.ts`):
- A 60 mm dish, 5 mm deep, of water. The wavelength comes from capillary–gravity dispersion, ω² = (gk + σk³/ρ)·tanh(kh), mapped through the dish radius. Examples: a 110 Hz drive gives 5.5 mm Faraday waves; 440 Hz gives 2.1 mm. Above the grid limit of 9 cells, the frequency is folded down by octaves.
- Reflecting (Neumann) walls instead of the absorbing sponge, with light contact-line loss.
- Dish modes: the eigenmode J_m(j′ₘₙ r/R)·cos(mθ) nearest k(f), where j′ are the zeros of J_m′, chosen with cost = detuning + 0.03·m (m ≤ 16). It is forced at f, and the meniscus at the wall radiates at f.
- Faraday: the threshold is Γ_c = 24νkω/g (the bulk viscous estimate ×3), about 1 g at 110 Hz and 10 g at 440 Hz. The drive is ridden at 1.3–1.9× Γ_c, as a CymaScope operator does. The grid's parametric strength is set from its own Mathieu threshold 2δ/ω. A weak seed at the dish mode nearest k(f/2) stands in for a real dish's imperfections. The simulation runs at 1440 steps/s (was 960), and auto-exposure is capped at 120 so it no longer amplifies noise.
- Time is slowed: the grid's waves oscillate at a few to about 30 Hz, not 50–1000 Hz.

Measured (synthetic sample, one run each, smoke-level):
- Sand on the nodal lines (|w| < 5% of max): chords 0.70, bass 0.27, random 0.21 (v3.6: 0.87–0.91 / 0.62–0.64). The lower numbers reflect wider physical lines at moderate drive; the figures are clearer by eye (`testdata/physics_v38_all.png`).
- Response to hits: sand r = −0.07 (hits now only scatter briefly), water 0.06. Build passes.

Not verified: real songs; sand line width versus real rigs; whether the m-selection cost picks the symmetries a real CymaScope shows.

## v3.9 — sand and water legible on real songs (2026-11-11)
User test on a real song: sand unclear, water a clutter of overlapping patterns. Causes: the plate superposed up to 3 notes' figures and re-shaped on every note; the dish took a new mode on every pitch change and a droplet ring on every kick; high notes gave kR > 100 (hatching).
- Plate (plate.ts): one figure from the leading note, tuned onto the resonance the driver excites most (operator tuning), shape evaluated 0.6 % off resonance with eta 0.015 so neighbour modes mix (loops, centre rings as in photographed plates). New figure only after leading 0.2 s and >= 1 s dwell. Low notes folded up to >= the 36th mode. Accel = loudness / 10 s reference x (0.55 + 0.45 sqrt(on-resonance factor)). aRef calibration removed.
- Sand: below 1 g grains stay put (creep 0.0001, static friction), so line width = sub-g band; G = accel(1.3 + 3I); node jitter 0.001; brighter. 1M grains default (600k on iGPU), 2M option; saved 600k migrated once (v39 flag).
- Plate and dish size fixed (no camera zoom).
- Water: dish forced on the chosen mode's own eigenfrequency; composite = J_m petals + J_0(kr) meniscus rings (bullseye) + rim crown cos(Mθ) at r~0.93; mode choice prefers petalled m (m<2 penalised); high notes folded so kR <= 34; new pattern after 0.25 s lead (0.8 s fallback for alternating notes) with a 0.18 s calm of the old wave; kicks pulse the pattern instead of dropping rings. Faraday: 1.08-1.3 x threshold, noise 4e-6, seed 0.35 -> ordered 3-/4-fold patterns.
- Checked by eye on the synthetic sample only (testdata/sand_v39.png, water_v39.png); not yet on the user's song. Pitch-class folding means notes an octave apart share a water pattern.

## v3.10 — sand and water follow tempo and flow (2026-11-11)
User: every song looked the same, fast or slow. Cause: the figures used fixed time holds (0.2 s / 1 s / 0.25 s) and a fixed shaker response; tempo, beat grid and energy never reached the physics.
- director.ts: `pace` = 0.55 arousal + 0.45 tempo (60 -> 160 bpm), smoothed. Figure changes only on the beat grid: target interval 3.4 - 2.6 pace s, rounded up to 1/2/4/8 beats on a two-bar phrase (downbeat-aligned). Sand gate >= 1.2 s (grains need that to gather), water gate >= 0.4 s. No beat -> time grid. Shaker accent per beat (0.15 + 0.85 pace^2) x beatPulse, overall x(0.8 + 0.4 pace), build-ups x1.3, drops x1.5.
- plate.ts: commits a new figure when a gate opens (hold 0.03 s); ring-up tau x(1.8 - 1.3 pace): figures fade in on slow songs, snap in on fast ones.
- water.ts: gate from U.PHYS.w; drive accent per beat; damping 0.004(0.6 + 0.9 pace) (glassy in slow music); kick pulse decay 4 + 6 pace; hats pulse 0.35x.
- Test tracks public/test/slow72.wav (72 bpm ballad, soft beat, chords every 2 beats) and fast140.wav (140 bpm, kick/hats, melody every half beat); probe scratchpad micprobe/tempo.mjs. Synthetic, one run each:
  slow72: bpm 72, pace 0.52, sand a figure per bar (3.33 s, 7/7 on the downbeat), water every 2 beats (1.67 s, 11/11 within 0.05 s of a beat when run alone), shake CV 0.07-0.12.
  fast140: bpm 140, pace 0.87, sand per bar (1.71 s), water every 2 beats (0.85 s, 22/25 on beat), shake CV 0.16-0.21.
- Not yet checked on the user's songs. A sparse slow track with no beat between chords (first test version) was tracked at 178 bpm (onset-autocorrelation prior at 120 bpm); real ballads with a pulse were fine here, but such tracks remain a risk.

## Public release + public-dataset benchmarks (2026-12-15)
- Release prep: `git init` (branch main, repo-local identity soinikghosh9 with GitHub noreply email), `.gitignore`,
  AGPL-3.0 `LICENSE` (same text Essentia.js ships), `README.md`. `ggg.txt` was to stay on disk, gitignored, but was lost in the ~18:23 delete (see File recovery). Not pushed.
- `bench/`: `psym_extract.ts` (Node harness: live FeatureExtractor + offline TrackMap per file, 48 kHz stereo),
  `run_bench.py` (14 workers, resumable cache in `bench/cache/<dataset>/`, status in `bench/cache/status.txt`),
  `score_bench.py` (mir_eval; bootstrap CIs; paired vs librosa) -> `bench/results.{json,md}`,
  `fetch_datasets.sh` (datasets live outside the repo, here `C:\Users\user\Datasets\mir`).
- All runs finished 2026-12-15: Ballroom 698, GTZAN 998 (jazz.00054 undecodable), Leveau 17, GiantSteps Key 476
  (of 600; X/other/double-key labels excluded). Table + protocol in README "Public datasets". Committed (6654cf6).
- Headline: onsets beat librosa (Leveau F 0.76 vs 0.65, N=17); offline beats tie on Ballroom (F 0.724 vs 0.720),
  trail on GTZAN (0.697 vs 0.760); tempo trails (Ballroom Acc1 0.556 vs 0.659); key clearly worse
  (GiantSteps weighted 0.436 vs 0.621; more fifth errors -> chroma front end is the suspect).
- Not run: GiantSteps Tempo (cp.jku.at serves ~10 KB/s; 10 of 664 mp3s fetched; downloads paused at the user's
  request). Resume: `bash bench/fetch_datasets.sh C:/Users/user/Datasets/mir`, then run_bench + score_bench.
- Next: push to GitHub as soinikghosh9 (needs the user's OK); README video; possible fixes later (key chroma,
  tempo prior), which would need a fresh tune/test split rather than re-scoring these sets.
- madmom: not installable (needs MSVC Build Tools; no Py3.12 Windows wheel). Böck onsets: request-only; Leveau instead.

## File recovery (2026-12-15, after accidental permanent delete at ~18:23)
- Lost: `.git`, root docs/config, `app/` root config, `app/public/{models,plates}`, `app/node_modules`, `app/dist`,
  `.claude/launch.json`, `ggg.txt`. `app/src`, `tools/`, `bench/`, `sidecar/`, `testdata/` were untouched.
- Rebuilt from Claude session transcripts by replaying every Write/Edit/heredoc/sed/inline-python change in order:
  `PLAN.md`, `STATUS.md`, `README.md`, `.gitignore`, `start.cmd`, `app/index.html`, `app/tsconfig.json`,
  `app/vite.config.ts`, both `launch.json`. `app/package.json` is the verbatim copy printed on 2026-12-15.
  Heading line numbers of PLAN/STATUS match a listing taken before the delete; all 36 DOM ids the code uses exist.
- Regenerated: `LICENSE` (essentia.js AGPL copy, same md5), `node_modules` via `npm install --before=2026-11-11`
  (new `package-lock.json`; direct deps at the same versions), plates via `py tools/plate_modes.py`
  (same sizes; `tools/plate_validation.json` byte-identical), the six `*-musicnn-msd-2` models from essentia.upf.edu
  (same shard sizes), `dist` via `npm run build`. `npm run validate` rewrote `testdata/validation.json`; values match
  the table above. Unused `msd-musicnn-1` download not restored.
- Also regenerated: probe tracks `app/public/test/{slow72,fast140}.wav` (seeded scripts from 2026-11-11).
- Line endings: originals mixed CRLF/LF; restored files are LF. With that difference, STATUS.md matches its pre-delete
  byte count exactly (30093); PLAN.md and start.cmd match theirs; all 15 large files match the pre-delete size list.
- Not recoverable: git history (never pushed; `git init` not redone), `ggg.txt`.

## v2 analysis improvements (2026-12-16) — handoff
- Done: splits (`bench/splits/`, 05f2e80); DSP v2 (29c9781): peak-picked chroma + file-level key in TrackMap,
  harmonic tempo ACF on kick/snare env + broadband flux (offline and live), phase keeps kick/snare env;
  scorer `--compare --split` with paired vs-librosa row (90d31ad). README "v2 changes" has the test-split table.
- Test split (scored once, all three changes kept): offline tempo Acc1 Ballroom 0.564 -> 0.715, GTZAN 0.610 -> 0.719
  (both now above librosa); offline beat F 0.730 -> 0.784 / 0.688 -> 0.733 (GTZAN still -0.030 vs librosa);
  live beat F +0.038 / +0.026, live Acc1 +0.105 / +0.090; key weighted 0.428 -> 0.595 file-level (librosa 0.614,
  n.s.), exact 0.300 -> 0.486 (librosa 0.553). Leveau onsets unchanged (0.750).
- Checks: `npm run validate` same as v1 except live beat F on structure.wav 0.688 -> 0.676; `npm run build` ok;
  DSP 0.62 ms/hop.
- Rejected on dev (list in README): broadband flux in the DP (better on dev, breaks the synthetic off-beat-hat case).
- Tools: `bench/dev_run.py <root> <tag> <ds...> --split dev|test [--dump]` (cache `bench/cache/v2/<tag>/`, features
  `bench/cache/feat/`, ~600 MB), `bench/proto/*` (dev-only prototypes on dumped features).
- Next: PLAN.md "v3: analysis roadmap" (downbeats/metre and a bar-pointer live tracker first). Drum-heavy GTZAN
  phase errors remain. Not checked in the app: visuals/novelty/sections with the peak-picked chroma.
- Not pushed.
