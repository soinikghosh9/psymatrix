# Cymatics: architecture plan

Real-time, audio-reactive cymatics and psychedelic visualizer. Local web app (Chrome/Edge, WebGPU), with an
optional Python sidecar for offline pre-analysis (librosa + earshot).

## Decisions (2026-11-10)

| Question | Choice |
|---|---|
| Platform | Vite + TypeScript web app, raw WebGPU + WGSL (no Three.js: compute control, no TSL churn). Chrome/Edge 113+. v1 has no WebGL2 fallback. |
| AI | (1) Pre-analysis director: offline beat grid, sections and energy arc, so visuals anticipate drops. (2) In-browser ML tags (Essentia.js MusiCNN + mood heads) choose palette family and motion style. |
| Visual modes | Chladni sand plate, Water/Faraday surface, Psychedelic shader fields, 3D sacred geometry (all four in v1) |
| Mapping | Physics-grounded geometry; colour and FX are artistic layers that never change the geometry. |

## Pipeline and threads

```
 source (file | mic | tab/system audio)
   -> AudioContext graph -> tap AudioWorklet --(SharedArrayBuffer ring, L/R, Atomics.notify)--> analysis Worker
                                                                                             |  FeatureExtractor (hop 512 @ 48k ~ 94 Hz)
                                                                                             v
   render thread  <--(SAB ring of 64 timestamped feature frames)----------------------------- +
     picks the frame whose time = sample currently at the speaker (getOutputTimestamp), so A/V stay in sync
     Director: features + TrackMap + ML tags -> SceneParams (mode weights, mode numbers, symmetry, palette, intensity)
     WebGPU: compute (particles / wave PDE) -> HDR scene -> feedback -> bloom -> tonemap -> canvas
 ML Worker: reads 16 kHz decimated audio, MusiCNN every ~1.5 s -> mood/genre tags
 Offline Worker (file mode): same FeatureExtractor over the decoded buffer -> beat DP + Foote segmentation -> TrackMap
 Sidecar (optional, localhost:8765): librosa map in seconds; earshot timeline in background, cached by file hash
```

Cross-origin isolation (COOP `same-origin` + COEP `credentialless`) is set by Vite so SharedArrayBuffer works.

## Signal analysis (per hop, worker)

- Framing: 2048 Hann (43 ms) at hop 512; long 8192 frame every 2nd hop for pitch/chroma resolution (5.9 Hz bins).
- Level: RMS, peak, momentary loudness (ITU-R BS.1770 K-weighting, 400 ms), automatic gain normalisation
  (slow running percentile), so a quiet mic and a mastered track drive the visuals equally.
- Spectrum: 6 named bands (sub, bass, low-mid, mid, high-mid, air), 32 log-spaced bands, centroid, spread,
  flatness (Wiener entropy), roll-off 85 %, crest.
- Onsets: SuperFlux-style flux (log-filtered spectrum, frequency max-filter, lag-2 diff, half-wave), adaptive
  threshold (moving median + mean) with peak picking; separate low/mid/high streams (kick, snare, hats).
- Tempo/beat: onset-envelope autocorrelation over 6 s with a log-Gaussian tempo prior (120 BPM, 1 octave),
  phase-locked loop for beat phase; overridden by the offline beat grid when a TrackMap exists.
- Pitch/harmony: top-3 spectral peaks (parabolic interpolation), YIN f0 + confidence, 12-bin chroma (A440),
  key via Krumhansl-Kessler profiles on a leaky chroma, consonance of the two strongest pitch classes.
- Space: stereo correlation, width and balance -> asymmetry, rotation, drift.
- Novelty: cosine distance between short and long averages of (mel, chroma) -> live scene-change trigger.

## Audio -> geometry (physics layer)

- Chladni, square free-edge plate (Ritz approximation): `Z = cos(nπx)cos(mπy) ± cos(mπx)cos(nπy)`, eigenfrequency
  `f_mn ∝ (m² + n²)`. A dominant peak at f maps to the mode with `m² + n² ≈ f / f₀` (f₀ = plate fundamental, adjustable),
  octave-folded so mode numbers stay in 1-18. Up to 3 peaks superpose, weighted by amplitude.
- Chladni, circular clamped plate: `J_n(k_{n,s} r) cos(nθ)`, Bessel J from a precomputed LUT texture; n (nodal
  diameters) from harmony, s (nodal circles) from register.
- Sand: particles feel force `-∇(Z²)` plus random kicks proportional to |Z|·level (grains bounce off antinodes and
  rest on nodes), with damping. 0.5-1 M particles in a compute shader.
- Water/Faraday: 2D damped wave equation on a 512² grid (several substeps per frame). Parametric forcing is a
  superposition of N plane waves at angles 2πj/N (N from harmony: 4 = squares, 6 = hexagons, 5/7/8 = quasipatterns,
  as seen in Faraday experiments); kick onsets drop impulses in. Shading from surface normals: refraction, caustics, specular.
- Sacred geometry: Lissajous/harmonograph ratio from the interval between the two strongest pitch classes, snapped
  to the nearest just ratio (3:2, 4:3, 5:4 ...); raymarched polyhedra/torus with kaleidoscopic folds of order N.
- Shader fields: kaleidoscope order N, domain-warped fbm, feedback zoom/rotation from bass and beat phase.

## Pattern library (from the user's references, 2026-11-10)

References: Cymascope-style water photos (circular dish, ring light, 6/8/9-fold white-blue filigree), rainbow
line-art cymatic mandalas (dense coloured contour lines and overlapping circles), visionary-art lattices (eye grids,
receding tessellated tunnels, flame/nerve filigree, strict radial or bilateral symmetry). Ours are procedural, not copies.

Shared field generators (one WGSL library, superposed for up to 3 spectral peaks):
- Square free plate (Chladni), circular plate/membrane `J_n(j_ns r) cos(nθ)`, Faraday N-wave quasipatterns (N = 3..12),
  hexagonal plate (N = 3/6 waves), spherical-harmonic droplet (3D mode).

Visual modes (each is a renderer over the shared fields + features):
1. Sand plate: GPU particles settling on nodal lines (square or circular plate).
2. Cymascope water: damped wave PDE in a circular dish, forced by Bessel/Faraday targets; ring-light reflection
   shading gives the bright filigree; meniscus rim; blue-white or tinted.
3. Spectral contour mandala: many iso-contours of the field in rainbow hues + rose/epitrochoid curves and
   flower-of-life circle overlays (the rainbow line-art look).
4. Psychedelic fields: kaleidoscope order N, domain-warped fbm, feedback trails.
5. Sacred geometry 3D: raymarched polyhedra/torus/Metatron with kaleidoscopic folds; harmonograph ratio from the interval.
6. Visionary lattice: hyperbolic {p,q} Poincaré-disk tiling with eye motifs, log-polar Droste tunnel, glowing filigree.
Later candidates: Gray-Scott reaction-diffusion fed by audio, strange-attractor particles (Clifford/Aizawa),
phyllotaxis bloom, ferrofluid (Rosensweig) spikes, moiré interference.

## Art layer

- Hue follows the key on the circle of fifths; saturation follows tonalness (1 - flatness); brightness follows
  loudness; ML mood picks the palette family (calm: pastel/teal, energetic: neon/magenta, dark: deep violet/red).
- FX: feedback trails, bloom, chromatic aberration on transients, film grain, vignette, cross-fade between modes.
- Director: scene changes on section boundaries (TrackMap) or live novelty; build-ups ramp intensity/zoom into
  high-energy sections; drops trigger a flash, symmetry jump and a palette swap.

## Performance budget (RTX 5070 Laptop)

- DSP per hop < 1 ms in the worker; render thread does no FFTs.
- GPU frame < 8 ms at 1440p: particles 1 M (~1 ms), wave PDE 512² × 8 substeps (~0.5 ms), raymarch at 0.5-0.75
  render scale (~3 ms), bloom (~1 ms). HUD shows ms/frame and DSP ms/hop.

## Validation

- Synthetic ground-truth tracks (Python): click tracks at known BPM, chord progressions with known keys, sections
  with known boundaries. Check beat F-measure (±70 ms), tempo, key and boundary hit rate (±3 s).
- earshot `timeline` and librosa on real songs as a second reference for beats and sections.

## Build order

1. Scaffold, audio engine, worklet tap, analysis worker, HUD (spectrum + feature readout).
2. WebGPU core + post chain; Chladni mode.
3. Water/Faraday, shader fields, sacred geometry; cross-fades.
4. Director + offline TrackMap worker.
5. ML worker (Essentia.js).
6. Python sidecar (librosa + earshot); validation runs.

## v2: premium UI and realism (2026-11-10)

References: EEGtools / Hridae Studio design language (warm muted palette, Inter + JetBrains Mono, 1 px hairlines,
segmented controls, toggles, mono chips, small uppercase section heads, soft shadows), Cinematix Studio (black stage,
serif display type, gold primary pill, dashed drop zone, "looks" gallery cards with one-line descriptions, 9:16
presets, 60 fps export), clayhmusic reels (vertical music-visual clips made for sharing).

### UI / UX
- Warm-dark Hridae theme: stage stays black; chrome is translucent warm surface with hairline borders.
- Top bar: brand, track name, icon buttons (Looks, Inspector, Analysis, Fullscreen, Shortcuts).
- Bottom dock: play/pause, time, scrubber that is the structure timeline (sections, energy, downbeats), source
  segmented control, aspect (16:9 / 9:16 / 1:1), Record/Export.
- Looks gallery: cards per mode with glyph (replaced by a live thumbnail once seen), one-line description, physics tag.
- Inspector drawer: Look (variant, palette swatches), Physics (plate shape, f0, drive model, particle count), Motion
  (intensity, trails, bloom), Sync (A/V offset). Analysis drawer: mono readouts + mini spectrum/chroma.
- Smoothness: chrome and cursor auto-hide, mode-name toast, eased cross-fades, keyboard overlay, sample track.
- Export: canvas.captureStream(60) + the analysed audio -> MediaRecorder (MP4/H.264 if available, else WebM/VP9),
  at the stage aspect, downloaded locally.

### Realism roadmap
Phase 1 (now)
- Sand: hop model. Grains move only where local plate acceleration exceeds a threshold (as real grains do when
  plate acceleration > g); hop length grows with the excess, drift follows -∇|z|². Louder drive -> thinner lines.
  Rendering: grain density -> height field -> lit sand ridges (key light, soft self-shadow, specular glints) on a
  brushed anodised plate, plus per-grain micro detail.
- Water: physically based optics: Fresnel reflection of a studio environment (two ring lights + softbox), refraction
  of the dish floor, caustics from the surface curvature (I ≈ 1 / (1 + D∇²h)), RGB dispersion, meniscus.
  Optional parametric (Faraday) drive: gravity modulated at 2ω, subharmonic patterns grow by Mathieu instability.
Phase 2: physics-accurate (planned 2026-11-10; step 1 done 2026-11-10, see STATUS v3.4)

Where phase 1 is still approximate:
- **Plates.** The square plate uses the Ritz cosine form with f ∝ m²+n², and the circular plate picks a single mode. A
  real Chladni plate is a Kirchhoff plate (∇⁴w = ρhω²w/D). Its free-edge eigenvalues do not follow m²+n², and
  driving it at frequency ω excites *every* mode in proportion to its resonance curve. That is why real figures
  morph continuously between frequencies instead of snapping.
- **Water.** The water is a non-dispersive wave equation with a numerical damping constant. Real cymascope water is
  capillary-gravity: ω² = (gk + σk³/ρ)·tanh(kh), with viscous decay 2νk². Getting this right fixes ring spacing
  versus frequency, which is currently wrong by a frequency-dependent factor.
- **Optics.** Caustics use the 1/(1 + D∇²h) small-slope estimate, so they are wrong at steep crests.
- **Sand.** Sand is one species with no pile shape.

Steps, in order of accuracy gained per unit of work:
1. **Modal plate solver.**
   - Offline (Python, sidecar/tools): compute the first ~80 eigenmodes of a free square Kirchhoff plate (Rayleigh-Ritz
     with free-free beam functions, or a 128² finite-difference biharmonic solve) and of a free and a clamped
     circular plate (analytic Bessel J/I).
   - Ship the mode shapes as an r16f texture array plus eigenfrequencies.
   - Live: forced response w(x) = Σ_k φ_k(x₀) φ_k(x) F(ω) / (ω_k² − ω² + 2iζω_kω) for the top 3 spectral peaks.
     Driven at the plate centre x₀ like a real Chladni rig, symmetry then selects modes as in experiment.
   - Plate presets (material, side, thickness: e.g. steel 240 mm × 0.8 mm) set ω_k in real Hz. The audio frequency
     then maps to the plate without an arbitrary f₀; the old f₀ becomes a "plate size" slider.
2. **Spectral water.**
   - GPU FFT (Stockham radix-4, 512² on the iGPU, 1024² on the RTX). Each wavenumber advances by its exact
     capillary-gravity phase, with physical viscous damping 2νk². This is unconditionally stable, so the 960 Hz
     substepping goes away.
   - Real units: dish diameter (50-100 mm), depth and fluid (water, glycerol mix) set g, σ, ρ, ν.
   - Ring count versus frequency then follows the dispersion relation.
   - Dish wall: a reflecting boundary via an image-method mask, plus the meniscus from capillary length
     l_c = √(σ/ρg) ≈ 2.7 mm.
3. **Faraday in spectral space.** Modulate g(t) = g(1 + Γ cos 2ωt) per mode (Mathieu), so subharmonic response and
   the onset threshold come out of the physics. Add a cubic saturation term in real space, plus two-frequency forcing
   for quasipatterns (Edwards-Fauve).
4. **Sand that piles.**
   - Grains take off only when plate acceleration exceeds g (Γ = Aω²/g > 1) and fly ballistic arcs.
   - Add a second species of fine powder (lycopodium) that collects at antinodes by acoustic streaming, as Faraday
     observed in 1831.
   - Density height-field relaxation to the angle of repose (~32°) gives true ridge cross-sections. Horizon-map
     self-shadowing, and a PBR anodised plate.
5. **Ray-traced optics.**
   - Forward photon splatting: about 1M light rays refracted through the height field, accumulated additively on the
     dish floor. This gives exact caustics, including folds.
   - Refraction with Cauchy dispersion (n ≈ 1.333), exact Fresnel, and ring-light reflections like cymascope
     photography.
6. **Later.** Stable-fluids look, sacred 3D materials (thin-film, glass, AO), TAA/AgX, MIDI-melody looks.

Validation, against the research standard (each item gets a number in STATUS.md before it ships):
- Plate eigenfrequency ratios match Leissa's tables to within 1%. Steady-state sand fraction within 2% of the nodal
  set is above 90%.
- Water: dispersion is measured from a free-decay FFT of the simulation and matches the analytic ω(k) within 1%.
  Measured decay rate matches 2νk².
- Faraday onset Γ_c is within 15% of Kumar-Tuckerman linear theory for the chosen fluid and depth.
- Side-by-side frames are compared with reference photographs at matched frequency (Chladni plates, Cymascope water).
- Budget: every look at 60 fps or more on the Intel iGPU at 0.75 render scale.

## v3: analysis roadmap (planned 2026-12-15)

Scope: spectral reasoning, signal processing, audio understanding and spatial analysis. Each item names the number
that decides whether it ships. Datasets already on disk are Ballroom, GTZAN, Leveau and GiantSteps Key (`bench/`).
Anything marked *download* needs the user's OK first. Same protocol as v2: tune on the dev split only, score test
once per kept candidate, keep the old code when test does not improve, and stay within ~1 ms DSP per hop.

### Spectral reasoning (better spectra, shared by every feature)
1. **Instantaneous-frequency (reassigned) peaks.** The phase advance between consecutive 8192-pt frames gives each
   peak's frequency well below the 5.9 Hz bin width. Chroma, the top-3 peaks and the plate drive all gain sub-bin
   accuracy below 100 Hz, where a bin is wider than a semitone. Test: GiantSteps key (dev, then test) and synthetic
   tones of known frequency (median cents error).
2. **Causal harmonic/percussive split.** A median filter across frequency on the current frame, plus a short median
   over time, gives soft H/P masks. H feeds chroma and pitch; P feeds onsets and beats. Test: key, beat F and
   Leveau onset F must not drop.
3. **Multi-pitch salience and chords.** Harmonic summation over the reassigned peaks gives a pitch salience. Match it
   to triad and seventh templates and smooth offline with an HMM/Viterbi, so chords go into the TrackMap. Test: needs
   a chord set (*download*: Isophonics or Billboard annotations, with audio we can legally obtain).
4. **Tuning estimate.** v2 found no gain on GiantSteps with bin-level peaks. Retry once (1) has landed.

### Signal processing (rhythm and events)
5. **Downbeats and metre.** The TrackMap assumes 4/4. Choose 3 or 4 beats per bar from the beat-synchronous
   low-band and chroma-change periodicity. Test: Ballroom downbeat F (beat numbers are already in the CPJKU
   annotations) and waltz versus non-waltz metre accuracy.
6. **Live beat tracker as a causal bar-pointer filter.** Replace ACF + PLL with a particle or forward filter over
   (tempo, phase), in the style of Krebs et al. 2015. This targets the steady-state period and phase errors (live
   F 0.63). Test: live beat F and AMLt on dev, then test.
7. **Onset detection.** Adaptive whitening (Stowell & Plumbley) for soft onsets such as bowed strings and voice.
   Leveau has only 17 files, so a larger onset set is needed (*download*: the Böck onset set).
8. **Loudness check.** Run the live BS.1770 path against pyloudnorm on dev files and on the EBU Tech 3341 test
   signals (synthesised locally). Target: within 0.5 LU.

### Audio understanding
9. **Structure.** Score section boundaries (hit rate at ±0.5 s and ±3 s, mir_eval.segment). *Download*: Harmonix
   or SALAMI annotations; audio availability decides which.
10. **Vocal activity.** Use a frame-level voice detector to drive a "voice" visual layer. Test: Jamendo VAD
    (*download*, CC audio).
11. **Genre and mood tags.** Score the existing MusiCNN tags on GTZAN genre (on disk), using an artist-filtered split
    because GTZAN repeats tracks and artists (Sturm 2013). Report accuracy only with that caveat.

### Spatial analysis (stereo now; FOA/binaural later)
12. **Per-band stereo image.** Per log band, compute ILD, inter-channel coherence and mid/side ratio. Build an
    azimuth histogram from per-bin pan indices (ADRess-style, Barry & Lawlor 2004), so the visuals know where
    sources sit and not only how wide the mix is. Test: synthetic mixes with known pan positions (median azimuth
    error, per-source recall). Then MUSDB18 stems (*download*): estimated pan per stem against the stem's own ILD.
13. **Direct/ambient split.** Use an inter-channel coherence-based primary/ambient decomposition to get a
    reverb/ambience amount. Test: synthetic dry sources convolved with known-RT60 impulse responses (correlation
    with DRR).
14. **First-order ambisonics input (Meta Reality Labs relevance).** Estimate direction of arrival from the
    pseudo-intensity vector per time-frequency bin, giving sound-source azimuth/elevation for 3D visuals. Test:
    synthetic FOA scenes, then STARSS23 (*download*): DOA error and localisation recall at 20°.

Order: 5 and 6 first (data on disk, largest remaining gaps), then 1, 2 and 12 (no download), then the rest as
datasets are approved.
