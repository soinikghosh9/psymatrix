// Shared WGSL: the frame uniform block, the Bessel LUT, colour helpers, noise, and the cymatic field library.
// Every pipeline uses @group(0) = { uniform U, Bessel LUT }.

export const U_VEC4 = 83;

// Uniform slot indices (vec4 index). Keep in sync with the WGSL accessors below.
export const U = {
  A: 0, // res.x, res.y, time, dt
  B: 1, // level, bass, mid, high
  C: 2, // kick, snare, hat, flux
  D: 3, // beatPhase, beatPulse, bpm, novelty
  E: 4, // hue, sat, bright, flatness
  F: 5, // width, balance, consonance, intensity
  M0: 6, M1: 7, M2: 8, // current modes (p, q, amp, kind)
  PM0: 9, PM1: 10, PM2: 11, // previous modes
  G: 12, // sym, plateShape, drop, buildup
  PAL_A: 13, PAL_B: 14, PAL_C: 15, PAL_D: 16,
  H: 17, // sub, lowmid, highmid, air
  K: 18, // rot, zoom, warp, aberration
  L: 19, // modeBlend, variant, seed, feedback
  N: 20, // flow, -, -, centroid01
  R: 21, // seconds since the last kick, snare, hat, beat
  DANCE: 23, // bounce (0..1 on each move), sway (-1..1, alternating), lift (4-bar swell), moves per beat
  MOOD: 35, // arousal, valence, groove (move size), beat count
  SOLIDS: 64, // face-plane radii of shapes A and B (3 vec4 each)
  PHYS: 82, // driving frequency (Hz), plate acceleration (rel.), sand hop scale, 0
  MEMBER: 70, // 24 x (glow, spin) of the swarm members, two per vec4
  SWARM: 40, // 24 x (centre xyz, radius) of the geometry swarm
  SHAPE: 36, // shape A, shape B, morph 0..1 (geometry looks)
  S: 22, // tracked pitch hue (circle of fifths), tonal confidence, impact (kick|snare envelope), bar phase
  LOG: 24, // 8 vec4 = 32 log bands
  CHROMA: 32, // 3 vec4 = 12 pitch classes
} as const;

export const COMMON_WGSL = /* wgsl */ `
diagnostic(off, derivative_uniformity);
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const BESSEL_SAMPLES: i32 = 2048;
const BESSEL_XMAX: f32 = 64.0;

struct Uniforms { v: array<vec4f, ${U_VEC4}> };
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> besselLut: array<f32>;
@group(0) @binding(2) var plateTex: texture_2d<f32>;
@group(0) @binding(3) var plateSmp: sampler;

fn uRes() -> vec2f { return u.v[0].xy; }
fn uTime() -> f32 { return u.v[0].z; }
fn uDt() -> f32 { return u.v[0].w; }
fn uLevel() -> f32 { return u.v[1].x; }
fn uBass() -> f32 { return u.v[1].y; }
fn uMid() -> f32 { return u.v[1].z; }
fn uHigh() -> f32 { return u.v[1].w; }
fn uKick() -> f32 { return u.v[2].x; }
fn uSnare() -> f32 { return u.v[2].y; }
fn uHat() -> f32 { return u.v[2].z; }
fn uFlux() -> f32 { return u.v[2].w; }
fn uBeatPhase() -> f32 { return u.v[3].x; }
fn uBeatPulse() -> f32 { return u.v[3].y; }
fn uNovelty() -> f32 { return u.v[3].w; }
fn uHue() -> f32 { return u.v[4].x; }
fn uSat() -> f32 { return u.v[4].y; }
fn uBright() -> f32 { return u.v[4].z; }
fn uFlatness() -> f32 { return u.v[4].w; }
fn uWidth() -> f32 { return u.v[5].x; }
fn uBalance() -> f32 { return u.v[5].y; }
fn uConsonance() -> f32 { return u.v[5].z; }
fn uIntensity() -> f32 { return u.v[5].w; }
fn uPhys() -> vec4f { return u.v[82]; }
fn uSym() -> f32 { return u.v[12].x; }
fn uPlateShape() -> f32 { return u.v[12].y; }
fn uDrop() -> f32 { return u.v[12].z; }
fn uBuild() -> f32 { return u.v[12].w; }
fn uRot() -> f32 { return u.v[18].x; }
fn uZoom() -> f32 { return u.v[18].y; }
fn uWarp() -> f32 { return u.v[18].z; }
fn uAberr() -> f32 { return u.v[18].w; }
fn uModeBlend() -> f32 { return u.v[19].x; }
fn uVariant() -> f32 { return u.v[19].y; }
fn uSeed() -> f32 { return u.v[19].z; }
fn uFeedback() -> f32 { return u.v[19].w; }
// flow: integrated musical energy (Speed CHOP); use instead of time for audio-driven motion
fn uFlow() -> f32 { return u.v[20].x; }
fn uBounce() -> f32 { return u.v[23].x; }
fn uSway() -> f32 { return u.v[23].y; }
fn uLift() -> f32 { return u.v[23].z; }
fn uArousal() -> f32 { return u.v[35].x; }
fn uValence() -> f32 { return u.v[35].y; }
fn uGroove() -> f32 { return u.v[35].z; }
fn uBeats() -> f32 { return u.v[35].w; }
fn uShape() -> vec3f { return u.v[36].xyz; }
fn uKickAge() -> f32 { return u.v[21].x; }
fn uSnareAge() -> f32 { return u.v[21].y; }
fn uHatAge() -> f32 { return u.v[21].z; }
fn uBeatAge() -> f32 { return u.v[21].w; }
fn uPitchHue() -> f32 { return u.v[22].x; }
fn uTonal() -> f32 { return u.v[22].y; }
fn uImpact() -> f32 { return u.v[22].z; }
fn uBarPhase() -> f32 { return u.v[22].w; }
// expanding ring from a hit 'age' seconds ago: radius = age * speed, Gaussian width w, fading over ~0.6 s
fn shock(r: f32, age: f32, speed: f32, w: f32) -> f32 {
  let d = (r - age * speed) / w;
  // fades in as it leaves the centre, so a fresh hit reads as a ring rather than a blob
  return select(0.0, exp(-d * d) * exp(-age * 3.5) * smoothstep(0.0, 0.15, age * speed), age < 1.5);
}
fn uSub() -> f32 { return u.v[17].x; }
fn uAir() -> f32 { return u.v[17].w; }
fn uLog(i: i32) -> f32 { let c = clamp(i, 0, 31); return u.v[24 + c / 4][c % 4]; }
fn uChroma(i: i32) -> f32 { let c = ((i % 12) + 12) % 12; return u.v[32 + c / 4][c % 4]; }

// cosine palette (a + b cos(2π(c t + d)))
fn pal(t: f32) -> vec3f {
  return u.v[13].xyz + u.v[14].xyz * cos(TAU * (u.v[15].xyz * t + u.v[16].xyz));
}
fn hsv(h: f32, s: f32, v: f32) -> vec3f {
  let k = vec3f(1.0, 2.0 / 3.0, 1.0 / 3.0);
  let p = abs(fract(vec3f(h) + k) * 6.0 - 3.0);
  return v * mix(vec3f(1.0), clamp(p - 1.0, vec3f(0.0), vec3f(1.0)), s);
}
fn rot2(a: f32) -> mat2x2f { let c = cos(a); let s = sin(a); return mat2x2f(c, s, -s, c); }

fn hash21(p: vec2f) -> f32 {
  var q = fract(p * vec2f(123.34, 456.21));
  q += dot(q, q + 45.32);
  return fract(q.x * q.y);
}
fn hash11(x: f32) -> f32 { return fract(sin(x * 127.1) * 43758.5453); }
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rnd(seed: u32) -> f32 { return f32(pcg(seed)) / 4294967295.0; }

fn vnoise(p: vec2f) -> f32 {
  let i = floor(p); let f = fract(p);
  let w = f * f * (3.0 - 2.0 * f);
  let a = hash21(i); let b = hash21(i + vec2f(1.0, 0.0));
  let c = hash21(i + vec2f(0.0, 1.0)); let d = hash21(i + vec2f(1.0, 1.0));
  return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}
fn fbm(p0: vec2f) -> f32 {
  var p = p0; var a = 0.5; var s = 0.0;
  for (var i = 0; i < 5; i++) { s += a * vnoise(p); p = rot2(0.5) * p * 2.03; a *= 0.5; }
  return s;
}

// ---- cymatic field library (plate coordinates p in [-1, 1]^2) ----
fn besselJ(n: i32, x: f32) -> f32 {
  let xx = clamp(x, 0.0, BESSEL_XMAX) / BESSEL_XMAX * f32(BESSEL_SAMPLES - 1);
  let i0 = i32(floor(xx));
  let i1 = min(i0 + 1, BESSEL_SAMPLES - 1);
  let base = clamp(n, 0, 23) * BESSEL_SAMPLES;
  return mix(besselLut[base + i0], besselLut[base + i1], fract(xx));
}

// Square free-edge plate (Ritz / Chladni): cos(nπx)cos(mπy) + s cos(mπx)cos(nπy), x,y in [0,1]
fn chladniSquare(p: vec2f, m: f32, n: f32, s: f32) -> f32 {
  let x = p * 0.5 + 0.5;
  return 0.5 * (cos(n * PI * x.x) * cos(m * PI * x.y) + s * cos(m * PI * x.x) * cos(n * PI * x.y));
}
// Circular plate / membrane mode J_n(k r) cos(nθ), normalised by the approximate peak of J_n.
fn circularMode(p: vec2f, n: f32, k: f32) -> f32 {
  let r = length(p);
  let th = atan2(p.y, p.x);
  let ni = i32(n + 0.5);
  let peak = select(1.0, 0.6748 * pow(max(n, 1.0), -1.0 / 3.0), ni > 0);
  return besselJ(ni, k * r) * cos(n * th) / peak;
}
// Faraday-wave pattern: W standing plane waves at angles πj/W (W=2 squares, 3 hexagons, 4+ quasipatterns).
fn faraday(p: vec2f, w: f32, k: f32) -> f32 {
  var s = 0.0;
  let wi = i32(w + 0.5);
  for (var j = 0; j < wi; j++) {
    let a = PI * f32(j) / f32(wi);
    s += cos(k * dot(p, vec2f(cos(a), sin(a))));
  }
  return s / f32(max(wi, 1));
}
// Physical plate (kind 4): forced Kirchhoff response computed by PlateModel. Circular plates turn with uRot()
// (the drive point is off-centre, so this is the same as rotating the mount).
fn platePos(p: vec2f) -> vec2f { return select(p, rot2(uRot()) * p, uPlateShape() > 0.5); }
fn plateSample(p: vec2f) -> vec3f {
  let s = textureSampleLevel(plateTex, plateSmp, platePos(p) * 0.5 + 0.5, 0.0).rgb;
  // gradient back to unrotated plate coordinates: d/dp = R^T d/dq
  let g = select(s.yz, transpose(rot2(uRot())) * s.yz, uPlateShape() > 0.5);
  return vec3f(s.x, g);
}
// Mode descriptor: (p, q, amp, kind). kind 0 square antisym, 1 square sym, 2 circular, 3 faraday, 4 physical plate.
fn modeVal(p: vec2f, m: vec4f) -> f32 {
  let kind = i32(m.w + 0.5);
  if (m.z <= 0.0) { return 0.0; }
  if (kind == 4) { return plateSample(p).x; }
  if (kind == 0) { return chladniSquare(p, m.x, m.y, -1.0); }
  if (kind == 1) { return chladniSquare(p, m.x, m.y, 1.0); }
  if (kind == 2) { return circularMode(rot2(uRot()) * p, m.x, m.y); }
  return faraday(rot2(uRot()) * p, m.x, m.y);
}
fn fieldSet(p: vec2f, a: i32) -> f32 {
  let m0 = u.v[a]; let m1 = u.v[a + 1]; let m2 = u.v[a + 2];
  let wsum = max(m0.z + m1.z + m2.z, 1e-3);
  return (m0.z * modeVal(p, m0) + m1.z * modeVal(p, m1) + m2.z * modeVal(p, m2)) / wsum;
}
// The live vibration field: cross-fade from the previous to the current mode set.
fn field(p: vec2f) -> f32 {
  let b = uModeBlend();
  if (b >= 0.999) { return fieldSet(p, 6); }
  return mix(fieldSet(p, 9), fieldSet(p, 6), b);
}
// field value and gradient: exact (analytic, from the plate texture) when the physical plate is fully on,
// else forward differences of field()
fn fieldGrad(p: vec2f) -> vec3f {
  if (uModeBlend() >= 0.999 && u.v[6].w > 3.5) { return plateSample(p); }
  let e = 1.5 / 512.0;
  let z = field(p);
  return vec3f(z, (field(p + vec2f(e, 0.0)) - z) / e, (field(p + vec2f(0.0, e)) - z) / e);
}

// Fullscreen triangle
struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vsFull(@builtin(vertex_index) i: u32) -> VOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VOut;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}
// Centred square coordinates: shorter screen axis spans [-1/zoom, 1/zoom].
fn centred(uv: vec2f) -> vec2f {
  let r = uRes();
  let s = min(r.x, r.y);
  return (uv * r - 0.5 * r) / (0.5 * s);
}
`;
