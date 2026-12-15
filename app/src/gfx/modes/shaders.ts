// Fragment-shader modes: spectral contour mandala, psychedelic fields, sacred geometry (raymarched), visionary lattice.
// Note: derivatives (fwidth) must be taken in uniform control flow, so these shaders avoid early returns.

export const CONTOUR_WGSL = /* wgsl */ `
fn lineAA(d: f32, w: f32) -> f32 { return 1.0 - smoothstep(0.0, w, d); }

@fragment fn fs(i: VOut) -> @location(0) vec4f {
  let p0 = centred(i.uv) / (0.95 * uZoom());
  // kick shockwave: a ring travels outward and pushes the contours as it passes
  let sh = shock(length(p0), uKickAge(), 1.7, 0.07);
  let p = p0 * (1.0 - 0.05 * sh);
  // instrument envelopes (exact hit times, not the smoothed bands)
  let kE = exp(-uKickAge() * 7.0);
  let sE = exp(-uSnareAge() * 9.0);
  let hE = exp(-uHatAge() * 14.0);
  let r = length(p);
  let th = atan2(p.y, p.x);
  let hue0 = uHue() + uPitchHue() * uTonal() * 0.5;
  let disk = smoothstep(1.0, 0.99, r);

  // family 1: iso-contours of the live field, one hue per level (rainbow line-art)
  let z = field(p);
  let K = 5.0 + uIntensity() * 5.0 + uBuild() * 4.0;
  // the levels drift slowly; each kick ring pushes the contour levels outward as it passes (a ripple through
  // the line family) and each snare nudges the levels apart
  let v = z * K + uFlow() * 0.07 + 0.45 * sh + 0.25 * sE * sign(z);
  let fw = max(fwidth(v), 1e-4);
  let d1 = abs(fract(v + 0.5) - 0.5) / fw;
  let lvl = floor(v + 0.5);
  let thick = 0.9 + kE * 1.6 + uKick() * 0.6;
  // lines dim between hits and flash on kicks, so the drum pattern reads in the line art
  var col = hsv(lvl * 0.137 + hue0, 0.85 - 0.35 * kE, 1.0) * lineAA(d1, thick) * (0.38 + 0.55 * kE + 0.15 * uBounce());
  // hi-hats: sparks running along the contour lines
  let spark = step(0.975, hash21(floor(p * 90.0) + floor(uTime() * 24.0))) * hE;
  col += vec3f(1.0, 0.97, 0.9) * lineAA(d1, thick * 1.5) * spark * 1.6;
  col += pal(hue0 + 0.1 + r * 0.3) * sh * 0.8;

  // family 2: second mode alone, offset hues, so two interference families weave together
  let z2 = modeVal(rot2(-uRot() * 2.0) * p, u.v[7]) * select(0.0, 1.0, u.v[7].z > 0.0);
  let v2 = z2 * K * 0.7 - uFlow() * 0.1;
  let fw2 = max(fwidth(v2), 1e-4);
  let d2 = abs(fract(v2 + 0.5) - 0.5) / fw2;
  col += hsv(floor(v2 + 0.5) * 0.21 + hue0 + 0.5, 0.9, 1.0) * lineAA(d2, 0.8 + sE) * (0.25 + 0.5 * sE);

  // rose curve r = |cos(k θ)|, k from the dominant interval ratio
  let k = 1.0 + floor(uSym() * 0.5) + 0.5 * f32(i32(uVariant()) % 2);
  let rr = abs(cos(k * (th + uRot())));
  let dr = abs(r - rr) / max(fwidth(r - rr), 1e-4);
  col += pal(r + uHue()) * lineAA(dr, 1.2 + 1.5 * sE) * (0.18 + sE * 1.1);

  // flower-of-life circles: radius R on a hexagonal lattice, breathing with the beat
  let R = 0.25 * (1.0 + 0.1 * uBounce());
  let rq = rot2(uRot() * 0.5) * p;
  let a1 = vec2f(R, 0.0);
  let a2 = vec2f(R * 0.5, R * 0.8660254);
  let det = a1.x * a2.y - a1.y * a2.x;
  let fu = (rq.x * a2.y - rq.y * a2.x) / det;
  let fv = (a1.x * rq.y - a1.y * rq.x) / det;
  var dmin = 1e9;
  for (var di = -1; di <= 1; di++) {
    for (var dj = -1; dj <= 1; dj++) {
      let cc = (floor(fu) + f32(di)) * a1 + (floor(fv) + f32(dj)) * a2;
      dmin = min(dmin, abs(length(rq - cc) - R));
    }
  }
  let fwc = max(fwidth(length(rq)), 1e-4);
  col += pal(0.3 + uHue() + r * 0.4) * lineAA(dmin / fwc, 0.9) * (0.12 + 0.3 * hE) * (0.4 + uMid());

  // spectrum as rings: radius ↔ log-frequency band
  let band = uLog(i32(r * 31.0));
  col += pal(r * 1.5 + uHue()) * band * band * 0.05;
  // body tint by field sign and centre bloom
  col += (pal(0.65 + z * 0.2 + uHue()) * 0.035 + vec3f(0.0, 0.01, 0.03)) * (0.4 + uLevel());
  col += vec3f(1.0, 0.95, 0.9) * exp(-r * r * 200.0) * (0.08 + 0.4 * uBeatPulse());
  col *= disk;
  // bright rim
  let rim = exp(-pow((r - 1.0) / 0.006, 2.0));
  col += vec3f(1.0, 0.95, 0.9) * rim * (0.35 + 1.2 * kE);
  col *= 0.8 + uLevel() * 0.6;
  return vec4f(col, 1.0);
}
`;

export const PSY_WGSL = /* wgsl */ `
@fragment fn fs(i: VOut) -> @location(0) vec4f {
  var p = centred(i.uv) / uZoom();
  let t = uFlow();
  let n = max(uSym(), 2.0);
  var r = length(p);
  var a = atan2(p.y, p.x) + uRot() + 0.12 * uSway();
  let seg = TAU / n;
  a = abs(fract(a / seg + 0.5) - 0.5) * seg;   // mirrored kaleidoscope
  // log-polar tunnel drift
  // the tunnel steps forward on every dance move (smooth, tempo-locked)
  let lr = log(max(r, 1e-3)) - t * 0.12 - 0.16 * uBounce();
  let q = vec2f(cos(a), sin(a)) * exp(fract(lr * 0.5) * 2.0 - 1.0);
  let warp = uWarp();
  let w1 = vec2f(fbm(q * 2.0 + t * 0.07), fbm(q * 2.0 + vec2f(5.2, 1.3) - t * 0.05));
  let w2 = vec2f(fbm(q * 2.0 + w1 * (2.0 + warp * 3.0) + vec2f(1.7, 9.2)), fbm(q * 2.0 + w1 * 2.0 + vec2f(8.3, 2.8)));
  let v = fbm(q * 1.5 + w2 * (2.5 + uBass() * 2.0));
  let z = field(q * 0.8);
  let bands = sin(v * 18.0 + z * 4.0 - t * 1.5) * 0.5 + 0.5;
  let hue0 = uHue() + uPitchHue() * uTonal() * 0.4 + 0.5 * uDrop();
  var col = pal(v * 1.7 + z * 0.25 + hue0 + t * 0.02);
  // hats sharpen the filigree bands, the build-up brightens towards the drop
  col *= (0.15 + 1.1 * v * v + 0.5 * pow(bands, 6.0 - 3.5 * exp(-uHatAge() * 10.0)) * (0.3 + uHigh())) * (1.0 + 0.5 * uBuild());
  col += pal(uHue() + 0.5) * pow(abs(z), 6.0) * 0.6 * uMid();
  // darker base so the hits have headroom (the field was near white on loud passages)
  col *= 0.32 + uLevel() * 0.55 + uKick() * 0.3;
  col *= 0.8 + 0.6 * uLog(i32(clamp(r * 26.0 + 3.0, 0.0, 31.0)));
  col += vec3f(1.0) * exp(-r * r * 30.0) * uBeatPulse() * 0.5;
  col += pal(hue0 + 0.3) * shock(r, uKickAge(), 2.0, 0.1) * 0.6;
  return vec4f(col, 1.0);
}
`;

export const SACRED_WGSL = /* wgsl */ `
// Sacred geometry: Platonic solids and their compounds as glowing wire frames, built from face planes
// (generalised distance functions). Shapes morph into one another over a bar at phrase boundaries; everything
// moves on the choreographer's tempo-locked dance curves (turn steps, bounce, sway), never on raw impulses.
fn rotY(a: f32) -> mat3x3f { let c = cos(a); let s = sin(a); return mat3x3f(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c); }
fn rotX(a: f32) -> mat3x3f { let c = cos(a); let s = sin(a); return mat3x3f(1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c); }
fn rotZ(a: f32) -> mat3x3f { let c = cos(a); let s = sin(a); return mat3x3f(c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0); }

const PHI_A: f32 = 0.5257311;
const PHI_B: f32 = 0.8506508;
const ICO_A: f32 = 0.3568221;
const ICO_B: f32 = 0.9341724;
const IS3: f32 = 0.5773503;

// largest and second-largest plane value (their difference is small on an edge)
struct PP { m1: f32, m2: f32 };
fn pushv(q: PP, v: f32) -> PP {
  var r = q;
  if (v > r.m1) { r.m2 = r.m1; r.m1 = v; } else if (v > r.m2) { r.m2 = v; }
  return r;
}
// Every solid is a max over shared face-plane families, each with its own inradius (1e3 = family unused);
// unions (star tetrahedron, cube + octahedron compound) take the nearer of two such lobes. The radii come from
// the CPU (slots 64..66 for shape A, 67..69 for shape B), so there is no per-shape branching in the shader:
// families: cube (3), octahedron (4), dodecahedron (6), icosahedron extra (6), tetrahedron (4), inverted tetrahedron (4)
struct Planes { c: vec3f, o: vec4f, d0: vec3f, d1: vec3f, i0: vec3f, i1: vec3f, t: vec4f };
fn planes(p: vec3f) -> Planes {
  var P: Planes;
  P.c = abs(p);
  let to = vec4f(dot(p, vec3f(IS3, IS3, IS3)), dot(p, vec3f(-IS3, -IS3, IS3)), dot(p, vec3f(-IS3, IS3, -IS3)), dot(p, vec3f(IS3, -IS3, -IS3)));
  P.t = to;
  P.o = abs(to);
  P.d0 = abs(vec3f(dot(p, vec3f(0.0, PHI_B, PHI_A)), dot(p, vec3f(0.0, -PHI_B, PHI_A)), dot(p, vec3f(PHI_A, 0.0, PHI_B))));
  P.d1 = abs(vec3f(dot(p, vec3f(-PHI_A, 0.0, PHI_B)), dot(p, vec3f(PHI_B, PHI_A, 0.0)), dot(p, vec3f(-PHI_B, PHI_A, 0.0))));
  P.i0 = abs(vec3f(dot(p, vec3f(0.0, ICO_A, ICO_B)), dot(p, vec3f(0.0, -ICO_A, ICO_B)), dot(p, vec3f(ICO_B, 0.0, ICO_A))));
  P.i1 = abs(vec3f(dot(p, vec3f(-ICO_B, 0.0, ICO_A)), dot(p, vec3f(ICO_A, ICO_B, 0.0)), dot(p, vec3f(-ICO_A, ICO_B, 0.0))));
  return P;
}
fn push3(q: PP, v: vec3f) -> PP { return pushv(pushv(pushv(q, v.x), v.y), v.z); }
fn push4(q: PP, v: vec4f) -> PP { return pushv(push3(q, v.xyz), v.w); }
// one lobe: radii (cube, octa, dodeca, icosa-extra, tetra, inverted tetra) -> (distance, edge metric)
fn lobe(P: Planes, ra: vec4f, rb: vec2f) -> vec2f {
  var q = PP(-1e9, -1e9);
  q = push3(q, P.c - ra.x);
  q = push4(q, P.o - ra.y);
  q = push3(q, P.d0 - ra.z); q = push3(q, P.d1 - ra.z);
  q = push3(q, P.i0 - ra.w); q = push3(q, P.i1 - ra.w);
  q = push4(q, P.t - rb.x);
  q = push4(q, -P.t - rb.y);
  return vec2f(q.m1, (q.m1 - q.m2) * 0.5);
}
fn pick2(a: vec2f, b: vec2f) -> vec2f { return select(b, a, a.x < b.x); }
// shape 0 = A, 1 = B (the choreographer's current pair): (distance, edge metric) for circumradius 1
fn shapeSd(p: vec3f, which: i32) -> vec2f {
  let base = 64 + which * 3;
  let P = planes(p);
  let s0 = u.v[base]; let s1 = u.v[base + 1]; let s2 = u.v[base + 2];
  let l1 = lobe(P, s0, s1.xy);
  if (min(min(s1.z, s1.w), min(min(s2.x, s2.y), min(s2.z, s2.w))) > 999.0) { return l1; }
  return pick2(l1, lobe(P, vec4f(s1.zw, s2.xy), s2.zw));
}
// wire frame: struts along the solid's edges (near the surface and near an edge), width w in world units
fn frame1(p: vec3f, which: i32, sc: f32, w: f32) -> f32 {
  let s = shapeSd(p / sc, which);
  return max(abs(s.x) - w / sc, s.y - 1.6 * w / sc) * sc;
}
// shape change as a dance figure: the old frame expands and thins away while the new one spins in from the
// centre (blending two frames directly would dissolve their edges)
fn frameSd(p: vec3f, m: f32, w: f32) -> f32 {
  var d = 1e9;
  if (m < 0.999) { d = frame1(p, 0, 1.0 + 0.6 * m, w * (1.0 - m)); }
  if (m > 0.001) { d = min(d, frame1(rotY((1.0 - m) * 2.0) * p, 1, mix(0.15, 1.0, m), w * m)); }
  return d;
}
fn solidSd(p: vec3f, m: f32) -> f32 {
  if (m >= 0.999) { return shapeSd(p, 1).x; }
  return mix(shapeSd(p, 0).x, shapeSd(p, 1).x, m);
}
fn edgeAt(p: vec3f, m: f32) -> f32 {
  if (m >= 0.999) { return shapeSd(p, 1).y; }
  return mix(shapeSd(p, 0).y, shapeSd(p, 1).y, m);
}
fn torusSd(p: vec3f, R: f32, r: f32) -> f32 { return length(vec2f(length(p.xz) - R, p.y)) - r; }

// ---- swarm: NS solids flying between collective formations (centres + radii from the CPU, slots 40..63) ----
const NSW: i32 = 24;
// per member (glow, spin): glow from its own frequency band and the hats, spin from the snare flips
fn memberGS(i: i32) -> vec2f { let v = u.v[70 + i / 2]; return select(v.zw, v.xy, i % 2 == 0); }
fn memberRot(i: i32) -> mat3x3f { let fi = f32(i); return rotY(uRot() * 1.5 + fi * 1.3) * rotX(fi * 0.9 + uRot() * 0.7 + memberGS(i).y); }
// (distance, material, member index); material 0 = wire, 3 = crystal
fn swarmSd(p: vec3f, wire: bool) -> vec3f {
  var best = 1e9; var second = 1e9; var bi = 0;
  for (var i = 0; i < NSW; i++) {
    let s = u.v[40 + i];
    let dc = length(p - s.xyz) - s.w * 1.05;
    if (dc < best) { second = best; best = dc; bi = i; } else if (dc < second) { second = dc; }
  }
  if (best > 0.15) { return vec3f(best + 0.02, select(3.0, 0.0, wire), f32(bi)); }
  let s = u.v[40 + bi];
  let lp = memberRot(bi) * (p - s.xyz) / s.w;
  let sh = uShape();
  var d = 0.0;
  if (wire) { d = frameSd(lp, sh.z, 0.06) * s.w; } else { d = solidSd(lp, sh.z) * s.w; }
  return vec3f(min(d, second), select(3.0, 0.0, wire), f32(bi));
}
// one member alone (used for normals at a hit, so the 24-member search is not repeated)
fn memberSd(p: vec3f, i: i32, wire: bool) -> f32 {
  let s = u.v[40 + i];
  let lp = memberRot(i) * (p - s.xyz) / s.w;
  let sh = uShape();
  if (wire) { return frameSd(lp, sh.z, 0.06) * s.w; }
  return solidSd(lp, sh.z) * s.w;
}
fn hitSd(p: vec3f, i: i32) -> f32 {
  let variant = i32(uVariant() + 0.5);
  if (variant == 2) { return figure(p).x; }
  return memberSd(p, i, variant == 1);
}
fn swarmEdge(p: vec3f, i: i32) -> f32 {
  let s = u.v[40 + i];
  let lp = memberRot(i) * (p - s.xyz) / s.w;
  let sh = uShape();
  return edgeAt(lp, sh.z);
}

// single grand figure (variant C): (distance, material) 0 frame, 1 inner solid, 2 rings
fn figure(p: vec3f) -> vec2f {
  let sh = uShape();
  let m = sh.z;
  let size = 1.05 * (1.0 + 0.07 * uBounce());
  let tilt = 0.35 + 0.22 * uSway();
  let q = rotX(tilt) * rotY(uRot()) * p / size;
  var d = vec2f(frameSd(q, m, 0.016) * size, 0.0);
  let si = size * 0.45 * (1.0 + 0.1 * uBounce());
  let qi = rotY(-uRot() * 1.6) * rotZ(0.5 * uSway()) * p / si;
  d = pick2(d, vec2f(solidSd(qi, m) * si, 1.0));
  let r1 = torusSd(rotX(1.2 + 0.3 * uSway()) * rotY(uRot() * 0.5) * p, 1.55, 0.006);
  let r2 = torusSd(rotZ(1.0 - 0.3 * uSway()) * rotY(-uRot() * 0.7) * p, 1.7, 0.005);
  return pick2(d, vec2f(min(r1, r2), 2.0));
}

// (distance, material, member index)
fn scene(p: vec3f) -> vec3f {
  let variant = i32(uVariant() + 0.5);
  if (variant == 2) { let f = figure(p); return vec3f(f, 0.0); }
  return swarmSd(p, variant == 1);
}

@fragment fn fs(i: VOut) -> @location(0) vec4f {
  let uv = centred(i.uv);
  let t = uFlow();
  let orbit = t * 0.05 + 0.6;
  let dist = 4.0 / uZoom() - 0.15 * uBounce();
  let ro = vec3f(sin(orbit) * dist, 0.5 + 0.2 * sin(t * 0.03), cos(orbit) * dist);
  let fwd = normalize(-ro);
  let right = normalize(cross(vec3f(0.0, 1.0, 0.0), fwd));
  let up = cross(fwd, right);
  let rd = normalize(fwd * 1.7 + right * uv.x - up * uv.y);
  let hue0 = uHue() + uPitchHue() * uTonal() * 0.35;
  var tt = 0.0;
  var glow = vec3f(0.0);
  var hit = false;
  var mat = 0.0;
  var idx = 0;
  for (var s = 0; s < 90; s++) {
    let pos = ro + rd * tt;
    let h = scene(pos);
    // halo: light scattered in the air around the solids
    let gc = select(pal(hue0 + 0.08 + h.z * 0.025), pal(hue0 + 0.55), h.y > 0.5 && h.y < 1.5);
    glow += gc * exp(-max(h.x, 0.0) * 40.0) * 0.012;
    if (h.x < 0.0006 * tt) { hit = true; mat = h.y; idx = i32(h.z); break; }
    tt += h.x * 0.9;
    if (tt > 9.0) { break; }
  }
  let energy = 0.55 + 0.6 * uLevel() + 0.5 * uBounce() + 0.4 * uImpact();
  var col = glow * energy;
  if (hit) {
    let pos = ro + rd * tt;
    let e = 0.0007 * tt;
    let k1 = vec3f(1.0, -1.0, -1.0); let k2 = vec3f(-1.0, -1.0, 1.0); let k3 = vec3f(-1.0, 1.0, -1.0); let k4 = vec3f(1.0, 1.0, 1.0);
    let nrm = normalize(k1 * hitSd(pos + k1 * e, idx) + k2 * hitSd(pos + k2 * e, idx) + k3 * hitSd(pos + k3 * e, idx) + k4 * hitSd(pos + k4 * e, idx));
    let l = normalize(vec3f(0.5, 0.8, -0.3));
    let dif = max(dot(nrm, l), 0.0);
    let fres = pow(1.0 - max(dot(nrm, -rd), 0.0), 3.0);
    let spec = pow(max(dot(reflect(rd, nrm), l), 0.0), 40.0);
    let tint = f32(idx) * 0.025;
    let mg = select(memberGS(idx).x, 0.0, i32(uVariant() + 0.5) == 2);
    if (mat < 0.5) {
      // gilded frame
      let base = pal(hue0 + 0.08 + tint);
      col += base * (0.25 + 0.9 * dif) * energy * (1.0 + 0.8 * mg) + vec3f(1.0, 0.95, 0.85) * spec * 0.8;
    } else if (mat < 1.5) {
      // inner glass of the grand figure
      col += pal(hue0 + 0.55) * (0.05 + fres * (1.1 + 1.5 * exp(-uHatAge() * 12.0))) * energy + vec3f(1.0) * spec * 0.6;
    } else if (mat < 2.5) {
      col += pal(hue0 + 0.3) * (0.6 + 0.8 * uLevel());
    } else {
      // crystal: dark tinted glass, glowing edges, Fresnel rim; hats make the edges sparkle
      let edge = exp(-swarmEdge(pos, idx) * 28.0);
      let body = pal(hue0 + tint + 0.5) * (0.06 + 0.25 * dif);
      col += body * energy * (1.0 + 0.5 * mg) + pal(hue0 + tint + 0.1) * edge * (0.7 + 1.1 * mg) * energy;
      col += pal(hue0 + tint + 0.2) * mg * 0.12;
      col += pal(hue0 + tint + 0.6) * fres * 0.7 * energy + vec3f(1.0) * spec * 0.7;
    }
    col *= exp(-max(tt - 2.5, 0.0) * 0.12);
  }
  // background: a faint lattice of circles far behind, breathing with the 4-bar lift
  let bq = uv * (3.0 + 0.3 * uLift());
  let hexd = abs(length(fract(bq) - 0.5) - 0.5);
  col += pal(hue0 + 0.7) * (0.012 + 0.02 * exp(-hexd * 30.0) * (0.3 + uLift())) * (1.0 - length(uv) * 0.4);
  return vec4f(col, 1.0);
}
`;

export const LATTICE_WGSL = /* wgsl */ `
// Hyperbolic {p,q} tiling of the Poincaré disk by repeated reflection into the fundamental triangle,
// with a Möbius flow driven by the music and an eye/iris motif at every tile centre.
fn cmul(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn cdiv(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / dot(b, b); }
fn mobius(z: vec2f, a: vec2f) -> vec2f {
  return cdiv(z - a, vec2f(1.0, 0.0) - cmul(vec2f(a.x, -a.y), z));
}

@fragment fn fs(i: VOut) -> @location(0) vec4f {
  let t = uFlow();
  let z0 = centred(i.uv) * 0.985 / uZoom();
  let r0 = length(z0);
  let pp = max(uSym(), 3.0);
  let qq = select(4.0, select(5.0, 7.0, pp < 3.5), pp < 4.5);
  let A = PI / pp;
  let B = PI / qq;
  let rr = sin(A) / sqrt(max(cos(B) * cos(B) - sin(A) * sin(A), 1e-4));
  let dd = sqrt(1.0 + rr * rr);
  // Möbius flow, stepping with the dance moves and swaying side to side
  let flow = 0.35 * vec2f(cos(t * 0.11 + uRot()), sin(t * 0.07)) * (0.4 + 0.6 * uLevel() + 0.4 * uBounce()) + vec2f(0.0, 0.08 * uSway());
  var z = mobius(rot2(uRot()) * z0, flow);
  var count = 0.0;
  let nA = vec2f(-sin(A), cos(A));
  let cc = vec2f(dd, 0.0);
  for (var it = 0; it < 40; it++) {
    var changed = false;
    if (z.y < 0.0) { z.y = -z.y; count += 1.0; changed = true; }
    let dl = dot(z, nA);
    if (dl > 0.0) { z -= 2.0 * dl * nA; count += 1.0; changed = true; }
    let w = z - cc;
    let l2 = dot(w, w);
    if (l2 < rr * rr) { z = cc + w * (rr * rr / l2); count += 1.0; changed = true; }
    if (!changed) { break; }
  }
  // distances to the three mirrors (edge filigree)
  let dEdge = abs(length(z - cc) - rr);
  let dSpoke = min(abs(z.y), abs(dot(z, nA)));
  let rz = length(z);
  // the hyperbolic scale shrinks toward the boundary
  let hs = 0.55 + 0.45 * (1.0 - r0 * r0);
  let fwz = max(fwidth(rz), 1e-5);
  var col = vec3f(0.0);
  let parity = count % 2.0;
  let tileHue = uHue() + uPitchHue() * uTonal() * 0.4 + floor(count * 0.5) * 0.07;
  col += pal(tileHue + parity * 0.5) * 0.05;
  // edges: glowing nerve filigree with flame flicker
  let flick = 0.6 + 0.4 * fbm(z * 20.0 + t * 0.6);
  let gb = uLog(i32(clamp(count * 1.3 + 2.0, 0.0, 31.0)));
  col += pal(tileHue + 0.15) * exp(-dEdge / (fwz * 3.0 + 0.004)) * 0.9 * flick * (0.4 + 0.6 * gb + 0.5 * uMid() + 1.2 * uSnare());
  col += pal(tileHue + 0.35) * exp(-dSpoke / (fwz * 2.0 + 0.003)) * 0.25 * (0.4 + uHigh());
  // eye at the tile centre: vesica lid, iris rings, pupil that dilates with the bass
  let eyeR = 0.32 * (1.0 / (1.0 + rr * 0.2));
  let ez = z / eyeR;
  let lid = max(length(ez - vec2f(0.0, -0.55)), length(ez - vec2f(0.0, 0.55))) - 1.05;
  let lidLine = exp(-abs(lid) / (fwz / eyeR * 2.0 + 0.02));
  let er = length(ez);
  let inEye = smoothstep(0.02, -0.02, lid);
  let iris = smoothstep(0.62, 0.58, er) * inEye;
  let pupil = smoothstep(0.24 + 0.14 * uBass(), 0.2 + 0.14 * uBass(), er);
  let irisPattern = 0.5 + 0.5 * sin(atan2(ez.y, ez.x) * (pp * 4.0) + er * 30.0 - t * 2.0);
  col += pal(tileHue + 0.6) * iris * (0.2 + 0.5 * irisPattern) * (0.5 + uLevel());
  col *= 1.0 - pupil * 0.95;
  col += vec3f(1.0, 0.95, 0.85) * exp(-er * er * 400.0) * (0.3 + uKick());
  col += pal(tileHue + 0.1) * lidLine * 0.6;
  // kick wave: tiles light up generation by generation outward through the tiling
  let gen = count * 0.5 - uKickAge() * 14.0;
  col += pal(tileHue + 0.25) * exp(-gen * gen * 0.5) * exp(-uKickAge() * 2.5) * 0.35;
  col *= hs * (0.7 + uLevel() * 0.6);
  // boundary of the disk: fiery halo
  col *= smoothstep(1.0, 0.985, r0);
  col += pal(uHue() + 0.05) * exp(-abs(r0 - 1.0) * 60.0) * (0.25 + uBass() * 0.6);
  return vec4f(col, 1.0);
}
`;
