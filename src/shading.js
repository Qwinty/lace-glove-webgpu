// Shading in WGSL: one analytic studio (large window, warm room) seen by every material, plus baked diffuse light per vertex.
import { wgslFn, wgsl } from 'three/tsl';

export const common = wgsl(/* wgsl */`
const PI: f32 = 3.14159265;
const WIN_C = vec3f(780.0, 520.0, 340.0);
fn sat(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn boxSoft(x: f32, h: f32, s: f32) -> f32 { return smoothstep(-s, s, h - abs(x)); }
fn hash31(p: vec3f) -> f32 {
  var q = fract(p * vec3f(0.1031, 0.1030, 0.0973)); q += dot(q, q.yxz + 33.33);
  return fract((q.x + q.y) * q.z);
}
fn vnoise(p: vec3f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  let a = mix(mix(hash31(i), hash31(i + vec3f(1,0,0)), u.x), mix(hash31(i + vec3f(0,1,0)), hash31(i + vec3f(1,1,0)), u.x), u.y);
  let b = mix(mix(hash31(i + vec3f(0,0,1)), hash31(i + vec3f(1,0,1)), u.x), mix(hash31(i + vec3f(0,1,1)), hash31(i + vec3f(1,1,1)), u.x), u.y);
  return mix(a, b, u.z);
}
fn fbm(p: vec3f) -> f32 { return vnoise(p) * 0.55 + vnoise(p * 2.13 + 7.1) * 0.28 + vnoise(p * 4.31 + 3.7) * 0.17; }
// radiance arriving at p from direction d, blurred for a lobe of roughness r
fn studio(p: vec3f, d: vec3f, r: f32) -> vec3f {
  let up = d.y * 0.5 + 0.5;
  let side = d.x * 0.5 + 0.5;
  var c = vec3f(1.0, 0.93, 0.85) * mix(0.105, 0.04, side);
  c *= mix(0.55, 1.25, smoothstep(0.1, 0.8, up));
  // pale wall on the left lifts the shadow side a little, dark floor grounds the metal
  c += vec3f(0.10, 0.092, 0.082) * smoothstep(0.35, 1.0 , -d.x) * smoothstep(-0.7, 0.2, d.y);
  c *= mix(1.0, 0.45, smoothstep(0.25 + r, -0.35 - r, d.y + 0.35));
  // a white card on the shadow side and a pale ceiling give polished surfaces something to show
  c += vec3f(1.0, 0.95, 0.88) * 0.42 * smoothstep(0.80 - r * 0.6, 0.93 + r * 0.3, dot(d, vec3f(-0.72, 0.18, 0.67))) / (1.0 + r * r * 6.0);
  c += vec3f(1.0, 0.92, 0.79) * mix(0.33, 0.14, smoothstep(-0.7, 0.7, d.x)) * smoothstep(0.10, -0.55 - r * 0.3, d.z);
  let n = normalize(WIN_C);
  let u = normalize(cross(vec3f(0, 1, 0), n));
  let v = cross(n, u);
  let dn = dot(d, n);
  if (dn > 0.02) {
    let t = dot(WIN_C - p, n) / dn;
    let q = p + d * t - WIN_C;
    let x = dot(q, u); let y = dot(q, v);
    let s = 14.0 + r * r * t * 1.5;
    var k = boxSoft(x, 375.0, s) * boxSoft(y, 475.0, s);
    let bar = max(1.0 - smoothstep(16.0, 24.0 + s, abs(x)), 1.0 - smoothstep(16.0, 24.0 + s, abs(abs(y) - 160.0)));
    k *= 1.0 - 0.75 * bar * 24.0 / (24.0 + s * 0.6);
    let spread = 1.0 / (1.0 + r * r * 5.0);
    c = mix(c, vec3f(1.0, 0.965, 0.92) * 2.3 * mix(0.85, 1.12, smoothstep(-400.0, 400.0, y)), k * spread + k * (1.0 - spread) * 0.75);
  }
  return c;
}
// tilt a normal by a height field given in millimetres
fn bump(p: vec3f, n: vec3f, h: f32) -> vec3f {
  let dx = dpdx(p); let dy = dpdy(p);
  let a = cross(dy, n); let b = cross(n, dx); let det = dot(dx, a);
  return normalize(abs(det) * n - sign(det) * (dpdx(h) * a + dpdy(h) * b) + n * 1e-9);
}
fn gauss(x: f32, w: f32) -> f32 { return exp(-(x / w) * (x / w)); }
fn fres(f0: vec3f, vh: f32, r: f32) -> vec3f { return f0 + (max(vec3f(1.0 - r), f0) - f0) * pow(1.0 - sat(vh), 5.0); }
fn tone(x: vec3f) -> vec3f {
  let a = 0.58;
  let hi = a + (1.0 - a) * (1.0 - exp(-(x - a) / (1.0 - a)));
  return select(hi, x, x < vec3f(a));
}
// measured skin: deep and warm in the shade, paler in full light; y = brightness of the light on it
fn skinHue(y: f32, gloved: f32) -> vec3f {
  let k = smoothstep(-0.02, 0.30, y);
  let c = mix(mix(vec3f(1.0, 0.43, 0.22), vec3f(1.0, 0.560, 0.395), gloved), mix(vec3f(1.0, 0.682, 0.502), vec3f(1.0, 0.712, 0.585), gloved), k);
  return c / dot(c, vec3f(0.2126, 0.7152, 0.0722));
}
// the window reaches further round the forearm and the heel of the hand than the bake says
fn wrapGain(y: f32, low: f32) -> f32 { return 1.0 + low * 0.55 * smoothstep(0.045, 0.14, y) * (1.0 - 0.95 * smoothstep(0.14, 0.40, y)); }
// the form of the fingers: the window models them from the upper right, thumb and thenar stand in the shade of the hand (compared with the photo)
// the shadow the fingers throw into the palm, deepest between thumb and little finger, and the light that comes back towards the wrist: the same for skin, net and embroidery
fn cupped(r: vec3f, w: f32) -> f32 {
  let a = vec2f((r.x - 7.0) / 15.0, (r.y - 3.0) / 13.0); let b = vec2f((r.x + 1.0) / 10.0, (r.y - 26.0) / 14.0);
  let front = smoothstep(34.0, 14.0, r.z + 0.5 * r.x - 6.0);
  let dark = (0.44 * exp(-dot(a, a)) + 0.26 * exp(-dot(b, b))) * mix(front, 1.0, smoothstep(24.0, 12.0, r.x) * smoothstep(42.0, 30.0, r.z) * smoothstep(-22.0, -8.0, r.y));
  let back = 0.34 * smoothstep(-18.0, -34.0, r.y) * smoothstep(-14.0, 6.0, r.x) * w + 0.20 * smoothstep(20.0, 28.0, r.x) * smoothstep(44.0, 34.0, r.x) * smoothstep(-26.0, -12.0, r.y) * smoothstep(24.0, 10.0, r.y) * smoothstep(20.0, 34.0, r.z);
  return (1.0 - min(dark, 0.62)) * (1.0 + back); }
fn form(n: vec3f, r: vec3f, a: f32, b: f32) -> f32 {
  let k = mix(a, b, smoothstep(-0.50, 0.88, dot(n, vec3f(0.56, 0.68, 0.47))));
  let u = vec3f(36.1, 60.2, -3.1); let q = r - vec3f(-18.2, 13.3, -3.9);
  let d = length(q - u * clamp(dot(q, u) / dot(u, u), 0.0, 1.0));
  return k * (1.0 - 0.16 * smoothstep(24.0, 8.0, d));
}
fn grain(px: vec2f, s: f32) -> f32 { return hash31(vec3f(px, s)) - hash31(vec3f(px.yx + 17.0, s + 3.0)); }
`);

export const decodePos = wgslFn(/* wgsl */`fn decodePos(w: vec4u, lo: vec3f, size: vec3f) -> vec3f {
  return lo + size * vec3f(f32(w.x & 0xffffu), f32(w.x >> 16u), f32(w.y & 0xffffu)) / 65535.0; }`);
export const decodeNrm = wgslFn(/* wgsl */`fn decodeNrm(w: vec4u) -> vec3f {
  var e = vec2f(f32(w.y >> 16u), f32(w.z & 0xffffu)) / 65535.0 * 2.0 - 1.0;
  var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0); n.y += select(t, -t, n.y >= 0.0);
  return normalize(n); }`);
export const decodeLight = wgslFn(/* wgsl */`fn decodeLight(w: vec4u, m: f32) -> vec3f {
  let e = vec3f(f32(w.w & 2047u) / 2047.0, f32((w.w >> 11u) & 2047u) / 2047.0, f32(w.w >> 22u) / 1023.0);
  return e * e * m; }`);
export const fill = wgslFn(/* wgsl */`fn fill(l: vec3f, f: f32) -> vec3f {
  let y = dot(l, vec3f(0.2126, 0.7152, 0.0722));
  return l * (1.0 + f * 0.105 / (y + 0.05)); }`);
export const flag = wgslFn(/* wgsl */`fn flag(l: vec3f, n: vec3f, f: vec3f) -> vec3f {
  let w = length(f); let d = dot(normalize(n + 1e-6), f / max(w, 1e-4));
  return l * mix(1.0, mix(1.20, 0.27, smoothstep(-0.80, 0.90, d)), w); }`);
export const catmull = wgslFn(/* wgsl */`fn catmull(a: vec3f, b: vec3f, c: vec3f, d: vec3f, t: f32) -> vec3f {
  return b + 0.5 * t * (c - a + t * (2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a))); }`);

export const laceShift = wgslFn(/* wgsl */`fn laceShift(n: vec3f, t: vec3f, gap: f32) -> vec2f {
  let l = normalize(WIN_C); let nn = normalize(n);
  let tt = normalize(t - nn * dot(t, nn)); let b = cross(nn, tt);
  return vec2f(dot(l, tt), dot(l, b)) / max(dot(l, nn), 0.45) * gap; }`, [common]);

// what the ring keeps from the window: pearl as an ellipsoid, shank and arms as rounded bars; the shadow is crisp at the touch and softens with distance
export const ringShadow = wgslFn(/* wgsl */`fn ringShadow(p: vec3f, l: vec3f) -> f32 {
  let c = vec3f(0.0, 0.0, 12.35);
  let far_ = length(p - c - vec3f(0.0, 0.0, -5.0)); if (far_ > 29.0) { return 0.0; }
  var s = 0.0;
  let r = vec3f(7.3, 9.3, 6.2);
  let q = (p - c) / r; let d = l / r; let t = -dot(q, d) / dot(d, d);
  let m = length(q + d * max(t, 0.0));
  let wp = 0.10 + 0.020 * max(t, 0.0);
  s = smoothstep(1.0 + wp, 1.0 - wp * 1.6, m) * smoothstep(-1.0, 2.0, t);
  var g = 0.0; var k = 0.0;
  for (var i = 0; i < 10; i++) {
    let sx = select(-1.0, 1.0, i % 2 == 0);
    var a: vec3f; var b: vec3f; var ra: f32;
    if (i < 2) { a = vec3f(7.5 * sx, 0.0, 2.2); b = vec3f(5.9 * sx, 3.9, 9.6); ra = 1.15; }
    else if (i < 4) { a = vec3f(7.5 * sx, 0.0, 2.2); b = vec3f(5.9 * sx, -3.9, 9.6); ra = 1.15; }
    else if (i < 6) { a = vec3f(7.5 * sx, 0.0, 2.2); b = vec3f(6.7 * sx, 0.0, -5.2); ra = 1.25; }
    else if (i < 8) { a = vec3f(6.7 * sx, 0.0, -5.2); b = vec3f(0.0, 0.0, -11.0); ra = 1.05; }
    else { a = vec3f(6.4 * sx, 5.5, 10.6); b = vec3f(6.4 * sx, -5.5, 10.6); ra = 0.8; }
    // closest approach of the ray of light to the bar
    let ba = b - a; let ap = p - a; let bb = dot(ba, ba); let bl = dot(ba, l); let ab = dot(ap, ba); let al = dot(ap, l);
    let h = clamp((ab - bl * al) / max(bb - bl * bl, 0.01), 0.0, 1.0);
    let tt = max(dot(a + ba * h - p, l), 0.0);
    let dd = length(p + l * tt - a - ba * h);
    let w = 0.25 + 0.16 * tt;
    g = max(g, smoothstep(ra + w, ra - w * 0.9, dd) * smoothstep(0.0, 0.8, tt) * ra / (ra + 0.35 * w));
    k = max(k, smoothstep(ra + 2.1, ra - 0.1, length(p - a - ba * clamp(ab / bb, 0.0, 1.0))));       // and the dark line where metal touches cloth
  }
  return (1.0 - (1.0 - 0.74 * s) * (1.0 - 0.66 * g) * (1.0 - 0.72 * k * k)) * smoothstep(29.0, 21.0, far_); }`);

export const skinShade = wgslFn(/* wgsl */`fn skinShade(p: vec3f, cam: vec3f, nv: vec3f, tv: vec3f, lightIn: vec3f, rest: vec3f, info: vec4f, nail: vec2f, micro: vec4f, lace: f32, gloved: f32, exposure: f32, px: vec2f, turn: f32, palm3: vec3f, ten: vec4f, flex: vec4f) -> vec4f {
  let n0 = normalize(nv);
  let v = normalize(cam - p);
  // blood under the skin evens the hue out: shade turns deeper, not orange
  let low = smoothstep(12.0, -48.0, rest.y);
  let y0 = lum(lightIn) * wrapGain(lum(lightIn), low);
  let light = y0 * mix(lightIn / max(lum(lightIn), 1e-4), skinHue(y0, gloved), 0.85);
  let t = normalize(tv - n0 * dot(tv, n0)); let b = cross(n0, t);
  let m = micro.xy * 2.0 - 1.0;
  // creases of the joints: a few folds across the palm side, a patch of fine wrinkles over each knuckle
  let tt = info.y; let palm = smoothstep(1.0, -3.5, info.z); let back = smoothstep(0.5, 4.5, info.z);
  let wob = (vnoise(rest * 0.45) - 0.5) * 0.045 + (vnoise(rest * 1.7) - 0.5) * 0.014;
  let q = tt + wob + 0.0016 * info.w * info.w * 0.15;
  let fold = palm * (0.7 * gauss(q - 0.985, 0.022) + 0.5 * gauss(q - 1.035, 0.018) + 0.6 * gauss(q - 2.0, 0.024) + 0.3 * gauss(q - 2.045, 0.018) + 0.45 * gauss(q - 0.42, 0.022));
  let near_ = smoothstep(620.0, 260.0, length(cam - p));
  // over a joint the skin lies in an oval of loose folds; along the finger run fine cross lines
  let jn = select(tt - 1.0, tt - 2.0, tt > 1.5); let jl = select(26.0, 24.5, tt > 1.5);
  let sy = jn * jl; let sx = info.w; let on1 = smoothstep(0.35, 0.6, tt);
  let ov = length(vec2f(sx * 0.27, sy)) * sign(sy); let wv = (vnoise(rest * 0.42) - 0.5) * 1.3 + (vnoise(rest * 1.5 + 3.0) - 0.5) * 0.8;
  let sz = select(1.0, 0.72, tt > 1.5);
  let osc = 1.0 - abs(2.0 * fract(ov / (1.05 * sz) + wv * 0.6) - 1.0);
  let cut = smoothstep(0.50, 0.98, osc) * smoothstep(0.36, 0.64, vnoise(vec3f(sx * 0.36, sy * 0.95, 7.0 + floor(tt))) + 0.06);
  let win = exp(-pow(abs(ov) / (4.0 * sz), 2.4)) * smoothstep(0.15, 0.7, abs(ov)) * smoothstep(8.0, 4.5, abs(sx));
  let ruck = back * on1 * win * cut;
  let hatch = 1.0 - abs(2.0 * vnoise(vec3f(sx * 0.30 + 11.0, sy * 1.25 + info.z * 0.25, tt * 3.0)) - 1.0);
  let hatch2 = 1.0 - abs(2.0 * vnoise(vec3f(sx * 0.55, sy * 2.9 + sx * 0.3, 4.0 + tt)) - 1.0);
  let lines = on1 * smoothstep(-4.0, 1.0, info.z) * (0.55 * smoothstep(0.80, 1.0, hatch) + 0.45 * smoothstep(0.80, 1.0, hatch2)) * smoothstep(2.75, 2.45, tt);
  // lines of the palm: round the ball of the thumb and twice across
  let P = palm3; let flat_ = gloved * smoothstep(-1.0, -7.0, P.z) * smoothstep(0.45, 0.10, tt); let pw_ = (vnoise(rest * 0.16) - 0.5) * 3.0 + (vnoise(rest * 0.6) - 0.5) * 0.8;
  let k1 = P.x - pow((P.y - 14.0) / 46.0, 2.0) * 30.0 + pw_; let k2 = P.y - 60.0 + pow(sat((30.0 - P.x) / 56.0), 1.3) * 24.0 + pw_; let k3 = P.y - 58.0 - pow(sat((P.x + 40.0) / 52.0), 1.8) * 22.0 + pw_;
  let pl = flat_ * max(gauss(k1 * 0.8, 0.85) * smoothstep(-4.0, 10.0, P.y) * smoothstep(64.0, 54.0, P.y), max(gauss(k2 * 0.9, 0.75) * smoothstep(-28.0, -16.0, P.x), gauss(k3 * 0.9, 0.80) * smoothstep(14.0, 4.0, P.x)));
  let pwide = flat_ * max(gauss(k1 * 0.8, 3.4), max(gauss(k2 * 0.9, 2.8), gauss(k3 * 0.9, 2.8))) * 0.5;
  let crease = clamp(fold + ruck * 0.9 + 0.85 * pl, 0.0, 1.0);
  // nail: a curved plate in a soft fold of skin
  let e = abs(nail.x);
  let top = 1.0 - 0.26 * pow(min(e, 1.0), 2.3); let base = 0.21 * pow(min(e, 1.2), 2.3);
  let kx = smoothstep(1.03, 0.97, e); let ky = smoothstep(base - 0.015, base + 0.03, nail.y) * smoothstep(top + 0.03, top, nail.y);
  let k = kx * ky * 0.0;                                            // the plate itself is a mesh of its own
  let groove = max(gauss(e - 1.03, 0.055) * smoothstep(0.02, 0.18, nail.y) * smoothstep(0.80, 0.60, nail.y), gauss(nail.y - base + 0.012, 0.024) * smoothstep(1.1, 0.95, e));
  let roll = max(gauss(e - 1.17, 0.11) * smoothstep(0.0, 0.2, nail.y) * smoothstep(0.85, 0.6, nail.y), gauss(nail.y - base + 0.065, 0.045) * smoothstep(1.2, 0.9, e));      // the fold of skin round the plate
  let bk = gloved * smoothstep(1.0, 6.0, P.z) * smoothstep(0.25, -0.05, tt);
  let e1 = vec2f(13.5, 75.0); let e2 = vec2f(0.5, 82.0); let e3 = vec2f(-10.0, 76.0); let e4 = vec2f(-19.0, 64.5);
  let dl = vec4f((P.x - 11.0) * e1.y - (P.y - 8.0) * e1.x, (P.x - 3.5) * e2.y - (P.y - 5.0) * e2.x, (P.x + 5.0) * e3.y - (P.y - 5.0) * e3.x, (P.x + 12.5) * e4.y - (P.y - 7.0) * e4.x) / vec4f(length(e1), length(e2), length(e3), length(e4));
  let tr = exp(-dl * dl / 3.4) * ten; let tend = bk * (tr.x + tr.y + tr.z + tr.w) * smoothstep(4.0, 22.0, P.y) * smoothstep(86.0, 66.0, P.y);
  var n = bump(p, n0, -0.12 * crease - 0.22 * pwide - 0.035 * lines * near_ + 0.10 * roll - 0.16 * groove + 0.85 * tend);
  // the bare wrist & forearm: true anatomical frame in rest space (palmar faces -xa/+za, ulnar faces +za/+xa)
  let ax = vec3f(0.3980, 0.8978, 0.1884); let rq = rest - vec3f(-18.352, -50.757, 2.215);
  let xa = normalize(vec3f(1.0, 0.0, 0.0) - ax * ax.x);
  let za = normalize(cross(xa, ax));
  let lat = dot(rq, xa); let dep = dot(rq, za); let dn = -dot(rq, ax);
  let arm = 1.0 - gloved;
  let cc = vec2f(lat + 1.0, dep - 1.4);
  let rdir = normalize(cc + vec2f(1e-5, 0.0));
  let pDir = normalize(vec2f(-0.98, 0.20));       // palmar / inner wrist outward direction
  let uDir = vec2f(pDir.y, -pDir.x);              // ulnar (pinky) outward direction (+uPos = ulnar/front, -uPos = radial/back)
  let pOut = dot(rdir, pDir);
  let uOut = dot(rdir, uDir);
  let uPos = dot(cc, uDir);                       // mm across palmar/dorsal face
  let volar = smoothstep(-0.22, 0.48, pOut);
  let dorsal = smoothstep(0.05, 0.60, -pOut);
  let run = smoothstep(155.0, 28.0, dn) * arm;
  let tFade = smoothstep(138.0, 28.0, dn);
  // flexor tendons on the true inner wrist: FCU (ulnar-palmar), palmaris longus (center), FCR (radial-palmar)
  let tFCU = (0.38 + 1.3 * flex.z) * gauss(uPos - 11.2 + 0.022 * (dn - 35.0), 3.6);
  let tPL  = (0.40 + 1.4 * flex.x) * gauss(uPos - 1.5  + 0.014 * (dn - 35.0), 3.3);
  let tFCR = (0.34 + 1.3 * flex.y) * gauss(uPos + 7.2  - 0.012 * (dn - 35.0), 3.5);
  let tVal = -0.13 * (gauss(uPos - 6.2, 3.2) + 0.7 * gauss(uPos + 3.0, 3.0)) * smoothstep(112.0, 28.0, dn);
  let armTend = volar * tFade * (tFCU + tPL + tFCR);
  // broad C-infinity smooth ulnar bone contour along the pinky border + soft dorsal extensor plane
  let ulnaBone = 0.12 * exp(-pow((uOut - 0.96) / 0.50, 2.0)) * smoothstep(160.0, 22.0, dn);
  let extRidge = dorsal * smoothstep(155.0, 24.0, dn) * (0.24 * gauss(uPos - 7.5, 6.5) + 0.20 * gauss(uPos + 6.5, 7.0) - 0.12 * gauss(uPos, 5.5));
  // delicate subcutaneous veins anchored in true anatomical coordinates (uPos, dn)
  let aw1 = (vnoise(vec3f(dn * 0.036 + 2.1, uPos * 0.03, 1.3)) - 0.5) * 6.8 + (vnoise(vec3f(dn * 0.11 + 5.4, uPos * 0.06, 2.7)) - 0.5) * 2.0;
  let aw2 = (vnoise(vec3f(dn * 0.042 + 8.7, uPos * 0.03, 4.1)) - 0.5) * 6.2 + (vnoise(vec3f(dn * 0.12 + 1.9, uPos * 0.06, 6.3)) - 0.5) * 1.8;
  let vDepth = 0.55 + 0.45 * smoothstep(0.25, 0.78, vnoise(vec3f(dn * 0.032 + 3.0, uPos * 0.04, 9.2)));
  let vUlnP = gauss(uPos - 14.2 + 0.042 * (dn - 38.0) + aw1 * 0.55, 1.85) * smoothstep(18.0, 36.0, dn) * smoothstep(165.0, 82.0, dn);
  let vMed  = gauss(uPos - 3.2  - 0.022 * (dn - 55.0) + aw2 * 0.62, 1.85) * smoothstep(18.0, 36.0, dn) * smoothstep(165.0, 85.0, dn);
  let vRad  = gauss(uPos + 8.2  - 0.075 * max(dn - 34.0, 0.0) - aw1 * 0.52, 1.65) * smoothstep(22.0, 42.0, dn) * smoothstep(120.0, 72.0, dn);
  let vDors = gauss(uPos + 2.5  - 0.040 * (dn - 48.0) + aw1 * 0.65, 1.75) * smoothstep(22.0, 45.0, dn) * smoothstep(155.0, 82.0, dn);
  let armVein = arm * vDepth * (volar * max(vMed, max(0.88 * vUlnP, 0.72 * vRad)) + dorsal * 0.65 * vDors);
  n = bump(p, n, run * (0.38 * (armTend + tVal) + ulnaBone + 0.24 * extRidge) + armVein * 0.085);
  let nMacro = n;
  let mNorm = t * m.x + b * m.y;
  let nDiff = select(normalize(nMacro + mNorm * mix(0.10, 0.165, near_) * (1.0 - k)), normalize(nMacro + mNorm * mix(0.11, 0.24, near_) * (1.0 - k)), gloved > 0.5);
  n = normalize(nMacro + mNorm * mix(mix(0.17, 0.27, near_), mix(0.11, 0.24, near_), gloved) * (1.0 - k));
  // colour: slow mottling, cooler and pinker towards the tips
  let mott = (fbm(rest * 0.055) - 0.5) * 0.75; let mott2 = fbm(rest * 0.21 + 9.0) - 0.5;
  var alb = vec3f(1.0) + (vec3f(0.06, -0.16, -0.22) * mott + vec3f(0.05, -0.10, -0.13) * mott2) * mix(0.38, 1.55, gloved);
  alb *= mix(vec3f(1.0), vec3f(1.0, 0.72, 0.78), info.x * 1.0);
  // blood near the surface: joints, tips and the heel of the hand flush in soft uneven patches
  let jt = max(gauss(tt - 1.0, 0.16), max(0.8 * gauss(tt - 2.0, 0.13), 0.7 * gauss(tt, 0.16)));
  let flush = sat(jt * mix(0.9, 0.55, palm) + 0.55 * smoothstep(0.45, 0.80, fbm(rest * 0.11 + 21.0)));
  alb *= mix(vec3f(1.0), vec3f(1.01, 0.885, 0.875), flush * mix(0.12, 0.20, gloved));
  // two faint veins on the back of the hand and the wrist
  let vw = (vnoise(rest * 0.085 + 4.0) - 0.5) * 12.0 + (vnoise(rest * 0.30) - 0.5) * 2.2;
  let vein = bk * max(gauss(P.x + 13.0 - 0.10 * P.y + vw, 1.5) * smoothstep(8.0, 20.0, P.y), max(gauss(P.x - 9.5 + 0.12 * (P.y - 40.0) - vw, 1.4) * smoothstep(74.0, 60.0, P.y), 0.8 * gauss(P.y - 46.0 - 0.7 * P.x + vw, 1.3) * smoothstep(-16.0, -10.0, P.x) * smoothstep(12.0, 6.0, P.x)));
  alb *= 1.0 - vec3f(0.115, 0.040, 0.020) * vein;
  alb *= 1.0 + vec3f(0.03, 0.05, 0.045) * tend;
  alb *= 1.0 - vec3f(0.112, 0.038, 0.016) * armVein;
  alb *= 1.0 + vec3f(0.022, 0.028, 0.026) * arm * clamp(armTend, 0.0, 1.0);
  alb *= vec3f(1.0) + gloved * vec3f(0.03, 0.05, 0.035) * gauss(nail.y - base + 0.12, 0.07) * smoothstep(1.5, 0.7, e);
  alb *= mix(vec3f(1.03, 1.0, 0.97), vec3f(1.0), gloved) * mix(0.980 + 0.040 * micro.z, 0.965 + 0.07 * micro.z, gloved);
  alb *= 1.0 - vec3f(0.16, 0.26, 0.27) * crease - vec3f(0.26, 0.34, 0.33) * groove * gloved - vec3f(0.05, 0.085, 0.085) * lines * near_ - vec3f(0.03, 0.06, 0.06) * pwide;
  let close = gloved * smoothstep(620.0, 280.0, length(cam - p));
  let shade = (1.0 - lace * vec3f(0.32, 0.38, 0.41)) * mix(vec3f(1.0), vec3f(1.07, 1.10, 1.09), close);
  let l = normalize(WIN_C);
  let relief = clamp(1.0 + (dot(nDiff, l) - dot(n0, l)) / max(dot(n0, l) + 0.6, 0.6), 0.55, 1.45);
  var c = light * alb * mix(1.0, relief, 0.75) * mix(1.0, form(n0, rest, 0.56, 1.34), gloved);
  let vis = smoothstep(0.05, 0.40, lum(light));
  let r = reflect(-v, n);
  let nv_ = sat(dot(n, v));
  let r1 = mix(mix(0.40, 0.46, gloved), 0.20, k); let r2 = mix(mix(0.20, 0.30, gloved), 0.10, k);
  let f = min(fres(vec3f(mix(0.030, 0.045, k)), nv_, 0.55).x, 0.20) * mix(1.0, 1.5, k);
  c += (studio(p, r, r1) * 0.7 + studio(p, r, r2) * 0.3) * f * mix(0.35, 1.0, vis) * mix(0.72 + 0.56 * micro.z, 0.75 + 0.5 * micro.z, gloved) * (1.0 - lace * 0.7) * mix(1.26, 1.75, gloved);
  c *= shade;
  c *= mix(mix(vec3f(0.98, 0.97, 0.96), vec3f(0.735, 0.74, 0.755), smoothstep(0.05, 0.30, lum(light))), vec3f(0.95, 0.91, 0.885), gloved);
  let al = dot(rest - vec3f(-18.352, -50.757, 2.215), vec3f(0.3980, 0.8978, 0.1884));
  let hem = (1.0 - smoothstep(-34.0, -25.0, al)) * smoothstep(-52.0, -34.0, al + 3.0 * (vnoise(rest * 0.09) - 0.5)) * (1.0 - gloved);
  c *= 1.0 - hem * vec3f(0.20, 0.25, 0.27);
  let under = (1.0 - gloved) * smoothstep(-33.0, -28.0, al);           // folds of the ruffle throw soft stripes on the arm
  c *= 1.0 - under * vec3f(0.16, 0.18, 0.19) * smoothstep(0.42, 0.70, vnoise(vec3f(dot(rest, vec3f(0.917, -0.39, -0.08)) * 0.24, al * 0.03, rest.z * 0.20)));
  c *= mix(vec3f(1.0), mix(vec3f(2.10, 1.98, 1.90), vec3f(0.90, 0.88, 0.90), smoothstep(0.0, 0.17, lum(c))), (1.0 - gloved) * smoothstep(-40.0, -26.0, al));      // light comes through the lace and bounces between it and the arm
  c *= 1.0 + (1.0 - gloved) * ((micro.z - 0.5) * 0.032 + (vnoise(rest * 2.2) - 0.5) * 0.022 + (vnoise(rest * 4.2) - 0.5) * 0.026 + (fbm(rest * 0.05 + 5.0) - 0.5) * 0.075);
  if (gloved < 0.5) {
    let ua = dot(rest, vec3f(0.917, -0.39, -0.08)); let fine_ = vnoise(vec3f(ua * 0.9 + al * 0.25, al * 3.0, rest.z * 0.9)) * 0.6 + vnoise(vec3f(ua * 2.4 - al * 0.5, al * 11.0, rest.z * 2.0)) * 0.4 - 0.5;
    let blot = fbm(rest * 0.13 + 31.0) - 0.5;
    let dermal = (fbm(rest * 0.48 + 13.0) - 0.5) * 0.7 + (fbm(rest * 1.65 + 7.0) - 0.5) * 0.3;
    let pore = pow(smoothstep(0.70, 0.95, vnoise(rest * 2.8 + 11.0)), 1.6) * near_;
    let rimw = smoothstep(0.62, 0.12, sat(dot(n0, v)));
    c *= vec3f(1.0) + (1.0 - gloved) * (vec3f(0.034, 0.038, 0.042) * fine_ + vec3f(0.018, -0.032, -0.042) * blot + vec3f(0.028, -0.020, -0.028) * dermal - vec3f(0.055, 0.065, 0.070) * pore - rimw * vec3f(0.17, 0.25, 0.30));
    c *= mix(vec3f(1.0), vec3f(0.96, 0.915, 0.915), (1.0 - gloved) * smoothstep(0.25, 0.60, lum(c)));
  }
  // loose filaments between skin and net scatter the light: a milky veil, thicker where the fabric is seen edge-on
  let ndv = sat(dot(n0, v));
  let white = vec3f(1.0, 0.93, 0.905) * lum(light) * 1.55;
  c = mix(c, white, gloved * mix(0.35, 1.0, smoothstep(0.05, 0.35, lum(light))) * (0.07 * pow(1.0 - ndv, 2.6)));
  let wr = gloved * smoothstep(48.0, 4.0, al);
  c *= mix(vec3f(1.0), vec3f(1.10, 1.17, 1.15), wr);
  let yc = max(lum(c), 1e-4);
  let deep = pow(max(c / yc, vec3f(1e-3)), vec3f(mix(1.0, mix(1.52 - 0.16 * info.x - 0.20 * smoothstep(520.0, 280.0, length(cam - p)), 1.12, smoothstep(0.04, 0.24, yc)), gloved)));      // blood shows more in the shade
  c = yc * deep / max(lum(deep), 1e-3);
  c *= mix(mix(vec3f(0.90, 0.86, 0.78), vec3f(1.60, 1.56, 1.46), smoothstep(0.03, 0.15, yc)) * mix(vec3f(1.0), vec3f(0.60, 0.555, 0.53), smoothstep(0.22, 0.50, yc)), vec3f(0.955, 0.925, 0.905) * vec3f(mix(0.95, 0.80, smoothstep(0.05, 0.28, yc)) * mix(1.0, 0.72, smoothstep(0.26, 0.50, yc)) * (1.0 - 0.16 * info.x)), gloved);
  c *= mix(vec3f(1.0), mix(vec3f(0.99, 0.905, 0.77), vec3f(1.02, 0.985, 0.94), smoothstep(0.04, 0.26, yc)), gloved);
  c *= mix(vec3f(1.0), mix(vec3f(2.05, 2.15, 2.40), vec3f(1.12, 1.12, 1.12), smoothstep(0.03, 0.24, yc)), turn * gloved);
  c *= mix(vec3f(1.0), mix(vec3f(1.92, 2.10, 2.32), vec3f(0.95, 0.895, 0.905), smoothstep(0.03, 0.24, yc)), close);
  c *= mix(vec3f(1.0), vec3f(1.01, 0.925, 0.895), gloved * (1.0 - close) * smoothstep(0.06, 0.24, yc));      // measured: the lit skin of the photo is rosier
  c *= mix(vec3f(1.0), mix(vec3f(1.08, 0.94, 0.92), vec3f(0.80, 0.64, 0.60), smoothstep(-24.0, 8.0, rest.y + 9.0 * (fbm(rest * 0.05 + 3.0) - 0.5) * 2.0)), gloved * smoothstep(26.0, 8.0, rest.z) * smoothstep(-44.0, -24.0, rest.y) * smoothstep(30.0, 18.0, rest.x) * smoothstep(-0.05, 0.40, n0.z));
  c *= mix(1.0, cupped(rest, 1.0), gloved);
  // the loose fibre of the net lies over the skin like a white breath: lit parts turn lighter and paler (measured between the threads of the photo)
  let yo = lum(c) * exposure;
  c += vec3f(1.0, 0.95, 0.90) * lum(c) * gloved * mix(0.11, 0.20, close) * smoothstep(0.08, 0.20, yo) * smoothstep(0.80, 0.34, yo);
  return vec4f(tone(c * exposure), 1.0); }`, [common]);

export const nailShade = wgslFn(/* wgsl */`fn nailShade(p: vec3f, cam: vec3f, nv: vec3f, lightIn: vec3f, uv: vec2f, lace: f32, exposure: f32, turn: f32) -> vec4f {
  let v = normalize(cam - p); var n = normalize(nv); n *= sign(dot(n, v) + 1e-4);
  let y = lum(lightIn); let e = abs(uv.x); let s = uv.y;
  let base = 0.21 * pow(e, 2.3); let top = 1.0 - 0.26 * pow(e, 2.3);
  let warm = vec3f(1.06, 0.985, 0.93);
  let rim = top - s;                                             // distance to the free edge, share of the length
  let ridge = vnoise(vec3f(uv.x * 22.0, s * 0.8, 3.0)) - 0.5;
  let bed = vec3f(1.22, 0.80, 0.77); let free = vec3f(1.50, 1.33, 1.16);
  var c = bed * mix(0.80, 1.06, smoothstep(0.95, 0.25, e)) * (1.0 + 0.03 * ridge);
  c = mix(c, vec3f(1.30, 0.96, 0.92), 0.42 * smoothstep(0.030, -0.030, s - base - 0.135 * (1.0 - e * e)));                    // the moon
  c = mix(c, vec3f(1.36, 0.70, 0.66), 0.34 * gauss(s - (0.885 - 0.105 * e * e) + 0.028, 0.024));                                                   // blood line under the edge
  let smile = s - (0.885 - 0.105 * e * e) - 0.012 * ridge;
  c = mix(c, free, 0.92 * smoothstep(-0.014, 0.014, smile) * smoothstep(1.02, 0.72, e));
  let fr_ = smoothstep(-0.012, 0.012, smile);
  c *= y * 0.92 * mix(mix(vec3f(1.20, 0.90, 0.76), vec3f(1.46, 1.20, 1.14), fr_), vec3f(1.0), smoothstep(0.04, 0.42, y)) * mix(1.0, 0.80, smoothstep(0.28, 0.60, y));      // blood shows through the plate in the shade
  c *= 1.0 + 0.16 * gauss(uv.x + 0.30 - 0.12 * s, 0.13) * smoothstep(0.04, 0.35, s - base) * smoothstep(0.02, 0.30, rim) - 0.12 * smoothstep(0.35, 1.0, uv.x) - 0.12 * smoothstep(-0.45, -1.0, uv.x);      // the plate is a barrel
  c *= vec3f(1.0) - vec3f(0.34, 0.44, 0.44) * smoothstep(0.90, 0.99, e) * smoothstep(0.10, 0.2, rim) - vec3f(0.30, 0.40, 0.39) * smoothstep(0.050, 0.0, s - base) - 0.16 * smoothstep(0.030, 0.0, rim);
  let nr = normalize(n + 0.05 * ridge * normalize(cross(n, v)));
  let r = reflect(-v, nr);
  let f = fres(vec3f(0.045), sat(dot(nr, v)), 0.1).x;
  c += (studio(p, r, 0.13) * 0.62 + studio(p, r, 0.42) * 0.12) * warm * f * 1.55 * mix(0.75, 1.0, smoothstep(0.08, 0.50, y)) * (1.0 - lace * 0.4);
  c += vec3f(1.0, 0.97, 0.94) * (0.030 + 0.16 * y) * mix(0.25, 1.35, smoothstep(0.30, 0.72, s)) * mix(1.7, 1.0, smoothstep(0.05, 0.3, y)) * 1.35 * (gauss(uv.x + 0.36 - 0.14 * s, 0.07 + 0.05 * s) + 0.30 * gauss(uv.x - 0.45, 0.08)) * smoothstep(0.06, 0.34, s - base) * smoothstep(0.06, 0.34, rim) * (0.80 + 0.30 * vnoise(vec3f(uv.x * 5.0, s * 4.0, 8.0)));
  c *= 1.0 - lace * vec3f(0.12, 0.15, 0.16);
  c *= mix(vec3f(1.0), mix(vec3f(2.25, 1.98, 1.90), vec3f(1.26, 1.20, 1.16), smoothstep(0.05, 0.34, lum(c))), turn);
  c *= mix(vec3f(1.0), vec3f(0.95, 0.88, 0.87), smoothstep(620.0, 280.0, length(cam - p)) * smoothstep(0.10, 0.40, y));
  let a = smoothstep(-0.01, 0.055, s - base) * smoothstep(1.0, 0.91, e + 0.5 * smoothstep(0.35, 0.0, rim) * 0.0);
  return vec4f(tone(c * exposure), max(a, smoothstep(0.20, 0.13, rim) * smoothstep(0.72, 0.84, s))); }`, [common]);

export const laceShade = wgslFn(/* wgsl */`fn laceShade(p: vec3f, cam: vec3f, nv: vec3f, tv: vec3f, lightIn: vec3f, tex: vec4f, blur: vec4f, exposure: f32, front: f32, sheer: f32, lift: f32, haze: f32, rest: vec4f, amp: f32, gap: f32, far: f32, uvm: vec2f, near: f32, px: vec2f, up: f32, rp: vec3f, turn: f32) -> vec4f {
  let n0 = normalize(nv) * front;
  let v = normalize(cam - p);
  // folds: soft crowns with narrow valleys, their height follows the bend of the joint underneath
  let w1 = vnoise(rest.xyz * 0.16) - 0.5; let w2 = vnoise(rest.xyz * 0.42 + 5.0) - 0.5;
  let ph = rest.w + w1 * 0.9 + w2 * 0.35;
  let cr = pow(0.5 + 0.5 * cos(6.2831 * ph), 1.7);
  let a = (1.0 - smoothstep(0.10, 0.26, fwidth(ph))) * amp * 1.3 * smoothstep(0.12, 0.62, vnoise(rest.xyz * 0.13 + 3.0) + 0.25);
  let ten = 1.0 - abs(2.0 * vnoise(rest.xyz * vec3f(0.055, 0.10, 0.075) + 8.0) - 1.0);
  let tl = smoothstep(0.82, 1.0, ten) * 0.32;                     // long faint pulls where the net is under tension
  let h = 0.62 * a * cr + 0.30 * tl;
  let n = bump(p, n0, h);
  let dense = sat(a * cr * 0.95 + tl * 0.45);
  let t = normalize(tv - n * dot(tv, n)); let b = cross(n, t) * front;
  let m = tex.xy * 2.0 - 1.0;
  let n1 = normalize(n + (t * m.x + b * m.y) * mix(0.34, 0.44, near) * (1.0 - 0.55 * smoothstep(0.55, 0.85, blur.z)) * mix(1.0, 0.62, near * smoothstep(0.62, 0.80, tex.w)));
  let ndv = sat(abs(dot(n0, v)));
  // seen edge-on, several rows of thread line up and close the holes: the bright fuzzy rim of a sheer glove
  let here = smoothstep(0.03, 0.14, blur.z);                         // no fabric beyond the hem
  let path = min(1.0 / max(ndv, 0.13), 7.5) - 1.0;
  var shut = (1.0 - pow(1.0 - sat(blur.z * 0.60 + haze), path * mix(0.8, mix(1.45, 2.1, near), step(0.6, sheer)) * sheer)) * mix(mix(0.42, 0.80, near), 1.0, smoothstep(0.05, 0.4, lum(lightIn))) * mix(0.55, 1.05, vnoise(rest.xyz * 1.6));
  shut *= mix(1.0, 0.25 + 0.75 * smoothstep(0.26, 0.10, ndv), step(0.6, sheer));                     // threads stay separate until the cloth is seen almost along itself
  // yarn is uneven at the scale of its filaments
  let fib = vnoise(vec3f(uvm * 5.5, 1.0)) * 0.42 + vnoise(vec3f(uvm * 12.0, 4.0)) * 0.34 + vnoise(vec3f(uvm * 25.0, 9.0)) * 0.24;
  let yarn = mix(tex.z, smoothstep(0.02, 0.98, tex.z + (fib - 0.5) * mix(1.0, 0.85, smoothstep(0.40, 0.70, blur.z)) * 4.0 * tex.z * (1.0 - tex.z)) , near) * mix(1.0, 0.80 + 0.36 * fib, near);
  let netw = (1.0 - smoothstep(0.33, 0.43, tex.w)) * step(0.6, sheer);
  let uneven = mix(0.66, 1.12, smoothstep(0.25, 0.75, vnoise(rest.xyz * 0.42 + 2.0) * 0.6 + vnoise(rest.xyz * 1.5 + 6.0) * 0.4));
  let thin = smoothstep(0.16, 0.92, tex.z) * 0.82 * mix(0.72, 1.12, fib) * uneven;
  let slim = pow(sat(tex.z), 0.80);
  let glove = step(0.6, sheer); let isRuf = step(0.01, sheer) * step(sheer, 0.6);
  let cloth = smoothstep(0.31, 0.40, tex.w) * smoothstep(0.80, 0.63, tex.w);                          // rows of the petals, not the cords round them
  let cloud = 0.82 + 0.30 * smoothstep(0.25, 0.75, vnoise(vec3f(uvm * 0.55, 6.0)) * 0.6 + vnoise(vec3f(uvm * 1.6, 2.0)) * 0.4);
  let crisp = mix(yarn, smoothstep(0.14, 0.94, tex.z), glove);         // from afar the fluff between the threads must not close the pattern
  // from afar the rows are finer than a pixel; they all run in the machine direction of the cloth, so their beat is put back here
  let row_ = sin(6.2831 * ((uvm.y * 0.995 - uvm.x * 0.0998) / 0.47 + 0.55 * vnoise(vec3f(uvm * 0.32, 41.0)) + 0.16 * vnoise(vec3f(uvm * 1.9, 43.0))));
  let beat_ = mix(1.0, mix(0.50, 1.26, smoothstep(-0.55, 0.65, row_)), glove * (1.0 - near) * smoothstep(0.35, 0.55, blur.z));
  let away = mix(yarn, mix(mix(yarn * 0.94, slim, glove), mix(crisp, sat(blur.z * 0.30 + (tex.z - blur.z) * 3.2), cloth * glove * (1.0 - near)) * mix(1.0, mix(0.42, mix(0.84 * beat_, 0.94, near), glove) * mix(cloud, 1.0, glove * (1.0 - near)), cloth), smoothstep(0.31, 0.40, tex.w)), max(glove, isRuf));
  let edge_ = (1.0 - near) * smoothstep(0.31, 0.42, tex.w) * step(0.01, sheer) * (clamp((tex.z - blur.z) * 1.2, -0.22, 0.42) * (1.0 - cloth) - 0.04 * cloth);
  let gauze_ = glove * near * cloth;
  let line = mix(min(sat(mix(away, 1.0 - pow(1.0 - sat(tex.z), 1.62), gauze_) + edge_) * mix(1.0, 1.22, isRuf), 1.0), thin, netw * near);
  var cov = 1.0 - (1.0 - sat(line * mix(1.0, mix(uneven, 1.0, 0.35), netw * (1.0 - near)))) * (1.0 - shut * here) * (1.0 - haze * here);
  cov = 1.0 - (1.0 - cov) * (1.0 - dense * 0.52 * sheer * here);
  let gr_ = vnoise(vec3f(uvm * 1.1, 20.0)) * 0.30 + vnoise(vec3f(uvm * 3.6, 21.0)) * 0.34 + vnoise(vec3f(uvm * 6.6, 23.0)) * 0.36;            // crumpled net: grains of a third of a millimetre
  let rope = glove * smoothstep(0.84, 0.925, tex.w + 0.16 * (gr_ - 0.5)); let grain_ = smoothstep(0.26, 0.68, gr_);      // the seam: a woolly roll of many threads, white where cloth is sheer
  cov = mix(cov, mix(0.34, 0.95, grain_) * mix(0.72, 1.0, smoothstep(0.25, 0.70, tex.z)), rope * (1.0 - near));
  let gn_ = smoothstep(0.30, 0.56, vnoise(vec3f(uvm * 1.7, 31.0)) * 0.5 + vnoise(vec3f(uvm * 3.4, 33.0)) * 0.5);
  cov *= 1.0 - rope * near * mix(0.86, 0.30, gn_) * (1.0 - smoothstep(0.45, 0.98, tex.z) * mix(0.50, 0.95, gn_));
  let fuzz = 0.55 * vnoise(vec3f(uvm * 3.1, 7.0)) + 0.45 * vnoise(vec3f(uvm * 8.0, 2.0));
  // where the net stands off the skin its edge has no skin behind it: there the eye looks through both walls of the bag and along the threads
  let edge = sqrt(max(1.0 - pow(8.0 / (8.0 + clamp(gap, 0.0, 1.9) * 1.15), 2.0), 0.0));
  let hi = mix(mix(0.40, 0.46, near), 0.30, sat(-gap)); let lo = mix(mix(0.14, 0.16, near), 0.10, sat(-gap));
  let bag = smoothstep(edge + 0.16, edge * 0.85, ndv) * smoothstep(0.25, 0.8, gap);
  let roll = smoothstep(hi, lo, ndv + mix(0.22, 0.06, sat(-gap)) * (vnoise(rest.xyz * 0.9) - 0.5) + mix(0.16, 0.05, sat(-gap)) * (vnoise(rest.xyz * 3.1) - 0.5)) * step(0.6, sheer) * here * mix(0.30, 1.0, smoothstep(0.30, 0.62, vnoise(rest.xyz * 0.30 + 11.0) * 0.6 + vnoise(rest.xyz * 0.9 + 3.0) * 0.4));
  let pile = 1.0 - (1.0 - 0.92 * sat(far * 1.25)) * (1.0 - roll * mix(0.04, 0.72, smoothstep(0.36, 0.70, fuzz)));      // the far wall shows as a second net
  cov = 1.0 - (1.0 - cov) * (1.0 - max(pile * max(smoothstep(0.0, 0.75, roll), bag), max(bag, 0.55 * smoothstep(0.35, 0.95, roll)) * mix(mix(0.34, 0.12, near), mix(0.90, 0.78, near), smoothstep(0.34, 0.70, fuzz))));
  cov *= mix(1.0, mix(0.90, 1.0, smoothstep(0.24, 0.52, blur.z)), sheer * smoothstep(0.10, 0.55, lum(lightIn)));
  let ruf = step(0.01, sheer) * step(sheer, 0.6);
  cov *= 1.0 - 0.78 * glove * (1.0 - rope) * smoothstep(0.30, 0.90, gap) * smoothstep(0.62, 0.30, ndv) * smoothstep(0.33, 0.42, tex.w);
  cov *= mix(1.0, mix(1.0, 0.96, far), ruf);
  let l = normalize(WIN_C);
  let k = clamp(1.0 + (dot(n1, l) - dot(n0, l)) / max(dot(n0, l) + 0.80, 0.80), 0.62, 1.40);
  let occ = mix(mix(0.50, mix(0.84, 0.84, near), step(0.01, sheer)), 1.05, smoothstep(0.22, 0.75, tex.w * mix(1.0, 1.36, cloth * glove))) * (1.0 - 0.26 * a * (1.0 - cr));
  let low = mix(1.0, smoothstep(12.0, -48.0, rest.y), sheer);
  let lw = mix(lightIn, lum(lightIn) * vec3f(1.045, 0.99, 0.945), 0.72);
  let light = lw * wrapGain(lum(lightIn), low * mix(0.45, 1.0, sheer));
  let shape = mix(1.0, form(n0 * front, rest.xyz, 0.74, 1.12), step(0.6, sheer));
  let y = lum(light);
  let inner = mix(1.0, mix(0.90, 1.0, step(0.0, front)), (1.0 - sheer) * step(0.01, sheer));
  // white yarn: part of what reaches it comes through from the other side, so it never turns grey
  var c = (light * mix(vec3f(1.0), mix(vec3f(1.12, 0.965, 0.90), vec3f(1.0, 0.975, 0.962), smoothstep(0.05, 0.5, y)), sheer) * k * mix(1.08, 0.88, near) + mix(vec3f(1.0, 0.965, 0.945), vec3f(1.0, 0.885, 0.835), sheer) * lift * mix(1.0, mix(2.30, 0.80, smoothstep(0.02, 0.16, y)), sheer)) * vec3f(0.92, 0.905, 0.895) * mix(1.0, 0.80, sheer * smoothstep(0.02, 0.10, y)) * occ * inner;
  c *= 1.0 + sheer * 0.25 * smoothstep(0.42, 0.85, blur.z) * smoothstep(0.55, 0.10, y);
  c += vec3f(1.0, 0.965, 0.94) * (0.006 + 0.02 * y) * pow(1.0 - ndv, 3.0) * here * mix(0.15, 1.1, vnoise(rest.xyz * 1.3));             // backlit fuzz along the contour
  let side = dot(normalize(n + (t * m.x + b * m.y) * 1.6), l) - dot(n, l);                                   // round threads: one flank catches the window, the other falls off
  c *= mix(1.0, clamp(1.0 + mix(0.62, mix(0.42, 0.24, smoothstep(0.62, 0.80, tex.w)), smoothstep(0.31, 0.40, tex.w)) * side * (1.0 - 0.20 * smoothstep(0.55, 0.85, blur.z)), 0.66, 1.30) * mix(mix(mix(0.70, 0.74, smoothstep(0.40, 0.70, blur.z)), mix(1.30, 1.24, smoothstep(0.40, 0.70, blur.z)), fib), 0.94 + 0.12 * fib, gauze_) * (1.0 - mix(0.36, 0.10, gauze_) * smoothstep(0.12, 0.44, up - tex.w - 0.12 * cloth)), near * step(0.01, sheer));
  c *= mix(vec3f(1.0), vec3f(1.10, 1.135, 1.18), step(0.6, sheer));
  c *= vec3f(1.0) + glove * (1.0 - near) * mix(vec3f(0.02, 0.045, 0.07), vec3f(0.0, 0.03, 0.06), smoothstep(0.58, 0.80, tex.w)) * smoothstep(0.31, 0.40, tex.w);
  c *= vec3f(1.0) + glove * near * smoothstep(0.31, 0.40, tex.w) * mix(vec3f(0.17, 0.205, 0.24), vec3f(0.06, 0.08, 0.11), smoothstep(0.58, 0.80, tex.w));
  c *= vec3f(1.0) + glove * turn * mix(vec3f(0.80, 0.84, 0.90), vec3f(0.10, 0.12, 0.14), smoothstep(0.06, 0.55, y));
  c *= vec3f(1.0) + glove * near * turn * smoothstep(0.55, 0.06, y) * vec3f(0.42, 0.34, 0.30);
  c *= 1.0 + glove * near * (0.26 * smoothstep(0.40, 0.06, y) + 0.26 * smoothstep(0.31, 0.40, tex.w) * smoothstep(0.75, 0.30, y) * smoothstep(0.10, 0.25, y));
  c *= 1.0 + step(0.6, sheer) * smoothstep(0.34, 0.06, y) * vec3f(0.20, 0.23, 0.26);
  c *= 1.0 - (1.0 - rope) * glove * near * 0.20 * smoothstep(0.62, 0.92, blur.z) * smoothstep(0.15, 0.5, y);
  c *= 1.0 + netw * near * (0.34 * smoothstep(0.50, 0.16, y) + 0.22 * smoothstep(0.20, 0.55, y));                          // even in the shade a thread is lighter than the skin behind it
  c = mix(c, c * vec3f(1.10, 0.97, 0.90), sat(shut * 1.3) * (1.0 - roll) * step(0.6, sheer));            // a veil of many threads carries the colour of the skin under it
  c *= mix(vec3f(1.0), mix(vec3f(1.0), vec3f(1.02, 1.0, 0.98), far) * mix(0.70, 1.0, smoothstep(0.10, 0.42, y)), ruf);
  c *= mix(1.0, mix(0.86, 0.86, glove * smoothstep(0.31, 0.42, tex.w)), smoothstep(0.22, 0.60, y) * near * mix(0.75, 1.0, smoothstep(0.55, 0.70, tex.w)));
  c *= 1.0 + (0.16 - 0.10 * smoothstep(0.60, 0.80, tex.w)) * step(0.6, sheer) * smoothstep(0.50, 0.12, y);
  c += vec3f(1.0, 0.93, 0.88) * (0.02 + 0.035 * y) * pow(1.0 - ndv, 3.4) * smoothstep(0.30, 0.62, fuzz) * 1.3 * here * step(0.6, sheer);      // light creeps round the edge inside the net
  c *= 1.0 + mix(0.12, 0.20, near) * max(bag, roll) * step(0.6, sheer) * mix(0.6, 1.3, fuzz);
  c *= vec3f(1.0) + rope * mix(vec3f(0.03, 0.025, 0.01) - 0.20 * (1.0 - grain_), vec3f(0.20, 0.20, 0.20) * (0.50 + 0.70 * gn_), near);
  let hollow = glove * smoothstep(26.0, 8.0, rest.z) * smoothstep(-34.0, 6.0, rest.y) * smoothstep(30.0, 18.0, rest.x) * smoothstep(-0.05, 0.40, n0.z);                       // the palm lies in the shadow of the fingers (measured on the photo)
  c *= mix(vec3f(1.0), mix(vec3f(0.62, 0.45, 0.36), vec3f(0.80, 0.72, 0.675), smoothstep(0.33, 0.62, tex.w)), hollow);
  c *= mix(1.0, cupped(rest.xyz, 1.0), glove);
  let r = reflect(-v, n1);
  c += studio(p, r, 0.55) * 0.045 * smoothstep(0.05, 0.6, y);
  c *= mix(mix(vec3f(1.115, 1.055, 1.01), vec3f(0.95, 0.92, 0.895), step(0.01, sheer)) * (1.0 + 0.45 * smoothstep(0.40, 0.06, y) * step(0.01, sheer)), mix(vec3f(0.90, 0.85, 0.81), vec3f(1.02, 0.99, 0.975), smoothstep(0.05, 0.38, y)), step(0.6, sheer));
  c *= 1.0 - 0.62 * smoothstep(5.6, 1.3, abs(rp.y)) * smoothstep(1.45, 1.1, length(vec2f(rp.x / 7.25, (rp.z + 1.2) / 9.75))) * smoothstep(9.0, 5.0, rp.z) * step(0.6, sheer);
  c *= mix(vec3f(1.0), mix(vec3f(0.97, 0.90, 0.84), vec3f(1.0, 0.998, 1.0), smoothstep(0.05, 0.36, y)), step(0.6, sheer) * mix(1.0, 0.45, near));
  c *= mix(vec3f(1.0), mix(vec3f(0.86, 0.785, 0.735), vec3f(1.0), smoothstep(0.03, 0.20, y)), glove * (1.0 - near));
  let cav = mix((tex.w - blur.w) * 1.15 + 0.10 * cloth * near, 0.10, gauze_);                                         // hollows between the threads stay darker than their crowns
  c *= mix(clamp(1.0 + 0.9 * cav * near, 0.75, 1.2), clamp(1.0 + 1.0 * cav, 0.74, 1.12), step(sheer, 0.01));
  c *= shape * mix(1.0, mix(0.80, 0.93, smoothstep(0.08, 0.45, y)), step(sheer, 0.01));
  // where the net would lie over the metal of the ring it has gone under it
  let re = length(vec2f(rp.x / 7.25, (rp.z + 1.2) / 9.75));
  let hid = step(abs(rp.y), 1.75) * step(0.985, re) * step(re, 1.30) * step(rp.z, 6.0) * step(0.6, sheer);
  return vec4f(tone(c * exposure), sat(cov) * (1.0 - hid)); }`, [common]);

// a single loose fibre: a bent hair on the surface of the glove, turned to the camera, never thinner than about half a pixel
export const fibre = wgslFn(/* wgsl */`fn fibre(p: vec3f, nv: vec3f, cam: vec3f, f: vec4f, r: vec3f, b: vec3f, pix: f32) -> vec4f {
  let n = normalize(nv);
  let t = normalize(cross(n, r + vec3f(0.001, 0.002, 0.003)));
  let d = normalize(n * f.w + t * (1.0 - f.w));
  let c = b * 1.5 - n * 0.25;
  let q = p + n * 0.03 + (d * f.x + c * f.x * f.x) * f.z;
  let g = normalize(d + 2.0 * c * f.x);
  let v = cam - q;
  let need = length(v) * pix;
  let w = max(0.013 * (1.0 - 0.6 * f.x), need);
  let side = normalize(cross(g, normalize(v)) + vec3f(1e-5, 0.0, 0.0));
  return vec4f(q + side * w * f.y, 0.016 / w); }`, [common]);
export const fibreShade = wgslFn(/* wgsl */`fn fibreShade(p: vec3f, cam: vec3f, nv: vec3f, light: vec3f, s: f32, cover: f32, exposure: f32) -> vec4f {
  let v = normalize(cam - p);
  let rim = 1.0 - sat(abs(dot(normalize(nv), v)));
  let y = lum(light);
  let c = mix(light, vec3f(y) * vec3f(1.04, 0.99, 0.95), 0.7) * 1.05 + vec3f(1.0, 0.95, 0.91) * 0.10;
  return vec4f(tone(c * exposure), sat(cover) * mix(0.16, 0.95, smoothstep(0.35, 0.95, rim)) * (1.0 - 0.45 * s)); }`, [common]);

// fine feminine vellus (peach-fuzz) micro-hair on the bare forearm: lies low along natural growth flow, arches cleanly above skin
export const vellus = wgslFn(/* wgsl */`fn vellus(p: vec3f, nv: vec3f, cam: vec3f, f: vec4f, flow: vec3f, curl: vec3f, pix: f32) -> vec4f {
  let n = normalize(nv);
  let t0 = flow - n * dot(flow, n);
  let t = normalize(t0 + vec3f(1e-5, 2e-5, 3e-5));
  let d = normalize(n * f.w + t * (1.0 - f.w));
  let ct = curl - n * dot(curl, n);
  let c = ct * 0.42 - n * (f.w * 0.42);
  let s = f.x;
  let q = p + n * 0.02 + (d * s + c * s * s) * f.z;
  let g = normalize(d + 2.0 * c * s);
  let v = cam - q;
  let need = length(v) * pix;
  let baseW = 0.013 * (1.0 - 0.74 * s);
  let w = max(baseW, need);
  let side = normalize(cross(g, normalize(v)) + vec3f(1e-5, 0.0, 0.0));
  return vec4f(q + side * w * f.y, (baseW * 1.35) / w); }`, [common]);
export const vellusShade = wgslFn(/* wgsl */`fn vellusShade(p: vec3f, cam: vec3f, nv: vec3f, light: vec3f, s: f32, cover: f32, toneVar: f32, exposure: f32) -> vec4f {
  let n = normalize(nv);
  let v = normalize(cam - p);
  let l = normalize(WIN_C);
  let rim = 1.0 - sat(abs(dot(n, v)));
  let backlit = smoothstep(-0.20, 0.85, dot(-v, l));
  let litSide = smoothstep(-0.45, 0.55, dot(n, l));
  let y = lum(light);
  // delicate warm blonde/peach-fuzz translucent keratin: whisper-soft face-on, luminous golden veil in rim & window light
  let bodyTint = mix(vec3f(0.96, 0.84, 0.72), vec3f(1.16, 1.05, 0.92), toneVar);
  let baseCol = mix(light * bodyTint, vec3f(y) * bodyTint, 0.45) * 0.98;
  let glow = vec3f(1.24, 1.13, 0.99) * (0.16 + 0.64 * y) * (0.40 + 0.60 * backlit) * (0.35 + 0.65 * litSide) * smoothstep(0.22, 0.90, rim);
  let c = baseCol + glow;
  let near_ = smoothstep(500.0, 185.0, length(cam - p));
  let taper = smoothstep(0.0, 0.14, s) * (1.0 - 0.80 * smoothstep(0.32, 1.0, s));
  let alpha = sat(cover) * mix(mix(0.12, 0.36, near_), 0.70, smoothstep(0.28, 0.90, rim)) * taper;
  return vec4f(tone(c * exposure), alpha); }`, [common]);

export const metal = wgsl(/* wgsl */`
fn metalEnv(p: vec3f, d: vec3f, r: f32) -> vec3f {
  var c = studio(p, d, r);
  c *= 0.10 + 1.45 * lum(c);                                     // polished gold is mostly dark room and a few hard lights
  c += vec3f(1.0, 0.95, 0.86) * 1.5 * smoothstep(0.10 + r, 0.02, abs(dot(d, normalize(vec3f(-0.62, 0.42, 0.66))) - 0.90)) * smoothstep(-0.5, 0.2, d.y);
  c += vec3f(1.0, 0.90, 0.76) * 0.55 * smoothstep(0.16 + r, 0.05, abs(d.y - 0.42 - 0.2 * d.x)) * smoothstep(0.3, -0.3, d.x);
  c += vec3f(1.0, 0.72, 0.55) * 0.16 * smoothstep(-0.15, -0.55, d.y);
  return c;
}`, [common]);

export const goldShade = wgslFn(/* wgsl */`fn goldShade(p: vec3f, cam: vec3f, nv: vec3f, light: vec3f, up: vec3f, lp: vec3f, exposure: f32) -> vec4f {
  var n = normalize(nv);
  n = normalize(n + (vec3f(vnoise(lp * 0.8), vnoise(lp * 0.8 + 5.0), vnoise(lp * 0.8 + 11.0)) - 0.5) * 0.020);
  let v = normalize(cam - p);
  let r = reflect(-v, n);
  let ao = smoothstep(0.02, 0.45, lum(light));
  let f = mix(fres(vec3f(1.0, 0.595, 0.245), dot(n, v), 0.05), vec3f(1.0, 0.595, 0.245), 0.80);
  var e = metalEnv(p, r, 0.03) * 0.55 + metalEnv(p, r, 0.22) * 0.45;
  let br = vnoise(r * 2.7 + 2.0) * 0.85 + vnoise(r * 5.0 + 7.0) * 0.15;
  e *= mix(0.42, 1.60, smoothstep(0.37, 0.62, br));
  e = e * e / (e + 0.24) * 1.60 + e * 0.30;                        // hard polish: deep amber between the lights
  let down = smoothstep(-0.10, -0.60, dot(r, up)) * smoothstep(17.0, 9.0, length(lp));     // near the finger the metal mirrors white lace and skin
  e = mix(e, light * vec3f(0.80, 0.66, 0.56), down * 0.22);
  let side = smoothstep(9.0, 4.0, lp.z);
  e *= mix(0.42, 1.0, ao) * mix(1.0, mix(0.42, 1.0, smoothstep(0.05, 0.50, dot(n, v))), side);
  let c = e * f * 1.42 + vec3f(0.085, 0.036, 0.006) * (0.3 + lum(light));
  return vec4f(tone(c * exposure), 1.0); }`, [common, metal]);

export const pearlShade = wgslFn(/* wgsl */`fn pearlShade(p: vec3f, cam: vec3f, nv: vec3f, light: vec3f, lp: vec3f, exposure: f32) -> vec4f {
  let n = normalize(nv);
  let w = vec3f(vnoise(lp * 0.42), vnoise(lp * 0.42 + 5.0), vnoise(lp * 0.42 + 11.0)) - 0.5;
  let w2 = vec3f(vnoise(lp * 1.15), vnoise(lp * 1.15 + 5.0), vnoise(lp * 1.15 + 11.0)) - 0.5;
  let w3 = vec3f(vnoise(lp * 2.6), vnoise(lp * 2.6 + 5.0), vnoise(lp * 2.6 + 11.0)) - 0.5;
  let nr = normalize(n + w * 0.36 + w2 * 0.17 + w3 * 0.06);
  let nd = normalize(n + w * 0.16);                                // deeper nacre layers follow the surface only loosely
  let v = normalize(cam - p);
  let ndv = sat(dot(n, v));
  let ao = smoothstep(0.02, 0.45, lum(light));
  // body: light scattered back from inside, cream in the middle, deeper at the rim
  var c = (light * 0.41 + vec3f(0.060)) * mix(vec3f(0.56, 0.46, 0.385), vec3f(0.98, 0.91, 0.83), smoothstep(0.05, 0.85, ndv)) * (0.90 + 0.20 * vnoise(lp * 0.55 + 3.0));
  // interference: rose, green and a breath of blue that slide with the view
  let ph = dot(nd, v) * 1.25 + dot(w, vec3f(1.1, 0.8, 0.6)) * 0.6 + 0.05;
  let tint = 0.5 + 0.5 * cos(6.2831 * (ph + vec3f(0.0, 0.36, 0.64)));
  let ir = mix(vec3f(1.0), 0.50 + tint, 0.27);
  c += studio(p, reflect(-v, nd), 0.50) * ir * 0.31 * ao;
  c += studio(p, reflect(-v, nr), 0.29) * ir * 0.33 * ao;
  let f = fres(vec3f(0.045), dot(nr, v), 0.05).x;
  c += studio(p, reflect(-v, normalize(n + w * 0.22 + w2 * 0.07 + w3 * 0.03)), 0.13) * f * 1.55 * mix(0.3, 1.0, ao);
  return vec4f(tone(c * mix(vec3f(1.0), ir, 0.26) * vec3f(1.015, 0.985, 0.975) * exposure), 1.0); }`, [common]);

// lens: a disc gather over the circle of confusion written by every material, then film grain
export const lens = wgslFn(/* wgsl */`fn lens(img: texture_2d<f32>, coc: texture_2d<f32>, uv: vec2f, s: f32, seed: f32) -> vec4f {
  let size = vec2f(textureDimensions(img)); let hi = vec2i(size) - 1;
  let q = vec2i(uv * size);
  let t0 = textureLoad(coc, q, 0); let c0 = t0.x * s; let lim = mix(c0 * 1.6 + 0.6 * s, 99.0, smoothstep(0.3, 0.8, t0.y));
  var sum = textureLoad(img, q, 0).xyz; var wt = 1.0;
  // look around first: flat wall and pixels in full focus need no gathering
  var mx = 0.0;
  for (var i = 0; i < 12; i++) {
    let a = f32(i) * 2.3999632;
    let o = clamp(q + vec2i(vec2f(cos(a), sin(a)) * (0.25 + 0.75 * f32(i) / 11.0) * 14.0 * s), vec2i(0), hi);
    mx = max(mx, textureLoad(coc, o, 0).x);
  }
  mx = max(mx, c0 / s);
  if (mx > 0.45) {
    let R = min(mx * 1.12 + 0.8, 14.0) * s;
    let n = i32(clamp(R * R * 0.9, 12.0, 44.0));
    let j = hash31(vec3f(uv * size, 7.0)) * 6.2831;
    for (var i = 0; i < n; i++) {
      let r = sqrt((f32(i) + 0.5) / f32(n)) * R;
      let a = f32(i) * 2.3999632 + j;
      let o = clamp(q + vec2i(round(vec2f(cos(a), sin(a)) * r)), vec2i(0), hi);
      let k = textureLoad(coc, o, 0);
      let w = smoothstep(r - 1.0, r + 1.0, min(mix(k.x * s, 99.0, k.y), lim));
      sum += textureLoad(img, o, 0).xyz * w; wt += w;
    }
  }
  var c = sum / wt;
  // fine grain, strongest in the middle tones
  let g = uv * size / s;
  let gr = (vnoise(vec3f(g * 0.95, seed)) + vnoise(vec3f(g * 0.95 + 31.0, seed + 9.0)) - 1.0) * 0.6 + grain(floor(g * 1.02), seed) * 0.62;
  let y = sqrt(max(lum(c), 0.0));
  c *= 1.0 + gr * 0.16 * (1.05 - y);
  return vec4f(c, 1.0); }`, [common]);

// seamless paper wall lit from the window side; it follows the camera only partly, so an orbit has parallax
export const wall = wgslFn(/* wgsl */`fn wall(uv: vec2f, yaw: f32, pitch: f32, px: vec2f) -> vec3f {
  let x = 0.5 + (uv.x - 0.5) * cos(yaw) + 0.10 * sin(yaw); let y = uv.y + pitch * 0.25;
  // numbers fitted to the empty wall of the photo (rms 1.7 levels)
  let L = vec3f(0.3938, 0.3531, 0.2965); let R = vec3f(0.1916, 0.1446, 0.0973);
  let t = x + 0.058 * (y - 0.5);
  var c = mix(L, R, smoothstep(0.373, 1.024, t));
  c = mix(c, vec3f(0.150, 0.118, 0.084), smoothstep(-0.2, -1.4, t) * 0.8);
  let yc = clamp(y - 0.5, -0.6, 0.6);
  c *= 1.0 - 0.0815 * clamp(t - 0.5, -0.6, 0.7) - 0.0749 * yc - 0.563 * yc * yc;
  c *= 1.0 + 0.02 * (fbm(vec3f(uv * 3.0, 4.0)) - 0.5);
  return c; }`, [common]);
