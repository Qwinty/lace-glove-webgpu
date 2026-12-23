import * as THREE from 'three/webgpu';
import { attribute, uniform, storage, uint, int, float, vec2, vec3, vec4, varying, texture, cameraPosition, screenUV, screenCoordinate, frontFacing, select, mix, pass, mrt, positionView, output } from 'three/tsl';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import * as S from './shading.js';
import { VIEWS, LIMITS } from './views.js';

const q = new URLSearchParams(location.search);
const frozen = q.has('t') ? parseFloat(q.get('t')) || 0 : null;
const base = import.meta.env.BASE_URL;
const canvas = document.querySelector('#c');
const renderer = new THREE.WebGPURenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
renderer.toneMapping = THREE.NoToneMapping;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(20, 1080 / 1350, 5, 4000);

const uKey = uniform(0), uK = uniform(0, 'uint'), uExp = uniform(1.38), uYaw = uniform(0), uFill = uniform(0), uPitch = uniform(0), uFocus = uniform(725), uFlag = uniform(new THREE.Vector3()), uCuff = uniform(700), uLens = uniform(30), uSeed = uniform(1), uScale = uniform(1), uTurn = uniform(0), uDress = uniform(1), uPix = uniform(2.6e-4), uTen = uniform(new THREE.Vector4()), uFlex = uniform(new THREE.Vector4());

const loadEl = document.querySelector('#load');
const loadPct = document.querySelector('#load-pct');
const loadBar = document.querySelector('#load-bar');
const loadTrack = document.querySelector('#load-track');
const loadDetail = document.querySelector('#load-detail');
const ASSET_SIZES = typeof __ASSET_SIZES__ !== 'undefined' ? __ASSET_SIZES__ : {};
const ASSET_GROUPS = {
  'data/scene.bin': 'mesh & light bake',
  'tex/dorsal.webp': '4K lace maps',
  'tex/palmar.webp': '4K lace maps',
  'tex/ruffle.webp': 'cuff & ruffle',
  'tex/band.webp': 'cuff & ruffle',
  'tex/skin.webp': 'skin detail',
  'data/scene.json': 'scene manifest',
};
const nextFrame = () => new Promise((r) => requestAnimationFrame(r));

function createProgress(files) {
  const state = new Map(files.map((f) => [f, { loaded: 0, total: ASSET_SIZES[f] || 0, phase: 'downloading' }]));
  let lastPct = -1, lastText = '';
  const setText = (text) => {
    if (text !== lastText) { lastText = text; loadDetail.textContent = text; }
  };
  const render = () => {
    let loaded = 0, total = 0;
    const dl = new Set(), dec = new Set();
    for (const [file, s] of state) {
      loaded += s.loaded; total += s.total;
      const g = ASSET_GROUPS[file];
      if (!g) continue;
      if (s.phase === 'downloading') dl.add(g);
      else if (s.phase === 'decoding') dec.add(g);
    }
    const frac = total > 0 ? Math.min(1, loaded / total) : 0;
    const pct = Math.round(frac * 100);
    if (pct !== lastPct) {
      lastPct = pct;
      loadBar.style.transform = `scaleX(${frac})`;
      loadPct.textContent = `${pct}%`;
      loadTrack.setAttribute('aria-valuenow', String(pct));
    }
    if (dl.size) {
      const list = [...dl];
      const shown = list.slice(0, 2).join(', ') + (list.length > 2 ? '…' : '');
      setText(`Downloading ${shown}`);
    } else if (dec.size) {
      setText(`Decoding ${[...dec].slice(0, 2).join(', ')}…`);
    }
  };
  return {
    update(file, loaded, headerTotal) {
      const s = state.get(file);
      if (!s) return;
      if (headerTotal > 0 && !s.total) s.total = headerTotal;
      s.loaded = s.total > 0 ? Math.min(loaded, s.total) : loaded;
      render();
    },
    phase(file, p) {
      const s = state.get(file);
      if (!s) return;
      if (p !== 'downloading') {
        if (!s.total) s.total = s.loaded;
        s.loaded = s.total;
      }
      s.phase = p;
      render();
    },
    done(file) { this.phase(file, 'done'); },
    stage(text) {
      loadBar.style.transform = 'scaleX(1)';
      loadPct.textContent = '100%';
      loadTrack.setAttribute('aria-valuenow', '100');
      setText(text);
    },
  };
}

async function fetchChunks(rel, progress, endPhase = 'done') {
  const res = await fetch(base + rel);
  if (!res.ok) throw new Error(`${rel}: HTTP ${res.status}`);
  const cl = Number(res.headers.get('content-length')) || 0;
  if (!res.body) {
    const buf = await res.arrayBuffer();
    progress.phase(rel, endPhase);
    return { chunks: [new Uint8Array(buf)], total: buf.byteLength };
  }
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    progress.update(rel, loaded, cl);
  }
  progress.phase(rel, endPhase);
  return { chunks, total: loaded };
}

async function fetchArrayBuffer(rel, progress) {
  const { chunks, total } = await fetchChunks(rel, progress);
  if (chunks.length === 1 && chunks[0].byteOffset === 0 && chunks[0].byteLength === chunks[0].buffer.byteLength) {
    return chunks[0].buffer;
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.byteLength; }
  return out.buffer;
}

async function load() {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  await renderer.init();
  const progress = createProgress(['data/scene.bin', 'tex/dorsal.webp', 'tex/palmar.webp', 'tex/ruffle.webp', 'tex/band.webp', 'tex/skin.webp', 'data/scene.json']);
  const loader = new THREE.TextureLoader();
  const tex = async (n, wrap) => {
    const rel = 'tex/' + n + '.webp';
    const { chunks } = await fetchChunks(rel, progress, 'decoding');
    const url = URL.createObjectURL(new Blob(chunks, { type: 'image/webp' }));
    try {
      const t = await loader.loadAsync(url);
      t.flipY = false; t.colorSpace = THREE.NoColorSpace; t.anisotropy = 12; t.premultiplyAlpha = false;
      t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter;
      if (wrap) t.wrapS = THREE.RepeatWrapping;
      if (wrap === 2) t.wrapT = THREE.RepeatWrapping;
      return t;
    } finally {
      URL.revokeObjectURL(url);
      progress.done(rel);
    }
  };
  const [meta, bin, tD, tP, tR, tB, tS] = await Promise.all([
    fetchArrayBuffer('data/scene.json', progress).then((b) => JSON.parse(new TextDecoder().decode(b))),
    fetchArrayBuffer('data/scene.bin', progress),
    tex('dorsal'), tex('palmar'), tex('ruffle', 1), tex('band', 1), tex('skin', 2),
  ]);
  progress.stage('Building geometry & fibres…');
  await nextFrame();
  const f32 = ([o, n]) => new Float32Array(bin, o, n), u32 = ([o, n]) => new Uint32Array(bin, o, n);
  const NK = meta.keys;

  const pools = {};
  for (const [k, p] of Object.entries(meta.pools)) {
    const a = new THREE.StorageBufferAttribute(u32(p.data), 4);
    pools[k] = { p, node: storage(a, 'uvec4', p.n * NK).toReadOnly() };
  }
  // position, normal and baked light of an animated vertex. With `fine` a vertex may sit in the middle of an edge: it is lifted
  // from the chord onto the curved surface that the two end points and their normals describe, so outlines stay round close up
  function animated(pool, share = 1, fine = false) {
    const { p, node } = pools[pool];
    const ids = attribute('vid', 'uvec2'), n = uint(p.n), nk = uint(NK);
    const lo = vec3(...p.lo), size = vec3(...p.size);
    const one = (id) => {
      const w = [-1, 0, 1, 2].map((d) => node.element(uK.add(uint(NK + d)).mod(nk).mul(n).add(id)).toVar());
      const P = w.map((x) => S.decodePos({ w: x, lo, size }));
      return {
        pos: S.catmull({ a: P[0], b: P[1], c: P[2], d: P[3], t: uKey }).toVar(),
        nrm: mix(S.decodeNrm({ w: w[1] }), S.decodeNrm({ w: w[2] }), uKey).normalize().toVar(),
        extra: mix(float(w[1].z.shiftRight(uint(16))), float(w[2].z.shiftRight(uint(16))), uKey).div(65535),
        light: mix(S.decodeLight({ w: w[1], m: float(meta.lmax) }), S.decodeLight({ w: w[2], m: float(meta.lmax) }), uKey),
      };
    };
    const A = one(ids.x), B = fine ? one(ids.y) : A;
    const mid = A.pos.add(B.pos).mul(0.5);
    const lift = (q) => q.nrm.mul(q.pos.sub(mid).dot(q.nrm));
    return {
      pos: fine ? mid.add(lift(A).add(lift(B)).mul(0.25)) : A.pos,
      nrm: varying(fine ? A.nrm.add(B.nrm) : A.nrm),
      extra: varying(fine ? A.extra.add(B.extra).mul(0.5) : A.extra),
      light: varying(S.flag({ l: S.fill({ l: fine ? A.light.add(B.light).mul(0.5) : A.light, f: uFill.mul(share) }), n: fine ? A.nrm.add(B.nrm) : A.nrm, f: uFlag.mul(share < 1 ? 1 : 0.62) })),
    };
  }
  function geometry(m, fine = false) {
    const g = new THREE.BufferGeometry();
    const src = u32(m.vid), n = src.length;
    const attrs = [['uv', f32(m.uv), 2], ...Object.entries(m.attr).map(([k, a]) => [k, f32(a), a[2]])];
    let index = u32(m.index), a = Array.from({ length: n }, (_, i) => i), b = a;
    if (fine) {                                   // every triangle becomes four
      const seen = new Map(), out = new Uint32Array(index.length * 4);
      b = a.slice();
      const half = (i, j) => {
        const k = i < j ? i * n + j : j * n + i;
        let v = seen.get(k);
        if (v === undefined) { v = a.length; a.push(i); b.push(j); seen.set(k, v); }
        return v;
      };
      for (let f = 0, o = 0; f < index.length; f += 3) {
        const [x, y, z] = [index[f], index[f + 1], index[f + 2]], p = half(x, y), q = half(y, z), r = half(z, x);
        for (const v of [x, p, r, p, y, q, r, q, z, p, q, r]) out[o++] = v;
      }
      index = out;
    }
    const N = a.length, vid = new Uint32Array(N * 2);
    for (let i = 0; i < N; i++) { vid[2 * i] = src[a[i]]; vid[2 * i + 1] = src[b[i]]; }
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(N * 3), 3));
    g.setAttribute('vid', new THREE.BufferAttribute(vid, 2));
    for (const [k, s, c] of attrs) {
      const d = new Float32Array(N * c);
      for (let i = 0; i < N; i++) for (let e = 0; e < c; e++) d[i * c + e] = (s[a[i] * c + e] + s[b[i] * c + e]) / 2;
      g.setAttribute(k, new THREE.BufferAttribute(d, c));
    }
    g.setIndex(new THREE.BufferAttribute(index, 1));
    return g;
  }
  // circle of confusion in pixels of a 1350 px high frame
  const z = positionView.z.negate();
  const coc = z.sub(uFocus).abs().div(z).mul(uLens).min(20);
  const blurry = coc.mul(z).mul(2 * Math.tan(Math.PI / 18) / 1350);      // the same circle in millimetres on the surface
  const out = (m) => { m.mrtNode = mrt({ coc: vec4(coc, 0, 0, 1) }); return m; };
  const add = (g, mat, order) => { const o = new THREE.Mesh(g, mat); o.frustumCulled = false; o.renderOrder = order; scene.add(o); return o; };
  const mat = (o = {}) => out(Object.assign(new THREE.MeshBasicNodeMaterial(), o));
  const uvN = varying(attribute('uv', 'vec2')), px = screenCoordinate.xy;

  // the shadow of the ring, worked out for every pixel: the bake only knows it as a blur between vertices
  const uRingI = uniform(new THREE.Matrix4()), uShade = uniform(1.0);
  const lit = (a) => {
    const w = varying(a.pos), rp = varying(uRingI.mul(vec4(a.pos, 1)).xyz), l = uRingI.mul(vec4(vec3(780, 520, 340).sub(w), 0)).xyz.normalize();
    const s = S.ringShadow({ p: rp, l }).mul(uShade).toVar();
    a.dark = mix(vec3(1), vec3(0.50, 0.385, 0.34), s);          // on the finished colour as well: the curves of skin and thread would lift it again
    return a.light.mul(vec3(1).sub(vec3(0.94, 1.0, 1.03).mul(s.mul(0.8))));
  };

  // skin
  for (const [name, t, size] of [['skinD', tD, meta.uvsizeD], ['skinP', tP, meta.uvsizeP], ['skinA', null, 1]]) {
    const a = animated('skin', t ? 1 : 0.25, !!t), m = mat();
    const tan = varying(attribute('tan', 'vec3')), rest = varying(attribute('rest', 'vec3')), info = varying(attribute('info', 'vec4')), nail = varying(attribute('nail', 'vec2'));
    m.positionNode = a.pos;
    const pos = varying(a.pos);
    let lace = float(0), muv;
    if (t) {
      const sh = S.laceShift({ n: a.nrm, t: tan, gap: float(1.0 / size) });
      lace = texture(t, uvN.add(sh)).bias(0.7).z.mul(positionView.z.negate().smoothstep(640, 330).mul(0.26)).add(texture(t, uvN.add(sh.mul(0.5))).bias(4.6).z.mul(0.55)).mul(uDress);
      muv = uvN.mul(size / 26);
    } else muv = uvN.mul(1.85);
    Object.assign(m, { polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 4 });
    const l_ = lit(a), c_ = S.skinShade({ p: pos, cam: cameraPosition, nv: a.nrm, tv: tan, lightIn: l_, rest, info, nail, micro: texture(tS, muv), lace, gloved: float(t ? 1 : 0), exposure: uExp, px, turn: uTurn, palm3: varying(attribute('palm', 'vec3')), ten: uTen, flex: uFlex });
    m.colorNode = vec4(c_.xyz.mul(a.dark), c_.w);
    add(geometry(meta.meshes[name], !!t), m, 0);
  }
  // delicate feminine vellus micro-hairs on the bare forearm (dorsal & lateral edges, nearly hairless over inner wrist tendons)
  {
    const sm = meta.meshes.skinA, sIdx = u32(sm.index), sVid = u32(sm.vid), sRest = f32(sm.attr.rest);
    const ax = [0.3980, 0.8978, 0.1884], org = [-18.352, -50.757, 2.215];
    const x0 = [1 - ax[0] * ax[0], -ax[1] * ax[0], -ax[2] * ax[0]], xl = Math.hypot(...x0);
    const xa = x0.map((v) => v / xl);
    const z0 = [xa[1] * ax[2] - xa[2] * ax[1], xa[2] * ax[0] - xa[0] * ax[2], xa[0] * ax[1] - xa[1] * ax[0]], zl = Math.hypot(...z0);
    const za = z0.map((v) => v / zl);
    const pLen = Math.hypot(-0.98, 0.20), pDir = [-0.98 / pLen, 0.20 / pLen], uDir = [pDir[1], -pDir[0]];
    const uVec = [xa[0] * uDir[0] + za[0] * uDir[1], xa[1] * uDir[0] + za[1] * uDir[1], xa[2] * uDir[0] + za[2] * uDir[1]];
    const ss = (a, b, x) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
    const tris = [], cdf = [];
    let totalW = 0;
    for (let t = 0; t < sIdx.length; t += 3) {
      const i0 = sIdx[t], i1 = sIdx[t + 1], i2 = sIdx[t + 2];
      const a0 = i0 * 3, a1 = i1 * 3, a2 = i2 * 3;
      const mx = (sRest[a0] + sRest[a1] + sRest[a2]) / 3 - org[0];
      const my = (sRest[a0 + 1] + sRest[a1 + 1] + sRest[a2 + 1]) / 3 - org[1];
      const mz = (sRest[a0 + 2] + sRest[a1 + 2] + sRest[a2 + 2]) / 3 - org[2];
      const dn = -(mx * ax[0] + my * ax[1] + mz * ax[2]);
      if (dn < 24 || dn > 235) continue;
      const lat = mx * xa[0] + my * xa[1] + mz * xa[2], dep = mx * za[0] + my * za[1] + mz * za[2];
      const cx = lat + 1.0, cy = dep - 1.4, cl = Math.hypot(cx, cy) || 1;
      const pOut = (cx * pDir[0] + cy * pDir[1]) / cl, uOut = (cx * uDir[0] + cy * uDir[1]) / cl;
      const dorsalW = ss(0.50, -0.35, pOut), ulnarW = ss(-0.15, 0.72, uOut);
      const density = Math.min(1, 0.06 + 0.84 * dorsalW + 0.36 * ulnarW * (1 - dorsalW)) * ss(24, 36, dn) * ss(235, 195, dn);
      if (density < 0.02) continue;
      const ux = sRest[a1] - sRest[a0], uy = sRest[a1 + 1] - sRest[a0 + 1], uz = sRest[a1 + 2] - sRest[a0 + 2];
      const vx = sRest[a2] - sRest[a0], vy = sRest[a2 + 1] - sRest[a0 + 1], vz = sRest[a2 + 2] - sRest[a0 + 2];
      const area = 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
      const w = area * density;
      if (w <= 0) continue;
      totalW += w;
      tris.push([sVid[i0], sVid[i1], sVid[i2], Math.max(dorsalW, ulnarW * 0.85)]);
      cdf.push(totalW);
    }
    let seed = 19;
    const rnd = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    const N = 15000, SEG = 4, M = N * SEG * 2, g = new THREE.BufferGeometry();
    const vid = new Uint32Array(M * 2), fz = new Float32Array(M * 4), flow = new Float32Array(M * 3), curl = new Float32Array(M * 3), tv = new Float32Array(M), idx = new Uint32Array(N * (SEG - 1) * 6);
    for (let i = 0, o = 0; i < N; i++) {
      const target = rnd() * totalW;
      let lo = 0, hi = cdf.length - 1;
      while (lo < hi) { const mid = (lo + hi) >>> 1; if (cdf[mid] < target) lo = mid + 1; else hi = mid; }
      const [v0, v1, v2, outer] = tris[lo];
      const pick = rnd();
      const [a, b] = pick < 0.25 ? [v0, v0] : pick < 0.5 ? [v0, v1] : pick < 0.75 ? [v1, v2] : [v2, v0];
      const L = (1.6 + 2.3 * Math.pow(rnd(), 1.45)) * (0.55 + 0.45 * outer);
      const el = 0.12 + 0.15 * rnd() * (0.70 + 0.35 * outer);
      const fl = [ax[0] * 0.78 + uVec[0] * 0.48 + (rnd() - 0.5) * 0.42, ax[1] * 0.78 + uVec[1] * 0.48 + (rnd() - 0.5) * 0.42, ax[2] * 0.78 + uVec[2] * 0.48 + (rnd() - 0.5) * 0.42];
      const cl = [(rnd() - 0.5) * 0.55, (rnd() - 0.5) * 0.55, (rnd() - 0.5) * 0.55];
      const toneV = rnd();
      for (let s = 0; s < SEG; s++) for (let e = 0; e < 2; e++) {
        const k = (i * SEG + s) * 2 + e;
        vid[2 * k] = a; vid[2 * k + 1] = b;
        fz.set([s / (SEG - 1), e * 2 - 1, L, el], 4 * k); flow.set(fl, 3 * k); curl.set(cl, 3 * k); tv[k] = toneV;
        if (s < SEG - 1 && e === 0) { idx.set([k, k + 1, k + 2, k + 1, k + 3, k + 2], o); o += 6; }
      }
    }
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(M * 3), 3));
    g.setAttribute('vid', new THREE.BufferAttribute(vid, 2));
    g.setAttribute('fz', new THREE.BufferAttribute(fz, 4));
    g.setAttribute('flow', new THREE.BufferAttribute(flow, 3));
    g.setAttribute('curl', new THREE.BufferAttribute(curl, 3));
    g.setAttribute('toneV', new THREE.BufferAttribute(tv, 1));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    const a = animated('skin', 0.25, true), m = mat({ transparent: true, depthWrite: false, side: THREE.DoubleSide, forceSinglePass: true });
    const F = attribute('fz', 'vec4'), h = S.vellus({ p: a.pos, nv: a.nrm, cam: cameraPosition, f: F, flow: attribute('flow', 'vec3'), curl: attribute('curl', 'vec3'), pix: uPix }).toVar();
    m.positionNode = h.xyz;
    const c = S.vellusShade({ p: varying(h.xyz), cam: cameraPosition, nv: a.nrm, light: a.light, s: varying(F.x), cover: varying(h.w), toneVar: varying(attribute('toneV', 'float')), exposure: uExp }).toVar();
    m.colorNode = c.xyz; m.opacityNode = c.w;
    m.mrtNode = mrt({ coc: vec4(coc, 0, 0, c.w) });
    add(g, m, 1);
  }
  {
    const a = animated('nail'), m = mat({ transparent: true, depthWrite: true });
    m.positionNode = a.pos;
    const c = S.nailShade({ p: varying(a.pos), cam: cameraPosition, nv: a.nrm, lightIn: a.light, uv: uvN, lace: uDress.mul(0.25), exposure: uExp, turn: uTurn }).toVar();
    m.colorNode = c.xyz; m.opacityNode = c.w;
    m.mrtNode = mrt({ coc: vec4(coc, 0, 0, c.w) });
    m.side = THREE.DoubleSide;
    add(geometry(meta.meshes.nail), m, 1);
  }
  // ring
  const ring = new THREE.Group();
  ring.matrixAutoUpdate = false;
  scene.add(ring);
  const uUp = uniform(new THREE.Vector3(0, 0, 1)), uRing = uniform(new THREE.Matrix4());
  for (const n of ['gold', 'pearl']) {
    const m = meta.meshes[n], g = new THREE.BufferGeometry();
    for (const k of ['position', 'normal', 'light']) g.setAttribute(k, new THREE.BufferAttribute(f32(m[k]), 3));
    g.setIndex(new THREE.BufferAttribute(u32(m.index), 1));
    const lp = attribute('position', 'vec3'), wp = varying(uRing.mul(vec4(lp, 1)).xyz), wn = varying(uRing.mul(vec4(attribute('normal', 'vec3'), 0)).xyz), li = varying(attribute('light', 'vec3'));
    const mt = mat();
    const a = { p: wp, cam: cameraPosition, nv: wn, light: li, lp: varying(lp), exposure: uExp };
    mt.colorNode = n === 'gold' ? S.goldShade({ ...a, up: uUp }) : S.pearlShade(a);
    const o = new THREE.Mesh(g, mt);
    o.frustumCulled = false;
    ring.add(o);
  }
  const RM = meta.ring.map((a) => { const M = new THREE.Matrix4().fromArray(a), p = new THREE.Vector3(), r = new THREE.Quaternion(), s = new THREE.Vector3(); M.decompose(p, r, s); return { p, r }; });
  // fabric
  function cloth(name, pool, t, sheer, haze, mm, opt, order) {
    const a = animated(pool, 1, pool === 'glove'), m = mat({ transparent: true, ...opt });
    const pos = varying(a.pos);
    m.positionNode = a.pos;
    const texels = t.image.width / mm, bias = blurry.mul(texels * 0.5).max(1).log2();       // out of focus threads melt together before the lens pass
    const g = pool === 'glove' || pool === 'fold';
    const l_ = g ? lit(a) : a.light;
    const c = S.laceShade({ p: pos, cam: cameraPosition, nv: a.nrm, tv: varying(attribute('tan', 'vec3')), lightIn: l_, tex: texture(t, uvN).bias(bias.sub(0.8)), blur: texture(t, uvN).bias(bias.add(3)), exposure: uExp, front: select(frontFacing, float(1), float(-1)), sheer: float(sheer), lift: float(g ? 0.07 : pool === 'band' ? 0.27 : 0.20), haze: float(haze), rest: g ? varying(attribute('rest', 'vec4')) : vec4(0), amp: g ? a.extra : float(0), gap: g ? varying(attribute('gap', 'float')) : float(0), far: g ? texture(t, vec2(uvN.y.sub(0.5).mul(0.97).add(uvN.x.sub(0.5).mul(0.26)).add(0.5), uvN.x.sub(0.5).mul(0.97).sub(uvN.y.sub(0.5).mul(0.26)).add(0.5))).bias(bias.sub(0.4)).z : pool === 'ruffle' ? positionView.z.negate().sub(uCuff).smoothstep(-6, 20) : float(0), uvm: uvN.mul(vec2(mm, mm * t.image.height / t.image.width)), near: positionView.z.negate().smoothstep(620, 260), px, up: texture(t, uvN.add(S.laceShift({ n: a.nrm, t: varying(attribute('tan', 'vec3')), gap: float(0.16 / mm) }))).bias(bias.sub(0.4)).w, rp: varying(uRingI.mul(vec4(a.pos, 1)).xyz), turn: uTurn }).toVar();
    m.colorNode = g ? c.xyz.mul(a.dark) : c.xyz;
    m.opacityNode = c.w;
    m.mrtNode = mrt({ coc: vec4(coc, 0, 0, c.w) });
    return add(geometry(meta.meshes[name], pool === 'glove'), m, order);
  }
  cloth('gloveD', 'glove', tD, 1, 0.02, meta.uvsizeD, { depthWrite: true }, 2);
  cloth('gloveP', 'glove', tP, 1, 0.02, meta.uvsizeP, { depthWrite: true }, 2);
  cloth('fold', 'fold', tP, 1, 0.02, meta.uvsizeP, { side: THREE.DoubleSide, depthWrite: true }, 3);
  // loose fibres stand up from the net: hardly seen on the face of the glove, they break its outline
  {
    const V = ['gloveD', 'gloveP'].flatMap((n) => { const d = u32(meta.meshes[n].index), v = u32(meta.meshes[n].vid), o = []; for (let i = 0; i < d.length; i += 3) o.push([v[d[i]], v[d[i + 1]]]); return o; });
    let seed = 7;
    const rnd = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    const N = 30000, SEG = 4, M = N * SEG * 2, g = new THREE.BufferGeometry();
    const vid = new Uint32Array(M * 2), fz = new Float32Array(M * 4), fr = new Float32Array(M * 3), fb = new Float32Array(M * 3), idx = new Uint32Array(N * (SEG - 1) * 6);
    for (let i = 0, o = 0; i < N; i++) {
      const [a, b] = V[Math.floor(rnd() * V.length)], L = Math.min(0.16 - 0.30 * Math.log(1 - rnd() * 0.985), 1.5), el = 0.10 + 0.75 * rnd() * rnd();
      const r = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5], c = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5];
      for (let s = 0; s < SEG; s++) for (let e = 0; e < 2; e++) {
        const k = (i * SEG + s) * 2 + e;
        vid[2 * k] = a; vid[2 * k + 1] = b;
        fz.set([s / (SEG - 1), e * 2 - 1, L, el], 4 * k); fr.set(r, 3 * k); fb.set(c, 3 * k);
        if (s < SEG - 1 && e === 0) { idx.set([k, k + 1, k + 2, k + 1, k + 3, k + 2], o); o += 6; }
      }
    }
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(M * 3), 3));
    g.setAttribute('vid', new THREE.BufferAttribute(vid, 2));
    g.setAttribute('fz', new THREE.BufferAttribute(fz, 4));
    g.setAttribute('fr', new THREE.BufferAttribute(fr, 3));
    g.setAttribute('fb', new THREE.BufferAttribute(fb, 3));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    const a = animated('glove', 1, true), m = mat({ transparent: true, depthWrite: false, side: THREE.DoubleSide, forceSinglePass: true });
    const F = attribute('fz', 'vec4'), h = S.fibre({ p: a.pos, nv: a.nrm, cam: cameraPosition, f: F, r: attribute('fr', 'vec3'), b: attribute('fb', 'vec3'), pix: uPix }).toVar();
    m.positionNode = h.xyz;
    const c = S.fibreShade({ p: varying(h.xyz), cam: cameraPosition, nv: a.nrm, light: a.light, s: varying(F.x), cover: varying(h.w), exposure: uExp }).toVar();
    m.colorNode = c.xyz; m.opacityNode = c.w;
    m.mrtNode = mrt({ coc: vec4(coc, 0, 0, c.w) });
    add(g, m, 3);
  }
  // the ruffle folds over itself: small patches of it are put in order from far to near for every frame
  const sorted = (() => {
    const o = cloth('ruffle', 'ruffle', tR, 0.45, 0.0, 99, { side: THREE.DoubleSide, depthWrite: false, forceSinglePass: true }, 4);
    const p = pools.ruffle.p, d = u32(p.data), n = p.n, NC = p.cols, src = o.geometry.index.array, W = 8, H = 4;
    const cols = Math.ceil((NC - 1) / W), rows = Math.ceil((n / NC - 1) / H), NB = cols * rows;
    const lists = Array.from({ length: NB }, () => []);
    for (let i = 0; i < src.length; i += 3) {
      const v = [src[i], src[i + 1], src[i + 2]], c = Math.min(...v.map((x) => x % NC)), r = Math.min(...v.map((x) => Math.floor(x / NC)));
      lists[Math.floor(r / H) * cols + Math.floor(c / W)].push(...v);
    }
    const mid = new Float32Array(NK * NB * 3);
    for (let k = 0; k < NK; k++) for (let b = 0; b < NB; b++) {
      const r = Math.min((Math.floor(b / cols) + 0.5) * H, n / NC - 1) | 0, c = Math.min((b % cols + 0.5) * W, NC - 1) | 0, e = (k * n + r * NC + c) * 4, w0 = d[e], w1 = d[e + 1], q = (k * NB + b) * 3;
      mid[q] = p.lo[0] + p.size[0] * (w0 & 0xffff) / 65535; mid[q + 1] = p.lo[1] + p.size[1] * (w0 >>> 16) / 65535; mid[q + 2] = p.lo[2] + p.size[2] * (w1 & 0xffff) / 65535;
    }
    const index = o.geometry.index, order = new Uint32Array(NB), depth = new Float32Array(NB);
    index.setUsage(THREE.DynamicDrawUsage);
    const packed = lists.map((l) => Uint32Array.from(l));
    return (i, f) => {
      const a = i * NB * 3, b = (i + 1) % NK * NB * 3, E = camera.position;
      let mean = 0;
      for (let k = 0; k < NB; k++) {
        const q = k * 3, g = (e) => mid[a + q + e] + (mid[b + q + e] - mid[a + q + e]) * f;
        depth[k] = (g(0) - E.x) * fwd.x + (g(1) - E.y) * fwd.y + (g(2) - E.z) * fwd.z; mean += depth[k]; order[k] = k;
      }
      uCuff.value = mean / NB;
      order.sort((x, y) => depth[y] - depth[x]);
      let at = 0;
      for (const k of order) { index.array.set(packed[k], at); at += packed[k].length; }
      index.needsUpdate = true;
    };
  })();
  cloth('band', 'band', tB, 0.0, 0.0, 34, { side: THREE.DoubleSide, depthWrite: true }, 5);

  // wall
  scene.backgroundNode = S.wall({ uv: screenUV, yaw: uYaw, pitch: uPitch, px });

  // render: colour and blur radius, then the lens
  const beauty = pass(scene, camera, { samples: 4 });
  const targets = mrt({ output, coc: vec4(0, 1, 0, 1) });      // y marks the bare wall
  targets.setBlendMode('coc', new THREE.BlendMode(THREE.MaterialBlending));
  beauty.setMRT(targets);
  const post = new THREE.RenderPipeline(renderer);
  post.outputNode = S.lens({ img: beauty.getTextureNode('output'), coc: beauty.getTextureNode('coc'), uv: screenUV, s: uScale, seed: uSeed });

  const A = new THREE.Quaternion(), va = new THREE.Vector3();
  const FP = meta.focus, v = new THREE.Vector3(), fwd = new THREE.Vector3();
  const step = (time, instant) => {
    const k = ((time / meta.loop) % 1 + 1) % 1 * NK, i = Math.floor(k) % NK, f = k - Math.floor(k);
    uK.value = i; uKey.value = f;
    const Ta = meta.tendons[i], Tb = meta.tendons[(i + 1) % NK], tn = (j) => Ta[j] + (Tb[j] - Ta[j]) * f;
    uTen.value.set(tn(0), tn(1), tn(2), tn(3)); uFlex.value.set(tn(4), tn(5), tn(6), tn(7));
    const [a, b, c, d] = [-1, 0, 1, 2].map((j) => RM[(i + j + NK) % NK]);
    for (const x of ['x', 'y', 'z']) va[x] = b.p[x] + 0.5 * f * (c.p[x] - a.p[x] + f * (2 * a.p[x] - 5 * b.p[x] + 4 * c.p[x] - d.p[x] + f * (3 * (b.p[x] - c.p[x]) + d.p[x] - a.p[x])));
    A.copy(b.r).slerp(c.r, f);
    ring.matrix.compose(va, A, new THREE.Vector3(1, 1, 1));
    ring.matrixWorldNeedsUpdate = true;
    uRing.value.copy(ring.matrix); uRingI.value.copy(ring.matrix).invert();
    uUp.value.set(0, 0, 1).applyQuaternion(A);
    // autofocus: the nearest part of the hand around the middle of the frame; the pearl pulls it a little harder
    camera.updateMatrixWorld();
    camera.getWorldDirection(fwd);
    sorted(i, f);
    const P0 = FP[i], P1 = FP[(i + 1) % NK];
    const zs = P0.map((q, j) => {
      const e = P1[j];
      v.set(q[0] + (e[0] - q[0]) * f, q[1] + (e[1] - q[1]) * f, q[2] + (e[2] - q[2]) * f);
      const z = v.clone().sub(camera.position).dot(fwd) - q[3];
      v.project(camera);
      const r = Math.hypot(v.x, v.y);
      return [z, Math.exp(-((r / 0.42) ** 4)) * (j === P0.length - 1 ? 3 : 1) + 1e-4];
    });
    const lo = Math.min(...zs.filter((q) => q[1] > 0.05).map((q) => q[0]), 1e4), soft = 11;
    let a0 = 0, w0 = 0;
    for (const [z, w] of zs) { const k = w * Math.exp(-Math.max(z - lo, 0) / soft); a0 += k * z; w0 += k; }
    const want = w0 ? a0 / w0 + 3 : 725;
    uFocus.value = focusNow === null || instant ? want : focusNow + (want - focusNow) * 0.12;
    focusNow = uFocus.value;
    post.render();
  };
  let focusNow = null;
  progress.stage('Compiling WebGPU shaders…');
  await nextFrame();
  return step;
}

const controls = new OrbitControls(camera, canvas);
Object.assign(controls, { enableDamping: true, dampingFactor: 0.055, enablePan: false, rotateSpeed: 0.55, zoomSpeed: 0.6, zoomToCursor: true, ...LIMITS });

function setView(name) {
  const v = VIEWS[name] || VIEWS.hero;
  const az = v.az * Math.PI / 180, el = v.el * Math.PI / 180;
  controls.target.set(...v.at);
  camera.position.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(v.d).add(controls.target);
  camera.lookAt(controls.target);
  controls.update();
}

// zoom follows the pointer, so the pearl or the cuff can be brought close; the point looked at never leaves the hand,
// and pulling back returns it to the middle
const shift = new THREE.Vector3(), START = VIEWS.hero.d;
function keepOnHand() {
  const T = controls.target, reach = 88 * THREE.MathUtils.smoothstep(START - controls.getDistance(), 0, 330);
  shift.copy(T).clampLength(0, Math.max(reach, 1e-4)).sub(T);
  if (shift.lengthSq() < 1e-6) return;
  T.add(shift); camera.position.add(shift);
}

function resize(scale) {
  const w = innerWidth, h = innerHeight;
  renderer.setPixelRatio(scale);
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  // the subject keeps its framing in narrow and wide windows
  const a = 1080 / 1350;
  camera.fov = camera.aspect < a ? 2 * Math.atan(Math.tan(10 * Math.PI / 180) * a / camera.aspect) * 180 / Math.PI : 20;
  camera.updateProjectionMatrix();
}

const locked = parseFloat(q.get('ratio')) || 0;                                      // ?ratio= holds the render scale for measurements
let ratio = locked || (frozen !== null ? 2 : Math.min(2, devicePixelRatio * 1.28));          // supersampled threads; lowered on slower machines
setView(q.get('view') || 'hero');
resize(ratio);
addEventListener('resize', () => resize(ratio));

const ELBOW = new THREE.Vector3(-110, -257, -41), sway = new THREE.Quaternion(), turnE = new THREE.Euler();
const stats = { frames: 0, start: 0, ms: [] };
load().then((pose) => {
  const t0 = performance.now();
  let last = t0, slow = 0, manual = null;
  window.__lace = {
    renderer, scene, camera, controls, setView, stats, exposure: uExp,
    info: () => { const i = renderer.backend.device?.adapterInfo; return i ? `${i.vendor} ${i.architecture} ${i.description}` : 'unknown'; },
    // frame-exact capture: the caller owns time and camera
    manual(t, cam) { manual = { t, cam }; },
    // the hand without its glove, for work on skin and nails
    bare() { uDress.value = 0; scene.traverse((o) => { if (o.isMesh && o.renderOrder >= 2) o.visible = false; }); },
  };
  if (q.has('bare')) window.__lace.bare();
  function frame(now) {
    const dt = now - last; last = now;
    if (stats.on) stats.ms.push(dt);
    let t = frozen !== null ? frozen : (now - t0) / 1000;
    if (manual) {
      t = manual.t;
      if (manual.cam) { const c = manual.cam; controls.enabled = false; controls.target.set(...c.at); const az = c.az * Math.PI / 180, el = c.el * Math.PI / 180; camera.position.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(c.d).add(controls.target); camera.lookAt(controls.target); }
    } else {
      controls.update();
      if (frozen === null) keepOnHand();
    }
    const p = camera.position.clone().sub(controls.target);
    uYaw.value = Math.atan2(p.x, p.z);
    // walking round to the shaded side, the photographer brings a reflector along
    uFill.value = THREE.MathUtils.smoothstep(Math.abs(uYaw.value), 0.45, 1.25);
    uTurn.value = 0.72 * THREE.MathUtils.smoothstep(Math.abs(uYaw.value), 0.9, 2.3);
    // facing the window side the light would come from behind the camera and flatten everything: a black flag keeps the right side in shade
    const turn = uYaw.value < -Math.PI / 2 ? uYaw.value + 2 * Math.PI : uYaw.value;
    const flag = THREE.MathUtils.smoothstep(turn, 0.45, 1.85) * (1 - THREE.MathUtils.smoothstep(turn, 3.7, 4.5));
    uFlag.value.set(1, 0, 0).applyQuaternion(camera.quaternion).multiplyScalar(flag);
    uFill.value *= 1 - 0.6 * flag;
    uPitch.value = Math.asin(p.y / p.length());
    // moving in opens up the blur, as with a real lens
    const D = p.length();
    uLens.value = 12.5 * Math.pow(750 / D, 0.6);
    uScale.value = renderer.domElement.height / 1350;
    uSeed.value = frozen !== null || manual ? 1 + Math.round(t * 30) % 64 : 1 + stats.frames % 64;
    // the arm is never quite still: it swings a little from the elbow, which lies below the frame. The hand and its light stay as they are, the eye moves
    const s1 = Math.sin(t * 0.2 * Math.PI), s2 = Math.sin(t * 0.4 * Math.PI + 0.6) - Math.sin(0.6);
    const eyeP = camera.position.clone(), eyeQ = camera.quaternion.clone();
    sway.setFromEuler(turnE.set(0.0022 * s2, -0.006 * s1, 0.0095 * s1 + 0.0030 * s2));
    camera.position.sub(ELBOW).applyQuaternion(sway).add(ELBOW);
    camera.quaternion.premultiply(sway);
    pose(t, frozen !== null || !!manual);
    camera.position.copy(eyeP); camera.quaternion.copy(eyeQ);
    stats.frames++;
    if (frozen === null && !manual && !locked && now - t0 > 3000) {       // keep the motion fluid on slower machines
      slow = dt > 19 ? slow + 1 : Math.max(0, slow - 0.5);
      if (slow > 40 && ratio > 0.8) { ratio *= 0.85; slow = 0; resize(ratio); }
    }
    if (stats.frames === 3) { document.body.classList.add('ready'); window.__ready = true; }
  }
  renderer.setAnimationLoop(frame);
}).catch((e) => { loadEl.classList.add('error'); loadDetail.textContent = 'This scene needs a browser with WebGPU.'; console.error(e); });
canvas.addEventListener('pointerdown', () => document.body.classList.add('touched'), { once: true });
canvas.addEventListener('wheel', () => document.body.classList.add('touched'), { once: true, passive: true });

const aboutBtn = document.querySelector('#about-btn');
const aboutCard = document.querySelector('#about-card');
const aboutClose = document.querySelector('#about-close');
const setAbout = (open) => {
  aboutCard.classList.toggle('open', open);
  aboutCard.setAttribute('aria-hidden', String(!open));
  aboutBtn.setAttribute('aria-expanded', String(open));
  if (open) document.body.classList.add('touched');
};
aboutBtn.addEventListener('click', () => setAbout(!aboutCard.classList.contains('open')));
aboutClose.addEventListener('click', () => setAbout(false));
document.addEventListener('pointerdown', (e) => {
  if (aboutCard.classList.contains('open') && !aboutCard.contains(e.target) && !aboutBtn.contains(e.target)) setAbout(false);
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && aboutCard.classList.contains('open')) { setAbout(false); aboutBtn.focus(); }
});
