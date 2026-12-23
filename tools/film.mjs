// node tools/film.mjs <outdir> <part> <parts> : frame-exact capture of the real page, 1080x1350, 30 fps. Parts run side by side.
import { chromium } from 'playwright';
import fs from 'node:fs';
const [out, part = '0', parts = '1'] = process.argv.slice(2);
const port = process.env.PORT || 5292, FPS = 30, LEN = 19;
// seconds, azimuth, elevation, distance, target
const K = [
  [0, 0, 0, 750.7, [0, 0, 0]], [3.4, 0, 0, 750.7, [0, 0, 0]],
  [5.6, 70, 7, 720, [2, 2, 0]], [7.6, 165, 4, 715, [0, 2, 0]], [9.6, 268, -4, 690, [4, 4, 5]],
  [11.8, 372, 3, 330, [44, 28, 30]], [13.6, 394, 5, 215, [48, 18, 32]], [15.2, 388, 3, 235, [46, 22, 31]],
  [17.6, 360, 0, 750.7, [0, 0, 0]], [LEN, 360, 0, 750.7, [0, 0, 0]],
];
// monotone cubic through the keys: no overshoot, still holds stay still
const flat = (k) => [k[1], k[2], Math.log(k[3]), ...k[4]];
const T = K.map((k) => k[0]), V = K.map(flat), n = K.length;
const S = V[0].map((_, c) => {
  const h = [], d = [], m = Array(n).fill(0);
  for (let i = 0; i < n - 1; i++) { h[i] = T[i + 1] - T[i]; d[i] = (V[i + 1][c] - V[i][c]) / h[i]; }
  for (let i = 1; i < n - 1; i++) if (d[i - 1] * d[i] > 0) { const a = 2 * h[i] + h[i - 1], b = h[i] + 2 * h[i - 1]; m[i] = (a + b) / (a / d[i - 1] + b / d[i]); }
  return m;
});
function cam(t) {
  let i = 0; while (i < n - 2 && t > T[i + 1]) i++;
  const h = T[i + 1] - T[i], s = Math.min(1, Math.max(0, (t - T[i]) / h));
  const v = V[i].map((a, c) => { const b = V[i + 1][c], p = S[c][i] * h, q = S[c][i + 1] * h; return a + s * p + s * s * (3 * (b - a) - 2 * p - q) + s * s * s * (2 * (a - b) + p + q); });
  return { az: v[0], el: v[1], d: Math.exp(v[2]), at: v.slice(3) };
}
fs.mkdirSync(out, { recursive: true });
const N = LEN * FPS, a = Math.floor(N * part / parts), b = Math.floor(N * (+part + 1) / parts);
const br = await chromium.launch({ ...(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}), headless: false, args: ['--headless=new', '--enable-unsafe-webgpu', '--force_high_performance_gpu', '--no-sandbox'] });
const p = await br.newPage({ viewport: { width: 1080, height: 1350 } });
await p.goto(`http://127.0.0.1:${port}/?t=0`);
await p.waitForFunction('window.__ready', null, { timeout: 40000 });
await p.waitForTimeout(1200);
for (let f = a; f < b; f++) {
  if (fs.existsSync(`${out}/${String(f).padStart(4, '0')}.jpg`)) continue;
  await p.evaluate(([t, c]) => new Promise((r) => { window.__lace.manual(t, c); requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(r))); }), [f / FPS, cam(f / FPS)]);
  await p.screenshot({ path: `${out}/${String(f).padStart(4, '0')}.jpg`, type: 'jpeg', quality: 98 });
}
console.log('frames', a, b);
await br.close();
