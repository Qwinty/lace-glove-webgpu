// node tools/fps.mjs : 12 s of real use (loop running, camera orbiting and zooming), 1080x1350. Prints the GPU load before the run.
import { chromium } from 'playwright';
import { execSync, spawn } from 'node:child_process';
const smi = () => execSync('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader').toString().trim();
const port = 5293;
const before = [];
for (let i = 0; i < 3; i++) { before.push(smi()); await new Promise((r) => setTimeout(r, 700)); }
const srv = spawn(process.execPath, ['node_modules/vite/bin/vite.js', 'preview', '--port', String(port), '--strictPort'], { stdio: 'ignore' });
for (let i = 0; i < 40; i++) { try { await fetch(`http://127.0.0.1:${port}/`); break; } catch { await new Promise((r) => setTimeout(r, 250)); } }
const run = async (extra) => {
  const b = await chromium.launch({ ...(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}), headless: false,
    args: ['--headless=new', '--enable-unsafe-webgpu', '--force_high_performance_gpu', '--no-sandbox', ...extra] });
  const p = await b.newPage({ viewport: { width: 1080, height: 1350 } });
  await p.goto(`http://127.0.0.1:${port}/?ratio=1.28`);      // the scale the page starts with, held: a slow moment must show in the numbers, not in the sharpness
  await p.waitForFunction('window.__ready', null, { timeout: 30000 });
  await p.waitForTimeout(1500);
  await p.evaluate(() => { const L = window.__lace; L.stats.ms = []; L.stats.on = true; });
  await p.mouse.move(540, 700); await p.mouse.down();
  const t0 = Date.now();
  while (Date.now() - t0 < 6000) { const a = (Date.now() - t0) / 1000; await p.mouse.move(540 + 330 * Math.sin(a * 1.1), 700 + 120 * Math.sin(a * 1.7)); await p.waitForTimeout(12); }
  await p.mouse.up();
  for (let i = 0; i < 40; i++) { await p.mouse.wheel(0, i < 24 ? -120 : 120); await p.waitForTimeout(110); }
  const r = await p.evaluate(() => { const L = window.__lace; const m = L.stats.ms.slice(2).sort((a, b) => a - b); const s = m.reduce((a, b) => a + b, 0);
    return { gpu: L.info(), frames: m.length, fps: +(1000 * m.length / s).toFixed(1), p95ms: +m[Math.floor(m.length * .95)].toFixed(2), p99ms: +m[Math.floor(m.length * .99)].toFixed(2), ratio: L.renderer.getPixelRatio() }; });
  await b.close();
  return r;
};
console.log('GPU load before:', before.join(' | '));
console.log('vsync  ', JSON.stringify(await run([])));
console.log('uncapped', JSON.stringify(await run(['--disable-gpu-vsync', '--disable-frame-rate-limit'])));
srv.kill();
