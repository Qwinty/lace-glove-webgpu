// node tools/shot.mjs <outdir> <spec> [spec...]   spec = name=view@t  or  name=az:el:d:x_y_z@t ; env PORT, W, H
import { chromium } from 'playwright';
import fs from 'node:fs';
const [out, ...specs] = process.argv.slice(2);
// without PORT a dev server lives only as long as this script
const srv = process.env.PORT ? null : await (await (await import('vite')).createServer({ server: { port: 5291, strictPort: true }, logLevel: 'error' })).listen();
const port = process.env.PORT || 5291, W = +(process.env.W || 1080), H = +(process.env.H || 1350);
fs.mkdirSync(out, { recursive: true });
const b = await chromium.launch({ ...(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}), headless: false, args: ['--headless=new', '--enable-unsafe-webgpu', '--force_high_performance_gpu', '--no-sandbox'] });
const p = await b.newPage({ viewport: { width: W, height: H } });
const errs = [];
p.on('console', (m) => { if (['error', 'warning'].includes(m.type())) errs.push(m.text().slice(0, 900)); });
p.on('pageerror', (e) => errs.push(String(e).slice(0, 900)));
await p.goto(`http://127.0.0.1:${port}/?t=0`);
try {
  await p.waitForFunction('window.__ready', null, { timeout: 30000 });
  console.log(await p.evaluate(() => window.__lace.info()));
  if (process.env.BARE) await p.evaluate(() => window.__lace.bare());
  await p.waitForTimeout(1200);
  for (const s of specs) {
    const [name, rest] = s.split('='), [v, t] = rest.split('@');
    await p.evaluate(([v, t]) => {
      const L = window.__lace;
      if (v.includes(':')) { const [az, el, d, at] = v.split(':'); L.manual(t, { az: +az, el: +el, d: +d, at: (at || '0_0_0').split('_').map(Number) }); }
      else { L.setView(v); L.manual(t, null); }
    }, [v, +(t || 0)]);
    await p.waitForTimeout(160);
    await p.screenshot({ path: `${out}/${name}.png` });
  }
} catch (e) { console.log('FAIL', String(e).slice(0, 300)); }
if (errs.length) console.log([...new Set(errs)].slice(0, 4).join('\n---\n'));
await b.close();
if (srv) await srv.close();
process.exit(0);
