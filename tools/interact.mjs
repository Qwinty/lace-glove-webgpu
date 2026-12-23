// real pointer, wheel and touch input on the production build: PORT=5292 node tools/interact.mjs <outdir>
import { chromium } from 'playwright';
import fs from 'node:fs';
const out = process.argv[2]; fs.mkdirSync(out, { recursive: true });
const b = await chromium.launch({ ...(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}), headless: false, args: ['--headless=new', '--enable-unsafe-webgpu', '--force_high_performance_gpu', '--no-sandbox'] });
const state = (p) => p.evaluate(() => { const L = window.__lace, c = L.camera.position, t = L.controls.target; const d = c.clone().sub(t); return { dist: +d.length().toFixed(0), az: +(Math.atan2(d.x, d.z) * 180 / Math.PI).toFixed(0), el: +(Math.asin(d.y / d.length()) * 180 / Math.PI).toFixed(0), target: t.toArray().map((v) => +v.toFixed(0)), touched: document.body.classList.contains('touched') }; });
const outside = [], errs = [];
async function page(ctx) {
  const p = await ctx.newPage();
  p.on('request', (r) => { if (!/^(http:\/\/127\.0\.0\.1|data:|blob:)/.test(r.url())) outside.push(r.url()); });
  p.on('pageerror', (e) => errs.push(String(e))); p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  await p.goto(`http://127.0.0.1:${process.env.PORT || 5292}/`);
  await p.waitForFunction('window.__ready', null, { timeout: 30000 }); await p.waitForTimeout(1500);
  return p;
}
const shot = (p, n) => p.screenshot({ path: `${out}/${n}.jpg`, quality: 92, type: 'jpeg' });
const drag = async (p, x0, y0, x1, y1) => { await p.mouse.move(x0, y0); await p.mouse.down(); await p.mouse.move(x1, y1, { steps: 12 }); await p.mouse.up(); await p.waitForTimeout(900); };
const desk = await page(await b.newContext({ viewport: { width: 1080, height: 1350 } }));
console.log('start      ', JSON.stringify(await state(desk)));
await shot(desk, 'start');
await desk.mouse.move(822, 565);
for (let i = 0; i < 26; i++) { await desk.mouse.wheel(0, -120); await desk.waitForTimeout(40); }
await desk.waitForTimeout(900); console.log('wheel in   ', JSON.stringify(await state(desk)));
await shot(desk, 'wheel-in');
await drag(desk, 500, 700, 250, 640); console.log('drag       ', JSON.stringify(await state(desk)));
await drag(desk, 500, 700, 500, 1340); console.log('drag limit ', JSON.stringify(await state(desk)));
for (let i = 0; i < 40; i++) { await desk.mouse.wheel(0, 120); await desk.waitForTimeout(30); }
await desk.waitForTimeout(900); console.log('wheel out  ', JSON.stringify(await state(desk)));
await shot(desk, 'wheel-out');
await desk.close();
const phone = await page(await b.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true }));
await shot(phone, 'phone');
const cdp = await phone.context().newCDPSession(phone);
const touch = (type, pts) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: pts.map(([x, y], id) => ({ x, y, id })) });
console.log('phone start', JSON.stringify(await state(phone)));
await touch('touchStart', [[200, 420]]);
for (let i = 1; i <= 12; i++) { await touch('touchMove', [[200 - i * 9, 420]]); await phone.waitForTimeout(16); }
await touch('touchEnd', []); await phone.waitForTimeout(800);
console.log('one finger ', JSON.stringify(await state(phone)));
await touch('touchStart', [[180, 400], [220, 400]]);
for (let i = 1; i <= 20; i++) { await touch('touchMove', [[180 - i * 6, 400], [220 + i * 6, 400]]); await phone.waitForTimeout(16); }
await touch('touchEnd', []); await phone.waitForTimeout(800);
console.log('pinch      ', JSON.stringify(await state(phone)));
await shot(phone, 'phone-pinch');
console.log('requests outside this machine:', outside.length, ' errors:', errs.length, errs.slice(0, 3));
await b.close();
