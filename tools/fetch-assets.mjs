// Downloads the pre-built scene binary and 4K lossless WebP textures from GitHub Releases into public/.
// Usage: node tools/fetch-assets.mjs [tag]
import fs from 'node:fs';
import path from 'node:path';

const REPO = 'Qwinty/lace-glove-webgpu';
const TAG = process.argv[2] || 'v1.0.0';
const BASE = `https://github.com/${REPO}/releases/download/${TAG}`;

const FILES = [
  ['scene.json', 'public/data/scene.json'],
  ['scene.bin', 'public/data/scene.bin'],
  ['dorsal.webp', 'public/tex/dorsal.webp'],
  ['palmar.webp', 'public/tex/palmar.webp'],
  ['ruffle.webp', 'public/tex/ruffle.webp'],
  ['band.webp', 'public/tex/band.webp'],
  ['skin.webp', 'public/tex/skin.webp'],
];

for (const [asset, dest] of FILES) {
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  if (fs.existsSync(dest) && fs.statSync(dest).size > 0) {
    console.log(`skip ${dest} (already exists)`);
    continue;
  }
  const url = `${BASE}/${asset}`;
  console.log(`downloading ${asset} -> ${dest} ...`);
  const res = await fetch(url, { redirect: 'follow' });
  if (!res.ok) {
    throw new Error(`Failed to download ${url}: HTTP ${res.status}`);
  }
  const buf = Buffer.from(await res.arrayBuffer());
  fs.writeFileSync(dest, buf);
  console.log(`  saved ${(buf.length / 1e6).toFixed(2)} MB`);
}

console.log('All assets ready. Run `npm run dev` or `npm run build && npm start`.');
