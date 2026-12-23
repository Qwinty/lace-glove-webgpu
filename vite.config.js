import fs from 'node:fs';

const assetSizes = () => {
  const out = {};
  for (const rel of ['data/scene.json', 'data/scene.bin', 'tex/dorsal.webp', 'tex/palmar.webp', 'tex/ruffle.webp', 'tex/band.webp', 'tex/skin.webp']) {
    try { out[rel] = fs.statSync('public/' + rel).size; } catch { out[rel] = 0; }
  }
  return out;
};

export default () => ({
  base: './',
  define: { __ASSET_SIZES__: JSON.stringify(assetSizes()) },
  build: { target: 'esnext', chunkSizeWarningLimit: 3000 },
  server: { host: '127.0.0.1', watch: { ignored: ['**/work/**', '**/out/**', '**/refs/**', '**/tools/**'] } },
  preview: { host: '127.0.0.1' },
});
