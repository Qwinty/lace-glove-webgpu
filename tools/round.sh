#!/bin/bash
# round.sh <n> : every capture a critic round needs, from the production build, as JPEG quality 95
N=$1; O=out/rounds/$N; rm -rf "$O"; mkdir -p "$O"
npx vite build > work/build.log 2>&1 || { tail -n 20 work/build.log; exit 1; }
node node_modules/vite/bin/vite.js preview --port 5292 --strictPort > work/preview.log 2>&1 & SRV=$!
for i in $(seq 40); do curl -s -o /dev/null http://127.0.0.1:5292/ && break; sleep .25; done
export PORT=5292
timeout 110 node tools/shot.mjs "$O" view-1-hero=hero view-2-orbit=orbit view-3-back=back view-4-thumb=thumb view-5-ring=ring view-6-lace=lace view-7-cuff=cuff \
  free-1=60:12:700@2.2 free-2=-62:-8:720@6.1 free-3=95:18:300:20_10_0@4 free-4=-25:-14:260:-20_30_30@8 free-5=200:10:520:0_0_0@3 nails-1=100:12:230:55_66_20@2 nails-2=165:8:230:-15_55_0@3 \
  loop-0=hero@0 loop-1=hero@1.25 loop-2=hero@2.5 loop-3=hero@3.75 loop-4=hero@5 loop-5=hero@6.25 loop-6=hero@7.5 loop-7=hero@8.75 loop-8-seam=hero@9.97 \
  fast-0=hero@8.80 fast-1=hero@8.85 fast-2=hero@8.90 fast-3=hero@8.95 fast-4=hero@9.00 fast-5=hero@9.05 \
  sway-0=cuff@8.70 sway-1=cuff@8.85 sway-2=cuff@9.00 sway-3=cuff@9.15 sway-4=cuff@9.30 sway-5=cuff@9.45 | grep -v powerPref
python - "$O" <<'EOF'
import cv2, glob, os, sys, numpy as np
o = sys.argv[1]
for f in glob.glob(o + '/*.png'):
    cv2.imwrite(f[:-3] + 'jpg', cv2.imread(f), [1, 95]); os.remove(f)
cv2.imwrite(o + '/hero-vs-photo.jpg', np.hstack([cv2.imread(o + '/view-1-hero.jpg'), cv2.imread('work/hero1080.png')]), [1, 95])
g = [cv2.resize(cv2.imread(f'{o}/loop-{i}.jpg'), (540, 675), interpolation=cv2.INTER_AREA) for i in range(8)]
cv2.imwrite(o + '/loop-sheet.jpg', np.vstack([np.hstack(g[:4]), np.hstack(g[4:])]), [1, 93])
EOF
kill $SRV
ls "$O" | wc -l
