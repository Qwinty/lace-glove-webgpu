#!/bin/bash
# cmp.sh : hero details next to the photo at the same scale -> work/z.jpg (fingers, ring) and work/z2.jpg (palm, cuff), plus the measured patches
python work/stat2.py
python - <<'E'
import cv2, numpy as np
a = cv2.imread('work/s/hero.png'); b = cv2.imread('work/hero1080.png')
f = lambda i, x, y, w, h: cv2.resize(i[y:y + h, x:x + w], (1000, 1000 * h // w), interpolation=cv2.INTER_CUBIC)
row = lambda *r: np.hstack([f(a, *r), f(b, *r)])
cv2.imwrite('work/z.jpg', np.vstack([row(470, 150, 320, 240), row(560, 480, 280, 210)]), [1, 92])
cv2.imwrite('work/z2.jpg', np.vstack([row(330, 560, 400, 320), row(180, 850, 440, 350)]), [1, 92])
E
