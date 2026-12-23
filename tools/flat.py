"""flat.py : a 22 mm swatch of the lace on plain skin colour, next to the macro photo at the same scale -> work/flat.jpg"""
import sys
sys.path.insert(0, 'tools')
import numpy as np, cv2
from scipy.ndimage import gaussian_filter
import lace
W = 23.
ppm = 20.
L = lace.Lace(W, W, int(sys.argv[1]) if len(sys.argv) > 1 else 3)
L.vine((3, 0), (0, 12), 2)
L.vine((10, 12), (23, 22), 2, trim=(6, 0))
L.flower((9.5, 10), 9.4, .3, 8)
lace.seam(L, np.array([[16, 0], [19.5, 12], [23, 19]]), .9, False)
n = int(W * ppm)
cov, hei, kind = L.render(ppm, n, n)
h = gaussian_filter(hei, .7)
gx, gy = np.gradient(h, axis=1) * ppm, np.gradient(h, axis=0) * ppm
nn = np.sqrt(1 + gx ** 2 + gy ** 2)
gx, gy = gx * .34, gy * .34
nn = np.sqrt(1 + gx ** 2 + gy ** 2)
lam = np.clip(((-gx * .40 - gy * .30 + .85) / nn + .8) / 1.7, 0, 1)
occ = .90 + .10 * np.clip((h - .02) / .16, 0, 1)
skin = np.array([150, 170, 215.])
sh = gaussian_filter(np.roll(cov, (4, 3), (0, 1)), 3)
a = cov[..., None]
im = skin * (1 - .12 * sh[..., None]) * (1 - a) + np.array([238, 236, 242.]) * (lam * 1.05 * occ)[..., None] * a
im = cv2.resize(np.clip(im, 0, 255).astype(np.uint8), (900, 900), interpolation=cv2.INTER_CUBIC)
ph = cv2.imread('refs/06-macro-lace.jpg')[1190:1752, 720:1282]
cv2.imwrite('work/flat.jpg', np.hstack([cv2.resize(ph, (900, 900), interpolation=cv2.INTER_CUBIC), im]), [1, 93])
