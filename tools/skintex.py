"""Tiling skin relief, 26 mm square: fine crossing furrows between small plateaus, pores, vellus grain. RG normal, B height."""
import numpy as np, cv2, os
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
N = 1024
rng = np.random.default_rng(5)
yy, xx = np.mgrid[0:N, 0:N] / N


def cells(n, ax, seed):
    r = np.random.default_rng(seed)
    p = r.random((n, 2))
    P = np.concatenate([p + [i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    wx = xx + .010 * np.sin(2 * np.pi * (2 * yy + r.random())) + .006 * np.sin(2 * np.pi * (5 * xx + 3 * yy))
    d, _ = cKDTree(P * [1, ax]).query(np.stack([wx.ravel(), yy.ravel() * ax], 1), k=2, workers=4)
    return (d[:, 1] - d[:, 0]).reshape(N, N) * n ** .5


a = cells(1100, 1.5, 1)
b = cells(4200, .8, 2)
h = np.clip(a / .28, 0, 1) ** .6 * .62 + np.clip(b / .3, 0, 1) ** .7 * .30
pores = np.zeros((N, N))
for x, y in rng.random((420, 2)) * N:
    pores[int(y), int(x)] = 1
h -= gaussian_filter(pores, 2.4, mode='wrap') * 22 * .55
h += gaussian_filter(rng.normal(size=(N, N)), 1.0, mode='wrap') * .22
h += gaussian_filter(rng.normal(size=(N, N)), 22, mode='wrap') * 5
h = gaussian_filter(h, .8, mode='wrap')
gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 2.2
gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 2.2
q = lambda v: np.clip(v * 255, 0, 255).astype(np.uint8)
h = (h - h.mean()) / h.std() * .16 + .5
os.makedirs('public/tex', exist_ok=True)
cv2.imwrite('public/tex/skin.png', np.dstack([q(h), q(.5 - gy * .5), q(.5 - gx * .5)]))
