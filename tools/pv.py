"""Fast clay preview: sphere-traces the implicit hand directly, no meshing and no Blender.
pv.py pose.json out.jpg "az[:el[:zoom[:x_y_z mm]]],..." [width]"""
import sys, json, cv2, numpy as np
sys.path.insert(0, 'tools')
from sdf import *


def trace(hd, az, W=360):
    q = az.split(':')
    A = np.radians(float(q[0]))
    e = np.radians(float(q[1])) if len(q) > 1 else 0
    D = DIST * (float(q[2]) if len(q) > 2 else 1)
    c = np.array([float(v) for v in q[3].split('_')]) if len(q) > 3 else np.zeros(3)
    H_ = int(W * 1.25)
    fwd = -np.array([np.sin(A) * np.cos(e), np.sin(e), np.cos(A) * np.cos(e)])
    r = np.cross(fwd, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, fwd)
    o = c - fwd * D
    f = H_ / 2 / np.tan(np.radians(FOV / 2))
    yy, xx = np.mgrid[0:H_, 0:W]
    d = ((xx + .5 - W / 2) / f)[..., None] * r + ((H_ / 2 - yy - .5) / f)[..., None] * u + fwd
    d = (d / np.linalg.norm(d, axis=2, keepdims=True)).reshape(-1, 3)
    t = np.full(len(d), max(D - 190, 20.))
    live = np.arange(len(d))
    hit = np.zeros(len(d), bool)
    for _ in range(48):
        s = hd(o + d[live] * t[live, None], far=20.)
        t[live] += s * .85
        h = s < .08
        hit[live[h]] = True
        live = live[~h & (t[live] < D + 200)]
        if not len(live):
            break
    im = np.ones((len(d), 3)) * [.47, .5, .52]
    P = o + d[hit] * t[hit, None]
    n = hd.grad(P)
    L = np.array([-.62, .5, .6])
    k = np.clip((n @ L + .35) / 1.35, 0, 1)
    L2 = np.array([.8, .1, -.3])
    k2 = np.clip(n @ L2, 0, 1)
    v = -d[hit]
    hv = L + v
    hv /= np.linalg.norm(hv, axis=1, keepdims=True)
    sp = np.clip((n * hv).sum(1), 0, 1) ** 40
    im[hit] = np.array([.46, .56, .78]) * (k[:, None] * .95 + .12 + k2[:, None] * .25) + sp[:, None] * .15
    im = (np.clip(im, 0, 1) ** (1 / 1.25) * 255).astype(np.uint8).reshape(H_, W, 3)
    if az == '0':
        m = cv2.resize(cv2.imread('work/mask2.png', 0), (W, H_))
        cs, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        im = im.copy()
        cv2.drawContours(im, cs, -1, (0, 255, 255), 1)
    return im


if __name__ == '__main__':
    W = int(sys.argv[4]) if len(sys.argv) > 4 else 360
    rows = []
    for pj in sys.argv[1].split(','):
        hd = Hand(json.load(open(pj)))
        rows.append(np.hstack([trace(hd, a, W) for a in sys.argv[3].split(',')]))
    cv2.imwrite(sys.argv[2], np.vstack(rows), [1, 93])
