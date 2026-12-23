"""Baroque pearl ring as an implicit model. Local frame: x across the finger, y along it, z away from the finger (top)."""
import sys
sys.path.insert(0, 'tools')
import numpy as np
from mesh import *
from sdf import smin
R = 9.75                                           # centre line of the shank
ZC = -1.2                                          # finger section is deeper on the palm side
ZR = ZC + R + 1.7                                  # height of the rim
PC = np.array([0, 0, ZR + 2.1])                    # pearl centre
PS = np.array([6.7, 8.25, 5.6])


def pearl_dir(d):
    """radius multiplier over direction: two swellings, a waist, a cluster of dimples and growth ripples in the upper half"""
    x, y, z = d.T
    g = lambda c, w: np.exp(-((d - np.array(c) / np.linalg.norm(c)) ** 2).sum(1) / w ** 2)
    r = 1 - .150 * np.exp(-((y - .20 - .16 * x + .10 * np.sin(4 * x)) / .15) ** 2) * (.45 + .55 * z)
    r += .070 * g([-.50, .72, .6], .36) + .065 * g([.50, .74, .55], .30) + .045 * g([.05, .95, .4], .3) + .055 * g([.55, .30, .75], .24)
    r -= .070 * g([.04, .60, .8], .15) + .055 * g([-.34, .36, .87], .12) + .060 * g([.30, .50, .85], .10) + .045 * g([-.12, .82, .6], .11) + .04 * g([-.62, .22, .75], .14)
    r += .065 * g([.15, -.40, .8], .50) - .055 * g([-.30, -.62, .72], .16) - .045 * g([.48, -.60, .64], .14) - .030 * g([.62, -.10, .75], .17) - .022 * g([-.55, -.35, .75], .2)
    rg = np.random.default_rng(12)
    for _ in range(24):                             # small dimples and pimples, crowded towards the upper end
        c = np.array([rg.uniform(-.75, .75), rg.uniform(-.55, .85) if rg.random() < .35 else rg.uniform(.10, .85), rg.uniform(.45, .95)])
        w_ = rg.uniform(.065, .150)
        r += (-1 if rg.random() < .68 else .7) * rg.uniform(.12, .24) * w_ * g(c, w_)
    r += .006 * np.sin(17 * y + 7 * x + 2 * np.sin(5 * x)) * np.exp(-((y - .38) / .34) ** 2) + .012 * np.sin(6 * x + 1) * np.sin(7 * y - 2 * z)
    return np.where(z < 0, r * (1 + .30 * z), r)


def pearl(n=5):
    # subdivided octahedron
    V = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    F = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    for _ in range(n + 1):
        E = edges_of(F)
        mid = {tuple(e): len(V) + i for i, e in enumerate(E.tolist())}
        m = V[E].mean(1)
        V = np.concatenate([V, m / np.linalg.norm(m, axis=1, keepdims=True)])
        g = lambda a, b: mid[(a, b) if a < b else (b, a)]
        F = np.array([t for a, b, c in F.tolist() for t in ([a, g(a, b), g(c, a)], [b, g(b, c), g(a, b)], [c, g(c, a), g(b, c)], [g(a, b), g(b, c), g(c, a)])])
    return PC + V * PS * pearl_dir(V)[:, None], F


def on_pearl(az, el, off):
    d = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
    q = d * PS
    n = d / PS
    n /= np.linalg.norm(n)
    k = pearl_dir((d / np.linalg.norm(d))[None])[0]
    return PC + q * k + n * off


def tube(p, pts, rad, k=.0):
    d = np.full(len(p), 1e3)
    for a, b, ra, rb in zip(pts[:-1], pts[1:], rad[:-1], rad[1:]):
        ba = b - a
        h = np.clip((p - a) @ ba / (ba @ ba), 0, 1)
        d = np.minimum(d, np.linalg.norm(p - a - h[:, None] * ba, axis=1) - (ra * (1 - h) + rb * h))
    return d


def spline(P, n=14):
    from scipy.interpolate import CubicSpline
    P = np.array(P, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n)
    return CubicSpline(s, P, bc_type='natural')(t)


az = np.radians([90, 28, -32, -88, -148, 146])
def rim(t):
    c = on_pearl(t, -.30 + .07 * np.sin(3 * t + .5), .42)
    return np.array([c[0], c[1], c[2]])


rim_pts = np.array([rim(t) for t in np.linspace(0, 2 * np.pi, 49)])
prongs = []
for i, t in enumerate(az):
    e = [0, .06, -.04, .05, 0, -.05][i]
    prongs.append((spline([rim(t) * [.9, .9, 1] + [0, 0, -.9], on_pearl(t, -.02, .80), on_pearl(t, .20 + e * .5, .62), on_pearl(t, .50 + e, .34)]), np.interp(np.linspace(0, 1, 14), [0, .45, .85, 1], [1.10, .90, .62, .56])))
sup = [(spline([rim(t), [2.2 * np.cos(t), 3.2 * np.sin(t), ZC + R - .1]], 4), np.full(4, .7)) for t in az[[0, 3]]]


RX = 7.25                                          # half width of the shank across the finger


def PCH(x, a, b):
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(a, b, extrapolate=False)(np.clip(x, a[0], a[-1]))


def gold(p):
    x, y, z = p.T
    q_ = np.clip((ZR - 2.0 - z) / 9., 0, 1)
    x = x * (1 + (R / RX - 1) * q_ * q_ * (3 - 2 * q_))
    zz = z - ZC
    ang = np.arctan2(np.abs(x), zz)                # 0 at the top, pi under the finger
    rr = np.hypot(x, zz)
    s = np.clip((np.radians(74) - ang) / np.radians(50), 0, 1)
    s = .35 * s * s * (3 - 2 * s) + .65 * s        # nearly straight arms, as in a sawn and filed split shank
    c = 3.55 * s                                    # the shank splits into two arms
    hw = PCH(ang, [0, .5, .85, 1.2, 1.7, 2.3, np.pi], [.92, 1.00, 1.20, 1.62, 1.42, 1.12, 1.02])
    ht = PCH(ang, [0, .5, .9, 1.45, 2.2, np.pi], [1.0, 1.1, 1.15, 1.0, .92, .90])
    Rk = R + PCH(ang, [0, .34, .6, .95, 1.35, 1.9], [3.0, 2.95, 2.3, 1.15, .32, 0])
    a = (rr - Rk) / ht
    b = np.abs(np.abs(y) - c) / hw
    b2 = np.abs(y) / (hw + c)
    b = np.where(c < hw * .8, np.minimum(b, b2), b)
    k = (np.abs(a) ** 2.9 + b ** 2.9) ** (1 / 2.9)
    d = (k - 1) * np.minimum(ht, hw) * .85
    d = np.where(ang < .42, np.maximum(d, (.42 - ang) * rr), d)
    d = smin(d, tube(p, rim_pts, np.full(49, .74)), 1.1)
    for q, r in prongs:
        d = smin(d, tube(p, q, r), .8)
        d = smin(d, np.linalg.norm(p - q[-1], axis=1) - .72, .25)
    for q, r in sup:
        d = smin(d, tube(p, q, r), .8)
    return d


if __name__ == '__main__':
    def grad(p, h=.02):
        e = np.eye(3) * h
        g = np.stack([gold(p + e[i]) - gold(p - e[i]) for i in range(3)], 1)
        return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)
    V, F = polygonize(gold, [-13, -12, ZC - 13], [13, 12, ZR + 10], .24)
    V, F = collapse_short(V, F, .12, 4)
    F = orient(V, F, grad)
    A = adj(F, len(V))
    for _ in range(6):
        L = A @ V - V
        n = vnorm(V, F)
        V = V + .5 * (L - n * (L * n).sum(1, keepdims=True))
        V = V - vnorm(V, F) * np.clip(gold(V), -.15, .15)[:, None]
    for _ in range(1):                              # polish: hand-finished metal has no razor edges
        V = V + .45 * (A @ V - V)
    PV, PF = pearl()
    print('gold', len(V), len(F), 'pearl', len(PV), len(PF))
    NV = grad(V, .06)
    for _ in range(16):
        NV = NV + .5 * (A @ NV - NV)
    np.savez('work/ring.npz', V=V, F=F, NV=NV / np.linalg.norm(NV, axis=1, keepdims=True), PV=PV, PF=PF)
    Q = np.array([1, 0, 0, 0, 0, -1, 0, 1, 0]).reshape(3, 3)
    np.savez('work/ringview.npz', V=PV * 9 - [0, 0, 70], F=PF, V4=V * 9 - [0, 0, 70], F4=F)
