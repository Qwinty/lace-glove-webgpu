"""Spare cloth at the root of the little finger: rolls of net that stand up from the glove, lean over and turn back under themselves.
Every roll is a strip of its own, tied to the glove vertices below it, so it follows the hand; it rises when the little finger bends."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from mesh import vnorm

# centre lines in the hero view (px at 1080 wide), height and width in mm; the cloth leans to the left of the direction of travel
ROLLS = [([(648, 652), (642, 672), (650, 696), (672, 716)], 2.1, 2.0),
         ([(640, 658), (629, 692), (637, 728), (668, 754)], 2.6, 2.6),
         ([(622, 710), (615, 742), (626, 772), (646, 788)], 1.7, 2.2)]
NU, NV = 56, 18
# cross-section: across (mm of width, + = the side it leans to) and up; the last third lies under the overhang
SEC = np.array([(-1.55, -.04), (-1.15, .10), (-.70, .42), (-.25, .82), (.12, 1.0), (.48, .93), (.70, .68), (.66, .40), (.44, .16), (.22, -.03)])


def project(V):
    z = 750.7 - V[:, 2]
    k = 675 / np.tan(np.radians(10))
    return np.column_stack([540 + V[:, 0] / z * k, 675 - V[:, 1] / z * k])


def build(G, F, g, used, U, uvsize):
    """G (K,N,3) glove, F its faces, g (K,) strength of the folds, used/U pattern coordinates of the palm piece (0..1)"""
    n0 = vnorm(G[0].astype(float), F)
    px = project(G[0])
    isp = np.zeros(len(px), bool)
    isp[used] = True
    uv = np.zeros((len(px), 2))
    uv[used] = U
    front = np.where(isp & (n0[:, 2] > .12))[0]
    tree = cKDTree(px[front])
    t_ = np.linspace(0, 1, len(SEC))
    sec = CubicSpline(t_, SEC)(np.linspace(0, 1, NV))
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(sec, axis=0), axis=1))])
    rng = np.random.default_rng(4)
    P, FF, UV, B, S = [[] for _ in G], [], [], [], []
    off = 0
    nrm = [vnorm(q.astype(float), F) for q in G]
    for pts, h, w in ROLLS:
        c = CubicSpline(np.arange(len(pts)), np.array(pts, float))(np.linspace(0, len(pts) - 1, NU))
        d, j = tree.query(c, k=24)
        z = G[0][front[j], 2]
        ok = (d < d[:, :1] + 9) & (z > np.max(np.where(d < d[:, :1] + 9, z, -1e9), 1, keepdims=True) - 5)
        ww = np.where(ok, np.exp(-(d / 5.) ** 2), 0) + 1e-9
        ww /= ww.sum(1, keepdims=True)
        vid = front[j]
        a = np.linspace(0, 1, NU)
        taper = np.clip(np.sin(np.pi * a), 0, 1) ** .62 * (lambda t: t * t * (3 - 2 * t))(np.clip(a / .45, 0, 1))        # rises slowly out of the glove at the root of the finger
        wob = gaussian_filter1d(rng.normal(size=NU), 5) * 1.6
        hh, wd = h * taper * (1 + .5 * wob), w * (.35 + .65 * taper) * (1 + .3 * wob[::-1])
        lean = .9 + .25 * np.sin(5 * a + rng.uniform(0, 6))
        mean = lambda q: gaussian_filter1d((q[vid] * ww[..., None]).sum(1), 2.2, axis=0, mode='nearest')

        def frame(k):
            c3, n = mean(G[k]), mean(nrm[k])
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            t = np.gradient(c3, axis=0)
            t -= n * (t * n).sum(1, keepdims=True)
            t /= np.linalg.norm(t, axis=1, keepdims=True)
            return c3, n, np.cross(t, n)                       # to the left of the way the line runs, seen from outside
        c3, n, l = frame(0)
        step = project(c3 + l) - project(c3)                     # leaning side must be the outer one: left or below in the hero view
        sg = np.sign((step * [-1, .6]).sum(1).mean())
        base = mean(uv)                                          # pattern below the line, and which way is across in the pattern
        J = np.zeros((NU, 2, 2))
        for i in range(NU):
            m = np.unique(vid[max(i - 2, 0):i + 3])
            A = np.column_stack([(G[0][m] - c3[i]) @ (l[i] * sg), (G[0][m] - c3[i]) @ np.gradient(c3, axis=0)[i] / np.linalg.norm(np.gradient(c3, axis=0)[i]), np.ones(len(m))])
            J[i] = np.linalg.lstsq(A, uv[m], rcond=None)[0][:2]
        ac = gaussian_filter1d(J[:, 0], 4, axis=0, mode='nearest')
        ac /= np.linalg.norm(ac, axis=1, keepdims=True) * uvsize
        for k in range(len(G)):
            c3, n, l = frame(k)
            l = l * sg
            f = g[k] ** .8
            for i in range(NU):
                P[k].append(c3[i] + l[i] * (sec[:, :1] * [[1, 1, 1]] * wd[i] * np.where(sec[:, :1] > 0, lean[i], 1)) + n[i] * (sec[:, 1:] * hh[i] * f + .10))
        UV.append((base[:, None] + ac[:, None] * ((arc - arc[np.argmin(np.abs(sec[:, 0]))])[None, :, None] * wd[:, None, None])).reshape(-1, 2))
        B.append(np.repeat(vid[np.arange(NU), np.argmax(ww, 1)], NV))
        v = np.linspace(0, 1, NV)
        prof = np.interp(v, [0, .22, .42, .56, .68, .80, 1], [.72, .66, 1.05, 1.42, .96, .42, .26])
        S.append((1 + (prof[None] - 1) * taper[:, None]).ravel())
        q = np.arange(NU * NV).reshape(NU, NV) + off
        x, y, z_, o = q[:-1, :-1].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel(), q[:-1, 1:].ravel()
        f_ = np.concatenate([np.stack([x, y, z_], 1), np.stack([x, z_, o], 1)])
        FF.append(f_)
        off += NU * NV
        print('roll', 'px miss', d[:, 0].max().round(1), 'z', c3[::14, 2].round(0), 'side', sg)
    P = np.stack([np.concatenate(p).reshape(-1, 3) for p in P])
    FF = np.concatenate(FF)
    nn = vnorm(P[0].astype(float), FF)                           # crowns look at the camera
    if (nn[:, 2] * np.concatenate(S)).sum() < 0:
        FF = FF[:, [0, 2, 1]]
    return P, FF, np.concatenate(UV), np.concatenate(B), np.concatenate(S)
