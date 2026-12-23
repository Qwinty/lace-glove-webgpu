"""Implicit surface of the hand, written from anatomy: tapered cross-section chains blended together.
Units mm, hero camera space."""
import numpy as np
from numba import njit, prange
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro, Slerp
from rig import *


def ip(tab, t):
    a = np.array(tab, float)
    return PchipInterpolator(a[:, 0], a[:, 1:], axis=0, extrapolate=True)(t)


#        t     w    dors  palm      (joint units -1=wrist 0=MCP 1=PIP 2=DIP 3=tip; half sizes, mm)
FP = [[-1, 9, 8, 9], [-.35, 8.8, 8.0, 9.4], [-.12, 9.0, 8.9, 10], [0, 9.0, 8.9, 9.6], [.2, 8.6, 7.8, 9.9], [.45, 7.95, 7.0, 9.3], [.72, 7.62, 6.75, 8.7],
      [.9, 7.98, 7.45, 8.1], [1.0, 8.12, 7.85, 7.9], [1.12, 7.88, 7.35, 7.9], [1.35, 7.32, 6.40, 8.0], [1.6, 7.08, 6.10, 7.8],
      [1.85, 7.05, 6.25, 7.3], [2.0, 7.12, 6.45, 7.0], [2.15, 6.88, 5.85, 7.3], [2.4, 6.45, 5.05, 7.1], [2.6, 5.85, 4.4, 6.3], [2.74, 5.3, 3.95, 5.4]]
TP = [[-.1, 9.5, 9, 11], [.15, 11, 9.5, 13], [.5, 11.3, 9, 14.6], [.8, 10.5, 8.8, 12.4], [1, 10.4, 9.4, 10.8], [1.25, 9.2, 8.0, 10.4],
      [1.6, 8.5, 7.1, 9.8], [1.85, 9.1, 7.6, 8.5], [2, 9.3, 7.7, 8.2], [2.25, 9.15, 6.4, 9.3], [2.5, 8.3, 5.3, 8.5], [2.74, 6.9, 4.35, 6.4]]
SC = {'index': [1.0, 1.0], 'middle': [1.02, 1.03], 'ring': [.98, 1.02], 'pinky': [.87, .91], 'thumb': [.96, .98]}


def smooth_chain(frames, lens, prof, sc, end, n=26, bend=7., t0=0., shift=0):
    """frames: list of (R,o,L) -> samples along a curve with rounded joints: position, frame, (w,dorsal,palmar)"""
    tot = np.concatenate([[0], np.cumsum(lens)])
    ts = np.linspace(t0, end, int(n * len(lens)))
    arc = np.interp(ts, np.arange(len(lens) + 1), tot)
    ka = [-1e3]
    kr = [frames[0][0]]
    for i in range(1, len(lens)):
        ka += [tot[i] - bend, tot[i] + bend]
        kr += [frames[i - 1][0], frames[i][0]]
    ka += [1e3]
    kr += [frames[-1][0]]
    S = Slerp(ka, Ro.from_matrix(np.array(kr)))
    fine = np.linspace(arc[0], arc[-1], 800)
    d = S(fine).as_matrix()[:, :, 1]
    pos = np.concatenate([[np.zeros(3)], np.cumsum((d[1:] + d[:-1]) / 2 * np.diff(fine)[:, None], 0)]) 
    seg = np.clip(np.searchsorted(tot, fine, side='right') - 1, 0, len(lens) - 1)
    bone = np.stack([frames[i][1] + frames[i][0][:, 1] * (a - tot[i]) for i, a in zip(seg, fine)])
    pos = pos + gaussian_filter1d(bone - pos, 60, axis=0, mode='nearest')
    C = np.stack([np.interp(arc, fine, pos[:, k]) for k in range(3)], 1)
    H = ip(prof, ts - shift) * np.array([sc[0], sc[1], sc[1]])
    return C, S(arc).as_matrix(), H, ts


@njit(fastmath=True, cache=True)
def _chain1(p0, p1, p2, C, R, H, M, cap, n):
    best = 1e18
    j0 = 0
    st = 6
    for j in range(0, M, st):
        d = (p0 - C[j, 0]) ** 2 + (p1 - C[j, 1]) ** 2 + (p2 - C[j, 2]) ** 2
        if d < best:
            best = d
            j0 = j
    best = 1e18
    bj = 0
    bs = 0.
    for j in range(max(0, j0 - st), min(M - 1, j0 + st)):
        ax = C[j + 1, 0] - C[j, 0]
        ay = C[j + 1, 1] - C[j, 1]
        az = C[j + 1, 2] - C[j, 2]
        qx = p0 - C[j, 0]
        qy = p1 - C[j, 1]
        qz = p2 - C[j, 2]
        s = (qx * ax + qy * ay + qz * az) / (ax * ax + ay * ay + az * az)
        s = min(1., max(0., s))
        d = (qx - s * ax) ** 2 + (qy - s * ay) ** 2 + (qz - s * az) ** 2
        if d < best:
            best = d
            bj = j
            bs = s
    j = bj
    s = bs
    u = 0.
    l = 0.
    v = 0.
    for k in range(3):
        q = (p0, p1, p2)[k] - (C[j, k] * (1 - s) + C[j + 1, k] * s)
        u += q * (R[j, k, 0] * (1 - s) + R[j + 1, k, 0] * s)
        l += q * (R[j, k, 1] * (1 - s) + R[j + 1, k, 1] * s)
        v += q * (R[j, k, 2] * (1 - s) + R[j + 1, k, 2] * s)
    w = H[j, 0] * (1 - s) + H[j + 1, 0] * s
    hd = H[j, 1] * (1 - s) + H[j + 1, 1] * s
    hp = H[j, 2] * (1 - s) + H[j + 1, 2] * s
    k_ = .5 + .5 * np.tanh(v / 2.5)
    h = hd * k_ + hp * (1 - k_)
    rho = (abs(u / w) ** n + abs(v / h) ** n) ** (1 / n)
    r2 = u * u + v * v
    if (j == M - 2 and s >= 1.) or (j == 0 and s <= 0.):
        rho = (rho ** 2 + (l / cap) ** 2) ** .5
        r2 += l * l
    d = r2 ** .5 * (1 - 1 / rho) if rho > 1 else (rho - 1) * min(w, h)
    return d, j + s, u, v


@njit(parallel=True, fastmath=True, cache=True)
def chain_eval(p, C, R, H, cap, n):
    N = len(p)
    out = np.empty(N)
    tt = np.empty(N)
    uv = np.empty((N, 2))
    for i in prange(N):
        out[i], tt[i], uv[i, 0], uv[i, 1] = _chain1(p[i, 0], p[i, 1], p[i, 2], C, R, H, len(C), cap, n)
    return out, tt, uv


@njit(fastmath=True, cache=True)
def _sm(a, b, k):
    h = max(k - abs(a - b), 0.) / k
    return min(a, b) - h * h * h * k / 6


@njit(parallel=True, fastmath=True, cache=True)
def field(p, C, R, H, M, cap, ex, bc, br, pc, pR, pr, pk, wa, wb, wm, wr, np0, out, far):
    """chains 0-3 fingers, 4 thumb, 5-8 metacarpals, 9 forearm. out[:,0]=skin 1=palm 2=web 3..7=digits"""
    for i in prange(len(p)):
        x, y, z = p[i]
        d = np.empty(10)
        for c in range(10):
            b = ((x - bc[c, 0]) ** 2 + (y - bc[c, 1]) ** 2 + (z - bc[c, 2]) ** 2) ** .5 - br[c]
            d[c] = b if b > far else _chain1(x, y, z, C[c], R[c], H[c], M[c], cap[c], ex[c])[0]
        palm = _sm(_sm(_sm(d[5], d[6], 9.), d[7], 9.), d[8], 9.)
        for k in range(len(pc)):
            if k == np0:
                palm = _sm(palm, d[9], 18.)
            k0 = 0.
            k1 = 0.
            for a in range(3):
                q = ((x - pc[k, 0]) * pR[k, 0, a] + (y - pc[k, 1]) * pR[k, 1, a] + (z - pc[k, 2]) * pR[k, 2, a]) / pr[k, a]
                k0 += q * q
                k1 += (q / pr[k, a]) ** 2
            k0 = k0 ** .5
            palm = _sm(palm, k0 * (k0 - 1) / (k1 ** .5 + 1e-9), pk[k])
        w = 1e3
        for k in range(len(wa)):
            for g in range(2):
                u0, u1 = (wa[k], wm[k]) if g == 0 else (wm[k], wb[k])
                bx, by, bz = u1[0] - u0[0], u1[1] - u0[1], u1[2] - u0[2]
                h = ((x - u0[0]) * bx + (y - u0[1]) * by + (z - u0[2]) * bz) / (bx * bx + by * by + bz * bz)
                h = min(1., max(0., h))
                e = ((x - u0[0] - h * bx) ** 2 + (y - u0[1] - h * by) ** 2 + (z - u0[2] - h * bz) ** 2) ** .5 - wr[k]
                w = _sm(w, e, 8.)
        s = _sm(palm, _sm(d[4], w, 9.), 12.)
        for c in range(4):
            s = min(s, _sm(palm, d[c], 8.))
        for c in range(3):
            s = min(s, _sm(max(d[c], palm - 5.), max(d[c + 1], palm - 5.), 4.))
        s = _sm(s, _sm(palm, _sm(d[0], w, 6.), 8.), 1.)
        out[i, 0] = s
        out[i, 1] = palm
        out[i, 2] = w
        for c in range(5):
            out[i, 3 + c] = d[c]


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * h * k / 6


def ell(p, c, R, r):
    q = (p - c) @ R / np.array(r)
    k0 = np.linalg.norm(q, axis=1)
    k1 = np.linalg.norm(q / np.array(r), axis=1) + 1e-9
    return k0 * (k0 - 1) / k1


class Hand:
    def __init__(s, P):
        s.P = P
        k = s.k = fk(P)
        Rh, T = s.Rh, s.T = k['hand']
        L = lambda q: Rh @ np.array(q, float) + T
        s.ch = {}
        fr = [k['thumb' + str(i)] for i in range(3)]
        s.ch['thumb'] = (*smooth_chain(fr, [x[2] for x in fr], TP, SC['thumb'], 3 - 9.0 / fr[2][2], bend=8, n=34), 9.0, 2.15)
        base = {'index': [11, 8, 0.5], 'middle': [3.5, 5, 2.5], 'ring': [-5, 5, 1.5], 'pinky': [-12.5, 7, -1.5]}
        prof = {'index': [[0, 11, 9.5, 12], [.3, 10.5, 9, 10.5], [.7, 9.5, 8.2, 10], [.92, 9.0, 9.0, 11], [1.08, 8.7, 8.2, 11]],
                'middle': [[0, 11, 10, 12], [.3, 10.5, 9, 10.5], [.7, 9.6, 8.4, 9.5], [.92, 9.0, 9.4, 11], [1.08, 8.7, 8.4, 11]],
                'ring': [[0, 11, 10, 12], [.3, 10.5, 9, 10.5], [.7, 9.4, 8.2, 9.5], [.92, 8.7, 9.0, 11], [1.08, 8.4, 8.1, 11]],
                'pinky': [[0, 10.5, 10, 12], [.3, 10, 9.2, 11.5], [.7, 9., 8.2, 11], [.92, 8.0, 7.4, 11], [1.08, 7.7, 7.1, 10.4]]}
        s.mc = {}
        for f in FING:
            a = np.array(base[f], float)
            b = np.array(MCP[f], float)
            y = b - a
            Lm = np.linalg.norm(y)
            y /= Lm
            z = np.array([{'index': .12, 'middle': .02, 'ring': -.1, 'pinky': -.3}[f], 0, 1.])
            z -= y * (z @ y)
            z /= np.linalg.norm(z)
            R = Rh @ np.stack([np.cross(y, z), y, z], 1)
            s.mc[f] = (*smooth_chain([(R, L(a), Lm)], [Lm], prof[f], (1, 1), 1., n=24), 6., 2.2)
        for f in FING:
            y = L(MCP[f]) - L(base[f])
            Lm = np.linalg.norm(y)
            fr = [(s.mc[f][1][0], L(base[f]), Lm)] + [k[f + str(i)] for i in range(3)]
            cap = 8.9 * SC[f][1]
            s.ch[f] = (*smooth_chain(fr, [x[2] for x in fr], FP, SC[f], 4 - cap / fr[3][2], n=30, t0=.55, shift=1, bend=5.4), cap, 2.2)
        Ra = s.Ra = k['arm'][0]
        y = -Ra[:, 1]
        z = Ra[:, 2]
        R0 = np.stack([np.cross(y, z), y, z], 1) @ ry(np.radians(P.get('armroll', 0)))
        LA = 345.
        q = P.get('arm', [1, 1])
        ap = [[0, 21, 13, 13.5], [.03, 24, 16, 17], [.07, 25.5, 17.8, 19], [.12, 25.4, 18.8, 19.8], [.18, 26, 20.4, 21.6], [.3, 29.5, 24.5, 26],
              [.45, 34.5, 29.5, 31.5], [.68, 39.5, 35, 37], [1, 41, 39, 40]]
        ap = [[e[0], e[1] * q[0], e[2] * q[1], e[3] * q[1]] for e in ap]
        s.arm = (*smooth_chain([(R0, T + Rh @ np.array([0, 0, -1.]) + Ra[:, 1] * 15, LA)], [LA], ap, (1, 1), 1., n=44), 10., 2.1)

        def E(c, ax, r, up=(0, 0, 1)):
            y = np.array(ax, float)
            y /= np.linalg.norm(y)
            z = np.array(up, float)
            z -= y * (z @ y)
            z /= np.linalg.norm(z)
            return L(c), Rh @ np.stack([np.cross(y, z), y, z], 1), r

        loc = lambda n: Rh.T @ (k[n][1] - T)
        t0, t1, t2, i0, i1 = loc('thumb0'), loc('thumb1'), loc('thumb2'), loc('index0'), loc('index1')
        tax = t1 - t0
        s.pads = [(E([0, 47, -4.5], [0, 1, 0], [35, 50, 12.5]), 10.),                             # body of the palm
                  (E(t0 + tax * .36 + np.array([-3, 0, -4.5]), tax, [14, 30, 13.5]), 12.),         # thenar
                  (E([9, 12, -7], [.35, 1, 0], [13, 19, 11]), 12.),                                # thenar root, runs into the wrist
                  (E([-22, 34, -8.5], [-.18, 1, 0], [11.5, 33, 12.5]), 12.),                      # hypothenar
                  (E([-23, 69, -8], [1, .25, 0], [8.5, 13, 7.5]), 9.),                             # pads under the fingers
                  (E([-4, 78, -8.5], [1, .1, 0], [8.5, 18, 7.5]), 9.),
                  (E([19, 77, -8], [1, -.1, 0], [8.5, 13, 7.5]), 9.)]
        s.np0 = len(s.pads)
        ten = P.get('ten', {})
        for f, u in (('index', .56), ('middle', .55), ('ring', .56), ('pinky', .58)):          # extensor tendons lift the skin of the back of the hand
            a, b = np.array(base[f], float), np.array(MCP[f], float)
            on_ = ten.get(f, .5)
            s.pads.append((E(a * (1 - u) + b * u + np.array([0, 0, 5.5 + 2.6 * on_]), b - a, [1.5 + .4 * on_, .47 * np.linalg.norm(b - a), 3.2]), 3.2))
        # flexor tendons at the inside of the wrist and down the forearm, the long muscle bellies above them
        Rf = s.arm[1][0]
        q_ = P.get('arm', [1, 1])[1]
        fl_ = P.get('flex', [.5, .5, .5, .5])
        for (lat, d0, d1, wd), on_ in zip(((1.5, 8, 118, 1.9), (-6.0, 10, 96, 2.0), (10.5, 14, 104, 2.2)), fl_):
            c_ = (d0 + d1) / 2
            hp_ = np.interp(c_, [0, 25, 42, 63, 105], [13.5, 19, 19.8, 21.6, 26]) * q_
            y_ = -Ra[:, 1]
            t_ = y_ * 1 + Rf[:, 2] * -.055 + Rf[:, 0] * (-.02 * np.sign(lat))
            t_ /= np.linalg.norm(t_)
            z_ = Rf[:, 2] - t_ * (Rf[:, 2] @ t_)
            z_ /= np.linalg.norm(z_)
            s.pads.append(((T + y_ * (c_ - 15) + Rf[:, 0] * lat - Rf[:, 2] * (hp_ * (1 - (lat / 27.) ** 2) ** .5 - 1.3 + 1.5 * (1 - on_)), np.stack([np.cross(t_, z_), t_, z_], 1), [wd, (d1 - d0) / 2, 2.6]), 3.4))
        # web between thumb and index: a thin fold spanned by curved capsules
        a = t1 + (t2 - t1) * .12
        b = i0 + (i1 - i0) * .12 + np.array([4., 0, -5])
        m0 = t0 + tax * .55 + np.array([2., 6, 3])
        m1 = np.array([22., 50, -1])
        s.web = []
        for q, r in ((0, 5.5), (.25, 6.5), (.5, 8), (.8, 9)):
            u = a * (1 - q) + m0 * q
            v = b * (1 - q) + m1 * q
            s.web.append((L(u), L(v), L((u + v) / 2 + np.array([-1.5, -11 * (1 - q), 1.])), r))

        s.pack()

    def pack(s):
        ch = [s.ch[f] for f in FING + ['thumb']] + [s.mc[f] for f in FING] + [s.arm]
        n = max(len(c[0]) for c in ch)
        pad = lambda a: np.concatenate([a, np.repeat(a[-1:], n - len(a), 0)])
        cen = [(c[0].min(0) + c[0].max(0)) / 2 for c in ch]
        rad = [np.linalg.norm(c[0] - q, axis=1).max() + c[2].max() * 1.15 for c, q in zip(ch, cen)]
        A = lambda *x: [np.ascontiguousarray(np.array(v, float)) for v in x]
        s.K = (*A([pad(c[0]) for c in ch], [pad(c[1]) for c in ch], [pad(c[2]) for c in ch]), np.array([len(c[0]) for c in ch]),
               *A([c[4] for c in ch], [c[5] for c in ch], cen, rad),
               *A([q[0][0] for q in s.pads], [q[0][1] for q in s.pads], [q[0][2] for q in s.pads], [q[1] for q in s.pads]),
               *A([w[0] for w in s.web], [w[1] for w in s.web], [w[2] for w in s.web], [w[3] * .62 for w in s.web]), s.np0)

    def __call__(s, p, full=False, far=14.):
        p = np.ascontiguousarray(p, dtype=np.float64)
        out = np.empty((len(p), 8))
        field(p, *s.K, out, far)
        return out if full else out[:, 0]

    def grad(s, p, h=.15):
        e = np.eye(3) * h
        g = np.stack([s(p + e[i]) - s(p - e[i]) for i in range(3)], 1)
        return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)
