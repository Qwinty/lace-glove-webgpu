"""Lace drawn strand by strand in millimetres: hexagonal net, woven petals and leaves, corded outlines, seams.
lace.py dorsal|palmar|ruffle|band  ->  work/lace_<name>.npy (coverage, height, ao, kind) and public/tex/<name>.png"""
import sys, time, os
sys.path.insert(0, 'tools')
import numpy as np, cv2
from numba import njit, prange
T0 = time.time()
PITCH = .92
TALL = 1.24


@njit(cache=True, fastmath=True)
def splat(cov, hei, kind, S, ppm, wrapx):
    """S: x0,y0,x1,y1,r0,r1,z,twist pitch,kind,opacity (mm)"""
    Hh, Ww = cov.shape
    for i in range(len(S)):
        x0, y0, x1, y1, r0, r1, z, tw, kd, op = S[i]
        rm = max(r0, r1) * 1.9 + 1.2 / ppm
        a0 = int(np.floor((min(x0, x1) - rm) * ppm))
        a1 = int(np.ceil((max(x0, x1) + rm) * ppm)) + 1
        b0 = max(0, int(np.floor((min(y0, y1) - rm) * ppm)))
        b1 = min(Hh, int(np.ceil((max(y0, y1) + rm) * ppm)) + 1)
        if not wrapx:
            a0 = max(a0, 0)
            a1 = min(a1, Ww)
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy + 1e-12
        L = L2 ** .5
        for py in range(b0, b1):
            for px in range(a0, a1):
                qx = (px + .5) / ppm - x0
                qy = (py + .5) / ppm - y0
                s = min(1., max(0., (qx * dx + qy * dy) / L2))
                ex = qx - s * dx
                ey = qy - s * dy
                d = (ex * ex + ey * ey) ** .5
                r = r0 * (1 - s) + r1 * s
                sd = (qx * dy - qy * dx) / L
                if tw > 0:
                    ph = 2 * np.pi * ((s * L + x0 * 3.1 + y0 * 1.7) / tw + .42 * sd / r)
                    c = np.cos(ph)
                    r = r * (1 + .10 * c)
                else:
                    c = 0.
                a = min(1., max(0., (r - d) * ppm * .75 + .5))
                if d > r * .8:
                    e_ = (d - r * .8) / (r * .62)
                    a = max(a, .34 * np.exp(-e_ * e_))
                a *= op
                if a <= .012:
                    continue
                k = d / r
                h = z + min(r, .20) * max(0., 1 - k * k) ** .5 * (1 + .22 * c)
                x = px % Ww
                if h * a > hei[py, x] * .999:
                    hei[py, x] = h * a + hei[py, x] * (1 - a)
                    kind[py, x] = kind[py, x] * (1 - a) + kd * a
                cov[py, x] = 1 - (1 - cov[py, x]) * (1 - a) if a < 1 else 1.


from scipy.special import erf

class Lace:
    def __init__(s, w, h, seed, wrap=False):
        s.w, s.h, s.wrap = w, h, wrap
        s.rng = np.random.default_rng(seed)
        s.cords = []                               # every outline: its strokes and its line, so that scraps can be found later
        s.S = []
        s.BB = []
        s.fill = []                                # polygons where the net is replaced by weave
        s.cut = []
        s.FL = []
        s.pitch, s.fine = PITCH * .92, 1.06
        s.full, s.sheer = .62, .74
        s.dens = .76
        s.avoid = []
        s.pull = []
        s.free = []                                # plain net only
        s.ropes = []                               # woolly seams: centre line and half width, they stand out softly
        s.mach = .10                               # the machine direction of the cloth

    def line(s, P, r, z=0., tw=0., kind=0., op=1., jitter=0.):
        P = np.asarray(P, float)
        if jitter:
            P = P + s.rng.normal(size=P.shape) * jitter
        n = len(P) - 1
        r = np.broadcast_to(r, len(P)).astype(float)
        s.S.append(np.column_stack([P[:-1], P[1:], r[:-1], r[1:], np.full(n, z) if np.isscalar(z) else np.asarray(z)[:-1], np.full(n, tw), np.full(n, kind), np.full(n, op) if np.isscalar(op) else (np.asarray(op)[:-1] + np.asarray(op)[1:]) / 2]))

    def cord(s, P, r=.15, z=.20, op=1.):
        """outline: a stout matt yarn laid along the shape, about half a millimetre across, soft at the edge, with a slow lazy twist"""
        r = r * (1.20 if not s.wrap else 1.10)
        P = resample(P, .10)
        n = len(P)
        if n < 4:
            return
        nz = lambda k: smooth(s.rng.normal(size=n), k)
        w = np.clip(1. + .20 * nz(26) + .15 * nz(7) + .06 * nz(2), .60, 1.50)
        P = P + np.column_stack([nz(16), nz(16)]) * .12 + np.column_stack([nz(5), nz(5)]) * .018
        T = np.gradient(P, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
        Nn = np.column_stack([-T[:, 1], T[:, 0]])
        ph = 2 * np.pi * np.cumsum(.10 / np.clip(1.5 + .4 * nz(16), .9, 2.4)) + s.rng.uniform(0, 6.28)
        k0_ = len(s.S)
        s.line(P + Nn * (r * .22 * nz(9))[:, None], r * w * np.clip(1.62 + .30 * nz(5), 1.1, 2.3), -.02, 0, 1., op * np.clip(.42 + .20 * nz(3), .10, .80))             # felt of fibres round the yarn
        s.line(P, r * w * .84, z * .40, 0, 1., op * np.clip(.93 + .05 * nz(3), .7, .99))
        for k in range(9):                                      # fine filaments: they roughen the body, they never draw a line of their own
            f = ph * (.55 + .13 * k) + 2 * np.pi * k / 7 + 1.5 * nz(10) + .7 * nz(4)
            s.line(P + Nn * (r * ((.74 if k < 5 else 1.18) + .16 * nz(5)) * w * np.sin(f))[:, None], (.042 if k < 5 else .030) + .008 * np.cos(f), z * .45 + r * (.10 + .16 * np.cos(f)), 0, 1., op * np.clip(.56 + .34 * np.cos(f), .10, .95))
        for _ in range(max(1, int(n * .10 * 7))):             # loose fibres
            i = s.rng.integers(0, n)
            a = s.rng.uniform(0, 6.28)
            L = s.rng.uniform(.25, .75)
            b = a + s.rng.normal() * .9
            q = P[i] + Nn[i] * r * s.rng.uniform(-.9, .9) + np.array([[0, 0], [np.cos(a) * L * .5, np.sin(a) * L * .5], [np.cos(a) * L * .5 + np.cos(b) * L * .5, np.sin(a) * L * .5 + np.sin(b) * L * .5]])
            s.line(resample(q, .15), .020, .1, 0, 1., .42)
        s.cords.append((k0_, len(s.S), P))

    def join(s, inside=None):
        """an island of the pattern (a lone leaf, a stem that lost its flower) gets stems to its neighbours, so that the whole pattern hangs together"""
        from scipy.spatial import cKDTree
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        def alive():
            runs = []
            for k0, k1, P in list(s.cords):
                C = s.S[k0 + 1]
                if len(C) == 0:
                    continue
                m = (C[:, :2] + C[:, 2:4]) / 2
                j = np.sort(cKDTree(P).query(m)[1])
                for r_ in np.split(j, np.where(np.diff(j) > 3)[0] + 1):
                    if len(r_) > 3:
                        runs.append(P[r_[0]:r_[-1] + 2])
            return runs
        runs = alive()
        X = np.concatenate(runs + [p for p, *_ in s.ropes])
        I = np.concatenate([np.full(len(r), i) for i, r in enumerate(runs)] + [np.full(len(p), -1 - i) for i, (p, *_) in enumerate(s.ropes)])
        tr, ext = cKDTree(X), 0
        for i, r in enumerate(runs):                # a thread that stops short of its neighbour is led on to it
            for e, q0 in ((r[0], r[min(6, len(r) - 1)]), (r[-1], r[max(-7, -len(r))])):
                k = np.array(tr.query_ball_point(e, 5.5))
                k = k[I[k] != i]
                if len(k) == 0:
                    continue
                w = X[k] - e
                d = np.linalg.norm(w, axis=1)
                if d.min() < .30:
                    continue
                g = (e - q0) / (np.linalg.norm(e - q0) + 1e-6)
                q = X[k[np.argmin(d * (1.5 - .5 * (w @ g) / (d + 1e-6)))]]
                h = np.linalg.norm(q - e)
                t = np.linspace(0, 1, 16)[:, None]
                c1 = e + g * h * .35
                s.cord((e - g * .15) * (1 - t) ** 2 + 2 * c1 * t * (1 - t) + (q + (q - e) / h * .1) * t * t, .14)
                ext += 1
        print('threads led on', ext)
        runs = alive()
        X = np.concatenate(runs)
        I = np.concatenate([np.full(len(r), i) for i, r in enumerate(runs)])
        pr = cKDTree(X).query_pairs(.75, output_type='ndarray')
        _, lab = connected_components(coo_matrix((np.ones(len(pr)), (I[pr[:, 0]], I[pr[:, 1]])), shape=(len(runs), len(runs))), directed=False)
        L_ = np.bincount(lab, [.1 * len(r) for r in runs])
        lx = lab[I]
        rope = np.concatenate([p for p, *_ in s.ropes]) if s.ropes else np.zeros((0, 2))
        rt = cKDTree(rope) if len(rope) else None
        made = 0
        for c in np.where(L_ < 75)[0]:
            A = X[lx == c]
            if rt is not None and rt.query(A)[0].min() < 1.4:
                continue
            if inside is not None and not inside(A).all():
                continue
            B = np.concatenate([X[(lx != c) & (L_[lx] > L_[c])], rope])
            if len(B) == 0:
                continue
            ax = np.linalg.svd(A - A.mean(0), full_matrices=False)[2][0]
            u = (A - A.mean(0)) @ ax
            done = []
            for e, g in ((A[np.argmax(u)], ax), (A[np.argmin(u)], -ax)):       # from both tips onwards
                w = B - e
                d = np.linalg.norm(w, axis=1)
                cost = d * (1.6 - .9 * (w @ g) / (d + 1e-6))
                q = B[np.argmin(cost)]
                if np.linalg.norm(q - e) > 16 or any(np.linalg.norm(q - z) < 3 for z in done):
                    continue
                h = np.linalg.norm(q - e)
                t = np.linspace(0, 1, 24)[:, None]
                c1 = e + g * h * .45
                s.cord(e * (1 - t) ** 2 + 2 * c1 * t * (1 - t) + q * t * t, .135)
                done.append(q)
                made += 1
        print('islands tied', made, 'of', int((L_ < 75).sum()), 'islands', len(L_))

    def prune(s, inside=None):
        """no thread ends in the open net: what is left of an outline after later shapes have covered it must touch something at both ends"""
        from scipy.spatial import cKDTree
        runs = []
        for k0, k1, P in s.cords:
            C = s.S[k0 + 1]                         # the core of the yarn
            if len(C) == 0:
                continue
            m = (C[:, :2] + C[:, 2:4]) / 2
            j = np.sort(cKDTree(P).query(m)[1])
            for r_ in np.split(j, np.where(np.diff(j) > 3)[0] + 1):
                runs.append([k0, k1, P[r_[0]:r_[-1] + 2], True])
        gone = 0
        for _ in range(4):
            live = [r for r in runs if r[3]]
            X = np.concatenate([r[2] for r in live])
            I = np.concatenate([np.full(len(r[2]), i) for i, r in enumerate(live)])
            T = cKDTree(X)
            ropes = cKDTree(np.concatenate([p for p, *_ in s.ropes])) if s.ropes else None
            hit = 0
            for i, r in enumerate(live):
                P, L_ = r[2], .10 * len(r[2])
                touch = []
                for e in (P[0], P[-1]):
                    t_ = any(I[q] != i for q in T.query_ball_point(e, .55))
                    t_ = t_ or (ropes is not None and ropes.query(e)[0] < 1.6) or (inside is not None and not inside(e[None] + np.array([[2.5, 0], [-2.5, 0], [0, 2.5], [0, -2.5]])).all())
                    touch.append(t_)
                closed = np.linalg.norm(P[0] - P[-1]) < .8 and L_ > 4
                if closed or all(touch) and L_ > .25 or L_ > 4.:
                    continue
                r[3] = False
                hit += 1
                K = cKDTree(P)
                for k in range(r[0], r[1]):
                    S = s.S[k]
                    if len(S):
                        s.S[k] = S[K.query((S[:, :2] + S[:, 2:4]) / 2)[0] > .62]
            gone += hit
            if not hit:
                break
        print('loose ends removed', gone, 'of', len(runs))

    def flow(s, q):
        """how the rows of the cloth wander: neighbours wander together"""
        k = 2 * np.pi / (s.w if s.wrap else 90.)
        x, y = q[:, 0], q[:, 1]
        return .16 * np.sin(9 * k * x + y * .31 + 1) + .09 * np.sin(23 * k * x - y * .8 + 2) + .045 * np.sin(51 * k * x + y * 1.7)

    def weave(s, poly, ang=0., solid=None, dens=.41, r=.116, z=.05, op=.88):
        """cloth stitch: close straight rows along the machine direction, bound by columns of ties into a gauze.
        solid(points) -> 1 cloth .. 0 window; there the rows end raggedly and the plain net of the glove runs through"""
        s.fill.append((poly, solid))
        tight = dens < .35                                      # pads and buds are closed cloth
        dens = dens * (.62 if tight else (.90 if s.wrap else .87))
        ang = s.mach + ang * .10
        c, sn = np.cos(ang), np.sin(ang)
        R = np.array([[c, sn], [-sn, c]])
        Q = poly @ R.T
        lo, hi = Q[:, 1].min(), Q[:, 1].max()
        x0, x1 = Q[:, 0].min(), Q[:, 0].max()
        nr = int((hi - lo) / dens) + 2
        step = dens * s.rng.uniform(.90, 1.02)
        cols = np.arange(x0 - step, x1 + step, step)
        cols = cols + s.rng.normal(size=len(cols)) * .03
        drift = np.cumsum(s.rng.normal(size=(nr + 1, len(cols))), 0) * .022
        drift -= drift.mean(0)
        slope = s.rng.normal() * .04                            # rows close up towards one side
        yr = lo + (np.arange(nr + 1) + s.rng.uniform(.2, .8)) * dens + s.rng.normal(size=nr + 1) * .030
        ph_ = s.rng.uniform(0, 6.28, 4)

        def place(tt, v):
            q = np.column_stack([tt, np.broadcast_to(v, tt.shape)]) @ R
            y = v + .40 * s.flow(q) + slope * (tt - (x0 + x1) / 2)
            return np.column_stack([tt, y]) @ R

        def dense(q):
            pat = .92 + .16 * np.sin(1.1 * q[:, 0] + .5 * q[:, 1] + ph_[0]) * np.sin(.7 * q[:, 1] - .4 * q[:, 0] + ph_[1])
            return pat if solid is None else solid(q) * pat
        body = dens * (.40 if tight else (.27 if s.wrap else .285)) * (.90 + .25 * (s.dens - .76))
        for i in range(nr):
            v = yr[i]
            x = cross(Q, 1, v)
            rv = body * s.rng.uniform(.84, 1.14) * (1. if s.wrap else (1.20 if i % 2 else .84))
            for a, b in zip(x[0::2], x[1::2]):
                if b - a < .12:
                    continue
                n = max(5, int((b - a) / .05) + 1)
                tt = np.linspace(a, b, n)
                q = place(tt, v)
                k = np.clip(dense(q) * 1.35 - .20 + .10 * s.rng.normal(), 0, 1)
                q = q + np.column_stack([np.zeros(n), smooth(s.rng.normal(size=n), 9)]) * (.050 if s.wrap else .026)
                kn = np.cos(2 * np.pi * (tt - x0 - np.interp(tt, cols, drift[i])) / step + np.pi * (i % 2))         # one knot per tie
                sl = np.clip(1. + (.10 if s.wrap else .03) * kn + (.17 if s.wrap else .24) * smooth(s.rng.normal(size=n), 9) + (.12 if s.wrap else .20) * smooth(s.rng.normal(size=n), 2), .45, 1.7)
                kk = np.clip(k * 1.6, 0, 1)
                s.line(q, dens * .74, -.02, 0, .5, (.40 if tight else (.05 if s.wrap else .07)) * k * np.clip(1 + .30 * smooth(s.rng.normal(size=n), 9), .4, 1.5))                                        # fibres close the slits a little
                s.line(q, rv * sl * (.40 + .60 * k), z + (.10 if tight else (.07 if s.wrap else .035)) + (.014 if s.wrap else .004) * kn, 0, .80 if tight else .5, .94 * kk)
                s.line(q + [0, -.03], rv * .42 * sl, z + (.12 if tight else (.10 if s.wrap else .05)) + (.02 if s.wrap else .006) * kn, 0, .80 if tight else .5, .40 * kk * np.clip(.6 + .4 * kn, 0, 1))
        A, B, rr, oo = [], [], [], []
        for i in range(nr):                                     # ties between the rows; in the window they run on alone as a fine loose mesh
            ta, tb = cols + drift[i], cols + drift[i + 1]
            p0, p1 = place(ta, yr[i]), place(tb, yr[i + 1])
            M_ = (p0 + p1) / 2
            k = dense(M_)
            ok = inpoly(poly, M_) & (k > .10 + .3 * s.rng.random(len(k)))
            A.append(p0[ok]), B.append(p1[ok])
            rr.append(((.036 if s.wrap else .064) + (.030 if tight else .006) * np.clip(k[ok], 0, 1)) * s.rng.uniform(.7, 1.3, ok.sum())), oo.append(s.rng.uniform(.35 if s.wrap else .55, .85 if s.wrap else .98, ok.sum()))
        if solid is not None:
            zig = lambda tt, i: .30 * dens * np.cos(np.pi * (tt - x0 - np.interp(tt, cols, drift[i])) / step + np.pi * (i % 2))
            for i in range(nr + 1):
                x = cross(Q, 1, yr[i])
                for a, b in zip(x[0::2], x[1::2]):
                    if b - a < .3:
                        continue
                    tt = np.linspace(a, b, max(4, int((b - a) / .10)))
                    q = place(tt, yr[i] + zig(tt, i))
                    w = np.clip(1.25 - 1.7 * dense(q), 0, 1)
                    s.line(q + s.rng.normal(size=q.shape) * .010, .036 * (1 + .2 * smooth(s.rng.normal(size=len(q)), 3)), 0, 0, 0, .92 * w)
            for i in range(nr):
                g = np.arange(len(cols)) % 2 == (i + 1) % 2
                ta, tb = (cols + drift[i])[g], (cols + drift[i + 1])[g]
                p0, p1 = place(ta, yr[i] + zig(ta, i)), place(tb, yr[i + 1] + zig(tb, i + 1))
                M_ = (p0 + p1) / 2
                ok = inpoly(poly, M_) & (dense(M_) < .62) & (s.rng.random(len(M_)) < .93)
                A.append(p0[ok]), B.append(p1[ok])
                rr.append(.040 * s.rng.uniform(.8, 1.3, ok.sum())), oo.append(s.rng.uniform(.75, .98, ok.sum()))
        A, B, rr, oo = np.concatenate(A), np.concatenate(B), np.concatenate(rr), np.concatenate(oo)
        if len(A):
            s.S.append(np.column_stack([A, B, rr, rr, np.full(len(A), z * .6), np.zeros(len(A)), np.full(len(A), .5), oo]))

    def erase(s, poly):
        """what lies under a petal disappears: later shapes cover earlier ones"""
        from matplotlib.path import Path
        lo, hi = poly.min(0), poly.max(0)
        Pt = Path(poly)
        for S in s.S[len(s.BB):]:                   # boxes of the strokes drawn since the last call
            s.BB.append((min(S[:, 0].min(), S[:, 2].min()), min(S[:, 1].min(), S[:, 3].min()), max(S[:, 0].max(), S[:, 2].max()), max(S[:, 1].max(), S[:, 3].max())) if len(S) else (9e9, 9e9, -9e9, -9e9))
        B = np.array(s.BB).reshape(-1, 4)
        for k in np.where((B[:, 0] < hi[0]) & (B[:, 2] > lo[0]) & (B[:, 1] < hi[1]) & (B[:, 3] > lo[1]))[0]:
            S = s.S[k]
            if len(S) == 0:
                continue
            c = (S[:, :2] + S[:, 2:4]) / 2
            m = ((c > lo) & (c < hi)).all(1)
            if m.any():
                i = np.where(m)[0]
                m[i] = Pt.contains_points(c[i])
                s.S[k] = S[~m]

    def petal(s, c, M, r0, r1, hw, open_=True, cordr=.15):
        """one broad petal, blunt at the end and different on either side; cloth at the rim, plain net showing through near the heart"""
        from scipy.interpolate import PchipInterpolator
        n = 48
        t = np.linspace(0, 1, n)
        kt = np.array([0, .12, .34, .58, .78, .93, 1.])
        pt_ = s.rng.uniform(-.25, 1.) if s.rng.random() < .75 else 0.
        side = lambda: gaussian(PchipInterpolator(kt, np.array([.62, .78, .95, 1.0, .90 - .16 * pt_, .58 - .26 * pt_, .0]) * np.concatenate([s.rng.uniform(.93, 1.07, 6), [1]]))(t), 2.8)
        A, B = side() * hw, side() * hw
        A[-1] = B[-1] = 0
        # a blunt or slightly notched end
        notch = s.rng.uniform(-.02, .09) if s.rng.random() < .55 else 0.
        r = r0 + (r1 - r0) * t
        sk = s.rng.normal() * .10 * hw * np.sin(np.pi * t * .8) + s.rng.normal() * .08 * hw * t ** 2
        wave = lambda: .026 * hw * np.sin(2 * np.pi * (s.rng.uniform(1.6, 2.8) * t + s.rng.uniform())) * np.sin(np.pi * t)
        tip = lambda w_: (r1 - r0) * notch * np.clip(1 - w_ / (.30 * hw), 0, 1) ** 2 * (t > .8)
        up = np.column_stack([r - tip(A), A + sk + wave()])
        dn = np.column_stack([r - tip(B), -B + sk + wave()])[::-1]
        P = np.concatenate([up, dn[1:]]) @ M + c
        solid = None
        if open_:
            cx, cl, cw = r0 + (r1 - r0) * s.rng.uniform(.10, .24), (r1 - r0) * s.rng.uniform(.40, .60), hw * s.rng.uniform(.44, .62)
            Mi = np.linalg.inv(M)
            y0 = float(np.interp(.35, t, sk)) + s.rng.normal() * .12 * hw
            f_ = s.rng.uniform(0, 6.28, 2)

            def solid(q):
                l = (q - c) @ Mi
                u, v = (l[:, 0] - cx) / cl, (l[:, 1] - y0) / cw
                an = np.arctan2(v, u)
                d = np.hypot(u, v) * (1 + .13 * np.sin(2 * an + f_[0]) + .09 * np.sin(5 * an + f_[1]))
                return np.clip((d - .66) / .62, 0, 1)
        s.erase(P)
        s.weave(P, s.rng.normal() * .5, solid)
        s.cord(P, cordr)

    def flower(s, c, R, rot=0., n=8, open_=True):
        """six or seven broad petals that touch, round a long ring of woven pads; the heart is open net with a knot in it"""
        c = np.asarray(c, float)
        s.FL.append((*c, R))
        h_ = .36 if R > 7 else .30                  # how wide the heart is
        n = (n if R > 7 else 6) - int(s.rng.random() < .4)
        a_ = s.rng.uniform(0, np.pi)
        Rt = np.array([[np.cos(a_), np.sin(a_)], [-np.sin(a_), np.cos(a_)]])
        Sq = Rt.T @ np.array([[1.05, 0], [0, s.rng.uniform(.82, .94)]]) @ Rt
        Sh = Rt.T @ np.array([[1.16, 0], [0, s.rng.uniform(.62, .76)]]) @ Rt          # the heart is longer than it is wide
        w_ = s.rng.uniform(.80, 1.20, n)
        ang = rot + 2 * np.pi * np.cumsum(w_ / w_.sum())
        u = np.linspace(0, 2 * np.pi, 40)
        s.erase(c + np.column_stack([np.cos(u), np.sin(u)]) * R * .60)
        for i in s.rng.permutation(n):
            a = ang[i] - np.pi * w_[i] / w_.sum()
            M = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) @ (.5 * Sq + .5 * Sh)
            r1 = R * s.rng.uniform(.88, 1.12)
            s.petal(c, M, R * h_, r1, np.tan(np.pi * w_[i] / w_.sum()) * R * (h_ + .56 * (1 - h_)) * s.rng.uniform(1.16, 1.30) * s.full, open_ and s.rng.random() < .95, .116 if s.wrap else .138)
        m = n + int(s.rng.integers(-1, 2))
        rj_ = s.rng.normal(size=m)
        for i in range(m):                          # the ring of pads
            a = rot + 2 * np.pi * (i + s.rng.uniform(.3, .7)) / m
            M = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) @ Sh
            u = np.linspace(0, 2 * np.pi, 24)
            k = s.rng.uniform(2.2, 3.6)
            q = np.column_stack([R * (h_ - .015 + .014 * rj_[i]) + R * (.098 + .012 * rj_[i - 1]) * np.sign(np.cos(u)) * np.abs(np.cos(u)) ** (2 / k), R * h_ * np.pi / m * s.rng.uniform(.80, 1.0) * np.sign(np.sin(u)) * np.abs(np.sin(u)) ** (2 / k)])
            q = q @ M + c
            s.erase(q)
            s.weave(q[:-1], s.rng.normal() * .8, None, .36, .135, .08, .95)
            s.line(np.vstack([q, q[1:2]]), .075, .17, 0, .8, .9)
        k = c + s.rng.normal(size=2) * R * .04
        u = np.linspace(0, 2 * np.pi, 14)            # a small woven knot
        q = k + np.column_stack([np.cos(u), np.sin(u) * s.rng.uniform(.8, 1.3)]) * R * .070 * (1 + .16 * np.sin(3 * u + rj_[0]))[:, None]
        s.weave(q[:-1], s.rng.normal() * .5, None, .26, .11)
        for i in range(int(s.rng.integers(3, 6))):  # threads that hold the knot
            a = s.rng.uniform(0, 6.28)
            s.line(resample(np.array([k, k + np.array([np.cos(a), np.sin(a)]) * R * h_ @ Sh]), .25), .036, .04, 0, .6, .75, jitter=.05)

    def fan(s, c, dirn, R, n=3, spread=1.9):
        """part of a big flower cut by the seam: broad sheer petals that open from the seam across the finger"""
        c = np.asarray(c, float)
        s.FL.append((*c, R))
        a0 = np.arctan2(dirn[1], dirn[0])
        w = spread / n
        for i in s.rng.permutation(n):
            a = a0 + (i - (n - 1) / 2) * w + s.rng.normal() * .06
            M = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            s.petal(c, M, R * .30, R * s.rng.uniform(.92, 1.10), R * .72 * np.tan(w / 2) * s.rng.uniform(1.0, 1.15), s.rng.random() < .9, .135)
        for i in range(n + 1):                      # pads of the heart
            a = a0 + (i - n / 2) * w * .9
            q = c + R * .29 * np.array([np.cos(a), np.sin(a)])
            u = np.linspace(0, 2 * np.pi, 16)
            P = q + np.column_stack([np.cos(u) * R * .10, np.sin(u) * R * .085])
            s.erase(P)
            s.weave(P[:-1], 0, None, .30, .14, .08, .95)
            s.line(P, .075, .17, 0, .8, .9)

    def leaf(s, a, b, w, filled=True):
        """the stem opens into two cords that enclose a leaf of cloth stitch and meet again"""
        from scipy.interpolate import PchipInterpolator
        a, b = np.asarray(a, float), np.asarray(b, float)
        for c_, R_ in s.avoid:                      # a leaf that a flower would cut in two stays a stem
            if np.linalg.norm((a + b) / 2 - c_) < R_ * .82 + .5:
                s.cord(np.array([a, (a + b) / 2, b]), .12)
                return
        d = b - a
        L = np.linalg.norm(d)
        n = np.array([-d[1], d[0]]) / L
        N_ = 34
        t = np.linspace(0, 1, N_)
        w = min(w * s.rng.uniform(.85, 1.15), .32 * L)
        k = s.rng.uniform(-.28, .28)
        kt = np.array([0, .12, .32, .55, .78, .92, 1.])
        side = lambda f: gaussian(PchipInterpolator(kt, np.array([0, .36, .88, 1.0, .74, .28, 0] if s.wrap else [0, .46, .93, 1.0, .82, .42, 0]) * s.rng.uniform(.94, 1.06, 7))(t), 2.4) * w * f
        bend = L * s.rng.normal() * .09 * np.sin(np.pi * t)
        o1, o2 = side(1 + k), side(1 - k)
        o1[[0, -1]] = o2[[0, -1]] = 0
        base = a + d * t[:, None]
        up, dn = base + n * (bend + o1)[:, None], base + n * (bend - o2)[:, None]
        P = np.concatenate([up, dn[::-1][1:]])
        if filled:
            solid = None
            if s.rng.random() < .75 and w > .9:             # one half of the leaf stays open net
                sg, sh = s.rng.choice([-1, 1]), s.rng.uniform(-.1, .35) * w
                solid = lambda q: np.clip((((q - a) @ n - bend.mean()) * sg + sh) / .35 + .5, 0, 1)
            s.erase(P)
            s.weave(P, s.rng.normal() * .5, solid)
        s.cord(up, .112 if s.wrap else .132)
        s.cord(dn, .112 if s.wrap else .132)

    def vine(s, A, B, bow=0., step=10.5, w=2.35, trim=(0, 0)):
        A, B = np.asarray(A, float), np.asarray(B, float)
        d = B - A
        L = np.linalg.norm(d)
        if L < 3:
            return
        n = np.array([-d[1], d[0]]) / L
        t = np.linspace(trim[0] / L, 1 - trim[1] / L, 40)[:, None]
        P = resample(A + d * t + n * (bow * np.sin(np.pi * t) + 1.0 * np.sin(np.pi * t) * np.sin(2 * np.pi * t + s.rng.uniform(0, 6))), .3)
        s.path(P, step, w)

    def path(s, P, step=10.5, w=2.35):
        """a chain of the pattern: a cord that keeps opening into leaves, with a side leaf here and there"""
        P = resample(P, .3)
        if s.free:
            bad = np.min([np.linalg.norm(P - c_, axis=1) - R_ for c_, R_ in s.free], 0) < 0
            runs = [r_ for r_ in np.split(np.arange(len(P)), np.where(np.diff(bad.astype(int)) != 0)[0] + 1) if not bad[r_[0]]]
            if not runs or max(map(len, runs)) < 14:
                return
            P = P[max(runs, key=len)]
        n = len(P)
        T = np.gradient(P, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
        Nn = np.column_stack([-T[:, 1], T[:, 0]])
        P = P + Nn * (.42 * smooth(s.rng.normal(size=n), 12) * np.sin(np.pi * np.linspace(0, 1, n)))[:, None]
        i = 0
        gap = lambda: int((s.rng.uniform(.5, 1.6) if s.rng.random() < .6 else s.rng.uniform(2.2, 4.5)) / .3)
        while i < n - 2:
            j = min(n - 1, i + gap())
            if n - 1 - j < 14:
                j = n - 1
            if j > i + 1:
                s.cord(P[i:j + 1], .135 if s.wrap else .165)
            if j >= n - 1:
                break
            k = min(n - 1, j + int(step * s.rng.uniform(.62, 1.05) / .3))
            if n - 1 - k < 5:
                k = n - 1
            s.leaf(P[j], P[k], w * s.rng.uniform(.95, 1.45), True)
            if s.rng.random() < .18:
                g = 1 if s.rng.random() < .5 else -1
                an = np.arctan2(T[j, 1], T[j, 0]) + g * s.rng.uniform(.7, 1.2)
                ln = step * s.rng.uniform(.45, .68)
                b_, wl_ = P[j] + ln * np.array([np.cos(an), np.sin(an)]), w * s.rng.uniform(.7, 1.0)
                if not any(np.linalg.norm((P[j] + b_) / 2 - c_) < R_ * .82 + .5 for c_, R_ in s.avoid):      # a side leaf that finds no room is left out: no loose stems
                    s.leaf(P[j], b_, wl_)
            i = k

    def net(s, inside):
        """hexagonal tulle: every wall is a twisted pair, warped by the tension of the fabric"""
        p = s.pitch
        dy = p * 1.5 / np.sqrt(3) * TALL
        if s.wrap:
            nx = int(round(s.w / p))
            p = s.w / nx
            ny0 = int(s.h / dy) + 3
        else:
            nx = int(s.w / p) + 3
            ny0 = int(s.h / dy) + 3
        i, j = np.meshgrid(np.arange(nx), np.arange(ny0), indexing='ij')
        i, j = i.ravel(), j.ravel()
        cx = (i + .5 * (j % 2)) * p
        cy = j * dy
        R = p / np.sqrt(3)
        ang = np.radians([30, 90, 150, 210, 270, 330])
        def warp(q):
            q = q + 1.7 * np.column_stack(s.warp(q))
            for c_, a_, wd, ln, m_ in s.pull:       # across a hollow the net is pulled wide: cells open along one direction and close again softly
                d_ = np.array([np.cos(a_), np.sin(a_)])
                k_, t_ = (q - c_) @ d_, (q - c_) @ np.array([-d_[1], d_[0]])
                q = q + d_ * (m_ * wd * .886 * erf(k_ / wd) * np.exp(-(t_ / ln) ** 4))[:, None]
            return q
        # three walls per cell keep every wall single
        for a, b, rr in ((0, 5, .056 * s.fine), (0, 1, .046 * s.fine), (1, 2, .046 * s.fine)):
            A = np.column_stack([cx + R * np.cos(ang[a]), cy + R * TALL * np.sin(ang[a])])
            B = np.column_stack([cx + R * np.cos(ang[b]), cy + R * TALL * np.sin(ang[b])])
            A, B = warp(A), warp(B)                    # judged where the thread really lies: it runs on until it is caught under the outline
            keep = inside(A) | inside(B)
            A, B = A[keep], B[keep]
            n = len(A)
            j_ = s.rng.normal(size=(n, 2)) * .034
            r = rr * s.rng.uniform(.70, 1.22, n)
            op = np.clip(.84 + .09 * s.patch(A) + .17 * s.rng.normal(size=n), .28, 1.)
            s.S.append(np.column_stack([A + j_, B + j_, r * 1.12, r * 1.12, np.zeros(n), np.full(n, .34), np.zeros(n), op]))
            s.S.append(np.column_stack([A + j_, B + j_, r * 2.1, r * 2.1, np.full(n, -.04), np.zeros(n), np.zeros(n), op * .15]))
            K = A + s.rng.normal(size=(n, 2)) * .02
            s.S.append(np.column_stack([K, K + .02, r * 1.6, r * 1.6, np.full(n, .02), np.zeros(n), np.zeros(n), op * .9]))

    def patch(s, q):
        k = 2 * np.pi / (s.w if s.wrap else 97.)
        return np.sin(4 * k * q[:, 0] + q[:, 1] / 6.) * np.sin(q[:, 1] / 9. + 2 * k * q[:, 0] + 1.3) + .6 * np.sin(11 * k * q[:, 0] - q[:, 1] / 4.1)

    def warp(s, q):
        x, y = q[:, 0], q[:, 1]
        k = 2 * np.pi / (s.w if s.wrap else 97.)
        f = lambda a, b, c: np.sin(a * k * x + b * y / 17. + c)
        g = lambda a, b, c: np.sin(a * k * x + b * y / 4. + c)
        return (.42 * f(3, 1, 0) + .20 * f(7, -2.3, 1) + .08 * f(15, 5.1, 2) + .04 * g(29, 1.1, 3) + .02 * g(41, -2.2, .4),
                .42 * f(2, 1.4, 2) + .20 * f(9, 1.7, 4) + .08 * f(13, -4.3, 5) + .04 * g(23, 1.4, 1) + .02 * g(37, 2.6, 2.4))

    def render(s, ppm, W, Hh, inside=None):
        if not s.wrap:
            s.join(inside)
            s.prune(inside)
        fm = np.zeros((int(s.h * 8) + 8, int(s.w * 8) + 8), np.uint8)
        for P, h in s.fill:
            for dx in ((-s.w, 0, s.w) if s.wrap else (0,)):
                q = ((P + [dx, 0]) * 8).astype(np.int32)
                if h is None:
                    cv2.fillPoly(fm, [q], 1)
                    continue
                x0, y0 = np.maximum(q.min(0), 0)
                x1, y1 = np.minimum(q.max(0) + 1, [fm.shape[1], fm.shape[0]])
                if x1 <= x0 or y1 <= y0:
                    continue
                m = np.zeros((y1 - y0, x1 - x0), np.uint8)
                cv2.fillPoly(m, [q - [x0, y0]], 1)
                gy, gx = np.mgrid[y0:y1, x0:x1]
                k = h(np.column_stack([(gx.ravel() + .5) / 8 - dx, (gy.ravel() + .5) / 8])).reshape(m.shape)
                fm[y0:y1, x0:x1] = np.where(m > 0, 1, fm[y0:y1, x0:x1])

        def ins(q):
            x = np.mod(q[:, 0], s.w) if s.wrap else q[:, 0]
            ix = np.clip((x * 8).astype(int), 0, fm.shape[1] - 1)
            iy = np.clip((q[:, 1] * 8).astype(int), 0, fm.shape[0] - 1)
            k = fm[iy, ix] == 0
            return k & inside(q) if inside is not None else k
        s.net(ins)
        S = np.concatenate(s.S)
        cov, hei, kind = (np.zeros((Hh, W), np.float32) for _ in range(3))
        splat(cov, hei, kind, S, ppm, s.wrap)
        print('strands', len(S), 'mean coverage', round(float(cov.mean()), 3), round(time.time() - T0, 1), 's', flush=True)
        return cov, hei, kind


def gaussian(x, k):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(x, k, mode='nearest')


@njit(cache=True)
def inpoly(P, q):
    out = np.zeros(len(q), np.bool_)
    n = len(P)
    for k in range(len(q)):
        x, y = q[k, 0], q[k, 1]
        c = False
        j = n - 1
        for i in range(n):
            if (P[i, 1] > y) != (P[j, 1] > y) and x < (P[j, 0] - P[i, 0]) * (y - P[i, 1]) / (P[j, 1] - P[i, 1]) + P[i, 0]:
                c = not c
            j = i
        out[k] = c
    return out


def cross(Q, ax, v):
    a, b = Q, np.roll(Q, -1, 0)
    m = (a[:, ax] > v) != (b[:, ax] > v)
    a, b = a[m], b[m]
    t = (v - a[:, ax]) / (b[:, ax] - a[:, ax])
    return np.sort(a[:, 1 - ax] + t * (b[:, 1 - ax] - a[:, 1 - ax]))


def smooth(x, s):
    from scipy.ndimage import gaussian_filter1d
    y = gaussian_filter1d(x, s, mode='nearest')
    return y * (2 * np.pi ** .5 * s) ** .5          # unit variance whatever the length


def resample(P, d):
    P = np.asarray(P, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = max(2, int(round(s[-1] / d)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])])


def save(name, cov, hei, kind, ppm, wrap, ropes=()):
    """RG normal, B coverage, A height"""
    m = 'wrap' if wrap else 'reflect'
    from scipy.ndimage import gaussian_filter
    h = gaussian_filter(hei, .7, mode=['nearest', m])
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * .5 * ppm
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * .5 * ppm
    n = np.sqrt(1 + gx ** 2 + gy ** 2)
    q = lambda x: np.clip(x * 255 + .5, 0, 255).astype(np.uint8)
    A = np.clip(h / .5, 0, 1) * .75 + .25
    if name != 'band':                             # the shader tells cloth from cord by height: cloth stays below .60, cords above
        A = A * (1 - .24 * np.clip(1.6 - np.abs(gaussian_filter(kind, 1.2, mode=['nearest', m]) - .5) * 5, 0, 1))
        kd_ = gaussian_filter(kind, .8, mode=['nearest', m])
        if name != 'ruffle':                       # the rows of the embroidery lie low, but the shader has to know them from the net
            A = A + (np.clip(A, .47, .60) - A) * np.clip(1.5 - np.abs(kd_ - .5) * 7, 0, 1) * np.clip(cov * 2.2 - .2, 0, 1)
        A = A + (np.maximum(A, .84) - A) * np.clip((kd_ - .66) / .16, 0, 1) * np.clip(cov * 1.6 - .3, 0, 1)        # outlines stand out by height so that they survive in the small mips
    if len(ropes):                                  # height of the seams: one soft hump, so that no hard steps show from afar
        qk = 4
        M_ = np.zeros((A.shape[0] // qk, A.shape[1] // qk), np.float32)
        for P, w_, o_ in ropes:
            for i in range(0, len(P), 2):
                x, y, r_ = P[i][0] * ppm / qk, P[i][1] * ppm / qk, w_[i] * ppm / qk
                b = int(r_ * 1.9) + 1
                x0, x1, y0, y1 = max(int(x) - b, 0), min(int(x) + b + 1, M_.shape[1]), max(int(y) - b, 0), min(int(y) + b + 1, M_.shape[0])
                if x1 <= x0 or y1 <= y0:
                    continue
                yy, xx = np.mgrid[y0:y1, x0:x1]
                M_[y0:y1, x0:x1] = np.maximum(M_[y0:y1, x0:x1], o_[i] * np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / r_ ** 2) ** 1.5))
        rn_ = np.random.default_rng(9)               # crumpled: lumps and small dark hollows, about half a millimetre and a millimetre and a half across
        nf = lambda s_: (lambda v: v / v.std())(gaussian_filter(rn_.normal(size=M_.shape).astype(np.float32), s_))
        lump = nf(.15 * ppm / qk) * .80 + nf(.5 * ppm / qk) * .45
        hole = cv2.resize(gaussian_filter(M_, 1.2) * np.clip(-lump * .46 - .12, 0, .5), (A.shape[1], A.shape[0]), interpolation=cv2.INTER_LINEAR)
        cov *= 1 - hole
        A = np.minimum(A, .86)
        Mr_ = cv2.resize(gaussian_filter(M_, .8), (A.shape[1], A.shape[0]), interpolation=cv2.INTER_LINEAR)
        M_ = M_ * np.clip(.76 + .32 * lump, .15, 1.)
        M_ = cv2.resize(gaussian_filter(M_, .8), (A.shape[1], A.shape[0]), interpolation=cv2.INTER_LINEAR)
        t_ = np.clip((Mr_ - .06) / .40, 0, 1)
        A = A + (.91 + .09 * np.clip(h / .45, 0, 1) - A) * t_ * t_ * (3 - 2 * t_)
    im = np.dstack([q(cov), q(.5 - .5 * gy / n), q(.5 - .5 * gx / n), q(A)])   # cv2 order B,G,R,A
    os.makedirs('public/tex', exist_ok=True)
    cv2.imwrite(f'public/tex/{name}.png', im, [cv2.IMWRITE_PNG_COMPRESSION, 4])
    np.save(f'work/lace_{name}.npy', (cov * 255).astype(np.uint8))
    print(name, im.shape, round(os.path.getsize(f'public/tex/{name}.png') / 1e6, 1), 'MB', round(time.time() - T0, 1), 's')


# ------------------------------------------------------------------ pieces
def glove(piece):
    side = 1 if piece == 'dorsal' else 0
    d = np.load(f'work/uv{side}.npz')
    r = np.load('work/rest.npz')
    U, f, used = d['U'], d['f'], d['used']
    lo = U.min(0) - 3
    size = np.ptp(U, 0).max() + 6
    U = U - lo
    np.savez(f'work/uvn{side}.npz', used=used, f=f, uv=U / size, size=size)
    N = 4096
    ppm = N / size
    L = Lace(size, size, 40 + side)
    if side:
        L.pitch, L.fine = .80, 1.12
    else:
        L.pull = [(np.array([113., 143.]), np.radians(-47), 7.5, 34., .85), (np.array([158., 142.]), np.radians(-17), 5., 40., .6)]
    # outline of the piece
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    k = np.sort(e, 1)
    k = k[:, 0].astype(np.int64) * len(U) + k[:, 1]
    _, i, c = np.unique(k, return_index=True, return_counts=True)
    b = e[i[c == 1]]
    nxt = dict(b.tolist())
    st = b[0, 0]
    loop = [st]
    while nxt[loop[-1]] != st:
        loop.append(nxt[loop[-1]])
    al = r['along'][used][loop]
    O = U[loop]
    from scipy.ndimage import gaussian_filter1d
    Os = np.column_stack([gaussian_filter1d(O[:, j], .9, mode='wrap') for j in (0, 1)])
    mask = np.zeros((N // 4, N // 4), np.uint8)
    for tri in (U[f] * ppm / 4).astype(np.int32):
        cv2.fillConvexPoly(mask, tri, 1)
    mask = cv2.dilate(mask, np.ones((9, 9)))
    inside = lambda q: mask[np.clip((q[:, 1] * ppm / 4).astype(int), 0, N // 4 - 1), np.clip((q[:, 0] * ppm / 4).astype(int), 0, N // 4 - 1)] > 0
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5) * 4 / ppm
    depth = lambda q: dist[int(np.clip(q[1] * ppm / 4, 0, N // 4 - 1)), int(np.clip(q[0] * ppm / 4, 0, N // 4 - 1))]
    # helpers: palm coordinates (hand frame mm) and finger axes -> pattern
    from scipy.spatial import cKDTree
    q3 = r['q'][used]
    tj, D, uvw = r['tj'][used], r['D'][used], r['uv'][used]
    tree = cKDTree(q3[:, :2] + np.where(D.min(1) < 2, 0, 0)[:, None])
    palm = (tj[:, :4].max(1) < .25)
    al_ = r['along'][used]

    def at(x, y):                                  # hand-plane point -> pattern point
        w = np.where(palm)[0]
        dd = ((q3[w, :2] - [x, y]) ** 2).sum(1)
        j = w[np.argsort(dd)[:6]]
        return U[j].mean(0)

    def axis(i, t0, t1, off=0., n=14):
        m = np.where((D[:, i] < 1.5) & (np.argmin(D, 1) == i))[0]
        P = []
        for t in np.linspace(t0, t1, n):
            dd = ((tj[m, i] - t) * 30) ** 2 + (uvw[m, i, 0] - off) ** 2
            P.append(U[m[np.argsort(dd)[:5]]].mean(0))
        P = np.array(P)
        return np.column_stack([gaussian_filter1d(P[:, j], 1., mode='nearest') for j in (0, 1)])

    vOs = np.array([int(np.argmin(((U - q) ** 2).sum(1))) for q in Os])          # vertex under each point of the outline
    ulnar = (q3[vOs, 0] < -16) & (tj[vOs, :3].max(1) < .3) & (tj[vOs, 3] < .42) & (al > -2.5)      # from the root of the little finger to the wrist the pieces meet flat
    print('flat join', int(ulnar.sum()), 'of', len(Os))
    Kg = np.load('work/keys.npz')['G'][0][used]
    z_ = 750.7 - Kg[:, 2]
    hp = np.column_stack([540 + Kg[:, 0] / z_ * 675 / np.tan(np.radians(10)), 675 - Kg[:, 1] / z_ * 675 / np.tan(np.radians(10))])
    kE = int(np.argmin(((hp[vOs] - [752, 716]) ** 2).sum(1) + 1e6 * ~ulnar))      # the big flower that lies across the edge of the hand
    cE = Os[kE]
    tE = Os[(kE + 4) % len(Os)] - Os[(kE - 4) % len(Os)]
    tE = tE / np.linalg.norm(tE) * np.sign((Kg[vOs[(kE + 4) % len(Os)]] - Kg[vOs[(kE - 4) % len(Os)]])[1])
    nE = np.array([-tE[1], tE[0]])
    nE = nE * (1 if depth(cE + 3 * nE) > depth(cE - 3 * nE) else -1) * (1 if side else -1)
    print('flower across the edge at', hp[vOs[kE]].round(0), cE.round(1))
    if side == 0:
        # the side seam comes round to the palm: from the root of the little finger down to the band
        fr_ = r['V'][used][:, 2] > np.percentile(r['V'][used][:, 2], 20)

        def atpx(x, y):
            dd = ((hp - [x, y]) ** 2).sum(1) + 1e6 * ~fr_
            return U[np.argsort(dd)[:5]].mean(0)
        S_ = np.array([atpx(*q) for q in ((681, 632), (680, 664), (682, 700), (677, 746), (662, 794), (638, 842), (609, 890), (580, 930), (560, 955))])
        kS = np.where((tj[vOs, 3] > .40) & (tj[vOs, 3] < .75) & (np.argmin(D[vOs], 1) == 3))[0]
        kS = kS[np.argmin(((hp[vOs[kS]] - [676, 580]) ** 2).sum(1))]
        print('seam leaves the finger at', hp[vOs[kS]].round(0))
        S_ = np.concatenate([Os[kS][None], S_])
        print('palm seam', S_.round(0).tolist())
        t_ = np.linspace(0, 1, len(S_))
        S_ = np.column_stack([np.interp(np.linspace(0, 1, 60), t_, gaussian_filter1d(S_[:, j], .7, mode='nearest')) for j in (0, 1)])      # one calm line
        S_ = resample(S_, .4)
        S_ = np.column_stack([gaussian_filter1d(S_[:, j], 8, mode='nearest') for j in (0, 1)])
        L.free = [(atpx(*q), 4.2) for r_ in __import__('folds').ROLLS for q in r_[0]]
    if side == 0:                                  # palm: flowers where the hero photo shows them
        fl = [(at(13, 27), 11.0, .3), (atpx(556, 778), 10.2, .1), (at(-1, 64), 10.6, .5), (at(-20, 5), 10.4, .2), (at(21, 2), 10.0, .8), (at(27, 47), 6.4, 0)]
        links = [(0, 1, 4), (1, 2, -4), (0, 4, 4), (1, 3, 4), (0, 3, -4), (0, 5, -4), (3, 4, 4)]
    else:
        fl = [(at(17, 51), 11.0, .2), (at(-11, 44), 10.8, .6), (at(3, 77), 10.2, .1), (at(-28, 63), 10.4, .35), (at(2, 16), 10.8, 0), (at(-20, 14), 9.8, .3), (at(27, 77), 9.6, .5), (at(24, 21), 9.8, .7)]
        links = [(0, 1, 4), (0, 2, -4), (1, 2, 4), (1, 3, 3), (1, 4, 4), (0, 4, 4), (4, 5, 3), (1, 5, -3), (0, 6, 3), (0, 7, 4), (2, 6, 3), (4, 7, -3), (3, 5, 4), (2, 3, 4), (7, 6, -4)]
    P_ = U[np.where(palm & (dist[np.clip((U[:, 1] * ppm / 4).astype(int), 0, N // 4 - 1), np.clip((U[:, 0] * ppm / 4).astype(int), 0, N // 4 - 1)] > 8) & (al_ > 8))[0]]
    for _ in range(3):
        d_ = np.min([np.linalg.norm(P_ - f_[0], axis=1) - f_[1] for f_ in fl] + ([np.linalg.norm(P_ - q, axis=1) - 5 for q in S_[::10]] + [np.linalg.norm(P_ - c_, axis=1) - R_ for c_, R_ in L.free] if side == 0 else []) + ([np.linalg.norm(P_ - at(-31, 57), axis=1) - 14] if side == 0 else []), 0)
        k = int(np.argmax(d_))
        if d_[k] < 13:
            break
        o_ = np.argsort([np.linalg.norm(P_[k] - f_[0]) for f_ in fl])[:3]
        fl.append((P_[k], float(np.clip(d_[k] * .68, 6.5, 9.5)), L.rng.uniform(0, 1)))
        links += [(len(fl) - 1, int(o), 3 * (-1) ** int(o)) for o in o_]
        print('extra flower', P_[k].round(0), round(float(d_[k]), 1))
    L.avoid = [(f_[0], f_[1]) for f_ in fl]
    for a, b_, bow in links:
        L.vine(fl[a][0], fl[b_][0], bow, 8.8, 2.2, trim=(fl[a][1] * .87, fl[b_][1] * .87))
    edge_ = Os[al > 4]
    toedge = lambda c: edge_[np.argmin(((edge_ - c) ** 2).sum(1))]
    for c_, R, rot in fl:                           # sprays run on into the seams, nothing stops in the open net
        e_ = toedge(c_)
        g_ = np.linalg.norm(e_ - c_)
        if R + 4 < g_ < 34:
            L.vine(c_, e_, 2.5, 10, 1.9, trim=(R * .87, 0))
    L.FL.append((*cE, 11.))
    C_ = np.array([f_[0] for f_ in fl])
    fans = []
    for i, nm in enumerate(['index', 'middle', 'ring', 'pinky', 'thumb']):
        th = nm == 'thumb'
        sg = -1 if i % 2 else 1
        Rf = {'pinky': 7.0, 'ring': 7.8, 'thumb': 8.8}.get(nm, 8.2)
        ts = [1.02, 1.42, 1.86] if th else [.36, .98, 1.62]            # both pieces meet at the same places: the seam runs through the middle of a flower
        ts = [t + .05 * (i - 2) / 2 for t in ts]
        at_ = []
        for k_, t in enumerate(ts):
            e = axis(i, t, t + .01, 12.5 * sg, 2)[0]
            e = Os[np.argmin(((Os - e) ** 2).sum(1))]
            m_ = axis(i, t + (.10 if k_ % 2 else -.06), t + .11, 0, 2)[0]
            d_ = m_ - e
            at_.append((e, d_ / (np.linalg.norm(d_) + 1e-9), Rf * (.92 if k_ == len(ts) - 1 else 1.) * L.rng.uniform(.94, 1.06)))
            sg = -sg
        L.avoid += [(e_ + d1_ * R_ * .45, R_ * .62) for (e_, d1_, R_), k__ in zip(at_, [side == 1, side == 1 and i % 2 == 0, False]) if k__]
        j = int(np.argmin(((C_ - axis(i, .05 if not th else .5, .06 if not th else .51, 0, 2)[0]) ** 2).sum(1)))
        P = [C_[j], axis(i, .02 if not th else .45, .03 if not th else .46, 0, 2)[0], at_[0][0] + at_[0][1] * at_[0][2] * (.5 if side else .0)]
        P = resample(np.array(P), .3)
        q, q2 = np.linalg.norm(P - C_[j], axis=1), np.linalg.norm(P - at_[0][0], axis=1)
        P = P[(q > fl[j][1] * .87) & (q2 > (at_[0][2] * .55 if side else .4))]
        if len(P) > 12:
            L.path(np.column_stack([gaussian_filter1d(P[:, k_], 8, mode='nearest') for k_ in (0, 1)]), 9.5, 2.1)
        keep_ = [side == 1, side == 1 and i % 2 == 0, False]
        for k_, ((e0, d0, R0), (e1, d1, R1)) in enumerate(zip(at_[:-1], at_[1:])):             # the chain crosses the finger from flower to flower
            p0, p1 = e0 + d0 * R0 * (.6 if keep_[k_] else .04), e1 + d1 * R1 * (.6 if keep_[k_ + 1] else .04)
            L.vine(p0, p1, (1.8 if side else 2.6) * sg, 8.5, 2.6 if side else 2.3)
        e, d_, R0 = at_[-1]                                                   # and ends in the other seam below the nail
        tip = axis(i, 2.16, 2.17, 0, 2)[0]
        if side == 1 and not th:
            L.vine(e + d_ * R0 * .04, tip + d_ * 10., .8, 7.5, 1.9)
        elif side == 0 and not th:
            L.vine(e + d_ * R0 * .04, axis(i, 2.02, 2.03, 0, 2)[0] + d_ * 9., 1.2, 7.5, 1.9)
        fans += [a_ for a_, k__ in zip(at_, keep_) if k__]
    # side seams follow the outline, the wrist edge is hidden under the band
    on = al > -2.5
    k = np.where(~on)[0]
    if len(k):
        roll = (k[np.argmax(np.diff(np.concatenate([k, [k[0] + len(on)]])))] + 1) % len(on)
        Os, on, ulnar = np.roll(Os, -roll, 0), np.roll(on, -roll), np.roll(ulnar, -roll)
    # petals and leaves grow out of the finger seams all the way to the nail, in ones and twos, as in the macro photos
    from sdf import Hand, load
    hk_, Vr_ = Hand(load()).k, r['V'][used]
    nf_, tp_ = np.argmin(D, 1), np.full(len(U), 99.)
    for i, nm in enumerate(['index', 'middle', 'ring', 'pinky', 'thumb']):
        Rb, ob, Lb = hk_[nm + '2']
        m = (nf_ == i) & (D.min(1) < 2)
        tp_[m] = (Lb - (Vr_ - ob) @ Rb[:, 1])[m]
    Q0 = resample(Os[on], .5)
    T0_ = np.gradient(Q0, axis=0)
    T0_ /= np.linalg.norm(T0_, axis=1, keepdims=True) + 1e-9
    taken = [(e_, R_ * .62) for e_, d_, R_ in fans]
    main_, L.rng = L.rng, np.random.default_rng(77 + side)
    nn_of = lambda k: (lambda nn: nn if depth(Q0[k] + 2 * nn) >= depth(Q0[k] - 2 * nn) else -nn)(np.array([-T0_[k, 1], T0_[k, 0]]))
    room = np.zeros(len(Q0), bool)
    for k in range(len(Q0)):
        v_ = int(np.argmin(((U - Q0[k]) ** 2).sum(1)))
        room[k] = (17. if nf_[v_] == 4 else 12.) < tp_[v_] < 64 and not any(np.linalg.norm(Q0[k] - c_) < R_ + 3.4 for c_, R_ in taken)
    k = 12
    while k < len(Q0) - 30:
        if not room[k:k + 9].all():
            k += 2
            continue
        for _ in range(int(L.rng.choice([1, 2, 2])) if side else 0):      # half flowers side by side, their feet under the seam
            wd = L.rng.uniform(4.2, 6.2)
            m = k + int(wd / 2 / .5)
            if m + 6 >= len(Q0) or not room[k:m + 4].all():
                break
            nn = nn_of(m)
            an = np.arctan2(nn[1], nn[0]) + L.rng.normal() * .16
            M = np.array([[np.cos(an), np.sin(an)], [-np.sin(an), np.cos(an)]])
            L.petal(Q0[m], M, -.6, L.rng.uniform(3.7, 5.6) * (1 if side else .82), wd * .56, L.rng.random() < .8, .138)
            k = m + int(wd / 2 / .5)
        ln = int(L.rng.uniform(12, 19) / .5)                                                   # the outline runs on as a cord with leaves and comes home to the seam
        e_ = k
        while e_ < min(k + ln, len(Q0) - 2) and room[e_]:
            e_ += 1
        if e_ - k > 14:
            t = np.linspace(0, 1, 12)
            of = (2.4 + L.rng.uniform(.6, 1.6) * np.sin(np.pi * t)) * np.clip((1 - t) / .22, 0, 1) ** .6
            ks = (k - 2 + (e_ - k + 1) * t).astype(int)
            L.path(np.array([Q0[q] + nn_of(q) * o_ for q, o_ in zip(ks, of)]), 6.6, 1.9)
        k = e_ + int(L.rng.uniform(26, 50) if side else L.rng.uniform(40, 80))
    L.rng = main_
    for q_, (e, d_, R0) in enumerate(fans):
        L.fan(e, d_, R0 * (.84 if side else .72), 2 if q_ % 2 else 3, 1.35 if q_ % 2 else 1.9)
    for c_, R, rot in fl:
        L.flower(c_, R, rot)
    if side == 0:                                   # the set-in seam of the thumb crosses the palm from the side seam to the big flower
        T_ = np.array([at(x, y) for x, y in ((36, 22), (28, 34), (20, 44), (14, 54), (6, 62))])
        T_ = np.concatenate([toedge(T_[0])[None], T_])
        T_ = T_[0] + (T_[-1] - T_[0]) * np.linspace(0, 1, 6)[:, None] + np.array([[0, 0], [.6, .3], [-.3, .5], [.5, -.4], [-.4, .2], [0, 0]])
        T_ = resample(T_, .4)
        T_ = np.column_stack([gaussian_filter1d(T_[:, j], 8, mode='nearest') for j in (0, 1)])
        seam(L, T_, 1.15, True)
        L.path(T_ + [0, 1.2], 7.0, 1.7)
        seam(L, S_, .78, False, .7)
        L.FL += [(*q, 5.) for q in S_[::10]] + [(*c_, R_ + 1.) for c_, R_ in L.free]
    # loose net lies in folds: round the roots of the fingers, over the heel, above the band
    F_ = ([((-41, 70), (-33, 59), (-17, 68)), ((-41, 61), (-28, 57), (-16, 60)), ((10, 70), (16, 66), (22, 68)), ((30, 50), (20, 46), (12, 48)), ((30, 20), (22, 14), (12, 16)), ((4, -4), (2, 6), (3, 16)), ((-14, -6), (-12, 4), (-14, 12)), ((18, -6), (15, 3), (16, 10))] if side == 0 else
          [((-26, 82), (-16, 76), (-8, 78)), ((12, 84), (18, 78), (26, 82)), ((30, 60), (22, 56), (14, 58)), ((-34, 36), (-26, 32), (-16, 35)), ((4, -4), (2, 5), (3, 13)), ((-14, -6), (-12, 3), (-13, 10)), ((18, -6), (15, 3), (16, 11)), ((32, 34), (25, 30), (18, 32))])
    for pts in ():                                   # folds are real relief now, not drawing
        q = np.array([at(*v) for v in pts])
        if np.linalg.norm(np.diff(q, axis=0), axis=1).max() > 30:
            continue
        t = np.linspace(0, 1, 20)[:, None]
        q = q[0] * (1 - t) ** 2 + 2 * q[1] * t * (1 - t) + q[2] * t * t
        cl_ = np.min([np.linalg.norm(q - f_[0], axis=1) - f_[1] for f_ in fl], 0)
        ok = cl_ > -1.
        k_ = np.where(ok)[0]
        if len(k_) < 7:
            continue
        run = max(np.split(k_, np.where(np.diff(k_) > 1)[0] + 1), key=len)
        if len(run) < 7:
            continue
        q = q[run]
        h_ = L.rng.uniform(1.0, 1.9) + (.5 if pts[0][0] < -39 else 0)
        gather(L, q, lambda t, h_=h_: h_ * np.sin(np.pi * np.clip(t, 0, 1) ** .8) ** .8, L.rng.uniform(.36, .5), .8, .10)
    for i in range(5):                              # and across the joints, where the finger bends
        for tj0 in ():
            m = np.where((D[:, i] < 1.5) & (np.argmin(D, 1) == i) & (np.abs(tj[:, i] - tj0) < .06))[0]
            if len(m) < 12:
                continue
            o = uvw[m, i, 0]
            g = np.linspace(np.percentile(o, 4), np.percentile(o, 96), 8)
            q = np.array([U[m[np.argsort(np.abs(o - v) + 40 * np.abs(tj[m, i] - tj0 - .02 * np.sin(v)))[:4]]].mean(0) for v in g])
            if np.linalg.norm(np.diff(q, axis=0), axis=1).max() > 8:
                continue
            q = np.column_stack([gaussian_filter1d(q[:, k_], 1., mode='nearest') for k_ in (0, 1)])
            h_, e_ = L.rng.uniform(.45, .85), L.rng.uniform(.8, 1.2)
            gather(L, q, lambda t, h_=h_, e_=e_: h_ * np.sin(np.pi * np.clip(t, 0, 1) ** e_) ** .7, .45, .7, .09, .7)
    # the pattern runs on under the seams: flowers and leaves cut through by the scissors
    Q_ = resample(Os[on], .5)
    T_ = np.gradient(Q_, axis=0)
    T_ /= np.linalg.norm(T_, axis=1, keepdims=True) + 1e-9
    from sdf import Hand, load
    from rig import FING
    hk, Vr = Hand(load()).k, r['V'][used]
    nr_, tip_ = np.argmin(D, 1), np.full(len(U), 99.)
    for i, nm in enumerate(FING + ['thumb']):       # millimetres short of the fingertip
        Rb, ob, Lb = hk[nm + '2']
        m = (nr_ == i) & (D.min(1) < 2)
        tip_[m] = (Lb - (Vr - ob) @ Rb[:, 1])[m]
    k, free_ = 14, 0
    while k < len(Q_) - 14:
        R_ = L.rng.uniform(8.0, 10.2)
        q = Q_[k] + L.rng.normal(size=2) * .8
        tp_ = tip_[np.argmin(((U - q) ** 2).sum(1))]
        if tp_ < 75:
            R_ *= .78
        if tp_ < (17 if L.rng.random() < .05 else 75):        # the fingers carry little more than their chain of leaves, the nails stay clear
            k += 6
            continue
        F_ = np.array(L.FL)
        gap_ = (np.hypot(F_[:, 0] - q[0], F_[:, 1] - q[1]) - F_[:, 2]).min()
        if gap_ > R_ * .92 and k > free_:
            L.flower(q, R_, L.rng.uniform(0, 6), 7)
            k += int(L.rng.uniform(26, 38))
            free_ = k + int(L.rng.uniform(4, 30))
        else:
            k += 5
    fl_ = ulnar[on]
    fl_ = gaussian_filter1d(fl_.astype(float), 3) > .5
    for run in np.split(np.arange(len(fl_)), np.where(np.diff(fl_.astype(int)) != 0)[0] + 1):
        if len(run) > 6:
            if fl_[run[0]]:
                L.line(resample(Os[on][run], .3), .10, .06, .4, .3, .7)                       # two flat edges oversewn, no ridge
            else:
                def grow(q):
                    v = cKDTree(U).query(q)[1]
                    web = np.exp(-(tj[v].max(1) / .30) ** 2) * (al_[v] > 30)
                    return gaussian_filter1d((1 + np.where(np.argmin(D[v], 1) == 4, .35, .85) * np.exp(-(tip_[v] / 9.) ** 2)) * (1 - .86 * web), 8, mode='nearest')
                seam(L, Os[on][run], .64, False, .55, grow)
    # one flower drawn once and laid over both pieces: each shows its own half
    F = Lace(60, 60, 505)
    F.pitch, F.fine = L.pitch, L.fine
    F.flower(np.zeros(2), 8.6, .35, 8)
    for a_ in (.9, 2.5, 4.1, 5.5):                    # and its stems
        F.path(np.array([[np.cos(a_), np.sin(a_)], [1.8 * np.cos(a_ + .12), 1.8 * np.sin(a_ + .12)]]) * 8.4, 6.5, 1.9)
    ME = np.stack([tE, nE])
    rim = np.array([[np.cos(u), np.sin(u)] for u in np.linspace(0, 2 * np.pi, 40)]) * 8.3 @ ME + cE
    L.erase(rim)
    for S in F.S:
        if len(S):
            S = S.copy()
            S[:, :2], S[:, 2:4] = S[:, :2] @ ME + cE, S[:, 2:4] @ ME + cE
            L.S.append(S)
    for P, h in F.fill:
        L.fill.append((P @ ME + cE, None if h is None else (lambda q, h=h: h((q - cE) @ ME.T))))
    Oa, tj_ = U[loop], r['tj'][used][loop].max(1)
    tv = r['tj'][used]                              # the end of every finger is drawn together: crowded, crumpled net, thinning out over 6 mm
    from sdf import Hand, load
    from rig import FING
    hk, Vr = Hand(load()).k, r['V'][used]
    nr_ = np.argmin(D, 1)
    tv = np.zeros(len(Vr))
    for i, nm in enumerate(FING + ['thumb']):       # millimetres short of the fingertip
        Rb, ob, Lb = hk[nm + '2']
        tv = np.where(nr_ == i, Lb - (Vr - ob) @ Rb[:, 1], tv)
    c3 = f[(tv[f].mean(1) < 6.5) & (D[f].min(2).max(1) < 2)]
    ar = np.abs((lambda a_, b_: a_[:, 0] * b_[:, 1] - a_[:, 1] * b_[:, 0])(U[c3[:, 1]] - U[c3[:, 0]], U[c3[:, 2]] - U[c3[:, 0]])) / 2
    kk = 1.7 * np.clip(((4.4 if side == 1 else 6.2) - tv[c3].mean(1)) / (2.8 if side == 1 else 4.2), 0, 1) ** 1.3      # over the nail only the very end is drawn together
    nn_ = L.rng.poisson(ar * kk * 30)
    tri = np.repeat(np.arange(len(c3)), nn_)
    b3 = L.rng.dirichlet([1, 1, 1], len(tri))
    q = (U[c3[tri]] * b3[..., None]).sum(1)
    a, ln = L.rng.uniform(0, 6.28, len(q)), L.rng.uniform(.6, 1.5, len(q))
    d_ = np.column_stack([np.cos(a), np.sin(a)]) * ln[:, None] / 2
    rr = L.rng.uniform(.04, .075, len(q))
    L.S.append(np.column_stack([q - d_, q + d_, rr, rr, L.rng.uniform(.03, .16, len(q)), np.full(len(q), .3), np.full(len(q), .6), L.rng.uniform(.30, .62, len(q))]))
    cov, hei, kind = L.render(ppm, N, N, inside)
    save(piece, cov, hei, kind, ppm, False, L.ropes)


def seam(L, P, w, wide, heavy=.28, grow=None):
    """two raw edges of net sewn together: a soft dense ridge of crumpled mesh with lumps of the pattern in it"""
    main_, L.rng = L.rng, np.random.default_rng(11)      # its own dice: the layout of the flowers does not hang on the seams
    P = resample(P, .3)
    n = len(P)
    g_ = np.ones(n) if grow is None else grow(P)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    Nn = np.column_stack([-T[:, 1], T[:, 0]])
    rng = L.rng
    nz = lambda k: smooth(rng.normal(size=n), k)
    wid = w * np.clip(1 + (.26 if wide else .46) * nz(14) + (.18 if wide else .30) * nz(5), .40, 1.8) * g_
    mid = (.35 if wide else .34) * w * nz(13)
    L.line(P + Nn * mid[:, None], wid * .95, -.02, 0, .5, .06 if wide else np.clip(.02 + .16 * heavy + .10 * nz(5), .0, .34))      # felt
    if not wide:                                    # both raw edges rolled into one another: a firm woolly core
        L.ropes.append((P + Nn * mid[:, None], .92 * wid * np.clip(1 + .34 * nz(6), .6, 1.5), np.clip(.80 + .24 * nz(8), .35, 1.) * (.62 if heavy > .6 else 1.) * np.clip(g_ * 1.25 - .15, .2, 1.)))
        for sg in (-1, 1):
            o_ = mid + sg * .26 * wid + .12 * nz(6)
            L.line(P + Nn * o_[:, None], np.minimum(.30 * wid, .36) * np.clip(1 + .4 * nz(4), .4, 1.6), .10, .3, .6, np.clip(.56 + .30 * nz(3), .10, .92))
        ph_ = np.cumsum(.3 / np.clip(2.6 + .8 * nz(12), 1.4, 4.))
        for q in range(int(9 + 7 * heavy)):
            o_ = mid + wid * ((.50 + .16 * nz(9)) * np.sin(2 * np.pi * (ph_ + q / 9) + 1.2 * nz(7)) + .12 * nz(3))
            L.line(P + Nn * o_[:, None], rng.uniform(.045, .080), .20 + .10 * np.cos(2 * np.pi * (ph_ + q / 9)), .3, .6, np.clip(.66 + .4 * nz(4), .0, .97))
    for lay in range(2 if wide else 3):             # edges of net laid over each other, each with its cells pushed together its own way
        gather(L, P + Nn * (mid + ((lay - 1) * .28 if wide else rng.uniform(-.45, .45)) * w)[:, None], lambda t: np.interp(t, np.linspace(0, 1, n), wid * .95), rng.uniform(.42, .60) if wide else rng.uniform(.34, .80), .62 if wide else rng.uniform(.5, .85), .05 + (.03 if wide else .045) * lay, .25 if wide else .12)
    if not wide:                                    # crumpled cells: small uneven loops lying over each other, holes stay open between them
        m = int(n * .3 * w * (.34 + .12 * heavy))
        c = rng.uniform(1, n - 2, m)
        a = c.astype(int)
        q = P[a] + Nn[a] * (np.clip(rng.normal(size=m) * .55, -1.15, 1.15) * wid[a] + mid[a])[:, None]
        an = np.linspace(0, 2 * np.pi, 8)
        for k in range(m):
            rx, ry, th = rng.uniform(.34, .80), rng.uniform(.24, .52), rng.uniform(0, 3.14)
            u, v = rx * np.cos(an) * (1 + .18 * rng.normal(size=8)), ry * np.sin(an) * (1 + .18 * rng.normal(size=8))
            u[-1], v[-1] = u[0], v[0]
            o = np.outer(u * np.cos(th) - v * np.sin(th), T[a[k]]) + np.outer(u * np.sin(th) + v * np.cos(th), Nn[a[k]])
            L.line(q[k] + o, rng.uniform(.055, .105), rng.uniform(.06, .34), .3, .6, rng.uniform(.6, 1.))
        for sg in (1, -1):                          # the raw edge is worked over in small uneven scallops
            i = 1
            while i < n - 14:
                j = min(i + int(rng.integers(6, 14)), n - 1)
                if rng.random() < .82:
                    t = np.linspace(0, 1, 12)
                    k = i + (j - i) * t
                    b = np.column_stack([np.interp(k, np.arange(n), P[:, q_] + Nn[:, q_] * mid) for q_ in (0, 1)]) + np.column_stack([np.interp(k, np.arange(n), Nn[:, q_]) for q_ in (0, 1)]) * (sg * wid[i] * (.80 + rng.uniform(.25, .75) * np.sin(np.pi * t) ** .8))[:, None]
                    L.line(b, rng.uniform(.07, .14), .18, .3, .6, rng.uniform(.5, .95))
                i = j
    if not wide:                                    # knots of crumpled lace, a few millimetres apart
        knot = np.clip(.5 + .5 * nz(9), 0, 1.6)
        i = 2
        while i < n - 8:
            c0 = P[i] + Nn[i] * (mid[i] + rng.normal() * .45 * wid[i])
            for _ in range(int((3 + 1 * heavy) * knot[i])):
                an = rng.uniform(0, 6.28)
                t = np.linspace(0, 1, 9)
                b_ = rng.uniform(-4, 4)
                R_ = rng.uniform(.25, .75)
                q_ = c0 + rng.normal(size=2) * .32 + R_ * np.column_stack([np.cumsum(np.cos(an + b_ * t)), np.cumsum(np.sin(an + b_ * t))]) / 5.
                L.line(q_, rng.uniform(.05, .10), rng.uniform(.10, .34), .3, .6, rng.uniform(.35, .75))
            i += int(rng.integers(3, 9))
        m = int(n * .3 * (12 + 16 * heavy))
        c = rng.uniform(1, n - 2.001, m)
        a = c.astype(int)
        q = P[a] + (P[a + 1] - P[a]) * (c - a)[:, None] + Nn[a] * (rng.normal(size=m) * .42 * wid[a] + mid[a])[:, None]
        an = rng.normal(size=m) * .55
        ln = rng.uniform(.25, .9, m)
        d = (T[a] * np.cos(an)[:, None] + Nn[a] * np.sin(an)[:, None]) * ln[:, None]
        r = rng.uniform(.022, .060, m)
        L.S.append(np.column_stack([q - d / 2, q + d / 2, r, r, rng.uniform(.06, .32, m), np.full(m, .3), np.full(m, .8), rng.uniform(.35, .95, m)]))
    m = int(n * .3 * w * (4 if wide else 2.4))      # fuzz of cut ends
    c = rng.uniform(0, n - 1.001, m)
    a = c.astype(int)
    q = P[a] + (P[a + 1] - P[a]) * (c - a)[:, None] + Nn[a] * (np.clip(rng.normal(size=m) * .5, -1.2, 1.2) * wid[a] + mid[a])[:, None]
    an = rng.uniform(0, 6.28, m)
    d = np.column_stack([np.cos(an), np.sin(an)]) * rng.uniform(.3, .9, m)[:, None]
    r = rng.uniform(.022, .050, m)
    L.S.append(np.column_stack([q - d / 2, q + d / 2, r, r, rng.uniform(.08, .2, m), np.zeros(m), np.full(m, .6), rng.uniform(.35, .8, m)]))
    m = int(n * .3 * (5 if wide else 4))              # the net beside the seam is gathered too: crowded and crumpled, thinning out over a few millimetres, here more, there less
    c = rng.uniform(0, n - 1.001, m)
    a = c.astype(int)
    pile = np.clip(.55 + .55 * nz(16) + .3 * nz(5), .0, 1.6)
    o = rng.exponential(1.25 if wide else 1.05, m) * pile[a] * rng.choice([-1, 1], m)
    o = o + np.sign(o) * wid[a] * .7
    q = P[a] + (P[a + 1] - P[a]) * (c - a)[:, None] + Nn[a] * o[:, None]
    an = rng.normal(size=m) * .5 + np.pi / 2 * (rng.random(m) < .6)
    ln = rng.uniform(.3, .75, m)
    d = (T[a] * np.cos(an)[:, None] + Nn[a] * np.sin(an)[:, None]) * ln[:, None]
    r = rng.uniform(.04, .075, m)
    L.S.append(np.column_stack([q - d / 2, q + d / 2, r, r, rng.uniform(.0, .10, m), np.full(m, .3), np.full(m, .6), rng.uniform(.35, .85, m)]))
    for k in range(2):               # the sewing thread and pulled yarns
        off = mid + wid * (.45 * rng.normal() + .22 * nz(7))
        L.line(P + Nn * off[:, None], rng.uniform(.07, .11), .20, .34, .6, np.clip(.40 + .40 * nz(6), 0, .95), jitter=.02)
    if wide:                                        # a strip of lace set in between two cords
        for sg in (1, -1):
            L.cord(P + Nn * (mid + sg * wid * .95)[:, None], .07, .16, .7)
    for sg in ((1, -1) if wide else ()):              # small scallops along the inset strip
        i = 1
        while i < n - 9:
            j = i + int(rng.integers(6, 9))
            j = min(j, n - 1)
            t = np.linspace(0, 1, 12)
            k = i + (j - i) * t
            b = np.column_stack([np.interp(k, np.arange(n), P[:, q_] + Nn[:, q_] * mid) for q_ in (0, 1)]) + np.column_stack([np.interp(k, np.arange(n), Nn[:, q_]) for q_ in (0, 1)]) * (sg * wid[i] * (.95 + .75 * np.sin(np.pi * t)))[:, None]
            L.line(b, .075, .16, 0, 1., .85)
            i = j
    L.rng = main_


def gather(L, P, w, comp=.42, op=.85, z=.10, edge=1.):
    """net pushed together into a fold: a second layer whose cells are squeezed across the fold, one crisp edge and one soft one. w(t) half width"""
    P = resample(P, .25)
    n = len(P)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    Nn = np.column_stack([-T[:, 1], T[:, 0]])
    rng = L.rng
    Ls = (n - 1) * .25
    wid = w(np.linspace(0, 1, n))
    p, R_ = L.pitch, L.pitch / np.sqrt(3)
    W = wid.max() / comp
    i, j = np.meshgrid(np.arange(-1, int(Ls / p) + 2), np.arange(-int(W / (1.5 * R_)) - 1, int(W / (1.5 * R_)) + 2), indexing='ij')
    i, j = i.ravel(), j.ravel()
    cx, cy = (i + .5 * (j % 2)) * p + rng.uniform(0, p), j * 1.5 * R_
    an = np.radians([30, 90, 150, 330])
    dr = rng.uniform(-.5, .5)

    def put(x, y):
        k = np.clip(x / .25, 0, n - 1.001)
        a = k.astype(int)
        f = (k - a)[:, None]
        y = y * comp * (1 + .25 * np.sin(x * .7 + y * .4))
        return P[a] * (1 - f) + P[a + 1] * f + (Nn[a] * (1 - f) + Nn[a + 1] * f) * y[:, None], np.abs(y) < wid[a], x / Ls
    for u, v, r in ((0, 3, .066), (0, 1, .052), (1, 2, .052)):
        A, ka, ta = put(cx + R_ * np.cos(an[u]) + dr * cy * .2, cy + R_ * np.sin(an[u]))
        B, kb, tb = put(cx + R_ * np.cos(an[v]) + dr * cy * .2, cy + R_ * np.sin(an[v]))
        m = ka & kb & (np.linalg.norm(A - B, axis=1) < 2.2) & (ta > .01) & (ta < .99)
        A, B = A[m], B[m]
        k = len(A)
        L.S.append(np.column_stack([A + rng.normal(size=(k, 2)) * .03, B + rng.normal(size=(k, 2)) * .03, np.full(k, r), np.full(k, r), np.full(k, z), np.full(k, .3), np.full(k, .2), np.clip(op + .1 * rng.normal(size=k), .3, 1)]))
    for sg, m in ((1, edge), (-1, edge * .45)):      # where the cloth turns over, threads pile up
        for q in range(int(7 * m + .5)):
            o = sg * (wid - .05 - .10 * q * np.clip(wid, 0, 1)) + .05 * smooth(rng.normal(size=n), 5)
            L.line(P + Nn * o[:, None], rng.uniform(.045, .08), z + .05, .4, .6, rng.uniform(.4, .8) * np.clip(wid / (wid.max() + 1e-6) * 2.2, 0, 1), jitter=.015)


def ruffle():
    from scipy.interpolate import CubicSpline
    W, Hh = 99., 37.
    L = Lace(W, Hh, 7, True)
    L.pitch, L.fine = .84, 1.08
    L.full, L.sheer = .66, .62
    L.dens = .70
    top = Hh - 2.0
    sc = lambda x: top - 7.2 * (1 - np.sqrt(np.clip(1 - (2 * np.mod(x / 33., 1) - 1) ** 2, 0, 1)) ** .85)      # round scallops
    dot = lambda c, r: L.leaf(np.array(c, float) + [-.55 * r, .95 * r], np.array(c, float) + [.45 * r, -1.0 * r], r * 1.05)
    dot_ = lambda c, r: (lambda P: (L.erase(P), L.weave(P[:-1], .3, None, .34, .14), L.cord(P, .10)))(np.column_stack([c[0] + r * np.cos(np.linspace(0, 6.2832, 18)), c[1] + r * .9 * np.sin(np.linspace(0, 6.2832, 18))]))
    F = [(15.9, 22.0, 8.8, .25, 7), (49.8, 22.8, 8.4, .9, 7), (82.0, 21.8, 8.9, .5, 7)]
    f_ = [(33.6, 14.2, 5.6, .2, 6), (66.0, 13.2, 5.9, .7, 6), (98.4, 14.6, 5.5, .4, 6)]
    A_ = F + f_
    L.avoid = [(np.array([c[0] + d, c[1]]), c[2]) for c in A_ for d in (-W, 0, W)]
    o = sorted(A_)
    for k in range(len(o)):                          # the stem runs from flower to flower round the whole strip
        c, d = o[k], o[(k + 1) % len(o)]
        L.vine((c[0], c[1]), (d[0] + (W if k == len(o) - 1 else 0), d[1]), 2.4 * (-1) ** k, 7.4, 2.0, trim=(c[2] * .87, d[2] * .87))
    for m, (cx, cy, R, rot, n) in enumerate(F):
        g = 1 if m % 2 else -1
        L.vine((cx, cy), (cx + g * 4.5, 1.5), 2.6 * g, 7.2, 1.9, trim=(R * .87, 0))          # up into the gathers
        L.vine((cx, cy), (cx - g * 9.5, sc(cx - g * 9.5) - .8), -1.8 * g, 6.2, 1.7, trim=(R * .87, 0))      # and down to the hem on both sides
        L.vine((cx, cy), (cx + g * 11.0, sc(cx + g * 11.0) - .8), 2.2 * g, 6.6, 1.7, trim=(R * .87, 0))
    for cx, cy, R, rot, n in f_:
        L.vine((cx, cy), (cx + 1.5, 1.5), 1.2, 6.4, 1.7, trim=(R * .87, 0))
    for cx, cy, R, rot, n in A_:
        L.flower((cx, cy), R, rot, n, True)
    for x0, y1, h_, c_ in ():                        # the folds are real
        dx = L.rng.normal() * 1.2
        t = np.linspace(0, 1, 16)
        q = np.column_stack([x0 + dx * t ** 2 + .3 * np.sin(5 * t + x0), t * y1])
        gather(L, q, lambda t, h_=h_: h_ * (1 - .75 * t ** 1.5) * np.clip((1 - t) * 6, 0, 1), c_, .7, .06, .5)
    x = 0.
    while x < W - 2:
        x += L.rng.uniform(1.6, 5.2)
        ln_, wd_ = L.rng.uniform(3.5, 10.5), L.rng.uniform(.5, 1.7)
        for _ in range(int(L.rng.integers(5, 11))):
            t = np.linspace(0, 1, 12)
            u_ = L.rng.normal() * .6
            k_ = L.rng.uniform(.5, 1.)
            q = np.column_stack([x + wd_ * u_ * t ** 1.4 + .10 * smooth(L.rng.normal(size=12), 2), .2 + ln_ * k_ * t])
            L.line(q, .075 * (1 - .55 * t), .14, .3, .6, .85 * (1 - .75 * t ** 2), jitter=.03)
    # the edging: a stout cord and a close comb of short knotted bars
    x = np.linspace(0, W, 980)
    P = resample(np.column_stack([x, sc(x)]), .15)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    n = np.column_stack([-T[:, 1], T[:, 0]])
    n = n * np.sign(n[:, 1:2])
    for o_, r_ in ((.95, .10), (.66, .13), (.38, .14), (.10, .16)):
        L.cord(P - n * o_, r_)
    for i in range(1, len(P) - 2, 2):               # the border is worked over crosswise
        L.line(np.array([P[i] - n[i] * 1.0, P[i] + n[i] * .12]) + L.rng.normal(size=(2, 2)) * .03, L.rng.uniform(.05, .08), L.rng.uniform(.18, .34), .3, 1., .9)
    i = 2
    while i < 0:
        j = i + int(L.rng.integers(5, 9))
        t = np.linspace(0, 1, 11)
        k = i - 1 + (j - i + 2) * t
        b_ = np.column_stack([np.interp(k, np.arange(len(P)), P[:, q_]) for q_ in (0, 1)]) + np.column_stack([np.interp(k, np.arange(len(P)), n[:, q_]) for q_ in (0, 1)]) * (L.rng.uniform(.75, 1.35) * np.sin(np.pi * t) ** .55)[:, None]
        L.cord(b_, L.rng.uniform(.10, .135), .16, .95)
        i = j
    for i in np.arange(2, len(P) - 3, 5):
        k = L.rng.uniform(.66, 1.0)
        a, b_ = P[i] + n[i] * .05, P[i] + n[i] * 1.35 * k + T[i] * L.rng.normal() * .06
        L.line(resample(np.array([a, b_]), .2), L.rng.uniform(.15, .20), .16, 0, 1., .92, jitter=.05)
        L.line(np.array([b_ - T[i] * .14, b_ + T[i] * .14]), L.rng.uniform(.22, .30), .2, 0, 1.)
        for _ in range(3):
            a_ = L.rng.uniform(0, 6.28)
            q = b_ + (a - b_) * L.rng.random()
            L.line(np.array([q, q + np.array([np.cos(a_), np.sin(a_)]) * L.rng.uniform(.25, .6)]), .022, .1, 0, 1., .45)
    inside = lambda q: q[:, 1] < sc(np.mod(q[:, 0], W)) - 1.4
    cov, hei, kind = L.render(3072 / W, 3072, int(round(3072 / W * Hh)), inside)
    save('ruffle', cov, hei, kind, 3072 / W, True)


def band():
    """a woven tape: fine slanting rib, squeezed into uneven puckers, worked over in places with thicker yarn, stray fibres"""
    W, Hh = 34., 9.5
    L = Lace(W, Hh, 9, True)
    ppm = 1024 * 2 / W
    rng = L.rng
    warp = lambda x, y: y + .30 * np.sin(2 * np.pi * (3 * x / W) + 1) + .16 * np.sin(2 * np.pi * (8 * x / W + y / 9.)) + .09 * np.sin(2 * np.pi * (19 * x / W - y / 5.))
    for y0 in np.arange(-.4, Hh + .4, .30):            # weft
        x = np.linspace(0, W, 260)
        k = np.round(rng.uniform(4, 9))
        y = warp(x, y0 + .06 * np.sin(2 * np.pi * k * x / W + rng.uniform(0, 6)))
        L.line(np.column_stack([x, y]), .15 * (1 + .25 * np.sin(2 * np.pi * (k + 7) * x / W + y0 * 5)), .12, .40, .5, .95)
    n = 74                                          # fine twill over the whole width, drawn in a little where the tape puckers
    for i in range(n):
        for up in (0,):
            x0 = W * (i / n + .0012 * rng.normal())
            y = np.linspace(-.2, Hh + .2, 30)
            x = x0 + .34 * y + .10 * smooth(rng.normal(size=30), 5)
            for o in (-.10, .10):
                L.line(np.column_stack([x + o, y]), rng.uniform(.06, .10), .20 + .12 * rng.random(), .3, .5, rng.uniform(.5, 1.))
    x = np.linspace(0, W, 700)                       # over a third of the round the lace of the hand is caught in the band
    for x0 in (1.5, 3.6, 12.5, 14.0, 21.5, 27.0, 29.4):         # the lace of the hand is caught in the band in crumpled bunches
        for _ in range(44):
            c = np.array([x0 + rng.normal() * 1.1, Hh * (.36 + .20 * rng.normal())])
            t = np.linspace(0, 1, 14)
            a_, b_ = rng.uniform(0, 6.28), rng.uniform(-3.4, 3.4)
            r_ = rng.uniform(.5, 1.5)
            q = c + r_ * np.column_stack([np.cumsum(np.cos(a_ + b_ * t)), np.cumsum(np.sin(a_ + b_ * t))]) / 7.
            L.line(q, rng.uniform(.035, .085), rng.uniform(.42, .72), .4, 1., rng.uniform(.8, 1.))
    for _ in range(5):
        x0, ln_ = rng.uniform(0, W), rng.uniform(3, 7)
        t = np.linspace(0, 1, 60)
        q = np.column_stack([x0 + ln_ * t, rng.uniform(3, Hh - 3) + rng.uniform(.5, 1.4) * np.sin(2 * np.pi * rng.integers(2, 4) * t + rng.uniform(0, 6))])
        L.line(q, .11, .42, .5, 1., .85)
    for _ in range(110):
        a, ln = rng.uniform(0, 6.28), rng.uniform(.5, 1.8)
        c = np.array([rng.uniform(0, W), rng.uniform(.2, Hh - .2)])
        b = a + rng.normal() * .8
        q = np.array([c, c + ln * .5 * np.array([np.cos(a), np.sin(a)]), c + ln * .5 * np.array([np.cos(a) + np.cos(b), np.sin(a) + np.sin(b)])])
        L.line(resample(q, .2), .035, .46, .0, .5, .6)
    for x0, k_, w_ in ((3., .56, 1.5), (6.2, .48, 1.3), (14., .60, 1.6), (17.3, .46, 1.3), (25.5, .55, 1.5), (30.4, .50, 1.4)):      # petals and leaves sewn over the edge
        for sg in (-1, 1):
            a_, b_ = np.array([x0, -.3]), np.array([x0 + sg * rng.uniform(.9, 1.7), Hh * k_ * rng.uniform(.8, 1.1)])
            u = np.linspace(0, 1, 26)
            wd = w_ * np.sin(np.pi * u ** .8) ** .8 * .62
            n_ = np.array([-(b_ - a_)[1], (b_ - a_)[0]]) / np.linalg.norm(b_ - a_)
            up, dn = a_ + (b_ - a_) * u[:, None] + n_ * wd[:, None], a_ + (b_ - a_) * u[:, None] - n_ * wd[:, None]
            P_ = np.concatenate([up, dn[::-1][1:]])
            for v in np.arange(0, 1, .055):
                L.line(np.array([up[int(v * 25)], dn[int(v * 25)]]) + rng.normal(size=(2, 2)) * .04, .085, .50, .3, .5, .9)
            for off in (0, .09):
                L.line(P_ + off + rng.normal(size=P_.shape) * .025, .13, .66, .4, 1., 1.)
    S = np.concatenate(L.S)
    Hp = int(round(ppm * Hh))
    cov, hei, kind = (np.zeros((Hp, 2048), np.float32) for _ in range(3))
    splat(cov, hei, kind, S, ppm, True)
    y = (np.arange(Hp) + .5) / ppm
    x = (np.arange(2048) + .5) / ppm
    X_, Y_ = np.meshgrid(x, y)
    k_ = 2 * np.pi / W
    rid = lambda n, m, p: 1 - np.abs(np.sin(k_ * n * X_ / 2 * 2 + m * Y_ + p + .9 * np.sin(k_ * 2 * X_ + Y_ * .5 + p) + .5 * np.sin(k_ * 7 * X_ - Y_ * .9)))      # sharp crowns, soft valleys
    lum_ = lambda a, b, p: .5 + .5 * np.sin(k_ * a * X_ + b * Y_ + p + 1.3 * np.sin(k_ * (a // 2) * X_ - .6 * Y_ + p))
    m_ = lum_(5, .5, .4) * lum_(3, -.3, 2)
    mac = (.18 + .42 * m_) * rid(9, .22, 0) + (.10 + .40 * (1 - m_)) * rid(13, -.35, 1.7) + .30 * lum_(11, 1.1, 1) * lum_(8, -.9, 3) + .10 * lum_(29, 1.9, 2)
    mac = mac * (.55 + .45 * np.sin(np.pi * np.clip(Y_ / Hh, 0, 1)))
    from scipy.ndimage import gaussian_filter
    mac = gaussian_filter(mac, 4, mode=['nearest', 'wrap'])
    hei = (gaussian_filter(np.clip(hei, 0, .85), 1.3, mode=['nearest', 'wrap']) * .40 + .15 * (mac - .02) + .09).astype(np.float32)
    e0 = .42 + .10 * np.sin(k_ * 9 * x) * np.sin(k_ * 2 * x + 1) + .07 * np.sin(k_ * 17 * x + 1.5 * np.sin(k_ * 3 * x)) + .03 * np.sin(k_ * 41 * x + 2 * np.sin(k_ * 5 * x))      # uneven selvedge
    e = np.clip((np.minimum(y[:, None] - e0, Hh - e0 - y[:, None])) * 4 + .5, 0, 1)
    save('band', np.maximum(cov, .96) * np.maximum(e, .0), hei, kind, ppm, True)


if __name__ == '__main__':
    {'ruffle': ruffle, 'band': band}.get(sys.argv[1], lambda: glove(sys.argv[1]))()
