"""Reference mesh in the hero pose: even triangles, seam-split into a dorsal and a palmar glove piece.
Writes work/rest.npz: V,F, side (1 dorsal, 0 palmar) per face, glove mask per face, per-vertex anatomy attributes."""
import sys, time, json
sys.path.insert(0, 'tools')
import numpy as np
from numba import njit
from sdf import *
from mesh import *
T0 = time.time()
log = lambda *a: print(*a, round(time.time() - T0, 1), 's', flush=True)
h = float(sys.argv[1]) if len(sys.argv) > 1 else 1.15
hd = Hand(load())
ax = hd.k['arm'][0][:, 1]                       # points from forearm to hand
T = hd.T


@njit(cache=True)
def pick(E, ok, ptr, ind, n):
    lock = np.zeros(n, np.bool_)
    mp = np.arange(n)
    cnt = 0
    mark = np.full(n, -1)
    for e in range(len(E)):
        if not ok[e]:
            continue
        a, b = E[e]
        if lock[a] or lock[b]:
            continue
        bad = False
        c = 0
        for i in range(ptr[a], ptr[a + 1]):
            mark[ind[i]] = e
            bad |= lock[ind[i]]
        for i in range(ptr[b], ptr[b + 1]):
            bad |= lock[ind[i]]
            c += mark[ind[i]] == e
        if bad or c != 2:
            continue
        mp[b] = a
        cnt += 1
        lock[a] = lock[b] = True
        for i in range(ptr[a], ptr[a + 1]):
            lock[ind[i]] = True
        for i in range(ptr[b], ptr[b + 1]):
            lock[ind[i]] = True
    return mp, cnt


def collapse(P, F, epsf, it):
    for _ in range(it):
        E = edges_of(F)
        L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
        ok = L < epsf((P[E[:, 0]] + P[E[:, 1]]) / 2)
        o = np.argsort(L)
        A = adj(F, len(P), False)
        mp, cnt = pick(E[o], ok[o], A.indptr, A.indices, len(P))
        m = np.nonzero(mp != np.arange(len(P)))[0]
        P = P.copy()
        P[mp[m]] = (P[mp[m]] + P[m]) / 2
        F = clean(mp[F])
        P, F, _ = compact(P, F)
        if cnt < 30:
            break
    return P, F


along = lambda p: (p - T) @ ax                  # mm above the wrist, negative on the forearm
target = lambda p: h * np.interp(-along(p), [35, 90], [.66, 2.3])
far = T - ax * 300
lo = np.minimum(far - 45, [-75, -120, -75])
hi = np.maximum(far + 45, [90, 118, 85])
V, F = polygonize(lambda p: hd(p), lo, hi, h)
log('poly', len(V))
V, F = collapse(V, F, target, 14)
log('collapse', len(V))
F = orient(V, F, hd.grad)
V = relax(V, F, hd, 3)
F = flips(V, F, 2)
V = relax(V, F, hd, 6)
keep = along(V) > -285                          # open the far end of the arm
F = F[keep[F].all(1)]
V, F, _ = compact(V, F)
log('relaxed', len(V), len(F))


# ---- dorsalness: signed height over the mid-lateral line of whichever part a vertex belongs to
def attributes(V):
    D = np.stack([chain_eval(V, *hd.ch[f][:3], hd.ch[f][4], hd.ch[f][5])[0] for f in FING + ['thumb']], 1)
    n = len(V)
    phi = np.zeros(n)
    tj = np.zeros((n, 5))
    uv = np.zeros((n, 5, 2))
    for i, f in enumerate(FING + ['thumb']):
        C, R, Hh, ts, cap, ex = hd.ch[f]
        _, t, w = chain_eval(V, C, R, Hh, cap, ex)
        tj[:, i] = np.interp(t, np.arange(len(ts)), ts) - (0 if f == 'thumb' else 1)
        uv[:, i] = w
    q = (V - T) @ hd.Rh
    # palm mid surface follows the metacarpal arch
    mid = np.interp(q[:, 0], [-42, -30, -15, 4, 18, 30, 42], [-9, -7, -3.5, -2.5, -6, -14, -20])
    ph = q[:, 2] - mid
    w = np.exp(-np.maximum(D, 0) / 1.2)
    on = np.where(np.arange(5) < 4, np.clip((tj - .12) / .45, 0, 1), np.clip((tj - .35) / .6, 0, 1))
    w = w * on
    s = np.maximum(w.sum(1), 1)
    pw = 1 - np.minimum(w.sum(1), 1)
    phi = (uv[..., 1] * w).sum(1) / s + ph * pw
    return phi, D, tj, uv, q


phi, D, tj, uv, q = attributes(V)
A = adj(F, len(V))
for _ in range(25):
    phi = .5 * phi + .5 * (A @ phi)
phi[np.abs(phi) < 1e-4] = 1e-4
# insert the seam line phi=0 as real edges on the gloved part
E = edges_of(F)
cut = (phi[E[:, 0]] * phi[E[:, 1]] < 0)
# snap vertices very near the line so that no slivers appear
t = phi[E[:, 0]] / (phi[E[:, 0]] - phi[E[:, 1]])
zero = np.zeros(len(V), bool)
for s, tt in ((0, t), (1, 1 - t)):
    b = cut & (tt < .28)
    zero[E[b, s]] = True
phi[zero] = 0
cut = (phi[E[:, 0]] * phi[E[:, 1]] < 0)
Ec = E[cut]
t = phi[Ec[:, 0]] / (phi[Ec[:, 0]] - phi[Ec[:, 1]])
nid = {(a, b): len(V) + i for i, (a, b) in enumerate(Ec.tolist())}
V = np.concatenate([V, V[Ec[:, 0]] * (1 - t)[:, None] + V[Ec[:, 1]] * t[:, None]])
phi = np.concatenate([phi, np.zeros(len(Ec))])
key = lambda a, b: nid.get((a, b) if a < b else (b, a))
out = []
for f in F.tolist():
    m = [key(f[i], f[(i + 1) % 3]) for i in range(3)]
    c = sum(x is not None for x in m)
    if c == 0:
        out.append(f)
    elif c == 1:
        i = next(k for k in range(3) if m[k] is not None)
        a, b, d = f[i], f[(i + 1) % 3], f[(i + 2) % 3]
        out += [[a, m[i], d], [m[i], b, d]]
    else:
        i = next(k for k in range(3) if m[k] is None)
        a, b, d = f[i], f[(i + 1) % 3], f[(i + 2) % 3]
        mb, ma = m[(i + 1) % 3], m[(i + 2) % 3]
        out += [[d, ma, mb], [a, b, mb], [a, mb, ma]]
F = np.array(out)
for _ in range(3):                               # settle new vertices on the surface
    n = vnorm(V, F)
    V = V - n * np.clip(hd(V), -.5, .5)[:, None]
side = (phi[F].sum(1) > 0).astype(np.int8)
_, D, tj, uv, q = attributes(V)
glove = (along(V)[F] > -4.5).all(1)
bad = 0
for s in (0, 1):                                 # each piece must be one disc
    G = F[glove & (side == s)]
    e, c = np.unique(np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1), axis=0, return_counts=True)
    from scipy.sparse.csgraph import connected_components
    nc, lab = connected_components(adj(G, len(V), False))
    sizes = np.sort(np.bincount(lab[np.unique(G)]))[::-1][:4]
    print('piece', s, 'faces', len(G), 'components', (sizes > 0).sum(), sizes, 'euler', len(np.unique(G)) - len(e) + len(G), 'nonmanifold', (c > 2).sum())
el = np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)
print('verts', len(V), 'faces', len(F), 'edge mm', np.round(np.percentile(el[glove], [1, 50, 99]), 2))
np.savez('work/rest.npz', V=V, F=F, side=side, glove=glove, phi=phi, D=D, tj=tj, uv=uv, q=q, along=along(V))
log('done')
