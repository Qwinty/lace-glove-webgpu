"""Marching tetrahedra on a sparse grid, then tangential relaxation and projection back onto the implicit surface."""
import numpy as np
import scipy.sparse as sp


def polygonize(f, lo, hi, h, B=6):
    lo = np.array(lo, float)
    n = np.ceil((np.array(hi) - lo) / h).astype(int) + 1
    nb = (n + B - 1) // B
    g = np.stack(np.meshgrid(*[np.arange(k) for k in nb], indexing='ij'), -1).reshape(-1, 3)
    g = g[np.abs(f(lo + (g * B + B / 2) * h)) < B * h + 1.5]
    off = np.stack(np.meshgrid(*[np.arange(B)] * 3, indexing='ij'), -1).reshape(-1, 3)
    cells = (g[:, None] * B + off[None]).reshape(-1, 3)
    cor = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    allv = (cells[:, None] + cor[None]).reshape(-1, 3)
    k = (allv[:, 0] * (n[1] + B + 2) + allv[:, 1]) * (n[2] + B + 2) + allv[:, 2]
    _, idx, inv = np.unique(k, return_index=True, return_inverse=True)
    V = allv[idx]
    val = f(lo + V * h)
    val = np.where(np.abs(val) < 1e-6, 1e-6, val)
    tets = np.array([[0, 5, 1, 6], [0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6]])
    T = inv.reshape(-1, 8)[:, tets].reshape(-1, 4)
    s = val[T] < 0
    m = s.sum(1)
    edge = lambda a, b: np.stack([np.minimum(a, b), np.maximum(a, b)], -1)
    tris = []
    for cnt in (1, 3):
        q = T[m == cnt]
        ss = s[m == cnt]
        o = np.argmax(ss if cnt == 1 else ~ss, 1)
        r = np.arange(len(q))
        oth = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])[o]
        tris.append(np.stack([edge(q[r, o], q[r, oth[:, i]]) for i in range(3)], 1))
    q = T[m == 2]
    ss = s[m == 2]
    order = np.argsort(~ss, axis=1, kind='stable')
    a, b, c, d = q[np.arange(len(q))[:, None], order].T
    e = np.stack([edge(a, c), edge(a, d), edge(b, d), edge(b, c)], 1)
    tris += [e[:, [0, 1, 2]], e[:, [0, 2, 3]]]
    E = np.concatenate(tris)
    ue, inv = np.unique((E[..., 0].astype(np.int64) * len(V) + E[..., 1]).reshape(-1), return_inverse=True)
    a = ue // len(V)
    b = ue % len(V)
    t = (val[a] / (val[a] - val[b]))[:, None]
    return lo + h * (V[a] * (1 - t) + V[b] * t), inv.reshape(-1, 3)


def compact(P, F):
    used = np.unique(F)
    m = -np.ones(len(P), int)
    m[used] = np.arange(len(used))
    return P[used], m[F], used


def clean(F):
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    q = np.sort(F, 1).astype(np.int64)
    n = int(F.max()) + 1
    _, i = np.unique((q[:, 0] * n + q[:, 1]) * n + q[:, 2], return_index=True)
    return F[np.sort(i)]


def edges_of(F):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1).astype(np.int64)
    n = int(F.max()) + 1
    k = np.unique(e[:, 0] * n + e[:, 1])
    return np.stack([k // n, k % n], 1)


def collapse_short(P, F, eps, it=12):
    """edge collapse with a link condition: evens out marching slivers without tearing the surface"""
    for _ in range(it):
        E = edges_of(F)
        L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
        E = E[np.argsort(L)]
        L = np.sort(L)
        E = E[L < eps]
        if not len(E):
            break
        A = adj(F, len(P), False)
        ind, ptr = A.indices, A.indptr
        lock = np.zeros(len(P), bool)
        mp = np.arange(len(P))
        cnt = 0
        for a, b in E:
            if lock[a] or lock[b]:
                continue
            na = ind[ptr[a]:ptr[a + 1]]
            nb = ind[ptr[b]:ptr[b + 1]]
            if lock[na].any() or lock[nb].any():
                continue
            if len(np.intersect1d(na, nb)) != 2:
                continue
            mp[b] = a
            P[a] = (P[a] + P[b]) / 2
            lock[na] = True
            lock[nb] = True
            lock[a] = lock[b] = True
            cnt += 1
        F = clean(mp[F])
        if cnt < 5:
            break
    P, F, _ = compact(P, F)
    return P, F


def orient(P, F, g):
    """consistent winding by walking across shared edges, then one global vote per component against the gradient"""
    from scipy.sparse.csgraph import breadth_first_order, connected_components
    m = len(F)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).astype(np.int64)
    fid = np.tile(np.arange(m), 3)
    dr = e[:, 0] < e[:, 1]
    s = np.sort(e, 1)
    k = s[:, 0] * len(P) + s[:, 1]
    o = np.argsort(k, kind='stable')
    same = k[o][1:] == k[o][:-1]
    i, j = o[:-1][same], o[1:][same]
    rel = np.where(dr[i] == dr[j], -1., 1.)                      # same direction means opposite winding
    G = sp.coo_matrix((np.r_[rel, rel], (np.r_[fid[i], fid[j]], np.r_[fid[j], fid[i]])), (m, m)).tocsr()
    G.data = np.sign(G.data)
    B = abs(G)
    n, lab = connected_components(B)
    sg = np.ones(m)
    for c in range(n):
        order, pred = breadth_first_order(B, np.argmax(lab == c), directed=False)
        r = np.ones(m)
        r[order[1:]] = np.asarray(G[pred[order[1:]], order[1:]]).ravel()
        for f, q in zip(order[1:].tolist(), pred[order[1:]].tolist()):
            sg[f] = sg[q] * r[f]
    nn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    v = np.bincount(lab, (nn * g(P[F].mean(1))).sum(1) * sg, n)
    sg = sg * np.sign(v)[lab]
    F = F.copy()
    F[sg < 0] = F[sg < 0][:, ::-1]
    return F


def adj(F, n, norm=True):
    E = edges_of(F)
    i = np.concatenate([E[:, 0], E[:, 1]])
    j = np.concatenate([E[:, 1], E[:, 0]])
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), (n, n)).tocsr()
    if not norm:
        return A
    return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def vnorm(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n = np.zeros_like(P)
    for i in range(3):
        for k in range(3):
            n[:, k] += np.bincount(F[:, i], fn[:, k], len(P))
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def relax(P, F, f, it=8, smooth=.6):
    A = adj(F, len(P))
    for _ in range(it):
        L = A @ P - P
        n = vnorm(P, F)
        P = P + smooth * (L - n * (L * n).sum(1, keepdims=True))
        n = vnorm(P, F)
        P = P - n * np.clip(f(P), -.6, .6)[:, None] * .9
    return P


def flips(P, F, it=3):
    """edge flips towards valence 6"""
    for _ in range(it):
        val = np.bincount(edges_of(F).ravel(), minlength=len(P))
        he = {}
        for t, (a, b, c) in enumerate(F.tolist()):
            he[(a, b)] = (t, c)
            he[(b, c)] = (t, a)
            he[(c, a)] = (t, b)
        done = np.zeros(len(F), bool)
        F = F.copy()
        n = 0
        for (a, b), (t, c) in he.items():
            if a > b or (b, a) not in he:
                continue
            t2, d = he[(b, a)]
            if done[t] or done[t2] or (c, d) in he or (d, c) in he:
                continue
            q = lambda s: abs(val[a] - 6 - s) + abs(val[b] - 6 - s) + abs(val[c] - 6 + s) + abs(val[d] - 6 + s)
            if q(1) >= q(0):
                continue
            n1 = np.cross(P[d] - P[c], P[b] - P[c])
            n2 = np.cross(P[a] - P[c], P[d] - P[c])
            n0 = np.cross(P[b] - P[a], P[c] - P[a])
            if n1 @ n2 <= 0 or n1 @ n0 <= 0:
                continue
            F[t] = (c, d, b)
            F[t2] = (c, a, d)
            done[t] = done[t2] = True
            val[a] -= 1
            val[b] -= 1
            val[c] += 1
            val[d] += 1
            n += 1
        if n < 10:
            break
    return F
