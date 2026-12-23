"""The glove as cloth: threads keep their own length, surplus buckles into folds, the skin holds it from below.
Position based: every edge is pulled back into the range its threads allow, bending is damped, points never enter the hand."""
import numpy as np
from numba import njit, prange


@njit(fastmath=True, cache=True)
def edges_pass(P, E, L, lo, hi, W, dP, cnt, stiff):
    dP[:] = 0
    cnt[:] = 0
    for k in range(len(E)):
        i, j = E[k, 0], E[k, 1]
        dx = P[j, 0] - P[i, 0]
        dy = P[j, 1] - P[i, 1]
        dz = P[j, 2] - P[i, 2]
        d = (dx * dx + dy * dy + dz * dz) ** .5 + 1e-9
        t = d
        if d > L[k] * hi:
            t = L[k] * hi
        elif d < L[k] * lo[k]:
            t = L[k] * lo[k]
        else:
            continue
        s = (d - t) / d * stiff
        w = W[i] + W[j]
        if w <= 0:
            continue
        a, b = s * W[i] / w, s * W[j] / w
        dP[i, 0] += dx * a
        dP[i, 1] += dy * a
        dP[i, 2] += dz * a
        dP[j, 0] -= dx * b
        dP[j, 1] -= dy * b
        dP[j, 2] -= dz * b
        cnt[i] += 1
        cnt[j] += 1
    for i in range(len(P)):
        if cnt[i] > 0:
            c = 1.6 / (cnt[i] + .6)
            P[i, 0] += dP[i, 0] * c
            P[i, 1] += dP[i, 1] * c
            P[i, 2] += dP[i, 2] * c


def relax(G, F, E, L, lo, A, W, dist, vnorm, gap=.12, far=2.4, rounds=10, inner=9, hi=1.10, bend=.10):
    """G start, L natural edge lengths (surplus already added), lo smallest share of the length before the thread pushes back,
    W mobility 0..1, dist signed distance to the skin"""
    P = G.astype(np.float64).copy()
    dP, cnt = np.zeros_like(P), np.zeros(len(P))
    for r in range(rounds):
        for _ in range(inner):
            edges_pass(P, E, L, lo, hi, W, dP, cnt, .9)
        P += (bend * W)[:, None] * (A @ P - P)
        d = dist(P)
        n = vnorm(P, F)
        P += n * (np.maximum(gap - d, 0) * np.minimum(W * 4, 1))[:, None]              # held by the skin
        P -= n * (np.maximum(d - far, 0) * .35 * np.minimum(W * 4, 1))[:, None]        # a snug size: nothing balloons
    return P
