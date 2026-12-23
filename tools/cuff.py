"""Wristband and gathered ruffle for every key. Writes work/cuff.npz (band B, ruffle R, faces, uv in mm)."""
import sys
sys.path.insert(0, 'tools')
import numpy as np
from sdf import *
from anim import *
P0 = load()
NA, NU = 840, 30                                  # around, down
REP = 4                                           # pattern repeats of 54 mm
LEN_ = 33.0                                       # lace depth, mm
rng = np.random.default_rng(11)
a = np.arange(NA + 1) / NA
u = np.linspace(0, 1, NU) ** .9
per = lambda x, ks, sd: sum(np.random.default_rng(sd + k).normal() * np.sin(2 * np.pi * (k * x + np.random.default_rng(sd + 50 + k).uniform())) for k in ks) / len(ks) ** .5
NF = 13                                           # big folds
jit = per(a, range(1, 7), 5) * .021
psi = 2 * np.pi * (NF * (a + jit))
amp = np.clip(1 + .48 * per(a, range(2, 11), 77), .15, 2.1)
gath = per(a, range(30, 58), 9)                   # tight gathers under the band
skew = per(a, range(2, 7), 31)
band_s = np.linspace(1.9, -5.1, 11)                # along the arm, mm from the wrist
prof = np.array([.1, .85, 1.05, 1.1, 1.05, 1.0, 1.05, 1.1, 1.05, .85, .1])
pk = per(a, range(46, 74), 3)                    # gathers squeezed by the two stitched lines


def build(ki):
    P = pose(P0, ki * LOOP / KEYS)
    hd = Hand(P)
    Ra, T = hd.k['arm']

    def radius(s, th):
        d = np.cos(th)[:, None] * Ra[:, 0] + np.sin(th)[:, None] * Ra[:, 2]
        o = T + Ra[:, 1] * s
        t = np.full(len(th), 45.)
        for _ in range(26):
            t -= np.clip(hd(o + d * t[:, None]), -4, 4) * .95
        return t, d, o
    th = 2 * np.pi * a
    B = []
    for s, p in zip(band_s, prof):
        r, d, o = radius(s, th)
        r = r + .55 + p * .95 + (.05 * pk + .07 * gath) * (p > .5) * (.5 if p == 1.1 else 1.)
        B.append(o + d * r[:, None] + Ra[:, 1] * (.42 * per(a, range(2, 9), 21) + .16 * pk * np.sign(s + 1.6) + .12 * gath)[:, None])
    return np.stack(B)


o = [build(k) for k in range(KEYS)]
B = np.stack(o)
S_ = np.load('work/ruffle.npz')                   # the cloth simulation, see ruffle.py
R = S_['R']


def grid(nr, nc):
    i = np.arange(nr * nc).reshape(nr, nc)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


uvB = np.stack(np.broadcast_arrays(a[None] * 170, (band_s[:, None] + 5.1) / 7.0 * 9.5), -1)
nv, nu_ = R.shape[1:3]
uvR = np.stack(np.broadcast_arrays(np.linspace(0, REP * 99, nu_)[None], 36.6 - 36.5 * (1 - S_['v'][:, None])), -1)
np.savez('work/cuff.npz', ao=S_['ao'].reshape(KEYS, -1), B=B.astype(np.float32), R=R, FB=grid(len(band_s), NA + 1), FR=grid(nv, nu_), uvB=uvB.reshape(-1, 2), uvR=uvR.reshape(-1, 2))
print('band', B.shape, 'ruffle', R.shape)
