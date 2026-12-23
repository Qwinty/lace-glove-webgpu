"""The gathered ruffle: a 360 mm strip of net sewn onto a wrist half as long. The surplus cloth is laid into tight pleats at the
seam that merge into deep soft flutes at the hem (amplitudes solved so that every row keeps the length of the strip);
the hem hangs on damped springs driven by the arm, so it lags, sways and re-folds over the loop. Writes work/ruffle.npz."""
import sys, time
sys.path.insert(0, 'tools')
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sdf import *
from anim import *
T0 = time.time()
OUT, NU = 1200, 32                                # columns around, rows down
FAB = 396.0                                       # 4 pattern repeats, 12 scallops
LEN_ = 36.5
P0 = load()
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
hd = Hand(P0)
Ra0, Tr = hd.k['arm']
NT, NS = 240, 24
th_t = np.arange(NT) * 2 * np.pi / NT
s_t = np.linspace(2, -46, NS)


def radius(s, th):
    d = np.cos(th)[:, None] * Ra0[:, 0] + np.sin(th)[:, None] * Ra0[:, 2]
    o = Tr + Ra0[:, 1] * s
    t = np.full(len(th), 45.)
    for _ in range(26):
        t -= np.clip(hd(o + d * t[:, None]), -4, 4) * .95
    return t


TAB = np.stack([radius(s, th_t) for s in s_t])
TABw = np.concatenate([TAB, TAB[:, :1]], 1)


def arm_r(s, th):
    f = (th / (2 * np.pi)) % 1 * NT
    i = np.floor(f).astype(int) % NT
    g = f - np.floor(f)
    e = np.clip((2. - s) / 48. * (NS - 1), 0, NS - 1.001)
    j = e.astype(int)
    h = e - j
    return (TABw[j, i] * (1 - g) + TABw[j, i + 1] * g) * (1 - h) + (TABw[j + 1, i] * (1 - g) + TABw[j + 1, i + 1] * g) * h


a = np.arange(OUT + 1) / OUT
per = lambda x, ks, sd: sum(np.random.default_rng(sd + k).normal() * np.sin(2 * np.pi * (k * x + np.random.default_rng(sd + 50 + k).uniform())) for k in ks) / len(ks) ** .5
# where each column is sewn: even by arc length along the wrist
fine = np.linspace(0, 2 * np.pi, 2001)
rf = arm_r(np.full(2001, -2.4), fine)
c = np.stack([rf * np.cos(fine), rf * np.sin(fine)], 1)
arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
print('wrist', arc[-1].round(1), 'mm, fabric', FAB, 'mm')
NF = 12
lean = np.random.default_rng(12)
ph0 = NF * a - .5 + .15 * per(a, range(1, 8), 3)   # crest in the middle of every scallop
fa = np.clip(1 + .52 * per(a, range(2, 10), 21), .32, 1.75)      # and uneven depth
lay = np.clip(.90 + .70 * per(a, range(1, 9), 71), .3, 2.3)   # how far each fold laps over the next
pl = 31 * a + .5 * per(a, range(3, 14), 9)
pa = np.clip(1 + .5 * per(a, range(5, 22), 31), .2, 2)
th0 = np.interp(a * arc[-1], arc, fine)
th0[-1] = 2 * np.pi
soft = lambda x, k: k * np.log1p(np.exp(np.clip(x / k, -30, 30)))


def shape(dr, dt, da, dp):
    """rows of points in the arm frame. dr, dt radial and sideways drift of the hem (mm), da change of flute depth, dp shift of the folds"""
    side = 1 + .14 * np.cos(th0 - np.pi * .92) + .10 * np.cos(2 * th0 + .6)      # stands off further on the window's far side
    x = np.linspace(0, 1, NU)
    X = np.zeros((NU, OUT + 1, 3))
    s = np.full(OUT + 1, -2.0)
    prev = None
    for j, v in enumerate(x):
        base = 1.4 + 14.5 * v ** 1.02 * side
        pw = 1.45 * (1 - ss(.05, .72, v)) * ss(-.05, .06, v) + .10
        w = 2 * np.pi * (ph0 + dp * v)
        prof = .85 - 2.3 * np.clip(.5 - .5 * np.cos(w + .10 * per(a, range(2, 9), 44)), 0, 1) ** 1.6     # broad crest, soft valley
        pleat = pa * pw * np.sin(2 * np.pi * pl + .6 * np.sin(w))
        ra = None

        def row(A):
            th = th0 + (5.0 * ss(.05, .75, v) * lay * np.sin(w) * np.exp(-(1 + np.cos(w)) / .55) + dt * v ** 1.5) / 34.
            r0 = arm_r(s, th)
            off = base + A * fa * (1 + da * v) * prof + pleat + dr * v ** 1.6
            r = r0 + .95 + soft(off - .95, 1.2)
            return np.stack([r * np.cos(th), s, r * np.sin(th)], 1)
        lo, hi = 0., 16.0
        for _ in range(14):
            m = (lo + hi) / 2
            q = row(m)
            L = np.linalg.norm(np.diff(q[:, [0, 2]], axis=0), axis=1).sum()
            lo, hi = (m, hi) if L < FAB * (.72 + .28 * ss(0, .5, v)) else (lo, m)
        A = amps[j] if amps is not None else lo * ss(-.03, .80, v) ** .75
        rec.append(A)
        q = row(A)
        if prev is not None:                       # the depth of the lace is kept along every column
            d2 = ((q - prev)[:, [0, 2]] ** 2).sum(1)
            d2 = gaussian_filter1d(d2[:-1], 5, mode='wrap')
            d2 = np.append(d2, d2[0])
            s = s - np.sqrt(np.maximum((LEN_ / (NU - 1)) ** 2 - d2, .12))
            q[:, 1] = s
        X[j] = q
        prev = q
    return X


amps, rec = None, []
z = np.zeros(OUT + 1)
rest = shape(z, z, z, z)
amps = list(rec)
print('flute depth by row', np.round(amps[::4], 1))
L = [np.linalg.norm(np.diff(rest[j], axis=0), axis=1).sum() for j in range(NU)]
print('row length / fabric', np.round(np.array(L)[::4] / FAB, 2), round(time.time() - T0, 1), 's')

# springs: sectors of the hem hang on the wrist
SMP, SUB = 480, 4
ARM = []
for q in range(SMP):
    k = fk(pose(P0, q * LOOP / SMP))
    ARM.append((np.array(k['arm'][0]), np.array(k['arm'][1], float)))
RA, TA = np.stack([x[0] for x in ARM]), np.stack([x[1] for x in ARM])
SEC = 60
idx = np.round(np.arange(SEC) / SEC * OUT).astype(int)
H = rest[-1][idx]
hemw = np.einsum('tij,sj->tsi', RA, H) + TA[:, None]
dt = LOOP / SMP
acc = (np.roll(hemw, -1, 0) - 2 * hemw + np.roll(hemw, 1, 0)) / dt ** 2
acc = gaussian_filter1d(acc, 3, axis=0, mode='wrap')
u_ = np.arange(SEC) / SEC
om = 2 * np.pi * .85 * (1 + .16 * per(u_, range(2, 9), 61))[None, :, None]
zeta, gain = .13, 70.
y = np.zeros((SEC, 3))
vel = np.zeros_like(y)
Y = np.zeros((SMP, SEC, 3))
for q in range(4 * SMP):
    f = -gain * acc[q % SMP]
    for _ in range(SUB):
        lap = np.roll(y, 1, 0) + np.roll(y, -1, 0) - 2 * y
        vel += dt / SUB * (f - om[0] ** 2 * y - 2 * zeta * om[0] * vel + 30. * lap)
        y = y + dt / SUB * vel
    Y[q % SMP] = y
loc = np.einsum('tsi,tij->tsj', Y, RA)             # into the arm frame
er = np.stack([np.cos(th0[idx]), np.zeros(SEC), np.sin(th0[idx])], 1)
et = np.stack([-np.sin(th0[idx]), np.zeros(SEC), np.cos(th0[idx])], 1)
t_ = np.arange(SMP) / SMP
air = lambda k, m, p: np.sin(2 * np.pi * (k * t_[:, None] + m * u_[None] + p))
DR = 8.5 * np.tanh(((loc * er).sum(2) + 1.8 * air(3, 2, .1) + 1.0 * air(5, -3, .7)) / 8.5)
DT = 3.6 * np.tanh(((loc * et).sum(2) * .7 + 1.4 * air(2, 1, .4) + 1.0 * air(4, 3, .2)) / 3.6 * .6)
DA = .34 * air(3, -2, .3) + .22 * air(5, 4, .6)
DP = .0 * air(2, 3, .8) + .0 * air(4, -2, .15)
print('hem drift mm: radial', DR.min().round(1), DR.max().round(1), 'sideways', DT.min().round(1), DT.max().round(1))
R, LOCS = [], []
up = lambda d: np.interp(a, np.append(u_, 1), np.append(d, d[0]))
sm = lambda d: (lambda g: np.append(g, g[0]))(gaussian_filter1d(up(d)[:-1], 14, mode='wrap'))
for k in range(KEYS):
    q = k * SMP // KEYS
    X = shape(sm(DR[q]), sm(DT[q]), sm(DA[q]), sm(DP[q]))
    X[:, -1] = X[:, 0]
    LOCS.append(X)
    R.append(X @ RA[q].T + TA[q])
R, LOCS = np.stack(R), np.stack(LOCS)
rad = np.hypot(LOCS[..., 0], LOCS[..., 2])
dev = rad - gaussian_filter1d(rad, 70, axis=2, mode='wrap')
fin = rad - gaussian_filter1d(rad, 9, axis=2, mode='wrap')
x = np.linspace(0, 1, NU)
ao = np.clip(1 + .13 * dev + .20 * fin, .42, 1.22) * (1 - .18 * np.exp(-x * 9))[None, :, None]
print('hem moves against the arm by up to', np.abs(LOCS - LOCS.mean(0)).max().round(2), 'mm; per key step', np.abs(np.roll(LOCS, -1, 0) - LOCS).max().round(2), 'hem radius', rad[:, -1].min().round(1), rad[:, -1].max().round(1))
np.savez('work/ruffle.npz', R=R.astype(np.float32), ao=ao.astype(np.float32), v=x)
print(round(time.time() - T0, 1), 's')
