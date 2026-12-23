"""Deform the reference mesh to every key of the loop, fit it to the posed surface, then dress it with the glove shell.
Writes work/keys.npz: skin (K,N,3), glove (K,N,3), ring frame per key."""
import sys, time
sys.path.insert(0, 'tools')
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from sdf import *
from mesh import *
from anim import *
from scipy.spatial import cKDTree
import nail
T0 = time.time()
P0 = load()
from ring import gold as RG
import json
_a = json.load(open('tools/light.json'))['ring_roll']
RQ = __import__('ringq').ring_q()
r = np.load('work/rest.npz')
V, F, D, tj, uv, along, q0, phi = [r[k] for k in ('V', 'F', 'D', 'tj', 'uv', 'along', 'q', 'phi')]
A = adj(F, len(V))
N = len(V)
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
names = FING + ['thumb']
bones = ['arm', 'hand'] + [f + str(i) for f in names for i in range(3)]
# weights
m = np.exp(-np.maximum(D, 0) / 1.1)
m = m / np.maximum(m.sum(1, keepdims=True), 1e-9) * np.clip(np.exp(-np.maximum(D.min(1) - .6, 0) / 5), 0, 1)[:, None]
W = np.zeros((N, len(bones)))
for i, f in enumerate(names):
    t = tj[:, i]
    j0 = ss(-.02, .5, t) if f == 'thumb' else ss(-.16, .2, t)
    j1 = ss(.82, 1.18, t)
    j2 = ss(1.8, 2.2, t)
    b = 2 + 3 * i
    W[:, b] = m[:, i] * j0 * (1 - j1)
    W[:, b + 1] = m[:, i] * j1 * (1 - j2)
    W[:, b + 2] = m[:, i] * j2
hand = 1 - W.sum(1)
a = ss(-16, 14, along)
W[:, 1] = hand * a
W[:, 0] = hand * (1 - a)
for _ in range(4):
    W = .4 * W + .6 * (A @ W)
W /= W.sum(1, keepdims=True)


def mats(P):
    k = fk(P)
    return np.stack([np.concatenate([k[b][0], np.array(k[b][1])[:, None]], 1) for b in bones]), k


M0, k0 = mats(P0)
gl = ss(-18, -4, along)                                             # where fabric exists
nz = np.random.default_rng(3)


def noise3(p, L, seed):                                              # smooth value: a few random plane waves
    g = np.random.default_rng(seed)
    o = np.zeros(len(p))
    for _ in range(9):
        d = g.normal(size=3)
        d /= np.linalg.norm(d)
        o += np.sin(p @ d * 2 * np.pi / (L * g.uniform(.75, 1.35)) + g.uniform(0, 6.28))
    return o / 3


slack = noise3(V, 26, 1)
fine = noise3(V, 9, 2)
near = np.argmin(D, 1)
onf = np.exp(-np.maximum(D.min(1), 0) / 1.0)
palmar = ss(1.5, -4.5, uv[np.arange(N), near, 1])
# raised, uneven side seams
seam = np.exp(-(phi / 1.0) ** 2) * (.42 + .20 * noise3(V, 5.5, 4)) * ss(-4, 4, along)
# gathers where the fabric is drawn into the wristband
th_ = np.arctan2(q0[:, 2] + 6, q0[:, 0])
pucker = np.exp(-np.maximum(along - 1, 0) / 8.5) * (.62 * np.sin(th_ * 23 + 1.1 * noise3(V, 22, 5)) + .35 * np.sin(th_ * 37 + 2)) * ss(-3, 2, along)
# slack folds of the palm piece, running from the little finger root towards the thumb
qx = q0[:, 0] * .55 + q0[:, 1] * .83
fold_at = np.exp(-((q0[:, 0] + 29) / 13) ** 2 - ((q0[:, 1] - 61) / 16) ** 2) * ss(6, -2, q0[:, 2]) * np.clip(1 - onf * (tj[np.arange(N), near] > .2), 0, 1)
folds = fold_at * (1.25 * np.clip(np.sin(2 * np.pi * qx / 9.0 + noise3(V, 26, 6) * .8) + .25, 0, 1.25) ** 1.3) * np.clip(.75 + .6 * noise3(V, 21, 16), .15, 1.6)


# distance along the ring finger from the shank of the ring: the band squeezes the net flat and crowds it on both sides
ring_s = np.where((near == FING.index('ring')), (tj[:, 2] - .53) * LEN['ring'][0], 99.)
ring_on = onf * (near == 2)
under = ring_on * np.exp(-(ring_s / 2.6) ** 4)
beside = ring_on * (np.exp(-((ring_s - 4.6) / 1.7) ** 2) + np.exp(-((ring_s + 4.6) / 1.9) ** 2))
seam = seam * (1 - under)
lump = np.clip(noise3(V, 6.2, 18) + .55 * noise3(V, 3.6, 19), -.3, 2.2) * np.clip(onf * 1.2, .25, 1)      # the fabric has a body of its own: small bumps along every contour
nearseam = np.exp(-(phi / 3.4) ** 2) * ss(6, 22, along)
puck = nearseam * np.clip(.35 + noise3(V, 5.2, 41) + .5 * noise3(V, 3.4, 42), 0, 2.0)            # sewn net is gathered: it stands up in little bags on both sides of the seam
bumpy = noise3(V, 13, 8) * onf * palmar                               # the net hangs unevenly under the fingers


LL = np.array([LEN[f] for f in FING] + [TLEN], float)[near]
tn = np.clip(tj[np.arange(N), near], 0, 3)
mmf = np.clip(tn, 0, 1) * LL[:, 0] + np.clip(tn - 1, 0, 1) * LL[:, 1] + np.clip(tn - 2, 0, 1) * LL[:, 2]      # millimetres along the finger
beneath = ss(3.6, -2.5, uv[np.arange(N), near, 1])
rph = 2 * np.pi * mmf / 9.2 + 1.7 * noise3(V, 19, 51) + .10 * uv[np.arange(N), near, 0] * np.sign(noise3(V, 40, 53))
ridge = np.clip(np.sin(rph), 0, 1) ** 1.4 * np.clip(.45 + .75 * noise3(V, 13, 52), 0, 1.4) * beneath * onf * ss(.10, .35, tn) * ss(2.62, 2.35, tn)      # spare cloth gathers in short folds across the underside


# the cloth: natural length of every thread and where there is more of it than the hand needs
from cloth import relax
_gv = np.zeros(N, bool)
_gv[F[r['glove']]] = True
CE = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
CE = CE[_gv[CE].all(1)].astype(np.int64)
heel = np.exp(-((q0[:, 0] + 18) / 16) ** 2 - ((q0[:, 1] - 10) / 16) ** 2) * ss(4, -4, q0[:, 2])
webs = np.exp(-((q0[:, 1] - 84) / 9) ** 2) * (onf < .6)
SURPLUS = 1.012 + .08 * beneath * onf * ss(.1, .4, tn) + .10 * fold_at + .07 * heel + .11 * webs + .02 * np.clip(noise3(V, 24, 61), 0, 1)
CL = np.linalg.norm(V[CE[:, 0]] - V[CE[:, 1]], axis=1) * (SURPLUS[CE[:, 0]] + SURPLUS[CE[:, 1]]) / 2
CLO = np.full(len(CE), .93)
FAR = .75 + 1.1 * beneath * onf + .5 * fold_at + 1.6 * np.clip(webs, 0, 1) + 1.2 * heel      # how far the net may stand off: over the back of the hand it lies close
# rolls of spare cloth on the palm side of the little finger: crescents given in the hero view (px at 1080), widths in mm
_z = 750.7 - V[:, 2]
_px = np.column_stack([540 + V[:, 0] / _z * 675 / np.tan(np.radians(10)), 675 - V[:, 1] / _z * 675 / np.tan(np.radians(10))]) + np.column_stack([noise3(V, 21, 71), noise3(V, 21, 72)]) * 2.2
CRES, SHAD, DRIFT = np.zeros(N), np.zeros(N), np.zeros((N, 3))
from scipy.interpolate import CubicSpline
for pts, amp, wl, wr in [(r_[0], .7, 1.3, 2.5) for r_ in __import__('folds').ROLLS]:
    p_ = CubicSpline(np.arange(len(pts)), np.array(pts, float))(np.linspace(0, len(pts) - 1, 160))
    t_ = np.gradient(p_, axis=0)
    t_ /= np.linalg.norm(t_, axis=1, keepdims=True)
    d_, j_ = cKDTree(p_).query(_px)
    sd = ((_px - p_[j_]) * np.column_stack([-t_[j_, 1], t_[j_, 0]])).sum(1) / 5.1      # mm, positive on the outer (left) side
    end = np.sin(np.pi * np.clip((j_ + 6) / 172., 0, 1)) ** .55 * np.exp(-(np.maximum(d_ - np.abs(sd) * 5.1, 0) / 8.) ** 2)
    front = ss(.05, .35, vnorm(V, F)[:, 2]) * ss(18, 26, V[:, 2])
    o_ = np.where(sd > 0, np.exp(-(sd / wl) ** 2), np.exp(-(sd / wr) ** 2)) * end * front
    CRES = np.maximum(CRES, amp * o_)
    DRIFT += (np.column_stack([-t_[j_, 1], t_[j_, 0] * -1, np.zeros(N)]) * np.array([1, 1, 1]) * (amp * .45 * o_)[:, None]) * [1, 1, 1]
    print('crescent', pts[1], 'vertices', int((o_ > .4).sum()), 'z', V[o_ > .1][:, 2].round(0)[:3], 'nz', vnorm(V, F)[d_ < 6][:, 2].round(1)[:4])
    SHAD = np.maximum(SHAD, end * front * (np.exp(-((sd - 3.2) / 1.7) ** 2) + .75 * np.exp(-((sd + 2.8) / 1.3) ** 2)))
SHAD = np.clip(SHAD * 1.0, 0, 1)
_up = ss(-3., 5., uv[np.arange(N), near, 1])
KNU = onf * (.10 + .90 * _up) * (np.where(near == 4, .30, .30) * np.exp(-((tn - 1.0) / .13) ** 2) + .16 * np.exp(-((tn - 2.0) / .13) ** 2) - .16 * np.exp(-((tn - .58) / .20) ** 2) * (near != 2) - .10 * np.exp(-((tn - 1.55) / .17) ** 2)) * (1 - ring_on * np.exp(-(ring_s / 7.) ** 4))
KNOB = np.clip(.62 + .42 * noise3(V, 6.5, 91) + .30 * noise3(V, 3.4, 92), .05, 1.7)
RIDGE = (np.exp(-(phi / 1.15) ** 2) * (.04 + .24 * KNOB) + .0 * np.exp(-((np.abs(phi) - 3.6) / 1.5) ** 2) * np.clip(noise3(V, 5.0, 93) + .25, 0, 1.6)) * ss(4, 18, along) * (1 - under) * (1 - .55 * ss(2.45, 2.75, tn) * onf)
BLOUSE = np.exp(-((along - 7.5) / 4.6) ** 2) * (1.15 + .75 * ss(4, -26, q0[:, 0])) * (1 + .30 * np.sin(th_ * 13 + 1.3 * noise3(V, 20, 5)) + .35 * noise3(V, 9, 101)) * (onf < .5)
LOOSE = (.34 * noise3(V, 10, 102) + .20 * noise3(V, 5.2, 103) + .16) * ss(12, 24, along) * (1 - .72 * onf) * (1 - ring_on * np.exp(-(ring_s / 7.) ** 4)) * (1 - .8 * ss(2.2, 2.5, tn) * onf)
MOB = ss(1, 9, along) * (1 - ss(2.15, 2.45, tn) * onf)
# the underside of every finger: spare cloth caught between the seams hangs in short scallops with sharp valleys
BAGS = (1.05 * np.abs(np.sin(rph / 2 * 1.15 + .8)) ** .7 - .15) * np.clip(.62 + .5 * noise3(V, 15, 81), .1, 1.25) * ss(-3.0, -5.6, uv[np.arange(N), near, 1]) * onf * ss(.12, .35, tn) * ss(2.60, 2.30, tn) * (1 - ring_on * np.exp(-(ring_s / 6.) ** 4))


def closing(P):
    """per vertex: how much further than in the hero pose the nearest joint is bent, about -1..1"""
    c_ = np.zeros(N)
    for i, f in enumerate(names):
        c = tj[:, i]
        js = (2, 3, 4) if f != 'thumb' else (None, 3, 5)
        for j, q in enumerate(js):
            if q is None:
                continue
            L = LEN[f][min(j, 2)] if f != 'thumb' else TLEN[min(j, 2)]
            c_ += (near == i) * np.exp(-((c - j) * L / 10.) ** 2) * np.clip((P[f][q] - P0[f][q]) / 9., -1.3, 1.5)
    return c_


def moving(P):
    """folds that answer the movement, in mm along the normal; nil in the hero pose. Bent joints gather cloth below, stretched ones above;
    the palm crumples when the little finger closes, the wrist when the hand tips; crests travel while they grow."""
    c = closing(P) * onf * (1 - ring_on * np.exp(-(ring_s / 6.) ** 4))
    low, top_ = ss(-1.5, -5.0, uv[np.arange(N), near, 1]), ss(1.0, 4.5, uv[np.arange(N), near, 1])
    span = ss(.12, .35, tn) * ss(2.60, 2.30, tn)
    o = BAGS * np.clip(.95 * c, -.75, 1.3)
    o = o + low * span * .62 * np.clip(c, 0, 1.4) * np.abs(np.sin(rph * 1.05 + .5 * c)) ** .8
    o = o + top_ * span * .42 * np.clip(-c, 0, 1.3) * np.clip(np.sin(2 * np.pi * mmf / 5.6 + 1.6 * noise3(V, 14, 111)), 0, 1)
    pc, wc = (P['pinky'][2] - P0['pinky'][2]) / 9., (P['wrist'][0] - P0['wrist'][0]) / 3.3
    wave = lambda sh: 1.25 * np.clip(np.sin(2 * np.pi * qx / 9.0 + noise3(V, 26, 6) * .8 + sh) + .25, 0, 1.25) ** 1.3 * np.clip(.75 + .6 * noise3(V, 21, 16), .15, 1.6)
    o = o + fold_at * 1.15 * (np.clip(1 + .95 * pc, .1, 2.6) * wave(.9 * pc) - wave(0))
    drag = lambda sh: np.clip(np.sin(2 * np.pi * (q0[:, 0] * .80 - q0[:, 1] * .60) / 10.5 + 1.3 * noise3(V, 24, 112) + sh), 0, 1) ** 1.3 * np.clip(.7 + .7 * noise3(V, 18, 113), 0, 1.5)
    palm_ = ss(4, -4, q0[:, 2]) * ss(10, 24, along) * (onf < .5)
    o = o + palm_ * .95 * np.clip(.55 * pc + .45 * abs(wc), 0, 1.4) * drag(.7 * pc + .5 * wc)
    bl = np.exp(-((along - 9.) / 6.5) ** 2) * (onf < .5)
    ring_f = lambda sh: np.clip(np.sin(2 * np.pi * along / 7.5 + 1.5 * noise3(V, 17, 114) + sh), 0, 1) ** 1.2 * np.clip(.7 + .7 * noise3(V, 15, 115), 0, 1.5)
    return o + bl * 1.05 * np.clip(np.abs(wc), 0, 1.3) * ring_f(1.1 * wc)


def folds_at(P):
    """what the shader draws between the vertices: amplitude 0..1 per vertex (follows the joint angles)"""
    a = np.zeros(N)
    for i, f in enumerate(names):
        c = tj[:, i]
        ang = (P[f][2], P[f][3], P[f][4]) if f != 'thumb' else (22, P[f][3] + 12, P[f][5] + 10)
        for j, a_ in enumerate(ang):
            L = LEN[f][min(j, 2)] if f != 'thumb' else TLEN[min(j, 2)]
            s = (c - j) * L
            wide = np.exp(-(s / (9.5 if j else 12)) ** 2)
            side = .30 + .70 * palmar
            a = np.maximum(a, (near == i) * onf * side * wide * np.clip((a_ - 4) / 42, 0, 1.15))
    a = a * (1 - np.clip(fold_at * 2.5, 0, 1)) + .55 * np.clip(folds, 0, 1.2)              # the crumple of the palm is real geometry, nothing drawn on top
    a = np.maximum(a, 1.0 * np.exp(-np.maximum(along - 1, 0) / 9.0) * ss(-4, 1, along))
    a = np.maximum(a, 1.2 * beside)
    a = np.maximum(a, .42 * np.exp(-((q0[:, 0] - 26) / 12) ** 2 - ((q0[:, 1] - 34) / 20) ** 2))        # loose net at the root of the thumb
    return np.clip(a * (1 - under), 0, 1.3) / 1.3


def fold_phase():
    """fold coordinate in cycles, one region per vertex (regions meet where the amplitude is nil)"""
    c = tj[np.arange(N), near]
    j = np.clip(np.round(c), 0, 2)
    L = np.array([LEN[f] for f in FING] + [TLEN])[near, j.astype(int)]
    f = (c - j) * L / 3.6 + .55 * noise3(V, 17, 31)
    lat = uv[np.arange(N), near, 0]
    f = f + .035 * np.abs(lat) * np.sign(c - j)                       # creases fan out from the inside of the joint
    g_ = fold_at > .16
    f = np.where(g_, qx / 8.4 + 1.15 * noise3(V, 17, 6), f)
    f = np.where((along < 26) & ~g_, th_ * 17 / (2 * np.pi) * 2 + .8 * noise3(V, 20, 5), f)
    th = (np.abs(q0[:, 0] - 26) < 20) & (np.abs(q0[:, 1] - 34) < 24) & (onf < .5) & ~g_ & (along >= 26)
    f = np.where(th, (q0[:, 0] * .8 - q0[:, 1] * .6) / 6.5 + .8 * noise3(V, 22, 9), f)
    return f


def wrinkle(P):
    """gathers on the inside of bent joints: amplitude follows the joint angle, so the fabric answers the movement"""
    o = np.zeros(N)
    for i, f in enumerate(names):
        c = tj[:, i]
        ang = (P[f][2], P[f][3], P[f][4]) if f != 'thumb' else (14, P[f][3], P[f][5])
        for j, a_ in enumerate(ang):
            if f == 'thumb' and j == 0:
                continue
            L = LEN[f][min(j, 2)] if f != 'thumb' else TLEN[min(j, 2)]
            s = (c - j) * L                                           # mm from the joint
            g = np.exp(-(s / 9.5) ** 2) * np.clip(a_ / 55, 0, 1.3)
            ph = noise3(V, 30, 10 + i * 3 + j) * 1.3
            o += (near == i) * onf * palmar * g * (np.sin(2 * np.pi * s / 5.4 + ph) * .78 + .55)
    return o


# where the metal of the shank begins, seen from the axis of the ring: RIN[angle, y]
_th = np.linspace(-np.pi, np.pi, 145)
_y = np.linspace(-5, 5, 41)
_r = np.arange(5.5, 12.5, .06)
_T, _Y, _R = np.meshgrid(_th, _y, _r, indexing='ij')
_d = RG(np.stack([_R * np.sin(_T), _Y, _R * np.cos(_T) - 1.2], -1).reshape(-1, 3)).reshape(_T.shape)
RIN = np.where((_d < 0).any(2), _r[np.argmax(_d < 0, 2)], 99.)
RIN = np.min([RIN[:, [j]] + 1.1 * np.maximum(np.abs(_y[None] - _y[j]) - .25, 0) for j in range(41)], 0)
RIN[np.abs(_th) < np.radians(62)] = 99.                    # the setting stands clear of the finger
from scipy.interpolate import RegularGridInterpolator
RINf = RegularGridInterpolator((_th, _y), RIN, bounds_error=False, fill_value=99.)


def key(ki):
    P = pose(P0, ki * LOOP / KEYS)
    hd = Hand(P)
    M, k = mats(P)
    R = np.einsum('bij,bkj->bik', M[:, :, :3], M0[:, :, :3])
    t = M[:, :, 3] - np.einsum('bij,bj->bi', R, M0[:, :, 3])
    Lb = np.einsum('nb,bij,nj->ni', W, R, V) + W @ t
    X = Lb.copy()
    for it in range(4):
        n = vnorm(X, F)
        X = X - n * np.clip(hd(X), -1.5, 1.5)[:, None]
        if it < 3:
            res = X - Lb
            for _ in range(3):
                res = .5 * res + .5 * (A @ res)
            X = Lb + res
    err = np.abs(hd(X))
    # fabric: bridges hollows, never enters the skin
    n = vnorm(X, F)
    G = X + n * .4
    for _ in range(26):
        G = G + (.55 * (1 - .8 * under))[:, None] * (A @ G - G)
    dd = hd(G)
    lift = np.maximum(.14 - dd, 0)
    n = vnorm(G, F)
    G = G + n * lift[:, None]
    for _ in range(3):
        G = G + .4 * (A @ G - G)
    n = vnorm(G, F)
    d_ = hd(G)
    lift = np.maximum(.08 + .5 * ss(9, 2, along) - d_, 0) - under * np.maximum(d_ - .10, 0)
    w = wrinkle(P)
    o = (np.clip(slack, 0, 2) * .27 + np.clip(fine, -.5, 2) * .09) * (1 - under) + w * .5 * (1 - under) + seam * .62 + .28 * beside + np.clip(bumpy, -.2, 2) * .72 + lump * .24 * (1 - under) + puck * (.42 + .40 * (1 - onf)) * (1 - under) \
        + np.maximum(pucker, 0) * .8 + np.maximum(folds, -.1) * 4.6 * np.clip(P['pinky'][2] / 60, .5, 1.4)
    o = np.clip(o, -.1, 4.8)
    rest_ = onf * ss(6, 20, along)                           # on the fingers the net lies on the skin and stands off only in separate bags
    o = o * (1 - rest_) + rest_ * (1.25 * np.maximum(o - .38, 0) + 4.6 * ridge * (1 - under) * (1 - np.clip(beside, 0, 1) * .5))
    for _ in range(4):
        o = .5 * o + .5 * (A @ o)
    of = o                                                 # cloth has no corners: on the fingers only bags wider than a few millimetres survive
    for _ in range(9):
        of = .5 * of + .5 * (A @ of)
    o = o * (1 - rest_) + (.8 + .9 * beneath) * np.tanh(of * 1.25 / (.8 + .9 * beneath)) * rest_
    G = G + n * (lift + o)[:, None]
    G = G + .10 * (A @ G - G)
    n = vnorm(G, F)
    G = G + n * np.maximum(.12 - hd(G), 0)[:, None]
    # the net lies over the nails, never under them
    pl = nail.plates(hd, names)
    for i, f in enumerate(names):
        Rb, ob, _ = k[f + '2']
        m_ = np.where((near == i) & (tj[:, i] > 2.3) & (D[:, i] < 3))[0]
        P_ = pl[i].reshape(-1, 3)
        c_ = np.array([0, k[f + '2'][2] * .62, -1.5])
        a_ = P_ - c_
        ra = np.linalg.norm(a_, axis=1)
        tr = cKDTree(a_ / ra[:, None])
        for rep in range(3):                         # seen from inside the finger, nothing of the plate may stick out of the net
            q = (G[m_] - ob) @ Rb - c_
            rq = np.linalg.norm(q, axis=1)
            dd_, j_ = tr.query(q / rq[:, None], k=6)
            need = np.where(dd_ < .16, ra[j_] * np.clip(1.6 - dd_ / .13, 0, 1) ** .25, 0).max(1) + .26
            q = q * np.maximum(need / rq, 1)[:, None]
            G[m_] = ob + (q + c_) @ Rb.T
            if rep < 2:
                G2 = G + .55 * (A @ G - G)
                G[m_] = G2[m_]
                n_ = vnorm(G, F)[m_]
                G[m_] += n_ * np.maximum(.12 - hd(G[m_]), 0)[:, None]
    for _ in range(3):                                     # the outline stays round
        G2 = G + (.5 * rest_ * (1 - under))[:, None] * (A @ G - G)
        G = G2 + vnorm(G2, F) * np.maximum(.12 - hd(G2), 0)[:, None]
    G = relax(G, F, CE, CL, CLO, A, MOB, hd, vnorm, rounds=22, inner=8, far=FAR, bend=.10 + .10 * fold_at + .16 * np.clip(webs, 0, 1))
    # ring seat
    C, Rr, Hh, ts, cap, ex = hd.ch['ring']
    j = np.interp(1.53, ts, np.arange(len(ts)))
    i0 = int(j)
    s = j - i0
    o = C[i0] * (1 - s) + C[i0 + 1] * s
    fr = Rr[i0]
    # the ring presses the net into the finger: whatever would cross the metal goes under it, a soft roll stands up on either side
    Mr = fr @ RQ
    t_ = o + fr @ [0, 0, -1.5] - Mr @ [0, 0, -1.2]
    for Y, gap, bulge in ((G, .08, 1.15), (X, .24, .85)):
        m_ = np.where((np.linalg.norm(Y - o, axis=1) < 17) & (near == 2))[0]
        q = (Y[m_] - t_) @ Mr
        e_ = np.stack([q[:, 0], 0 * q[:, 0], q[:, 2] + 1.2], 1)
        e_ /= np.linalg.norm(e_, axis=1, keepdims=True) + 1e-9
        low = q[:, 2] < 7.5                          # the shank, not the setting
        q = q + e_ * (bulge * np.exp(-((np.abs(q[:, 1]) - 3.5) / 1.5) ** 2) * low * np.clip((7.5 - q[:, 2]) / 3, 0, 1))[:, None]
        Y[m_] = t_ + q @ Mr.T                        # the swelling runs out softly on both sides
        for _ in range(5):
            Y[m_] = (.5 * Y + .5 * (A @ Y))[m_]
        q = (Y[m_] - t_) @ Mr
        e_ = np.stack([q[:, 0], 0 * q[:, 0], q[:, 2] + 1.2], 1)
        e_ /= np.linalg.norm(e_, axis=1, keepdims=True) + 1e-9
        low = q[:, 2] < 7.5
        for _ in range(14):
            d_ = RG(q)
            rr_ = np.hypot(q[:, 0], q[:, 2] + 1.2)
            push = np.maximum(gap - d_, 0) * low * (rr_ > 6.0)
            # outside the metal: go through to the inner side
            q = q - e_ * np.where(push > 0, np.maximum(push * .6, .12), 0)[:, None]
        for _ in range(2):
            rr_ = np.hypot(q[:, 0], q[:, 2] + 1.2)
            lim = RINf(np.stack([np.arctan2(q[:, 0], q[:, 2] + 1.2), q[:, 1]], 1)) - gap
            f_ = np.where((rr_ > lim) & (rr_ < 14), lim / np.maximum(rr_, 1e-6), 1.)
            q[:, 0] *= f_
            q[:, 2] = (q[:, 2] + 1.2) * f_ - 1.2
        Y[m_] = t_ + q @ Mr.T
        w_ = np.where((np.linalg.norm(Y - o, axis=1) < 15) & (near != 2))[0]      # the web between the fingers passes under the band too
        q = (Y[w_] - t_) @ Mr
        e_ = np.stack([q[:, 0], 0 * q[:, 0], q[:, 2] + 1.2], 1)
        e_ /= np.linalg.norm(e_, axis=1, keepdims=True) + 1e-9
        for _ in range(16):
            push = np.maximum(gap + .12 - RG(q), 0) * (q[:, 2] < 7.5)
            q = q - e_ * np.where(push > 0, np.maximum(push * .6, .12), 0)[:, None]
        Y[w_] = t_ + q @ Mr.T
    G = relax(G, F, CE, CL, CLO, A, MOB * (1 - ring_on * np.exp(-(ring_s / 3.6) ** 6)), hd, vnorm, rounds=6, inner=8, far=FAR, bend=.10 + .10 * fold_at + .16 * np.clip(webs, 0, 1))
    g_ = np.clip((P0['pinky'][2] / 60) ** 1.7 * (P['pinky'][2] / P0['pinky'][2]) ** 2.1, .30, 1.75)
    if ki == 0:
        print('little finger bend in the hero pose', P['pinky'][2], 'fold factor', g_)
    G = G + (vnorm(G, F) * CRES[:, None] + DRIFT) * g_
    for _ in range(1):
        w_ = np.clip(CRES, 0, 1)[:, None] * .35
        G = G + w_ * (A @ G - G)
    h_ = hd(G)                                                 # on the back and the sides of the fingers the net lies on the skin
    G = G - vnorm(G, F) * (np.maximum(h_ - .09, 0) * .97 * onf * ss(-5.0, -2.0, uv[np.arange(N), near, 1]) * ss(1., 1.35, tn) * ss(2.2, 1.95, tn) * (1 - np.clip(webs, 0, 1)))[:, None]
    G = G + vnorm(G, F) * (BAGS + RIDGE + BLOUSE + LOOSE + (lambda m_: .5 * m_ + .5 * (A @ m_))(moving(P)))[:, None]
    near_ = np.where(np.linalg.norm(G - o, axis=1) < 16)[0]     # and once more: nothing of the net lies over the metal
    for rep_ in range(3):
        q = (G[near_] - t_) @ Mr
        rr_ = np.hypot(q[:, 0], q[:, 2] + 1.2)
        th_ = np.arctan2(q[:, 0], q[:, 2] + 1.2)
        lim = np.min([RINf(np.stack([th_, q[:, 1] + v], 1)) for v in (0,)], 0) - .10
        f_ = np.where((rr_ > lim) & (rr_ < lim + 2.3), lim / np.maximum(rr_, 1e-6), 1.)
        hit = near_[f_ < 1]
        q[:, 0] *= f_
        q[:, 2] = (q[:, 2] + 1.2) * f_ - 1.2
        G[near_] = t_ + q @ Mr.T
        if rep_ < 2:
            ring_ = np.setdiff1d(near_, hit)
            G[ring_] = (.6 * G + .4 * (A @ G))[ring_]
    G = G + vnorm(G, F) * (np.maximum(.17 - hd(G), 0) * (1 - np.clip(ring_on * np.exp(-(ring_s / 5.) ** 4) + (np.linalg.norm(G - o, axis=1) < 13), 0, 1)))[:, None]      # nowhere under the skin
    for i, f in enumerate(names):
        Rb, ob, Lb_ = k[f + '2']
        m_ = np.where((near == i) & (tj[:, i] > 2.2) & (D[:, i] < 3))[0]
        c_ = np.array([0, Lb_ * .55, -1.5])
        a_ = pl[i].reshape(-1, 3) - c_
        ra = np.linalg.norm(a_, axis=1)
        tr = cKDTree(a_ / ra[:, None])
        q = (G[m_] - ob) @ Rb - c_
        rq = np.linalg.norm(q, axis=1)
        dd_, j_ = tr.query(q / rq[:, None], k=8)
        need = np.where(dd_ < .20, (ra[j_] + .20) * np.clip(1.5 - dd_ / .14, 0, 1) ** .3, 0).max(1)
        up_ = np.zeros(N)
        up_[m_] = np.maximum(need / rq, 1) - 1
        for _ in range(3):
            up_ = np.maximum(up_, .5 * up_ + .5 * (A @ up_))
        G[m_] = ob + (q * (1 + up_[m_])[:, None] + c_) @ Rb.T
    gapv = np.clip(hd(G), 0, 6) * rest_ - (1 - rest_)
    gstr = float(g_)
    X, G = X + vnorm(X, F) * KNU[:, None], G + vnorm(G, F) * KNU[:, None]
    # clearance between neighbouring digits
    clear = 99.
    for a_, b_ in ((0, 1), (1, 2), (2, 3), (0, 4), (1, 4), (2, 4), (3, 4)):
        ca, cb = hd.ch[names[a_]], hd.ch[names[b_]]
        ia = ca[3] > (.6 if a_ == 4 else 1.6)
        ib = cb[3] > (.6 if b_ == 4 else 1.6)
        dist = np.linalg.norm(ca[0][ia][:, None] - cb[0][ib][None], axis=2) - ca[2][ia][:, None, 0] - cb[2][ib][None, :, 0]
        clear = min(clear, dist.min())
    z_ = 750.7 - G[gl > .5][:, 2]
    px = 540 + G[gl > .5][:, 0] / z_ * 675 / np.tan(np.radians(10))
    py = 675 - G[gl > .5][:, 1] / z_ * 675 / np.tan(np.radians(10))
    return X, G, np.concatenate([fr, o[:, None]], 1), Hh[i0], np.percentile(err, 99), clear, M[0], folds_at(P), (px.min(), px.max(), py.min()), np.array([np.append(k[f + str(i)][1] + k[f + str(i)][0] @ [0, L_ * u, 0], w_) for f in names for i, L_ in enumerate(LEN[f] if f != 'thumb' else TLEN) for u, w_ in ((0, 9.), (.55, 8.5), (.9, 7.5))] + [np.append(k['hand'][1] + k['hand'][0] @ np.array(q, float), 13.) for q in ([15, 45, 0], [-15, 45, 0], [18, 15, 0], [-15, 15, 0], [0, 75, 0], [0, -12, 0], [0, -35, 0], [0, -75, 0])] + [np.append(o + fr @ [0, 0, 12.], 5.)]), np.stack([ob + pl[i].reshape(-1, 3) @ Rb.T for i, (Rb, ob, _) in enumerate(k[f + '2'] for f in names)]).reshape(-1, 3), gapv, gstr


with ThreadPoolExecutor(3) as ex_:
    out = list(ex_.map(key, range(KEYS)))
X = np.stack([o[0] for o in out])
G = np.stack([o[1] for o in out])
print('hero drift from reference mm', np.abs(X[0] - V).max().round(3), 'fit err p99', np.round(max(o[4] for o in out), 3))
print('digit clearance mm per key', np.round([o[5] for o in out], 1))
sp = np.linalg.norm(np.roll(X, -1, 0) - X, axis=2).max(1) / (LOOP / KEYS)
print('max speed mm/s per key', np.round(sp).astype(int))
print('frame px: right edge per key', [int(o[8][1]) for o in out], 'top', [int(o[8][2]) for o in out])
np.savez('work/keys.npz', gfold=np.array([o[12] for o in out]), shad=SHAD.astype(np.float32), cres=CRES.astype(np.float32), gap=np.mean([o[11] for o in out], 0).astype(np.float32), nail=np.stack([o[10] for o in out]).astype(np.float32), pts=np.stack([o[9] for o in out]), fold=np.stack([o[7] for o in out]).astype(np.float32), fphase=fold_phase().astype(np.float32), X=X.astype(np.float32), G=G.astype(np.float32), ring=np.stack([o[2] for o in out]), ringh=out[0][3], arm=np.stack([o[6] for o in out]))
print(round(time.time() - T0, 1), 's')
