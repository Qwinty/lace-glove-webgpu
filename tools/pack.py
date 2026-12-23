"""Pack geometry, animation keys and baked light for the page. Missing light keys fall back to the nearest baked one.
public/data/scene.bin + scene.json. A key-vertex is 4 x u32: x16 y16 | z16 nx16 | ny16 extra16 | light 11:11:10 (sqrt coded)."""
import sys, json, os, glob
sys.path.insert(0, 'tools')
import numpy as np
from mesh import vnorm, adj
from sdf import FING
K = np.load('work/keys.npz')
R = np.load('work/rest.npz')
C = np.load('work/cuff.npz')
G = np.load('work/ring.npz')
cfg = json.load(open('tools/light.json'))
NK = len(K['X'])
bk = {int(os.path.basename(f)[1:3]): np.load(f) for f in glob.glob('work/bake/k*.npz')}
have = sorted(bk)


def at(k, name):                                     # light between baked keys is interpolated around the loop
    if k in bk or len(have) == 1:
        return bk[k if k in bk else have[0]][name].astype(float)
    a = max([j for j in have if j < k], default=have[-1] - NK)
    b = min([j for j in have if j > k], default=have[0] + NK)
    t = (k - a) / (b - a)
    return bk[a % NK][name].astype(float) * (1 - t) + bk[b % NK][name].astype(float) * t


blob = []
meta = {'keys': NK, 'loop': 10.0, 'meshes': {}, 'pools': {}}
off = 0


def put(a):
    global off
    b = np.ascontiguousarray(a).tobytes()
    b += b'\0' * (-len(b) % 16)
    blob.append(b)
    r = [off, int(a.size)]
    off += len(b)
    return r


LMAX = 6.0


def oct_(n):
    n = n / (np.abs(n).sum(-1, keepdims=True) + 1e-12)
    xy = n[..., :2].copy()
    m = n[..., 2] < 0
    s = np.where(xy >= 0, 1., -1.)
    xy[m] = ((1 - np.abs(n[..., [1, 0]])) * s)[m]
    return np.clip(np.round((xy * .5 + .5) * 65535), 0, 65535).astype(np.uint32)


def pool(name, P, F, light, extra=None, smooth=2, wrapcols=0):
    """P (K,N,3), light list per key"""
    n = P.shape[1]
    lo, hi = P.min((0, 1)) - .01, P.max((0, 1)) + .01
    A = adj(F, n)
    out = np.zeros((NK, n, 4), np.uint32)
    for k in range(NK):
        q = np.round((P[k] - lo) / (hi - lo) * 65535).astype(np.uint32)
        nn = vnorm(P[k].astype(float), F)
        if wrapcols:                                       # close the seam of a tube
            a = nn.reshape(-1, wrapcols, 3)
            s = a[:, 0] + a[:, -1]
            s /= np.linalg.norm(s, axis=1, keepdims=True)
            a[:, 0] = a[:, -1] = s
            nn = a.reshape(-1, 3)
        o = oct_(nn)
        L = light(k)
        for _ in range(smooth):
            L = .5 * L + .5 * (A @ L)
        if name == 'skin':                                 # sparse forearm vertices carry more bake noise
            S_ = L
            for _ in range(150):
                S_ = .4 * S_ + .6 * (A @ S_)
            w_ = np.clip((-R['along'] - 40) / 30, 0, 1)[:, None]
            L = L * (1 - w_) + S_ * w_
            y_ = L @ [.2126, .7152, .0722]            # light that wandered through the flesh has no hard edges in the shade
            for _ in range(14):
                y_ = .4 * y_ + .6 * (A @ y_)
            w_ = np.clip((.28 - y_) / .16, 0, 1)[:, None] * .92
            L = L * (1 - w_) + S_ * w_
        if name in ('skin', 'glove'):       # rolls of cloth below the little finger: shade between them, light on their crowns
            sh_, cr_ = (K['shad'], K['cres']) if name == 'skin' else (K['shad'][gu], K['cres'][gu])
            sh_, cr_ = sh_[:, None], np.clip(cr_ / 3., 0, 1)[:, None]
            L = L * (1 - .30 * sh_) if name == 'skin' else L * (1 - .50 * sh_) * (1 + .60 * cr_)
        L = np.sqrt(np.clip(L / LMAX, 0, 1))
        e = np.zeros(n, np.uint32) if extra is None else np.clip(extra[k] * 65535, 0, 65535).astype(np.uint32)
        out[k, :, 0] = q[:, 0] | q[:, 1] << 16
        out[k, :, 1] = q[:, 2] | o[:, 0] << 16
        out[k, :, 2] = o[:, 1] | e << 16
        out[k, :, 3] = np.round(L[:, 0] * 2047).astype(np.uint32) | np.round(L[:, 1] * 2047).astype(np.uint32) << 11 | np.round(L[:, 2] * 1023).astype(np.uint32) << 22
    meta['pools'][name] = {'n': n, 'data': put(out), 'lo': lo.tolist(), 'size': (hi - lo).tolist()}


def mesh(name, pool_, vid, F, uv, **attr):
    m = {'pool': pool_, 'vid': put(vid.astype(np.uint32)), 'index': put(F.astype(np.uint32)), 'uv': put(uv.astype(np.float32)), 'attr': {}}
    for k, a in attr.items():
        m['attr'][k] = put(a.astype(np.float32)) + [a.shape[1] if a.ndim > 1 else 1]
    meta['meshes'][name] = m


def tangent(V, F, uv):
    """static tangent expressed in barycentric-free form: direction of +u in the hero pose"""
    e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    a, b = uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]
    d = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    T = (e1 * b[:, 1:] - e2 * a[:, 1:]) / d[:, None]
    t = np.zeros_like(V)
    for i in range(3):
        for k in range(3):
            t[:, k] += np.bincount(F[:, i], T[:, k], len(V))
    return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)


# --- skin
V, F = R['V'], R['F']
tj, D, uvw, along = R['tj'], R['D'], R['uv'], R['along']
nr = np.argmin(D, 1)
i_ = np.arange(len(V))
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
tt = tj[i_, nr]
on = np.exp(-np.maximum(D.min(1) - .3, 0) / 2)
g = lambda c, w: np.exp(-((tt - c) / w) ** 2)
dors = ss(-1, 3.5, uvw[i_, nr, 1])
blush = on * (ss(2.15, 2.9, tt) * .95 + dors * (g(1, .19) * .26 + g(2, .14) * .20) + (1 - dors) * (g(1, .1) + g(2, .08)) * .25)
kn = np.zeros(len(V))
q = R['q']
from rig import MCP
for f in FING:
    kn = np.maximum(kn, np.exp(-((q[:, 0] - MCP[f][0]) ** 2 + (q[:, 1] - MCP[f][1]) ** 2) / 170.) * (q[:, 2] > 2))
blush = np.clip(blush + .20 * kn + .35 * ss(-4, -12, q[:, 2]) * ss(10, 40, along) * (1 - on), 0, 1)
# nail plate: local coordinates on the last phalanx (x across -1..1, y 0..1 along), used by the shader
import nail as nl
half = np.array([nl.HALF[f] for f in FING + ['thumb']])[nr]
from sdf import Hand as Hand_, load as load_
hk_ = Hand_(load_()).k
yl, xl, X0_ = np.zeros(len(V)), np.zeros(len(V)), K['X'][0].astype(float)
for j_, f in enumerate(FING + ['thumb']):
    Rb_, ob_, Lb_ = hk_[f + '2']
    yl = np.where(nr == j_, (X0_ - ob_) @ Rb_[:, 1] / Lb_, yl)
    xl = np.where(nr == j_, (X0_ - ob_) @ Rb_[:, 0], xl)
sn_ = np.clip((yl - nl.Y0) / (nl.Y1 - nl.Y0), 0, 1)
nx = xl / half / (1.0 + .03 * sn_ - .13 * sn_ ** 3)
ny = np.where(tt > 1.5, (yl - nl.Y0) / (nl.Y1 - nl.Y0), -3)
nx = np.abs(nx) + np.maximum(1.2 - uvw[i_, nr, 1], 0) * .55          # below the side of the finger the plate is simply far away: no jump, no crack
nail = np.stack([nx, np.where(D.min(1) < 1.2, ny, -3)], 1)
arm_ = 1 - .34 * np.exp(-((along + 18) / 15.) ** 2) * ss(0, -8, along)          # the cuff keeps some light off the wrist
thumb_ = ss(26, 12, np.where(nr == 4, 0, 30) + 0 * V[:, 0]) * ss(4., -1., uvw[i_, nr, 1]) * np.exp(-np.maximum(D.min(1) - 2, 0) / 12.)      # the fingers in front of it keep the light off the inside of the thumb
arm_ = arm_ * (1 - .30 * thumb_)
tip_ = on * ss(1.55, 2.35, tt) * np.array([.0, .05, .20, .24, .0])[nr]          # the bent fingers turn their ends away from the window: a stop darker in the photo
# the hollow of the hand lies behind the bent fingers: measured in the photo (work/tone.py), a stop darker and warmer
_hz = 750.7 - V[:, 2]
_hp = np.column_stack([540 + V[:, 0] / _hz * 675 / np.tan(np.radians(10)), 675 - V[:, 1] / _hz * 675 / np.tan(np.radians(10))])
_d = (_hp - [488, 622]) @ np.array([[.86, -.51], [.51, .86]])
hol_ = np.exp(-(_d[:, 0] / 78) ** 2 - (_d[:, 1] / 105) ** 2) * ss(2., -3., q[:, 2]) * (1 - on * ss(.1, .4, tt) * (nr != 4))
skinlight = lambda k: at(k, 'skin') * arm_[:, None] * (1 - hol_[:, None] * [.42, .50, .54]) * (1 - tip_[:, None] * [.86, 1.04, 1.04])
pool('skin', K['X'], F, skinlight, smooth=5)
from scipy.spatial import cKDTree
nn_ = cKDTree(K['X'][0]).query(K['nail'][0], k=6)[1]
pool('nail', K['nail'], nl.faces(), lambda k: (at(k, 'skin') * (1 - .9 * tip_[:, None]))[nn_].mean(1), smooth=6)
mesh('nail', 'nail', np.arange(K['nail'].shape[1]), nl.faces(), np.tile(np.stack([nl.A, nl.S], -1).reshape(-1, 2), (5, 1)))
side = R['side']
gl = R['glove']
info = np.stack([blush, np.where(D.min(1) < 2.5, tt, -9.), uvw[i_, nr, 1], nr.astype(float) * 0 + uvw[i_, nr, 0]], 1)
for name, s in (('D', 1), ('P', 0)):
    u = np.load(f'work/uvn{s}.npz')
    meta['uvsize' + name] = float(u['size'])
    mesh('skin' + name, 'skin', u['used'], u['f'], u['uv'], rest=V[u['used']], info=info[u['used']], nail=nail[u['used']], tan=tangent(V[u['used']], u['f'], u['uv']), palm=q[u['used']])
aF = F[~gl]
au, inv = np.unique(aF, return_inverse=True)
aF = inv.reshape(-1, 3)
# cylindrical coordinates for the skin relief: 7 tiles around the forearm, vertices doubled along the wrap line
from sdf import Hand, load
hd = Hand(load())
Ra, T0_ = hd.k['arm']
p_ = (V[au] - T0_) @ Ra
ua = (np.arctan2(p_[:, 2], p_[:, 0]) / (2 * np.pi) + .5) * 10
va = p_[:, 1] / 18
ids = np.arange(len(au))
fu = ua[aF]
wrap = (fu.max(1) - fu.min(1)) > 5
low = np.unique(aF[wrap][fu[wrap] < 5])
new = {int(i): len(au) + j for j, i in enumerate(low)}
for f_ in np.where(wrap)[0]:
    for j in range(3):
        if ua[aF[f_, j]] < 5:
            aF[f_, j] = new[int(aF[f_, j])]
sel = np.concatenate([ids, low])
uvA = np.stack([np.concatenate([ua, ua[low] + 10]), va[sel]], 1)
au = au[sel]
mesh('skinA', 'skin', au, aF, uvA, rest=V[au], info=info[au], nail=np.full((len(au), 2), -3.), tan=tangent(V[au], aF, uvA), palm=q[au])
# --- glove
gu, inv = np.unique(F[gl], return_inverse=True)
gF = inv.reshape(-1, 3)
back = -np.ones(len(V), int)
back[gu] = np.arange(len(gu))
Ag_ = adj(gF, len(gu))


def glovelight(k):                                   # yarn passes light on: what falls beside a thread reaches it too, and lit skin glows into it
    L = at(k, 'gloveT')
    S_ = L
    for _ in range(90):
        S_ = .4 * S_ + .6 * (Ag_ @ S_)
    s_ = skinlight(k)[gu]
    y = lambda a: (a @ [.2126, .7152, .0722])[:, None]
    return (1 - 1.05 * tip_[gu][:, None]) * (1 - .40 * hol_[gu][:, None]) * (.50 * L + .28 * S_) + .22 * s_ * np.clip(1.25 * y(L).mean() / y(s_).mean(), .8, 2.2)


pool('glove', K['G'][:, gu], gF, glovelight, extra=K['fold'][:, gu], smooth=7)
V0 = K['G'][0]
for name, s in (('D', 1), ('P', 0)):
    u = np.load(f'work/uvn{s}.npz')
    mesh('glove' + name, 'glove', back[u['used']], u['f'], u['uv'], tan=tangent(V0[u['used']], u['f'], u['uv']), rest=np.concatenate([V[u['used']], K['fphase'][u['used']][:, None]], 1), gap=K['gap'][u['used']])
# --- rolls of net at the root of the little finger
from folds import build
from scipy.spatial import cKDTree
u = np.load('work/uvn0.npz')
fP, fF, fuv, fb, fs = build(K['G'][:, gu], gF, K['gfold'], back[u['used']], u['uv'], float(u['size']))
gl_ = [glovelight(k) for k in range(NK)]


def foldlight(k):
    L = gl_[k]
    for _ in range(12):
        L = .5 * L + .5 * (Ag_ @ L)
    return L[fb] * fs[:, None]


pool('fold', fP, fF, foldlight, extra=np.zeros((NK, len(fb))), smooth=1)
mesh('fold', 'fold', np.arange(len(fb)), fF, fuv, tan=tangent(fP[0].astype(float), fF, fuv), rest=np.concatenate([V[gu][fb], K['fphase'][gu][fb][:, None]], 1), gap=np.full(len(fb), .9))
# --- cuff
sh = lambda a: a.reshape(NK, -1, 3)
nc = C['B'].shape[2]
pool('band', sh(C['B']), C['FB'], lambda k: at(k, 'bandT'), smooth=2, wrapcols=nc)
meta_cols = C['R'].shape[2]
pool('ruffle', sh(C['R']), C['FR'], lambda k: at(k, 'rufT') * C['ao'][k][:, None], smooth=1, wrapcols=C['R'].shape[2])
n = nc * C['B'].shape[1]
mesh('band', 'band', np.arange(n), C['FB'], C['uvB'] / [34., 9.5], tan=tangent(sh(C['B'])[0], C['FB'], C['uvB']))
n = C['R'].shape[2] * C['R'].shape[1]
mesh('ruffle', 'ruffle', np.arange(n), C['FR'], C['uvR'] / [99., 37.], tan=tangent(sh(C['R'])[0], C['FR'], C['uvR']))
meta['pools']['ruffle']['cols'] = int(meta_cols)
# --- ring: rigid, one matrix per key
a = cfg['ring_roll']
Q = __import__('ringq').ring_q()
M = np.zeros((NK, 4, 4))
for k in range(NK):
    M[k, :3, :3] = K['ring'][k][:, :3] @ Q
    M[k, :3, 3] = K['ring'][k][:, 3] + K['ring'][k][:, :3] @ [0, 0, -1.5] - M[k, :3, :3] @ [0, 0, -1.2]        # the ring turns about its own centre
    M[k, 3, 3] = 1
meta['ring'] = M.transpose(0, 2, 1).reshape(NK, 16).round(5).tolist()
for n_, v, f, b in (('gold', 'V', 'F', 'goldT'), ('pearl', 'PV', 'PF', 'pearlT')):
    P = G[v]
    L = bk[0][b].astype(float)
    A = adj(G[f], len(P))
    for _ in range(10):
        L = .5 * L + .5 * (A @ L)
    meta['meshes'][n_] = {'position': put(P.astype(np.float32)), 'normal': put((G['NV'] if n_ == 'gold' else vnorm(P, G[f])).astype(np.float32)), 'index': put(G[f].astype(np.uint32)), 'light': put(L.astype(np.float32))}
meta['focus'] = K['pts'].round(2).tolist()            # points under the surface with their depth below it, for the autofocus
meta['lmax'] = LMAX
from anim import pose as pose_, LOOP as LOOP_
Pk = [pose_(load_(), k * LOOP_ / NK) for k in range(NK)]
meta['tendons'] = [[round(p['ten'][f], 3) for f in FING] + [round(x, 3) for x in p['flex']] for p in Pk]
os.makedirs('public/data', exist_ok=True)
open('public/data/scene.bin', 'wb').write(b''.join(blob))
json.dump(meta, open('public/data/scene.json', 'w'))
print('packed', round(off / 1e6, 1), 'MB; light keys', have)
