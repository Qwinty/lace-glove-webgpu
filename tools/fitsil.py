"""Fit pose and a few proportions to the silhouette measured on the hero photo (measurement only, no pixels are used).
usage: fitsil.py <seed-roll-deg> <out.json> [start.json]   Time-boxed to ~55 s."""
import sys, json, time, cv2, numpy as np
sys.path.insert(0, 'tools')
import numba
numba.set_num_threads(max(2, numba.config.NUMBA_DEFAULT_NUM_THREADS // 4))
from sdf import *
import sdf
from fit import LM, TH, unpack
from scipy.optimize import least_squares
t0 = time.time()
roll = float(sys.argv[1])
out = sys.argv[2]
# hand-corrected silhouette + the region hidden by the ruffle, which is ignored
m = cv2.imread('work/mask.png', 0)
add = [[(487, 470), (440, 565), (402, 650), (372, 720), (350, 800), (332, 875), (460, 990), (590, 960), (640, 700)],
       [(832, 690), (800, 735), (735, 800), (660, 870), (600, 930), (590, 960), (500, 940), (640, 700)],
       [(262, 1050), (165, 1212), (78, 1350), (410, 1350), (465, 1180), (480, 1100)]]
for q in add:
    cv2.fillPoly(m, [np.array(q)], 255)
cv2.fillPoly(m, [np.array([(610, 540), (660, 560), (620, 580), (585, 560), (575, 530)])], 0)
cv2.imwrite('work/mask2.png', m)
ign = np.zeros_like(m)
cv2.fillPoly(ign, [np.array([(180, 940), (320, 860), (470, 985), (595, 960), (600, 1190), (430, 1195), (250, 1070)])], 1)
cv2.circle(ign, (812, 578), 62, 1, -1)
step = 15
yy, xx = np.mgrid[step // 2:1350:step, step // 2:1080:step]
yy, xx = yy.ravel(), xx.ravel()
mb = (m > 127).astype(np.uint8)
dist = cv2.distanceTransform(mb, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - mb, cv2.DIST_L2, 5)
sel = (ign[yy, xx] == 0) & (np.abs(dist[yy, xx]) < 70)
yy, xx = yy[sel], xx[sel]
tgt = np.clip(dist[yy, xx] / 5.1, -4, 4)                 # signed distance to the contour in mm
f = H / 2 / np.tan(FOV / 2 * np.pi / 180)
ray = np.stack([(xx + .5 - W / 2) / f, (H / 2 - yy - .5) / f, -np.ones(len(xx))], 1)
zs = np.linspace(-60, 75, 28)
pts = (np.array([0, 0, DIST]) + ray[:, None] * (DIST - zs)[None, :, None]).reshape(-1, 3)


def shape(x, P):
    q = x[-3:]
    P['arm'] = [float(q[0]), float(q[1])]
    return P


z = np.array([.80, -.42, np.sin(np.radians(roll))])
y = np.array([.47, .88, -.05])
z /= np.linalg.norm(z)
y -= z * (y @ z)
y /= np.linalg.norm(y)
r0 = Ro.from_matrix(np.stack([np.cross(y, z), y, z], 1)).as_rotvec()
prior = list(r0) + [-12, -43, 0]
sig = [.3] * 3 + [40, 40, 4]
pr = {'index': [-5, 0, 12, 24, 9], 'middle': [0, 0, 26, 38, 15], 'ring': [4, 0, 36, 48, 19], 'pinky': [12, 0, 40, 42, 18]}
for k in FING:
    prior += pr[k]
    sig += [5, 5, 9, 9, 4]
prior += [32, 32, 65, 12, 0, 14]
sig += [12, 12, 14, 8, 4, 7]
prior += [0, 0, 0]
sig += [16, 10, 22]
prior += [1] * 5 + [1, 1, 1]
sig += [.04] * 5 + [.06, .06, .04]
prior, sig = np.array(prior, float), np.array(sig, float)


def model(x):
    return shape(x, unpack(x[:-3]))


def res(x):
    P = model(x)
    hd = Hand(P)
    k = hd.k
    r = []
    for g in FING:
        for i, (w, lm) in enumerate(zip([.0, .7, .7, 1.2], LM[g])):
            q = k[g + str(i)][1] if i < 3 else k[g + 'tip']
            r += list((project(q) - lm) * w / 6)
    for i, (w, lm) in enumerate(zip([0, .4, .7, 1.2], TH)):
        q = k['thumb' + str(i)][1] if i < 3 else k['thumbtip']
        r += list((project(q) - lm) * w / 6)
    d = hd(pts, far=8.).reshape(-1, len(zs)).min(1) - .8             # fabric thickness
    e = np.clip(-d, -4, 4) - tgt
    return np.concatenate([r, e * .28, (x - prior) / sig])


if __name__ == '__main__':
    x0 = prior.copy()
    if len(sys.argv) > 3:
        x0 = np.array(json.load(open(sys.argv[3]))['x'])

    class Stop(Exception):
        pass
    best = [1e18, x0]

    def rr(x):
        if time.time() - t0 > 25:
            raise Stop
        r = res(x)
        c = (r ** 2).sum() / 2
        if c < best[0]:
            best[0], best[1] = c, x.copy()
        return r
    try:
        least_squares(rr, x0, x_scale=sig, diff_step=2e-3, max_nfev=30)
    except Stop:
        pass
    P = model(best[1])
    P['x'] = list(best[1])
    json.dump(P, open(out, 'w'), indent=1)
    hd = Hand(P)
    d = hd(pts, far=8.).reshape(-1, len(zs)).min(1) - .8
    e = np.clip(-d, -4, 4) - tgt
    print('roll', roll, 'cost', round(best[0], 1), 'sil rms mm', round(float(np.sqrt((e ** 2).mean())), 2), 'dorsal', np.round(hd.Rh[:, 2], 2))
    for k in FING + ['thumb', 'wrist']:
        print(' ', k, np.round(P[k], 1))
    print('  fs', np.round(list(P['fs'].values()), 2), 'arm/palm', np.round(best[1][-3:], 2))
