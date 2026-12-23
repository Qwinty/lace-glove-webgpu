"""The loop: pose as a function of time. Everything is periodic and passes through the hero pose at t=0."""
import copy
import numpy as np
from rig import *
LOOP = 10.0
KEYS = 24
W0 = 2 * np.pi / LOOP
S = lambda t, ph, k=1: np.sin(k * W0 * t + ph) - np.sin(ph)
soft = lambda s: .70 * s + .30 * (np.sqrt(s * s + .04) - .2)            # the return swing (to the right) is smaller, so the hand stays in frame
Rw = lambda w: rz(np.radians(w[1])) @ rx(np.radians(w[0])) @ ry(np.radians(w[2]))


def pose(P0, t):
    P = copy.deepcopy(P0)
    d = np.pi / 180
    # a slow wave through the fingers, the little finger leads
    for f, ph, a in (('pinky', .35, 1.0), ('ring', -.2, .95), ('middle', -.8, .9), ('index', -1.35, .85)):
        w = S(t, ph) + .28 * S(t, 2 * ph + .9, 2)
        w = soft(w) if f in ('index', 'middle') else w
        P[f][2] += -7.5 * a * w
        P[f][3] += -9.5 * a * (S(t, ph - .35) + .25 * S(t, 2 * ph + .4, 2))
        P[f][4] += -5.0 * a * S(t, ph - .6)
        P[f][0] += {'pinky': 2.2, 'ring': .8, 'middle': -.3, 'index': -1.6}[f] * S(t, ph - .2)
    P['thumb'][0] += 2.2 * S(t, -.9)
    P['thumb'][1] += -3.4 * S(t, -.6)
    P['thumb'][3] += -3.5 * S(t, -1.0)
    P['thumb'][5] += -5.5 * S(t, -1.3) - 1.2 * S(t, .4, 2)
    # forearm turns about the elbow, the hand follows through the wrist
    Rh0 = rotvec(np.array(P0['rot']))
    Ra0 = Rh0 @ Rw(P0['wrist'])
    T0 = np.array(P0['pos'], float)
    E = T0 - Ra0[:, 1] * 245
    dr = rotvec(np.array([1.3 * S(t, .5) * d, 3.0 * S(t, -.4) * d, .95 * soft(S(t, .2)) * d]))
    Ra = dr @ Ra0
    P['wrist'][0] += 4.6 * soft(S(t, .15)) + .8 * S(t, .8, 2)
    P['wrist'][1] += 2.4 * S(t, -.7)
    Rh = Ra @ Rw(P['wrist']).T
    from scipy.spatial.transform import Rotation as Ro
    P['rot'] = list(Ro.from_matrix(Rh).as_rotvec())
    P['pos'] = list(E + Ra[:, 1] * 245 + np.array([0, .9 * S(t, 1.1), 0]))
    # tendons: the finger that lifts pulls its string on the back of the hand tight, the one that closes tightens the inside of the forearm
    P['ten'], cl = {}, {}
    for f, ph in (('pinky', .35), ('ring', -.2), ('middle', -.8), ('index', -1.35)):
        lift = .5 + .5 * np.sin(W0 * t + ph)                      # 1 = the finger is up
        go = .5 + .5 * np.cos(W0 * t + ph)                        # 1 = it is on its way up
        P['ten'][f] = float(np.clip(.12 + .62 * lift ** 1.4 + .30 * go * lift, 0, 1))
        cl[f] = float(np.clip(.15 + .75 * (1 - lift) ** 1.3 + .15 * (1 - go), 0, 1))
    P['flex'] = [.5 * cl['middle'] + .5 * cl['ring'], cl['pinky'], cl['index'], .5]
    return P
