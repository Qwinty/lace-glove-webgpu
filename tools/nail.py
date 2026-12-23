"""Nail plates: five curved patches seated on the last phalanges, in the frame of that bone (x across, y towards the tip, z up)."""
import numpy as np
NB, NA = 40, 27
HALF = {'index': 4.15, 'middle': 4.3, 'ring': 4.1, 'pinky': 3.5, 'thumb': 5.4}
Y0, Y1 = .41, .985                                # from the cuticle to the free edge, share of the bone length
a = np.linspace(-1, 1, NA)
b = np.linspace(0, 1, NB)
A, B = np.meshgrid(a, b)
E = np.abs(A)
base, top = .21 * E ** 2.3, 1 - .26 * E ** 2.3       # an almond
S = base + (top - base) * B                       # share of the plate length at each node


def plates(hd, names):
    """local points (5, NB, NA, 3) for a posed hand"""
    out = []
    for f in names:
        R, o, L = hd.k[f + '2']
        x = A * HALF[f] * (1.02 - .03 * S - .13 * S ** 3)
        y = L * (Y0 + (Y1 - Y0) * S)

        def height(x, y):
            z = np.full(x.shape, 14.)
            for _ in range(30):
                p = o + np.stack([x, y, z], -1).reshape(-1, 3) @ R.T
                z -= np.clip(hd(p).reshape(x.shape), -3, 3) * .8
                z = np.maximum(z, -6)
            return z
        z = height(x, y)
        # the plate keeps its line where the fingertip rounds off beneath it
        yc = L * (Y0 + (Y1 - Y0) * b)
        zc = height(np.zeros(NB), yc)
        k = np.polyfit(yc[6:22], zc[6:22], 1)
        arch = -.082 * x ** 2 * (4.6 / HALF[f])
        flat = np.polyval(k, y) - .034 * np.maximum(y - yc[12], 0) ** 2 + arch
        w = np.clip((S - .30) / .35, 0, 1)
        w = w * w * (3 - 2 * w)
        z = np.maximum(z, z * (1 - w) + flat * w)     # past the fingertip the plate runs on by itself
        from scipy.ndimage import gaussian_filter, maximum_filter
        z0 = z
        z = gaussian_filter(z, (3.2, 2.4), mode='nearest')      # one clean curve, whatever the mesh of the skin does
        z = z + gaussian_filter(maximum_filter(np.clip(z0 - z, 0, 1.), 7), 1.6, mode='nearest')
        z = z + .20 + .14 * w - .34 * E ** 5
        out.append(np.stack([x, y, z], -1))
    return np.array(out)


def faces():
    i = np.arange(NB * NA).reshape(NB, NA)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    f = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    return np.concatenate([f + k * NB * NA for k in range(5)])
