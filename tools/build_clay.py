import sys, time
sys.path.insert(0, 'tools')
import numpy as np
from sdf import *
from mesh import *
h = float(sys.argv[1]) if len(sys.argv) > 1 else 1.4
t = time.time()
H = Hand(load())
V, F = polygonize(H, [-130, -190, -75], [90, 115, 85], h)
V, F = collapse_short(V, F, h * .5, 6)
F = orient(V, F, H.grad)
V = relax(V, F, H, 6)
print('mesh', len(V), len(F), round(time.time() - t, 1), 's')
np.savez('work/clay.npz', V=V, F=F)
