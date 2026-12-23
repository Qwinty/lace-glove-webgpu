# blender -b --factory-startup --python tools/unwrap.py -- <side 0|1> : flatten one glove piece with minimum stretch
import bpy, sys, numpy as np, time
side = int(sys.argv[sys.argv.index('--') + 1])
t = time.time()
d = np.load('work/rest.npz')
F = d['F'][d['glove'] & (d['side'] == side)]
used, inv = np.unique(F, return_inverse=True)
f = inv.reshape(-1, 3)
V = d['V'][used]
m = bpy.data.meshes.new('p')
m.from_pydata(V.tolist(), [], f.tolist())
o = bpy.data.objects.new('p', m)
bpy.context.scene.collection.objects.link(o)
bpy.context.view_layer.objects.active = o
o.select_set(True)
m.uv_layers.new(name='uv')
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.select_all(action='SELECT')
bpy.ops.uv.unwrap(method='MINIMUM_STRETCH', fill_holes=True, iterations=60, no_flip=True, margin=0)
bpy.ops.object.mode_set(mode='OBJECT')
uv = np.zeros(len(m.loops) * 2, np.float32)
m.uv_layers[0].data.foreach_get('uv', uv)
li = np.zeros(len(m.loops), np.int32)
m.loops.foreach_get('vertex_index', li)
U = np.zeros((len(V), 2))
U[li] = uv.reshape(-1, 2)
# metric scale: millimetres
a = lambda P: np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]])
A3 = np.linalg.norm(a(V), axis=1)
U3 = np.concatenate([U, np.zeros((len(U), 1))], 1)
A2 = a(U3)[:, 2]
if np.median(A2) < 0:
    U[:, 0] *= -1
    A2 = -A2
s = np.sqrt(A3.sum() / np.abs(A2).sum())
U *= s
J = A2 * s * s / A3
# principal stretches
e1 = V[f[:, 1]] - V[f[:, 0]]
e2 = V[f[:, 2]] - V[f[:, 0]]
x = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
n = np.cross(e1, e2)
n /= np.linalg.norm(n, axis=1, keepdims=True)
y = np.cross(n, x)
B = np.stack([np.stack([(e1 * x).sum(1), (e2 * x).sum(1)], 1), np.stack([(e1 * y).sum(1), (e2 * y).sum(1)], 1)], 1)
C = np.stack([U[f[:, 1]] - U[f[:, 0]], U[f[:, 2]] - U[f[:, 0]]], 2)
S = np.linalg.svd(C @ np.linalg.inv(B), compute_uv=False)
print('RESULT side', side, 'verts', len(V), 'flipped', int((J < 0).sum()), 'stretch p2/50/98', np.round(np.percentile(S, [2, 50, 98]), 2),
      'size mm', np.round(np.ptp(U, 0), 1), round(time.time() - t, 1), 's', flush=True)
np.savez(f'work/uv{side}.npz', used=used, U=U, f=f)
