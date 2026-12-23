import sys
sys.path.insert(0, 'tools')
# blender -b --factory-startup --python tools/bake.py -- k0 k1 step samples : window light with subsurface scattering, per vertex, per key
import bpy, sys, numpy as np, time, math, mathutils, json, os
k0, k1, st, spp = [int(x) for x in sys.argv[sys.argv.index('--') + 1:][:4]]
T0 = time.time()
K = dict(np.load('work/keys.npz'))                    # fully in memory: the files may be rebuilt meanwhile
R = dict(np.load('work/rest.npz'))                    # fully in memory: the files may be rebuilt meanwhile
C = dict(np.load('work/cuff.npz'))                    # fully in memory: the files may be rebuilt meanwhile
G = dict(np.load('work/ring.npz'))                    # fully in memory: the files may be rebuilt meanwhile
cfg = json.load(open('tools/light.json'))
S = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
S.render.engine = 'CYCLES'
p = bpy.context.preferences.addons['cycles'].preferences
p.compute_device_type = 'OPTIX'
p.get_devices()
for x in p.devices:
    x.use = x.type == 'OPTIX'
S.cycles.device = 'GPU'
S.cycles.samples = spp
S.cycles.max_bounces = 6
S.cycles.diffuse_bounces = 4
S.cycles.transparent_max_bounces = 12
S.cycles.sample_clamp_indirect = 4
S.cycles.use_denoising = False
S.render.use_persistent_data = False
S.render.bake.target = 'VERTEX_COLORS'
S.render.bake.use_clear = False


def mat(name, f):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    out = t.nodes.new('ShaderNodeOutputMaterial')
    t.links.new(f(t).outputs[0], out.inputs[0])
    return m


def N(t, k, **inp):
    n = t.nodes.new(k)
    for a, b in inp.items():
        n.inputs[a.replace('_', ' ')].default_value = b
    return n


def mix(t, f, a, b):
    m = N(t, 'ShaderNodeMixShader')
    m.inputs[0].default_value = f
    t.links.new(a.outputs[0], m.inputs[1])
    t.links.new(b.outputs[0], m.inputs[2])
    return m


def skin(t):
    n = t.nodes.new('ShaderNodeBsdfPrincipled')
    n.inputs['Base Color'].default_value = (*cfg['skin'], 1)
    n.inputs['Specular IOR Level'].default_value = 0
    n.inputs['Roughness'].default_value = .6
    n.inputs['Subsurface Weight'].default_value = 1
    n.inputs['Subsurface Radius'].default_value = (1, .50, .36)
    n.inputs['Subsurface Scale'].default_value = cfg['sss_cm']
    return n


white = (1, 1, 1, 1)
M_skin = mat('skin', skin)
M_irr = mat('irr', lambda t: N(t, 'ShaderNodeBsdfDiffuse', Color=white))
M_cloth = mat('cloth', lambda t: mix(t, .55, N(t, 'ShaderNodeBsdfDiffuse', Color=white), N(t, 'ShaderNodeBsdfTranslucent', Color=white)))
veil = lambda op: (lambda t: mix(t, op, N(t, 'ShaderNodeBsdfTransparent'), mix(t, .45, N(t, 'ShaderNodeBsdfDiffuse', Color=(.85, .84, .82, 1)), N(t, 'ShaderNodeBsdfTranslucent', Color=(.85, .84, .82, 1)))))
M_ruf = mat('ruf', veil(.42))
M_glv = mat('glv', veil(.30))
M_band = mat('band', veil(.97))
M_gold = mat('gold', lambda t: N(t, 'ShaderNodeBsdfDiffuse', Color=(.8, .5, .16, 1)))
M_prl = mat('prl', lambda t: N(t, 'ShaderNodeBsdfDiffuse', Color=(.85, .82, .78, 1)))


def add(name, V, F, m, ghost=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata((V / 10).tolist(), [], F.tolist())
    me.shade_smooth()
    me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    S.collection.objects.link(o)
    a = me.color_attributes.new('c', 'FLOAT_COLOR', 'POINT')
    me.color_attributes.active_color = a
    if ghost:                                    # receives light but does not block it
        for v in ('visible_diffuse', 'visible_glossy', 'visible_transmission', 'visible_volume_scatter', 'visible_shadow'):
            setattr(o, v, False)
    return o


gF = R['F'][R['glove']]
gu, inv = np.unique(gF, return_inverse=True)
gF = inv.reshape(-1, 3)
ob = {'skin': add('skin', K['X'][0], R['F'], M_skin)}
ob['glove'] = add('glove', K['G'][0][gu], gF, M_glv)
ob['gloveT'] = add('gloveT', K['G'][0][gu], gF, M_irr, True)
sh = lambda a: a.reshape(-1, 3)
ob['band'] = add('band', sh(C['B'][0]), C['FB'], M_band)
ob['bandT'] = add('bandT', sh(C['B'][0]), C['FB'], M_irr, True)
ob['ruf'] = add('ruf', sh(C['R'][0]), C['FR'], M_ruf)
ob['rufT'] = add('rufT', sh(C['R'][0]), C['FR'], M_cloth, True)
ob['gold'] = add('gold', G['V'], G['F'], M_gold)
ob['goldT'] = add('goldT', G['V'], G['F'], M_irr, True)
ob['pearl'] = add('pearl', G['PV'], G['PF'], M_prl)
ob['pearlT'] = add('pearlT', G['PV'], G['PF'], M_irr, True)

w = bpy.data.worlds.new('w')
S.world = w
w.use_nodes = True
t = w.node_tree
bg = t.nodes['Background']
geo = t.nodes.new('ShaderNodeNewGeometry')
# soft room: warm wall behind and to the left, darker away from the window
sep = t.nodes.new('ShaderNodeSeparateXYZ')
t.links.new(geo.outputs['Incoming'], sep.inputs[0])
ramp = t.nodes.new('ShaderNodeMapRange')
ramp.inputs['From Min'].default_value = -1
ramp.inputs['From Max'].default_value = 1
ramp.inputs['To Min'].default_value = cfg['world_right']
ramp.inputs['To Max'].default_value = cfg['world_left']
t.links.new(sep.outputs[0], ramp.inputs['Value'])          # Incoming points back to the viewer: +1 when looking to -x
back = t.nodes.new('ShaderNodeMapRange')               # +1 when looking to -z, where the wall is
back.inputs['From Min'].default_value = .02
back.inputs['From Max'].default_value = .75
back.inputs['To Max'].default_value = cfg['wall_gain']
t.links.new(sep.outputs[2], back.inputs['Value'])
mul = t.nodes.new('ShaderNodeMath')
mul.operation = 'MULTIPLY'
t.links.new(back.outputs[0], mul.inputs[0])
side_ = t.nodes.new('ShaderNodeMapRange')
side_.inputs['From Min'].default_value = -.8
side_.inputs['From Max'].default_value = .8
side_.inputs['To Min'].default_value = cfg['wall_right']
side_.inputs['To Max'].default_value = cfg['wall_left']
t.links.new(sep.outputs[0], side_.inputs['Value'])
t.links.new(side_.outputs[0], mul.inputs[1])
add_ = t.nodes.new('ShaderNodeMath')
t.links.new(ramp.outputs[0], add_.inputs[0])
t.links.new(mul.outputs[0], add_.inputs[1])
t.links.new(add_.outputs[0], bg.inputs[1])
bg.inputs[0].default_value = (*cfg['world_col'], 1)
for L in cfg['lights']:
    l = bpy.data.lights.new('l', 'AREA')
    l.shape = 'RECTANGLE'
    l.size, l.size_y = L['size']
    l.energy = L['w']
    l.color = L['col']
    o = bpy.data.objects.new('l', l)
    S.collection.objects.link(o)
    o.location = L['pos']
    o.rotation_euler = (mathutils.Vector(L.get('at', (0, 0, 0))) - o.location).to_track_quat('-Z', 'Y').to_euler()


def setv(o, V):
    o.data.vertices.foreach_set('co', (V / 10).astype(np.float32).ravel())
    o.data.update()


os.makedirs('work/bake', exist_ok=True)


def lift(V, F, h):                               # receivers float just above solid parts, so they see contact shadows but not themselves
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for i in range(3):
        for k in range(3):
            n[:, k] += np.bincount(F[:, i], fn[:, k], len(V))
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    c = V.mean(0)
    return V + n * h * (1 if ((V - c) * n).sum() > 0 else -1)


LIFT = {'goldT': lift(G['V'], G['F'], .12), 'pearlT': lift(G['PV'], G['PF'], .12)}
for k in range(k0, k1, st):
    setv(ob['skin'], K['X'][k])
    setv(ob['glove'], K['G'][k][gu])
    setv(ob['gloveT'], K['G'][k][gu])
    for a, b in (('band', 'B'), ('ruf', 'R'), ('rufT', 'R')):
        setv(ob[a], sh(C[b][k]))
    setv(ob['bandT'], lift(sh(C['B'][k]), C['FB'], .35))
    m = K['ring'][k]
    Q = m[:, :3] @ __import__('ringq').ring_q()
    for a, v in (('gold', 'V'), ('goldT', 'V'), ('pearl', 'PV'), ('pearlT', 'PV')):
        setv(ob[a], ((LIFT[a] if a in LIFT else G[v]) - [0, 0, -1.2]) @ Q.T + m[:, 3] + m[:, :3] @ [0, 0, -1.5])
    res = {}
    for n in ('skin', 'gloveT', 'bandT', 'rufT') + (('goldT', 'pearlT') if k == 0 else ()):
        for o in S.collection.objects:
            o.select_set(False)
        ob[n].select_set(True)
        bpy.context.view_layer.objects.active = ob[n]
        for a, b in (('glove', 'gloveT'), ('ruf', 'rufT')):       # sheer fabric does not shade itself
            ob[a].hide_render = n == b
        S.cycles.samples = spp if n == 'skin' else max(32, spp // 2)
        bpy.ops.object.bake(type='COMBINED')
        me = ob[n].data
        c = np.zeros(len(me.vertices) * 4, np.float32)
        me.color_attributes['c'].data.foreach_get('color', c)
        res[n] = c.reshape(-1, 4)[:, :3].astype(np.float16)
    np.savez(f'work/bake/k{k:02d}.npz', **res)
    print('KEY', k, round(time.time() - T0, 1), 's', 'skin mean', res['skin'].astype(float).mean(0).round(3), flush=True)
