# blender -b --python tools/clay_render.py -- mesh.npz out_prefix "az[:el[:zoom[:x_y_z cm]]],..." width
import bpy, sys, numpy as np, math, mathutils
a = sys.argv[sys.argv.index('--') + 1:]
d = np.load(a[0])
W = int(a[3]) if len(a) > 3 else 540
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene


def add(V, F, col, name):
    m = bpy.data.meshes.new(name)
    m.from_pydata((V / 10).tolist(), [], F.tolist())
    m.shade_smooth()
    o = bpy.data.objects.new(name, m)
    S.collection.objects.link(o)
    mt = bpy.data.materials.new(name)
    mt.use_nodes = True
    b = mt.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*col, 1)
    b.inputs['Roughness'].default_value = .5
    m.materials.append(mt)


add(d['V'], d['F'], (.75, .5, .4), 'h')
for i, c in ((2, (.8, .8, .8)), (3, (.8, .8, .75)), (4, (.8, .5, .15))):
    if f'V{i}' in d:
        add(d[f'V{i}'], d[f'F{i}'], c, f'g{i}')
S.render.engine = 'CYCLES'
p = bpy.context.preferences.addons['cycles'].preferences
p.compute_device_type = 'OPTIX'
p.get_devices()
for x in p.devices:
    x.use = x.type == 'OPTIX'
S.cycles.device = 'GPU'
S.cycles.samples = 48
S.cycles.use_denoising = True
S.render.resolution_x = W
S.render.resolution_y = int(W * 1.25)
S.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new('w')
S.world = w
w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (.35, .33, .3, 1)
w.node_tree.nodes['Background'].inputs[1].default_value = .55
l = bpy.data.lights.new('l', 'AREA')
l.size = 60
l.energy = 45000
lo = bpy.data.objects.new('l', l)
S.collection.objects.link(lo)
lo.location = (-70, 50, 45)
lo.rotation_euler = (-lo.location).to_track_quat('-Z', 'Y').to_euler()
c = bpy.data.cameras.new('c')
co = bpy.data.objects.new('c', c)
S.collection.objects.link(co)
S.camera = co
c.sensor_fit = 'VERTICAL'
c.angle = math.radians(20)
D = 675 / 5.1 / math.tan(math.radians(10)) / 10
for i, az in enumerate(a[2].split(',')):
    q = az.split(':')
    A = math.radians(float(q[0]))
    e = math.radians(float(q[1])) if len(q) > 1 else 0
    D2 = D * (float(q[2]) if len(q) > 2 else 1)
    t = mathutils.Vector([float(x) for x in q[3].split('_')]) if len(q) > 3 else mathutils.Vector((0, 0, 0))
    co.location = t + mathutils.Vector((D2 * math.sin(A) * math.cos(e), D2 * math.sin(e), D2 * math.cos(A) * math.cos(e)))
    f = (t - co.location).normalized()
    r = f.cross(mathutils.Vector((0, 1, 0))).normalized()
    u = r.cross(f)
    co.rotation_euler = mathutils.Matrix((r, u, -f)).transposed().to_euler()
    S.render.filepath = f'{a[1]}_{i}.png'
    bpy.ops.render.render(write_still=True)
