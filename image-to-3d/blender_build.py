"""Run: blender -b --factory-startup -P blender_build.py -- <mode> <workdir> <outdir> <name> [mesh.glb]
mode: relief | extrude | object | room"""
import bpy, bmesh, sys, os, math
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index('--') + 1:]
mode, work, out, name = argv[:4]
os.makedirs(out, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
sc = bpy.context.scene

def load_img(path):
    return bpy.data.images.load(os.path.abspath(path), check_existing=True)

def image_material(name, img_path, rough=0.55):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes['Principled BSDF']
    tex = nt.nodes.new('ShaderNodeTexImage'); tex.image = load_img(img_path)
    tex.extension = 'EXTEND'
    nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    bsdf.inputs['Roughness'].default_value = rough
    return m

def color_material(name, rgb, rough=0.6):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*rgb, 1); b.inputs['Roughness'].default_value = rough
    return m

def read_gray(path):
    img = load_img(path); img.colorspace_settings.name = 'Non-Color'
    w, h = img.size
    a = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(a)
    return a.reshape(h, w, 4)[..., 0], w, h   # row 0 = bottom of image (Blender convention)

def resample(a, nx, ny):
    h, w = a.shape
    ys = np.linspace(0, h - 1, ny); xs = np.linspace(0, w - 1, nx)
    y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1); x1 = np.minimum(x0 + 1, w - 1)
    fy = (ys - y0)[:, None]; fx = (xs - x0)[None, :]
    return (a[y0][:, x0] * (1 - fy) * (1 - fx) + a[y0][:, x1] * (1 - fy) * fx +
            a[y1][:, x0] * fy * (1 - fx) + a[y1][:, x1] * fy * fx)

# ---------------------------------------------------------------- builders
def build_relief():
    d, W, H = read_gray(f'{work}/depth16.png')
    asp = W / H
    sx, sy = (2.0, 2.0 / asp) if asp >= 1 else (2.0 * asp, 2.0)
    n = 400
    nx, ny = (n, max(2, round(n / asp))) if asp >= 1 else (max(2, round(n * asp)), n)
    z = resample(d, nx, ny)
    # gentle smoothing to kill depth noise
    k = np.array([1, 4, 6, 4, 1], np.float32); k /= k.sum()
    z = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 2, mode='edge'), k, 'valid'), 1, z)
    z = np.apply_along_axis(lambda c: np.convolve(np.pad(c, 2, mode='edge'), k, 'valid'), 0, z)
    depth_amt = 0.35 * min(sx, sy)
    xs = np.linspace(-sx / 2, sx / 2, nx); ys = np.linspace(-sy / 2, sy / 2, ny)
    X, Y = np.meshgrid(xs, ys)
    verts = np.stack([X, Y, z * depth_amt], -1).reshape(-1, 3)
    idx = np.arange(nx * ny).reshape(ny, nx)
    faces = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    me = bpy.data.meshes.new('relief')
    me.from_pydata(verts.tolist(), [], faces.tolist())
    uv = me.uv_layers.new(name='UVMap')
    U, V = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny))
    vuv = np.stack([U, V], -1).reshape(-1, 2)
    li = np.empty(len(me.loops), np.int64); me.loops.foreach_get('vertex_index', li)
    uv.data.foreach_set('uv', vuv[li].ravel())
    me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool))
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    ob.data.materials.append(image_material('relief_mat', f'{work}/color.png'))
    ob.data.materials.append(color_material('back', (0.08, 0.08, 0.09)))
    sol = ob.modifiers.new('thickness', 'SOLIDIFY'); sol.thickness = 0.06; sol.offset = -1
    sol.material_offset = 1; sol.material_offset_rim = 1
    ob.rotation_euler = (math.radians(90), 0, 0)   # stand it up like a panel facing -Y
    return ob

def build_extrude():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from skimage_contours import contours  # helper written next to this file
    polys, W, H = contours(f'{work}/mask.png')
    asp = W / H
    scale = 2.0 / max(W, H)
    cu = bpy.data.curves.new('outline', 'CURVE'); cu.dimensions = '2D'; cu.fill_mode = 'BOTH'
    thick = 0.12
    cu.extrude = thick / 2; cu.bevel_depth = 0.012; cu.bevel_resolution = 2
    for p in polys:
        sp = cu.splines.new('POLY'); sp.points.add(len(p) - 1)
        for i, (x, y) in enumerate(p):
            sp.points[i].co = ((x - W / 2) * scale, (y - H / 2) * scale, 0, 1)
        sp.use_cyclic_u = True
    ob = bpy.data.objects.new(name, cu); sc.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    bpy.ops.object.convert(target='MESH')
    ob = bpy.context.view_layer.objects.active
    me = ob.data
    # planar UV from front: image space
    uv = me.uv_layers.new(name='UVMap') if not me.uv_layers else me.uv_layers[0]
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    vu = co[:, 0] / scale / W + 0.5; vv = co[:, 1] / scale / H + 0.5
    li = np.empty(len(me.loops), np.int64); me.loops.foreach_get('vertex_index', li)
    uv.data.foreach_set('uv', np.stack([vu, vv], -1)[li].ravel())
    me.materials.clear(); me.materials.append(image_material('extrude_mat', f'{work}/color.png', 0.4))
    ob.rotation_euler = (math.radians(90), 0, 0)
    return ob

def build_object(mesh_path):
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(mesh_path))
    ob = [o for o in sc.objects if o.type == 'MESH'][0]; ob.name = name
    me = ob.data
    m = bpy.data.materials.new('vcol'); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes['Principled BSDF']
    ca = nt.nodes.new('ShaderNodeVertexColor')
    if me.color_attributes: ca.layer_name = me.color_attributes[0].name
    nt.links.new(ca.outputs['Color'], b.inputs['Base Color']); b.inputs['Roughness'].default_value = 0.6
    me.materials.clear(); me.materials.append(m)
    for p in me.polygons: p.use_smooth = True
    return ob


# ---------------------------------------------------------------- room mode: depth -> perspective 3D scene
def build_room():
    d, W, H = read_gray(f'{work}/depth16.png')
    b = 6; d = d[b:-b, b:-b]; H2, W2 = d.shape           # drop edge artifacts of the depth net
    nx = 480; ny = round(nx * H2 / W2)
    z = resample(d, nx, ny)
    disp = 0.22 + 0.78 * z; dist = 1.0 / disp             # relative inverse depth -> distance
    fov = math.radians(72); f = 0.5 / math.tan(fov / 2)   # normalized to image width
    u = (np.linspace(b, W - b, nx) / W - 0.5)[None, :]
    v = ((np.linspace(b, H - b, ny) - H / 2) / W)[:, None]
    verts = np.stack([u / f * dist, dist, v / f * dist], -1).reshape(-1, 3)
    idx = np.arange(nx * ny).reshape(ny, nx)
    q = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    dd = dist.ravel()[q]; keep = dd.max(1) / dd.min(1) < 1.06   # tear at depth jumps instead of stretching
    me = bpy.data.meshes.new('room'); me.from_pydata(verts.tolist(), [], q[keep].tolist())
    uv = me.uv_layers.new(name='UVMap')
    U, V = np.meshgrid(np.linspace(b / W, 1 - b / W, nx), np.linspace(b / H, 1 - b / H, ny))
    li = np.empty(len(me.loops), np.int64); me.loops.foreach_get('vertex_index', li)
    uv.data.foreach_set('uv', np.stack([U, V], -1).reshape(-1, 2)[li].ravel())
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    m = bpy.data.materials.new('room_photo'); m.use_nodes = True; nt = m.node_tree
    bs = nt.nodes['Principled BSDF']; tex = nt.nodes.new('ShaderNodeTexImage'); tex.image = load_img(f'{work}/color.png')
    tex.extension = 'EXTEND'
    bs.inputs['Base Color'].default_value = (0, 0, 0, 1)
    nt.links.new(tex.outputs['Color'], bs.inputs['Emission Color']); bs.inputs['Emission Strength'].default_value = 1.0
    me.materials.append(m)
    cam_d = bpy.data.cameras.new('cam'); cam_d.sensor_fit = 'HORIZONTAL'; cam_d.angle = math.radians(80)
    cam = bpy.data.objects.new('cam', cam_d); sc.collection.objects.link(cam); sc.camera = cam
    w = bpy.data.worlds.new('w'); w.use_nodes = True; sc.world = w
    w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.02, 0.02, 0.02, 1)
    r = sc.render; r.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 16
    sc.cycles.use_denoising = False; r.resolution_x = 1600; r.resolution_y = round(1600 * H / W)
    sc.view_settings.view_transform = 'Standard'
    # novel viewpoints: step back + sideways, aim at scene center (shows the depth)
    tgt = Vector((0, 1.6, 0))
    for i, (x, y, zc) in enumerate([(-0.55, -0.6, 0.25), (0.55, -0.6, -0.1)]):
        cam.location = (x, y, zc); cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler()
        r.filepath = os.path.abspath(f'{out}/{name}_view{i + 1}.png'); bpy.ops.render.render(write_still=True)
    cam.location = (0, 0, 0); cam.rotation_euler = (math.radians(90), 0, 0)
    bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
    bpy.ops.export_scene.gltf(filepath=os.path.abspath(f'{out}/{name}.glb'), use_selection=True)
    bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(f'{out}/{name}.blend'))
    print('BUILD OK room', out); sys.exit(0)

if mode == 'room':
    build_room()

# ---------------------------------------------------------------- scene
ob = {'relief': build_relief, 'extrude': build_extrude}.get(mode, lambda: build_object(argv[4]))()
bpy.context.view_layer.update()
bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
mn = Vector([min(v[i] for v in bb) for i in range(3)]); mx = Vector([max(v[i] for v in bb) for i in range(3)])
ctr = (mn + mx) / 2; size = (mx - mn).length
# sit on the floor at origin
ob.location -= Vector((ctr.x, ctr.y, mn.z))
bpy.context.view_layer.update()
ctr = Vector((0, 0, (mx.z - mn.z) / 2))

bpy.ops.mesh.primitive_plane_add(size=size * 8); floor = bpy.context.active_object
floor.data.materials.append(color_material('floor', (0.45, 0.46, 0.5), 0.9)); floor.is_shadow_catcher = False

cam_d = bpy.data.cameras.new('cam'); cam_d.lens = 50
cam = bpy.data.objects.new('cam', cam_d); sc.collection.objects.link(cam); sc.camera = cam
yaw = math.radians(-28 if mode != 'object' else -35); pitch = math.radians(18)
dist = size * 1.9
cam.location = ctr + Vector((-math.sin(yaw) * math.cos(pitch) * dist, -math.cos(yaw) * math.cos(pitch) * dist, math.sin(pitch) * dist))
cam.rotation_euler = (ctr - cam.location).to_track_quat('-Z', 'Y').to_euler()

def light(kind, loc, energy, s=1.0):
    ld = bpy.data.lights.new(kind, 'AREA'); ld.energy = energy; ld.size = s * size
    lo = bpy.data.objects.new(kind, ld); sc.collection.objects.link(lo); lo.location = loc
    lo.rotation_euler = (ctr - lo.location).to_track_quat('-Z', 'Y').to_euler()
light('key', ctr + Vector((-1.2, -1.6, 1.8)) * size, 110 * size ** 2, 1.2)
light('fill', ctr + Vector((1.8, -1.0, 0.8)) * size, 35 * size ** 2, 2.0)
light('rim', ctr + Vector((0.5, 2.0, 1.5)) * size, 70 * size ** 2, 1.0)
w = bpy.data.worlds.new('w'); w.use_nodes = True; sc.world = w
w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.9, 0.92, 0.95, 1)
w.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.12

r = sc.render; r.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 48
sc.cycles.use_denoising = False; r.resolution_x = r.resolution_y = 900
sc.view_settings.view_transform = 'AgX' if 'AgX' in [i.identifier for i in sc.view_settings.bl_rna.properties['view_transform'].enum_items] else 'Filmic'
sc.view_settings.look = 'None'
r.filepath = os.path.abspath(f'{out}/{name}_render.png')
bpy.ops.render.render(write_still=True)

# exports: only the model in the glb, everything in the .blend
bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
bpy.ops.export_scene.gltf(filepath=os.path.abspath(f'{out}/{name}.glb'), use_selection=True, export_apply=True)
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(f'{out}/{name}.blend'))
print('BUILD OK', mode, out)
