"""Procedural model of the floating vanity from the bathroom render, textured with crops of the render.
Run: blender -b --factory-startup -P vanity_model.py -- <texdir> <outdir>"""
import bpy, bmesh, sys, os, math
from mathutils import Vector
tex, out = sys.argv[sys.argv.index('--') + 1:][:2]
os.makedirs(out, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
sc = bpy.context.scene

def mat_img(name, img, rough, spec=0.5):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes['Principled BSDF']
    t = nt.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(os.path.abspath(f'{tex}/{img}'))
    nt.links.new(t.outputs['Color'], b.inputs['Base Color']); b.inputs['Roughness'].default_value = rough
    return m
def mat_col(name, rgb, rough, metal=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*rgb, 1); b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal; return m

MARBLE = mat_img('marble', 'marble_t.png', 0.18); OAK = mat_img('oak', 'oak_t.png', 0.55)
COPPER = mat_col('brushed_copper', (0.72, 0.42, 0.26), 0.3, 1.0)
TOWEL = mat_col('towel', (0.86, 0.86, 0.84), 0.95); DARK = mat_col('basin_inside', (0.85, 0.85, 0.85), 0.2)

parts = []
def box(name, size, loc, mat, bevel=0.003, uv=1.2):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc); o = bpy.context.active_object
    o.name = name; o.scale = size; bpy.ops.object.transform_apply(scale=True)
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.cube_project(cube_size=uv, scale_to_bounds=False); bpy.ops.object.mode_set(mode='OBJECT')
    if bevel:
        m = o.modifiers.new('bevel', 'BEVEL'); m.width = bevel; m.segments = 3; m.limit_method = 'ANGLE'
    o.data.materials.append(mat); parts.append(o); return o

# marble basin block (1.20 x 0.50 x 0.28) with a sunken rectangular basin
mb = box('marble_block', (1.20, 0.50, 0.28), (0, 0, 0.76), MARBLE, 0.004)
bpy.ops.mesh.primitive_cube_add(size=1, location=(-0.18, 0.02, 0.86)); cut = bpy.context.active_object
cut.scale = (0.62, 0.34, 0.16)
bo = mb.modifiers.new('basin', 'BOOLEAN'); bo.object = cut; bo.operation = 'DIFFERENCE'
mb.modifiers.move(1, 0); cut.hide_render = True; cut.hide_viewport = True
# oak drawer box + two drawer fronts
box('drawer_carcass', (1.20, 0.48, 0.26), (0, 0.01, 0.49), OAK, 0.002, 0.6)
for i, x in enumerate((-0.30, 0.30)):
    box(f'drawer_front_{i+1}', (0.594, 0.012, 0.25), (x, -0.236, 0.49), OAK, 0.002, 0.6)
# long floating oak shelf, running out to the right under the plant
box('floor_shelf', (2.05, 0.42, 0.035), (0.40, 0.03, 0.12), OAK, 0.003, 0.6)
# folded towels, two stacks of two
for sx in (-0.42, -0.14):
    for k in range(2):
        box('towel', (0.26, 0.30, 0.065), (sx, -0.02, 0.17 + k * 0.068), TOWEL, 0.03)
# gooseneck tap + two cross handles (brushed copper)
cu = bpy.data.curves.new('spout', 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = 0.011; cu.bevel_resolution = 4
sp = cu.splines.new('BEZIER'); pts = [(0, 0.17, 0.90), (0, 0.17, 1.15), (0, 0.05, 1.12)]
sp.bezier_points.add(len(pts) - 1)
for bp, p in zip(sp.bezier_points, pts):
    bp.co = p; bp.handle_left_type = bp.handle_right_type = 'AUTO'
sp.bezier_points[1].handle_left = (0, 0.17, 1.10); sp.bezier_points[1].handle_right = (0, 0.17, 1.20)
sp.bezier_points[1].handle_left_type = sp.bezier_points[1].handle_right_type = 'ALIGNED'
sp.bezier_points[1].co = (0, 0.13, 1.17); sp.bezier_points[1].handle_left = (0, 0.17, 1.16); sp.bezier_points[1].handle_right = (0, 0.09, 1.18)
tap = bpy.data.objects.new('tap_spout', cu); sc.collection.objects.link(tap); tap.data.materials.append(COPPER)
tap.location = (-0.18, 0, 0); parts.append(tap)
for hx in (-0.34, -0.02):
    bpy.ops.mesh.primitive_cylinder_add(radius=0.015, depth=0.05, location=(hx, 0.17, 0.925)); h = bpy.context.active_object
    h.data.materials.append(COPPER); parts.append(h)
    for a in (0, 90):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.005, depth=0.07, location=(hx, 0.17, 0.955), rotation=(0, math.radians(90), math.radians(a)))
        c = bpy.context.active_object; c.data.materials.append(COPPER); parts.append(c)
# tray with two soap bottles on the right of the counter
box('tray', (0.26, 0.12, 0.01), (0.33, 0.12, 0.905), mat_col('tray_metal', (0.12, 0.12, 0.12), 0.35, 1.0), 0.002)
for bx in (0.27, 0.37):
    bpy.ops.mesh.primitive_cylinder_add(radius=0.03, depth=0.13, location=(bx, 0.12, 0.975)); b = bpy.context.active_object
    b.data.materials.append(mat_col('bottle', (0.92, 0.92, 0.9), 0.15)); parts.append(b)

# join into one object for export
for o in parts:
    o.select_set(True)
bpy.context.view_layer.objects.active = parts[0]
for o in parts:
    bpy.context.view_layer.objects.active = o
    for m in list(o.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
bpy.ops.object.select_all(action='DESELECT')
for o in parts:
    if o.type == 'CURVE':
        o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.convert(target='MESH'); o.select_set(False)
bpy.data.objects.remove(cut)
for o in sc.objects:
    o.select_set(o.type == 'MESH')
bpy.context.view_layer.objects.active = sc.objects['marble_block']; bpy.ops.object.join()
van = bpy.context.active_object; van.name = 'floating_vanity'
for p in van.data.polygons:
    p.use_smooth = False

# studio: back wall like the room, floor, soft daylight
bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0, 0)); fl = bpy.context.active_object
fl.data.materials.append(mat_col('floor', (0.16, 0.18, 0.17), 0.6))
bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0.26, 2), rotation=(math.radians(90), 0, 0)); wl = bpy.context.active_object
wl.data.materials.append(mat_col('wall', (0.72, 0.66, 0.56), 0.8))
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam
cam.data.lens = 40; cam.location = (-1.25, -2.6, 1.25)
cam.rotation_euler = (Vector((0.25, 0, 0.55)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); sc.collection.objects.link(sun)
sun.data.energy = 3.0; sun.data.angle = math.radians(8); sun.rotation_euler = (math.radians(50), math.radians(-25), math.radians(-35))
fill = bpy.data.objects.new('fill', bpy.data.lights.new('fill', 'AREA')); sc.collection.objects.link(fill)
fill.data.energy = 300; fill.data.size = 2.5; fill.location = (-1.5, -2.5, 2.2)
fill.rotation_euler = (Vector((0, 0, 0.6)) - fill.location).to_track_quat('-Z', 'Y').to_euler()
w = bpy.data.worlds.new('w'); w.use_nodes = True; sc.world = w
w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.8, 0.85, 0.95, 1); w.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.25
r = sc.render; r.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 64; sc.cycles.use_denoising = False
r.resolution_x = 1600; r.resolution_y = 1000; sc.view_settings.view_transform = 'AgX'
r.filepath = os.path.abspath(f'{out}/vanity_model_render.png'); bpy.ops.render.render(write_still=True)
bpy.ops.object.select_all(action='DESELECT'); van.select_set(True); bpy.context.view_layer.objects.active = van
bpy.ops.export_scene.gltf(filepath=os.path.abspath(f'{out}/vanity_model.glb'), use_selection=True)
bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(f'{out}/vanity_model.blend'))
print('BUILD OK vanity')
