# Kim Cuong - studio group shot: many lamps, staggered, isometric top-down, soft studio light.
# Builds its own scene "KC_Studio" (the product-shot scene stays untouched). Edit TEST/RES/SAMPLES then Run.
import bpy, math, os
from mathutils import Vector, Matrix

TEST = False
RES = 3000 if not TEST else 700
SAMPLES = 160 if not TEST else 24
OUT = os.path.expanduser('~/KimCuong/4_Anh_render/KimCuong_studio_3k.png' if not TEST else '~/KimCuong/4_Anh_render/KimCuong_studio_test.png')

# only 5 colours, reused (tones from the Kowafat reference photos)
G, B, Y, P, L = '#1DB866', '#2453D6', '#FFC21F', '#F6A8A4', '#BBA8EC'   # green, cobalt, sunflower, blush, lilac
# (body, top base) for each lamp, in layout order
PAIRS = [(G, Y), (B, P), (Y, B), (P, G), (L, Y), (G, P), (B, Y)]
BG = '#F3F1EC'

def lin(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)

def pla(name, hexcol, rough=0.45):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    try: m.use_nodes = True
    except Exception: pass
    nt = m.node_tree
    b = nt.nodes.get('Principled BSDF')
    if b is None:
        for n in list(nt.nodes): nt.nodes.remove(n)
        b = nt.nodes.new('ShaderNodeBsdfPrincipled'); o = nt.nodes.new('ShaderNodeOutputMaterial')
        nt.links.new(b.outputs[0], o.inputs[0])
    b.inputs['Base Color'].default_value = lin(hexcol)
    b.inputs['Roughness'].default_value = rough
    for k in ('Specular IOR Level', 'Specular'):
        if k in b.inputs: b.inputs[k].default_value = 0.3; break
    for k in ('Sheen Weight', 'Sheen'):
        if k in b.inputs: b.inputs[k].default_value = 0.2; break
    m.diffuse_color = lin(hexcol)
    return m

def emitter(name, strength):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    try: m.use_nodes = True
    except Exception: pass
    nt = m.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    e = nt.nodes.new('ShaderNodeEmission'); g = nt.nodes.new('ShaderNodeNewGeometry')
    mth = nt.nodes.new('ShaderNodeMath'); mth.operation = 'MULTIPLY_ADD'
    mth.inputs[1].default_value = -strength; mth.inputs[2].default_value = strength
    nt.links.new(g.outputs['Backfacing'], mth.inputs[0]); nt.links.new(mth.outputs[0], e.inputs['Strength'])
    o = nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(e.outputs[0], o.inputs[0])
    return m

# ------------------------------------------------------------------ fresh scene
old = bpy.data.scenes.get('KC_Studio')
if old:
    for ob in list(old.collection.all_objects):
        if ob.name.startswith('KCS_'): bpy.data.objects.remove(ob, do_unlink=True)
    if bpy.context.window.scene == old:
        bpy.context.window.scene = bpy.data.scenes['Scene']
    bpy.data.scenes.remove(old)
for m in [m for m in bpy.data.materials if m.name.startswith(('KCS_body_', 'KCS_top_'))]:
    bpy.data.materials.remove(m)
sc = bpy.data.scenes.new('KC_Studio')
sc.unit_settings.system = 'METRIC'; sc.unit_settings.scale_length = 0.001

body = bpy.data.objects['KC_Than']; top = bpy.data.objects['KC_De_tren']
H = max((body.matrix_world @ Vector(c)).z for c in body.bound_box)
D = max((body.matrix_world @ Vector(c)).x for c in body.bound_box) * 2

# One shared PLA material whose colour comes from each object's Color property.
# (Different materials per object would make Cycles copy the 3M-triangle mesh for every lamp -> out of GPU memory.)
def shared_pla():
    m = bpy.data.materials.get('KCS_PLA') or bpy.data.materials.new('KCS_PLA')
    try: m.use_nodes = True
    except Exception: pass
    nt = m.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    b = nt.nodes.new('ShaderNodeBsdfPrincipled'); o = nt.nodes.new('ShaderNodeOutputMaterial')
    oi = nt.nodes.new('ShaderNodeObjectInfo')
    nt.links.new(oi.outputs['Color'], b.inputs['Base Color']); nt.links.new(b.outputs[0], o.inputs[0])
    b.inputs['Roughness'].default_value = 0.45
    for k in ('Specular IOR Level', 'Specular'):
        if k in b.inputs: b.inputs[k].default_value = 0.3; break
    for k in ('Sheen Weight', 'Sheen'):
        if k in b.inputs: b.inputs[k].default_value = 0.2; break
    return m

SHARED = shared_pla()
for src in (body, top):
    # the product-shot scene keeps its own colour through an object-level slot
    if src.material_slots and src.material_slots[0].link != 'OBJECT':
        keep = src.material_slots[0].material
        src.material_slots[0].link = 'OBJECT'; src.material_slots[0].material = keep
    if len(src.data.materials) == 0: src.data.materials.append(SHARED)
    else: src.data.materials[0] = SHARED

def place(src, name, offset, hexcol, rotz):
    ob = bpy.data.objects.new(name, src.data)
    sc.collection.objects.link(ob)
    ob.matrix_world = Matrix.Translation(offset) @ Matrix.Rotation(rotz, 4, 'Z') @ src.matrix_world
    ob.color = lin(hexcol)
    return ob

# airy staggered layout: 7 lamps in rows of 2-3-2, generous spacing
pitch = D * 1.75
POS = [(-0.5, -1), (0.5, -1), (-1, 0), (0, 0), (1, 0), (-0.5, 1), (0.5, 1)]
# isometric orthographic camera
cd = bpy.data.cameras.new('KCS_Cam'); cd.type = 'ORTHO'
cam = bpy.data.objects.new('KCS_Cam', cd); sc.collection.objects.link(cam)
el, az = math.radians(35.264), math.radians(-45)
look = Vector((0, 0, H * 0.4))
dirv = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
cam.location = look + dirv * 6000
cam.rotation_euler = (look - cam.location).to_track_quat('-Z', 'Y').to_euler()
cd.clip_start = 10; cd.clip_end = 20000
sc.camera = cam
Rm = cam.rotation_euler.to_matrix(); right = Rm.col[0]; up = Rm.col[1]
Rs = math.hypot(D / 2, H / 2)
ext = 0.0; LAMPS = []
for k, ((cx, cy), (bc, tc)) in enumerate(zip(POS, PAIRS)):
    x, y = cx * pitch, cy * pitch * 0.866
    p = Vector((x, y, H / 2)) - look
    ext = max(ext, abs(p.dot(right)) + Rs, abs(p.dot(up)) + Rs)
    rz = math.radians((k * 37) % 360)
    LAMPS.append(place(body, 'KCS_than_%02d' % k, Vector((x, y, 0)), bc, rz))
    LAMPS.append(place(top, 'KCS_de_%02d' % k, Vector((x, y, 0)), tc, rz))
cd.ortho_scale = 2 * ext * 1.04          # breathing room around the group
k = len(POS)
print('lamps in frame:', k)
W = pitch * 3.5

# floor
S = pitch * 20
me = bpy.data.meshes.new('KCS_floor'); me.from_pydata([(-S, -S, 0), (S, -S, 0), (S, S, 0), (-S, S, 0)], [], [(0, 1, 2, 3)])
fl = bpy.data.objects.new('KCS_floor', me); sc.collection.objects.link(fl)
fm = pla('KCS_floor', BG, 0.85)
nt = fm.node_tree; b = nt.nodes.get('Principled BSDF'); o = [n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'][0]
if not any(n.type == 'EMISSION' for n in nt.nodes):
    e = nt.nodes.new('ShaderNodeEmission'); e.inputs['Strength'].default_value = 0.18
    a = nt.nodes.new('ShaderNodeAddShader'); nt.links.new(b.outputs[0], a.inputs[0]); nt.links.new(e.outputs[0], a.inputs[1])
    nt.links.new(a.outputs[0], o.inputs[0])
fl.data.materials.append(fm)

# soft boxes (one-sided emissive planes, invisible to camera)
def softbox(name, center, su, sv, target, strength):
    c = Vector(center); d = (Vector(target) - c).normalized(); q = d.to_track_quat('-Z', 'Y')
    u = q @ Vector((1, 0, 0)) * su / 2; v = q @ Vector((0, 1, 0)) * sv / 2
    m = bpy.data.meshes.new(name); m.from_pydata([tuple(c - u - v), tuple(c + u - v), tuple(c + u + v), tuple(c - u + v)], [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new(name, m); sc.collection.objects.link(ob)
    if m.polygons[0].normal.dot(d) < 0: m.polygons[0].flip()
    m.materials.append(emitter(name + '_m', strength))
    ob.visible_camera = False
    try: ob.visible_shadow = False
    except Exception: pass
    return ob

softbox('KCS_Top', (0, 0, 2.6 * W), 3.2 * W, 3.2 * W, (0, 0, 0), 1.6)             # big overhead diffusion
softbox('KCS_Key', (-1.6 * W, -1.2 * W, 1.5 * W), 1.6 * W, 1.6 * W, (0, 0, 0), 2.6)  # soft key from the left
softbox('KCS_Fill', (1.6 * W, 1.0 * W, 0.9 * W), 1.4 * W, 1.4 * W, (0, 0, 0), 0.8)   # gentle fill

wd = bpy.data.worlds.get('KCS_World') or bpy.data.worlds.new('KCS_World'); sc.world = wd
try: wd.use_nodes = True
except Exception: pass
bg = wd.node_tree.nodes.get('Background')
if bg is None:
    bg = wd.node_tree.nodes.new('ShaderNodeBackground'); ow = wd.node_tree.nodes.new('ShaderNodeOutputWorld')
    wd.node_tree.links.new(bg.outputs[0], ow.inputs[0])
bg.inputs['Color'].default_value = (1, 1, 1, 1); bg.inputs['Strength'].default_value = 0.35

# render settings
sc.render.engine = 'CYCLES'
try:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'METAL'; prefs.get_devices()
    for d in prefs.devices: d.use = True
    sc.cycles.device = 'GPU'
except Exception as e:
    print('GPU', e)
sc.cycles.samples = SAMPLES
sc.cycles.use_adaptive_sampling = True
sc.cycles.adaptive_threshold = 0.008
sc.cycles.use_denoising = True
try: sc.cycles.denoiser = 'OPENIMAGEDENOISE'
except Exception: pass
try: sc.cycles.denoising_prefilter = 'ACCURATE'
except Exception: pass
sc.cycles.filter_width = 1.2
sc.cycles.max_bounces = 6
sc.render.resolution_x = RES; sc.render.resolution_y = RES; sc.render.resolution_percentage = 100
sc.view_settings.view_transform = 'Standard'
try: sc.view_settings.look = 'None'
except Exception: pass
sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGB'
sc.render.filepath = OUT

sc.render.use_persistent_data = False
bpy.context.window.scene = sc
# keep the viewport light: solid shading, lamps hidden in the viewport only (they still render)
for area in bpy.context.screen.areas:
    if area.type == 'VIEW_3D':
        area.spaces.active.shading.type = 'SOLID'
for ob in LAMPS:
    try: ob.hide_set(True, view_layer=sc.view_layers[0])
    except Exception: pass
bpy.ops.wm.save_as_mainfile(filepath=os.path.expanduser('~/KimCuong/2_Blender/KimCuong_scene.blend'))
bpy.ops.render.render(write_still=True, scene=sc.name)
print('saved', OUT)
