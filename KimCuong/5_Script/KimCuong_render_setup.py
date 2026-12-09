"""
Kim Cuong lamp - product render setup (Kowafat-style studio shot).
Run inside Blender. Scale-agnostic: everything is sized from the lamp's bounding box.
Edit CW / RES / SAMPLES / DO_RENDER at the top, then Run.
"""
import bpy, math, os
from mathutils import Vector

CW = 'green'          # colorway: see PALETTE
RES = 1080            # square output in px
SAMPLES = 128
DO_RENDER = True
OUT_DIR = os.path.expanduser('~/@guat/KimCuong/4_Anh_render')

# Tones taken from the reference photos (sRGB hex)
PALETTE = {
    'green': dict(body='#1FB06A', top='#F2C94C', bottom='#2E5BD6'),   # green + butter yellow + cobalt
    'red':   dict(body='#E5342A', top='#1E1E1E', bottom='#1E1E1E'),   # tomato red + black ring
    'lilac': dict(body='#B9A7E6', top='#F5B5B3', bottom='#F5B5B3'),   # lilac + blush pink
    'blue':  dict(body='#2E5BD6', top='#F2C94C', bottom='#F2C94C'),   # cobalt + butter yellow
}
BG = '#F4F3F0'

def lin(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)

scene = bpy.context.scene

# ---------------------------------------------------------------- clean previous setup
for o in [o for o in bpy.data.objects if o.name.startswith('KCR_')]:
    bpy.data.objects.remove(o, do_unlink=True)
for m in [m for m in bpy.data.materials if m.name.startswith('KCR_')]:
    bpy.data.materials.remove(m)

lamp_names = ['KC_Than', 'KC_De_duoi', 'KC_De_tren', 'KC_Truc']
lamp = [bpy.data.objects[n] for n in lamp_names if n in bpy.data.objects]
for o in bpy.data.objects:
    if o.type in ('MESH', 'CURVE') and o not in lamp and not o.name.startswith('KCR_'):
        o.hide_render = True

# world-space bbox of the visible lamp
pts = []
for o in lamp:
    if o.name == 'KC_Truc':
        continue
    pts += [o.matrix_world @ Vector(c) for c in o.bound_box]
xmin = min(p.x for p in pts); xmax = max(p.x for p in pts)
ymin = min(p.y for p in pts); ymax = max(p.y for p in pts)
zmin = min(p.z for p in pts); zmax = max(p.z for p in pts)
cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
W = max(xmax - xmin, ymax - ymin); Hh = zmax - zmin
s = max(W, Hh)
print('lamp bbox', W, Hh, 'z', zmin, zmax)

# ---------------------------------------------------------------- materials
def pla(name, hexcol, rough=0.42):
    m = bpy.data.materials.new('KCR_' + name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    b = m.node_tree.nodes.get('Principled BSDF')
    if b is None:
        b = m.node_tree.nodes.new('ShaderNodeBsdfPrincipled')
        out = [n for n in m.node_tree.nodes if n.type == 'OUTPUT_MATERIAL'] or [m.node_tree.nodes.new('ShaderNodeOutputMaterial')]
        m.node_tree.links.new(b.outputs[0], out[0].inputs[0])
    b.inputs['Base Color'].default_value = lin(hexcol)
    b.inputs['Roughness'].default_value = rough
    for k in ('Specular IOR Level', 'Specular'):
        if k in b.inputs:
            b.inputs[k].default_value = 0.35
            break
    for k in ('Sheen Weight', 'Sheen'):
        if k in b.inputs:
            b.inputs[k].default_value = 0.15
            break
    m.diffuse_color = lin(hexcol)
    return m

def emitter(name, strength):
    m = bpy.data.materials.new('KCR_' + name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    e = nt.nodes.new('ShaderNodeEmission')
    # one-sided softbox: no light from the back face (avoids a bright patch on the backdrop)
    g = nt.nodes.new('ShaderNodeNewGeometry')
    mth = nt.nodes.new('ShaderNodeMath'); mth.operation = 'MULTIPLY_ADD'
    mth.inputs[1].default_value = -strength; mth.inputs[2].default_value = strength
    nt.links.new(g.outputs['Backfacing'], mth.inputs[0])
    nt.links.new(mth.outputs[0], e.inputs['Strength'])
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(e.outputs[0], out.inputs[0])
    return m

pal = PALETTE[CW]
mats = {
    'KC_Than': pla('body_' + CW, pal['body']),
    'KC_De_tren': pla('top_' + CW, pal['top']),
    'KC_De_duoi': pla('bottom_' + CW, pal['bottom']),
    'KC_Truc': pla('axis', '#EDEBE6', 0.5),
}
for o in lamp:
    o.data.materials.clear()
    o.data.materials.append(mats[o.name])
    o.hide_render = False
    if o.name == 'KC_Than':
        n = len(o.data.polygons)
        o.data.polygons.foreach_set('use_smooth', [True] * n)
        o.data.update()

# ---------------------------------------------------------------- mesh helper
def make_mesh(name, verts, faces, mat, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    if smooth:
        me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    ob.data.materials.append(mat)
    return ob

# ---------------------------------------------------------------- cyclorama backdrop
prof = []
front, back, R, top = -7 * s, 1.0 * s, 1.6 * s, 6 * s
for i in range(12):
    prof.append((front + (back - front) * i / 11, 0.0))
for i in range(1, 25):
    a = -math.pi / 2 + (math.pi / 2) * i / 24
    prof.append((back + R * math.cos(a), R + R * math.sin(a)))
for i in range(1, 6):
    prof.append((back + R, R + (top - R) * i / 5))
xs = [-8 * s + 16 * s * i / 16 for i in range(17)]
verts = [(cx + x, cy + y, zmin + z) for (y, z) in prof for x in xs]
nx = len(xs)
faces = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i)
         for j in range(len(prof) - 1) for i in range(nx - 1)]
bg_mat = pla('backdrop', BG, 0.9)
# lift the backdrop toward clean white (keeps the soft shadow under the lamp)
_nt = bg_mat.node_tree
_b = _nt.nodes.get('Principled BSDF')
_o = [n for n in _nt.nodes if n.type == 'OUTPUT_MATERIAL'][0]
_e = _nt.nodes.new('ShaderNodeEmission'); _e.inputs['Strength'].default_value = 0.28
_a = _nt.nodes.new('ShaderNodeAddShader')
_nt.links.new(_b.outputs[0], _a.inputs[0]); _nt.links.new(_e.outputs[0], _a.inputs[1])
_nt.links.new(_a.outputs[0], _o.inputs[0])
make_mesh('KCR_Backdrop', verts, faces, bg_mat, smooth=True)

# ---------------------------------------------------------------- soft boxes (emissive planes, invisible to camera)
def softbox(name, center, size_u, size_v, target, strength):
    c = Vector(center)
    d = (Vector(target) - c).normalized()
    q = d.to_track_quat('-Z', 'Y')
    u = q @ Vector((1, 0, 0)) * size_u / 2
    v = q @ Vector((0, 1, 0)) * size_v / 2
    vs = [tuple(c - u - v), tuple(c + u - v), tuple(c + u + v), tuple(c - u + v)]
    ob = make_mesh(name, vs, [(0, 1, 2, 3)], emitter(name, strength))
    # make sure the face normal points at the target
    if ob.data.polygons[0].normal.dot(d) < 0:
        ob.data.polygons[0].flip()
    ob.visible_camera = False
    try:
        ob.visible_shadow = False
    except Exception:
        pass
    return ob

tgt = (cx, cy, zmin + Hh * 0.45)
softbox('KCR_Key', (cx - 2.0 * s, cy - 1.3 * s, zmin + 1.6 * s), 1.2 * s, 1.4 * s, tgt, 9.0)
softbox('KCR_Top', (cx, cy - 0.2 * s, zmin + 3.2 * s), 2.4 * s, 2.0 * s, (cx, cy, zmin), 2.0)
softbox('KCR_Fill', (cx + 2.4 * s, cy - 1.4 * s, zmin + 0.7 * s), 1.0 * s, 1.6 * s, tgt, 0.9)
softbox('KCR_Rim', (cx + 1.2 * s, cy + 1.4 * s, zmin + 1.4 * s), 0.8 * s, 1.4 * s, tgt, 2.5)

# world: soft white ambience
world = scene.world or bpy.data.worlds.new('World')
scene.world = world
try:
    world.use_nodes = True
except Exception:
    pass
bgn = world.node_tree.nodes.get('Background')
if bgn is None:
    bgn = world.node_tree.nodes.new('ShaderNodeBackground')
    wo = [n for n in world.node_tree.nodes if n.type == 'OUTPUT_WORLD'] or [world.node_tree.nodes.new('ShaderNodeOutputWorld')]
    world.node_tree.links.new(bgn.outputs[0], wo[0].inputs[0])
bgn.inputs['Color'].default_value = (1, 1, 1, 1)
bgn.inputs['Strength'].default_value = 0.3

# ---------------------------------------------------------------- camera
cam_data = bpy.data.cameras.new('KCR_Cam')
cam_data.lens = 85
cam_data.sensor_width = 36
cam = bpy.data.objects.new('KCR_Cam', cam_data)
scene.collection.objects.link(cam)
fill = 0.64                                    # lamp width / frame width
half_fov = math.atan(18 / 85)
dist = (W / fill / 2) / math.tan(half_fov)
el = math.radians(12)
look = Vector((cx, cy, zmin + Hh * 0.50))
cam.location = look + Vector((0, -math.cos(el), math.sin(el))) * dist
cam.rotation_euler = (look - cam.location).to_track_quat('-Z', 'Y').to_euler()
cam_data.clip_start = s * 0.01
cam_data.clip_end = s * 40
scene.camera = cam

# ---------------------------------------------------------------- render settings
scene.render.engine = 'CYCLES'
try:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'METAL'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    scene.cycles.device = 'GPU'
except Exception as e:
    print('GPU setup failed', e)
scene.cycles.samples = SAMPLES
scene.cycles.use_adaptive_sampling = True
scene.cycles.use_denoising = True
try:
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
except Exception:
    pass
scene.cycles.max_bounces = 6
scene.render.resolution_x = RES
scene.render.resolution_y = RES
scene.render.resolution_percentage = 100
scene.render.film_transparent = False
scene.view_settings.view_transform = 'Standard'
try:
    scene.view_settings.look = 'None'
except Exception:
    pass
scene.view_settings.exposure = 0.0
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
os.makedirs(OUT_DIR, exist_ok=True)
scene.render.filepath = os.path.join(OUT_DIR, 'KimCuong_render_%s.png' % CW)

# viewport: look through the camera in rendered mode
for area in bpy.context.screen.areas:
    if area.type == 'VIEW_3D':
        sp = area.spaces.active
        sp.region_3d.view_perspective = 'CAMERA'
        sp.shading.type = 'MATERIAL'

if DO_RENDER:
    bpy.ops.render.render(write_still=True)
    print('saved', scene.render.filepath)
