# Kim Cuong - extra shots (run after KimCuong_render_setup has built the scene)
import bpy, math, os
from mathutils import Vector
sc = bpy.context.scene
cam = bpy.data.objects['KCR_Cam']
lamp = [bpy.data.objects[n] for n in ('KC_Than', 'KC_De_duoi', 'KC_De_tren')]
pts = [o.matrix_world @ Vector(c) for o in lamp for c in o.bound_box]
xmin = min(p.x for p in pts); xmax = max(p.x for p in pts)
ymin = min(p.y for p in pts); ymax = max(p.y for p in pts)
zmin = min(p.z for p in pts); zmax = max(p.z for p in pts)
cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
W = max(xmax - xmin, ymax - ymin); Hh = zmax - zmin

# sharper output
RES = 2160
sc.render.resolution_x = RES
sc.render.resolution_y = RES
sc.cycles.samples = 256
sc.cycles.adaptive_threshold = 0.005
sc.cycles.filter_width = 1.0
try:
    sc.cycles.denoising_prefilter = 'ACCURATE'
except Exception:
    pass

def shoot(el_deg, fill, look_frac, fname):
    el = math.radians(el_deg)
    span = max(W, Hh * math.cos(el) + W * math.sin(el))   # projected size in frame
    dist = (span / fill / 2) / math.tan(math.atan(18 / 85))
    look = Vector((cx, cy, zmin + Hh * look_frac))
    cam.location = look + Vector((0, -math.cos(el), math.sin(el))) * dist
    cam.rotation_euler = (look - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = os.path.join(os.path.expanduser('~/@guat/KimCuong/4_Anh_render'), fname)
    bpy.ops.render.render(write_still=True)

shoot(40, 0.66, 0.42, 'KimCuong_green_goc40_2k.png')
shoot(12, 0.64, 0.50, 'KimCuong_green_thang_2k.png')
