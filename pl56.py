import bpy, sys, os, math, json, random
import numpy as np
from mathutils import Vector, Euler, Matrix, Quaternion

argv = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = argv[0], argv[1], float(argv[2]), int(argv[3])
FRAME = int(argv[4]) if len(argv) > 4 else None
A = os.environ.get('ASSETS', '/home/user/reel54/assets')
OUT = os.environ.get('OUT', '/home/user/reel54/st')
LOW = bool(os.environ.get('LOWMEM'))
SHOTS = {'S01': (0, 175), 'S02': (175, 313), 'S03': (313, 535), 'S04': (535, 768), 'S05': (768, 885),
         'S06': (885, 1002), 'S07': (1002, 1200), 'S08': (1200, 1500)}
G0, G1 = SHOTS[SID]
NF = G1 - G0
os.makedirs(OUT, exist_ok=True)
random.seed(7)
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.render.engine = 'CYCLES'
S.cycles.device = 'CPU'
S.cycles.samples = SPP
S.cycles.use_adaptive_sampling = True
S.cycles.adaptive_threshold = 0.02
S.cycles.use_denoising = True
S.cycles.denoiser = 'OPENIMAGEDENOISE'
S.cycles.max_bounces = 12
S.cycles.diffuse_bounces = 2
S.cycles.glossy_bounces = 4
S.cycles.transmission_bounces = 8
S.cycles.transparent_max_bounces = 32
S.cycles.volume_bounces = 1
S.cycles.caustics_reflective = False
S.cycles.caustics_refractive = False
S.cycles.blur_glossy = 1.0
S.render.resolution_x = int(1080 * RES)
S.render.resolution_y = int(1920 * RES)
S.render.resolution_percentage = 100
S.render.image_settings.file_format = 'JPEG'
S.render.image_settings.quality = 93
S.view_settings.view_transform = 'AgX'
try: S.view_settings.look = 'AgX - Medium High Contrast'
except Exception: pass
S.render.use_persistent_data = True
S.view_settings.exposure = float(os.environ.get('EXPO', '0'))
S.cycles.use_auto_tile = False
S.render.fps = 25


def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def ease(t): t = clamp(t); return t * t * (3 - 2 * t)
def eio(t): t = clamp(t); return 0.5 - 0.5 * math.cos(math.pi * t)
def eo(t): t = clamp(t); return 1 - (1 - t) ** 3
def lerp(a, b, t): return a + (b - a) * t
def V(*a): return Vector(a)
def link(ob):
    S.collection.objects.link(ob); return ob
def img(path, nc=False):
    im = bpy.data.images.load(path, check_existing=True)
    if nc: im.colorspace_settings.name = 'Non-Color'
    return im


class NT:
    def __init__(self, mat):
        self.m = mat; mat.use_nodes = True; self.t = mat.node_tree; self.n = self.t.nodes; self.l = self.t.links
    def new(self, typ, **kw):
        nd = self.n.new(typ)
        for k, v in kw.items():
            if k.startswith('i_'):
                key = k[2:].replace('__', ' ')
                if key.isdigit(): key = int(key)
                nd.inputs[key].default_value = v
            else: setattr(nd, k, v)
        return nd
    def ln(self, a, b, ao=0, bi=0):
        self.l.new(a.outputs[ao] if not isinstance(ao, str) else a.outputs[ao], b.inputs[bi] if not isinstance(bi, str) else b.inputs[bi])


def mat_new(name):
    m = bpy.data.materials.new(name); nt = NT(m)
    for nd in list(nt.n): nt.n.remove(nd)
    return m, nt


def emission_mat(name, col, strength):
    m, nt = mat_new(name)
    e = nt.new('ShaderNodeEmission', i_Color=(*col, 1), i_Strength=strength)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(e, o)
    return m


def principled_mat(name, col, rough=0.5, metal=0.0, emit=None, es=0.0, alpha=1.0):
    m, nt = mat_new(name)
    p = nt.new('ShaderNodeBsdfPrincipled')
    p.inputs['Base Color'].default_value = (*col, 1)
    p.inputs['Roughness'].default_value = rough
    p.inputs['Metallic'].default_value = metal
    if emit:
        p.inputs['Emission Color'].default_value = (*emit, 1); p.inputs['Emission Strength'].default_value = es
    p.inputs['Alpha'].default_value = alpha
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def add_haze(m, col, k, strength=1.0, name='haze'):
    """aerial perspective: mix final shader with emission based on camera distance"""
    nt = NT(m)
    out = [n for n in nt.n if n.type == 'OUTPUT_MATERIAL'][0]
    if not out.inputs['Surface'].links: return
    src = out.inputs['Surface'].links[0].from_socket
    cd = nt.new('ShaderNodeCameraData')
    mul = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=-k)
    nt.l.new(cd.outputs['View Distance'], mul.inputs[0])
    ex = nt.new('ShaderNodeMath', operation='EXPONENT'); nt.ln(mul, ex)
    inv = nt.new('ShaderNodeMath', operation='SUBTRACT', i_0=1.0); nt.l.new(ex.outputs[0], inv.inputs[1])
    fac = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=1.0, label=name, name=name)
    nt.ln(inv, fac)
    em = nt.new('ShaderNodeEmission', i_Color=(*col, 1), i_Strength=strength)
    em.name = name + '_em'
    mx = nt.new('ShaderNodeMixShader')
    nt.l.new(fac.outputs[0], mx.inputs[0]); nt.l.new(src, mx.inputs[1]); nt.l.new(em.outputs[0], mx.inputs[2])
    nt.l.new(mx.outputs[0], out.inputs['Surface'])


def world_hdri(name, strength=1.0, rot=0.0, tint=None, stars=0.0, cam=None):
    w = bpy.data.worlds.new('W'); S.world = w; w.use_nodes = True
    nt = NT(w)
    for nd in list(nt.n): nt.n.remove(nd)
    tc = nt.new('ShaderNodeTexCoord'); mp = nt.new('ShaderNodeMapping')
    mp.inputs['Rotation'].default_value = (0, 0, rot)
    nt.l.new(tc.outputs['Generated'], mp.inputs['Vector'])
    et = nt.new('ShaderNodeTexEnvironment'); et.image = img(f'{A}/hdri/{name}.hdr')
    nt.ln(mp, et)
    bg = nt.new('ShaderNodeBackground', i_Strength=strength)
    src = et.outputs[0]
    if tint:
        mc = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0)
        mc.inputs[7].default_value = (*tint, 1)
        nt.l.new(src, mc.inputs[6]); src = mc.outputs[2]
    nt.l.new(src, bg.inputs[0])
    o = nt.new('ShaderNodeOutputWorld')
    if stars > 0:
        vo = nt.new('ShaderNodeTexVoronoi', i_Scale=420.0); vo.feature = 'F1'
        nt.l.new(tc.outputs['Generated'], vo.inputs['Vector'])
        mr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.07, i_3=1.0, i_4=0.0); nt.l.new(vo.outputs['Distance'], mr.inputs[0])
        pw = nt.new('ShaderNodeMath', operation='POWER', i_1=12.0); nt.ln(mr, pw)
        rn = nt.new('ShaderNodeMath', operation='GREATER_THAN', i_1=0.78); nt.l.new(vo.outputs['Color'], rn.inputs[0])
        st = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(pw, st); nt.l.new(rn.outputs[0], st.inputs[1])
        # only upper sky
        sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Generated'], sep.inputs[0])
        up = nt.new('ShaderNodeMapRange', i_1=0.02, i_2=0.35); nt.l.new(sep.outputs[2], up.inputs[0])
        st2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(st, st2); nt.l.new(up.outputs[0], st2.inputs[1])
        sv = nt.new('ShaderNodeValue', name='stars'); sv.outputs[0].default_value = stars
        st3 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(st2, st3); nt.l.new(sv.outputs[0], st3.inputs[1])
        be = nt.new('ShaderNodeBackground', i_Color=(1, 0.97, 0.9, 1)); nt.l.new(st3.outputs[0], be.inputs[1])
        ad = nt.new('ShaderNodeAddShader'); nt.ln(bg, ad, 0, 0); nt.ln(be, ad, 0, 1); nt.ln(ad, o)
    else:
        nt.ln(bg, o)
    if cam is not None:
        src = o.inputs['Surface'].links[0].from_socket
        lp = nt.new('ShaderNodeLightPath'); cb = nt.new('ShaderNodeBackground', i_Strength=1.0); cb.inputs[0].default_value = (*cam, 1)
        mx = nt.new('ShaderNodeMixShader'); nt.l.new(lp.outputs['Is Camera Ray'], mx.inputs[0]); nt.l.new(src, mx.inputs[1]); nt.ln(cb, mx, 0, 2)
        nt.l.new(mx.outputs[0], o.inputs['Surface'])
    return w


def world_color(col, strength=1.0):
    w = bpy.data.worlds.new('W'); S.world = w; w.use_nodes = True
    bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (*col, 1); bg.inputs[1].default_value = strength
    return w


def sun(elev, az, strength=4.0, col=(1, 1, 1), angle=1.0):
    l = bpy.data.lights.new('Sun', 'SUN'); l.energy = strength; l.color = col; l.angle = math.radians(angle)
    o = link(bpy.data.objects.new('Sun', l))
    o.rotation_euler = (math.pi / 2 - math.radians(elev), 0, math.pi - math.radians(az))
    return o


def camera(lens=35, clip=(0.01, 5000)):
    c = link(bpy.data.objects.new('Cam', bpy.data.cameras.new('Cam')))
    c.data.lens = lens; c.data.clip_start, c.data.clip_end = clip
    c.data.sensor_width = 36; c.data.sensor_fit = 'AUTO'
    S.camera = c
    return c


def look(c, loc, tgt, roll=0.0):
    c.location = Vector(loc)
    d = Vector(tgt) - Vector(loc)
    q = d.to_track_quat('-Z', 'Y')
    if roll: q = q @ Quaternion((0, 0, 1), math.radians(roll))
    c.rotation_euler = q.to_euler()


def shake(f, amp, seed=1, freq=0.9):
    r = random.Random(seed * 1000 + int(f))
    return Vector((math.sin(f * freq * 1.7 + seed) + 0.6 * math.sin(f * freq * 3.1 + 2 * seed),
                   math.sin(f * freq * 2.3 + 3 * seed) + 0.5 * math.sin(f * freq * 4.7 + seed),
                   math.sin(f * freq * 1.9 + 5 * seed) * 0.6)) * amp



# ---------------- reel54 library: models, rig posing, materials, environments ----------------
import bmesh
from bpy_extras.object_utils import world_to_camera_view

MODELS = A + ('/models_low' if LOW else '/models')


def proj(p):
    bpy.context.view_layer.update()
    co = world_to_camera_view(S, S.camera, Vector(p))
    return [round(co.x * 1080, 1), round((1 - co.y) * 1920, 1), round(co.z, 3)]


UPD = None
TRACK = {}


def trk(key, f, p):
    TRACK.setdefault(key, {})[f] = proj(p)


def imp(name, coll=None):
    """import gltf model; returns dict(root, arm, meshes, objs)"""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f'{MODELS}/{name}/scene.gltf')
    new = [o for o in bpy.data.objects if o not in before]
    arm = next((o for o in new if o.type == 'ARMATURE'), None)
    meshes = []
    for o in new:
        if o.type == 'MESH':
            if o.name.startswith('Icosphere'): o.hide_render = True; o.hide_viewport = True
            else: meshes.append(o)
    roots = [o for o in new if o.parent is None]
    root = bpy.data.objects.new(name + '_root', None); link(root)
    for o in roots: o.parent = root
    for o in new:
        if o.animation_data and o.type != 'ARMATURE': o.animation_data_clear()
    if arm and arm.animation_data: arm.animation_data.action = None
    return dict(root=root, arm=arm, meshes=meshes, objs=new)


def acts_of(arm_name_hint=None):
    return list(bpy.data.actions)


def find_action(sub, used=None):
    for a in bpy.data.actions:
        if sub in a.name and (used is None or a.name not in used): return a
    return None


def nla(arm, action, start=0.0, repeat=1.0, scale=1.0, f0=None, f1=None, track='T', blend='REPLACE', influence=None):
    ad = arm.animation_data or arm.animation_data_create()
    ad.action = None
    tr = ad.nla_tracks.new(); tr.name = track
    st = tr.strips.new(action.name + track, int(start), action)
    if f0 is not None: st.action_frame_start = f0
    if f1 is not None: st.action_frame_end = f1
    st.scale = scale; st.repeat = repeat
    st.blend_type = blend; st.extrapolation = 'HOLD'
    if influence is not None:
        st.use_animated_influence = True
    return st


def pb_world(arm, bname, tail=False):
    pb = arm.pose.bones[bname]
    return arm.matrix_world @ (pb.tail if tail else pb.head)


def bname(arm, sub):
    for b in arm.pose.bones:
        if sub in b.name: return b.name
    raise KeyError(sub)


def bend(arm, sub, deg, want, axis=(1, 0, 0), scale=None):
    """rotate bone (name contains sub) about armature-space axis by deg; sign chosen so tail moves along `want`"""
    nm = bname(arm, sub); pb = arm.pose.bones[nm]
    pb.rotation_mode = 'QUATERNION'
    ml = arm.data.bones[nm].matrix_local.to_3x3()
    ax = (ml.inverted() @ Vector(axis)).normalized()
    base = pb.rotation_quaternion.copy()
    bpy.context.view_layer.update()
    t0 = arm.matrix_world @ pb.tail
    best = None
    for sgn in (1, -1):
        pb.rotation_quaternion = Quaternion(ax, math.radians(deg * sgn)) @ base
        bpy.context.view_layer.update()
        d = (arm.matrix_world @ pb.tail - t0).dot(Vector(want))
        if best is None or d > best[0]: best = (d, sgn)
    pb.rotation_quaternion = Quaternion(ax, math.radians(deg * best[1])) @ base
    if scale is not None: pb.scale = (scale, scale, scale)
    bpy.context.view_layer.update()
    return pb


def remove_tusks(o):
    """delete tusk vertices of the bull skin mesh (rest coords: forward, z~1.0, head-weighted)"""
    names = {g.index: g.name for g in o.vertex_groups}
    me = o.data; bm = bmesh.new(); bm.from_mesh(me)
    dl = bm.verts.layers.deform.active
    kill = []
    for v in bm.verts:
        w = v[dl]
        if not w: continue
        g = max(w.items(), key=lambda x: x[1])[0]
        c = o.matrix_world @ v.co
        if names[g] == 'DEF-head_56' and TUSK(c): kill.append(v)
    bmesh.ops.delete(bm, geom=kill, context='VERTS')
    bm.to_mesh(me); bm.free()
    return len(kill)


def TUSK(c):
    # world rest coords (bull imported at origin)
    return c.z < 1.07 and c.y < -1.45 and abs(c.x) > 0.1


def bend_fixed(arm, sub, deg, axis=(1, 0, 0), scale=None):
    nm = bname(arm, sub); pb = arm.pose.bones[nm]
    pb.rotation_mode = 'QUATERNION'
    ml = arm.data.bones[nm].matrix_local.to_3x3()
    ax = (ml.inverted() @ Vector(axis)).normalized()
    pb.rotation_quaternion = Quaternion(ax, math.radians(deg)) @ pb.rotation_quaternion
    if scale is not None: pb.scale = scale if isinstance(scale, tuple) else (scale, scale, scale)
    return pb


def fetus_pose(arm, k=1.0, curl=1.0, trunk_amt=1.0, earsc=0.72):
    """fetal curl. elephant faces -Y. positive rotation about +X tips -Y-pointing bones downward"""
    for s in ('spine_01', 'spine_02', 'spine_03', 'spine_04'): bend(arm, s, 10 * k, (0, -0.3, -1))
    bend(arm, 'neck_01', 20 * k, (0, 0.3, -1)); bend(arm, 'neck_02', 20 * k, (0, 0.5, -1))
    bend(arm, 'head_56', 28 * k, (0, 0.6, -1), scale=1.0 + 0.3 * k)
    # trunk: find sign that curls the first trunk bone toward the chest, then apply same sign along chain (spiral)
    p1 = bend(arm, 'trunk_01_', 4 * k, (0, 1, 0))
    q = p1.rotation_quaternion.copy(); p1.rotation_quaternion = Quaternion()
    bpy.context.view_layer.update()
    sgn = 1 if q.to_axis_angle()[1] * (arm.data.bones[p1.name].matrix_local.to_3x3() @ q.to_axis_angle()[0]).x > 0 else -1
    for i in range(1, 17):
        bend_fixed(arm, f'trunk_{i:02d}_', sgn * (3 + 1.9 * i) * k * curl * trunk_amt)
    for sd in ('L', 'R'):
        bend(arm, f'humerus.{sd}', 50 * k, (0, -1, 0)); bend(arm, f'manus.{sd}', 100 * k, (0, 1, 0))
        bend(arm, f'femur.{sd}', 75 * k, (0, -1, 0)); bend(arm, f'tibia.{sd}', 110 * k, (0, 1, 0)); bend(arm, f'pes.{sd}', 40 * k, (0, -1, 0))
        nm = bname(arm, f'ear_root.{sd}'); arm.pose.bones[nm].scale = (earsc, earsc, earsc)
        bend(arm, f'ear_root.{sd}', 30 * k, (0, 1, 0), axis=(0, 0, 1))
    for i in range(1, 9): bend(arm, f'tail_0{i}', 12 * k, (0, -0.4, -1))
    bpy.context.view_layer.update()


def walk_speed(arm, action, foot='pad_fore.L'):
    """in-place walk -> forward speed (units/frame) measured from planted foot"""
    nm = bname(arm, foot); ad = arm.animation_data or arm.animation_data_create()
    ad.action = action
    r0, r1 = int(action.frame_range[0]), int(action.frame_range[1])
    P = []
    for f in range(r0, r1 + 1):
        S.frame_set(f); P.append(arm.matrix_world @ arm.pose.bones[nm].head)
    zs = [p.z for p in P]; zmin = min(zs)
    v = [P[i + 1].y - P[i].y for i in range(len(P) - 1) if P[i].z < zmin + 0.012 and P[i + 1].z < zmin + 0.012]
    ad.action = None
    v.sort()
    return abs(v[len(v) // 2]) if v else 0.02


# ---------------- geometry helpers ----------------
def tube_mesh(name, pts, rad, sides=10, cap=False):
    """pts: list of Vector, rad: float or list. UV: u = arclength/total, v = around"""
    n = len(pts)
    rads = rad if isinstance(rad, (list, tuple)) else [rad] * n
    L = [0.0]
    for i in range(1, n): L.append(L[-1] + (pts[i] - pts[i - 1]).length)
    T = max(L[-1], 1e-6)
    verts, faces, uvs = [], [], []
    prev_n = None
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
        if prev_n is None:
            a = Vector((0, 0, 1)) if abs(t.z) < 0.9 else Vector((1, 0, 0))
            nn = t.cross(a).normalized()
        else:
            nn = (prev_n - t * prev_n.dot(t)).normalized()
        prev_n = nn; bn = t.cross(nn)
        for j in range(sides):
            an = 2 * math.pi * j / sides
            verts.append(p + (nn * math.cos(an) + bn * math.sin(an)) * rads[i])
    for i in range(n - 1):
        for j in range(sides):
            a = i * sides + j; b = i * sides + (j + 1) % sides
            faces.append((a, b, b + sides, a + sides))
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in verts], [], faces); me.update()
    uv = me.uv_layers.new(name='UVMap')
    for poly in me.polygons:
        for li, vi in zip(poly.loop_indices, poly.vertices):
            i, j = divmod(vi, sides)
            uv.data[li].uv = (L[i] / T, j / sides)
    for poly in me.polygons: poly.use_smooth = True
    return link(bpy.data.objects.new(name, me))


def catmull(ctrl, n):
    P = [Vector(c) for c in ctrl]
    P = [P[0]] + P + [P[-1]]
    out = []
    segs = len(P) - 3
    for s in range(segs):
        p0, p1, p2, p3 = P[s], P[s + 1], P[s + 2], P[s + 3]
        for i in range(n):
            t = i / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return out


def uv_sphere(name, r=1.0, seg=64, ring=32, loc=(0, 0, 0)):
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=ring, radius=r)
    bm.to_mesh(me); bm.free()
    for p in me.polygons: p.use_smooth = True
    o = link(bpy.data.objects.new(name, me)); o.location = loc
    return o


def ico(name, r=1.0, sub=3, loc=(0, 0, 0)):
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r)
    bm.to_mesh(me); bm.free()
    for p in me.polygons: p.use_smooth = True
    o = link(bpy.data.objects.new(name, me)); o.location = loc
    return o


def plane(name, sx, sy, loc=(0, 0, 0), sub=0):
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=max(1, sub), y_segments=max(1, sub), size=0.5)
    bm.to_mesh(me); bm.free()
    me.transform(Matrix.Diagonal((sx, sy, 1, 1)))
    o = link(bpy.data.objects.new(name, me)); o.location = loc
    return o


def set_mat(o, m):
    o.data.materials.clear(); o.data.materials.append(m)


def subsurf(o, lv=2, render=None):
    md = o.modifiers.new('ss', 'SUBSURF'); md.levels = lv; md.render_levels = render if render is not None else lv
    return md

# ---------------- environments & materials ----------------
MOM_SC = 1.45      # bull 1.88 -> ~2.7 m
HDRI_U = {'plains_sunset': 0.603, 'qwantani_sunset_puresky': 0.600}


def sun_toward(phi, elev, strength=3.5, col=(1.0, 0.62, 0.36), angle=1.2):
    """phi = atan2 azimuth (deg) of direction TOWARD the sun"""
    return sun(elev, 90 - phi, strength, col, angle)


def hdri_rot_for(name, phi):
    """rotation (rad) for world_hdri so the HDRI sun sits at azimuth phi (deg)"""
    a0 = (0.5 - HDRI_U[name]) * 360   # blender: u = -atan2(y,x)/2pi + 0.5
    return math.radians(a0 - phi)


def tex_node(nt, path, nc=False, scale=None, coord=None):
    t = nt.new('ShaderNodeTexImage'); t.image = img(path, nc)
    if scale is not None:
        tc = nt.new('ShaderNodeTexCoord'); mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (scale, scale, scale)
        nt.l.new((coord or tc.outputs['UV']) if coord is not None else tc.outputs['UV'], mp.inputs['Vector']); nt.ln(mp, t)
    return t


def ground_mat(name='ground', scale=0.18, tint=(1.0, 0.86, 0.66)):
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeNewGeometry'); mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (scale, scale, scale)
    nt.l.new(tc.outputs['Position'], mp.inputs['Vector'])
    d = nt.new('ShaderNodeTexImage'); d.image = img(f'{A}/tex/dry_diff.jpg'); nt.ln(mp, d)
    n = nt.new('ShaderNodeTexImage'); n.image = img(f'{A}/tex/dry_nor_gl.jpg', True); nt.ln(mp, n)
    r = nt.new('ShaderNodeTexImage'); r.image = img(f'{A}/tex/dry_rough.jpg', True); nt.ln(mp, r)
    # large scale color variation
    ns = nt.new('ShaderNodeTexNoise', i_Scale=0.04, i_Detail=4.0); nt.l.new(tc.outputs['Position'], ns.inputs['Vector'])
    cr = nt.new('ShaderNodeValToRGB'); cr.color_ramp.elements[0].color = (0.62, 0.5, 0.36, 1); cr.color_ramp.elements[1].color = (1.1, 0.95, 0.72, 1)
    nt.ln(ns, cr)
    mx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(d.outputs[0], mx.inputs[6]); nt.l.new(cr.outputs[0], mx.inputs[7])
    mt = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(mx.outputs[2], mt.inputs[6]); mt.inputs[7].default_value = (*tint, 1)
    nm = nt.new('ShaderNodeNormalMap', i_Strength=0.8); nt.l.new(n.outputs[0], nm.inputs['Color'])
    p = nt.new('ShaderNodeBsdfPrincipled'); nt.l.new(mt.outputs[2], p.inputs['Base Color']); nt.l.new(nm.outputs[0], p.inputs['Normal'])
    p.inputs['Roughness'].default_value = 0.95; p.inputs['Specular IOR Level'].default_value = 0.15
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def grass_gn(bed, grass_obj, density=5.0, smin=0.7, smax=1.5, seed=0):
    ng = bpy.data.node_groups.new('grassGN', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = ng.nodes; L = ng.links
    gi = N.new('NodeGroupInput'); go = N.new('NodeGroupOutput')
    dp = N.new('GeometryNodeDistributePointsOnFaces'); dp.distribute_method = 'RANDOM'
    dp.inputs['Density'].default_value = density; dp.inputs['Seed'].default_value = seed
    oi = N.new('GeometryNodeObjectInfo'); oi.inputs[0].default_value = grass_obj; oi.transform_space = 'ORIGINAL'
    ip = N.new('GeometryNodeInstanceOnPoints')
    rr = N.new('FunctionNodeRandomValue'); rr.data_type = 'FLOAT_VECTOR'
    rr.inputs['Min'].default_value = (-0.12, -0.12, 0); rr.inputs['Max'].default_value = (0.12, 0.12, 6.283)
    rs = N.new('FunctionNodeRandomValue'); rs.data_type = 'FLOAT'; rs.inputs[2].default_value = smin; rs.inputs[3].default_value = smax
    rs.inputs['Seed'].default_value = 3
    js = N.new('GeometryNodeJoinGeometry')
    L.new(gi.outputs[0], dp.inputs['Mesh']); L.new(dp.outputs['Points'], ip.inputs['Points'])
    L.new(oi.outputs['Geometry'], ip.inputs['Instance'])
    L.new(rr.outputs[0], ip.inputs['Rotation']); L.new(rs.outputs[1], ip.inputs['Scale'])
    L.new(ip.outputs[0], js.inputs[0]); L.new(gi.outputs[0], js.inputs[0]); L.new(js.outputs[0], go.inputs[0])
    md = bed.modifiers.new('grass', 'NODES'); md.node_group = ng
    return md


def norm_model(objs, height, ground=True):
    """returns scale factor so the meshes' bbox height = height"""
    bpy.context.view_layer.update()
    P = []
    for o in objs:
        if o.type == 'MESH' and not o.hide_render:
            P += [o.matrix_world @ Vector(c) for c in o.bound_box]
    zmin = min(p.z for p in P); zmax = max(p.z for p in P)
    return height / max(zmax - zmin, 1e-6), zmin


def bake_template(M, height, name):
    """merge model meshes into one object at origin (bottom z=0, centered xy), scaled to height; hides originals"""
    bpy.context.view_layer.update()
    bm = bmesh.new()
    mats = []
    for o in M['meshes']:
        me = o.data.copy(); me.transform(o.matrix_world)
        off = len(mats)
        for mm in o.data.materials: mats.append(mm)
        for poly in me.polygons: poly.material_index += off
        bm.from_mesh(me); bpy.data.meshes.remove(me)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    for mm in mats: me.materials.append(mm)
    xs = [v.co.x for v in me.vertices]; ys = [v.co.y for v in me.vertices]; zs = [v.co.z for v in me.vertices]
    sc = height / max(max(zs) - min(zs), 1e-6)
    me.transform(Matrix.Diagonal((sc, sc, sc, 1)) @ Matrix.Translation((-(max(xs) + min(xs)) / 2, -(max(ys) + min(ys)) / 2, -min(zs))))
    o = link(bpy.data.objects.new(name, me)); o.hide_render = True; o.location = (0, 0, -500)
    for x in M['objs']: x.hide_render = True
    o.location = (0, 0, 0); o.hide_viewport = False
    return o


def savanna(phi_sun=150.0, elev=7.0, hdri='qwantani_sunset_puresky', hstr=0.7, sstr=3.2, bed=(0, 0, 60, 60), dens=4.0, trees=(), haze=0.0035, far=True, tint=(1.0, 0.78, 0.55)):
    world_hdri(hdri, hstr, hdri_rot_for(hdri, phi_sun), tint=tint)
    sn = sun_toward(phi_sun, elev, sstr)
    fl = sun_toward(phi_sun + 180, 25, sstr * 0.16, (1.0, 0.8, 0.62), 20); fl.data.cycles.cast_shadow = False if hasattr(fl.data, 'cycles') else None
    try: fl.data.use_shadow = False
    except Exception: pass
    g = plane('ground', 2400, 2400); gm = ground_mat(); set_mat(g, gm)
    add_haze(gm, (1.0, 0.68, 0.42), haze, 0.55)
    # grass clumps
    G = imp('drygrass')
    tl = bake_template(G, 0.42, 'grassT')
    for mm in tl.data.materials:
        if mm and mm.use_nodes:
            for nd in mm.node_tree.nodes:
                if nd.type == 'BSDF_PRINCIPLED':
                    nd.inputs['Subsurface Weight'].default_value = 0.0
    bx, by, sx, sy = bed
    gb = plane('grassbed', sx, sy, (bx, by, 0.0), sub=1)
    grass_gn(gb, tl, dens)
    gb.data.materials.append(gm)
    if far:
        fb = plane('farbed', 260, 260, (bx, by + 110, -0.01), sub=1)
        grass_gn(fb, tl, 0.35, 1.2, 2.6, seed=5)
        fb.data.materials.append(gm)
    T = []
    if trees:
        TR = imp('acacia')
        for o in TR['objs']: o.hide_render = True
        for i, (x, y, s, rz) in enumerate(trees):
            for o in TR['meshes']:
                c = o.copy(); link(c); c.parent = None
                c.matrix_world = Matrix.Translation((x, y, 0)) @ Matrix.Rotation(rz, 4, 'Z') @ Matrix.Diagonal((s, s, s, 1)) @ o.matrix_world
                c.hide_render = False; T.append(c)
                for mm in c.data.materials:
                    if mm and mm.use_nodes and not mm.get('hz'):
                        add_haze(mm, (1.0, 0.68, 0.42), haze, 0.55); mm['hz'] = 1
    return dict(sun=sn, ground=g, bed=gb, trees=T)


# ---------------- elephant skin: x-ray window ----------------
def xray_skin(mat, empty, rin=0.55, rout=0.62, glow=(1.0, 0.45, 0.15), name='xr'):
    """adds a soft spherical x-ray window (around `empty`) to an existing gltf skin material.
    value node `name` (0..1) controls the window radius scale."""
    nt = NT(mat)
    out = [n for n in nt.n if n.type == 'OUTPUT_MATERIAL'][0]
    src = out.inputs['Surface'].links[0].from_socket
    tc = nt.new('ShaderNodeTexCoord'); tc.object = empty
    ln = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.l.new(tc.outputs['Object'], ln.inputs[0])
    amt = nt.new('ShaderNodeValue', name=name); amt.outputs[0].default_value = 1.0
    r1 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=rin); nt.l.new(amt.outputs[0], r1.inputs[0])
    r2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=rout); nt.l.new(amt.outputs[0], r2.inputs[0])
    mr = nt.new('ShaderNodeMapRange', clamp=True, i_3=1.0, i_4=0.0)
    nt.l.new(ln.outputs['Value'], mr.inputs[0]); nt.l.new(r1.outputs[0], mr.inputs[1]); nt.l.new(r2.outputs[0], mr.inputs[2])
    mask = mr.outputs[0]
    # edge band = mask*(1-mask)*4
    inv = nt.new('ShaderNodeMath', operation='SUBTRACT', i_0=1.0); nt.l.new(mask, inv.inputs[1])
    band = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.l.new(mask, band.inputs[0]); nt.l.new(inv.outputs[0], band.inputs[1])
    band4 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=4.0); nt.ln(band, band4)
    # inside: transparent with fresnel glow; backfaces (far inner wall) dark red flesh
    tr = nt.new('ShaderNodeBsdfTransparent')
    fr = nt.new('ShaderNodeLayerWeight', i_Blend=0.35)
    eg = nt.new('ShaderNodeEmission', i_Color=(*glow, 1), i_Strength=0.5)
    fpw = nt.new('ShaderNodeMath', operation='POWER', i_1=3.0); nt.l.new(fr.outputs['Facing'], fpw.inputs[0])
    fm = nt.new('ShaderNodeMixShader'); nt.l.new(fpw.outputs[0], fm.inputs[0]); nt.ln(tr, fm, 0, 1); nt.ln(eg, fm, 0, 2)
    gp = nt.new('ShaderNodeLightPath')
    flesh = nt.new('ShaderNodeBsdfPrincipled'); flesh.inputs['Base Color'].default_value = (0.22, 0.03, 0.03, 1)
    flesh.inputs['Emission Color'].default_value = (0.7, 0.1, 0.05, 1); flesh.inputs['Emission Strength'].default_value = 0.08
    flesh.inputs['Roughness'].default_value = 0.4
    geo = nt.new('ShaderNodeNewGeometry')
    bm = nt.new('ShaderNodeMixShader'); nt.l.new(geo.outputs['Backfacing'], bm.inputs[0]); nt.ln(fm, bm, 0, 1); nt.ln(flesh, bm, 0, 2)
    # combine with skin
    mx = nt.new('ShaderNodeMixShader'); nt.l.new(mask, mx.inputs[0]); nt.l.new(src, mx.inputs[1]); nt.ln(bm, mx, 0, 2)
    # glowing rim ring
    er = nt.new('ShaderNodeEmission', i_Color=(1.0, 0.32, 0.06, 1), i_Strength=1.6)
    ad = nt.new('ShaderNodeMixShader'); nt.l.new(band4.outputs[0], ad.inputs[0]); nt.ln(mx, ad, 0, 1); nt.ln(er, ad, 0, 2)
    # gate everything by amt>0.001 to keep skin clean when off
    nt.l.new(ad.outputs[0], out.inputs['Surface'])
    mat.blend_method = 'HASHED' if hasattr(mat, 'blend_method') else None
    return amt


def skin_tweak(mat, rough_add=0.1, dust=0.15):
    nt = NT(mat)
    for nd in nt.n:
        if nd.type == 'BSDF_PRINCIPLED':
            nd.inputs['Specular IOR Level'].default_value = 0.35
            nd.inputs['Sheen Weight'].default_value = dust
            nd.inputs['Sheen Tint'].default_value = (0.9, 0.75, 0.6, 1)


# ---------------- fetus / womb ----------------
def fetus_mat(src_mat=None, name='fetus', base=(0.86, 0.44, 0.40), sss=0.06, xr_empty=None):
    m, nt = mat_new(name)
    p = nt.new('ShaderNodeBsdfPrincipled')
    tc = nt.new('ShaderNodeTexCoord')
    # wrinkle detail from source texture
    det = None
    if src_mat is not None:
        for nd in src_mat.node_tree.nodes:
            if nd.type == 'TEX_IMAGE' and nd.image and 'baseColor' in nd.image.name: det = nd.image
            if nd.type == 'TEX_IMAGE' and nd.image and 'normal' in nd.image.name.lower(): nimg = nd.image
    col = nt.new('ShaderNodeRGB'); col.outputs[0].default_value = (*base, 1)
    csrc = col.outputs[0]
    if det is not None:
        ti = nt.new('ShaderNodeTexImage'); ti.image = det; nt.l.new(tc.outputs['UV'], ti.inputs[0])
        bw = nt.new('ShaderNodeRGBToBW'); nt.ln(ti, bw)
        mr = nt.new('ShaderNodeMapRange', i_1=0.1, i_2=0.6, i_3=0.75, i_4=1.15); nt.ln(bw, mr)
        mul = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0)
        nt.l.new(col.outputs[0], mul.inputs[6]); cm = nt.new('ShaderNodeCombineColor'); nt.l.new(mr.outputs[0], cm.inputs[0]); nt.l.new(mr.outputs[0], cm.inputs[1]); nt.l.new(mr.outputs[0], cm.inputs[2])
        nt.l.new(cm.outputs[0], mul.inputs[7]); csrc = mul.outputs[2]
        bump = nt.new('ShaderNodeBump', i_Strength=0.35, i_Distance=0.02); nt.l.new(bw.outputs[0], bump.inputs['Height']); nt.l.new(bump.outputs[0], p.inputs['Normal'])
    # veins
    vn = nt.new('ShaderNodeTexNoise', i_Scale=7.0, i_Detail=6.0, i_Roughness=0.6); nt.l.new(tc.outputs['Object'], vn.inputs['Vector'])
    vr = nt.new('ShaderNodeMapRange', i_1=0.47, i_2=0.5, i_3=0.0, i_4=1.0); nt.ln(vn, vr)
    vr2 = nt.new('ShaderNodeMapRange', i_1=0.5, i_2=0.53, i_3=1.0, i_4=0.0); nt.ln(vn, vr2)
    vm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(vr, vm); nt.l.new(vr2.outputs[0], vm.inputs[1])
    vmx = nt.new('ShaderNodeMix', data_type='RGBA', i_0=0.0); nt.l.new(vm.outputs[0], vmx.inputs[0])
    nt.l.new(csrc, vmx.inputs[6]); vmx.inputs[7].default_value = (0.55, 0.1, 0.12, 1)
    vm2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.6); nt.ln(vm, vm2); nt.l.new(vm2.outputs[0], vmx.inputs[0])
    nt.l.new(vmx.outputs[2], p.inputs['Base Color'])
    p.inputs['Subsurface Weight'].default_value = 1.0
    p.inputs['Subsurface Radius'].default_value = (1.0, 0.35, 0.22)
    p.inputs['Subsurface Scale'].default_value = sss
    p.inputs['Roughness'].default_value = 0.38
    p.inputs['Coat Weight'].default_value = 0.35; p.inputs['Coat Roughness'].default_value = 0.15
    o = nt.new('ShaderNodeOutputMaterial')
    if xr_empty is None:
        nt.ln(p, o); return m
    # head x-ray window for brain reveal
    tcx = nt.new('ShaderNodeTexCoord'); tcx.object = xr_empty
    ln = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.l.new(tcx.outputs['Object'], ln.inputs[0])
    amt = nt.new('ShaderNodeValue', name='hx'); amt.outputs[0].default_value = 0.0
    r1 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.85); nt.l.new(amt.outputs[0], r1.inputs[0])
    r2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=1.0); nt.l.new(amt.outputs[0], r2.inputs[0])
    mr = nt.new('ShaderNodeMapRange', clamp=True, i_3=1.0, i_4=0.0)
    nt.l.new(ln.outputs['Value'], mr.inputs[0]); nt.l.new(r1.outputs[0], mr.inputs[1]); nt.l.new(r2.outputs[0], mr.inputs[2])
    fr = nt.new('ShaderNodeLayerWeight', i_Blend=0.25)
    tr = nt.new('ShaderNodeBsdfTransparent'); eg = nt.new('ShaderNodeEmission', i_Color=(1.0, 0.55, 0.3, 1), i_Strength=1.5)
    fm = nt.new('ShaderNodeMixShader'); nt.l.new(fr.outputs['Facing'], fm.inputs[0]); nt.ln(tr, fm, 0, 1); nt.ln(eg, fm, 0, 2)
    mx = nt.new('ShaderNodeMixShader'); nt.l.new(mr.outputs[0], mx.inputs[0]); nt.ln(p, mx, 0, 1); nt.ln(fm, mx, 0, 2)
    nt.ln(mx, o)
    return m


def sac_mat(name='sac', col=(0.95, 0.35, 0.25), opac=0.35, glow=0.6, veins=True):
    """translucent amniotic sac / womb membrane: transparent at facing, fleshy at grazing angles"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    p = nt.new('ShaderNodeBsdfPrincipled')
    p.inputs['Base Color'].default_value = (*col, 1)
    p.inputs['Subsurface Weight'].default_value = 0.6; p.inputs['Subsurface Radius'].default_value = (1, 0.3, 0.2); p.inputs['Subsurface Scale'].default_value = 0.1
    p.inputs['Roughness'].default_value = 0.25; p.inputs['Coat Weight'].default_value = 0.6; p.inputs['Coat Roughness'].default_value = 0.08
    p.inputs['Emission Color'].default_value = (1.0, 0.4, 0.2, 1); p.inputs['Emission Strength'].default_value = glow * 0.15
    if veins:
        vn = nt.new('ShaderNodeTexNoise', i_Scale=4.0, i_Detail=8.0, i_Roughness=0.62); nt.l.new(tc.outputs['Object'], vn.inputs['Vector'])
        a = nt.new('ShaderNodeMath', operation='SUBTRACT', i_1=0.5); nt.ln(vn, a)
        ab = nt.new('ShaderNodeMath', operation='ABSOLUTE'); nt.ln(a, ab)
        mr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.03, i_3=1.0, i_4=0.0); nt.ln(ab, mr)
        mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(mr.outputs[0], mx.inputs[0]); mx.inputs[6].default_value = (*col, 1); mx.inputs[7].default_value = (0.5, 0.03, 0.05, 1)
        nt.l.new(mx.outputs[2], p.inputs['Base Color'])
        bp = nt.new('ShaderNodeBump', i_Strength=0.25); nt.l.new(mr.outputs[0], bp.inputs['Height']); nt.l.new(bp.outputs[0], p.inputs['Normal'])
        ve = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=1.0); nt.l.new(mr.outputs[0], ve.inputs[0])
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.45)
    pw = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=1.0, i_3=opac, i_4=1.0); nt.l.new(lw.outputs['Facing'], pw.inputs[0])
    tr = nt.new('ShaderNodeBsdfTransparent')
    mx2 = nt.new('ShaderNodeMixShader'); nt.l.new(pw.outputs[0], mx2.inputs[0]); nt.ln(tr, mx2, 0, 1); nt.ln(p, mx2, 0, 2)
    # thin glossy wet film on top
    gl = nt.new('ShaderNodeBsdfGlossy', i_Roughness=0.06)
    fr = nt.new('ShaderNodeFresnel', i_IOR=1.35)
    mx3 = nt.new('ShaderNodeMixShader'); nt.l.new(fr.outputs[0], mx3.inputs[0]); nt.ln(mx2, mx3, 0, 1); nt.ln(gl, mx3, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx3, o)
    return m


def flesh_wall_mat(name='wall', col=(0.62, 0.12, 0.1), scale=1.5, emit=0.12):
    """inner uterine wall: wet, veiny, SSS"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    p = nt.new('ShaderNodeBsdfPrincipled')
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=scale * 3, i_Randomness=1.0); vo.feature = 'DISTANCE_TO_EDGE'
    vo.inputs['Detail'].default_value = 2.0 if 'Detail' in vo.inputs else 0; nt.l.new(tc.outputs['Object'], vo.inputs['Vector'])
    ns = nt.new('ShaderNodeTexNoise', i_Scale=scale, i_Detail=8.0, i_Roughness=0.6); nt.l.new(tc.outputs['Object'], ns.inputs['Vector'])
    a = nt.new('ShaderNodeMath', operation='SUBTRACT', i_1=0.5); nt.ln(ns, a)
    ab = nt.new('ShaderNodeMath', operation='ABSOLUTE'); nt.ln(a, ab)
    vein = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.012, i_3=1.0, i_4=0.0); nt.ln(ab, vein)
    cell = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.08, i_3=0.0, i_4=1.0); nt.l.new(vo.outputs['Distance'], cell.inputs[0])
    ns2 = nt.new('ShaderNodeTexNoise', i_Scale=scale * 0.35, i_Detail=4.0); nt.l.new(tc.outputs['Object'], ns2.inputs['Vector'])
    mot = nt.new('ShaderNodeMapRange', i_1=0.35, i_2=0.65, i_3=0.0, i_4=1.0); nt.ln(ns2, mot)
    c1 = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(mot.outputs[0], c1.inputs[0]); c1.inputs[6].default_value = (col[0] * 0.55, col[1] * 0.45, col[2] * 0.5, 1); c1.inputs[7].default_value = (*col, 1)
    c2 = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(vein.outputs[0], c2.inputs[0]); nt.l.new(c1.outputs[2], c2.inputs[6]); c2.inputs[7].default_value = (0.3, 0.02, 0.06, 1)
    nt.l.new(c2.outputs[2], p.inputs['Base Color'])
    cw = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.25); nt.ln(cell, cw)
    hb = nt.new('ShaderNodeMath', operation='ADD'); nt.l.new(cw.outputs[0], hb.inputs[0]); nt.l.new(vein.outputs[0], hb.inputs[1])
    bp = nt.new('ShaderNodeBump', i_Strength=0.5, i_Distance=0.05); nt.l.new(hb.outputs[0], bp.inputs['Height']); nt.l.new(bp.outputs[0], p.inputs['Normal'])
    p.inputs['Subsurface Weight'].default_value = 0.8; p.inputs['Subsurface Radius'].default_value = (1, 0.25, 0.15); p.inputs['Subsurface Scale'].default_value = 0.15
    p.inputs['Roughness'].default_value = 0.3; p.inputs['Coat Weight'].default_value = 0.8; p.inputs['Coat Roughness'].default_value = 0.1
    p.inputs['Emission Color'].default_value = (1.0, 0.3, 0.15, 1); p.inputs['Emission Strength'].default_value = emit
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def flow_mat(name, col, strength=4.0, speed_val='flow'):
    """emissive tube with travelling pulses along UV.x; value node `speed_val` = phase"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sep.inputs[0])
    ph = nt.new('ShaderNodeValue', name=speed_val); ph.outputs[0].default_value = 0.0
    ad = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.l.new(sep.outputs[0], ad.inputs[0]); nt.l.new(ph.outputs[0], ad.inputs[1])
    ml = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=8.0); nt.ln(ad, ml)
    fr = nt.new('ShaderNodeMath', operation='FRACT'); nt.ln(ml, fr)
    pw = nt.new('ShaderNodeMath', operation='POWER', i_1=6.0); nt.ln(fr, pw)
    gain = nt.new('ShaderNodeValue', name=speed_val + '_g'); gain.outputs[0].default_value = 1.0
    ex = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=strength, i_2=strength * 0.12); nt.ln(pw, ex)
    eg = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(ex, eg); nt.l.new(gain.outputs[0], eg.inputs[1])
    em = nt.new('ShaderNodeEmission', i_Color=(*col, 1)); nt.l.new(eg.outputs[0], em.inputs['Strength'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(em, o)
    return m


def setval(mat, name, v):
    nd = mat.node_tree.nodes.get(name)
    if nd: nd.outputs[0].default_value = v

# ---------------- shared actors ----------------
def mother(scale=MOM_SC, tusks='cut'):
    M = imp('bull')
    arm = M['arm']; skin = max(M['meshes'], key=lambda o: len(o.data.vertices))
    if tusks == 'cut': remove_tusks(skin)
    M['root'].scale = (scale,) * 3
    M['skin'] = skin; M['mat'] = skin.data.materials[0]
    skin_tweak(M['mat'])
    for o in M['meshes']:
        o.cycles.use_motion_blur = False if hasattr(o, 'cycles') else None
    return M


def fetus_actor(scale=0.4, xr_empty=None, k=1.0):
    F = imp('bull'); arm = F['arm']
    skin = max(F['meshes'], key=lambda o: len(o.data.vertices)); remove_tusks(skin)
    fetus_pose(arm, k)
    src = skin.data.materials[0]
    fm = fetus_mat(src, xr_empty=xr_empty)
    set_mat(skin, fm)
    for o in F['meshes']:
        if o is not skin:  # eyes -> closed look: dark pink
            set_mat(o, principled_mat('feye', (0.35, 0.12, 0.12), 0.3))
    F['root'].scale = (scale,) * 3
    F['skin'] = skin; F['mat'] = fm
    # center of the curled body in root space
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get(); e = skin.evaluated_get(dg); m = e.to_mesh()
    P = [e.matrix_world @ v.co for v in list(m.vertices)[::25]]
    c = sum(P, Vector()) / len(P); e.to_mesh_clear()
    F['center_local'] = F['root'].matrix_world.inverted() @ c
    return F


def place_center(F, loc, rot=(0, 0, 0), scale=None):
    """position fetus root so its curled-body center lands at loc"""
    r = F['root']
    if scale is not None: r.scale = (scale,) * 3
    r.rotation_euler = rot
    bpy.context.view_layer.update()
    R = r.matrix_world.to_3x3()
    r.location = Vector(loc) - R @ F['center_local']


def womb(name, loc, size=(0.5, 0.72, 0.5), opac=0.3, glow=0.8, light=60.0, col=(0.95, 0.35, 0.25)):
    o = ico(name, 1.0, 4, loc); o.scale = size
    tx = bpy.data.textures.new(name + 'tx', 'CLOUDS'); tx.noise_scale = 0.6
    d = o.modifiers.new('disp', 'DISPLACE'); d.texture = tx; d.strength = 0.06; d.mid_level = 0.5
    subsurf(o, 1)
    sm = sac_mat(name + 'm', col, opac, glow); set_mat(o, sm)
    l = bpy.data.lights.new(name + 'L', 'POINT'); l.energy = light; l.color = (1.0, 0.45, 0.25); l.shadow_soft_size = 0.3
    lo = link(bpy.data.objects.new(name + 'L', l)); lo.location = loc
    return o, lo


def bone_mat(arm, sub):
    nm = bname(arm, sub)
    return arm.matrix_world @ arm.pose.bones[nm].matrix


# ---------------- S01: hook - golden savanna, x-ray womb ----------------
def sh_hook():
    global UPD
    PHI = 36.0
    E = savanna(PHI, 5.0, hstr=0.75, sstr=3.8, bed=(-4, 0, 30, 36), dens=2.6,
                trees=[(-28, 70, 1.25, 0.4), (35, 95, 1.0, 1.7), (-75, 120, 1.4, 2.2), (60, 55, 0.8, 0.9)])
    M = mother(); arm = M['arm']
    wk = find_action('Walk')
    spd = walk_speed(arm, wk) * MOM_SC
    nla(arm, wk, start=-20, repeat=8, scale=1.0)
    root = M['root']
    Y0 = 6.0
    # x-ray empty (ellipsoid) + womb + fetus
    xr = link(bpy.data.objects.new('xr', None)); xr.scale = (1.0, 1.3, 0.95)
    amt = xray_skin(M['mat'], xr, 0.72, 0.755)
    W, WL = womb('womb', (0, 0, 0), (0.46, 0.7, 0.5), 0.04, 0.5, 26.0, (0.8, 0.2, 0.14))
    F = fetus_actor(0.46)
    c = camera(35)
    S.render.film_transparent = False

    def upd(f):
        t = f / 25.0
        y = Y0 - spd * (f + 20)
        root.location = (0, y, 0); root.rotation_euler = (0, 0, 0)
        bpy.context.view_layer.update()
        bm = bone_mat(arm, 'belly_80')
        bc = bm.translation
        sp = bone_mat(arm, 'spine_02').translation
        cen = Vector((0, (bc.y + sp.y) / 2 + 0.05, (bc.z * 0.55 + sp.z * 0.45)))
        place_center(F, cen + Vector((0, 0.02, -0.02)), (0, 0, math.radians(180 + 8 * math.sin(t * 1.3))), 0.46)
        # reveal: window grows 0.15s..1.2s, pulse on 22 (4.35s)
        k = eo((t - 0.15) / 1.05)
        pulse = 0.06 * math.exp(-((t - 4.4) / 0.25) ** 2)
        amt.outputs[0].default_value = max(0.001, k * (1.0 + pulse))
        W.scale = Vector((0.46, 0.7, 0.5)) * (0.6 + 0.4 * k)
        # camera: low 3/4 front, slow push + drift
        u = t / 7.0
        cam = Vector((lerp(-7.6, -7.0, eio(u)), y - lerp(3.6, 3.1, eio(u)), lerp(1.55, 1.7, u)))
        hd = Vector((cam.x - cen.x, cam.y - cen.y, 0)).normalized()
        xr.location = cen + hd * 0.42 + Vector((0, 0, -0.05))
        W.location = cen; WL.location = cen + hd * 0.25 + Vector((0, 0, 0.1))
        tgt = Vector((0, y - lerp(0.45, 0.75, eio(u)), lerp(1.45, 1.5, u)))
        look(c, cam + shake(f, 0.012, 3, 0.3), tgt)
        c.data.lens = lerp(37, 39, eio(u))
        c.data.dof.use_dof = True; c.data.dof.focus_distance = (tgt - cam).length; c.data.dof.aperture_fstop = 2.8
        trk('womb', f, cen); trk('head', f, bone_mat(arm, 'head_56').translation)
    UPD = upd

# ---------------- womb interior environment ----------------
def womb_env(R=3.2, cen=(0, 0, 0), vol=0.02, key=420.0, motes=45, ripple=False):
    world_color((0.02, 0.004, 0.003), 1.0)
    w = ico('wall', R, 5, cen)
    tx = bpy.data.textures.new('walltx', 'CLOUDS'); tx.noise_scale = 1.2
    d = w.modifiers.new('disp', 'DISPLACE'); d.texture = tx; d.strength = 0.5
    subsurf(w, 1)
    wm = flesh_wall_mat('wallm', (0.16, 0.02, 0.016), 0.45, 0.01)
    if ripple: add_ripple(wm)
    set_mat(w, wm)
    # warm key + soft rims
    def area(nm, loc, tgt, e, col, size):
        l = bpy.data.lights.new(nm, 'AREA'); l.energy = e; l.color = col; l.size = size
        o = link(bpy.data.objects.new(nm, l)); o.location = loc
        o.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
        return o
    c = Vector(cen)
    k = area('key', c + Vector((-1.6, 2.0, 1.7)), c, key, (1.0, 0.62, 0.42), 1.0)
    r1 = area('rim', c + Vector((1.2, -2.0, 1.0)), c, key * 1.1, (1.0, 0.4, 0.2), 0.8)
    r2 = area('fill', c + Vector((0.5, 2.2, -1.0)), c, key * 0.18, (0.9, 0.5, 0.45), 2.0)
    if vol > 0:
        vb = ico('vol', R * 0.95, 2, cen)
        m, nt = mat_new('volm')
        pv = nt.new('ShaderNodeVolumePrincipled'); pv.inputs['Density'].default_value = vol
        pv.inputs['Color'].default_value = (1.0, 0.55, 0.4, 1); pv.inputs['Anisotropy'].default_value = 0.3
        o = nt.new('ShaderNodeOutputMaterial'); nt.l.new(pv.outputs[0], o.inputs['Volume'])
        set_mat(vb, m)
    # floating motes (DOF bokeh)
    rnd = random.Random(11)
    mm = emission_mat('mote', (1.0, 0.7, 0.55), 0.7)
    MO = []
    for i in range(motes):
        p = c + Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))).normalized() * rnd.uniform(0.8, R * 0.85)
        o = ico(f'mote{i}', rnd.uniform(0.006, 0.02), 1, p); set_mat(o, mm); MO.append(o)
    return dict(wall=w, wallm=wm, key=k, rim=r1, fill=r2, motes=MO)


def add_ripple(m):
    """expanding emissive rings on the wall from empty 'ripE'. value nodes: rip_r (radius), rip_a (amp)"""
    nt = NT(m)
    out = [n for n in nt.n if n.type == 'OUTPUT_MATERIAL'][0]
    src = out.inputs['Surface'].links[0].from_socket
    e = bpy.data.objects.get('ripE') or link(bpy.data.objects.new('ripE', None))
    tc = nt.new('ShaderNodeTexCoord'); tc.object = e
    ln = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.l.new(tc.outputs['Object'], ln.inputs[0])
    rr = nt.new('ShaderNodeValue', name='rip_r'); ra = nt.new('ShaderNodeValue', name='rip_a')
    sb = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.l.new(ln.outputs['Value'], sb.inputs[0]); nt.l.new(rr.outputs[0], sb.inputs[1])
    ab = nt.new('ShaderNodeMath', operation='ABSOLUTE'); nt.ln(sb, ab)
    mr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.18, i_3=1.0, i_4=0.0); nt.ln(ab, mr)
    ml = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(mr, ml); nt.l.new(ra.outputs[0], ml.inputs[1])
    em = nt.new('ShaderNodeEmission', i_Color=(1.0, 0.35, 0.2, 1), i_Strength=1.0)
    nt.l.new(ml.outputs[0], em.inputs['Strength'])
    ad = nt.new('ShaderNodeAddShader'); nt.l.new(src, ad.inputs[0]); nt.ln(em, ad, 0, 1)
    nt.l.new(ad.outputs[0], out.inputs['Surface'])
    return e


def arc_pts(c, r, a0, a1, n, plane='XZ'):
    P = []
    for i in range(n + 1):
        a = a0 + (a1 - a0) * i / n
        if plane == 'XZ': P.append(Vector(c) + Vector((math.cos(a) * r, 0, math.sin(a) * r)))
        else: P.append(Vector(c) + Vector((math.cos(a) * r, math.sin(a) * r, 0)))
    return P


def month_ring(name, c, r, N, col, thick=0.018):
    """ring of N arc segments (12 o'clock clockwise). returns list of (obj, mat)"""
    segs = []
    gap = 0.18 * (2 * math.pi / N)
    for i in range(N):
        a0 = math.pi / 2 - i * 2 * math.pi / N - gap / 2
        a1 = a0 - 2 * math.pi / N + gap
        o = tube_mesh(f'{name}{i}', arc_pts(c, r, a0, a1, 10), thick, 8)
        m = emission_mat(f'{name}m{i}', col, 0.15); set_mat(o, m)
        segs.append((o, m))
    return segs


def ring_set(segs, k, base=0.08, hi=3.5, col_on=None):
    """light first k (float) segments"""
    for i, (o, m) in enumerate(segs):
        x = clamp(k - i)
        e = m.node_tree.nodes['Emission']
        e.inputs['Strength'].default_value = base + (hi - base) * x


# ---------------- S02: 9 vs 22 months ----------------
def sh_compare():
    global UPD
    world_color((0.03, 0.012, 0.01), 1.0)
    # elephant fetus in big sac (right), human fetus in small sac (left)
    EC = Vector((0.15, 0, -0.55)); HC = Vector((-0.35, 0, 1.35))
    F = fetus_actor(0.55)
    place_center(F, EC, (0, 0, math.radians(200)))
    sacE, LE = womb('sacE', EC, (0.78, 0.78, 0.78), 0.05, 0.35, 30.0, (0.85, 0.3, 0.22))
    H = imp('fetus')
    hs, hz = norm_model(H['meshes'], 0.62)
    H['root'].scale = (hs,) * 3
    bpy.context.view_layer.update()
    P = [o.matrix_world @ Vector(cc) for o in H['meshes'] for cc in o.bound_box]
    hc = sum(P, Vector()) / len(P)
    H['root'].location = HC - hc
    hm = fetus_mat(None, 'hfet', (0.9, 0.55, 0.48), 0.03)
    for o in H['meshes']: set_mat(o, hm)
    sacH, LH = womb('sacH', HC, (0.42, 0.42, 0.42), 0.05, 0.35, 10.0, (0.85, 0.3, 0.22))
    RE = month_ring('rE', EC, 1.02, 22, (1.0, 0.45, 0.05), 0.022)
    RH = month_ring('rH', HC, 0.58, 9, (0.05, 0.55, 1.0), 0.018)
    # studio lights
    for nm, loc, e, col in (('k1', (-2.5, -3.5, 2.5), 300, (1.0, 0.8, 0.65)), ('k2', (3.0, 2.5, 1.5), 400, (1.0, 0.45, 0.3)), ('k3', (0, 3.0, -1.0), 200, (0.8, 0.4, 0.5))):
        l = bpy.data.lights.new(nm, 'AREA'); l.energy = e; l.color = col; l.size = 2.0
        o = link(bpy.data.objects.new(nm, l)); o.location = loc; o.rotation_euler = (Vector((0, 0, 0)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    # floor glow disc (reflective dark)
    fl = plane('floor', 30, 30, (0, 0, -1.75)); set_mat(fl, principled_mat('floorm', (0.015, 0.008, 0.008), 0.55))
    c = camera(40)

    def upd(f):
        t = (G0 + f) / 25.0
        # elephant ring fills 7.25 -> 9.6, human ring fills 10.15 -> 11.05
        ring_set(RE, 22 * eio((t - 7.25) / 2.35))
        ring_set(RH, 9 * eio((t - 10.15) / 0.9))
        place_center(F, EC, (0, 0, math.radians(200 + 10 * (t - 7))))
        H['root'].rotation_euler = (0, 0, 0)
        u = (t - 7.0) / 5.5
        cam = Vector((lerp(-0.5, 0.2, eio(u)), lerp(-7.8, -7.0, eio(u)), lerp(0.75, 0.45, u)))
        tgt = Vector((lerp(-0.12, -0.05, u), 0, 0.3))
        look(c, cam + shake(f, 0.006, 2, 0.25), tgt)
        c.data.dof.use_dof = True; c.data.dof.focus_distance = (tgt - cam).length; c.data.dof.aperture_fstop = 4.0
        trk('eleph', f, EC + Vector((0, 0, 1.15))); trk('human', f, HC + Vector((0, 0, 0.7)))
        trk('eleph_c', f, EC); trk('human_c', f, HC)
    UPD = upd


# ---------------- brain / neurons ----------------
def neuron_lines(c, r, n, seed=3, col=(1.0, 0.75, 0.35), name='nrn'):
    rnd = random.Random(seed)
    O = []
    m = flow_mat(name + 'm', col, 6.0, name)
    for i in range(n):
        p = Vector(c) + Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))) * r * 0.6
        d = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))).normalized()
        pts = [p.copy()]
        for k in range(9):
            d = (d + Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))) * 0.6).normalized()
            p = p + d * r * 0.16
            if (p - Vector(c)).length > r: p = Vector(c) + (p - Vector(c)).normalized() * r
            pts.append(p.copy())
        o = tube_mesh(f'{name}{i}', catmull(pts, 4), r * 0.008, 6); set_mat(o, m); O.append(o)
    return O, m


def brain_actor(height):
    B = imp('brain')
    sc, z0 = norm_model(B['meshes'], height)
    B['root'].scale = (sc,) * 3
    bm, nt = mat_new('brainm')
    tc = nt.new('ShaderNodeTexCoord')
    p = nt.new('ShaderNodeBsdfPrincipled'); p.inputs['Base Color'].default_value = (0.95, 0.55, 0.5, 1)
    p.inputs['Subsurface Weight'].default_value = 0.8; p.inputs['Subsurface Scale'].default_value = 0.05; p.inputs['Roughness'].default_value = 0.3
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=14.0); vo.feature = 'DISTANCE_TO_EDGE'; nt.l.new(tc.outputs['Object'], vo.inputs['Vector'])
    mr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.04, i_3=1.0, i_4=0.0); nt.l.new(vo.outputs['Distance'], mr.inputs[0])
    ns = nt.new('ShaderNodeTexNoise', i_Scale=3.0); nt.l.new(tc.outputs['Object'], ns.inputs['Vector'])
    gv = nt.new('ShaderNodeValue', name='bglow'); gv.outputs[0].default_value = 0.0
    ph = nt.new('ShaderNodeValue', name='bph')
    ad = nt.new('ShaderNodeMath', operation='ADD'); nt.l.new(ns.outputs[0], ad.inputs[0]); nt.l.new(ph.outputs[0], ad.inputs[1])
    sn = nt.new('ShaderNodeMath', operation='SINE'); nt.ln(ad, sn)
    s2 = nt.new('ShaderNodeMapRange', i_1=-1.0, i_2=1.0, i_3=0.25, i_4=1.0); nt.ln(sn, s2)
    ml = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(mr, ml); nt.l.new(s2.outputs[0], ml.inputs[1])
    ml2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(ml, ml2); nt.l.new(gv.outputs[0], ml2.inputs[1])
    p.inputs['Emission Color'].default_value = (1.0, 0.7, 0.3, 1); nt.l.new(ml2.outputs[0], p.inputs['Emission Strength'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    for x in B['meshes']: set_mat(x, bm)
    return B, bm


def head_frame(arm):
    """world matrix of fetus head bone"""
    return bone_mat(arm, 'head_56')


# ---------------- S03: developed before birth + brain ----------------
def sh_brain():
    global UPD
    E = womb_env(3.4, vol=0.0, key=380)
    hx = link(bpy.data.objects.new('hx', None))
    FS = 0.55
    F = fetus_actor(FS, xr_empty=hx)
    place_center(F, (0, 0, 0), (0, 0, math.radians(180)))
    arm = F['arm']
    bpy.context.view_layer.update()
    HM = head_frame(arm)
    B, bm = brain_actor(0.30 * FS)
    NL, nm = neuron_lines((0, 0, 0), 0.22 * FS, 30, 5, (1.0, 0.5, 0.12))
    nroot = link(bpy.data.objects.new('nroot', None))
    for o in NL: o.parent = nroot
    c = camera(45)
    sacm = None

    def upd(f):
        t = (G0 + f) / 25.0
        g = 0.86 + 0.14 * eio((t - 12.5) / 4.0)
        place_center(F, (0, 0, 0), (0, 0, math.radians(180 + 6 * math.sin(t * 0.6))), g * FS)
        bpy.context.view_layer.update()
        HM = head_frame(arm)
        hp = HM.translation; R3 = HM.to_3x3().normalized()
        # brain sits in back-upper part of head (bone-local offsets)
        bc = hp + R3 @ Vector((0, 0.16 * g * FS, 0.03 * g * FS))
        B['root'].location = bc - Vector((0, 0, 0.0)); B['root'].rotation_euler = (HM.to_euler().x - 0.4, 0, math.radians(180 + 6 * math.sin(t * 0.6)))
        bpy.context.view_layer.update()
        P = [o.matrix_world @ Vector(cc) for o in B['meshes'] for cc in o.bound_box]
        cb = sum(P, Vector()) / len(P)
        B['root'].location += bc - cb
        nroot.location = bc
        rev = eio((t - 16.6) / 0.8)
        setval(F['mat'], 'hx', 0.5 * g * FS * rev)
        big = math.exp(-((t - 19.9) / 0.35) ** 2)
        setval(bm, 'bglow', rev * (5.0 + 12.0 * big)); setval(bm, 'bph', t * 3.0)
        setval(nm, 'nrn', t * 0.35); setval(nm, 'nrn_g', rev * (0.6 + 1.5 * big))
        for o in NL: o.hide_render = rev < 0.05
        B['root'].hide_render = rev < 0.02
        # camera: orbit wide -> push to head
        u = (t - 12.52) / 8.9
        ang = math.radians(lerp(75, 20, eio(u)))
        dist = lerp(2.0, 0.85, eio((t - 15.8) / 3.0)) if t > 15.8 else lerp(2.4, 2.0, clamp(u * 3))
        tgt = Vector((0, 0, 0)).lerp(bc, eio((t - 15.0) / 2.5))
        cam = tgt + Vector((math.sin(ang) * dist, math.cos(ang) * dist, lerp(0.3, 0.95, eio((t - 15.5) / 2.5)) * dist))
        look(c, cam + shake(f, 0.004, 4, 0.3), tgt)
        hx.location = bc + (cam - bc).normalized() * 0.13 * FS / 0.55
        c.data.dof.use_dof = True; c.data.dof.focus_distance = (tgt - cam).length; c.data.dof.aperture_fstop = 2.2
        trk('brain', f, bc); trk('body', f, Vector((0, 0, 0)))
    UPD = upd


# ---------------- S04: heartbeat day 71, trunk day 100, mother's heartbeat ----------------
def sh_heart():
    global UPD
    E = womb_env(3.4, vol=0.0, key=380, ripple=True)
    rip = bpy.data.objects['ripE']
    hx = link(bpy.data.objects.new('hx', None))
    FS = 0.55
    F = fetus_actor(FS, xr_empty=hx)
    arm = F['arm']
    place_center(F, (0, 0, 0), (0, 0, math.radians(180)))
    heart = ico('heart', 0.075 * FS, 3); hm = emission_mat('heartm', (1.0, 0.12, 0.08), 0.0); set_mat(heart, hm)
    hl = bpy.data.lights.new('hl', 'POINT'); hl.color = (1.0, 0.2, 0.1); hl.shadow_soft_size = 0.05
    hlo = link(bpy.data.objects.new('hl', hl))
    trunk = bname(arm, 'trunk_01_')
    base_q = {b.name: b.rotation_quaternion.copy() for b in arm.pose.bones}
    c = camera(40)

    def beat(t, t0, bpm):
        if t < t0: return 0.0
        ph = ((t - t0) * bpm / 60.0) % 1.0
        return math.exp(-((ph - 0.0) / 0.06) ** 2) + 0.6 * math.exp(-((ph - 0.22) / 0.06) ** 2) + math.exp(-((ph - 1.0) / 0.06) ** 2)

    def upd(f):
        t = (G0 + f) / 25.0
        # trunk grows 23.8 -> 25.6, sways 26.1 -> 28.4
        grow = lerp(0.42, 1.0, eio((t - 23.8) / 1.8))
        arm.pose.bones[trunk].scale = (grow, grow, grow)
        sw = math.sin((t - 26.1) * 3.2) * 6.0 * clamp((t - 26.0) / 0.4) * clamp((28.6 - t) / 0.5)
        for i in range(2, 17):
            nmb = bname(arm, f'trunk_{i:02d}_'); pb = arm.pose.bones[nmb]
            ml = arm.data.bones[nmb].matrix_local.to_3x3()
            ax = (ml.inverted() @ Vector((1, 0, 0))).normalized()
            pb.rotation_quaternion = Quaternion(ax, math.radians(sw * (0.5 + i / 16))) @ base_q[nmb]
        place_center(F, (0, 0, 0), (0, 0, math.radians(180 + 4 * math.sin(t * 0.5))))
        bpy.context.view_layer.update()
        ch = bone_mat(arm, 'spine_04').translation
        nk = bone_mat(arm, 'neck_01').translation
        hp = ch.lerp(nk, 0.35) + Vector((0, 0, -0.18 * FS))
        heart.location = hp; hlo.location = hp + Vector((0, -0.05, 0))
        on = eio((t - 22.4) / 0.4)
        b = beat(t, 22.6, 130) * on
        heart.scale = (1 + 0.35 * b,) * 3
        hm.node_tree.nodes['Emission'].inputs['Strength'].default_value = (1.2 + 7.0 * b) * on
        hl.energy = (2.0 + 22.0 * b) * on
        setval(F['mat'], 'hx', 0.46 * FS * on * (1 - eio((t - 25.6) / 0.6)))
        # mother's heartbeat ripples from 28.6 (slow ~ 30 bpm feel)
        rip.location = Vector((2.6, 2.4, 0.6))
        tr = t - 28.75
        if tr > 0:
            ph = tr % 1.4
            setval(E['wallm'], 'rip_r', ph * 3.2); setval(E['wallm'], 'rip_a', 3.0 * (1 - ph / 1.4))
        else:
            setval(E['wallm'], 'rip_a', 0.0)
        # camera
        u = (t - 21.4) / 9.3
        if t < 25.6:   # chest/heart close
            tgt = hp.lerp(Vector((0, 0, 0)), eio((t - 23.4) / 2.0) * 0.6)
            ang = math.radians(lerp(80, 50, eio((t - 21.4) / 4.2))); dist = lerp(1.25, 1.8, eio((t - 23.4) / 2.0))
        else:
            tgt = Vector((0, 0.3, -0.1)).lerp(Vector((0, 0, 0)), eio((t - 28.4) / 1.5))
            ang = math.radians(lerp(50, 25, eio((t - 25.6) / 5))); dist = lerp(1.8, 2.5, eio((t - 28.4) / 2.0))
        cam = tgt + Vector((math.sin(ang) * dist, math.cos(ang) * dist, 0.25 * dist))
        kick = 0.012 * (math.exp(-(((t - 28.75) % 1.4) / 0.08) ** 2) if t > 28.75 else 0)
        look(c, cam + shake(f, 0.004 + kick, 6, 0.6), tgt)
        hx.location = hp + (cam - hp).normalized() * 0.12 * FS / 0.55
        c.data.dof.use_dof = True; c.data.dof.focus_distance = (tgt - cam).length; c.data.dof.aperture_fstop = 2.4
        trk('heart', f, hp); trk('trunk', f, bone_mat(arm, 'trunk_10_').translation); trk('body', f, Vector((0, 0, 0)))
        trk('wall', f, rip.location)
    UPD = upd


# ---------------- S05: placenta + cord flow ----------------
def cord_curve(a, b, n=60):
    a = Vector(a); b = Vector(b)
    m1 = a.lerp(b, 0.33) + Vector((0.25, -0.35, 0.35)); m2 = a.lerp(b, 0.66) + Vector((-0.3, 0.25, -0.2))
    return catmull([a, m1, m2, b], n // 3)


def sh_placenta():
    global UPD
    E = womb_env(3.4, vol=0.0, key=360)
    F = fetus_actor(0.55)
    place_center(F, (-0.4, 0.2, -0.3), (0, 0, math.radians(140)))
    arm = F['arm']
    bpy.context.view_layer.update()
    belly = bone_mat(arm, 'belly_80').translation
    PC = Vector((2.3, 1.2, 1.0))
    # placenta disc on wall
    pl = ico('placenta', 1.0, 5, PC); pl.scale = (0.85, 0.85, 0.28)
    pl.rotation_euler = (Vector((0, 0, 0)) - PC).to_track_quat('Z', 'Y').to_euler()
    tx = bpy.data.textures.new('pltx', 'VORONOI'); tx.noise_scale = 0.35
    d = pl.modifiers.new('d', 'DISPLACE'); d.texture = tx; d.strength = 0.12
    set_mat(pl, flesh_wall_mat('plm', (0.45, 0.04, 0.06), 2.5, 0.1))
    # vessel network on placenta surface (radial branches)
    nrm = (Vector((0, 0, 0)) - PC).normalized()
    t1 = nrm.cross(Vector((0, 0, 1))).normalized(); t2 = nrm.cross(t1)
    rnd = random.Random(4)
    vm = principled_mat('vesm', (0.35, 0.02, 0.05), 0.25)
    vmb = principled_mat('vesb', (0.12, 0.05, 0.3), 0.25)
    surf = PC + nrm * 0.27
    for i in range(14):
        a = i * 2 * math.pi / 14 + rnd.uniform(-0.1, 0.1)
        pts = []
        for k in range(8):
            rr = 0.08 + k * 0.1; aa = a + math.sin(k * 0.9 + i) * 0.15
            pts.append(surf + (t1 * math.cos(aa) + t2 * math.sin(aa)) * rr - nrm * (rr ** 2) * 0.18)
        o = tube_mesh(f'ves{i}', catmull(pts, 4), [0.03 * (1 - k / 40) for k in range(len(catmull(pts, 4)))], 8)
        set_mat(o, vm if i % 2 else vmb)
    # umbilical cord: 3 helical vessels + jelly sheath
    path = cord_curve(surf, belly + Vector((0, 0, -0.05)), 90)
    Lp = len(path)
    def helix(off, rad):
        P = []
        for i, p in enumerate(path):
            tg = (path[min(i + 1, Lp - 1)] - path[max(i - 1, 0)]).normalized()
            a = tg.cross(Vector((0, 0, 1))).normalized(); b = tg.cross(a)
            an = i * 0.45 + off
            P.append(p + (a * math.cos(an) + b * math.sin(an)) * rad)
        return P
    v1 = tube_mesh('art1', helix(0, 0.045), 0.03, 10); set_mat(v1, principled_mat('artm', (0.5, 0.04, 0.06), 0.2))
    v2 = tube_mesh('art2', helix(2.1, 0.045), 0.03, 10); set_mat(v2, principled_mat('artm2', (0.5, 0.04, 0.06), 0.2))
    v3 = tube_mesh('vein', helix(4.2, 0.045), 0.038, 10); set_mat(v3, principled_mat('veinm', (0.15, 0.08, 0.4), 0.2))
    sh = tube_mesh('sheath', path, 0.1, 16); set_mat(sh, sac_mat('jelly', (0.9, 0.75, 0.7), 0.06, 0.2, False))
    # flow particles
    O2, NU = [], []
    mo = emission_mat('o2m', (0.25, 0.7, 1.0), 0.0); mn = emission_mat('num', (1.0, 0.72, 0.2), 0.0)
    for i in range(36):
        o = ico(f'o2_{i}', 0.022, 2); set_mat(o, mo); O2.append(o)
        o = ico(f'nu_{i}', 0.02, 2); set_mat(o, mn); NU.append(o)
    c = camera(35)

    def at(u):
        u = clamp(u, 0, 0.9999) * (Lp - 1); i = int(u); fr = u - i
        return path[i].lerp(path[min(i + 1, Lp - 1)], fr)

    def upd(f):
        t = (G0 + f) / 25.0
        go = eio((t - 32.3) / 0.5); gn = eio((t - 32.95) / 0.5)
        mo.node_tree.nodes['Emission'].inputs['Strength'].default_value = 9.0 * go
        mn.node_tree.nodes['Emission'].inputs['Strength'].default_value = 9.0 * gn
        for i, o in enumerate(O2):
            u = ((t - 32.3) * 0.22 + i / 36.0) % 1.0
            o.location = at(u) + helix(i * 1.7, 0.045)[0] * 0 + Vector((math.sin(i * 3.1), math.cos(i * 2.3), math.sin(i * 1.3))) * 0.035
            o.hide_render = go < 0.02
        for i, o in enumerate(NU):
            u = ((t - 32.95) * 0.2 + i / 36.0 + 0.013) % 1.0
            o.location = at(u) + Vector((math.cos(i * 2.7), math.sin(i * 1.9), math.cos(i * 3.3))) * 0.04
            o.hide_render = gn < 0.02
        u = (t - 30.72) / 4.68
        tgt = at(lerp(0.3, 0.75, eio(u)))
        side = Vector((0.0, -1.0, 0.25)).normalized()
        cam = tgt + side * lerp(2.5, 1.9, eio(u)) + Vector((lerp(-0.5, 0.3, u), 0, 0))
        look(c, cam + shake(f, 0.004, 7, 0.3), tgt)
        c.data.dof.use_dof = True; c.data.dof.focus_distance = (tgt - cam).length; c.data.dof.aperture_fstop = 2.8
        trk('placenta', f, PC); trk('cord', f, at(0.5)); trk('fetus', f, belly)
    UPD = upd


# ---------------- S06: thick placental wall cross-section ----------------
def rbc_mesh(name, r=0.05):
    """biconcave red blood cell"""
    o = uv_sphere(name, 1.0, 24, 12)
    for v in o.data.vertices:
        x, y, z = v.co; rr = min(1.0, math.sqrt(x * x + y * y))
        v.co.z = z * 0.38 * (0.35 + 0.65 * rr ** 2)
    o.data.transform(Matrix.Diagonal((r, r, r, 1)))
    return o


def slab_mat(nm, col, sc):
    m = bpy.data.materials.new(nm); m.use_nodes = True; nt = m.node_tree
    p = nt.nodes['Principled BSDF']
    tc = nt.nodes.new('ShaderNodeTexCoord')
    n1 = nt.nodes.new('ShaderNodeTexNoise'); n1.inputs['Scale'].default_value = sc; n1.inputs['Detail'].default_value = 8; n1.inputs['Roughness'].default_value = 0.6
    nt.links.new(tc.outputs['Object'], n1.inputs['Vector'])
    cr = nt.nodes.new('ShaderNodeValToRGB')
    cr.color_ramp.elements[0].color = (col[0] * 0.45, col[1] * 0.4, col[2] * 0.4, 1)
    cr.color_ramp.elements[1].color = (min(1, col[0] * 1.25), col[1] * 1.2, col[2] * 1.2, 1)
    nt.links.new(n1.outputs['Fac'], cr.inputs['Fac'])
    v = nt.nodes.new('ShaderNodeTexVoronoi'); v.feature = 'DISTANCE_TO_EDGE'; v.inputs['Scale'].default_value = sc * 3
    nt.links.new(tc.outputs['Object'], v.inputs['Vector'])
    mr = nt.nodes.new('ShaderNodeMapRange'); mr.inputs['From Max'].default_value = 0.06
    nt.links.new(v.outputs['Distance'], mr.inputs['Value'])
    mx = nt.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'
    nt.links.new(mr.outputs[0], mx.inputs['Factor']); mx.inputs['Factor'].default_value = 1
    nt.links.new(cr.outputs[0], mx.inputs[7]); mx.inputs[6].default_value = (col[0] * 0.5, col[1] * 0.35, col[2] * 0.35, 1)
    mi = nt.nodes.new('ShaderNodeMix'); mi.data_type = 'RGBA'
    nt.links.new(mr.outputs[0], mi.inputs['Factor']); mi.inputs[6].default_value = (col[0] * 0.5, col[1] * 0.3, col[2] * 0.3, 1)
    nt.links.new(cr.outputs[0], mi.inputs[7])
    nt.links.new(mi.outputs[2], p.inputs['Base Color'])
    p.inputs['Roughness'].default_value = 0.42
    p.inputs['Subsurface Weight'].default_value = 0.25; p.inputs['Subsurface Radius'].default_value = (0.3, 0.06, 0.04)
    bp = nt.nodes.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.35
    nt.links.new(n1.outputs['Fac'], bp.inputs['Height']); nt.links.new(bp.outputs[0], p.inputs['Normal'])
    return m


def sh_wall():
    global UPD
    world_color((0.02, 0.006, 0.006), 1.0)
    W_ = 6.0
    # layers along Z: maternal blood channel (top, z 0.9..1.6), thick barrier (z -0.2..0.9), fetal capillary (z -0.8..-0.2)
    def slab(nm, z0, z1, col, sc, alpha=1.0):
        o = plane(nm, W_, 3.0, (0, 0, 0), sub=60)
        bm_ = bmesh.new(); bm_.from_mesh(o.data)
        r = bmesh.ops.extrude_face_region(bm_, geom=bm_.faces[:])
        vs = [e for e in r['geom'] if isinstance(e, bmesh.types.BMVert)]
        bmesh.ops.translate(bm_, verts=vs, vec=(0, 0, z1 - z0))
        bm_.to_mesh(o.data); bm_.free(); o.location = (0, 0, z0)
        tx = bpy.data.textures.new(nm + 'tx', 'CLOUDS'); tx.noise_scale = 0.3
        d = o.modifiers.new('d', 'DISPLACE'); d.texture = tx; d.strength = 0.05
        m = slab_mat(nm + 'm', col, sc); set_mat(o, m)
        return o, m
    l1, _ = slab('endo', 0.62, 0.9, (0.42, 0.05, 0.05), 6.0)
    l2, _ = slab('conn', 0.12, 0.62, (0.5, 0.17, 0.13), 4.0)
    l3, _ = slab('troph', -0.2, 0.12, (0.55, 0.2, 0.07), 7.0)
    # maternal vessel (big tube) above, fetal capillary below
    mv = tube_mesh('mves', [Vector((-W_ / 2 - 1, 0.3, 1.3)), Vector((W_ / 2 + 1, 0.3, 1.3))], 0.4, 32)
    set_mat(mv, sac_mat('mvm', (0.6, 0.08, 0.08), 0.12, 0.2))
    fv = tube_mesh('fves', [Vector((-W_ / 2 - 1, 0.2, -0.5)), Vector((W_ / 2 + 1, 0.2, -0.5))], 0.22, 24)
    set_mat(fv, sac_mat('fvm', (0.6, 0.12, 0.2), 0.12, 0.2))
    rm = principled_mat('rbcm', (0.6, 0.02, 0.03), 0.35)
    tmpl = rbc_mesh('rbcT', 0.075); set_mat(tmpl, rm); tmpl.hide_render = True
    rnd = random.Random(8)
    RB = []
    for i in range(46):
        o = tmpl.copy(); link(o); o.hide_render = False
        o['ph'] = rnd.random(); o['r'] = rnd.uniform(0.05, 0.3); o['a'] = rnd.uniform(0, 6.28); o['sp'] = rnd.uniform(0.8, 1.2)
        o.rotation_euler = (rnd.uniform(0, 3), rnd.uniform(0, 3), rnd.uniform(0, 3)); RB.append(o)
    FR = []
    for i in range(16):
        o = rbc_mesh(f'frbc{i}', 0.05); set_mat(o, rm)
        o['ph'] = rnd.random(); o['r'] = rnd.uniform(0.02, 0.12); o['a'] = rnd.uniform(0, 6.28)
        o.rotation_euler = (rnd.uniform(0, 3), rnd.uniform(0, 3), rnd.uniform(0, 3)); FR.append(o)
    # crossing particles
    mo = emission_mat('o2w', (0.25, 0.7, 1.0), 7.0); mn = emission_mat('nuw', (1.0, 0.72, 0.2), 7.0)
    PT = []
    for i in range(30):
        o = ico(f'pw{i}', 0.03, 2); set_mat(o, mo if i % 2 else mn)
        o['x'] = rnd.uniform(-2.2, 2.2); o['ph'] = rnd.random(); o['y'] = rnd.uniform(-0.3, 0.6)
        PT.append(o)
    for nm, loc, e, col in (('k1', (-3, -4, 3), 520, (1.0, 0.8, 0.7)), ('k2', (3, 3, 2), 450, (1.0, 0.4, 0.3)), ('k3', (0, -3, -2), 300, (0.8, 0.5, 0.6))):
        l = bpy.data.lights.new(nm, 'AREA'); l.energy = e; l.color = col; l.size = 3.0
        o = link(bpy.data.objects.new(nm, l)); o.location = loc; o.rotation_euler = (Vector((0, 0, 0.3)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    c = camera(32)

    def upd(f):
        t = (G0 + f) / 25.0
        tt = f / 25.0
        slow = lerp(1.0, 0.35, eio((t - 36.6) / 0.8))
        for o in RB:
            x = ((o['ph'] + tt * 0.28 * o['sp']) % 1.0) * (W_ + 2) - (W_ / 2 + 1)
            o.location = (x, 0.3 + math.cos(o['a']) * o['r'], 1.3 + math.sin(o['a']) * o['r'])
            o.rotation_euler.x += 0.0
        for o in FR:
            x = ((o['ph'] + tt * 0.18) % 1.0) * (W_ + 2) - (W_ / 2 + 1)
            o.location = (x, 0.2 + math.cos(o['a']) * o['r'], -0.5 + math.sin(o['a']) * o['r'])
        for o in PT:
            ph = (o['ph'] + tt * 0.16 * slow) % 1.0
            z = lerp(1.05, -0.45, ph)
            wob = math.sin(tt * 3 + o['x'] * 5) * 0.04
            o.location = (o['x'] + wob, o['y'], z)
            o.hide_render = False
        u = (t - 35.4) / 4.67
        tgt = Vector((0, 0.2, lerp(0.45, 0.35, u)))
        cam = Vector((lerp(-1.2, 0.8, eio(u)), lerp(-3.4, -4.2, eio((t - 37.9) / 2.0)), lerp(0.9, 0.6, u)))
        look(c, cam + shake(f, 0.004, 8, 0.3), tgt)
        c.data.dof.use_dof = True; c.data.dof.focus_distance = (tgt - cam).length; c.data.dof.aperture_fstop = 3.5
        trk('mom', f, Vector((0, 0.3, 1.3))); trk('wall', f, Vector((-0.6, 0, 0.4))); trk('baby', f, Vector((0, 0.2, -0.5)))
    UPD = upd

# ---------------- calf ----------------
def calf_actor(height=1.0):
    C = imp('baby'); arm = C['arm']
    for pb in arm.pose.bones: pb.rotation_mode = 'QUATERNION'
    C['base'] = {pb.name: (pb.location.copy(), pb.rotation_quaternion.copy(), pb.scale.copy()) for pb in arm.pose.bones}
    act = [x for x in bpy.data.actions if 'Take' in x.name][0]
    C['act'] = act
    bpy.context.view_layer.update()
    # rest metrics (no action)
    pel = bname(arm, 'Pelvis'); hd = bname(arm, 'Head_')
    P = [o.matrix_world @ Vector(cc) for o in C['meshes'] for cc in o.bound_box]
    h = max(p.z for p in P) - min(p.z for p in P)
    # evaluated height with action frame 81
    arm.animation_data_create(); arm.animation_data.action = act; S.frame_set(81); bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get(); sk = max(C['meshes'], key=lambda o: len(o.data.vertices))
    e = sk.evaluated_get(dg); m = e.to_mesh(); zs = [(e.matrix_world @ v.co).z for v in list(m.vertices)[::20]]; e.to_mesh_clear()
    he = max(zs) - min(zs)
    C['P81'] = arm.matrix_world @ arm.pose.bones[pel].head
    S.frame_set(161); bpy.context.view_layer.update()
    C['spd_native'] = ((arm.matrix_world @ arm.pose.bones[pel].head) - C['P81']).length / 80.0
    arm.animation_data.action = None
    calf_reset(C)
    S.frame_set(1); bpy.context.view_layer.update()
    C['Prest'] = arm.matrix_world @ arm.pose.bones[pel].head
    fw = (arm.matrix_world @ arm.pose.bones[hd].head) - C['Prest']; fw.z = 0; C['fw_rest'] = fw.normalized()
    h = 1.59  # evaluated rest height after imp normalisation
    sc = height / h
    C['sc'] = sc; C['root'].scale = (sc,) * 3; C['spd'] = C['spd_native'] * sc
    C['skin'] = sk; C['pel'] = pel
    return C


def calf_reset(C):
    for pb in C['arm'].pose.bones:
        l, r, sc = C['base'][pb.name]; pb.location = l; pb.rotation_quaternion = r; pb.scale = sc


def calf_lying_pose(C, k):
    """k=1 lying (legs folded), 0 standing (rest). sets pose quaternions; returns nothing"""
    arm = C['arm']
    calf_reset(C)
    bpy.context.view_layer.update()
    if k <= 0.001: return
    fw = Vector(C['root'].matrix_world.to_3x3() @ C['fw_rest']); fw.z = 0; fw.normalize()
    side_w = fw.cross(Vector((0, 0, 1)))
    side = tuple((arm.matrix_world.to_3x3().inverted() @ side_w).normalized())
    dn = Vector((0, 0, -1))
    for sd in ('L', 'R'):
        bend(arm, f'{sd}Thigh', 55 * k, fw, axis=side)
        bend(arm, f'{sd}Calf', 115 * k, -fw, axis=side)
        bend(arm, f'{sd}UpperArm', 50 * k, -fw, axis=side)
        bend(arm, f'{sd}Forearm', 110 * k, fw, axis=side)
    bend(arm, 'Neck', 10 * k, dn, axis=side)
    bend(arm, 'bone_trunk_02', 25 * k, fw, axis=side)


def calf_place(C, xy):
    bpy.context.view_layer.update()
    ca = C['arm']; cp = ca.matrix_world @ ca.pose.bones[C['pel']].head
    C['root'].location.x += xy[0] - cp.x; C['root'].location.y += xy[1] - cp.y
    bpy.context.view_layer.update()


def ground_snap(objs, root, base_z=0.0):
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get(); zmin = 1e9
    for o in objs:
        e = o.evaluated_get(dg); m = e.to_mesh()
        zmin = min(zmin, min((e.matrix_world @ v.co).z for v in list(m.vertices)[::15])); e.to_mesh_clear()
    root.location.z += base_z - zmin


def rot_to(local_dir, world_dir):
    a0 = math.atan2(local_dir.y, local_dir.x); a1 = math.atan2(world_dir.y, world_dir.x)
    return a1 - a0


# ---------------- S07: birth -> stands in minutes -> walks with herd ----------------
def sh_birth():
    global UPD
    PHI = 35.0
    E = savanna(PHI, 6.0, hstr=0.75, sstr=3.6, bed=(0, 9, 40, 14), dens=1.2 if LOW else 2.4,
                trees=[(-22, 45, 1.2, 0.4), (30, 70, 1.0, 1.7), (-60, 95, 1.4, 2.2)])
    M = mother(); arm = M['arm']
    idle = find_action('Idle'); walk = find_action('Walk')
    spdm = walk_speed(arm, walk) * MOM_SC
    SLOW = 1.9
    fW = int(45.3 * 25) - G0
    ad = arm.animation_data_create(); tr = ad.nla_tracks.new()
    s1 = tr.strips.new('idle', 1, idle); s1.action_frame_start = 0; s1.action_frame_end = min(240, fW - 3)
    s2 = tr.strips.new('walk', fW, walk); s2.scale = SLOW; s2.repeat = 4
    mroot = M['root']
    # mother faces -Y -> walk direction: rotate to face +X (screen right-ish)
    DIR = Vector((1, 0.25, 0)).normalized()
    mrot = rot_to(Vector((0, -1, 0)), DIR)
    M0 = Vector((-1.6, 1.4, 0))
    # herd in background (walking)
    HERD = []
    for i, (hx, hy, off) in enumerate(((-9, 14, 10), (-14, 19, 40), (-5, 24, 70))[:1 if LOW else 3]):
        Hm = mother(1.35 + 0.08 * i); a2 = Hm['arm']
        nla(a2, walk, start=-off, repeat=10, scale=1.4)
        HERD.append((Hm, Vector((hx, hy, 0)), walk_speed(a2, walk) * (1.35 + 0.08 * i) / 1.4))
    C = calf_actor(1.0); ca = C['arm']; croot = C['root']
    trc = ca.animation_data_create().nla_tracks.new()
    sc_ = trc.strips.new('cw', fW, C['act']); sc_.action_frame_start = 81; sc_.action_frame_end = 161
    sc_.scale = max(0.5, min(3.0, C['spd'] / (spdm / SLOW))); sc_.repeat = 3
    trc.mute = True
    CW0 = Vector((0.2, -0.6, 0))           # calf position at walk start
    c = camera(40)

    def upd(f):
        t = (G0 + f) / 25.0
        if trc.mute != (f < fW):
            trc.mute = f < fW; S.frame_set(S.frame_current)
        # mother
        dm = max(0.0, (f - fW)) * spdm / SLOW
        mroot.location = M0 + DIR * dm; mroot.rotation_euler = (0, 0, mrot)
        for Hm, p0, sp in HERD:
            Hm['root'].location = p0 + DIR * sp * f; Hm['root'].rotation_euler = (0, 0, mrot)
        # calf
        if f < fW:
            trc.mute = True
            k = 0.42 * (1.0 - eio((t - 43.0) / 1.7)) + 0.02 * math.sin(t * 3)
            wob = 0.0
            croot.rotation_euler = (0, 0, rot_to(C['fw_rest'], DIR))
            bpy.context.view_layer.update()
            R = croot.matrix_world.to_3x3()
            pr = R @ (C['Prest'] - Vector((0, 0, 0)))
            croot.location = Vector((CW0.x - pr.x, CW0.y - pr.y, 0))
            calf_lying_pose(C, k)
            if 43.2 < t < 45.2:   # wobble while rising
                wob = math.sin(t * 16) * 4.0 * max(0.0, 1 - abs(t - 44.2) / 1.0)
                bend_fixed(ca, 'Spine1', wob, axis=tuple((ca.matrix_world.to_3x3().inverted() @ DIR).normalized()))
            croot.location.z = 0; ground_snap([C['skin']], croot, -0.02)
        else:
            croot.rotation_euler = (0, 0, rot_to(Vector((-1, 0, 0)), DIR))
            bpy.context.view_layer.update()
            calf_place(C, CW0 + DIR * dm)
        bpy.context.view_layer.update()
        cp = ca.matrix_world @ ca.pose.bones[C['pel']].head
        # camera: low, close on calf, follows
        u = (t - 40.07) / 7.93
        tgt = cp + Vector((-0.2, 0.9, lerp(0.75, 1.1, eio(u))))
        if t > 45.3: tgt = tgt + DIR * 0.4
        cam = tgt + Vector((lerp(-1.4, 0.8, eio(u)), lerp(-6.4, -7.4, eio(u)), lerp(-0.1, 0.25, u)))
        look(c, cam + shake(f, 0.008, 9, 0.35), tgt)
        c.data.lens = 34
        c.data.dof.use_dof = True; c.data.dof.focus_distance = (cp - cam).length; c.data.dof.aperture_fstop = 2.8
        trk('calf', f, cp + Vector((0, 0, 0.55))); trk('mom', f, bone_mat(arm, 'spine_03').translation)
    UPD = upd


# ---------------- S08: sunset silhouette, womb glow -> calf beside, CTA ----------------
def sh_end():
    global UPD
    PHI = 91.0
    E = savanna(PHI, 3.0, hstr=0.8, sstr=3.0, bed=(0, 9, 60, 7), dens=2.0,
                trees=[(-14, 55, 1.3, 0.4), (22, 62, 1.1, 2.0)])
    for o in bpy.data.objects:
        if o.type == 'LIGHT' and o is not E['sun']: o.data.energy *= 0.15
    E['sun'].data.energy *= 0.7
    M = mother(); arm = M['arm']; walk = find_action('Walk')
    spdm = walk_speed(arm, walk) * MOM_SC
    SLOW = 3.6    # emotional slow-motion
    nla(arm, walk, start=-10, repeat=12, scale=SLOW)
    DIR = Vector((-1, 0, 0))
    mrot = rot_to(Vector((0, -1, 0)), DIR)
    xr = link(bpy.data.objects.new('xr', None)); xr.scale = (1.0, 1.3, 0.95)
    amt = xray_skin(M['mat'], xr, 0.72, 0.755)
    W, WL = womb('womb', (0, 0, 0), (0.46, 0.7, 0.5), 0.04, 0.5, 26.0, (0.8, 0.2, 0.14))
    F = fetus_actor(0.46)
    C = calf_actor(1.0); ca = C['arm']; croot = C['root']
    fC = int(53.4 * 25) - G0
    trc = ca.animation_data_create().nla_tracks.new()
    sc_ = trc.strips.new('cw', fC - 40, C['act']); sc_.action_frame_start = 81; sc_.action_frame_end = 161
    sc_.scale = max(0.5, min(4.0, C['spd'] / (spdm / SLOW))); sc_.repeat = 4
    c = camera(50)
    M0 = Vector((3.0, 0, 0))

    def upd(f):
        t = (G0 + f) / 25.0
        dm = (f + 10) * spdm / SLOW
        mroot = M['root']; mroot.location = M0 + DIR * dm; mroot.rotation_euler = (0, 0, mrot)
        bpy.context.view_layer.update()
        bc = bone_mat(arm, 'belly_80').translation; sp = bone_mat(arm, 'spine_02').translation
        cen = Vector((bc.x * 0.5 + sp.x * 0.5, bc.y * 0.0 + sp.y * 0.0 + mroot.location.y, bc.z * 0.55 + sp.z * 0.45))
        # camera: side, low, tracking (camera on -Y side looking +Y, sun behind subjects)
        u = (t - 48.0) / 12.0
        tgt = Vector((cen.x - lerp(0.0, 0.6, eio((t - 53.0) / 3.0)), 0.0, lerp(1.7, 1.25, eio((t - 53.0) / 3.0))))
        cam = tgt + Vector((lerp(0.8, -0.6, u), -lerp(9.0, 10.5, eio(u)), lerp(-0.35, -0.15, u)))
        look(c, cam + shake(f, 0.006, 10, 0.25), tgt)
        hd = Vector((cam.x - cen.x, cam.y - cen.y, 0)).normalized()
        xr.location = cen + hd * 0.42 + Vector((0, 0, -0.05))
        W.location = cen; WL.location = cen + hd * 0.25 + Vector((0, 0, 0.1))
        k = 1.0 - eio((t - 53.4) / 1.2)
        amt.outputs[0].default_value = max(0.001, k)
        W.hide_render = k < 0.02; F['root'].hide_render = False
        for o in F['objs']: o.hide_render = (k < 0.02) or (o.type == 'MESH' and o.name.startswith('Icosphere'))
        WL.data.energy = 26.0 * k
        place_center(F, cen + Vector((0, 0.0, -0.02)), (0, 0, mrot + math.radians(6 * math.sin(t))), 0.46)
        # calf beside mother (camera side), enters walking
        croot.rotation_euler = (0, 0, rot_to(Vector((-1, 0, 0)), DIR))
        bpy.context.view_layer.update()
        R = croot.matrix_world.to_3x3()
        ent = eio((t - 53.0) / 2.2)
        calf_place(C, (cen.x - 1.0 + (1 - ent) * 3.2, -1.35))
        for o in C['meshes']: o.hide_render = t < 52.6
        c.data.lens = 44
        c.data.dof.use_dof = True; c.data.dof.focus_distance = (tgt - cam).length; c.data.dof.aperture_fstop = 4.0
        trk('womb', f, cen); trk('mom', f, sp)
        if True: trk('calf', f, ca.matrix_world @ ca.pose.bones[C['pel']].head)
    UPD = upd


BUILD = {k: globals().get(v) for k, v in {'S01': 'sh_hook', 'S02': 'sh_compare', 'S03': 'sh_brain', 'S04': 'sh_heart', 'S05': 'sh_placenta',
         'S06': 'sh_wall', 'S07': 'sh_birth', 'S08': 'sh_end'}.items()}
BUILD[SID]()


def render_frame(f):
    S.frame_set(f); UPD(f)
    S.render.filepath = f'{OUT}/{SID}_{f:04d}.jpg'
    bpy.ops.render.render(write_still=True)


if os.environ.get("DBG"): exec(open(os.environ["DBG"]).read())
if MODE == "still":
    for fr in ([FRAME] if FRAME else [1, NF // 2, NF]):
        render_frame(fr)
elif MODE == 'anim':
    f0 = int(os.environ.get('FR0', 1)); f1 = int(os.environ.get('FR1', NF))
    for fr in range(f0, f1 + 1, int(os.environ.get('FSTEP', '1'))):
        render_frame(fr)
elif MODE == 'track':
    for fr in range(1, NF + 1):
        S.frame_set(fr); UPD(fr)
    json.dump(TRACK, open(f'{OUT}/track_{SID}.json', 'w'))
print('PLDONE')
