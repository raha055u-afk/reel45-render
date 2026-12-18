import bpy, sys, os, math, json, random
import numpy as np
from mathutils import Vector, Euler, Matrix, Quaternion

argv = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = argv[0], argv[1], float(argv[2]), int(argv[3])
FRAME = int(argv[4]) if len(argv) > 4 else None
A = os.environ.get('ASSETS', '/home/user/reel65/assets')
OUT = os.environ.get('OUT', f'/home/user/reel65/build/st')
LOW = bool(os.environ.get('LOWMEM'))
SHOTS = {'T1': (0, 10), 'T2': (0, 10), 'S01': (0, 75), 'S02': (75, 140), 'S03': (140, 190), 'S04': (190, 235), 'S05': (235, 352), 'S06': (352, 392), 'S07': (392, 465), 'S08': (465, 535), 'S09': (535, 578), 'S10': (578, 648), 'S11': (648, 750), 'S12': (750, 848), 'S13': (848, 885), 'S14': (885, 1015), 'S15': (1015, 1080), 'S16': (1080, 1182), 'S17': (1182, 1284), 'S18': (1284, 1330), 'S19': (1330, 1405), 'S20': (1405, 1485), 'S21': (1485, 1532), 'S22': (1532, 1588), 'S23': (1588, 1627), 'S24': (1627, 1690), 'S25': (1690, 1812), 'S26': (1812, 1872), 'S26B': (1872, 1932), 'S27': (1932, 2040), 'S28': (2040, 2098), 'S29': (2098, 2188), 'S30': (2188, 2362), 'S31': (2362, 2448), 'T0': (0, 10), 'T3': (0, 10)}
G0, G1 = SHOTS[SID]
NF = G1 - G0
os.makedirs(OUT, exist_ok=True)
random.seed(7)

# ---------------------------------------------------------------- basics
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.render.engine = 'CYCLES'
S.cycles.device = 'CPU'
S.cycles.samples = SPP
S.cycles.use_adaptive_sampling = True
S.cycles.adaptive_threshold = 0.03
S.cycles.light_sampling_threshold = 0.05
S.cycles.use_denoising = True
S.cycles.denoiser = 'OPENIMAGEDENOISE'
S.cycles.max_bounces = 6
S.cycles.diffuse_bounces = 3
S.cycles.glossy_bounces = 3
S.cycles.transmission_bounces = 6
S.cycles.transparent_max_bounces = 24
S.cycles.volume_bounces = 1
S.cycles.caustics_reflective = False
S.cycles.caustics_refractive = False
S.render.resolution_x = int(1080 * RES)
S.render.resolution_y = int(1920 * RES)
S.render.resolution_percentage = 100
S.render.image_settings.file_format = 'JPEG'
S.render.image_settings.quality = 93
S.view_settings.view_transform = 'AgX'
try:
    S.view_settings.look = 'AgX - Medium High Contrast'
except Exception:
    pass
S.render.use_persistent_data = True
S.render.use_motion_blur = bool(int(os.environ.get('MBLUR', '1')))
S.render.motion_blur_shutter = float(os.environ.get('SHUTTER', '0.5'))
S.view_settings.exposure = float(os.environ.get('EXPO', '0'))
S.cycles.use_auto_tile = False
S.cycles.volume_step_rate = float(os.environ.get('VSR', '4.0'))
S.cycles.volume_max_steps = 256


def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def ease(t): t = clamp(t); return t * t * (3 - 2 * t)
def eio(t): t = clamp(t); return 0.5 - 0.5 * math.cos(math.pi * t)
def lerp(a, b, t): return a + (b - a) * t
def V(*a): return Vector(a)
def lv(a, b, t): return Vector(a).lerp(Vector(b), t)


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


# ---------------------------------------------------------------- mesh helpers

# ======================================================================= common
UPD = None
TRACK = {}


def proj(p):
    from bpy_extras.object_utils import world_to_camera_view
    co = world_to_camera_view(S, S.camera, Vector(p))
    return [round(co.x * 1080, 1), round((1 - co.y) * 1920, 1), round(co.z, 3)]


def trk(key, f, p):
    v = proj(p); P = Vector(p)
    if 0.95 < P.length < 1.08 and 'Cam' in bpy.data.objects:   # on the globe: hide when on far side
        cam = S.camera.matrix_world.translation if S.camera else bpy.data.objects['Cam'].location
        if (Vector(cam) - P).dot(P.normalized()) < 0.02: v[2] = -abs(v[2])
    TRACK.setdefault(key, {})[f] = v


def setv(name, v, mats=None):
    for m in (mats or bpy.data.materials):
        if m.node_tree and name in m.node_tree.nodes:
            m.node_tree.nodes[name].outputs[0].default_value = v


def slerp(a, b, t):
    a = Vector(a).normalized(); b = Vector(b).normalized()
    d = max(-1.0, min(1.0, a.dot(b))); om = math.acos(d)
    if om < 1e-5: return a
    return (a * math.sin((1 - t) * om) + b * math.sin(t * om)) / math.sin(om)


def curve_obj(name, pts, bevel, mat, cyclic=False, kind='POLY', sides=8):
    """tube mesh along pts with UV u = arc-length param 0..1 (for flow dashes)"""
    P = [Vector(p) for p in pts]
    if cyclic: P = P + [P[0]]
    n = len(P)
    L = [0.0]
    for k in range(1, n): L.append(L[-1] + (P[k] - P[k - 1]).length)
    tot = L[-1] or 1.0
    T = []
    for k in range(n):
        a = P[max(k - 1, 0)]; b = P[min(k + 1, n - 1)]; T.append((b - a).normalized())
    ref = Vector((0, 0, 1)) if abs(T[0].z) < 0.9 else Vector((1, 0, 0))
    N = T[0].cross(ref).normalized()
    verts = []; uvs = []
    for k in range(n):
        if k > 0:
            N = (N - T[k] * N.dot(T[k])).normalized()
        B = T[k].cross(N)
        for s_ in range(sides):
            a = math.tau * s_ / sides
            verts.append(P[k] + (N * math.cos(a) + B * math.sin(a)) * bevel)
    faces = []
    for k in range(n - 1):
        for s_ in range(sides):
            a = k * sides + s_; b = k * sides + (s_ + 1) % sides
            faces.append((a, b, b + sides, a + sides))
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in verts], [], faces)
    uv = me.uv_layers.new(name='UVMap')
    for poly in me.polygons:
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index
            uv.data[li].uv = (L[vi // sides] / tot, (vi % sides) / sides)
    for poly in me.polygons: poly.use_smooth = True
    ob = link(bpy.data.objects.new(name, me)); ob.data.materials.append(mat)
    return ob


def glow_mat(name, col, strength, alpha_name=None):
    m, nt = mat_new(name)
    e = nt.new('ShaderNodeEmission', i_Color=(*col, 1), i_Strength=strength)
    o = nt.new('ShaderNodeOutputMaterial')
    if alpha_name:
        av = nt.new('ShaderNodeValue', name=alpha_name); av.outputs[0].default_value = 0.0
        tr = nt.new('ShaderNodeBsdfTransparent')
        mx = nt.new('ShaderNodeMixShader'); nt.ln(av, mx); nt.ln(tr, mx, 0, 1); nt.ln(e, mx, 0, 2); nt.ln(mx, o)
        m.blend_method = 'BLEND'
    else:
        nt.ln(e, o)
    return m


def flow_mat(name, col, strength, speed_name, alpha_name):
    """emissive tube with moving dashes along curve length (uses Generated x of curve = param)"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sep.inputs[0])
    sep2 = sep
    ph = nt.new('ShaderNodeValue', name=speed_name); ph.outputs[0].default_value = 0.0
    sub = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.l.new(sep2.outputs[0], sub.inputs[0]); nt.ln(ph, sub, 0, 1)
    mul = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=3.0); nt.ln(sub, mul)
    fr = nt.new('ShaderNodeMath', operation='FRACT'); nt.ln(mul, fr)
    pw = nt.new('ShaderNodeMath', operation='POWER', i_1=3.0); nt.ln(fr, pw)
    av = nt.new('ShaderNodeValue', name=alpha_name); av.outputs[0].default_value = 0.0
    a2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(pw, a2); nt.ln(av, a2, 0, 1)
    e = nt.new('ShaderNodeEmission', i_Color=(*col, 1), i_Strength=strength)
    tr = nt.new('ShaderNodeBsdfTransparent')
    mx = nt.new('ShaderNodeMixShader'); nt.ln(a2, mx); nt.ln(tr, mx, 0, 1); nt.ln(e, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    m.blend_method = 'BLEND'
    return m



# ======================================================================= reel59 helpers
TRANSP = set()
NOEMIS = ('NOEM',)


def import_gltf(path, loc=(0, 0, 0), rot=(0, 0, 0), scale=1.0, name='imp'):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    root = link(bpy.data.objects.new(name, None))
    for o in new:
        if o.parent is None: o.parent = root
    root.location = Vector(loc); root.rotation_euler = Euler([math.radians(a) for a in rot]); root.scale = (scale,) * 3
    root['kids'] = len(new)
    return root


def kids(root):
    return [o for o in bpy.data.objects if o.type == 'MESH' and _is_desc(o, root)]


def _is_desc(o, root):
    p = o.parent
    while p is not None:
        if p == root: return True
        p = p.parent
    return False


def world_verts(obs):
    bpy.context.view_layer.update()
    out = []
    for o in obs:
        me = o.data; n = len(me.vertices)
        if n == 0: continue
        co = np.zeros(n * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        M = np.array(o.matrix_world)
        out.append(co @ M[:3, :3].T + M[:3, 3])
    return np.concatenate(out) if out else np.zeros((0, 3))


def bbox(obs):
    v = world_verts(obs); return Vector(v.min(0)), Vector(v.max(0))


def tex_mat(name, tname, scale=1.0, tint=None, rough_mul=1.0, nrm=1.0, disp=0.0, sat=1.0, val=1.0):
    """box-projected PBR material from polyhaven 1k maps (no UVs needed)"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord'); mp = nt.new('ShaderNodeMapping', i_Scale=(scale, scale, scale))
    nt.l.new(tc.outputs['Object'], mp.inputs['Vector'])
    def T(kind, nc):
        t = nt.new('ShaderNodeTexImage'); t.image = img(f'{A}/tex/{tname}_{kind}.jpg', nc); t.projection = 'BOX'; t.projection_blend = 0.25
        nt.ln(mp, t); return t
    p = nt.new('ShaderNodeBsdfPrincipled')
    d = T('Diffuse', False)
    hs = nt.new('ShaderNodeHueSaturation', i_Saturation=sat, i_Value=val); nt.l.new(d.outputs[0], hs.inputs['Color'])
    col = hs.outputs[0]
    if tint:
        mx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(col, mx.inputs[6]); mx.inputs[7].default_value = (*tint, 1); col = mx.outputs[2]
    nt.l.new(col, p.inputs['Base Color'])
    r = T('Rough', True); rm = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=rough_mul); nt.l.new(r.outputs[0], rm.inputs[0]); nt.ln(rm, p, 0, 'Roughness')
    n = T('nor_gl', True); nm = nt.new('ShaderNodeNormalMap', i_Strength=nrm); nt.l.new(n.outputs[0], nm.inputs['Color']); nt.ln(nm, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def box(name, size, loc, mat=None, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc); ob = bpy.context.object; ob.name = name
    ob.scale = size; bpy.ops.object.transform_apply(scale=True)
    if bevel:
        md = ob.modifiers.new('bv', 'BEVEL'); md.width = bevel; md.segments = 2
    if mat: ob.data.materials.append(mat)
    return ob


def plane(name, sx, sy, loc, rot=(0, 0, 0), mat=None):
    bpy.ops.mesh.primitive_plane_add(size=1, location=loc, rotation=[math.radians(a) for a in rot]); ob = bpy.context.object
    ob.name = name; ob.scale = (sx, sy, 1); bpy.ops.object.transform_apply(scale=True)
    if mat: ob.data.materials.append(mat)
    return ob


def cyl(name, r, h, loc, mat=None, verts=48, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=h, location=loc, rotation=[math.radians(a) for a in rot])
    ob = bpy.context.object; ob.name = name
    for p in ob.data.polygons: p.use_smooth = len(p.vertices) == 4
    if mat: ob.data.materials.append(mat)
    return ob


def sph(name, r, loc, mat=None, sub=3):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=r, location=loc); ob = bpy.context.object; ob.name = name
    for p in ob.data.polygons: p.use_smooth = True
    if mat: ob.data.materials.append(mat)
    return ob


def lathe(name, prof, seg=64, mat=None, cap_bot=True, cap_top=False, a0=0.0, a1=math.tau):
    """revolve profile [(r,z),...] around Z. partial angle -> cutaway"""
    full = abs(a1 - a0 - math.tau) < 1e-6
    ns = seg if full else seg + 1
    verts = []
    for i in range(ns):
        a = a0 + (a1 - a0) * i / seg
        for r, z in prof: verts.append((r * math.cos(a), r * math.sin(a), z))
    n = len(prof); faces = []
    for i in range(seg):
        i2 = (i + 1) % ns if full else i + 1
        for j in range(n - 1):
            faces.append((i * n + j, i2 * n + j, i2 * n + j + 1, i * n + j + 1))
    if cap_bot and full:
        c = len(verts); verts.append((0, 0, prof[0][1]))
        for i in range(seg): faces.append((c, ((i + 1) % ns) * n, i * n))
    if cap_top and full:
        c = len(verts); verts.append((0, 0, prof[-1][1]))
        for i in range(seg): faces.append((c, i * n + n - 1, ((i + 1) % ns) * n + n - 1))
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
    for p in me.polygons: p.use_smooth = True
    ob = link(bpy.data.objects.new(name, me))
    if mat: ob.data.materials.append(mat)
    return ob


def glass_mat(name='glass', col=(1, 1, 1), rough=0.02, ior=1.45):
    m, nt = mat_new(name)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=rough, i_IOR=ior)
    p.inputs['Base Color'].default_value = (*col, 1); p.inputs['Transmission Weight'].default_value = 1.0
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def liquid_mat(name, col, dens=6.0, ior=1.40, emit=0.0, ecol=None):
    """clear coloured liquid: transmission surface + absorption volume (deep colour in thick parts)"""
    m, nt = mat_new(name)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.0, i_IOR=ior)
    p.inputs['Base Color'].default_value = (*col, 1); p.inputs['Transmission Weight'].default_value = 1.0
    if emit:
        p.inputs['Emission Color'].default_value = (*(ecol or col), 1); p.inputs['Emission Strength'].default_value = emit
    va = nt.new('ShaderNodeVolumeAbsorption', i_Density=dens); va.inputs['Color'].default_value = (*col, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o); nt.ln(va, o, 0, 'Volume')
    return m


def bottle(name, loc, fill=0.75, liq=None, h=0.22, r=0.036, scale=1.0):
    """glass bottle with liquid inside"""
    prof = [(r * 0.92, 0.0), (r, 0.006), (r, h * 0.58), (r * 0.9, h * 0.68), (r * 0.45, h * 0.8), (r * 0.36, h * 0.86), (r * 0.36, h * 0.97), (r * 0.42, h * 0.985), (r * 0.42, h)]
    g = lathe(name, prof, 64, glass_mat(name + '_glass', (0.94, 0.98, 1.0)))
    md = g.modifiers.new('sol', 'SOLIDIFY'); md.thickness = 0.0025; md.offset = -1
    rr = r - 0.0035; fz = h * 0.58 * fill / 0.75
    lq = None
    if liq:
        lp = [(rr * 0.9, 0.004), (rr, 0.008), (rr, min(fz, h * 0.58))]
        if fz > h * 0.58:
            lp += [(rr * 0.9 - (fz - h * 0.58) * 0.6, fz)]
        lq = lathe(name + '_liq', lp, 64, liq, cap_bot=True, cap_top=True)
        lq.parent = g
    g.location = Vector(loc); g.scale = (scale,) * 3
    return g, lq


def flame_obj(name, loc, size=0.012, strength=40.0, col=(1.0, 0.55, 0.18)):
    m, nt = mat_new(name)
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.35)
    rp = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=1.0, i_3=1.0, i_4=0.0); nt.l.new(lw.outputs['Facing'], rp.inputs[0])
    sv = nt.new('ShaderNodeValue', name=name + 'k'); sv.outputs[0].default_value = 1.0
    st = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=strength); nt.ln(rp, st); 
    st2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(st, st2); nt.ln(sv, st2, 0, 1)
    e = nt.new('ShaderNodeEmission'); e.inputs['Color'].default_value = (*col, 1); nt.ln(st2, e, 0, 'Strength')
    tr = nt.new('ShaderNodeBsdfTransparent')
    pw = nt.new('ShaderNodeMath', operation='POWER', i_1=0.6); nt.ln(rp, pw)
    mx = nt.new('ShaderNodeMixShader'); nt.ln(pw, mx); nt.ln(tr, mx, 0, 1); nt.ln(e, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    m.blend_method = 'BLEND'
    f = sph(name, size, loc, m, 3); f.scale = (0.55, 0.55, 1.6)
    f.visible_shadow = False
    return f


def point(name, loc, w, col=(1, 1, 1), r=0.02):
    l = bpy.data.lights.new(name, 'POINT'); l.energy = w; l.color = col; l.shadow_soft_size = r
    o = link(bpy.data.objects.new(name, l)); o.location = loc
    return o


def area(name, loc, tgt, w, col=(1, 1, 1), size=1.0, shape='DISK'):
    l = bpy.data.lights.new(name, 'AREA'); l.energy = w; l.color = col; l.size = size; l.shape = shape
    o = link(bpy.data.objects.new(name, l)); o.location = Vector(loc)
    o.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return o


def spot(name, loc, tgt, w, col=(1, 1, 1), ang=40, blend=0.5, r=0.05):
    l = bpy.data.lights.new(name, 'SPOT'); l.energy = w; l.color = col; l.spot_size = math.radians(ang); l.spot_blend = blend; l.shadow_soft_size = r
    o = link(bpy.data.objects.new(name, l)); o.location = Vector(loc)
    o.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return o


def dof(c, tgt_dist, fstop=2.8):
    c.data.dof.use_dof = True; c.data.dof.focus_distance = tgt_dist; c.data.dof.aperture_fstop = fstop


def shadow_catcher(name, sx, sy, loc=(0, 0, 0)):
    p = plane(name, sx, sy, loc, mat=principled_mat(name + 'm', (0.5, 0.5, 0.5), 0.6))
    p.is_shadow_catcher = True
    return p


def world_hdr(name, strength=1.0, rot=0.0, cam_col=None, cam_strength=1.0):
    w = world_hdri(name, strength, math.radians(rot))
    if cam_col is not None:
        nt = NT(w); o = [n for n in nt.n if n.type == 'OUTPUT_WORLD'][0]
        src = o.inputs['Surface'].links[0].from_socket
        lp = nt.new('ShaderNodeLightPath'); cb = nt.new('ShaderNodeBackground', i_Strength=cam_strength); cb.inputs[0].default_value = (*cam_col, 1)
        mx = nt.new('ShaderNodeMixShader'); nt.l.new(lp.outputs['Is Camera Ray'], mx.inputs[0]); nt.l.new(src, mx.inputs[1]); nt.ln(cb, mx, 0, 2)
        nt.l.new(mx.outputs[0], o.inputs['Surface'])
    return w


def recolor(root, col, hue_keep=False, rough=None, hue=None):
    """multiply base colour of all imported materials"""
    for o in kids(root):
        for i, ms in enumerate(o.material_slots):
            m = ms.material
            if not m or m.get('rc'): continue
            m = m.copy(); m['rc'] = 1; ms.material = m
            nt = NT(m)
            p = [n for n in nt.n if n.type == 'BSDF_PRINCIPLED']
            if not p: continue
            p = p[0]; bc = p.inputs['Base Color']
            if bc.links:
                src = bc.links[0].from_socket
                if hue is not None:
                    hs = nt.new('ShaderNodeHueSaturation', i_Hue=hue, i_Saturation=1.15, i_Value=1.1); nt.l.new(src, hs.inputs['Color']); nt.l.new(hs.outputs[0], bc)
                else:
                    hs = nt.new('ShaderNodeHueSaturation', i_Saturation=0.0); nt.l.new(src, hs.inputs['Color'])
                    mx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(hs.outputs[0], mx.inputs[6]); mx.inputs[7].default_value = (*col, 1)
                    nt.l.new(mx.outputs[2], bc)
            else:
                bc.default_value = (*col, 1)
            if rough is not None and not p.inputs['Roughness'].links: p.inputs['Roughness'].default_value = rough


def set_em(mname, s):
    m = bpy.data.materials.get(mname)
    if not m: return
    for n in m.node_tree.nodes:
        if n.type == 'EMISSION': n.inputs['Strength'].default_value = s


def cam_bg(col=(0.004, 0.007, 0.016)):
    w = S.world; nt = NT(w); o = [n for n in nt.n if n.type == 'OUTPUT_WORLD'][0]
    src = o.inputs['Surface'].links[0].from_socket
    lp = nt.new('ShaderNodeLightPath'); cb = nt.new('ShaderNodeBackground', i_Strength=1.0); cb.inputs[0].default_value = (*col, 1)
    mx = nt.new('ShaderNodeMixShader'); nt.l.new(lp.outputs['Is Camera Ray'], mx.inputs[0]); nt.l.new(src, mx.inputs[1]); nt.ln(cb, mx, 0, 2)
    nt.l.new(mx.outputs[0], o.inputs['Surface'])

# ======================================================================= fully-3D environments (no photo plates)
from mathutils import noise as mnoise
SKY = {}


def sky_world(elev=5.0, rot=245.0, strength=1.0, air=1.0, dust=0.9, ozone=3.0, alt=200, tint=(1.0, 0.9, 0.8), name='W'):
    w = bpy.data.worlds.new(name); S.world = w; w.use_nodes = True
    nt = NT(w); bg = nt.n['Background']
    sk = nt.new('ShaderNodeTexSky'); sk.sky_type = 'NISHITA'
    sk.sun_elevation = math.radians(elev); sk.sun_rotation = math.radians(rot)
    sk.air_density = air; sk.dust_density = dust; sk.ozone_density = ozone; sk.altitude = alt
    sk.sun_disc = True; sk.sun_size = math.radians(1.2); sk.sun_intensity = 0.35
    tn = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); tn.inputs[7].default_value = (*tint, 1)
    nt.l.new(sk.outputs[0], tn.inputs[6]); nt.l.new(tn.outputs[2], bg.inputs[0])
    bg.inputs[1].default_value = strength
    SKY.update(node=sk, bg=bg, elev=elev, rot=rot)
    w.cycles.sampling_method = 'MANUAL'; w.cycles.sample_map_resolution = 1024
    return w


def sun_dir_vec(elev, rot):
    e = math.radians(elev); r = math.radians(rot)
    return Vector((math.sin(r) * math.cos(e), math.cos(r) * math.cos(e), math.sin(e)))


def sun_lamp(elev, rot, strength=4.0, col=(1.0, 0.72, 0.45), angle=0.6):
    l = bpy.data.lights.new('Sun', 'SUN'); l.energy = strength; l.color = col; l.angle = math.radians(angle)
    o = link(bpy.data.objects.new('Sun', l))
    o.rotation_euler = (-sun_dir_vec(elev, rot)).to_track_quat('-Z', 'Y').to_euler()
    return o


def _disp(ob, scale, strength, depth=2, seed=0):
    tx = bpy.data.textures.new(f'cl{scale}', 'CLOUDS'); tx.noise_scale = scale; tx.noise_depth = depth; tx.noise_basis = 'ORIGINAL_PERLIN'
    md = ob.modifiers.new(f'd{scale}', 'DISPLACE'); md.texture = tx; md.strength = strength; md.texture_coords = 'GLOBAL'; md.mid_level = 0.55
    return md


def sky_cloud_mat(haze_col=(0.98, 0.78, 0.62), k=1 / 26000.0):
    m, nt = mat_new('NOEM_cloud')
    ao = nt.new('ShaderNodeAmbientOcclusion', i_Distance=160.0); ao.samples = 8
    pw = nt.new('ShaderNodeMath', operation='POWER', i_1=1.6); nt.l.new(ao.outputs['AO'], pw.inputs[0])
    mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(pw, mx); mx.inputs[6].default_value = (0.52, 0.57, 0.68, 1); mx.inputs[7].default_value = (1.0, 0.99, 0.97, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=1.0); nt.l.new(mx.outputs[2], p.inputs['Base Color'])
    p.inputs['Subsurface Weight'].default_value = 0.15; p.inputs['Subsurface Scale'].default_value = 12.0
    p.inputs['Specular IOR Level'].default_value = 0.0
    tc = nt.new('ShaderNodeTexCoord'); nz = nt.new('ShaderNodeTexNoise', i_Scale=0.06, i_Detail=10.0, i_Roughness=0.62)
    nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    bp = nt.new('ShaderNodeBump', i_Strength=0.55, i_Distance=6.0); nt.l.new(nz.outputs[0], bp.inputs['Height']); nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    add_haze(m, haze_col, k, 1.0)
    return m


def cloud_deck(z=-900.0, cx=0.0, cy=0.0, haze_col=(0.98, 0.78, 0.62), hk=1 / 26000.0):
    m = sky_cloud_mat(haze_col, hk)
    res = 520 if not LOW else 200
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=res, y_subdivisions=res, size=14000, location=(cx, cy, z))
    near = bpy.context.object; near.name = 'clouds_near'
    _disp(near, 700, 420); _disp(near, 180, 150); _disp(near, 45, 40, 3); _disp(near, 12, 8, 2)
    near.data.materials.append(m)
    for p in near.data.polygons: p.use_smooth = True
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=260, y_subdivisions=260, size=140000, location=(cx, cy, z - 60))
    far = bpy.context.object; far.name = 'clouds_far'
    _disp(far, 900, 380); _disp(far, 260, 120)
    far.data.materials.append(m)
    for p in far.data.polygons: p.use_smooth = True
    for o in (near, far): o.visible_shadow = True
    return near, far


# ----------------------------------------------------------------------- refinery (S04 background)
def refinery_bg(seed=4):
    rnd = random.Random(seed)
    conc = tex_mat('rconc', 'concrete_floor_worn_001', 0.08, tint=(0.1, 0.095, 0.095), rough_mul=1.3)
    g = plane('rground', 6000, 6000, (0, 0, -0.02), mat=conc)
    stl = principled_mat('rsteel', (0.2, 0.2, 0.21), 0.42, 0.85)
    dk = principled_mat('rdark', (0.12, 0.12, 0.13), 0.55, 0.7)
    tankm = principled_mat('rtank', (0.3, 0.3, 0.29), 0.5, 0.3)
    lamp = glow_mat('NOEM_sodium', (1.0, 0.58, 0.22), 28.0)
    whl = glow_mat('NOEM_whl', (1.0, 0.92, 0.8), 22.0)
    lamps = []
    # distillation columns / reactors (clustered)
    for k in range(60):
        x = rnd.uniform(-260, 260); y = rnd.uniform(45, 520)
        if abs(x) < 25 and y < 70: continue
        r = rnd.uniform(1.2, 3.4); h = rnd.uniform(18, 58)
        cyl(f'rc{k}', r, h, (x, y, h / 2), stl if k % 3 else dk, 20)
        lathe(f'rcd{k}', [(r, h), (r * 0.6, h + r * 0.5), (0.01, h + r * 0.7)], 16, stl, cap_bot=False).location = (x, y, 0)
        for z in np.arange(6, h, rnd.uniform(5, 8)):
            lathe(f'rpl{k}_{z:.0f}', [(r, z), (r + 1.2, z), (r + 1.2, z + 0.15)], 16, dk, cap_bot=False).location = (x, y, 0)
            for q in range(3):
                a = rnd.uniform(0, math.tau); lamps.append(((x + (r + 1.1) * math.cos(a), y + (r + 1.1) * math.sin(a), z + 0.8), lamp))
        if rnd.random() < 0.4: lamps.append(((x, y, h + r * 0.8), glow_mat('NOEM_red', (1, 0.05, 0.02), 30.0)))
    # storage tanks
    for k in range(22):
        x = rnd.choice((-1, 1)) * rnd.uniform(120, 420); y = rnd.uniform(150, 700)
        r = rnd.uniform(10, 22); h = rnd.uniform(10, 16)
        cyl(f'rt{k}', r, h, (x, y, h / 2), tankm, 48)
        for q in range(4):
            a = q * math.pi / 2 + 0.3; lamps.append(((x + r * math.cos(a), y + r * math.sin(a), h + 0.5), whl))
    # pipe racks (long lattice with pipes)
    for k in range(10):
        x0 = rnd.uniform(-250, 150); y = rnd.uniform(60, 400); L = rnd.uniform(80, 200); z = rnd.uniform(6, 10)
        box(f'rk{k}', (L, 6, 0.4), (x0 + L / 2, y, z), dk)
        for q in range(int(L / 8)):
            box(f'rkp{k}_{q}', (0.4, 6, z), (x0 + q * 8, y, z / 2), dk)
            if q % 2 == 0: lamps.append(((x0 + q * 8, y - 3.2, z - 0.4), lamp))
        for p_ in range(5):
            cyl(f'rkpipe{k}_{p_}', 0.35, L, (x0 + L / 2, y - 2.4 + p_ * 1.2, z + 0.55), stl, 10, rot=(0, 90, 0))
    # flare stack
    fx, fy = -95, 330
    cyl('flare', 1.4, 92, (fx, fy, 46), dk, 16)
    fm = principled_mat('NOEM_flame', (1, 0.4, 0.05), 0.5, 0.0, emit=(1.0, 0.32, 0.03), es=4.0)
    fl = sph('flareflame', 2.4, (fx, fy, 95.5), fm, 3); fl.scale = (1, 1, 2.2); fl.visible_shadow = False
    point('flareL', (fx, fy, 100), 8.0e5, (1.0, 0.5, 0.15), 3.0)
    # lamp instances (shared mesh)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.35); proto = bpy.context.object; proto.name = 'lampproto'
    me = proto.data; bpy.data.objects.remove(proto)
    meshes = {}
    for i, (p, mm) in enumerate(lamps):
        if mm.name not in meshes:
            m2 = me.copy(); m2.materials.append(mm); meshes[mm.name] = m2
        o = link(bpy.data.objects.new(f'lp{i}', meshes[mm.name])); o.location = p
        o.visible_shadow = False
    # warm area glow from the plant onto the column
    haze_all_k((0.16, 0.11, 0.12), 1 / 1100.0, exclude=('NOEM_flame', 'NOEM_sodium', 'NOEM_whl', 'NOEM_red'))
    return fl


def haze_all_k(col, k, exclude=()):
    for m in list(bpy.data.materials):
        if m.name.startswith(exclude) or not m.node_tree: continue
        if any(n.name == 'haze' for n in m.node_tree.nodes): continue
        add_haze(m, col, k, 1.0)


# ----------------------------------------------------------------------- airport apron (S09)
def apron_env():
    conc = tex_mat('aconc', 'concrete_floor_worn_001', 0.12, tint=(0.5, 0.5, 0.52), rough_mul=0.28, nrm=0.6)
    plane('aground', 4000, 4000, (0, 0, 0), mat=conc)
    yel = principled_mat('ayel', (0.85, 0.6, 0.05), 0.35, 0.0)
    for x0 in (-3.0, 3.0):
        pts = [(x0 + 18 * math.sin(u * 1.2), -120 + 240 * u, 0.012) for u in np.linspace(0, 1, 60)]
        o = curve_obj(f'taxi{x0}', pts, 0.13, yel, sides=6); o.scale.z = 0.08
    pts = [(-200 + 400 * u, -20 - 6 * math.sin(u * 3), 0.012) for u in np.linspace(0, 1, 80)]
    o = curve_obj('taxiX', pts, 0.13, yel, sides=6); o.scale.z = 0.08
    # terminal building with lit glass facade
    tm, nt = mat_new('NOEM_term')
    tc = nt.new('ShaderNodeTexCoord'); br = nt.new('ShaderNodeTexBrick', i_Scale=1.0)
    br.inputs['Mortar Size'].default_value = 0.08; br.inputs['Brick Width'].default_value = 4.0; br.inputs['Row Height'].default_value = 3.6
    br.inputs['Color1'].default_value = (1.0, 0.78, 0.48, 1); br.inputs['Color2'].default_value = (0.75, 0.62, 0.45, 1); br.inputs['Mortar'].default_value = (0.02, 0.02, 0.025, 1)
    nt.l.new(tc.outputs['Object'], br.inputs['Vector'])
    e = nt.new('ShaderNodeEmission', i_Strength=4.0); nt.l.new(br.outputs['Color'], e.inputs['Color'])
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.05, i_Metallic=0.6); p.inputs['Base Color'].default_value = (0.1, 0.12, 0.15, 1)
    ad = nt.new('ShaderNodeAddShader'); nt.ln(e, ad); nt.ln(p, ad, 0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(ad, o)
    box('terminal', (420, 30, 18), (40, 240, 9), tm)
    box('termroof', (440, 46, 2.5), (40, 236, 19.2), principled_mat('roofm', (0.55, 0.56, 0.58), 0.4, 0.8))
    for k in range(6):
        box(f'jet{k}', (3.5, 26, 3.5), (-120 + 60 * k, 214, 5.5), principled_mat('jetb', (0.6, 0.6, 0.62), 0.4, 0.6))
    # light masts
    lh = glow_mat('NOEM_mast', (1.0, 0.85, 0.6), 60.0)
    for k, (x, y) in enumerate(((-70, 60), (70, 40), (-160, 140), (170, 150), (0, 170))):
        cyl(f'mast{k}', 0.4, 32, (x, y, 16), principled_mat('mastm', (0.5, 0.5, 0.5), 0.5, 0.8), 10)
        hd = box(f'mhead{k}', (5, 1.2, 1.6), (x, y, 32), lh); hd.visible_shadow = False
        spot(f'mspot{k}', (x, y, 31), (x * 0.3, y * 0.3 - 20, 0), 1.6e5, (1.0, 0.82, 0.55), 70, 0.8, 1.0)
    # distant runway / taxi edge lights
    bl = glow_mat('NOEM_edge', (0.25, 0.45, 1.0), 40.0)
    for k in range(40):
        sph(f'edge{k}', 0.25, (-400 + 20 * k, 120, 0.4), bl, 1).visible_shadow = False
    haze_all_k((0.32, 0.36, 0.5), 1 / 1400.0, exclude=('NOEM_term', 'NOEM_mast', 'NOEM_edge'))

# ======================================================================= SMART MATERIALS (Substance-Painter-style layer stack, procedural in Cycles)
# Follows the substance-painter skill workflow: mesh-map masks (AO/cavity, curvature/edge) drive layered
# fills (dirt, dust, edge wear, roughness breakup, micro-normal), colour roles respected
# (base colour sRGB, data maps Non-Color), applied per texture set (= Blender material).
import re as _re, collections

SMART_SKIP = _re.compile(r'(NOEM|glass|liquid|cloud|haze|contrail|ice|water|kero|atf|fuel|flame|frost|sky|earth|globe|ocean|atm|land|arc|hud|text|label|lens|screen|glow|bulb|wick|dye|blue|smoke|steam|shadow_catch|vial|bottle_liq|india|atom|bond|mol|catal|sulf|h2|hydro|pin|marker|ring)', _re.I)
SMART_CLEANSET = set()

# preset per class: dirt amount, dust, edge wear, roughness variation, micro bump, AO distance, bevel radius
SMART_PRESETS = {
    'metal':    dict(dirt=0.55, dust=0.25, wear=0.55, rvar=0.30, bump=0.06, aod=0.35, bev=0.012),
    'painted':  dict(dirt=0.50, dust=0.30, wear=0.70, rvar=0.25, bump=0.05, aod=0.30, bev=0.010),
    'surface':  dict(dirt=0.45, dust=0.35, wear=0.00, rvar=0.20, bump=0.04, aod=0.50, bev=0.000),
    'prop':     dict(dirt=0.30, dust=0.18, wear=0.25, rvar=0.15, bump=0.03, aod=0.12, bev=0.006),
    'clean':    dict(dirt=0.12, dust=0.00, wear=0.00, rvar=0.10, bump=0.015, aod=0.60, bev=0.000),
    'army':     dict(dirt=0.70, dust=0.55, wear=0.45, rvar=0.30, bump=0.07, aod=0.40, bev=0.015),
    'industry': dict(dirt=0.70, dust=0.20, wear=0.45, rvar=0.35, bump=0.07, aod=2.50, bev=0.060),
}
SMART_SCALE = {}


def _src(nt, sock):
    return sock.links[0].from_socket if sock.links else None


def _val_or_link(nt, sock, node_in):
    s = _src(nt, sock)
    if s is not None: nt.l.new(s, node_in)
    else:
        dv = sock.default_value
        try: node_in.default_value = dv
        except Exception: node_in.default_value = dv[0] if hasattr(dv, '__len__') else dv


def smart_classify(m, p):
    n = m.name
    if m.get('sk'): return m['sk']
    if n in SMART_CLEANSET: return 'clean'
    if n.startswith('r') and SID == 'S04': return 'industry'
    met = p.inputs['Metallic'].default_value if not p.inputs['Metallic'].links else 0.5
    if _re.search(r'(conc|floor|ground|wall|road|apron|asph|tarmac|wood|plank)', n, _re.I): return 'surface'
    if met > 0.5: return 'metal'
    if p.inputs['Base Color'].links: return 'prop'   # already texture-painted (Poly Haven / Sketchfab PBR)
    return 'painted'


def smartify(m, kind=None):
    if not m.use_nodes or SMART_SKIP.search(m.name) or m.get('smart_done'): return False
    nt = NT(m)
    ps = [n for n in nt.n if n.type == 'BSDF_PRINCIPLED']
    if len(ps) != 1: return False
    p = ps[0]
    if p.inputs['Transmission Weight'].default_value > 0.3 or p.inputs['Alpha'].default_value < 0.99 or p.inputs['Alpha'].links: return False
    es = p.inputs['Emission Strength'].default_value
    ec = p.inputs['Emission Color'].default_value
    if (es > 0 and max(ec[:3]) > 0.01) or p.inputs['Emission Strength'].links: return False
    kind = kind or smart_classify(m, p)
    P = SMART_PRESETS[kind]
    seed = (sum(map(ord, m.name)) % 97) * 1.37
    tc = nt.new('ShaderNodeTexCoord')
    # ---- mesh-map masks ("baked" in-render): cavity (AO) + curvature (bevel normal vs true normal)
    ao = nt.new('ShaderNodeAmbientOcclusion', i_Distance=P['aod']); ao.samples = 6; ao.only_local = True
    cav = nt.new('ShaderNodeMapRange', i_1=0.35, i_2=0.95, i_3=1.0, i_4=0.0); nt.l.new(ao.outputs['AO'], cav.inputs[0])
    # grunge: two noise octaves in object space (triplanar-free, UV independent)
    off = nt.new('ShaderNodeVectorMath', operation='ADD'); nt.l.new(tc.outputs['Object'], off.inputs[0]); off.inputs[1].default_value = (seed, seed * 0.7, seed * 0.3)
    g1 = nt.new('ShaderNodeTexNoise', i_Scale=3.2, i_Detail=8.0, i_Roughness=0.62)
    nt.l.new(off.outputs[0], g1.inputs['Vector'])
    g2 = nt.new('ShaderNodeTexNoise', i_Scale=24.0, i_Detail=4.0, i_Roughness=0.7)
    nt.l.new(off.outputs[0], g2.inputs['Vector'])
    if kind == 'industry':
        g1.inputs['Scale'].default_value = 0.35; g2.inputs['Scale'].default_value = 3.0
    gr = nt.new('ShaderNodeMapRange', i_1=0.42, i_2=0.62); nt.l.new(g1.outputs['Fac'], gr.inputs[0])
    dirt = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.l.new(cav.outputs[0], dirt.inputs[0]); nt.l.new(gr.outputs[0], dirt.inputs[1])
    dirt2 = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=P['dirt'], i_2=0.0, use_clamp=True); nt.ln(dirt, dirt2)
    # dust: up-facing normals x fine grunge
    sxyz = nt.new('ShaderNodeSeparateXYZ'); nm_ = nt.new('ShaderNodeNewGeometry'); nt.l.new(nm_.outputs['Normal'], sxyz.inputs[0])
    up = nt.new('ShaderNodeMapRange', i_1=0.55, i_2=0.95); nt.l.new(sxyz.outputs['Z'], up.inputs[0])
    du = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(up, du); nt.l.new(g2.outputs['Fac'], du.inputs[1])
    dust = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=P['dust'], use_clamp=True); nt.ln(du, dust)
    # ---- base colour stack
    base = nt.new('ShaderNodeMix', data_type='RGBA'); base.inputs[0].default_value = 0.0
    _val_or_link(nt, p.inputs['Base Color'], base.inputs[6])
    cur = base.outputs[2]
    wear = None
    if P['wear'] > 0 and P['bev'] > 0:
        bv = nt.new('ShaderNodeBevel', i_Radius=P['bev']); bv.samples = 4
        dp = nt.new('ShaderNodeVectorMath', operation='DOT_PRODUCT'); nt.l.new(bv.outputs[0], dp.inputs[0]); nt.l.new(nm_.outputs['Normal'], dp.inputs[1])
        ed = nt.new('ShaderNodeMapRange', i_1=0.995, i_2=0.90); nt.l.new(dp.outputs['Value'], ed.inputs[0])
        g3 = nt.new('ShaderNodeMapRange', i_1=0.35, i_2=0.75); nt.l.new(g2.outputs['Fac'], g3.inputs[0])
        we = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(ed, we); nt.ln(g3, we, 0, 1)
        wear = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=P['wear'], use_clamp=True); nt.ln(we, wear)
        mw = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(wear, mw); nt.l.new(cur, mw.inputs[6]); mw.inputs[7].default_value = (0.62, 0.60, 0.57, 1)
        cur = mw.outputs[2]
    md = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); nt.ln(dirt2, md); nt.l.new(cur, md.inputs[6]); md.inputs[7].default_value = (0.32, 0.26, 0.20, 1)
    cur = md.outputs[2]
    ms = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(dust, ms); nt.l.new(cur, ms.inputs[6]); ms.inputs[7].default_value = (0.42, 0.39, 0.35, 1)
    nt.l.new(ms.outputs[2], p.inputs['Base Color'])
    # ---- roughness stack (Non-Color data)
    rb = nt.new('ShaderNodeMath', operation='ADD'); _val_or_link(nt, p.inputs['Roughness'], rb.inputs[0])
    rv = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=P['rvar'], i_2=-0.5 * P['rvar']); nt.l.new(g1.outputs['Fac'], rv.inputs[0]); nt.ln(rv, rb, 0, 1)
    r2 = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.35); nt.ln(dirt2, r2); nt.ln(rb, r2, 0, 2)
    r3 = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.4); nt.ln(dust, r3); nt.ln(r2, r3, 0, 2)
    rr = r3
    if wear is not None:
        r4 = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=-0.25); nt.ln(wear, r4); nt.ln(r3, r4, 0, 2); rr = r4
    rc = nt.new('ShaderNodeClamp', i_Min=0.03, i_Max=1.0); nt.ln(rr, rc)
    nt.ln(rc, p, 0, 'Roughness')
    if wear is not None and not p.inputs['Metallic'].links:
        mm = nt.new('ShaderNodeMath', operation='MAXIMUM'); mm.inputs[0].default_value = p.inputs['Metallic'].default_value; nt.ln(wear, mm, 0, 1)
        nt.ln(mm, p, 0, 'Metallic')
    # ---- micro-surface normal chained onto any existing normal map
    bp = nt.new('ShaderNodeBump', i_Strength=P['bump'], i_Distance=0.02 if kind != 'industry' else 0.2)
    hsum = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.6); nt.l.new(g2.outputs['Fac'], hsum.inputs[0]); nt.ln(dirt2, hsum, 0, 2)
    nt.ln(hsum, bp, 0, 'Height')
    s = _src(nt, p.inputs['Normal'])
    if s is not None: nt.l.new(s, bp.inputs['Normal'])
    nt.ln(bp, p, 0, 'Normal')
    m['smart_done'] = 1; m['smart_kind'] = kind
    return True


def smart_pass():
    if os.environ.get('NOSMART'): return
    n = collections.Counter()
    def desc(o):
        yield o
        for c in o.children: yield from desc(c)
    for r in [o for o in bpy.data.objects if o.name.startswith('plane_root') or o.name.startswith('a320')]:
        for o in desc(r):
            for sl in getattr(o, 'material_slots', []):
                if sl.material: SMART_CLEANSET.add(sl.material.name)
    for m in list(bpy.data.materials):
        try:
            if smartify(m): n[m['smart_kind']] += 1
        except Exception as e:
            print('smart skip', m.name, e)
    print('SMART', SID, dict(n))

# ======================================================================= common (city, ground) from reel60
def city(seed=11, rmin=120, rmax=1400, n=1400, night=True, exclude_box=(-105, 105, -128, 78), sea_y=None):
    """Puri town: random low-rise buildings with lit windows (single mesh)"""
    rnd = random.Random(seed)
    m, nt = mat_new('town')
    tc = nt.new('ShaderNodeTexCoord'); ob = tc.outputs['Object']
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.8)
    att = nt.new('ShaderNodeAttribute', attribute_name='bcol')
    pt = nt.new('ShaderNodeTexImage'); pt.image = img(f'{A}/tex/plastered_wall_04_Diffuse.jpg'); pt.projection = 'BOX'; pt.projection_blend = 0.2
    pm = nt.new('ShaderNodeMapping', i_Scale=(0.12, 0.12, 0.12)); nt.l.new(ob, pm.inputs['Vector']); nt.ln(pm, pt)
    pmx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(att.outputs['Color'], pmx.inputs[6]); nt.l.new(pt.outputs[0], pmx.inputs[7])
    nt.l.new(pmx.outputs[2], p.inputs['Base Color'])
    # windows: grid in object space, random lit
    mpg = nt.new('ShaderNodeMapping', i_Scale=(0.33, 0.33, 0.33)); nt.l.new(tc.outputs['Object'], mpg.inputs['Vector'])
    br = nt.new('ShaderNodeTexBrick', i_Scale=1.0, i_Mortar__Size=0.35, i_Bias=0.0); nt.ln(mpg, br)
    br.inputs['Color1'].default_value = (1, 1, 1, 1); br.inputs['Color2'].default_value = (0.2, 0.2, 0.2, 1); br.inputs['Mortar'].default_value = (0, 0, 0, 1)
    br.offset = 0.0; br.squash = 1.0
    wn = nt.new('ShaderNodeTexWhiteNoise'); wn.noise_dimensions = '3D'
    sn = nt.new('ShaderNodeVectorMath', operation='SNAP'); sn.inputs[1].default_value = (3.0, 3.0, 3.0); nt.l.new(tc.outputs['Object'], sn.inputs[0]); nt.ln(sn, wn)
    lit = nt.new('ShaderNodeMath', operation='GREATER_THAN', i_1=0.5); nt.l.new(wn.outputs['Value'], lit.inputs[0])
    win = nt.new('ShaderNodeMath', operation='GREATER_THAN', i_1=0.5); nt.l.new(br.outputs['Color'], win.inputs[0])
    nrm = nt.new('ShaderNodeNewGeometry'); sz = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(nrm.outputs['Normal'], sz.inputs[0])
    side = nt.new('ShaderNodeMath', operation='LESS_THAN', i_1=0.5); nt.l.new(sz.outputs[2], side.inputs[0])
    e1 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(lit, e1); nt.ln(win, e1, 0, 1)
    e2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(e1, e2); nt.ln(side, e2, 0, 1)
    ek = nt.new('ShaderNodeValue', name='townlit'); ek.outputs[0].default_value = 10.0 if night else 0.0
    e3 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(e2, e3); nt.ln(ek, e3, 0, 1)
    wc = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(wn.outputs['Value'], wc.inputs[0]); wc.inputs[6].default_value = (1.0, 0.62, 0.3, 1); wc.inputs[7].default_value = (0.85, 0.9, 1.0, 1)
    nt.l.new(wc.outputs[2], p.inputs['Emission Color']); nt.ln(e3, p, 0, 'Emission Strength')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    m['smart_done'] = 1
    if night: add_haze(m, (0.012, 0.014, 0.02), 1 / 280.0)
    cos = []; fcs = []; cols = []
    pal = [(0.62, 0.58, 0.52), (0.7, 0.66, 0.58), (0.55, 0.48, 0.4), (0.66, 0.58, 0.4), (0.5, 0.56, 0.6), (0.68, 0.6, 0.52), (0.45, 0.42, 0.38), (0.72, 0.45, 0.35), (0.55, 0.62, 0.5)]
    k = 0
    tries = 0
    while k < n and tries < n * 5:
        tries += 1
        r = rmin + (rmax - rmin) * (rnd.random() ** 1.6); a = rnd.uniform(0, math.tau)
        x = r * math.cos(a); y = r * math.sin(a) - 25
        if exclude_box[0] < x < exclude_box[1] and exclude_box[2] < y < exclude_box[3]: continue
        if sea_y is not None and y < sea_y + 60: continue
        if abs(x) < 22 and y < -122: continue    # Bada Danda (Grand Road) east
        w = rnd.uniform(7, 16); d = rnd.uniform(7, 16); h = rnd.choice([3.5, 6.8, 6.8, 10.1, 10.1, 13.4, 16.7])
        rot = rnd.choice([0, math.pi / 2]) + rnd.uniform(-0.05, 0.05)
        ca, sa = math.cos(rot), math.sin(rot)
        base = len(cos)
        for (dx, dy, dz) in [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]:
            lx = dx * w / 2; ly = dy * d / 2
            cos.append((x + lx * ca - ly * sa, y + lx * sa + ly * ca, dz * h))
        for f in [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]:
            fcs.append(tuple(base + i for i in f))
        c = rnd.choice(pal); cols.append(c)
        k += 1
    me = bpy.data.meshes.new('town'); me.from_pydata(cos, [], fcs)
    ca_ = me.color_attributes.new('bcol', 'FLOAT_COLOR', 'FACE')
    for i, poly in enumerate(me.polygons):
        c = cols[i // 5]; k_ = 0.45 if i % 5 == 4 else 1.0
        ca_.data[i].color = (c[0] * k_, c[1] * k_, c[2] * k_, 1)
    obt = link(bpy.data.objects.new('town', me)); obt.data.materials.append(m)
    return obt


def street_lights(n=160, seed=4, rmin=40, rmax=900, col=(1.0, 0.6, 0.28), w=900):
    rnd = random.Random(seed); out = []
    for i in range(n):
        r = rmin + (rmax - rmin) * rnd.random() ** 1.3; a = rnd.uniform(0, math.tau)
        out.append(point(f'sl{i}', (r * math.cos(a), r * math.sin(a) - 25, 7.0), w * rnd.uniform(0.6, 1.2), col, 0.3))
        out[-1].location = (r * math.cos(a), r * math.sin(a) - 25, 7.0)
    return out


def ground(size=9000, z=-0.05, wet=0.0):
    m, nt = mat_new('ground')
    tc = nt.new('ShaderNodeTexCoord')
    n1 = nt.new('ShaderNodeTexNoise', i_Scale=0.004, i_Detail=8.0, i_Roughness=0.6); nt.l.new(tc.outputs['Object'], n1.inputs['Vector'])
    cr = nt.new('ShaderNodeValToRGB'); nt.l.new(n1.outputs['Fac'], cr.inputs[0])
    cr.color_ramp.elements[0].color = (0.10, 0.11, 0.07, 1); cr.color_ramp.elements[1].color = (0.24, 0.21, 0.16, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.9 - 0.6 * wet); nt.ln(cr, p, 0, 'Base Color')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    m['smart_done'] = 1
    return plane('ground', size, size, (0, 0, z), mat=m)



# ======================================================================= reel60 FX: night storm, rain, lightning, floodlights, servitors, diyas
def storm_world(strength=0.06, tint=(0.35, 0.42, 0.55), hdri='overcast_soil_puresky', rot=0.0):
    w = world_hdri(hdri, strength, math.radians(rot), tint=tint)
    return w


def storm_sky(R=4000.0, night=True, base=(0.012, 0.016, 0.024), top=(0.04, 0.05, 0.066), glow=(0.22, 0.12, 0.06), glowk=0.75, seed=0.0):
    """cloud dome (emission only) — rolling storm clouds, lit from below by city glow, flashed by lightning.
    value nodes: 'cloudt' (time offset), 'lflash' (0..1 lightning), 'ldir_x/y' handled by mapping 'lmap'"""
    m, nt = mat_new('NOEM_stormsky')
    tc = nt.new('ShaderNodeTexCoord'); ob = tc.outputs['Object']
    tv = nt.new('ShaderNodeValue', name='cloudt'); tv.outputs[0].default_value = 0.0
    cmb = nt.new('ShaderNodeCombineXYZ'); nt.ln(tv, cmb, 0, 0)
    tv2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.35); nt.ln(tv, tv2); nt.ln(tv2, cmb, 0, 1)
    add = nt.new('ShaderNodeVectorMath', operation='ADD'); nt.l.new(ob, add.inputs[0]); nt.ln(cmb, add, 0, 1)
    nrm = nt.new('ShaderNodeVectorMath', operation='NORMALIZE'); nt.l.new(ob, nrm.inputs[0])
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.ln(nrm, sep)
    # flatten cloud layer: project dir onto plane (x/z, y/z) so clouds stretch to horizon
    dz = nt.new('ShaderNodeMath', operation='MAXIMUM', i_1=0.04); nt.ln(sep, dz, 2, 0)
    px = nt.new('ShaderNodeMath', operation='DIVIDE'); nt.ln(sep, px, 0, 0); nt.ln(dz, px, 0, 1)
    py = nt.new('ShaderNodeMath', operation='DIVIDE'); nt.ln(sep, py, 1, 0); nt.ln(dz, py, 0, 1)
    pc = nt.new('ShaderNodeCombineXYZ'); nt.ln(px, pc, 0, 0); nt.ln(py, pc, 0, 1)
    tvs = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.0004); nt.ln(tv, tvs)
    pc.inputs[2].default_value = seed
    pcm = nt.new('ShaderNodeVectorMath', operation='ADD'); nt.ln(pc, pcm); nt.ln(cmb, pcm, 0, 1)
    pcs = nt.new('ShaderNodeVectorMath', operation='SCALE', i_Scale=1.0); nt.ln(pcm, pcs)
    # domain warp + fbm
    n0 = nt.new('ShaderNodeTexNoise', i_Scale=0.9, i_Detail=3.0, i_Roughness=0.5); nt.ln(pcs, n0)
    wv = nt.new('ShaderNodeVectorMath', operation='SCALE', i_Scale=0.6); nt.l.new(n0.outputs['Color'], wv.inputs[0])
    wa = nt.new('ShaderNodeVectorMath', operation='ADD'); nt.ln(pcs, wa); nt.ln(wv, wa, 0, 1)
    n1 = nt.new('ShaderNodeTexNoise', i_Scale=1.6, i_Detail=12.0, i_Roughness=0.62); nt.ln(wa, n1)
    n2 = nt.new('ShaderNodeTexNoise', i_Scale=7.0, i_Detail=8.0, i_Roughness=0.6); nt.ln(wa, n2)
    cm = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.35); nt.l.new(n2.outputs['Fac'], cm.inputs[0]); nt.l.new(n1.outputs['Fac'], cm.inputs[2])
    cr = nt.new('ShaderNodeMapRange', i_1=0.55, i_2=1.05, interpolation_type='SMOOTHSTEP'); nt.ln(cm, cr)
    # base colour: dark -> lighter cloud tops
    mix = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(cr, mix); mix.inputs[6].default_value = (*base, 1); mix.inputs[7].default_value = (*top, 1)
    col = mix.outputs[2]
    # horizon city glow (warm, near horizon, stronger where clouds are thick)
    hz = nt.new('ShaderNodeMapRange', i_1=0.35, i_2=0.0, i_3=0.0, i_4=1.0); nt.ln(sep, hz, 2, 0)
    hz2 = nt.new('ShaderNodeMath', operation='POWER', i_1=2.2); nt.ln(hz, hz2)
    gk = nt.new('ShaderNodeValue', name='glowk'); gk.outputs[0].default_value = glowk
    hz3 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(hz2, hz3); nt.ln(gk, hz3, 0, 1)
    gm = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='ADD'); nt.ln(hz3, gm); nt.l.new(col, gm.inputs[6]); gm.inputs[7].default_value = (*glow, 1)
    col = gm.outputs[2]
    # lightning: flash lights cloud structure around a direction (lmap mapping rotates the hotspot)
    lf = nt.new('ShaderNodeValue', name='lflash'); lf.outputs[0].default_value = 0.0
    lm = nt.new('ShaderNodeMapping', name='lmap'); nt.ln(nrm, lm)
    lsep = nt.new('ShaderNodeSeparateXYZ'); nt.ln(lm, lsep)
    lspot = nt.new('ShaderNodeMapRange', i_1=0.55, i_2=1.0, i_3=0.15, i_4=1.0, interpolation_type='SMOOTHSTEP'); nt.ln(lsep, lspot, 0, 0)
    lc = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(lspot, lc); nt.ln(cm, lc, 0, 1)
    lc2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(lc, lc2); nt.ln(lf, lc2, 0, 1)
    lc3 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=2.2); nt.ln(lc2, lc3)
    lmix = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='ADD'); nt.ln(lc3, lmix); nt.l.new(col, lmix.inputs[6]); lmix.inputs[7].default_value = (0.62, 0.7, 1.0, 1)
    col = lmix.outputs[2]
    em = nt.new('ShaderNodeEmission', i_Strength=1.0); nt.l.new(col, em.inputs['Color'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(em, o)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=R, location=(0, 0, 0))
    d = bpy.context.object; d.name = 'stormdome'
    for p_ in d.data.polygons: p_.use_smooth = True
    d.data.materials.append(m)
    d.visible_shadow = False; d.visible_diffuse = False; d.visible_glossy = True; d.visible_transmission = False
    return d, m


def lightning_env(f, flashes):
    """flashes: list of (frame, peak, dir_deg). returns flash intensity 0..1 at frame f (double strobe)"""
    v = 0.0; dsel = 0.0
    for (f0, pk, dd) in flashes:
        x = f - f0
        if -1 <= x <= 9:
            e = 0.0
            if 0 <= x < 1.5: e = 1.0
            elif 1.5 <= x < 3: e = 0.35
            elif 3 <= x < 4.5: e = 0.9
            elif x >= 4.5: e = 0.9 * math.exp(-(x - 4.5) * 0.9)
            if e * pk > v: v = e * pk; dsel = dd
    return v, dsel


def set_lightning(f, flashes, sun_obj=None, sun_max=6.0, bolt=None):
    v, dd = lightning_env(f, flashes)
    setv('lflash', v)
    for m in bpy.data.materials:
        if m.node_tree and 'lmap' in m.node_tree.nodes:
            m.node_tree.nodes['lmap'].inputs['Rotation'].default_value = (0, math.radians(-25), math.radians(-dd))
    if sun_obj is not None:
        sun_obj.data.energy = sun_max * v
        sun_obj.rotation_euler = (math.radians(35), 0, math.radians(dd + 90))
    if bolt is not None:
        bolt.hide_render = v < 0.15
        for ch in bolt.children: ch.hide_render = v < 0.15
    return v


def bolt_obj(name, top, bot, seed=3, gen=7, width=0.9):
    rnd = random.Random(seed)
    pts = [Vector(top), Vector(bot)]
    disp = (Vector(top) - Vector(bot)).length * 0.18
    for g in range(gen):
        np_ = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            mdp = (a + b) / 2 + Vector((rnd.gauss(0, disp), rnd.gauss(0, disp), rnd.gauss(0, disp * 0.3)))
            np_ += [mdp, b]
        pts = np_; disp *= 0.55
    m = emission_mat('NOEM_bolt', (0.75, 0.82, 1.0), 60.0)
    ob = curve_obj(name, pts, width, m, sides=6)
    ob.visible_shadow = False; ob.visible_diffuse = False
    # a couple of branches
    for k in range(3):
        i0 = rnd.randint(len(pts) // 6, len(pts) // 2)
        p0 = pts[i0]; p1 = p0 + Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), -rnd.uniform(0.6, 1.2))) * (Vector(top) - Vector(bot)).length * 0.25
        br = [p0, p1]; d2 = (p1 - p0).length * 0.2
        for g in range(5):
            nb = [br[0]]
            for a, b in zip(br[:-1], br[1:]):
                nb += [(a + b) / 2 + Vector((rnd.gauss(0, d2), rnd.gauss(0, d2), rnd.gauss(0, d2 * 0.3))), b]
            br = nb; d2 *= 0.55
        c = curve_obj(name + f'b{k}', br, width * 0.45, m, sides=5); c.parent = ob; c.visible_shadow = False; c.visible_diffuse = False
    # soft atmospheric halo around the trunk
    hm, nt = mat_new('NOEM_bolt_halo')
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.5)
    rp = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=1.0, i_3=1.0, i_4=0.0); nt.l.new(lw.outputs['Facing'], rp.inputs[0])
    pw = nt.new('ShaderNodeMath', operation='POWER', i_1=2.5); nt.ln(rp, pw)
    a_ = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.35); nt.ln(pw, a_)
    e = nt.new('ShaderNodeEmission', i_Strength=4.0); e.inputs['Color'].default_value = (0.55, 0.62, 1.0, 1)
    tr = nt.new('ShaderNodeBsdfTransparent'); mx = nt.new('ShaderNodeMixShader'); nt.ln(a_, mx); nt.ln(tr, mx, 0, 1); nt.ln(e, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o); hm.blend_method = 'BLEND'
    try: hm.cycles.emission_sampling = 'NONE'
    except Exception: pass
    h = curve_obj(name + '_halo', pts[::2] + [pts[-1]], width * 9, hm, sides=8); h.parent = ob; h.visible_shadow = False; h.visible_diffuse = False
    return ob


# ---------------------------------------------------------------- 3D rain streaks around the camera
class Rain:
    def __init__(self, n=9000, box=(36.0, 36.0, 28.0), speed=9.5, length=1.1, width=0.0032, seed=1, emit=0.5, alpha=0.32, near=0.6):
        rnd = np.random.default_rng(seed)
        self.n = n; self.box = np.array(box, np.float32); self.speed = speed; self.len = length; self.wid = width
        self.p0 = rnd.random((n, 3)).astype(np.float32) * self.box
        self.jit = rnd.uniform(0.75, 1.25, n).astype(np.float32)
        self.wj = rnd.uniform(0.6, 1.6, n).astype(np.float32)
        m, nt = mat_new('NOEM_rain')
        tc = nt.new('ShaderNodeTexCoord'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sp.inputs[0])
        g = nt.new('ShaderNodeMath', operation='PINGPONG', i_1=0.5); nt.ln(sp, g, 1, 0)
        g2a = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=2.0); nt.ln(g, g2a)
        gx = nt.new('ShaderNodeMath', operation='PINGPONG', i_1=0.5); nt.ln(sp, gx, 0, 0)
        gx2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=2.0); nt.ln(gx, gx2)
        g2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(g2a, g2); nt.ln(gx2, g2, 0, 1)
        av = nt.new('ShaderNodeValue', name='rainA'); av.outputs[0].default_value = alpha
        g3 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(g2, g3); nt.ln(av, g3, 0, 1)
        ev = nt.new('ShaderNodeValue', name='rainE'); ev.outputs[0].default_value = emit
        em = nt.new('ShaderNodeEmission'); em.inputs['Color'].default_value = (0.78, 0.84, 0.95, 1); nt.ln(ev, em, 0, 'Strength')
        gl = nt.new('ShaderNodeBsdfGlossy', i_Roughness=0.15)
        ad = nt.new('ShaderNodeMixShader', i_0=0.15); nt.ln(em, ad, 0, 1); nt.ln(gl, ad, 0, 2)
        tr = nt.new('ShaderNodeBsdfTransparent')
        mx = nt.new('ShaderNodeMixShader'); nt.ln(g3, mx); nt.ln(tr, mx, 0, 1); nt.ln(ad, mx, 0, 2)
        o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
        m.blend_method = 'BLEND'
        co = np.zeros((n * 4, 3), np.float32)
        faces = (np.arange(n)[:, None] * 4 + np.array([0, 1, 2, 3])[None, :]).astype(np.int32)
        uv = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32), (n, 1))
        me = bpy.data.meshes.new('rain'); me.vertices.add(n * 4); me.vertices.foreach_set('co', co.ravel())
        me.loops.add(n * 4); me.loops.foreach_set('vertex_index', faces.ravel())
        me.polygons.add(n); me.polygons.foreach_set('loop_start', np.arange(0, n * 4, 4, dtype=np.int32)); me.polygons.foreach_set('loop_total', np.full(n, 4, np.int32))
        me.uv_layers.new(name='UVMap'); me.uv_layers[0].data.foreach_set('uv', uv.ravel())
        me.update(calc_edges=True)
        self.ob = link(bpy.data.objects.new('rain', me)); self.ob.data.materials.append(m)
        self.ob.visible_shadow = False; self.ob.visible_diffuse = False; self.ob.visible_glossy = False; self.ob.visible_transmission = False
        self.near = near

    def update(self, t, cam, wind=(4.0, 0.0), fwd=None):
        fwd = fwd or getattr(self, 'fwd', 14.0)
        cm = cam.matrix_basis.copy() if cam.parent is None else cam.matrix_world; cp = np.array(cm.translation, np.float32)
        fw = np.array((cm.to_3x3() @ Vector((0, 0, -1))).normalized(), np.float32)
        centre = cp + fw * fwd
        vel = np.array([wind[0], wind[1], -self.speed], np.float32)
        P = self.p0 + vel[None, :] * (t * self.jit[:, None])
        lo = centre - self.box / 2
        P = lo + np.mod(P - lo, self.box)
        d = vel / np.linalg.norm(vel)
        L = self.len * self.jit
        a = P - d[None, :] * (L[:, None] / 2); b = P + d[None, :] * (L[:, None] / 2)
        view = P - cp[None, :]
        side = np.cross(np.broadcast_to(d, view.shape), view); side /= (np.linalg.norm(side, axis=1, keepdims=True) + 1e-6)
        dist = np.linalg.norm(view, axis=1)
        w = (self.wid * self.wj * np.clip(dist / 6.0, 0.6, 1.5))[:, None]
        # hide drops behind / too close to camera
        behind = (view @ fw) < self.near
        w[behind] = 0.0
        co = np.stack([a - side * w, a + side * w, b + side * w, b - side * w], 1).reshape(-1, 3)
        self.ob.data.vertices.foreach_set('co', co.astype(np.float32).ravel()); self.ob.data.update()


# ---------------------------------------------------------------- night lighting of the temple
def floodlights(k=1.0, col=(1.0, 0.62, 0.32)):
    """broad warm sodium wash from 12 masts around the complex + whiter accent on the amalaka"""
    out = []
    for i in range(12):
        a = math.tau * i / 12 + 0.13
        p = (math.cos(a) * 72, math.sin(a) * 72 - 12, 3.0)
        out.append(spot(f'flood{i}', p, (0, -10, 34), 4.5e6 * k, col, 34, 1.0, 4.0))
    for i in range(4):
        a = math.tau * i / 4 + math.pi / 4
        out.append(spot(f'floodT{i}', (math.cos(a) * 70, math.sin(a) * 70, 8.0), (0, 0, Z_AMLA + 2), 2.2e6 * k, (1.0, 0.8, 0.58), 9, 1.0, 2.0))
    return out


def courtyard_lamps(n=24, w=1800, seed=2):
    rnd = random.Random(seed); out = []
    m = emission_mat('NOEM_lampbulb', (1.0, 0.7, 0.4), 40.0)
    for i in range(n):
        side = i % 4; t = rnd.uniform(-0.9, 0.9)
        if side == 0: p = (t * 46, 27.5, 5.5)
        elif side == 1: p = (t * 46, -77.5, 5.5)
        elif side == 2: p = (-45.5, -25 + t * 52, 5.5)
        else: p = (45.5, -25 + t * 52, 5.5)
        out.append(point(f'cl{i}', p, w, (1.0, 0.66, 0.36), 0.25)); out[-1].location = p
        b = sph(f'clb{i}', 0.18, p, m, 2); b.visible_shadow = False
    return out


# ---------------------------------------------------------------- servitor (sevak) figure, posed
# directions in armature space: left = +X, forward = -Y, up = +Z
SERV_POSES = {
    'climb_a': {'Spine': (0, -0.3, 1), 'LeftArm': (0.3, -0.55, 1), 'LeftForeArm': (0.1, -0.6, 1), 'RightArm': (-0.4, -0.7, 0.45), 'RightForeArm': (-0.1, -1, 0.6),
                'LeftUpLeg': (0.15, -0.9, -0.45), 'LeftLeg': (0.05, 0.25, -1), 'RightUpLeg': (-0.12, -0.25, -1), 'RightLeg': (-0.05, 0.3, -1), 'Head': (0, -0.2, 1)},
    'climb_b': {'Spine': (0, -0.3, 1), 'LeftArm': (0.4, -0.7, 0.45), 'LeftForeArm': (0.1, -1, 0.6), 'RightArm': (-0.3, -0.55, 1), 'RightForeArm': (-0.1, -0.6, 1),
                'LeftUpLeg': (0.12, -0.25, -1), 'LeftLeg': (0.05, 0.3, -1), 'RightUpLeg': (-0.15, -0.9, -0.45), 'RightLeg': (-0.05, 0.25, -1), 'Head': (0, -0.2, 1)},
    'hold_lamp': {'LeftArm': (0.35, -0.35, -0.85), 'LeftForeArm': (0.15, -1, 0.3), 'RightArm': (-0.3, -0.05, -1), 'RightForeArm': (-0.15, -0.3, -1)},
    'lamp_up': {'Spine': (0, -0.15, 1), 'LeftArm': (0.45, -0.5, 0.5), 'LeftForeArm': (0.2, -0.5, 1), 'RightArm': (-0.35, -0.7, 0.4), 'RightForeArm': (-0.1, -1, 0.7),
                'LeftUpLeg': (0.1, -0.7, -0.7), 'LeftLeg': (0.05, 0.2, -1), 'Head': (0, -0.25, 1)},
    'tie_flag': {'LeftArm': (0.3, -0.45, 1), 'LeftForeArm': (0.0, -0.35, 1), 'RightArm': (-0.3, -0.45, 0.9), 'RightForeArm': (-0.1, -0.55, 1),
                 'LeftUpLeg': (0.12, -0.6, -0.8), 'LeftLeg': (0.05, 0.15, -1), 'Head': (0, -0.15, 1)},
    'stand': {'LeftArm': (0.15, 0, -1), 'LeftForeArm': (0.08, -0.15, -1), 'RightArm': (-0.15, 0, -1), 'RightForeArm': (-0.08, -0.15, -1)},
    'pranam': {'Spine': (0, -0.45, 1), 'Head': (0, -0.7, 1), 'LeftArm': (0.3, -0.45, -0.85), 'LeftForeArm': (-0.75, -0.6, 0.45),
               'RightArm': (-0.3, -0.45, -0.85), 'RightForeArm': (0.75, -0.6, 0.45)},
    'carry': {'LeftArm': (0.3, -0.2, -1), 'LeftForeArm': (0.2, -1, 0.1), 'RightArm': (-0.3, -0.2, -1), 'RightForeArm': (-0.2, -1, 0.1)},
}
SERV_ORDER = ['Spine', 'Head', 'LeftArm', 'LeftForeArm', 'RightArm', 'RightForeArm', 'LeftUpLeg', 'LeftLeg', 'RightUpLeg', 'RightLeg']


def servitor(name, loc, face_deg=0.0, pose='stand', scale=1.0, top_col=(0.85, 0.82, 0.74), bot_col=(0.75, 0.32, 0.06), wet=True, flat=False):
    root = import_gltf(f'{A}/sf/man2/scene.gltf', name=name)
    arm = None
    for o in bpy.data.objects:
        if o.type == 'ARMATURE' and _is_desc(o, root): arm = o
    for o in kids(root):
        if o.name.startswith('Icosphere') or (o.data.materials and 'Icosphere' in o.name): o.hide_render = True
        for ms in o.material_slots:
            mm = ms.material
            if not mm: continue
            nm_ = mm.name
            if 'outfit_top' in nm_ or 'outfit_bottom' in nm_ or 'outfit_shoes' in nm_:
                mc = mm.copy(); ms.material = mc; nt = NT(mc)
                p = [n for n in nt.n if n.type == 'BSDF_PRINCIPLED']
                if p:
                    p = p[0]; bc = p.inputs['Base Color']
                    col = top_col if 'top' in nm_ else (bot_col if 'bottom' in nm_ else (0.08, 0.06, 0.05))
                    if flat:   # replace modern texture with hand-spun cotton: weave noise + grime, barefoot
                        if 'shoes' in nm_: col = (0.30, 0.17, 0.11)
                        nz = nt.new('ShaderNodeTexNoise', i_Scale=60.0, i_Detail=6.0)
                        nz2 = nt.new('ShaderNodeTexNoise', i_Scale=3.0, i_Detail=3.0)
                        mx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=0.35); nt.ln(nz, mx, 0, 7); mx.inputs[6].default_value = (*col, 1)
                        mx2 = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=0.5); nt.ln(mx, mx2, 2, 6); nt.ln(nz2, mx2, 0, 7)
                        for l_ in list(bc.links): nt.l.remove(l_)
                        nt.l.new(mx2.outputs[2], bc)
                        p.inputs['Roughness'].default_value = 0.9
                        if 'Sheen Weight' in p.inputs: p.inputs['Sheen Weight'].default_value = 0.4
                    elif bc.links:
                        hs = nt.new('ShaderNodeHueSaturation', i_Saturation=0.0, i_Value=1.6); nt.l.new(bc.links[0].from_socket, hs.inputs['Color'])
                        mx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.ln(hs, mx, 0, 6); mx.inputs[7].default_value = (*col, 1)
                        nt.l.new(mx.outputs[2], bc)
                    else: bc.default_value = (*col, 1)
                    if wet and not p.inputs['Roughness'].links: p.inputs['Roughness'].default_value = 0.35
                mc['smart_done'] = 1
    for o in [o for o in bpy.data.objects if o.name.startswith('Icosphere') and _is_desc(o, root)]: o.hide_render = True
    if arm:
        if arm.animation_data: arm.animation_data_clear()
        set_pose(arm, pose)
    root.location = Vector(loc); root.rotation_euler = (0, 0, math.radians(face_deg)); root.scale = (scale * 0.53,) * 3
    root['arm'] = arm.name if arm else ''
    return root


def set_pose(arm, pose, blend=None, t=0.0):
    """direction-based posing: rotate each listed bone so its axis points along the target direction (armature space)"""
    P = SERV_POSES[pose] if isinstance(pose, str) else pose
    P2 = (SERV_POSES[blend] if isinstance(blend, str) else blend) if blend else None
    for pb in arm.pose.bones:
        pb.rotation_mode = 'QUATERNION'; pb.rotation_quaternion = (1, 0, 0, 0)
    bpy.context.view_layer.update()
    by = {pb.name.split('_')[0]: pb for pb in arm.pose.bones}
    for k in SERV_ORDER:
        if k not in P and not (P2 and k in P2): continue
        pb = by.get(k)
        if pb is None: continue
        a = Vector(P.get(k, (0, 0, 0)) or (0, 0, 1))
        if P2 and k in P2: a = a.normalized().lerp(Vector(P2[k]).normalized(), t)
        if a.length < 1e-4: continue
        M = pb.matrix.copy()
        cur = (M.to_3x3() @ Vector((0, 1, 0))).normalized()
        q = cur.rotation_difference(a.normalized())
        R = q.to_matrix() @ M.to_3x3()
        NM = R.to_4x4(); NM.translation = M.translation
        pb.matrix = NM
        bpy.context.view_layer.update()


# ---------------------------------------------------------------- diya (lamp) with flickering flame
def flame_obj(name, loc, size=0.012, strength=40.0, col=(1.0, 0.55, 0.18), hk=2.6):
    """teardrop flame, origin at its base (wick). blue root -> white-yellow core -> orange -> red tip, soft edges"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Generated'], sp.inputs[0])
    cr = nt.new('ShaderNodeValToRGB'); nt.ln(sp, cr, 2, 0)
    el = cr.color_ramp.elements
    el[0].position = 0.0; el[0].color = (0.12, 0.25, 1.0, 1)
    el[1].position = 0.85; el[1].color = (0.85, 0.22, 0.03, 1)
    for p_, c_ in ((0.09, (0.3, 0.45, 1.0, 1)), (0.17, (1.0, 0.92, 0.72, 1)), (0.42, (col[0], max(col[1], 0.6), 0.2, 1))):
        e_ = el.new(p_); e_.color = c_
    # alpha along height: translucent blue root, solid body, fading tip
    az = nt.new('ShaderNodeFloatCurve'); nt.ln(sp, az, 2, 'Value')
    cv = az.mapping.curves[0]; cv.points[0].location = (0, 0.25); cv.points[1].location = (1, 0.0)
    cv.points.new(0.2, 1.0); cv.points.new(0.6, 0.9); az.mapping.update()
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.45)
    rp = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=1.0, i_3=1.0, i_4=0.0); nt.l.new(lw.outputs['Facing'], rp.inputs[0])
    pw = nt.new('ShaderNodeMath', operation='POWER', i_1=0.7); nt.ln(rp, pw)
    al = nt.new('ShaderNodeMath', operation='MULTIPLY', use_clamp=True); nt.ln(pw, al); nt.ln(az, al, 0, 1)
    sv = nt.new('ShaderNodeValue', name=name + 'k'); sv.outputs[0].default_value = 1.0
    st = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=strength); nt.ln(al, st)
    st2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(st, st2); nt.ln(sv, st2, 0, 1)
    e = nt.new('ShaderNodeEmission'); nt.ln(cr, e, 0, 'Color'); nt.ln(st2, e, 0, 'Strength')
    tr = nt.new('ShaderNodeBsdfTransparent')
    mx = nt.new('ShaderNodeMixShader'); nt.ln(al, mx); nt.ln(tr, mx, 0, 1); nt.ln(e, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    m.blend_method = 'BLEND'
    try: m.cycles.emission_sampling = 'NONE'
    except Exception: pass
    H = size * hk * 1.6; W = size * 0.62
    prof = []
    for i in range(25):
        s_ = i / 24.0
        r = W * (math.sin(math.pi * s_ ** 0.7) ** 0.9) * (1 - s_) ** 0.25 if 0 < s_ < 1 else 0.0
        prof.append((max(r, 1e-5), s_ * H))
    f = lathe(name, prof, 24, m, cap_bot=False, cap_top=False)
    f.location = Vector(loc)
    f.visible_shadow = False
    try: f.visible_diffuse = False
    except Exception: pass
    return f


def diya_lamp(name, loc, scale=1.0, flame_k=1.0, light_w=60.0):
    root = link(bpy.data.objects.new(name, None)); root.location = Vector(loc)
    brass = metal_mat(name + '_brass', (0.78, 0.55, 0.22), 0.28, 1.0, 0.3)
    prof = [(0.0, 0.0), (0.05, 0.0), (0.06, 0.01), (0.04, 0.03), (0.035, 0.07), (0.06, 0.085), (0.075, 0.1), (0.07, 0.108), (0.06, 0.1), (0.0, 0.098)]
    body = ribbed_lathe(name + '_body', [(r * scale, z * scale) for r, z in prof], 48, mat=brass)
    body.parent = root
    ghee = principled_mat('ghee', (0.55, 0.36, 0.08), 0.12) if 'ghee' not in bpy.data.materials else bpy.data.materials['ghee']
    gd = lathe(name + '_ghee', [(0.0, 0.0), (0.064 * scale, 0.0)], 48, ghee, cap_bot=False); gd.parent = root; gd.location = (0, 0, 0.1 * scale)
    wk_m = principled_mat('wick', (0.05, 0.035, 0.025), 0.9) if 'wick' not in bpy.data.materials else bpy.data.materials['wick']
    wk = curve_obj(name + '_wick', [(0.035 * scale, 0, 0.099 * scale), (0.045 * scale, 0, 0.11 * scale), (0.05 * scale, 0, 0.12 * scale)], 0.0035 * scale, wk_m, sides=6); wk.parent = root
    fl = flame_obj(name + '_flame', (0.05 * scale, 0, 0.118 * scale), 0.016 * scale * 1.4, 9.0 * flame_k, (1.0, 0.42, 0.08))
    fl.parent = root
    core = flame_obj(name + '_core', (0.05 * scale, 0, 0.119 * scale), 0.007 * scale * 1.4, 18.0 * flame_k, (1.0, 0.72, 0.35), hk=2.0)
    core.parent = root
    li = point(name + '_light', (0, 0, 0), light_w, (1.0, 0.55, 0.2), 0.01 * scale); li.parent = root; li.location = (0.045 * scale, 0, 0.16 * scale)
    return dict(root=root, flame=fl, core=core, light=li, base_w=light_w)


def flicker(d, f, seed=0, wind=1.0):
    r = math.sin(f * 1.7 + seed) * 0.5 + math.sin(f * 4.3 + 2 * seed) * 0.3 + math.sin(f * 9.1 + 3 * seed) * 0.2
    k = 1.0 + 0.18 * r * wind
    d['light'].data.energy = d['base_w'] * k
    lean = 0.35 * wind * (0.7 + 0.3 * math.sin(f * 2.3 + seed))
    for o in (d['flame'], d['core']):
        o.scale = (1.0 + 0.06 * r, 1.0 - 0.04 * r, 0.9 + 0.18 * r)
        o.rotation_euler = (0.08 * math.sin(f * 5.3 + seed), lean, 0.2 * math.sin(f * 3.1 + seed))


# ---------------------------------------------------------------- palms (Sketchfab pack, split into individual trees with base pivots)
PALM_CACHE = []


def palm_pack():
    if PALM_CACHE: return PALM_CACHE
    root = import_gltf(f'{A}/sf/palm/scene.gltf', name='palmsrc')
    bpy.context.view_layer.update()
    groups = {}
    for o in kids(root):
        if 'Palm_P2' not in o.name or 'Break' in o.name: 
            o.hide_render = True; continue
        g = o.name.split('_Leaf')[0].split('_Trunk')[0]
        groups.setdefault(g, []).append(o)
    for g, obs in groups.items():
        tr = [o for o in obs if 'Trunk' in o.name]
        if not tr: continue
        bb = [tr[0].matrix_world @ Vector(c) for c in tr[0].bound_box]
        base = Vector((sum(v.x for v in bb) / 8, sum(v.y for v in bb) / 8, min(v.z for v in bb)))
        top = max(v.z for o in obs for v in [o.matrix_world @ Vector(c) for c in o.bound_box])
        piv = link(bpy.data.objects.new('pv_' + g, None)); piv.location = base
        bpy.context.view_layer.update()
        for o in obs:
            mw = o.matrix_world.copy(); o.parent = piv; o.matrix_parent_inverse = Matrix.Identity(4)
            o.matrix_world = mw
        PALM_CACHE.append(dict(piv=piv, h=top - base.z, obs=obs))
    return PALM_CACHE


def palms(spots, scale=0.45, seed=3):
    """spots: list of (x,y,z). Uses the 27 pack trees, duplicates (linked) if more spots. returns list of pivots"""
    pk = palm_pack(); rnd = random.Random(seed); out = []
    bpy.context.view_layer.update()
    for i, sp_ in enumerate(spots):
        src = pk[i % len(pk)]
        if i < len(pk):
            piv = src['piv']
        else:
            piv = link(bpy.data.objects.new(f'pvd{i}', None))
            for o in src['obs']:
                c = o.copy(); link(c); c.parent = piv; c.matrix_parent_inverse = Matrix.Identity(4)
                c.matrix_basis = src['piv'].matrix_world.inverted() @ o.matrix_world
        piv.location = Vector(sp_); piv.scale = (scale * rnd.uniform(0.85, 1.2),) * 3
        piv.rotation_euler = (0, 0, rnd.uniform(0, math.tau)); piv['rz'] = piv.rotation_euler.z; piv['ph'] = rnd.uniform(0, 6.28)
        out.append(piv)
    for j in range(len(spots), len(pk)): pk[j]['piv'].location = (0, 0, -900)
    return out


def sway_palms(pivs, t, wind=(1, 0), k=1.0):
    w = Vector((wind[0], wind[1], 0)).normalized()
    for p_ in pivs:
        ph = p_['ph']
        g = k * (0.12 + 0.05 * math.sin(t * 2.1 + ph) + 0.03 * math.sin(t * 5.3 + 2 * ph))
        p_.rotation_euler = (-w.y * g, w.x * g, p_['rz'] + 0.03 * k * math.sin(t * 3.0 + ph))


# ---------------------------------------------------------------- storm ocean
def storm_ocean(size=420.0, rep=3, res=None, scale=2.6, chop=1.4, loc=(0, -1100, 0), wind=26.0, foam=True):
    """loc = centre of the ocean tile block"""
    L = size * rep
    bpy.ops.mesh.primitive_plane_add(size=2, location=(loc[0] - L / 2 + size / 2, loc[1] - L / 2 + size / 2, loc[2])); ob = bpy.context.object; ob.name = 'ocean'
    md = ob.modifiers.new('oc', 'OCEAN')
    md.resolution = res or (7 if LOW else 9); md.spatial_size = int(size); md.repeat_x = rep; md.repeat_y = rep
    md.wave_scale = scale; md.choppiness = chop; md.wind_velocity = wind; md.wave_alignment = 0.35; md.wave_direction = math.radians(110)
    md.use_normals = True
    if foam: md.use_foam = True; md.foam_coverage = 0.25; md.foam_layer_name = 'foam'
    md.geometry_mode = 'GENERATE'
    m, nt = mat_new('water_ocean')
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.1); p.inputs['Base Color'].default_value = (0.01, 0.025, 0.03, 1)
    p.inputs['Specular IOR Level'].default_value = 0.6
    if foam:
        at = nt.new('ShaderNodeAttribute', attribute_name='foam')
        fr = nt.new('ShaderNodeMapRange', i_1=0.55, i_2=1.0); nt.l.new(at.outputs['Fac'], fr.inputs[0])
        fn = nt.new('ShaderNodeTexNoise', i_Scale=2.5, i_Detail=10.0, i_Roughness=0.65); tc = nt.new('ShaderNodeTexCoord'); nt.l.new(tc.outputs['Object'], fn.inputs['Vector'])
        fm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(fr, fm); nt.l.new(fn.outputs['Fac'], fm.inputs[1])
        fm1 = nt.new('ShaderNodeMath', operation='POWER', i_1=2.0); nt.ln(fm, fm1)
        fm2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=2.2, use_clamp=True); nt.ln(fm1, fm2)
        mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(fm2, mx); mx.inputs[6].default_value = (0.01, 0.025, 0.03, 1); mx.inputs[7].default_value = (0.38, 0.42, 0.44, 1)
        nt.ln(mx, p, 2, 'Base Color')
        rr = nt.new('ShaderNodeMapRange', i_3=0.1, i_4=0.7); nt.ln(fm2, rr); nt.ln(rr, p, 0, 'Roughness')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    m['smart_done'] = 1
    ob.data.materials.append(m)
    y_top = loc[1] + L / 2 - 10
    far = plane('ocean_far', 14000, 7000, (0, y_top - 3500, loc[2] - 2.6), mat=m)
    return ob, md


# ---------------------------------------------------------------- Singhadwara (lion gate) with closing doors
def singhadwara(y0=-122.0, wet=0.0):
    st = bpy.data.materials.get('laterite') or stone_mat('laterite', 'old_sandstone_02', (0.62, 0.48, 0.40), scale=0.3, wet=wet, val=0.9, sat=0.6)
    wh = bpy.data.materials.get('lime_white') or lime_mat('lime_white', wet=wet)
    obs, ztop = build_pidha('singhadwara', 0, y0, 8.0, 10.5, [3, 3], st, wh, 1.1)
    fy = y0 - 8.0 - 0.6
    # door frame (carved jambs) + recess
    m_dark = principled_mat('recess', (0.02, 0.015, 0.01), 0.9)
    rec = box('door_recessL', (0.3, 2.0, 7.6), (-2.85, fy + 1.0, 3.8), m_dark)
    box('door_recessR', (0.3, 2.0, 7.6), (2.85, fy + 1.0, 3.8), m_dark)
    box('door_recessT', (5.9, 2.0, 0.3), (0, fy + 1.0, 7.7), m_dark)
    box('door_recessF', (5.9, 2.0, 0.2), (0, fy + 1.0, 0.0), m_dark)
    for sx in (-1, 1):
        box(f'jamb{sx}', (0.9, 1.0, 8.4), (sx * 3.2, fy - 0.1, 4.2), st)
    box('lintel', (7.4, 1.1, 1.2), (0, fy - 0.15, 8.5), st)
    # warm lamp glow deep inside
    glow = emission_mat('NOEM_inner', (1.0, 0.55, 0.22), 6.0)
    gp = plane('inner_glow', 5.6, 7.6, (0, fy + 1.9, 3.8), (90, 0, 0), glow)
    li = point('inner_light', (0, fy + 0.6, 3.5), 9000, (1.0, 0.55, 0.25), 1.0); li.location = (0, fy + 0.6, 3.5)
    # doors: weathered wood with brass studs, hinged on jamb edges
    wood = stone_mat('doorwood', 'weathered_brown_planks', (0.75, 0.55, 0.4), scale=0.5, wet=wet, val=0.8, sat=0.8, streak=0.3, moss=0.0)
    brass = metal_mat('stud_brass', (0.75, 0.52, 0.2), 0.3, 1.0, 0.5)
    doors = []
    for sx in (-1, 1):
        hinge = link(bpy.data.objects.new(f'hinge{sx}', None)); hinge.location = (sx * 2.75, fy + 0.25, 0.1)
        d = box(f'door{sx}', (2.75, 0.22, 7.3), (-sx * 1.375, 0, 3.65), wood); d.parent = hinge
        for r_ in range(9):
            for c_ in range(4):
                s = sph(f'stud{sx}_{r_}_{c_}', 0.07, (-sx * (0.35 + c_ * 0.68), -0.13, 0.6 + r_ * 0.78), brass, 2); s.parent = hinge
        b = box(f'band{sx}', (2.7, 0.05, 0.12), (-sx * 1.375, -0.13, 3.65), brass); b.parent = hinge
        doors.append(hinge)
    # deepa stambha (lamp pillars) either side of the door, burning
    G_l = []
    for sx in (-1, 1):
        pp = [(0.0, 0), (0.45, 0), (0.45, 0.4), (0.22, 0.6)] + [(0.18 + 0.03 * math.sin(k * 1.3), 0.6 + k * 0.18) for k in range(16)] + [(0.5, 3.55), (0.55, 3.65), (0.0, 3.7)]
        ds = ribbed_lathe(f'deepa{sx}', pp, 48, ribs=12, rib_depth=0.05, mat=brass); ds.location = (sx * 4.3, fy - 1.2, 0)
        for k in range(5):
            a = k * math.tau / 5
            fo = flame_obj(f'dsf{sx}_{k}', (sx * 4.3 + 0.42 * math.cos(a), fy - 1.2 + 0.42 * math.sin(a), 3.78), 0.05, 60.0)
        lp = point(f'dsl{sx}', (sx * 4.3, fy - 1.2, 4.1), 700, (1.0, 0.55, 0.22), 0.3); lp.location = (sx * 4.3, fy - 1.2, 4.1)
        G_l.append(lp)
    # guardian lions flanking the steps
    lions = [lion('gl1', (-6.2, fy - 3.4, 0.0), -90, 3.0, None), lion('gl2', (6.2, fy - 3.4, 0.0), -90, 3.0, None)]
    # Aruna stambha (monolithic pillar)
    pr = [(0.0, 0), (1.2, 0), (1.2, 1.2), (0.95, 1.4), (0.95, 2.2), (0.62, 2.6)]
    for k in range(30):
        pr.append((0.62 - 0.12 * k / 29, 2.6 + 8.5 * k / 29))
    pr += [(0.75, 11.3), (0.8, 11.8), (0.45, 12.1), (0.0, 12.15)]
    stb = ribbed_lathe('aruna_stambha', pr, 96, ribs=16, rib_depth=0.05, mat=st)
    stb.location = (0, fy - 16, 0)
    return dict(doors=doors, recess=rec, glow=gp, light=li, fy=fy, top=ztop, lions=lions)


def set_doors(G, t):
    """t: 0 open .. 1 closed"""
    a = math.radians(95) * (1 - ease(t))
    G['doors'][0].rotation_euler = (0, 0, a)
    G['doors'][1].rotation_euler = (0, 0, -a)
    G['light'].data.energy = 9000 * (1 - ease(t)) + 50


# ---------------------------------------------------------------- cyclone on the globe
def cyclone_mat():
    m, nt = mat_new('cyclone_clouds')
    uv = nt.new('ShaderNodeUVMap')
    sub = nt.new('ShaderNodeVectorMath', operation='SUBTRACT'); nt.ln(uv, sub); sub.inputs[1].default_value = (0.5, 0.5, 0)
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.ln(sub, sep)
    r = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.ln(sub, r)
    lr = nt.new('ShaderNodeMath', operation='LOGARITHM', i_1=2.718); rmx = nt.new('ShaderNodeMath', operation='MAXIMUM', i_1=0.004); nt.ln(r, rmx, 1, 0); nt.ln(rmx, lr)
    tw = nt.new('ShaderNodeValue', name='cyc_t'); tw.outputs[0].default_value = 0.0
    ang = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=-2.6); nt.ln(lr, ang); nt.ln(tw, ang, 0, 2)
    vr = nt.new('ShaderNodeVectorRotate', rotation_type='Z_AXIS'); nt.ln(sub, vr); nt.ln(ang, vr, 0, 'Angle')
    sc = nt.new('ShaderNodeMapping', i_Scale=(9.0, 2.2, 1.0)); nt.ln(vr, sc)
    n1 = nt.new('ShaderNodeTexNoise', i_Scale=1.6, i_Detail=10.0, i_Roughness=0.62); nt.ln(sc, n1)
    n2 = nt.new('ShaderNodeTexNoise', i_Scale=14.0, i_Detail=8.0, i_Roughness=0.6); nt.ln(vr, n2)
    mixn = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.4); nt.l.new(n2.outputs['Fac'], mixn.inputs[0]); nt.l.new(n1.outputs['Fac'], mixn.inputs[2])
    # radial envelope: dense core, spiral arms to edge, clear eye
    env = nt.new('ShaderNodeMapRange', i_1=0.42, i_2=0.06, interpolation_type='SMOOTHSTEP'); nt.ln(r, env, 1, 0)
    eye = nt.new('ShaderNodeMapRange', i_1=0.012, i_2=0.035, interpolation_type='SMOOTHSTEP'); nt.ln(r, eye, 1, 0)
    th = nt.new('ShaderNodeMapRange', i_1=0.62, i_2=0.95); nt.ln(mixn, th)
    core = nt.new('ShaderNodeMapRange', i_1=0.16, i_2=0.04, interpolation_type='SMOOTHSTEP'); nt.ln(r, core, 1, 0)
    a1 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(th, a1); nt.ln(env, a1, 0, 1)
    a2 = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.ln(a1, a2); nt.ln(core, a2, 0, 1)
    a3 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(a2, a3); nt.ln(eye, a3, 0, 1)
    kv = nt.new('ShaderNodeValue', name='cyc_k'); kv.outputs[0].default_value = 1.0
    a4 = nt.new('ShaderNodeMath', operation='MULTIPLY', use_clamp=True); nt.ln(a3, a4); nt.ln(kv, a4, 0, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=1.0); p.inputs['Base Color'].default_value = (0.95, 0.96, 1.0, 1)
    bp = nt.new('ShaderNodeBump', i_Strength=0.6, i_Distance=0.004); nt.ln(mixn, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
    tr = nt.new('ShaderNodeBsdfTransparent')
    mx = nt.new('ShaderNodeMixShader'); nt.ln(a4, mx); nt.ln(tr, mx, 0, 1); nt.ln(p, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    m.blend_method = 'HASHED'
    return m


def state_outline(state, r=1.0042, bev=0.0013, col=(1.0, 0.12, 0.06), st=10.0, alpha='odA'):
    d = json.load(open(f'{A}/geo/states.json'))
    pts = [tuple(dirll(la, lo, r)) for lo, la in d[state][::2]]
    return curve_obj('out_' + state, pts, bev, glow_mat('NOEM_out_' + state, col, st, alpha), cyclic=True)


def state_fill(state, r=1.0028, col=(1.0, 0.1, 0.04), st=2.5, alpha='odF'):
    """flat triangulated fill of the state polygon on the sphere (fan from centroid, fine for near-convex Odisha)"""
    d = json.load(open(f'{A}/geo/states.json'))[state][::3]
    cx = sum(p[0] for p in d) / len(d); cy = sum(p[1] for p in d) / len(d)
    import bmesh
    bm = bmesh.new()
    vs = [bm.verts.new(tuple(dirll(la, lo, r))) for lo, la in d]
    f = bm.faces.new(vs)
    bmesh.ops.triangulate(bm, faces=[f], quad_method='BEAUTY', ngon_method='EAR_CLIP')
    me = bpy.data.meshes.new('fill_' + state); bm.to_mesh(me); bm.free()
    ob = link(bpy.data.objects.new('fill_' + state, me)); ob.data.materials.append(glow_mat('NOEM_fill_' + state, col, st, alpha))
    return ob

# ======================================================================= reel64: GPS + Einstein + NavIC — shared 3D environment
# units: hero shots = metres (spacecraft near origin, Earth far away); map shots = Earth radius 1.0
EARTH_R = 6.371e6
GPS_R = 2.656e7


def space_world(stars=1.0, amb=(0.0, 0.0, 0.0), amb_k=0.0, milky=0.35):
    """black space, procedural star field visible to camera only (sharp points, varied brightness, faint milky band)"""
    w = bpy.data.worlds.new('W'); S.world = w; w.use_nodes = True
    nt = NT(w)
    for nd in list(nt.n): nt.n.remove(nd)
    tc = nt.new('ShaderNodeTexCoord')
    o = nt.new('ShaderNodeOutputWorld')
    acc = None
    for sc, thr, k in ((900.0, 0.86, 1.0), (380.0, 0.95, 3.0), (2200.0, 0.80, 0.45)):
        vo = nt.new('ShaderNodeTexVoronoi', i_Scale=sc); vo.feature = 'F1'
        nt.l.new(tc.outputs['Generated'], vo.inputs['Vector'])
        mr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.06, i_3=1.0, i_4=0.0); nt.l.new(vo.outputs['Distance'], mr.inputs[0])
        pw = nt.new('ShaderNodeMath', operation='POWER', i_1=14.0); nt.ln(mr, pw)
        sep = nt.new('ShaderNodeSeparateColor'); nt.l.new(vo.outputs['Color'], sep.inputs[0])
        rn = nt.new('ShaderNodeMath', operation='GREATER_THAN', i_1=thr); nt.l.new(sep.outputs[0], rn.inputs[0])
        br = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=k); nt.l.new(sep.outputs[1], br.inputs[0])
        a = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(pw, a); nt.ln(rn, a, 0, 1)
        b = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(a, b); nt.ln(br, b, 0, 1)
        if acc is None: acc = b
        else:
            ad = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(acc, ad); nt.ln(b, ad, 0, 1); acc = ad
    # faint milky band (tilted great circle) with noise
    vm = nt.new('ShaderNodeVectorMath', operation='DOT_PRODUCT'); nt.l.new(tc.outputs['Generated'], vm.inputs[0])
    vm.inputs[1].default_value = (0.25, -0.45, 0.86)
    ab = nt.new('ShaderNodeMath', operation='ABSOLUTE'); nt.l.new(vm.outputs['Value'], ab.inputs[0])
    band = nt.new('ShaderNodeMapRange', i_1=0.28, i_2=0.0); nt.ln(ab, band)
    nz = nt.new('ShaderNodeTexNoise', i_Scale=6.0, i_Detail=10.0, i_Roughness=0.62); nt.l.new(tc.outputs['Generated'], nz.inputs['Vector'])
    nzr = nt.new('ShaderNodeMapRange', i_1=0.42, i_2=0.75); nt.l.new(nz.outputs['Fac'], nzr.inputs[0])
    bm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(band, bm); nt.ln(nzr, bm, 0, 1)
    bm2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.012 * milky); nt.ln(bm, bm2)
    sv = nt.new('ShaderNodeValue', name='stars'); sv.outputs[0].default_value = stars
    st = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(acc, st); nt.ln(sv, st, 0, 1)
    st2 = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(st, st2); nt.ln(bm2, st2, 0, 1)
    bs = nt.new('ShaderNodeBackground', i_Color=(0.85, 0.9, 1.0, 1)); nt.ln(st2, bs, 0, 1)
    ba = nt.new('ShaderNodeBackground', i_Strength=amb_k); ba.inputs[0].default_value = (*amb, 1)
    lp = nt.new('ShaderNodeLightPath')
    mx = nt.new('ShaderNodeMixShader'); nt.l.new(lp.outputs['Is Camera Ray'], mx.inputs[0]); nt.ln(ba, mx, 0, 1); nt.ln(bs, mx, 0, 2)
    nt.ln(mx, o)
    return w


def earth_night_mat(sun_dir, night_k=2.2, day_k=1.0):
    """earth_mat + city lights on the night side + warm terminator; returns material"""
    m = earth_mat()
    nt = NT(m)
    p = [n for n in nt.n if n.type == 'BSDF_PRINCIPLED'][0]
    uv = [n for n in nt.n if n.type == 'UVMAP'][0]
    nl = tex(nt, f'{A}/earth/night4k.jpg', uv)
    geo = nt.new('ShaderNodeNewGeometry')
    dt = nt.new('ShaderNodeVectorMath', operation='DOT_PRODUCT'); nt.l.new(geo.outputs['Normal'], dt.inputs[0])
    dt.inputs[1].default_value = tuple(Vector(sun_dir).normalized())
    msk = nt.new('ShaderNodeMapRange', i_1=0.02, i_2=-0.18, interpolation_type='SMOOTHSTEP'); nt.l.new(dt.outputs['Value'], msk.inputs[0])
    gam = nt.new('ShaderNodeGamma', i_Gamma=1.6); nt.l.new(nl.outputs[0], gam.inputs[0])
    tint = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(gam.outputs[0], tint.inputs[6]); tint.inputs[7].default_value = (1.0, 0.72, 0.42, 1)
    for l_ in list(p.inputs['Emission Color'].links) + list(p.inputs['Emission Strength'].links): nt.l.remove(l_)
    nt.l.new(tint.outputs[2], p.inputs['Emission Color'])
    nk = nt.new('ShaderNodeValue', name='nightk'); nk.outputs[0].default_value = night_k
    em = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(msk, em); nt.ln(nk, em, 0, 1)
    nt.ln(em, p, 0, 'Emission Strength')
    m['sk'] = 'clean'
    return m


def globe64(center=(0, 0, 0), R=1.0, sun_dir=(1, 0.3, 0.1), night_k=2.2, cloudk=0.55, sun_w=4.2, india=False, seg=None, atmo_k=2.0, rot_z=0.0):
    """unit earth (day+night, clouds, atmosphere) parented to an empty scaled R at center. Returns dict"""
    seg = seg or (384 if not LOW else 160)
    sd = Vector(sun_dir).normalized()
    root = link(bpy.data.objects.new('earth_root', None))
    ea = sphere('earth', 1.0, seg, seg // 2); ea.data.materials.append(earth_night_mat(sd, night_k))
    cl = sphere('clouds', 1.006, 256, 128); cl.data.materials.append(cloud_mat(cloudk)); cl.visible_shadow = False
    at = sphere('atmo', 1.025, 192, 96); at.data.materials.append(atmo_mat(sd, kk=atmo_k)); at.visible_shadow = False
    obs = [ea, cl, at]
    R_ = dict(earth=ea, clouds=cl, atmo=at, root=root)
    if india:
        ip = patch('india', 1.0015, 4.0, 40.0, 64.0, 100.0, 700 if not LOW else 300)
        ip.data.materials.append(india_mat()); R_['india'] = ip; obs.append(ip)
    for o in obs: o.parent = root
    root.location = Vector(center); root.scale = (R,) * 3; root.rotation_euler = (0, 0, rot_z)
    sl = bpy.data.lights.new('Sun', 'SUN'); sl.energy = sun_w; sl.angle = math.radians(0.53); sl.color = (1.0, 0.97, 0.93)
    so = link(bpy.data.objects.new('Sun', sl)); so.rotation_euler = (-sd).to_track_quat('-Z', 'Y').to_euler()
    R_['sun'] = so
    return R_


def ll_world(R_, lat, lon, alt=0.0):
    """world position of lat/lon (+alt in earth radii) on a globe64 dict"""
    rt = R_['root']; bpy.context.view_layer.update()
    return rt.matrix_world @ dirll(lat, lon, 1.0 + alt)


# ---------------------------------------------------------------- spacecraft materials
def mli_gold_mat(name='mli_gold', col=(1.0, 0.66, 0.26), rough=None, crinkle=0.55, scale=2.2):
    rough = rough if rough is not None else float(os.environ.get('GROUGH', '0.22'))
    """crinkled multi-layer-insulation gold foil: faceted wrinkles (voronoi facets + distorted noise) -> sun sparkle"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    p = nt.new('ShaderNodeBsdfPrincipled', i_Metallic=1.0)
    n1 = nt.new('ShaderNodeTexNoise', i_Scale=scale, i_Detail=4.0, i_Roughness=0.55, i_Distortion=1.6); nt.l.new(tc.outputs['Object'], n1.inputs['Vector'])
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=scale * 2.6); vo.feature = 'F1'; nt.l.new(tc.outputs['Object'], vo.inputs['Vector'])
    vo2 = nt.new('ShaderNodeTexVoronoi', i_Scale=scale * 0.8); vo2.feature = 'DISTANCE_TO_EDGE'; nt.l.new(tc.outputs['Object'], vo2.inputs['Vector'])
    sc_ = nt.new('ShaderNodeSeparateColor'); nt.l.new(vo.outputs['Color'], sc_.inputs[0])
    h = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.5); nt.l.new(n1.outputs['Fac'], h.inputs[0]); nt.l.new(sc_.outputs[0], h.inputs[2])
    seam = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.04, i_3=-0.4, i_4=0.0); nt.l.new(vo2.outputs['Distance'], seam.inputs[0])
    h2 = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(h, h2); nt.ln(seam, h2, 0, 1)
    bp = nt.new('ShaderNodeBump', i_Strength=crinkle, i_Distance=0.04); nt.ln(h2, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
    rr = nt.new('ShaderNodeMapRange', i_3=rough * 0.5, i_4=rough * 2.6); nt.l.new(n1.outputs['Fac'], rr.inputs[0]); nt.ln(rr, p, 0, 'Roughness')
    cc = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(sc_.outputs[1], cc.inputs[0]); cc.inputs[6].default_value = (*col, 1)
    cc.inputs[7].default_value = (min(1, col[0] * 1.0), col[1] * 0.78, col[2] * 0.55, 1); nt.l.new(cc.outputs[2], p.inputs['Base Color'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    m['sk'] = 'clean'
    return m


def solar_mat(name='solar', cells=(14, 10), base=(0.012, 0.02, 0.06), retro=False):
    """solar array: dark blue cells with silver busbar grid, glossy cover glass, back = white kapton (backfacing)"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sep.inputs[0])
    def grid(axis, n, w):
        mu = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=n); nt.l.new(sep.outputs[axis], mu.inputs[0])
        fr = nt.new('ShaderNodeMath', operation='FRACT'); nt.ln(mu, fr)
        d = nt.new('ShaderNodeMath', operation='SUBTRACT', i_1=0.5); nt.ln(fr, d)
        ab = nt.new('ShaderNodeMath', operation='ABSOLUTE'); nt.ln(d, ab)
        g = nt.new('ShaderNodeMath', operation='GREATER_THAN', i_1=0.5 - w); nt.ln(ab, g)
        return g
    gx = grid(0, cells[0], 0.035); gy = grid(1, cells[1], 0.03)
    fine = grid(1, cells[1] * 8, 0.06)
    gm = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.ln(gx, gm); nt.ln(gy, gm, 0, 1)
    fm = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.35); nt.ln(fine, fm)
    gt = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.ln(gm, gt); nt.ln(fm, gt, 0, 1)
    nz = nt.new('ShaderNodeTexNoise', i_Scale=40.0, i_Detail=2.0); nt.l.new(tc.outputs['UV'], nz.inputs['Vector'])
    cv = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(nz.outputs['Fac'], cv.inputs[0])
    b2 = (0.03, 0.02, 0.07) if retro else (0.02, 0.035, 0.10)
    cv.inputs[6].default_value = (*base, 1); cv.inputs[7].default_value = (*b2, 1)
    col = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(gt, col); nt.l.new(cv.outputs[2], col.inputs[6]); col.inputs[7].default_value = (0.55, 0.56, 0.58, 1)
    p = nt.new('ShaderNodeBsdfPrincipled'); nt.l.new(col.outputs[2], p.inputs['Base Color'])
    met = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.7, i_2=0.15); nt.ln(gt, met); nt.ln(met, p, 0, 'Metallic')
    p.inputs['Roughness'].default_value = 0.16
    p.inputs['Coat Weight'].default_value = 0.6; p.inputs['Coat Roughness'].default_value = 0.04
    # back side
    pb = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.55); pb.inputs['Base Color'].default_value = (0.62, 0.6, 0.55, 1)
    geo = nt.new('ShaderNodeNewGeometry')
    mx = nt.new('ShaderNodeMixShader'); nt.l.new(geo.outputs['Backfacing'], mx.inputs[0]); nt.ln(p, mx, 0, 1); nt.ln(pb, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    m['sk'] = 'clean'
    return m


def osr_mat(name='osr'):
    """optical solar reflector radiator: mirror tiles grid"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    br = nt.new('ShaderNodeTexBrick', i_Scale=6.0, i_Mortar__Size=0.02, offset=0.0)
    nt.l.new(tc.outputs['Object'], br.inputs['Vector'])
    br.inputs['Color1'].default_value = (0.9, 0.92, 0.95, 1); br.inputs['Color2'].default_value = (0.8, 0.82, 0.86, 1); br.inputs['Mortar'].default_value = (0.08, 0.08, 0.09, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Metallic=1.0, i_Roughness=0.08); nt.l.new(br.outputs['Color'], p.inputs['Base Color'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    m['sk'] = 'clean'
    return m


def _bx(name, size, loc, mat, parent, bevel=0.0):
    b = box(name, size, loc, mat=mat, bevel=bevel); b.parent = parent; return b


def helix_pts(r=0.06, h=0.42, turns=5.5, n=90):
    return [(r * math.cos(t * turns * math.tau), r * math.sin(t * turns * math.tau), h * t) for t in np.linspace(0, 1, n)]


def gps_sat(name='gps', kind='gps3', sc=1.0, lod=0, hollow=False):
    """procedural navigation satellite. local frame: nadir (antennas) = -Z, solar wings along +-Y.
    kind: 'gps3' (gold bus, 12-helix L-band array, 3 panels/wing), 'navic' (I-1K bus, 2 panels/wing, S-band array),
          'nts2' (1977 retro: silver/black bus, 2 square panels/wing)"""
    root = link(bpy.data.objects.new(name, None))
    gold = mli_gold_mat(name + '_mli', col=(1.0, 0.60, 0.20) if kind != 'nts2' else (0.85, 0.80, 0.70), rough=None if kind != 'nts2' else 0.35)
    silver = principled_mat(name + '_alu', (0.80, 0.80, 0.82), rough=0.28, metal=1.0); silver['sk'] = 'clean'
    white = principled_mat(name + '_white', (0.78, 0.77, 0.74), rough=0.5); white['sk'] = 'clean'
    black = principled_mat(name + '_black', (0.02, 0.02, 0.022), rough=0.45); black['sk'] = 'clean'
    osr = osr_mat(name + '_osr')
    if kind == 'gps3':
        bx, by, bz = 2.2, 1.8, 2.6; npan, pw, ph = 3, 2.0, 2.4
    elif kind == 'navic':
        bx, by, bz = 1.6, 1.5, 1.6; npan, pw, ph = 2, 1.7, 1.9
    else:
        bx, by, bz = 1.4, 1.4, 1.2; npan, pw, ph = 2, 1.5, 1.5
    side = gold if kind != 'nts2' else silver
    door = None
    if not hollow:
        body = _bx(name + '_bus', (bx, by, bz), (0, 0, 0), side, root, bevel=0.01)
    else:
        t_ = 0.03; dark = principled_mat(name + '_in', (0.018, 0.018, 0.02), rough=0.55); dark['sk'] = 'clean'
        body = _bx(name + '_bk', (t_, by, bz), (-bx / 2 + t_ / 2, 0, 0), side, root)
        for sy in (-1, 1): _bx(f'{name}_sd{sy}', (bx, t_, bz), (0, sy * (by / 2 - t_ / 2), 0), side, root)
        for sz in (-1, 1): _bx(f'{name}_tb{sz}', (bx, by, t_), (0, 0, sz * (bz / 2 - t_ / 2)), side, root)
        # inner liner (dark) so the inside reads as an equipment bay
        _bx(name + '_l0', (0.01, by - 0.1, bz - 0.1), (-bx / 2 + 0.05, 0, 0), dark, root)
        for sy in (-1, 1): _bx(f'{name}_l{sy}', (bx - 0.1, 0.01, bz - 0.1), (0, sy * (by / 2 - 0.05), 0), dark, root)
        for sz in (-1, 1): _bx(f'{name}_lz{sz}', (bx - 0.1, by - 0.1, 0.01), (0, 0, sz * (bz / 2 - 0.05)), dark, root)
        hinge = link(bpy.data.objects.new(name + '_hinge', None)); hinge.parent = root; hinge.location = (bx / 2, by / 2, 0)
        door = _bx(name + '_door', (t_, by, bz), (t_ / 2, -by / 2, 0), side, hinge)
        door = hinge
    # radiator panels on +-Y faces (where wings attach) and dark band
    for sy in (-1, 1):
        _bx(f'{name}_osr{sy}', (bx * 0.92, 0.02, bz * 0.82), (0, sy * (by / 2 + 0.011), 0), osr, root)
    if kind == 'nts2':
        for sx in (-1, 1):
            _bx(f'{name}_blk{sx}', (0.02, by * 0.9, bz * 0.5), (sx * (bx / 2 + 0.011), 0, 0.05), black, root)
    # top deck + thruster nozzles + small whip antennas
    _bx(name + '_top', (bx * 0.98, by * 0.98, 0.04), (0, 0, bz / 2 + 0.02), white if kind != 'nts2' else black, root)
    for i, (dx, dy) in enumerate(((0.35, 0.3), (-0.35, 0.3), (0.35, -0.3), (-0.35, -0.3))):
        c = cyl(f'{name}_thr{i}', 0.045, 0.12, (dx * bx, dy * by, bz / 2 + 0.1), mat=silver); c.parent = root
    # nadir antenna deck
    deck = _bx(name + '_deck', (bx * 0.96, by * 0.96, 0.05), (0, 0, -bz / 2 - 0.025), white, root)
    hel_mat = principled_mat(name + '_hel', (0.86, 0.86, 0.88), rough=0.2, metal=1.0); hel_mat['sk'] = 'clean'
    cup_mat = principled_mat(name + '_cup', (0.85, 0.84, 0.8), rough=0.35, metal=0.6); cup_mat['sk'] = 'clean'
    z0 = -bz / 2 - 0.05
    if kind in ('gps3', 'nts2'):
        ring = [(0.0, 0.0, 4, 0.22), (0.0, 0.0, 8, 0.55)] if kind == 'gps3' else [(0, 0, 4, 0.18), (0, 0, 8, 0.42)]
        k = 0
        if lod: ring = []
        for cx, cy, n, r in ring:
            for j in range(n):
                a = j / n * math.tau + (0.39 if n == 4 else 0.0)
                px, py = cx + r * math.cos(a), cy + r * math.sin(a)
                cu = cyl(f'{name}_cup{k}', 0.085, 0.05, (px, py, z0 - 0.02), mat=cup_mat); cu.parent = root
                pts = [(px + x, py + y, z0 - 0.04 - zz) for x, y, zz in helix_pts(0.05, 0.36 if kind == 'gps3' else 0.3, 6.0, 110)]
                hx = curve_obj(f'{name}_hx{k}', pts, 0.006, hel_mat, sides=6); hx.parent = root
                k += 1
        # UHF crosslink: big helix on a mast at the edge
        if lod:
            cyl(name + '_arr', 0.75, 0.3, (0, 0, z0 - 0.15), mat=hel_mat).parent = root
        else:
            pts = [(bx * 0.36 + x, -by * 0.3 + y, z0 - zz) for x, y, zz in helix_pts(0.11, 0.7, 5.0, 140)]
            curve_obj(name + '_uhf', pts, 0.01, hel_mat, sides=6).parent = root
        cyl(name + '_uhfb', 0.15, 0.06, (bx * 0.36, -by * 0.3, z0 - 0.03), mat=white).parent = root
    else:   # navic: flat S-band phased array + L5 helix + laser retro reflector
        pa = _bx(name + '_parr', (0.9, 0.9, 0.05), (0, 0.1, z0 - 0.03), principled_mat(name + '_pa', (0.75, 0.74, 0.7), 0.45), root)
        pts = [(-0.5 + x, -0.45 + y, z0 - zz) for x, y, zz in helix_pts(0.09, 0.5, 5.0, 120)]
        curve_obj(name + '_l5', pts, 0.008, hel_mat, sides=6).parent = root
        lr = cyl(name + '_lrr', 0.12, 0.05, (0.5, -0.5, z0 - 0.03), mat=principled_mat(name + '_lr', (0.5, 0.55, 0.65), 0.05, 1.0)); lr.parent = root
        d = lathe(name + '_dish', [(0.0, 0.0), (0.18, 0.03), (0.3, 0.1)], 48, mat=white); d.parent = root
        d.location = (0, 0, bz / 2 + 0.05)
    # solar wings
    sol = solar_mat(name + '_sol', retro=(kind == 'nts2'))
    wings = []
    for sy in (-1, 1):
        wp = link(bpy.data.objects.new(f'{name}_wing{sy}', None)); wp.parent = root; wp.location = (0, sy * (by / 2 + 0.02), 0)
        yk = cyl(f'{name}_yoke{sy}', 0.035, 0.9, (0, sy * 0.45, 0), mat=silver, rot=(90, 0, 0)); yk.parent = wp
        y0 = 0.9
        for j in range(npan):
            cy_ = sy * (y0 + pw / 2 + j * (pw + 0.08))
            pl = plane(f'{name}_pan{sy}_{j}', ph, pw, (0, cy_, 0), rot=(0, 90, 0), mat=sol)
            pl.parent = wp
            sol_d = pl.modifiers.new('sd', 'SOLIDIFY'); sol_d.thickness = 0.025
            fr = _bx(f'{name}_frm{sy}_{j}', (0.03, pw, ph), (0.0, cy_, 0), silver, wp); fr.scale = (1.0, 1.0, 1.0); fr.hide_render = True
        wings.append(wp)
    root.scale = (sc,) * 3
    return dict(root=root, wings=wings, bus=body, dims=(bx, by, bz), door=door)


def wings_to_sun(G, sun_dir):
    """rotate wings about local Y so the cell side faces the sun"""
    bpy.context.view_layer.update()
    Ml = G['root'].matrix_world.to_3x3().inverted()
    d = (Ml @ Vector(sun_dir)).normalized()
    th = math.atan2(-d.z, d.x)
    for w in G['wings']: w.rotation_euler = (0, th, 0)


def earthshine(loc, tgt, w=40.0, size=30.0, col=(0.55, 0.7, 1.0)):
    return area('earthshine', loc, tgt, w, col, size)


def atomic_clock(name='aclk', loc=(0, 0, 0), parent=None, col=(0.55, 0.35, 1.0)):
    """rubidium clock physics package: steel end blocks, glass resonance cell with glowing plasma core,
    copper C-field coil wound around it; returns dict(glow mat, light)"""
    root = link(bpy.data.objects.new(name, None)); root.location = Vector(loc)
    if parent: root.parent = parent
    steel = principled_mat(name + '_st', (0.62, 0.63, 0.65), rough=0.3, metal=1.0); steel['sk'] = 'clean'
    dark = principled_mat(name + '_dk', (0.05, 0.05, 0.055), rough=0.4, metal=0.5); dark['sk'] = 'clean'
    cop = principled_mat(name + '_cu', (0.95, 0.45, 0.22), rough=0.25, metal=1.0); cop['sk'] = 'clean'
    for sx in (-1, 1):
        e = cyl(f'{name}_end{sx}', 0.2, 0.22, (sx * 0.34, 0, 0), mat=steel, rot=(0, 90, 0)); e.parent = root
        r_ = cyl(f'{name}_rim{sx}', 0.215, 0.03, (sx * 0.22, 0, 0), mat=dark, rot=(0, 90, 0)); r_.parent = root
    gm = glow_mat(name + '_glow', col, 30.0)
    core = cyl(name + '_core', 0.06, 0.4, (0, 0, 0), mat=gm, rot=(0, 90, 0)); core.parent = root
    halo = sph(name + '_halo', 0.13, (0, 0, 0), mat=signal_shell_mat(name + '_hm', col, 2.0, alpha_name=name + '_hA', pwr=1.5)); halo.parent = root
    halo.scale = (1.6, 1.0, 1.0)
    win = cyl(name + '_win', 0.15, 0.44, (0, 0, 0), mat=glass_mat(name + '_glass', (0.92, 0.95, 1.0)), rot=(0, 90, 0)); win.parent = root
    pts = [(-0.2 + 0.4 * t, 0.165 * math.cos(t * 9 * math.tau), 0.165 * math.sin(t * 9 * math.tau)) for t in np.linspace(0, 1, 400)]
    co = curve_obj(name + '_coil', pts, 0.006, cop, sides=6); co.parent = root
    for i, x in enumerate((-0.12, 0.12)):
        st_ = box(f'{name}_strut{i}', (0.02, 0.03, 0.34), (x, 0, -0.03), mat=steel); st_.parent = root; st_.hide_render = True
    lt = point(name + '_lt', (0, 0, 0), 60.0, col, 0.04); lt.parent = root
    return dict(root=root, glow=gm, light=lt, body=core)


def signal_shell_mat(name, col=(0.35, 0.8, 1.0), strength=3.0, alpha_name=None, pwr=3.0):
    """thin expanding wavefront: rim-bright additive shell"""
    m, nt = mat_new(name)
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.5)
    inv2 = nt.new('ShaderNodeMath', operation='POWER', i_1=pwr); nt.l.new(lw.outputs['Facing'], inv2.inputs[0])
    av = nt.new('ShaderNodeValue', name=alpha_name or (name + 'A')); av.outputs[0].default_value = 1.0
    a = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(inv2, a); nt.ln(av, a, 0, 1)
    a2 = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=strength, i_2=0.0); nt.ln(a, a2)
    # concentric ripple bands across the shell (object space radius)
    em = nt.new('ShaderNodeEmission'); em.inputs[0].default_value = (*col, 1); nt.ln(a2, em, 0, 'Strength')
    tr = nt.new('ShaderNodeBsdfTransparent')
    ad = nt.new('ShaderNodeAddShader'); nt.ln(tr, ad, 0, 0); nt.ln(em, ad, 0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(ad, o)
    m.blend_method = 'BLEND'
    return m


def beam_line_mat(name, col=(0.35, 0.85, 1.0), strength=6.0, prog_name=None, alpha_name=None, dash=0.0):
    """signal line from satellite to ground: grows with prog (uv u), optional travelling dashes"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sep.inputs[0])
    pv = nt.new('ShaderNodeValue', name=prog_name or (name + 'P')); pv.outputs[0].default_value = 1.0
    lt = nt.new('ShaderNodeMath', operation='LESS_THAN'); nt.l.new(sep.outputs[0], lt.inputs[0]); nt.ln(pv, lt, 0, 1)
    av = nt.new('ShaderNodeValue', name=alpha_name or (name + 'A')); av.outputs[0].default_value = 1.0
    a = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(lt, a); nt.ln(av, a, 0, 1)
    if dash > 0:
        ph = nt.new('ShaderNodeValue', name=name + 'D'); ph.outputs[0].default_value = 0.0
        sb = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.l.new(sep.outputs[0], sb.inputs[0]); nt.ln(ph, sb, 0, 1)
        mu = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=dash); nt.ln(sb, mu)
        fr = nt.new('ShaderNodeMath', operation='FRACT'); nt.ln(mu, fr)
        pw = nt.new('ShaderNodeMath', operation='POWER', i_1=2.0); nt.ln(fr, pw)
        mx = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.75, i_2=0.25); nt.ln(pw, mx)
        a2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(a, a2); nt.ln(mx, a2, 0, 1); a = a2
    em = nt.new('ShaderNodeEmission', i_Strength=strength); em.inputs[0].default_value = (*col, 1)
    tr = nt.new('ShaderNodeBsdfTransparent')
    mx = nt.new('ShaderNodeMixShader'); nt.ln(a, mx); nt.ln(tr, mx, 0, 1); nt.ln(em, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    m.blend_method = 'BLEND'
    return m


def set_col(mat, col):
    for n in mat.node_tree.nodes:
        if n.type == 'EMISSION': n.inputs[0].default_value = (*col, 1)


def circle_pts(r, n=256, tilt=0.0, raan=0.0, z=0.0):
    out = []
    for i in range(n):
        a = i / n * math.tau
        v = Vector((r * math.cos(a), r * math.sin(a), z))
        v = Matrix.Rotation(raan, 3, 'Z') @ Matrix.Rotation(tilt, 3, 'X') @ v
        out.append(tuple(v))
    return out


def orbit_pos(r, tilt, raan, ang):
    v = Vector((r * math.cos(ang), r * math.sin(ang), 0))
    return Matrix.Rotation(raan, 3, 'Z') @ Matrix.Rotation(tilt, 3, 'X') @ v


def orbit_vel(r, tilt, raan, ang):
    v = Vector((-math.sin(ang), math.cos(ang), 0))
    return (Matrix.Rotation(raan, 3, 'Z') @ Matrix.Rotation(tilt, 3, 'X') @ v).normalized()


def orient_sat(ob, pos, vel, earth_c=(0, 0, 0), wing_sun=None):
    """nadir (-Z local) to earth centre, +X along velocity"""
    nad = (Vector(earth_c) - Vector(pos)).normalized()
    z = -nad; x = (Vector(vel) - z * Vector(vel).dot(z)).normalized(); y = z.cross(x)
    M = Matrix((x, y, z)).transposed()
    ob.rotation_euler = M.to_euler()
    ob.location = Vector(pos)


def clock_face(name, loc, size=1.0, col=(0.35, 0.85, 1.0), dial=(0.02, 0.025, 0.035), parent=None):
    """3D clock: metal bezel, dark glass dial, glowing ticks + hands (hour / minute / second). facing +Z local"""
    root = link(bpy.data.objects.new(name, None)); root.location = Vector(loc); root.scale = (size,) * 3
    if parent: root.parent = parent
    steel = principled_mat(name + '_bz', (0.75, 0.75, 0.78), rough=0.18, metal=1.0); steel['sk'] = 'clean'
    bz = lathe(name + '_bezel', [(0.0, -0.06), (1.0, -0.06), (1.08, -0.02), (1.08, 0.05), (1.0, 0.08), (0.96, 0.03)], 96, mat=steel, cap_bot=True)
    bz.parent = root
    dm = principled_mat(name + '_dial', dial, rough=0.35); dm['sk'] = 'clean'
    d = cyl(name + '_dl', 0.97, 0.02, (0, 0, 0.0), mat=dm, verts=96); d.parent = root
    tm = glow_mat(name + '_tick', col, 8.0)
    for i in range(60):
        a = i / 60 * math.tau; big = i % 5 == 0
        L = 0.16 if big else 0.06; w = 0.035 if big else 0.012
        t = box(f'{name}_t{i}', (w, L, 0.01), (0.84 * math.sin(a), 0.84 * math.cos(a), 0.016), mat=tm)
        t.rotation_euler = (0, 0, -a); t.parent = root
    hands = {}
    hm = glow_mat(name + '_hand', (1.0, 0.97, 0.92), 6.0)
    sm = glow_mat(name + '_sec', col, 14.0)
    for nm, L, w, z, mat in (('h', 0.48, 0.06, 0.03, hm), ('m', 0.72, 0.04, 0.04, hm), ('s', 0.82, 0.014, 0.05, sm)):
        piv = link(bpy.data.objects.new(f'{name}_{nm}', None)); piv.parent = root; piv.location = (0, 0, z)
        h = box(f'{name}_{nm}b', (w, L, 0.008), (0, L / 2 - 0.08, 0), mat=mat); h.parent = piv
        hands[nm] = piv
    cap = cyl(name + '_cap', 0.05, 0.03, (0, 0, 0.06), mat=steel); cap.parent = root
    gl = cyl(name + '_glass', 1.0, 0.01, (0, 0, 0.075), mat=glass_mat(name + '_gl', (1, 1, 1), 0.02), verts=96); gl.parent = root
    gl.visible_shadow = False
    return dict(root=root, hands=hands, tick=tm, sec=sm)


def set_clock(C, t_sec):
    """t_sec = displayed time in seconds since 12:00"""
    C['hands']['s'].rotation_euler = (0, 0, -(t_sec % 60) / 60 * math.tau)
    C['hands']['m'].rotation_euler = (0, 0, -(t_sec % 3600) / 3600 * math.tau)
    C['hands']['h'].rotation_euler = (0, 0, -(t_sec % 43200) / 43200 * math.tau)


def face_cam(ob, cam_loc, up=(0, 0, 1)):
    d = (Vector(cam_loc) - ob.matrix_world.translation).normalized()
    ob.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()


def globe_face(R_, lat, lon, to_dir=(0, 0, 1), spin=0.0):
    """rotate earth root so that (lat,lon) points along to_dir (world); spin around that axis (deg)"""
    rt = R_['root']; rt.rotation_mode = 'QUATERNION'
    q = dirll(lat, lon).rotation_difference(Vector(to_dir).normalized())
    q = Quaternion(Vector(to_dir).normalized(), math.radians(spin)) @ q
    rt.rotation_quaternion = q
    bpy.context.view_layer.update()



def cone_tube(name, p0, p1, r0, r1, mat, sides=16, n=40):
    """tapered tube p0->p1 with uv u=0..1 along length"""
    p0 = Vector(p0); p1 = Vector(p1); d = (p1 - p0); L = d.length; T = d.normalized()
    ref = Vector((0, 0, 1)) if abs(T.z) < 0.9 else Vector((1, 0, 0))
    N = T.cross(ref).normalized(); B = T.cross(N)
    verts = []; faces = []; uvs = []
    for k in range(n):
        t = k / (n - 1); c = p0 + d * t; r = r0 + (r1 - r0) * t
        for s_ in range(sides):
            a = math.tau * s_ / sides; verts.append(tuple(c + (N * math.cos(a) + B * math.sin(a)) * r))
    for k in range(n - 1):
        for s_ in range(sides):
            a = k * sides + s_; b = k * sides + (s_ + 1) % sides
            faces.append((a, b, b + sides, a + sides))
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces)
    uv = me.uv_layers.new(name='UVMap')
    for poly in me.polygons:
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index; uv.data[li].uv = ((vi // sides) / (n - 1), (vi % sides) / sides)
    for poly in me.polygons: poly.use_smooth = True
    ob = link(bpy.data.objects.new(name, me)); ob.data.materials.append(mat)
    ob.visible_shadow = False
    return ob


def tfr(f):
    """local frame -> seconds"""
    return (f - 1) / 25.0


def ramp(t, a, b):
    return ease((t - a) / (b - a)) if b != a else float(t >= a)


def lerp3(a, b, t):
    return Vector(a).lerp(Vector(b), t)


def red_cyan(k):
    return tuple(lerp(c0, c1, k) for c0, c1 in zip((0.25, 0.85, 1.0), (1.0, 0.10, 0.04)))



def cone_tube_seg(name, p0, p1, r0, r1, mat, segs=24, sides=12, gamma=2.2):
    """long tapered beam as many short objects (local origin at each piece) -> avoids float precision artefacts.
    pieces are spaced with gamma so the near end is finely subdivided; uv u stays global 0..1"""
    p0 = Vector(p0); p1 = Vector(p1); d = p1 - p0; T = d.normalized()
    ref = Vector((0, 0, 1)) if abs(T.z) < 0.9 else Vector((1, 0, 0))
    N = T.cross(ref).normalized(); B = T.cross(N)
    obs = []
    for i in range(segs):
        ta = (i / segs) ** gamma; tb = ((i + 1) / segs) ** gamma
        ca = p0 + d * ta; cb = p0 + d * tb; mid = (ca + cb) / 2
        ra = r0 + (r1 - r0) * ta; rb = r0 + (r1 - r0) * tb
        verts = []; faces = []
        for (c, r) in ((ca, ra), (cb, rb)):
            for s_ in range(sides):
                a = math.tau * s_ / sides; verts.append(tuple(c - mid + (N * math.cos(a) + B * math.sin(a)) * r))
        for s_ in range(sides):
            a = s_; b = (s_ + 1) % sides; faces.append((a, b, b + sides, a + sides))
        me = bpy.data.meshes.new(f'{name}{i}'); me.from_pydata(verts, [], faces)
        uv = me.uv_layers.new(name='UVMap')
        for poly in me.polygons:
            for li in poly.loop_indices:
                vi = me.loops[li].vertex_index; uv.data[li].uv = (ta if vi < sides else tb, (vi % sides) / sides)
        for poly in me.polygons: poly.use_smooth = True
        ob = link(bpy.data.objects.new(f'{name}{i}', me)); ob.location = mid; ob.data.materials.append(mat); ob.visible_shadow = False
        obs.append(ob)
    return obs


def grid_mat(name, col=(0.3, 0.62, 1.0), st=2.0, r_fade=(7.0, 12.0), alpha_name=None):
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sep.inputs[0])
    cx = nt.new('ShaderNodeCombineXYZ'); nt.l.new(sep.outputs[0], cx.inputs[0]); nt.l.new(sep.outputs[1], cx.inputs[1])
    ln = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.ln(cx, ln)
    fd = nt.new('ShaderNodeMapRange', i_1=r_fade[0], i_2=r_fade[1], i_3=1.0, i_4=0.0); nt.l.new(ln.outputs['Value'], fd.inputs[0])
    av = nt.new('ShaderNodeValue', name=alpha_name or (name + 'A')); av.outputs[0].default_value = 1.0
    a = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(fd, a); nt.ln(av, a, 0, 1)
    em = nt.new('ShaderNodeEmission', i_Strength=st); em.inputs[0].default_value = (*col, 1)
    tr = nt.new('ShaderNodeBsdfTransparent')
    mx = nt.new('ShaderNodeMixShader'); nt.ln(a, mx); nt.ln(tr, mx, 0, 1); nt.ln(em, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    return m


def well_z(r, A=3.2, s=1.6, rmax=12.0):
    return -A / math.sqrt(1 + (r / s) ** 2) + A / math.sqrt(1 + (rmax / s) ** 2)


def spacetime_grid(n=33, size=24.0, bev=0.008, col=(0.22, 0.52, 1.0), st=1.3, A=3.2, s=1.6):
    m = grid_mat('NOEM_grid', col, st, (size * 0.3, size * 0.5), 'gridA')
    h = size / 2; obs = []
    for axis in (0, 1):
        for i in range(n):
            u = -h + size * i / (n - 1); pts = []
            for v in np.linspace(-h, h, 160):
                x, y = (u, v) if axis == 0 else (v, u)
                r = math.hypot(x, y); pts.append((x, y, well_z(r, A, s, h)))
            obs.append(curve_obj(f'grid{axis}_{i}', pts, bev, m, sides=5))
    for o in obs: o.visible_shadow = False
    return obs


def trail_mat(name, col=(1.0, 0.8, 0.4), st=8.0, alpha_name=None):
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sep.inputs[0])
    pw = nt.new('ShaderNodeMath', operation='POWER', i_1=2.5); nt.l.new(sep.outputs[0], pw.inputs[0])
    av = nt.new('ShaderNodeValue', name=alpha_name or (name + 'A')); av.outputs[0].default_value = 1.0
    a = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(pw, a); nt.ln(av, a, 0, 1)
    em = nt.new('ShaderNodeEmission', i_Strength=st); em.inputs[0].default_value = (*col, 1)
    tr = nt.new('ShaderNodeBsdfTransparent')
    mx = nt.new('ShaderNodeMixShader'); nt.ln(a, mx); nt.ln(tr, mx, 0, 1); nt.ln(em, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    return m


def status_light(name, loc, r=0.03, col=(0.2, 1.0, 0.35), st=4.0):
    m = glow_mat('NOEM_st_' + name, col, st, 'stA_' + name)
    o = sph('st_' + name, r, tuple(loc), mat=m, sub=3); o.visible_shadow = False
    return o, m


def nts2_sat(name='nts'):
    """NTS-2 (1977): octagonal copper-gold MLI body, silver radiator windows, long gravity-gradient boom with tip
    mass, conical horn + helix antennas below, two 3-panel wings"""
    root = link(bpy.data.objects.new(name, None))
    cop = mli_gold_mat(name + '_mli', col=(1.0, 0.45, 0.2), rough=0.2)
    silver = principled_mat(name + '_alu', (0.82, 0.82, 0.84), rough=0.25, metal=1.0); silver['sk'] = 'clean'
    white = principled_mat(name + '_white', (0.8, 0.79, 0.76), rough=0.45); white['sk'] = 'clean'
    osr = osr_mat(name + '_osr')
    R, H = 0.75, 1.0
    body = lathe(name + '_body', [(R, -H / 2), (R, H / 2)], 8, mat=cop, cap_bot=True, cap_top=True); body.parent = root
    for o in body.data.polygons: o.use_smooth = False
    for i in range(8):
        a = (i + 0.5) / 8 * math.tau
        if i % 2 == 0:
            p = _bx(f'{name}_rad{i}', (0.02, 0.42, 0.55), (math.cos(a) * R * 0.93, math.sin(a) * R * 0.93, 0.05), osr, root)
            p.rotation_euler = (0, 0, a)
    boom = cyl(name + '_boom', 0.012, 9.0, (0, 0, 0), mat=silver); boom.parent = root
    for sz in (-1, 1):
        sph(f'{name}_tip{sz}', 0.09, (0, 0, sz * 4.5), mat=silver).parent = root
    horn = lathe(name + '_horn', [(0.02, -H / 2 - 1.1), (0.22, -H / 2 - 0.05)], 32, mat=white, cap_bot=False, cap_top=True); horn.parent = root
    hel = principled_mat(name + '_hel', (0.85, 0.6, 0.3), rough=0.3, metal=1.0); hel['sk'] = 'clean'
    for i in range(4):
        a = i / 4 * math.tau + 0.4
        px, py = 0.45 * math.cos(a), 0.45 * math.sin(a)
        pts = [(px + x, py + y, -H / 2 - zz) for x, y, zz in helix_pts(0.05, 0.4, 5.0, 100)]
        curve_obj(f'{name}_hx{i}', pts, 0.006, hel, sides=6).parent = root
    for i, a in enumerate(np.linspace(0, math.tau, 6, endpoint=False)):
        w_ = cyl(f'{name}_whip{i}', 0.006, 0.35, (0.6 * math.cos(a), 0.6 * math.sin(a), H / 2 + 0.17), mat=silver); w_.parent = root
        w_.rotation_euler = (math.radians(25) * math.sin(a), -math.radians(25) * math.cos(a), 0)
    sol = solar_mat(name + '_sol', cells=(10, 8), retro=True)
    wings = []
    for sy in (-1, 1):
        wp = link(bpy.data.objects.new(f'{name}_wing{sy}', None)); wp.parent = root; wp.location = (0, sy * R, 0)
        yk = cyl(f'{name}_yoke{sy}', 0.03, 0.6, (0, sy * 0.3, 0), mat=silver, rot=(90, 0, 0)); yk.parent = wp
        for j in range(3):
            cy_ = sy * (0.6 + 0.55 + j * 1.15)
            pl = plane(f'{name}_pan{sy}_{j}', 1.3, 1.1, (0, cy_, 0), rot=(0, 90, 0), mat=sol); pl.parent = wp
            sd_ = pl.modifiers.new('sd', 'SOLIDIFY'); sd_.thickness = 0.02
        wings.append(wp)
    return dict(root=root, wings=wings, bus=body, dims=(2 * R, 2 * R, H), door=None)


# ---------------------------------------------------------------- Kargil terrain (SRTM via AWS terrain tiles + Sentinel-2 cloudless 2016, CC-BY EOX)
KG_PS = 32270.0 / 1024.0
KG_Z0 = 3000.0


def kg_h():
    return np.load(f'{A}/geo/kargil/h.npy')


def kg_xy(col, row):
    return ((col - 512) * KG_PS, (512 - row) * KG_PS)


def kg_height(x, y, H=None):
    H = kg_h() if H is None else H
    c = x / KG_PS + 512; r = 512 - y / KG_PS
    c0 = int(np.clip(math.floor(c), 0, 1022)); r0 = int(np.clip(math.floor(r), 0, 1022)); fc = c - c0; fr = r - r0
    v = (H[r0, c0] * (1 - fc) * (1 - fr) + H[r0, c0 + 1] * fc * (1 - fr) + H[r0 + 1, c0] * (1 - fc) * fr + H[r0 + 1, c0 + 1] * fc * fr)
    return float(v) - KG_Z0


def terrain_mesh(name, H, r0, r1, c0, c1, stride=1, dz=0.0):
    sub = H[r0:r1:stride, c0:c1:stride].astype(np.float32)
    nr, nc = sub.shape
    rows = np.arange(r0, r1, stride)[:nr]; cols = np.arange(c0, c1, stride)[:nc]
    X, Y = np.meshgrid((cols - 512) * KG_PS, (512 - rows) * KG_PS)
    co = np.stack([X, Y, sub - KG_Z0 + dz], -1).reshape(-1, 3).astype(np.float32)
    idx = np.arange(nr * nc, dtype=np.int32).reshape(nr, nc)
    q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(co)); me.vertices.foreach_set('co', co.ravel())
    nf = len(q); me.loops.add(nf * 4); me.loops.foreach_set('vertex_index', q.ravel())
    me.polygons.add(nf); me.polygons.foreach_set('loop_start', np.arange(0, nf * 4, 4, dtype=np.int32)); me.polygons.foreach_set('loop_total', np.full(nf, 4, dtype=np.int32))
    U, Vv = np.meshgrid(cols / 1024.0, 1.0 - rows / 1024.0)
    uv = np.stack([U.ravel(), Vv.ravel()], -1).astype(np.float32)
    me.uv_layers.new(name='UVMap'); me.uv_layers[0].data.foreach_set('uv', uv[q.ravel()].ravel())
    me.update(calc_edges=True); me.polygons.foreach_set('use_smooth', np.ones(nf, dtype=bool)); me.update()
    return link(bpy.data.objects.new(name, me))


def kargil_mat(name='kgmat', snow_z=4900.0 - KG_Z0):
    """Sentinel-2 macro colour x Poly Haven rock detail, altitude/slope snow, micro bump"""
    m, nt = mat_new(name)
    uv = nt.new('ShaderNodeUVMap')
    s2 = tex(nt, f'{A}/geo/kargil/s2.jpg', uv)
    tc = nt.new('ShaderNodeTexCoord')
    mp = nt.new('ShaderNodeMapping', i_Scale=(1 / 140.0, 1 / 140.0, 1 / 140.0)); nt.l.new(tc.outputs['Object'], mp.inputs['Vector'])
    def T(t, kind, nc, sc=1.0):
        n_ = nt.new('ShaderNodeTexImage'); n_.image = img(f'{A}/tex/{t}_{kind}.jpg', nc); n_.projection = 'BOX'; n_.projection_blend = 0.3
        if sc != 1.0:
            m2 = nt.new('ShaderNodeMapping', i_Scale=(sc, sc, sc)); nt.ln(mp, m2); nt.ln(m2, n_)
        else: nt.ln(mp, n_)
        return n_
    rk = T('aerial_rocks_02', 'Diffuse', False); rk2 = T('rock_face', 'Diffuse', False, 0.31)
    sn = T('snow_02', 'Diffuse', False, 2.0)
    rkn = T('aerial_rocks_02', 'nor_gl', True)
    # detail luminance ratio
    bw = nt.new('ShaderNodeRGBToBW'); nt.l.new(rk.outputs[0], bw.inputs[0])
    bw2 = nt.new('ShaderNodeRGBToBW'); nt.l.new(rk2.outputs[0], bw2.inputs[0])
    dl = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(bw, dl); nt.ln(bw2, dl, 0, 1)
    dn = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=5.0); nt.ln(dl, dn)
    dn2 = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.45, i_2=0.6); nt.ln(dn, dn2)
    dc = nt.new('ShaderNodeClamp', i_Min=0.7, i_Max=1.3); nt.ln(dn2, dc)
    bcn = nt.new('ShaderNodeBrightContrast', i_Bright=-0.06, i_Contrast=0.35); nt.l.new(s2.outputs[0], bcn.inputs['Color'])
    gmm = nt.new('ShaderNodeGamma', i_Gamma=1.35); nt.ln(bcn, gmm)
    sat = nt.new('ShaderNodeHueSaturation', i_Saturation=1.15, i_Value=0.9); nt.ln(gmm, sat, 0, 'Color')
    mc = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(sat.outputs[0], mc.inputs[6])
    cx = nt.new('ShaderNodeCombineColor'); nt.ln(dc, cx, 0, 0); nt.ln(dc, cx, 0, 1); nt.ln(dc, cx, 0, 2); nt.ln(cx, mc, 0, 7)
    # snow: altitude + flatness + noise, plus where sentinel is already white
    geo = nt.new('ShaderNodeNewGeometry'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Position'], sep.inputs[0])
    sn_n = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Normal'], sn_n.inputs[0])
    nz = nt.new('ShaderNodeTexNoise', i_Scale=0.004, i_Detail=8.0); nt.l.new(geo.outputs['Position'], nz.inputs['Vector'])
    zn = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=500.0, i_2=-250.0); nt.l.new(nz.outputs['Fac'], zn.inputs[0])
    za = nt.new('ShaderNodeMath', operation='ADD'); nt.l.new(sep.outputs['Z'], za.inputs[0]); nt.ln(zn, za, 0, 1)
    zr = nt.new('ShaderNodeMapRange', i_1=snow_z - 150, i_2=snow_z + 250); nt.ln(za, zr)
    fl = nt.new('ShaderNodeMapRange', i_1=0.55, i_2=0.8); nt.l.new(sn_n.outputs['Z'], fl.inputs[0])
    swh = nt.new('ShaderNodeRGBToBW'); nt.l.new(s2.outputs[0], swh.inputs[0])
    wr = nt.new('ShaderNodeMapRange', i_1=0.66, i_2=0.85); nt.ln(swh, wr)
    s1 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(zr, s1); nt.ln(fl, s1, 0, 1)
    smax = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.ln(s1, smax); nt.ln(wr, smax, 0, 1)
    snc = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(sn.outputs[0], snc.inputs[6]); snc.inputs[7].default_value = (1.05, 1.08, 1.15, 1)
    fin = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(smax, fin); nt.l.new(mc.outputs[2], fin.inputs[6]); nt.l.new(snc.outputs[2], fin.inputs[7])
    p = nt.new('ShaderNodeBsdfPrincipled'); nt.l.new(fin.outputs[2], p.inputs['Base Color'])
    rr = nt.new('ShaderNodeMapRange', i_3=0.85, i_4=0.45); nt.ln(smax, rr); nt.ln(rr, p, 0, 'Roughness')
    nm = nt.new('ShaderNodeNormalMap', i_Strength=0.5); nt.l.new(rkn.outputs[0], nm.inputs['Color']); nt.ln(nm, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    m['sk'] = 'clean'
    return m


def kargil_env(sun_elev=11.0, sun_rot=125.0, haze_col=(0.55, 0.64, 0.8), haze_k=1 / 32000.0):
    H = kg_h()
    mat = kargil_mat()
    near = terrain_mesh('kg_near', H, 170, 640, 0, 800, 1); near.data.materials.append(mat)
    far = terrain_mesh('kg_far', H, 0, 1024, 0, 1024, 4, dz=-25.0); far.data.materials.append(mat)
    sky_world(elev=sun_elev, rot=sun_rot, strength=0.45, alt=3500, dust=0.6, tint=(1.0, 0.95, 0.9))
    sn = sun_lamp(sun_elev, sun_rot, 3.2, (1.0, 0.8, 0.6), 0.6)
    add_haze(mat, haze_col, haze_k, 1.0)
    return H, near, far, sn


def valley_path(H, row_lo=280, row_hi=370, c0=40, c1=620, step=10, sm=5):
    """per column, row of minimum height in a band -> smoothed valley centreline (x, y, z_floor)"""
    pts = []
    for c in range(c0, c1, step):
        band = H[row_lo:row_hi, c]; r = row_lo + int(np.argmin(band))
        pts.append([c, r, float(band.min())])
    P = np.array(pts, np.float64)
    k = np.ones(sm) / sm
    for j in (1, 2):
        P[:, j] = np.convolve(np.pad(P[:, j], (sm // 2, sm // 2), mode='edge'), k, 'valid')
    return [Vector((*kg_xy(c, r), z - KG_Z0)) for c, r, z in P]

# ======================================================================= reel65: Chinakuri mine — materials, props, people, volumes
from mathutils import noise as mnoise
FONT = lambda n: f'{A}/fonts/{n}'


def tfr(f): return (f - 1) / 25.0
def ramp(t, a, b): return ease((t - a) / (b - a)) if b != a else float(t >= a)
def T0(sid): return SHOTS[sid][0] / 25.0       # global start (s) of a shot


def campath(c, t, P, focus=True):
    """P: [(time, loc, tgt)], eased piecewise path. sets camera + DOF focus"""
    if t <= P[0][0]: loc, tgt = Vector(P[0][1]), Vector(P[0][2])
    elif t >= P[-1][0]: loc, tgt = Vector(P[-1][1]), Vector(P[-1][2])
    else:
        for k in range(len(P) - 1):
            if P[k][0] <= t <= P[k + 1][0]:
                u = eio((t - P[k][0]) / (P[k + 1][0] - P[k][0]))
                loc = Vector(P[k][1]).lerp(Vector(P[k + 1][1]), u); tgt = Vector(P[k][2]).lerp(Vector(P[k + 1][2]), u)
                break
    look(c, loc, tgt)
    if focus and c.data.dof.use_dof: c.data.dof.focus_distance = (loc - tgt).length
    return loc, tgt


def smooth_path(t, T, a, b, c_=None):
    """single eased move a->b over [0,T] (constant-ish speed, soft ends)"""
    u = clamp(t / T); k = 0.5 - 0.5 * math.cos(math.pi * u)
    k = 0.35 * k + 0.65 * u      # mostly linear (no dead start), soft ends
    return Vector(a).lerp(Vector(b), k)


# ---------------------------------------------------------------- materials
_MC = {}


def tm(name, tex, scale=0.5, tint=None, rough=1.0, nrm=1.0, val=1.0, sat=1.0):
    if name in _MC: return _MC[name]
    m = tex_mat(name, tex, scale, tint=tint, rough_mul=rough, nrm=nrm, sat=sat, val=val)
    _MC[name] = m
    return m


def _principled(m):
    return [n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'][0]


def mix_dust(m, col=(0.52, 0.52, 0.5), zlo=0.2, zhi=2.2, amt=0.85, scale=1.6, rough=0.95):
    """stone-dust whitewash on lower walls (Indian coal mines are stone dusted)"""
    nt = NT(m); p = _principled(m)
    bc = p.inputs['Base Color']; src = bc.links[0].from_socket if bc.links else None
    tc = nt.new('ShaderNodeTexCoord'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sp.inputs[0])
    hz = nt.new('ShaderNodeMapRange', i_1=zhi, i_2=zlo, i_3=0.0, i_4=1.0); nt.l.new(sp.outputs['Z'], hz.inputs[0])
    nz = nt.new('ShaderNodeTexNoise', i_Scale=scale, i_Detail=10.0, i_Roughness=0.7); nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    nr = nt.new('ShaderNodeMapRange', i_1=0.38, i_2=0.62); nt.l.new(nz.outputs['Fac'], nr.inputs[0])
    f1 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(hz, f1); nt.ln(nr, f1, 0, 1)
    f2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=amt, use_clamp=True); nt.ln(f1, f2)
    mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(f2, mx, 0, 0)
    if src: nt.l.new(src, mx.inputs[6])
    mx.inputs[7].default_value = (*col, 1)
    nt.l.new(mx.outputs[2], bc)
    rs = p.inputs['Roughness']; rsrc = rs.links[0].from_socket if rs.links else None
    mr = nt.new('ShaderNodeMix', data_type='FLOAT'); nt.ln(f2, mr, 0, 0)
    if rsrc: nt.l.new(rsrc, mr.inputs[2])
    else: mr.inputs[2].default_value = rs.default_value
    mr.inputs[3].default_value = rough
    nt.l.new(mr.outputs[0], rs)
    return m


def wet_patches(m, thr=0.55, scale=0.35, dark=0.55):
    """puddles: low roughness + darker where noise > thr (reflections of mine lamps)"""
    nt = NT(m); p = _principled(m)
    tc = nt.new('ShaderNodeTexCoord')
    nz = nt.new('ShaderNodeTexNoise', i_Scale=scale, i_Detail=6.0, i_Roughness=0.55); nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    w = nt.new('ShaderNodeMapRange', i_1=thr, i_2=thr + 0.06); nt.l.new(nz.outputs['Fac'], w.inputs[0])
    rs = p.inputs['Roughness']; rsrc = rs.links[0].from_socket if rs.links else None
    mr = nt.new('ShaderNodeMix', data_type='FLOAT'); nt.ln(w, mr, 0, 0)
    if rsrc: nt.l.new(rsrc, mr.inputs[2])
    else: mr.inputs[2].default_value = rs.default_value
    mr.inputs[3].default_value = 0.04
    nt.l.new(mr.outputs[0], rs)
    bc = p.inputs['Base Color']; src = bc.links[0].from_socket if bc.links else None
    if src:
        mc = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); nt.ln(w, mc, 0, 0)
        nt.l.new(src, mc.inputs[6]); mc.inputs[7].default_value = (dark, dark, dark, 1); nt.l.new(mc.outputs[2], bc)
    # flatten normal in puddles
    nm = p.inputs['Normal']
    if nm.links:
        nsrc = nm.links[0].from_socket
        geo = nt.new('ShaderNodeNewGeometry')
        mv = nt.new('ShaderNodeMix', data_type='VECTOR'); nt.ln(w, mv, 0, 0)
        nt.l.new(nsrc, mv.inputs[4]); nt.l.new(geo.outputs['Normal'], mv.inputs[5]); nt.l.new(mv.outputs[1], nm)
    return m


def coal_mat(name='coal', scale=0.9, tint=(0.075, 0.072, 0.07), rough=0.5):
    if name in _MC: return _MC[name]
    m = tex_mat(name, 'dark_rock', scale, tint=tint, rough_mul=rough, nrm=1.6, sat=0.15, val=0.75)
    # vitreous cleat sparkle: voronoi facets get glossier
    nt = NT(m); p = _principled(m)
    tc = nt.new('ShaderNodeTexCoord')
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=7.0); nt.l.new(tc.outputs['Object'], vo.inputs['Vector'])
    gm = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=1.0, i_3=0.18, i_4=0.62); nt.l.new(vo.outputs['Color'], gm.inputs[0])
    rs = p.inputs['Roughness']; rsrc = rs.links[0].from_socket if rs.links else None
    mm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(gm, mm)
    if rsrc: nt.l.new(rsrc, mm.inputs[1])
    else: mm.inputs[1].default_value = 1.0
    nt.l.new(mm.outputs[0], rs)
    p.inputs['Specular IOR Level'].default_value = 0.62
    m['smart_done'] = 1
    _MC[name] = m
    return m


def wall_mat(name='gwall'):
    if name in _MC: return _MC[name]
    m = coal_mat(name + '_c', 0.7, (0.09, 0.085, 0.08), 0.55)
    m = m.copy(); m.name = name
    mix_dust(m, (0.42, 0.42, 0.40), 0.1, 2.0, 0.9, 1.2)
    m['smart_done'] = 1
    _MC[name] = m
    return m


def floor_mat(name='gfloor'):
    if name in _MC: return _MC[name]
    m = tex_mat(name, 'gravel_floor', 0.55, tint=(0.16, 0.14, 0.12), rough_mul=1.0, nrm=1.3, sat=0.4, val=0.7)
    wet_patches(m, 0.56, 0.22, 0.5)
    m['smart_done'] = 1
    _MC[name] = m
    return m


def steel_mat(name='steel', tint=(0.42, 0.36, 0.32), scale=1.2):
    return tm(name, 'rusty_metal_02', scale, tint=tint, rough=0.9, nrm=1.0, sat=0.8)


def wood_mat(name='wood', tint=(0.55, 0.42, 0.3), scale=0.9):
    return tm(name, 'wood_planks_dirt', scale, tint=tint, rough=1.0, nrm=1.0)


def stripe_mat(name='hazard', a=(0.85, 0.62, 0.04), b=(0.02, 0.02, 0.02), k=2.2):
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sp.inputs[0])
    ad = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(sp, ad, 0, 0); nt.ln(sp, ad, 2, 1)
    ad2 = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(ad, ad2); nt.ln(sp, ad2, 1, 1)
    mu = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=k); nt.ln(ad2, mu)
    fr = nt.new('ShaderNodeMath', operation='FRACT'); nt.ln(mu, fr)
    gt = nt.new('ShaderNodeMath', operation='GREATER_THAN', i_1=0.5); nt.ln(fr, gt)
    mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(gt, mx, 0, 0); mx.inputs[6].default_value = (*a, 1); mx.inputs[7].default_value = (*b, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.55); nt.l.new(mx.outputs[2], p.inputs['Base Color'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def lamp_glass(name='NOEM_lamp', col=(1.0, 0.86, 0.66), st=14.0):
    if name in bpy.data.materials: return bpy.data.materials[name]
    return emission_mat(name, col, st)


# ---------------------------------------------------------------- mesh helpers
def boxes_mesh(name, items, mat=None):
    """single mesh from many boxes: items = [(center, size, rotz_deg)]"""
    cos = []; fcs = []
    for (c, s, rz) in items:
        ca, sa = math.cos(math.radians(rz)), math.sin(math.radians(rz)); b = len(cos)
        for (dx, dy, dz) in [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]:
            lx, ly = dx * s[0] / 2, dy * s[1] / 2
            cos.append((c[0] + lx * ca - ly * sa, c[1] + lx * sa + ly * ca, c[2] + dz * s[2] / 2))
        for f in [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]:
            fcs.append(tuple(b + i for i in f))
    me = bpy.data.meshes.new(name); me.from_pydata(cos, [], fcs); me.update()
    ob = link(bpy.data.objects.new(name, me))
    if mat: ob.data.materials.append(mat)
    return ob


def beam(name, p0, p1, w, h, mat=None):
    """rectangular beam between two points"""
    p0, p1 = Vector(p0), Vector(p1); d = p1 - p0; L = d.length
    ob = box(name, (w, h, L), (0, 0, 0), mat)
    ob.rotation_mode = 'QUATERNION'; ob.rotation_quaternion = d.to_track_quat('Z', 'Y'); ob.location = (p0 + p1) / 2
    return ob


def beams_mesh(name, segs, w, mat=None):
    """many square beams as one mesh: segs=[(p0,p1)]"""
    cos = []; fcs = []
    for p0, p1 in segs:
        p0, p1 = Vector(p0), Vector(p1); d = (p1 - p0)
        if d.length < 1e-6: continue
        q = d.to_track_quat('Z', 'Y'); L = d.length; b = len(cos)
        for (dx, dy, dz) in [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]:
            v = q @ Vector((dx * w / 2, dy * w / 2, dz * L)) + p0; cos.append(tuple(v))
        for f in [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]:
            fcs.append(tuple(b + i for i in f))
    me = bpy.data.meshes.new(name); me.from_pydata(cos, [], fcs); me.update()
    ob = link(bpy.data.objects.new(name, me))
    if mat: ob.data.materials.append(mat)
    return ob


def txt3(name, body, size, loc, rot=(90, 0, 0), mat=None, font='serif.ttf', align='CENTER', extrude=0.0, parent=None):
    cu = bpy.data.curves.new(name, 'FONT'); cu.body = body; cu.size = size; cu.align_x = align; cu.align_y = 'CENTER'
    cu.extrude = extrude
    try: cu.font = bpy.data.fonts.load(FONT(font), check_existing=True)
    except Exception as e: print('font', e)
    ob = link(bpy.data.objects.new(name, cu)); ob.location = Vector(loc); ob.rotation_euler = [math.radians(a) for a in rot]
    if mat: ob.data.materials.append(mat)
    if parent: ob.parent = parent
    return ob


def rock_lump(name, r=0.12, seed=1, mat=None, sub=5, amp=0.35, sharp=True):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=r); ob = bpy.context.object; ob.name = name
    me = ob.data; off = Vector((seed * 3.1, seed * 1.7, seed * 2.3))
    for v in me.vertices:
        n = v.co.normalized()
        d = mnoise.fractal(n * 1.4 + off, 0.6, 2.2, 5) * amp
        # planar facets (conchoidal coal fracture)
        if sharp:
            for k, pl in enumerate([Vector((0.7, 0.2, 0.68)), Vector((-0.5, 0.8, 0.3)), Vector((0.1, -0.9, 0.42)), Vector((0, 0, -1)), Vector((-0.8, -0.3, -0.2))]):
                pl = pl.normalized(); h = n.dot(pl)
                if h > 0.55 + 0.08 * math.sin(seed + k): d -= (h - (0.55 + 0.08 * math.sin(seed + k))) * 1.2
        v.co = n * r * (1.0 + d)
    ob.scale = (1.15, 0.95, 0.72); bpy.ops.object.transform_apply(scale=True)
    for p in me.polygons: p.use_smooth = False
    if mat: me.materials.append(mat)
    return ob


# ---------------------------------------------------------------- people (Sketchfab CC-BY scans, restore50 / jakobscheidt)
CHAR_H = {'miner': 1.67, 'overall': 1.69, 'vest': 1.68, 'point': 1.70, 'suit': 1.74, 'sci': 1.72, 'navy': 1.75, 'vest2': 1.69}
CHAR_YAW = float(os.environ.get('CHAR_YAW', '0'))   # model front axis correction
_CHSRC = {}


def unlink_em(root):
    for o in kids(root):
        for sl in o.material_slots:
            m = sl.material
            if not m or m.get('fixed'): continue
            nt = m.node_tree
            for p in [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED']:
                for k in ('Emission Color', 'Emission Strength', 'Metallic'):
                    for l in list(p.inputs[k].links): nt.links.remove(l)
                p.inputs['Emission Strength'].default_value = 0.0
                p.inputs['Metallic'].default_value = 0.0
                p.inputs['Specular IOR Level'].default_value = 0.35
            m['fixed'] = 1; m['smart_done'] = 1


def char(key, loc, face=0.0, h=None, name=None, tilt=(0, 0)):
    """scanned person standing at loc (feet), facing 'face' deg (0 = looking -Y toward a default camera at -Y)."""
    h = h or CHAR_H.get(key, 1.7); s = h / 1.9
    name = name or key
    if key in _CHSRC:
        src = _CHSRC[key]; r = link(bpy.data.objects.new(name, None))
        for o in kids(src):
            n = link(bpy.data.objects.new(name + '_' + o.name, o.data))
            n.matrix_world = src.matrix_world.inverted() @ o.matrix_world; n.parent = r
    else:
        r = import_gltf(f'{A}/sf/{key}/scene.gltf', name=name); unlink_em(r)
        r.location = (0, 0, 0); r.rotation_euler = (0, 0, 0); r.scale = (1, 1, 1)
        bpy.context.view_layer.update()
        _CHSRC[key] = r
    r.scale = (s, s, s); r.rotation_euler = (math.radians(tilt[0]), math.radians(tilt[1]), math.radians(face + CHAR_YAW))
    r.location = Vector(loc) + Vector((0, 0, 0.95 * s))
    r['h'] = h
    return r


def char_fwd(r):
    return (r.matrix_world.to_3x3().normalized() @ Vector((0, -1, 0))).normalized()


def helmet(r, col=(0.92, 0.92, 0.88), lamp=True, lamp_w=5.0, name=None, shell=True, lamp_ang=42):
    """hard hat + cap lamp on top of a person's head (head found from mesh top)."""
    bpy.context.view_layer.update()
    name = name or r.name + '_hat'
    v = world_verts(kids(r)); zmax = v[:, 2].max(); top = v[v[:, 2] > zmax - 0.05]; c = Vector(top.mean(0))
    fw = char_fwd(r); fw.z = 0; fw.normalize()
    hs = r['h'] / 1.7
    root = link(bpy.data.objects.new(name, None)); root.location = (c.x, c.y, zmax - 0.085 * hs)
    root.rotation_euler = (0, 0, math.atan2(fw.y, fw.x) - math.pi / 2)   # local -Y? -> use +Y as forward
    _hat(root, hs, col, lamp, lamp_w, lamp_ang, name, shell)
    # keep relative to the person
    root.parent = r; root.matrix_parent_inverse = r.matrix_world.inverted()
    return root


def _hat(root, hs, col, lamp, lamp_w, lamp_ang, name, shell=True):
    if shell:
        m = principled_mat(name + 'm', col, 0.35)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.135 * hs, location=(0, 0, 0)); sh_ = bpy.context.object
        sh_.name = name + '_shell'
        bm_del = [vv.index for vv in sh_.data.vertices if vv.co.z < -0.01]
        import bmesh
        bm = bmesh.new(); bm.from_mesh(sh_.data)
        bmesh.ops.delete(bm, geom=[vv for vv in bm.verts if vv.co.z < -0.01], context='VERTS'); bm.to_mesh(sh_.data); bm.free()
        sh_.scale = (0.92, 1.1, 0.95); sh_.data.materials.append(m)
        md = sh_.modifiers.new('s', 'SOLIDIFY'); md.thickness = 0.008
        for p in sh_.data.polygons: p.use_smooth = True
        sh_.parent = root
        br = cyl(name + '_brim', 0.15 * hs, 0.008, (0, 0.025 * hs, 0.0), m, 40); br.scale = (0.95, 1.18, 1); br.parent = root
        rid = box(name + '_rid', (0.03 * hs, 0.24 * hs, 0.03 * hs), (0, 0, 0.125 * hs), m, 0.008); rid.parent = root
    if lamp:
        lb = cyl(name + '_lampb', 0.03 * hs, 0.045 * hs, (0, 0.135 * hs, 0.06 * hs), principled_mat(name + 'lm', (0.04, 0.04, 0.04), 0.4), 24, rot=(90, 0, 0)); lb.parent = root
        lg = cyl(name + '_lampg', 0.024 * hs, 0.006, (0, 0.16 * hs, 0.06 * hs), lamp_glass('NOEM_caplamp', (1.0, 0.96, 0.88), 40.0), 24, rot=(90, 0, 0)); lg.parent = root
        sp = spot(name + '_beam', (0, 0, 0), (0, 1, 0), lamp_w, (1.0, 0.95, 0.85), lamp_ang, 0.6, 0.015)
        sp.parent = root; sp.location = (0, 0.17 * hs, 0.06 * hs); sp.rotation_euler = (math.radians(-80), 0, math.radians(180))
        sp.rotation_mode = 'XYZ'
        # aim: forward(+Y local) and a bit down
        d = Vector((0, 1, -0.35)).normalized(); sp.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    return root


def hat(name, loc, rot=(0, 0, 0), col=(0.95, 0.75, 0.1), lamp=True, lamp_w=3.0, hs=1.0):
    root = link(bpy.data.objects.new(name, None)); root.location = Vector(loc); root.rotation_euler = [math.radians(a) for a in rot]
    _hat(root, hs, col, lamp, lamp_w, 42, name)
    return root


def ff(name, loc, face=0.0, h=1.80):
    """firefighter / mine-rescue member with breathing apparatus (cm model)"""
    s = h / 1.956
    key = 'fire'
    if key in _CHSRC:
        src = _CHSRC[key]; r = link(bpy.data.objects.new(name, None))
        for o in kids(src):
            n = link(bpy.data.objects.new(name + '_' + o.name, o.data))
            n.matrix_world = src.matrix_world.inverted() @ o.matrix_world; n.parent = r
    else:
        r = import_gltf(f'{A}/sf/fire/scene.gltf', name=name); r.location = (0, 0, 0); r.scale = (1, 1, 1)
        for o in kids(r):
            for sl in o.material_slots:
                m = sl.material
                if m and not m.get('fixed'):
                    p = [n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED']
                    if p:
                        for l in list(p[0].inputs['Metallic'].links): m.node_tree.links.remove(l)
                        p[0].inputs['Metallic'].default_value = 0.0
                    m['fixed'] = 1; m['smart_done'] = 1
        bpy.context.view_layer.update(); _CHSRC[key] = r
    r.scale = (s / 100.0,) * 3
    r.location = Vector(loc) + Vector((0, 0, 0.0256 * s))
    r.rotation_euler = (0, 0, math.radians(face + float(os.environ.get('FF_YAW', '0'))))
    r['h'] = h
    return r


# ---------------------------------------------------------------- volumes: fire / smoke / dust / gas
def vol_mat(name, col=(0.5, 0.5, 0.5), dens=1.0, nscale=1.6, thr=0.42, soft=0.25, fire=False, emit_col=None,
            absorb=None, aniso=0.2, shape='sphere'):
    """procedural volume in a unit object (sphere r=1 or cube +-1). value nodes: {name}D density, {name}W noise time, {name}E emission"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    ob = tc.outputs['Object']
    if shape == 'sphere':
        ln = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.l.new(ob, ln.inputs[0])
        fo = nt.new('ShaderNodeMapRange', i_1=1.0, i_2=0.35, i_3=0.0, i_4=1.0); nt.l.new(ln.outputs['Value'], fo.inputs[0])
    else:   # box: fade near faces
        ab = nt.new('ShaderNodeVectorMath', operation='ABSOLUTE'); nt.l.new(ob, ab.inputs[0])
        sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(ab.outputs[0], sp.inputs[0])
        mx1 = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.ln(sp, mx1, 0, 0); nt.ln(sp, mx1, 1, 1)
        mx2 = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.ln(mx1, mx2); nt.ln(sp, mx2, 2, 1)
        fo = nt.new('ShaderNodeMapRange', i_1=1.0, i_2=0.75, i_3=0.0, i_4=1.0); nt.ln(mx2, fo)
    sc = nt.new('ShaderNodeVectorMath', operation='SCALE'); nt.l.new(ob, sc.inputs[0]); sc.inputs['Scale'].default_value = nscale
    wv = nt.new('ShaderNodeValue', name=name + 'W'); wv.outputs[0].default_value = 0.0
    nz = nt.new('ShaderNodeTexNoise', i_Detail=7.0, i_Roughness=0.62); nz.noise_dimensions = '4D'
    nt.l.new(sc.outputs[0], nz.inputs['Vector']); nt.ln(wv, nz, 0, 'W')
    try: nz.inputs['Distortion'].default_value = 0.35
    except Exception: pass
    nm = nt.new('ShaderNodeMapRange', i_1=thr, i_2=thr + soft); nt.l.new(nz.outputs['Fac'], nm.inputs[0])
    d1 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(nm, d1); nt.ln(fo, d1, 0, 1)
    dv = nt.new('ShaderNodeValue', name=name + 'D'); dv.outputs[0].default_value = dens
    d2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(d1, d2); nt.ln(dv, d2, 0, 1)
    pv = nt.new('ShaderNodeVolumePrincipled'); pv.inputs['Color'].default_value = (*col, 1); pv.inputs['Anisotropy'].default_value = aniso
    if absorb: pv.inputs['Absorption Color'].default_value = (*absorb, 1)
    nt.ln(d2, pv, 0, 'Density')
    ev = nt.new('ShaderNodeValue', name=name + 'E'); ev.outputs[0].default_value = 0.0
    if fire:
        # hot core (high noise & near centre) -> blackbody
        hot = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(d1, hot); nt.ln(fo, hot, 0, 1)
        e1 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(hot, e1); nt.ln(ev, e1, 0, 1)
        nt.ln(e1, pv, 0, 'Blackbody Intensity')
        tp = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=1.0, i_3=900.0, i_4=2400.0); nt.ln(hot, tp)
        nt.ln(tp, pv, 0, 'Temperature')
    elif emit_col:
        e1 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(d1, e1); nt.ln(ev, e1, 0, 1)
        pv.inputs['Emission Color'].default_value = (*emit_col, 1); nt.ln(e1, pv, 0, 'Emission Strength')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(pv, o, 0, 'Volume')
    return m


def vol_obj(name, loc, size, mat, shape='sphere'):
    if shape == 'sphere':
        o = sph(name, 1.0, (0, 0, 0), mat, 3)
    else:
        o = box(name, (2, 2, 2), (0, 0, 0), mat)
    o.location = Vector(loc); o.scale = Vector(size) if hasattr(size, '__len__') else (size,) * 3
    o.visible_shadow = True
    return o


def vset(name, D=None, W=None, E=None):
    if D is not None: setv(name + 'D', D)
    if W is not None: setv(name + 'W', W)
    if E is not None: setv(name + 'E', E)


def sparks(name, origin, n=40, seed=3, col=(1.0, 0.65, 0.25), st=60.0, size=0.012):
    """streak sparks (elongated emissive capsules), updated analytically by spark_upd"""
    rnd = random.Random(seed); m = glow_mat('NOEM_' + name, col, st)
    S_ = []
    for i in range(n):
        o = cyl(f'{name}{i}', size * 0.35, size * 6, (0, 0, 0), m, 6); o.visible_shadow = False
        try: o.visible_diffuse = False; o.visible_glossy = True
        except Exception: pass
        v = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-0.2, 1.2))).normalized() * rnd.uniform(1.5, 5.0)
        S_.append(dict(o=o, v=v, life=rnd.uniform(0.25, 0.7)))
    return dict(S=S_, org=Vector(origin))


def spark_upd(SP, t, t0, g=9.8):
    for s_ in SP['S']:
        u = t - t0; o = s_['o']
        if u < 0 or u > s_['life']:
            o.hide_render = True; continue
        o.hide_render = False
        p = SP['org'] + s_['v'] * u + Vector((0, 0, -0.5 * g * u * u))
        vel = s_['v'] + Vector((0, 0, -g * u))
        o.location = p; o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = vel.to_track_quat('Z', 'Y')
        k = 1.0 - u / s_['life']; o.scale = (1, 1, 0.5 + 1.5 * k)


def flash_light(name, loc, col=(1.0, 0.55, 0.2), r=0.5):
    l = point(name, loc, 0.0, col, r); return l


# ---------------------------------------------------------------- night ambience
def night_world(strength=0.05, hdri='kloppenheim_02_puresky', rot=0.0, tint=(0.55, 0.65, 0.9)):
    w = world_hdri(hdri, strength, math.radians(rot), tint=tint)
    return w


def fog_box(name, center, size, dens=0.012, col=(0.8, 0.82, 0.85), aniso=0.55):
    m, nt = mat_new(name)
    dv = nt.new('ShaderNodeValue', name=name + 'D'); dv.outputs[0].default_value = dens
    pv = nt.new('ShaderNodeVolumePrincipled'); pv.inputs['Color'].default_value = (*col, 1); pv.inputs['Anisotropy'].default_value = aniso
    nt.ln(dv, pv, 0, 'Density')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(pv, o, 0, 'Volume')
    b = box(name, size, center, m); b.visible_shadow = False
    return b

# ======================================================================= reel65 environments
GW, GH_ = 4.4, 3.0          # gallery width, height


def gal_profile(W=GW, H=GH_, n=44):
    """cross-section (x,z) from left floor -> left wall -> flat-arched roof -> right wall -> right floor"""
    pts = []
    hw = H * 0.78
    for i in range(8): pts.append((-W / 2, hw * i / 7))
    for i in range(1, n - 15):
        a = math.pi - math.pi * i / (n - 15)
        pts.append((W / 2 * math.cos(a), hw + (H - hw) * math.sin(a)))
    for i in range(7, -1, -1): pts.append((W / 2, hw * i / 7))
    return pts


def gal_h(x, W=GW, H=GH_):
    hw = H * 0.78; u = clamp(abs(x) / (W / 2))
    return hw + (H - hw) * math.sqrt(max(0.0, 1 - u * u))


def gallery(name='gal', L=80.0, y0=-6.0, step=0.14, seed=3, amp=0.10, cut_x=None, openings=(), mat=None, end_cap=False):
    """rough rock gallery along +Y (y0..y0+L). cut_x: drop wall faces with x > cut_x (cutaway).
       openings: [(yc, half_w, side)] holes in the wall (cross-cuts)."""
    prof = gal_profile(); np_ = len(prof)
    nring = int(L / step) + 1
    cos = []
    off = Vector((seed * 7.1, seed * 3.3, 0))
    for k in range(nring):
        y = y0 + k * step
        for j, (x, z) in enumerate(prof):
            # inward normal approx: toward tunnel centre line (0, z=1.2)
            nrm = Vector((x, 0, (z - 1.3) * 0.8)); nrm = nrm.normalized() if nrm.length > 1e-6 else Vector((0, 0, 1))
            p = Vector((x, y, z))
            d = mnoise.fractal(p * 0.55 + off, 0.55, 2.1, 6) * amp + mnoise.noise(p * 2.6 + off) * amp * 0.25
            fl = 1.0 if z > 0.05 else 0.0
            cos.append((x + nrm.x * d * fl, y, z + nrm.z * d * fl * 0.6))
    fcs = []
    for k in range(nring - 1):
        yk = y0 + (k + 0.5) * step
        for j in range(np_ - 1):
            xa, za = prof[j]; xb, zb = prof[j + 1]
            if cut_x is not None and (xa > cut_x or xb > cut_x): continue
            skip = False
            for (yc, hwid, side) in openings:
                if abs(yk - yc) < hwid and za < 2.35 and zb < 2.35 and ((side < 0 and xa < -GW / 2 + 0.05) or (side > 0 and xa > GW / 2 - 0.05)):
                    skip = True
            if skip: continue
            a = k * np_ + j; b = a + 1
            fcs.append((a, b, b + np_, a + np_))
    me = bpy.data.meshes.new(name); me.from_pydata(cos, [], fcs); me.update()
    for p in me.polygons: p.use_smooth = True
    ob = link(bpy.data.objects.new(name, me))
    ob.data.materials.append(mat or wall_mat())
    if end_cap:
        coal_face(name + '_face', y0 + L - 0.05)
    return ob


def coal_face(name, y, W=GW, H=GH_, seed=5):
    """working face at the end of a gallery: coal seam with drill holes"""
    nx, nz = 60, 40; cos = []; fcs = []
    off = Vector((seed, seed * 2, 0))
    for i in range(nx + 1):
        for j in range(nz + 1):
            x = -W / 2 - 0.1 + (W + 0.2) * i / nx; z = (H + 0.1) * j / nz
            p = Vector((x, y, z)); d = mnoise.fractal(p * 0.9 + off, 0.5, 2.0, 6) * 0.16 + abs(mnoise.noise(p * 3.0)) * 0.05
            cos.append((x, y + d, z))
    for i in range(nx):
        for j in range(nz):
            a = i * (nz + 1) + j; fcs.append((a, a + nz + 1, a + nz + 2, a + 1))
    me = bpy.data.meshes.new(name); me.from_pydata(cos, [], fcs); me.update()
    for p in me.polygons: p.use_smooth = True
    ob = link(bpy.data.objects.new(name, me)); ob.data.materials.append(coal_mat('coalface', 1.1, (0.06, 0.058, 0.056), 0.45))
    holes = []
    hm = principled_mat('hole', (0.004, 0.004, 0.004), 0.9)
    for (hx, hz) in [(-1.3, 0.8), (-0.4, 0.75), (0.5, 0.82), (1.35, 0.78), (-0.9, 1.6), (0.0, 1.7), (0.9, 1.62), (-0.5, 2.3), (0.45, 2.35)]:
        h = cyl(name + f'_h{len(holes)}', 0.022, 0.06, (hx, y - 0.1, hz), hm, 12, rot=(90, 0, 0)); holes.append(h)
    return ob, holes


def rails(name, y0, y1, x=0.0, z=0.0, gauge=0.76, step=0.72):
    rm = steel_mat('railm', (0.5, 0.45, 0.42), 2.0)
    sl = wood_mat('sleeper', (0.32, 0.25, 0.2), 1.4)
    L = y1 - y0
    items = [((x + s * gauge / 2, (y0 + y1) / 2, z + 0.125), (0.05, L, 0.09), 0) for s in (-1, 1)]
    ra = boxes_mesh(name + '_r', items, rm)
    top = boxes_mesh(name + '_rt', [((x + s * gauge / 2, (y0 + y1) / 2, z + 0.172), (0.055, L, 0.012), 0) for s in (-1, 1)],
                     principled_mat('railtop', (0.55, 0.53, 0.5), 0.28, 1.0))
    rnd = random.Random(5); items = []
    y = y0
    while y < y1:
        items.append(((x + rnd.uniform(-0.04, 0.04), y, z + 0.03), (1.2, 0.18, 0.09), rnd.uniform(-3, 3))); y += step + rnd.uniform(-0.06, 0.06)
    ss = boxes_mesh(name + '_s', items, sl)
    return ra, ss, top


def mine_lamps(name, y0, y1, every=7.0, side=1, z=2.35, w=22.0, col=(1.0, 0.84, 0.64)):
    """flameproof bulkhead lamps on the wall + point lights"""
    L = []
    gm = lamp_glass('NOEM_mlamp', col, 18.0); bm = principled_mat('lampbody', (0.05, 0.06, 0.05), 0.5, 0.6)
    y = y0; i = 0
    while y < y1:
        sd = side if side else (1 if i % 2 else -1)
        x = sd * (GW / 2 - 0.18)
        b = box(f'{name}b{i}', (0.16, 0.34, 0.14), (x, y, z), bm, 0.02)
        g = cyl(f'{name}g{i}', 0.05, 0.28, (x - sd * 0.06, y, z - 0.02), gm, 16, rot=(90, 0, 0))
        l = point(f'{name}L{i}', (x - sd * 0.3, y, z - 0.15), w, col, 0.06)
        L.append(dict(b=b, g=g, l=l, w=w, y=y)); y += every; i += 1
    return L


def cables(name, y0, y1, side=-1, zs=(2.05, 1.92, 1.8), every=2.6, sag=0.09):
    cm = principled_mat('cable', (0.02, 0.02, 0.02), 0.45)
    hm = steel_mat('hook', (0.35, 0.33, 0.3), 3.0)
    obs = []
    for k, zc in enumerate(zs):
        pts = []; y = y0
        n = int((y1 - y0) / every * 10)
        for i in range(n + 1):
            yy = y0 + (y1 - y0) * i / n; u = ((yy - y0) / every) % 1.0
            pts.append((side * (GW / 2 - 0.12 - 0.035 * k), yy, zc - sag * 4 * u * (1 - u)))
        obs.append(curve_obj(f'{name}{k}', pts, 0.016 + 0.006 * (k == 0), cm, sides=8))
    y = y0; items = []
    while y <= y1:
        items.append(((side * (GW / 2 - 0.1), y, zs[0] + 0.05), (0.06, 0.02, 0.32), 0)); y += every
    boxes_mesh(name + '_hooks', items, hm)
    return obs


def vent_duct(name, y0, y1, side=1, z=2.55, r=0.28):
    m, nt = mat_new('duct')
    tc = nt.new('ShaderNodeTexCoord'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sp.inputs[0])
    wv = nt.new('ShaderNodeTexWave', i_Scale=1.0); wv.wave_type = 'BANDS'; wv.bands_direction = 'Z'
    mpn = nt.new('ShaderNodeMapping', i_Scale=(1, 1, 7.0)); nt.l.new(tc.outputs['Object'], mpn.inputs['Vector']); nt.ln(mpn, wv)
    bp = nt.new('ShaderNodeBump', i_Strength=0.5); nt.l.new(wv.outputs['Fac'], bp.inputs['Height'])
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.55); p.inputs['Base Color'].default_value = (0.75, 0.52, 0.05, 1)
    nt.ln(bp, p, 0, 'Normal'); o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    L = y1 - y0
    d = cyl(name, r, L, (side * (GW / 2 - 0.42), (y0 + y1) / 2, z), m, 32, rot=(90, 0, 0))
    return d


def steel_sets(name, y0, y1, every=1.5):
    """arched steel supports (square section, one mesh) + roof lagging"""
    prof = gal_profile(GW - 0.22, GH_ - 0.1, 30)
    segs = []; y = y0 + 0.4
    while y < y1:
        for j in range(len(prof) - 1):
            segs.append(((prof[j][0], y, prof[j][1]), (prof[j + 1][0], y, prof[j + 1][1])))
        y += every
    s = beams_mesh(name, segs, 0.1, steel_mat('setm', (0.26, 0.2, 0.17), 1.6))
    # lagging boards between sets on the roof
    rnd = random.Random(2); items = []
    y = y0 + 0.4
    while y < y1 - every:
        for xx in (-1.35, -0.75, -0.1, 0.55, 1.2):
            if rnd.random() < 0.3: continue
            w_ = rnd.uniform(0.12, 0.22)
            items.append(((xx + rnd.uniform(-0.12, 0.12), y + every / 2, gal_h(xx, GW - 0.22, GH_ - 0.1) - 0.06), (w_, every + rnd.uniform(0.0, 0.3), 0.04), rnd.uniform(-5, 5)))
        y += every
    lg = boxes_mesh(name + '_lag', items, wood_mat('lagm', (0.22, 0.17, 0.13), 1.0))
    return s, lg


def tunnel_env(L=70.0, y0=-6.0, cut_x=None, face=False, openings=(), lamps=True, duct=True, sets=True, lamp_every=7.0, lamp_w=22.0, cable=True):
    E = {}
    world_color((0.0, 0.0, 0.0), 0.0)
    E['gal'] = gallery('gal', L, y0, cut_x=cut_x, openings=openings, end_cap=face)
    fl = plane('floor', GW + 0.4, L, (0, y0 + L / 2, 0.0), mat=floor_mat()); E['floor'] = fl
    # slight floor relief
    md = fl.modifiers.new('sub', 'SUBSURF'); md.subdivision_type = 'SIMPLE'; md.levels = 0; md.render_levels = 0
    E['rails'] = rails('rail', y0, y0 + L, 0.35)
    if sets: E['sets'] = steel_sets('sets', y0, y0 + L)
    if cable and (cut_x is None or cut_x > -GW / 2): E['cables'] = cables('cab', y0, y0 + L, -1)
    if duct and (cut_x is None or cut_x > GW / 2 - 0.8): E['duct'] = vent_duct('duct', y0, y0 + L, 1)
    if lamps: E['lamps'] = mine_lamps('ml', y0 + 2.0, y0 + L, lamp_every, -1, 2.3, lamp_w)
    # haulage rope between rails
    rp = principled_mat('rope', (0.18, 0.17, 0.15), 0.4, 0.8)
    curve_obj('haul', [(0.35 + 0.05 * math.sin(i * 0.3), y0 + i * L / 60, 0.14 + 0.015 * math.sin(i * 0.7)) for i in range(61)], 0.012, rp, sides=6)
    return E


def lamp_flicker(E, t, seed=0, amt=0.0, off=False):
    for i, d in enumerate(E.get('lamps', [])):
        k = 1.0
        if amt > 0:
            r = math.sin(t * 37.0 + i * 5.1 + seed) * math.sin(t * 13.0 + i * 1.3)
            k = 1.0 - amt * (0.5 + 0.5 * (r > 0.2))
        if off: k = 0.0
        d['l'].data.energy = d['w'] * k
    set_em('NOEM_mlamp', 18.0 * (0.0 if off else (1.0 - 0.6 * amt * (math.sin(t * 41.0) > 0.3))))


def section_rock(cut_x, y0, y1, top=9.0, bot=-2.5, back=-8.0):
    """cutaway: rock mass around a gallery, section face at x=cut_x"""
    hz = gal_h(cut_x) + 0.02
    m = tm('secrock', 'rock_face', 0.35, tint=(0.36, 0.32, 0.28), rough=1.0, nrm=1.2, val=0.65)
    a = box('rk_top', (cut_x - back, y1 - y0, top - hz), ((cut_x + back) / 2, (y0 + y1) / 2, (top + hz) / 2), m)
    b = box('rk_bot', (cut_x - back, y1 - y0, -bot), ((cut_x + back) / 2, (y0 + y1) / 2, bot / 2), m)
    c = box('rk_back', (-GW / 2 - back - 0.2, y1 - y0, hz + 0.1), ((back - GW / 2 - 0.2) / 2, (y0 + y1) / 2, hz / 2), m)
    # coal seam band in the section (black) at gallery height
    cm = coal_mat('seam', 0.5, (0.05, 0.048, 0.046), 0.5)
    s1 = box('seam1', (0.02, y1 - y0, 0.9), (cut_x + 0.011, (y0 + y1) / 2, hz + 0.45), cm)
    s2 = box('seam2', (0.02, y1 - y0, 0.5), (cut_x + 0.011, (y0 + y1) / 2, -0.4), cm)
    # thin glowing cut line (diagram feel)
    gm = glow_mat('NOEM_cutline', (1.0, 0.45, 0.12), 2.2)
    box('cutl_t', (0.03, y1 - y0, 0.025), (cut_x + 0.02, (y0 + y1) / 2, hz), gm)
    box('cutl_b', (0.03, y1 - y0, 0.025), (cut_x + 0.02, (y0 + y1) / 2, -0.005), gm)
    return a, b


# ---------------------------------------------------------------- surface: portal, headframe, fan house
def headframe(name='hf', loc=(0, 0, 0), h=24.0, base=4.6, top=2.2, rotz=0.0, mat=None, lamps=True):
    mat = mat or steel_mat('hfm', (0.38, 0.22, 0.17), 0.8)
    root = link(bpy.data.objects.new(name, None)); root.location = Vector(loc); root.rotation_euler = (0, 0, math.radians(rotz))
    legs = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        legs.append((Vector((sx * base / 2, sy * base / 2, 0)), Vector((sx * top / 2, sy * top / 2, h))))
    segs = [(a, b) for a, b in legs]
    nlev = 6
    for k in range(nlev + 1):
        u = k / nlev; pts = [a.lerp(b, u) for a, b in legs]
        for i in range(4): segs.append((pts[i], pts[(i + 1) % 4]))
        if k < nlev:
            u2 = (k + 1) / nlev; pts2 = [a.lerp(b, u2) for a, b in legs]
            for i in range(4):
                segs.append((pts[i], pts2[(i + 1) % 4])); segs.append((pts[(i + 1) % 4], pts2[i]))
    # back legs (struts toward winding house, -Y)
    for sx in (-1, 1):
        segs.append((Vector((sx * top / 2, -top / 2, h * 0.92)), Vector((sx * base * 0.9, -h * 0.62, 0))))
        for u in (0.33, 0.66):
            pa = Vector((sx * top / 2, -top / 2, h * 0.92)).lerp(Vector((sx * base * 0.9, -h * 0.62, 0)), u)
            segs.append((pa, Vector((sx * top / 2, -top / 2, 0)).lerp(Vector((sx * top / 2, -top / 2, h)), 1 - u)))
    fr = beams_mesh(name + '_fr', segs, 0.32, mat); fr.parent = root
    # head platform + sheave wheels
    pl = box(name + '_pl', (top + 1.2, top + 1.6, 0.3), (0, 0, h + 0.15), mat); pl.parent = root
    wm = steel_mat('sheave', (0.3, 0.3, 0.3), 1.0)
    for sx in (-0.55, 0.55):
        bpy.ops.mesh.primitive_torus_add(major_radius=1.7, minor_radius=0.1, major_segments=64, minor_segments=8, location=(sx, 0, h + 1.9), rotation=(0, math.radians(90), 0))
        w = bpy.context.object; w.name = name + f'_wh{sx}'; w.data.materials.append(wm); w.parent = root
        spk = [((sx, 0, h + 1.9), (sx, 1.7 * math.cos(a), h + 1.9 + 1.7 * math.sin(a))) for a in [i * math.tau / 10 for i in range(10)]]
        s = beams_mesh(name + f'_sp{sx}', spk, 0.06, wm); s.parent = root
        hb = cyl(name + f'_hub{sx}', 0.22, 0.3, (sx, 0, h + 1.9), wm, 24, rot=(0, 90, 0)); hb.parent = root
    if lamps:
        lm = lamp_glass('NOEM_sodium', (1.0, 0.6, 0.25), 30.0)
        for i, z in enumerate((h * 0.5, h + 0.5)):
            g = sph(name + f'_lg{i}', 0.18, (top / 2 + 0.3, -top / 2 - 0.3, z), lm, 2); g.parent = root
            l = point(name + f'_ll{i}', (top / 2 + 0.6, -top / 2 - 0.6, z), 900.0, (1.0, 0.58, 0.25), 0.2); l.parent = root
    return root


def arch_wall(name, W=14.0, H=7.0, T=1.0, aw=4.4, ah=4.6, mat=None, loc=(0, 0, 0)):
    """masonry facade with arched portal opening; outer face at y=loc.y, wall extends to +Y"""
    wall = box(name, (W, T, H), (0, T / 2, H / 2), mat)
    if aw > 0.05:
        hw = aw / 2; spring = ah - hw
        c1 = cyl(name + '_c1', hw, T + 2, (0, T / 2, spring), None, 64, rot=(90, 0, 0))
        c2 = box(name + '_c2', (aw, T + 2, spring + 1.0), (0, T / 2, (spring - 1.0) / 2 + 0.0))
        for c in (c1, c2):
            md = wall.modifiers.new('b' + c.name, 'BOOLEAN'); md.object = c; md.operation = 'DIFFERENCE'; md.solver = 'EXACT'
        bpy.context.view_layer.objects.active = wall
        for md in list(wall.modifiers):
            try: bpy.ops.object.modifier_apply(modifier=md.name)
            except Exception as e: print('apply', e)
        for c in (c1, c2): bpy.data.objects.remove(c, do_unlink=True)
    md = wall.modifiers.new('bv', 'BEVEL'); md.width = 0.05; md.segments = 2; md.limit_method = 'ANGLE'
    bpy.context.view_layer.update()
    pts = [wall.matrix_world @ Vector(c) for c in wall.bound_box]
    wall.location += Vector((0, loc[1] - min(p.y for p in pts), loc[2] - min(p.z for p in pts))) + Vector((loc[0], 0, 0))
    return wall


def fan_unit(name, loc, R=1.6, rotz=0.0, parent=None):
    """big axial mine ventilator seen through a circular grille (blades spin via ['rot'])"""
    root = link(bpy.data.objects.new(name, None)); root.location = Vector(loc); root.rotation_euler = (0, 0, math.radians(rotz))
    if parent: root.parent = parent
    sm = steel_mat('fanshroud', (0.32, 0.34, 0.33), 0.9)
    bm_ = principled_mat('fanblade', (0.5, 0.5, 0.48), 0.38, 0.85)
    # shroud: thick ring (lathe)
    sh_ = lathe(name + '_shroud', [(R + 0.05, -0.6), (R + 0.22, -0.6), (R + 0.22, 0.25), (R + 0.32, 0.3), (R + 0.32, 0.38), (R + 0.05, 0.38)], 72, sm, cap_bot=False)
    sh_.rotation_euler = (math.radians(-90), 0, 0); sh_.parent = root
    rot = link(bpy.data.objects.new(name + '_rot', None)); rot.parent = root; rot.location = (0, 0.15, 0)
    hub = sph(name + '_hub', 0.42, (0, 0, 0), bm_, 3); hub.scale = (1, 0.7, 1); hub.parent = rot
    for i in range(9):
        a = i * math.tau / 9
        b = box(name + f'_bl{i}', (0.36, 0.05, R - 0.4), (0, 0, 0), bm_, 0.02)
        b.parent = rot; b.rotation_euler = (0, a, 0)
        b.location = (math.sin(a) * (R / 2 + 0.15), 0, math.cos(a) * (R / 2 + 0.15))
        b.rotation_mode = 'XYZ'; b.rotation_euler = (math.radians(0), a, 0)
        b.rotation_euler.rotate_axis('Z', math.radians(28))
    # grille: concentric rings + radial bars (front)
    gm = steel_mat('grille', (0.25, 0.25, 0.24), 3.0)
    segs = []
    for rr in [R * k / 6 for k in range(1, 7)]:
        n = 48
        for i in range(n):
            a0, a1 = i * math.tau / n, (i + 1) * math.tau / n
            segs.append(((rr * math.cos(a0), -0.45, rr * math.sin(a0)), (rr * math.cos(a1), -0.45, rr * math.sin(a1))))
    for i in range(16):
        a = i * math.tau / 16; segs.append(((0, -0.45, 0), (R * math.cos(a), -0.45, R * math.sin(a))))
    g = beams_mesh(name + '_grille', segs, 0.025, gm); g.parent = root
    # inner duct darkness
    dk = cyl(name + '_dk', R + 0.05, 0.1, (0, 0.9, 0), principled_mat('fandark', (0.01, 0.01, 0.01), 0.9), 48, rot=(90, 0, 0)); dk.parent = root
    return dict(root=root, rot=rot)


def fan_house(name='fh', loc=(9.5, 0.0, 0.0), W=7.0, D=6.0, H=5.2, fanR=1.6):
    root = link(bpy.data.objects.new(name, None)); root.location = Vector(loc)
    wm = tm('fhwall', 'brick_wall_001', 0.45, tint=(0.62, 0.5, 0.42), rough=1.0, val=0.75)
    cm = tm('fhconc', 'dirty_concrete', 0.4, tint=(0.55, 0.53, 0.5), rough=1.0, val=0.8)
    # walls (front wall with a round hole for the fan)
    import bmesh
    front = arch_wall(name + '_front', W, H, 0.35, 0.01, 0.01, wm)   # placeholder solid wall
    front.parent = root; front.location = (0, 0, 0)
    for nm_, sz, lc in (('_l', (0.35, D, H), (-W / 2 + 0.175, D / 2, H / 2)), ('_r', (0.35, D, H), (W / 2 - 0.175, D / 2, H / 2)), ('_b', (W, 0.35, H), (0, D - 0.175, H / 2))):
        b = box(name + nm_, sz, lc, wm); b.parent = root
    # roof: grid of slabs (can blow off)
    slabs = []
    nx, ny = 4, 3
    for i in range(nx):
        for j in range(ny):
            s = box(name + f'_rf{i}{j}', (W / nx + 0.02, D / ny + 0.02, 0.3), (-W / 2 + (i + 0.5) * W / nx, (j + 0.5) * D / ny, H + 0.15), cm)
            s.parent = root; slabs.append(dict(o=s, p0=s.location.copy(), i=i, j=j))
    # parapet
    b = box(name + '_par', (W + 0.3, 0.3, 0.5), (0, -0.05, H + 0.4), cm); b.parent = root
    # cut a round opening in front wall by boolean
    ct = cyl(name + '_cut', fanR + 0.25, 2.0, (0, 0, 2.5), None, 64, rot=(90, 0, 0))
    ct.parent = root
    md = front.modifiers.new('bo', 'BOOLEAN'); md.object = ct; md.operation = 'DIFFERENCE'; md.solver = 'EXACT'
    ct.hide_render = True; ct.display_type = 'WIRE'
    fan = fan_unit(name + '_fan', (0, 0.25, 2.5), fanR, 0.0, root)
    # sign
    sg = box(name + '_sign', (3.6, 0.06, 0.55), (0, -0.04, H - 0.55), principled_mat('signbg', (0.75, 0.72, 0.62), 0.6)); sg.parent = root
    tmat = principled_mat('signtxt', (0.55, 0.06, 0.04), 0.5)
    t = txt3(name + '_signt', 'MAIN MECHANICAL VENTILATOR', 0.2, (0, -0.08, H - 0.56), (90, 0, 0), tmat, 'barlow.ttf'); t.parent = root
    # wall lamp
    lm = lamp_glass('NOEM_sodium', (1.0, 0.6, 0.25), 30.0)
    g = sph(name + '_wl', 0.12, (W / 2 - 0.7, -0.25, H - 0.9), lm, 2); g.parent = root
    l = point(name + '_wll', (W / 2 - 0.7, -0.6, H - 0.95), 250.0, (1.0, 0.6, 0.28), 0.1); l.parent = root
    return dict(root=root, fan=fan, slabs=slabs, front=front)


def ground_ext(size=400.0, mat=None, ymax=None):
    m = mat or _MC.get('extground')
    if m is None:
        m = tex_mat('extground', 'gravel_floor', 0.4, tint=(0.2, 0.18, 0.16), rough_mul=1.0, nrm=1.2, sat=0.5, val=0.65)
        wet_patches(m, 0.6, 0.12, 0.5); m['smart_done'] = 1; _MC['extground'] = m
    if ymax is None: return plane('ground', size, size, (0, 0, 0), mat=m)
    g = plane('ground', size, size / 2, (0, ymax - size / 4, 0), mat=m)
    for sx in (-1, 1):
        plane(f'gside{sx}', size / 2 - 2.6, 1.0, (sx * (2.6 + (size / 2 - 2.6) / 2), ymax + 0.5, 0), mat=m)
    return g


HILL = dict(h=7.0, y0=1.15, seed=3, flat_x=7.4)


def hill_z(x, y):
    """world height of the embankment at (x,y)"""
    h = HILL['h']; yl = y - HILL['y0']
    if yl < 0: return 0.0
    fr = 1 - math.exp(-((yl / 7.0) ** 2))
    ix = 1.0 - smooth01((abs(x) - HILL['flat_x']) / 2.0)
    base = h * max(ix, fr) + 7.0 * smooth01((yl - 12.0) / 40.0)
    n = mnoise.fractal(Vector((x * 0.07 + HILL['seed'], yl * 0.07, 0)), 0.6, 2.0, 6)
    return max(0.0, base + n * 1.3 * max(fr, 0.4 * ix))


def hill(name, loc, sx, sy, h, seed=2, mat=None, flat_x=7.4):
    HILL.update(h=h, y0=loc[1], seed=seed, flat_x=flat_x)
    nx, ny = 110, 70; cos = []; fcs = []
    for i in range(nx + 1):
        for j in range(ny + 1):
            u, v = i / nx, j / ny
            x = (u - 0.5) * sx; y = (v ** 1.4) * sy
            cos.append((x, y, hill_z(x, y + loc[1])))
    for i in range(nx):
        for j in range(ny):
            a = i * (ny + 1) + j; fcs.append((a, a + ny + 1, a + ny + 2, a + 1))
    me = bpy.data.meshes.new(name); me.from_pydata(cos, [], fcs); me.update()
    for p in me.polygons: p.use_smooth = True
    ob = link(bpy.data.objects.new(name, me)); ob.location = Vector(loc)
    ob.data.materials.append(mat or tm('hillm', 'brown_mud_02', 0.18, tint=(0.3, 0.27, 0.22), rough=1.0, val=0.6))
    return ob


def smooth01(x):
    x = clamp(x); return x * x * (3 - 2 * x)


def bushes(name, spots, seed=4):
    rnd = random.Random(seed)
    lm, nt = mat_new('bushm')
    tc = nt.new('ShaderNodeTexCoord'); nz = nt.new('ShaderNodeTexNoise', i_Scale=6.0, i_Detail=4.0); nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    cr = nt.new('ShaderNodeValToRGB'); nt.ln(nz, cr); cr.color_ramp.elements[0].color = (0.02, 0.04, 0.015, 1); cr.color_ramp.elements[1].color = (0.08, 0.12, 0.04, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.8); nt.ln(cr, p, 0, 'Base Color')
    bpn = nt.new('ShaderNodeBump', i_Strength=0.8); nt.l.new(nz.outputs['Fac'], bpn.inputs['Height']); nt.ln(bpn, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o); lm['smart_done'] = 1
    out = []
    for i, (x, y, z, r) in enumerate(spots):
        b = rock_lump(f'{name}{i}', r, seed + i, lm, 3, 0.45, sharp=False); b.location = (x, y, z + r * 0.4)
        for pp in b.data.polygons: pp.use_smooth = True
        out.append(b)
    return out


def trees_bg(name, n=40, seed=3, y=(28, 70), x=(-50, 50)):
    """dark tree silhouettes behind (trunk + blobby crowns)"""
    rnd = random.Random(seed)
    tm_ = principled_mat('trunk', (0.05, 0.04, 0.03), 0.9)
    spots = []
    for i in range(n):
        xx = rnd.uniform(*x); yy = rnd.uniform(*y)
        h = rnd.uniform(7, 13); z0 = hill_z(xx, yy) - 0.3
        cyl(f'{name}t{i}', 0.18, h * 0.6, (xx, yy, z0 + h * 0.3), tm_, 8)
        for k in range(3):
            spots.append((xx + rnd.uniform(-1.4, 1.4), yy + rnd.uniform(-1.4, 1.4), z0 + h * rnd.uniform(0.55, 0.85), rnd.uniform(1.6, 2.6)))
    return bushes(name + 'c', spots, seed)


def portal_env(night=True, fan_rot=True, inner_lamps=True, sepia=False, fog=0.004):
    """Chinakuri incline mouth: masonry portal in an embankment, rails, headframe behind, fan house right"""
    E = {}
    if night:
        night_world(0.08, 'kloppenheim_02_puresky', 30.0, (0.5, 0.6, 0.85))
    ground_ext(ymax=0.6)
    stm = tm('portalst', 'old_stone_wall', 0.4, tint=(0.6, 0.56, 0.5), rough=1.0, val=0.8)
    E['wall'] = arch_wall('portal', 15.0, 7.2, 1.2, 4.4, 4.7, stm, (0, 0, 0))
    # soot above arch
    # headwall behind the facade, closing around the gallery mouth
    prof = gal_profile(GW - 0.05, GH_ - 0.02)
    cos = [(x, -2.0, z - 0.02) for x, z in prof] + [(x, 4.0, z - 0.02) for x, z in prof]
    n = len(prof); fcs = [tuple(range(n))[::-1], tuple(range(n, 2 * n))] + [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)] + [(n - 1, 0, n, 2 * n - 1)]
    me = bpy.data.meshes.new('throatc'); me.from_pydata(cos, [], fcs); me.update()
    tc_ = link(bpy.data.objects.new('throatc', me)); tc_.hide_render = True; tc_.display_type = 'WIRE'
    hw_ = box('headwall', (8.0, 0.6, 7.0), (0, 1.25, 3.5), stm)
    md = hw_.modifiers.new('bo', 'BOOLEAN'); md.object = tc_; md.operation = 'DIFFERENCE'; md.solver = 'EXACT'
    # hazard pillars
    hz = stripe_mat()
    for sx in (-1, 1):
        box(f'pil{sx}', (0.6, 0.5, 4.2), (sx * 2.65, -0.15, 2.1), hz, 0.03)
    # header plate
    pm = principled_mat('plate', (0.08, 0.1, 0.12), 0.5, 0.3)
    box('hdr', (4.2, 0.08, 0.6), (0, -0.05, 5.55), pm, 0.02)
    tw = principled_mat('platetxt', (0.92, 0.9, 0.82), 0.5)
    txt3('hdrt', 'CHINAKURI III  ·  INCLINE', 0.32, (0, -0.1, 5.55), (90, 0, 0), tw, 'barlow.ttf')
    # embankment around + over the portal
    E['hill'] = hill('hill', (0, 1.15, 0), 110.0, 60.0, 7.0, 3)
    # inside: inclined gallery going down (y>0), slope ~ -9 deg
    gl = link(bpy.data.objects.new('incline', None)); gl.rotation_euler = (math.radians(-9), 0, 0); gl.location = (0, 0.6, 0)
    g = gallery('pgal', 60.0, 0.0, 0.16, 7, 0.08, mat=wall_mat()); g.parent = gl
    fl = plane('pfloor', GW + 0.4, 60.0, (0, 30.0, 0.0), mat=floor_mat()); fl.parent = gl
    ra = rails('prail', 0.0, 60.0, 0.0)
    for o in ra: o.parent = gl
    ss = steel_sets('psets', 0.0, 60.0, 1.8)
    for o in ss: o.parent = gl
    if inner_lamps:
        LL = mine_lamps('pml', 3.0, 60.0, 6.0, -1, 2.3, 30.0)
        for d in LL:
            for k in ('b', 'g', 'l'): d[k].parent = gl
        E['lamps'] = LL
    # rails outside continue straight on the ground (y<0)
    rails('orail', -40.0, 0.6, 0.0)
    E['hf'] = headframe('hf', (-1.0, 26.0, hill_z(-1.0, 26.0) - 0.3), 24.0)
    E['fh'] = fan_house('fh', (11.5, -0.8, 0.0))
    # floodlight poles
    pm2 = steel_mat('pole', (0.3, 0.3, 0.3), 2.0); lm = lamp_glass('NOEM_sodium', (1.0, 0.6, 0.25), 30.0)
    for i, (x, y) in enumerate(((-9.0, -6.0), (7.4, -5.5))):
        cyl(f'pole{i}', 0.09, 8.0, (x, y, 4.0), pm2, 12)
        box(f'flh{i}', (0.5, 0.25, 0.35), (x, y + 0.15, 8.0), principled_mat('flhm', (0.1, 0.1, 0.1), 0.5))
        plane(f'flg{i}', 0.42, 0.28, (x, y + 0.28, 8.0), (90, 0, 0), lm)
        spot(f'fl{i}', (x, y + 0.4, 8.0), (x * 0.25, 1.0, 2.0), 9000.0, (1.0, 0.62, 0.3), 75, 0.7, 0.2)
    # moonlight + sky fill
    sun(38, 150, 0.35, (0.55, 0.65, 1.0), 1.0)
    # stone trim (voussoirs) around the arch
    trm = tm('trimst', 'old_stone_wall', 0.6, tint=(0.7, 0.66, 0.6), rough=1.0, val=0.85)
    hw = 2.2; spring = 4.7 - hw
    apts = [(hw + 0.18, -0.12, 0.0), (hw + 0.18, -0.12, spring)] + [((hw + 0.18) * math.cos(a), -0.12, spring + (hw + 0.18) * math.sin(a)) for a in [math.pi * i / 32 for i in range(1, 32)]] + [(-hw - 0.18, -0.12, spring), (-hw - 0.18, -0.12, 0.0)]
    curve_obj('archtrim', apts, 0.26, trm, sides=4)
    # soot stain above the arch (decal)
    sm, snt = mat_new('soot'); sg = snt.new('ShaderNodeTexGradient'); sg.gradient_type = 'SPHERICAL'
    stc = snt.new('ShaderNodeTexCoord'); smp = snt.new('ShaderNodeMapping', i_Scale=(1.0, 1.0, 1.0)); snt.l.new(stc.outputs['Generated'], smp.inputs['Vector'])
    sl_ = snt.new('ShaderNodeVectorMath', operation='SUBTRACT'); sl_.inputs[1].default_value = (0.5, 0.5, 0.5); snt.ln(smp, sl_)
    sg2 = snt.new('ShaderNodeTexGradient'); sg2.gradient_type = 'SPHERICAL'; snt.l.new(sl_.outputs[0], sg2.inputs['Vector'])
    snz = snt.new('ShaderNodeTexNoise', i_Scale=6.0); snt.l.new(stc.outputs['Generated'], snz.inputs['Vector'])
    sa = snt.new('ShaderNodeMath', operation='MULTIPLY'); snt.l.new(sg2.outputs['Fac'], sa.inputs[0]); snt.l.new(snz.outputs['Fac'], sa.inputs[1])
    sa2 = snt.new('ShaderNodeMath', operation='MULTIPLY', i_1=1.6, use_clamp=True); snt.ln(sa, sa2)
    st_ = snt.new('ShaderNodeBsdfTransparent'); sp_ = snt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.9); sp_.inputs['Base Color'].default_value = (0.01, 0.01, 0.01, 1)
    smx = snt.new('ShaderNodeMixShader'); snt.ln(sa2, smx); snt.ln(st_, smx, 0, 1); snt.ln(sp_, smx, 0, 2)
    so = snt.new('ShaderNodeOutputMaterial'); snt.ln(smx, so); sm.blend_method = 'BLEND'; sm['smart_done'] = 1

    # portal mouth lamp
    sph('arclamp', 0.14, (0, -0.25, 4.95), lm, 2); point('arcl', (0, -0.8, 4.8), 300.0, (1.0, 0.62, 0.3), 0.1)
    # props: mine cart outside, timber stack, coal heap
    E['cart'] = import_gltf(f'{A}/sf/cart/scene.gltf', (0.0, -5.5, 0.42 + 0.22), (0, 0, 0), 0.62, 'cart')
    for o in kids(E['cart']):
        if 'Rail' in o.name or any('Rails' in (s.material.name if s.material else '') for s in o.material_slots): o.hide_render = True
    wd = wood_mat('timber', (0.45, 0.35, 0.25), 1.2)
    items = [((-6.0, -3.5 + 0.0, 0.12 + 0.24 * k), (3.2, 0.22, 0.22), 90 + random.uniform(-3, 3)) for k in range(4) for _ in range(1)]
    items = []
    for k in range(4):
        for i in range(5 - k):
            items.append(((-6.2 + 0.26 * i + 0.13 * k, -3.0, 0.12 + 0.23 * k), (0.22, 3.2, 0.22), random.uniform(-2, 2)))
    boxes_mesh('timbers', items, wd)
    ch = rock_lump('coalheap', 2.2, 9, coal_mat('heapcoal', 2.0), 5, 0.25, sharp=False); ch.location = (-8.5, 3.0, -0.6); ch.scale = (1.4, 1.0, 0.55)
    E['bush'] = bushes('bsh', [(-13, 2.5, 0, 1.2), (-10.5, -1.2, 0, 0.8), (6.2, 1.8, 0, 0.9), (16.5, 3.0, 0, 1.4), (-16, 6, 1.2, 1.6), (14, 9, 3.0, 1.5)])
    trees_bg('tr', 60, 3, (10, 70), (-55, 55))
    if fog > 0: E['fog'] = fog_box('fogx', (0, 0, 9), (90, 90, 18), fog, (0.75, 0.78, 0.85), 0.6)
    return E


def fan_spin(F, t, speed=6.0, t_stop=None, dur=2.0):
    """rotate fan blades; spin-down from t_stop over dur"""
    if t_stop is None or t < t_stop: a = speed * t
    else:
        u = min(1.0, (t - t_stop) / dur); a = speed * t_stop + speed * dur * (u - 0.5 * u * u)
    F['rot'].rotation_euler = (0, a, 0)


# ---------------------------------------------------------------- office / investigation table
def office_env(lamp=True, window=True):
    E = {}
    world_color((0.01, 0.012, 0.016), 1.0)
    wm = tm('offwall', 'dirty_concrete', 0.35, tint=(0.5, 0.5, 0.47), rough=1.0, val=0.8)
    fm = tm('offfloor', 'concrete_floor_worn_001' if os.path.exists(f'{A}/tex/concrete_floor_worn_001_Diffuse.jpg') else 'brushed_concrete', 0.4, tint=(0.45, 0.43, 0.4))
    plane('ofloor', 12, 12, (0, 0, 0), mat=fm)
    box('owall_b', (12, 0.2, 4.0), (0, 3.2, 2.0), wm)
    box('owall_l', (0.2, 12, 4.0), (-4.5, 0, 2.0), wm)
    box('oceil', (12, 12, 0.2), (0, 0, 3.6), wm)
    # table
    tt = tm('tabletop', 'wood_table_001' if os.path.exists(f'{A}/tex/wood_table_001_Diffuse.jpg') else 'wood_planks_dirt', 0.6, tint=(0.75, 0.6, 0.48), rough=0.8)
    E['table'] = box('table', (2.2, 1.1, 0.06), (0, 0, 0.78), tt, 0.01)
    for sx in (-1, 1):
        for sy in (-1, 1):
            box(f'tleg{sx}{sy}', (0.07, 0.07, 0.75), (sx * 1.0, sy * 0.47, 0.375), tt)
    # papers & map on table
    pm = principled_mat('paper', (0.85, 0.83, 0.78), 0.7)
    rnd = random.Random(4)
    for i in range(6):
        p = plane(f'pap{i}', 0.21, 0.297, (rnd.uniform(-0.9, 0.7), rnd.uniform(-0.35, 0.35), 0.812 + 0.001 * i), (0, 0, rnd.uniform(-25, 25)), pm)
    # wall: mine plan poster + safety board
    if os.path.exists(f'{A}/gen/mineplan.jpg'):
        mp, nt = mat_new('mineplan'); ti = nt.new('ShaderNodeTexImage'); ti.image = img(f'{A}/gen/mineplan.jpg')
        p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.7); nt.ln(ti, p, 0, 'Base Color'); o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
        pl = plane('poster', 1.6, 1.1, (-0.5, 3.09, 2.0), (90, 0, 0), mp)
        bpy.context.view_layer.objects.active = pl
    if lamp:
        # hanging industrial lamp over table
        lm = lamp_glass('NOEM_offlamp', (1.0, 0.85, 0.65), 12.0)
        sh_ = lathe('lshade', [(0.04, 0.0), (0.12, -0.05), (0.26, -0.22), (0.27, -0.24)], 48, principled_mat('shade', (0.12, 0.2, 0.16), 0.4, 0.5), cap_bot=False)
        sh_.location = (0, 0, 2.1)
        sph('bulb', 0.05, (0, 0, 1.96), lm, 2)
        curve_obj('lcord', [(0, 0, 2.1), (0, 0, 3.6)], 0.006, principled_mat('cord', (0.02, 0.02, 0.02), 0.5), sides=6)
        E['lamp'] = spot('olamp', (0, 0, 1.95), (0, 0, 0), 260.0, (1.0, 0.82, 0.6), 95, 0.8, 0.06)
    area('ofill', (-2.5, -3.0, 2.5), (0, 0, 1.0), 60.0, (0.55, 0.65, 0.9), 2.0)
    area('orim', (2.5, 2.6, 2.6), (0, 0, 1.2), 90.0, (1.0, 0.75, 0.5), 1.2)
    return E


def grenade(name, loc, h=0.11, rotz=0.0):
    r = import_gltf(f'{A}/sf/gren/scene.gltf', name=name)
    s = h / 11.4; r.scale = (s, s, s); r.location = Vector(loc) + Vector((0, 0, 5.68 * s)); r.rotation_euler = (0, 0, math.radians(rotz))
    return r


def dynamite(name, loc, rotz=0.0, sc=1.0):
    r = import_gltf(f'{A}/sf/dyn/scene.gltf', name=name)
    r.scale = (sc,) * 3; r.location = Vector(loc); r.rotation_euler = (0, 0, math.radians(rotz))
    return r


def detector(name, loc, rotz=0.0, sc=1.4):
    r = import_gltf(f'{A}/sf/det/scene.gltf', name=name)
    r.scale = (sc,) * 3; r.location = Vector(loc); r.rotation_euler = (0, 0, math.radians(rotz))
    return r


def ch4(name, loc, s=1.0, parent=None):
    """methane molecule: carbon + 4 hydrogens (tetrahedral)"""
    root = link(bpy.data.objects.new(name, None)); root.location = Vector(loc); root.scale = (s,) * 3
    if parent: root.parent = parent
    cm = principled_mat('mol_c', (0.04, 0.05, 0.06), 0.25) if 'mol_c' not in bpy.data.materials else bpy.data.materials['mol_c']
    hm = bpy.data.materials.get('mol_h') or principled_mat('mol_h', (0.85, 0.92, 1.0), 0.2, emit=(0.4, 0.8, 1.0), es=1.5)
    bm_ = bpy.data.materials.get('mol_b') or principled_mat('mol_b', (0.7, 0.75, 0.8), 0.3)
    c = sph(name + '_c', 0.5, (0, 0, 0), cm, 3); c.parent = root
    for i, d in enumerate([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]):
        v = Vector(d).normalized()
        h = sph(name + f'_h{i}', 0.32, v * 1.05, hm, 3); h.parent = root
        b = cyl(name + f'_b{i}', 0.09, 0.8, v * 0.55, bm_, 12); b.rotation_mode = 'QUATERNION'; b.rotation_quaternion = v.to_track_quat('Z', 'Y'); b.parent = root
    return root

# ======================================================================= reel65 shots
# local time t = tfr(fr); word onsets are global -> use W(sid, g) = g - T0(sid)
def W(sid, g): return g - T0(sid)


def nv_point(*a, **k): return nv(point(*a, **k))


def nv(l):
    """fire light: don't light the (smoky) fire volume itself"""
    try: l.visible_volume_scatter = False
    except Exception: pass
    return l


def face_to(a, b):
    d = Vector(b) - Vector(a); return math.degrees(math.atan2(d.x, -d.y))


def dup(src, name, loc=(0, 0, 0), rot=(0, 0, 0), sc=1.0):
    """linked-data copy of an imported hierarchy"""
    r = link(bpy.data.objects.new(name, None))
    inv = src.matrix_world.inverted()
    for o in kids(src):
        n = link(bpy.data.objects.new(name + '_' + o.name, o.data)); n.matrix_world = inv @ o.matrix_world; n.parent = r
    r.location = Vector(loc); r.rotation_euler = [math.radians(a) for a in rot]; r.scale = (sc,) * 3
    return r


def recenter(o):
    """move origin to mesh centre (lib primitives bake transforms)"""
    if o.type != 'MESH': return o
    me = o.data; c = sum((v.co for v in me.vertices), Vector()) / max(1, len(me.vertices))
    for v in me.vertices: v.co -= c
    o.location = o.location + c
    return o


def readout(tag):
    for m in bpy.data.materials:
        if not m.node_tree: continue
        for n in m.node_tree.nodes:
            if n.type == 'TEX_IMAGE' and n.image:
                if 'Readout_baseColor' in n.image.name: n.image = img(f'{A}/gen/ro_{tag}.jpg')
                elif 'Readout_emissive' in n.image.name: n.image = img(f'{A}/gen/roe_{tag}.jpg')


def hide_all(root, h=True):
    root.hide_render = h
    for o in kids(root): o.hide_render = h


def gas_mat(name='gas', dens=0.5, em=0.6):
    return vol_mat(name, (0.78, 0.9, 1.0), dens, 2.2, 0.46, 0.3, emit_col=(0.3, 0.72, 1.0), aniso=0.3)


def fire_mat(name='fireb', dens=3.0, shape='sphere'):
    return vol_mat(name, (0.12, 0.1, 0.09), dens, 2.4, 0.38, 0.35, fire=True, absorb=(0.05, 0.04, 0.03), aniso=0.1, shape=shape)


def flame_mat(name, dens=4.0, nscale=3.0, E=8.0, shape='sphere', smoke=0.6):
    """flame volume: contrasty noise -> orange/yellow emission core + dark smoke. values {name}D/W/E"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord'); ob = tc.outputs['Object']
    ln = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.l.new(ob, ln.inputs[0])
    fo = nt.new('ShaderNodeMapRange', i_1=1.0, i_2=0.25, i_3=0.0, i_4=1.0); nt.l.new(ln.outputs['Value'], fo.inputs[0])
    sc = nt.new('ShaderNodeVectorMath', operation='SCALE'); nt.l.new(ob, sc.inputs[0]); sc.inputs['Scale'].default_value = nscale
    wv = nt.new('ShaderNodeValue', name=name + 'W'); wv.outputs[0].default_value = 0.0
    nz = nt.new('ShaderNodeTexNoise', i_Detail=10.0, i_Roughness=0.66); nz.noise_dimensions = '4D'
    nt.l.new(sc.outputs[0], nz.inputs['Vector']); nt.ln(wv, nz, 0, 'W')
    try: nz.inputs['Distortion'].default_value = 0.6
    except Exception: pass
    # combine noise with radial falloff -> flame field f in 0..1
    npw = nt.new('ShaderNodeMath', operation='POWER', i_1=3.0); nt.l.new(nz.outputs['Fac'], npw.inputs[0])
    mf = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(npw, mf); nt.ln(fo, mf, 0, 1)
    mf2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=8.0); nt.ln(mf, mf2)
    dm = nt.new('ShaderNodeMapRange', i_1=0.25, i_2=0.6); nt.ln(mf2, dm)
    em = nt.new('ShaderNodeMapRange', i_1=0.5, i_2=1.6); nt.ln(mf2, em)
    ep = nt.new('ShaderNodeMath', operation='POWER', i_1=2.2); nt.ln(em, ep)
    dv = nt.new('ShaderNodeValue', name=name + 'D'); dv.outputs[0].default_value = dens
    d2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(dm, d2); nt.ln(dv, d2, 0, 1)
    ev = nt.new('ShaderNodeValue', name=name + 'E'); ev.outputs[0].default_value = E
    e2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(ep, e2); nt.ln(ev, e2, 0, 1)
    cr = nt.new('ShaderNodeValToRGB'); nt.ln(em, cr)
    el = cr.color_ramp.elements; el[0].position = 0.0; el[0].color = (0.55, 0.06, 0.005, 1); el[1].position = 1.0; el[1].color = (1.0, 0.62, 0.2, 1)
    e3 = el.new(0.5); e3.color = (1.0, 0.28, 0.03, 1)
    pv = nt.new('ShaderNodeVolumePrincipled'); pv.inputs['Color'].default_value = (0.03, 0.028, 0.026, 1); pv.inputs['Anisotropy'].default_value = 0.2
    pv.inputs['Absorption Color'].default_value = (smoke * 0.1,) * 3 + (1,)
    nt.ln(d2, pv, 0, 'Density'); nt.ln(cr, pv, 0, 'Emission Color'); nt.ln(e2, pv, 0, 'Emission Strength')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(pv, o, 0, 'Volume')
    m['smart_done'] = 1
    return m


def smoke_mat(name='smk', dens=1.5, col=(0.07, 0.07, 0.07)):
    return vol_mat(name, col, dens, 1.3, 0.4, 0.35, absorb=(0.04, 0.04, 0.04), aniso=0.4)


def dust_mat(name='dust', dens=1.5):
    return vol_mat(name, (0.22, 0.19, 0.15), dens, 1.8, 0.42, 0.3, absorb=(0.06, 0.05, 0.04), aniso=0.3)


def red_x(name, loc, s=0.12, rot=(90, 0, 0), st=14.0):
    """3D red cross (two emissive bars); grows via root scale"""
    root = link(bpy.data.objects.new(name, None)); root.location = Vector(loc); root.rotation_euler = [math.radians(a) for a in rot]
    gm = glow_mat('NOEM_redx', (1.0, 0.06, 0.03), st)
    for i, a in enumerate((45, -45)):
        b = box(f'{name}{i}', (s * 1.5, s * 0.16, s * 0.05), (0, 0, 0), gm, 0.004); b.parent = root; b.rotation_euler = (0, 0, math.radians(a))
        b.rotation_euler = (0, math.radians(0), math.radians(a))
    root.scale = (0.001,) * 3
    return root


def grow(o, t, a, d=0.25, s1=1.0):
    k = ease((t - a) / d) if t >= a else 0.0
    o.scale = (max(0.001, k * s1),) * 3; return k


def miner(key, loc, face, hat_col=(0.95, 0.75, 0.1), lamp_w=4.0, name=None, tilt=(0, 0), lamp=True, h=None):
    r = char(key, loc, face, h, name, tilt); helmet(r, hat_col, lamp, lamp_w); return r


def tunnel_scene(L=50.0, y0=-6.0, fog=0.018, face_y=None, lamp_w=22.0, lamps=True):
    E = tunnel_env(L, y0, lamps=lamps, lamp_w=lamp_w * 2.5)
    if face_y is not None:
        E['face'], E['holes'] = coal_face('cf', face_y)
    if fog > 0: E['fog'] = fog_box('tfog', (0, y0 + L / 2, 1.6), (GW, L, 3.2), fog, (0.8, 0.8, 0.8), 0.6)
    return E


def tunnel_ambient(E, t, seed=0, amt=0.15):
    lamp_flicker(E, t, seed, amt)


# ---------------------------------------------------------------- earth cutaway (S02)
def earth_section(levels=6, depth=34.0):
    E = {}
    world_color((0.006, 0.008, 0.014), 1.0)
    Wd, Dp = 30.0, 14.0
    lay = [(0.0, -1.6, 'brown_mud_02', (0.5, 0.4, 0.3)), (-1.6, -9.5, 'coast_sand_rocks_02', (0.62, 0.52, 0.4)), (-9.5, -10.4, None, None),
           (-10.4, -19.5, 'dark_rock_02', (0.45, 0.43, 0.42)), (-19.5, -20.6, None, None), (-20.6, -33.0, 'rock_face', (0.55, 0.47, 0.38)),
           (-33.0, -35.2, None, None), (-35.2, -44.0, 'dark_rock', (0.38, 0.36, 0.35))]
    for i, (z1, z0, tx, tint) in enumerate(lay):
        m = coal_mat(f'eseam{i}', 0.6, (0.05, 0.048, 0.046), 0.45) if tx is None else tm(f'elay{i}', tx, 0.12, tint=tint, rough=1.0, val=1.3)
        box(f'lay{i}', (Wd, Dp, z1 - z0), (0, Dp / 2, (z1 + z0) / 2), m)
    gr = tm('egrass', 'brown_mud_02', 0.08, tint=(0.35, 0.33, 0.22), val=0.6)
    plane('esurf', 300, 300, (0, 150 + 0.0, 0.0), mat=gr)
    plane('esurf2', 300, 150, (0, -75, -44.0), mat=principled_mat('void', (0.0, 0.0, 0.0), 1.0))
    # galleries cut in the section face: switchback inclines down to the working level
    dm = principled_mat('egal', (0.02, 0.012, 0.006), 0.9, emit=(1.0, 0.55, 0.2), es=0.6)
    lm = glow_mat('NOEM_egl', (1.0, 0.7, 0.35), 12.0)
    zs = [-depth * k / levels for k in range(levels + 1)]
    segs = []
    for k in range(levels):
        xa, xb = (-10.0, 10.0) if k % 2 == 0 else (10.0, -10.0)
        segs.append(((xa, zs[k]), (xb, zs[k + 1])))
    E['segs'] = segs
    for k, ((xa, za), (xb, zb)) in enumerate(segs):
        c = Vector(((xa + xb) / 2, -0.02, (za + zb) / 2)); d = Vector((xb - xa, 0, zb - za)); L_ = d.length
        curve_obj(f'egal{k}', [(xa, -0.05, za), (xb, -0.05, zb)], 0.2, dm, sides=8)
        for j in range(7):
            u = (j + 0.5) / 7; p = Vector((xa, -0.06, za)).lerp(Vector((xb, -0.06, zb)), u)
            sph(f'egl{k}_{j}', 0.07, (p.x, p.y, p.z + 0.12), lm, 1)
    # shaft head on the surface
    E['hf'] = headframe('ehf', (-11.5, 2.0, 0.0), 4.2, 0.9, 0.4, lamps=False)
    box('emouth', (1.2, 0.06, 0.9), (-10.6, -0.02, -0.1), dm)
    # working level gallery + 58 cap lamps
    wl = box('ework', (16.0, 0.06, 0.65), (2.0, -0.02, -depth - 0.4), dm)
    cm = glow_mat('NOEM_capdot', (1.0, 0.86, 0.6), 0.0)
    rnd = random.Random(58); dots = []
    for i in range(58):
        x = -5.6 + 15.2 * (i / 57.0) + rnd.uniform(-0.08, 0.08); z = -depth - 0.4 + rnd.uniform(-0.18, 0.18)
        s_ = sph(f'cap{i}', 0.07, (x, -0.07, z), cm, 1); s_.scale = (0.001,) * 3; dots.append((s_, rnd.uniform(0, 0.6)))
    E['dots'] = dots
    # depth gauge
    rg = glow_mat('NOEM_gauge', (1.0, 0.12, 0.06), 8.0)
    gauge = link(bpy.data.objects.new('gauge', None)); gauge.location = (12.6, -0.15, 0.0)
    gb = box('gaugeb', (0.12, 0.05, 1.0), (0, 0, -0.5), rg); gb.parent = gauge
    ticks = []
    for k in range(8):
        tk = box(f'tick{k}', (0.5, 0.05, 0.06), (12.6 - 0.25, -0.15, -depth * k / 7), rg); tk.scale = (0.001,) * 3; ticks.append((tk, k / 7))
    E['gauge'] = gauge; E['ticks'] = ticks
    area('ekey', (-14, -22, 10), (0, 0, -16), 60000.0, (0.75, 0.82, 1.0), 20.0)
    area('erim', (20, -8, 6), (0, 0, -18), 15000.0, (1.0, 0.7, 0.45), 8.0)
    sun(30, 200, 1.2, (1.0, 0.85, 0.7), 2.0)
    return E


# ---------------------------------------------------------------- S01 hook tunnel with distant fire
def sh_s01():
    global UPD
    E = tunnel_scene(70.0, -6.0, 0.022)
    a = miner('miner', (-0.6, 9.0, 0), 185, lamp_w=6.0); b = miner('overall', (0.75, 12.5, 0), 172, (0.92, 0.92, 0.88), 6.0)
    fm = flame_mat('fire1', 6.0, 2.2, 12.0)
    f1 = vol_obj('fire1o', (0.2, 44.0, 1.3), (2.0, 3.2, 1.5), fm)
    sm = smoke_mat('smk1', 1.2)
    s1 = vol_obj('smk1o', (0.0, 36.0, 2.4), (2.1, 9.0, 0.7), sm)
    fl = nv_point('fireL', (0.0, 40.0, 1.2), 3000.0, (1.0, 0.42, 0.14), 0.8)
    fl2 = point('fireL2', (0.0, 30.0, 1.8), 600.0, (1.0, 0.45, 0.16), 0.5)
    cam = camera(28, (0.05, 300)); dof(cam, 12.0, 4.0)
    tb = W('S01', 1.80)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (0.35, -3.6, 1.45), (0.05, 30, 1.35)), (3.0, (0.3, 0.4, 1.5), (0.0, 30, 1.35))], focus=False)
        cam.data.dof.focus_distance = 10.5 - 4.0 * t / 3.0
        fk = 0.85 + 0.15 * math.sin(t * 23) * math.sin(t * 7.3)
        burst = math.exp(-max(0.0, t - tb) * 3.0) if t >= tb else 0.0
        fl.data.energy = 1200 * fk + 20000 * burst; fl2.data.energy = 300 * fk + 4000 * burst
        vset('fire1', W=t * 0.9, E=28.0 + 30.0 * burst); vset('smk1', W=t * 0.25)
        f1.scale = (2.0 + 0.6 * burst, 3.2 + 2.5 * burst, 1.5 + 0.4 * burst)
        lamp_flicker(E, t, 1, 0.6 if 0 < t - tb < 0.6 else 0.05)
    UPD = upd


# ---------------------------------------------------------------- S02 cutaway 58 miners / 340 m
def sh_s02():
    global UPD
    E = earth_section()
    cam = camera(32, (0.1, 2000))
    t58, t340 = W('S02', 2.94), W('S02', 4.30)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (-3.0, -60.0, -9.0), (0.6, 0, -16.0)), (2.6, (-1.0, -54.0, -11.0), (0.8, 0, -16.5))], focus=False)
        for s_, d in E['dots']: grow(s_, t, max(0.0, t58 - 0.3) + d * 0.8, 0.18)
        set_em('NOEM_capdot', 9.0)
        k = ease((t - (t340 - 0.8)) / 0.8); E['gauge'].scale = (1, 1, max(0.001, 34.0 * k))
        for tk, u in E['ticks']: tk.scale = (1.0, 1.0, 1.0) if k >= u and k > 0.01 else (0.001,) * 3
    UPD = upd


# ---------------------------------------------------------------- S03 helmet on the rails, lamp fading
def sh_s03():
    global UPD
    E = tunnel_scene(30.0, -6.0, 0.03, lamp_w=16.0)
    area('s3k', (-1.2, 6.0, 2.6), (0.6, 3.2, 0.2), 60.0, (1.0, 0.8, 0.6), 1.2)
    hh = hat('lost', (0.95, 3.2, 0.12), (14, -18, 128), (0.95, 0.75, 0.1), True, 6.0)
    sm = smoke_mat('smk3', 0.5, (0.25, 0.25, 0.25)); s3 = vol_obj('smk3o', (0, 7.0, 1.6), (2.2, 6.0, 1.2), sm)
    cam = camera(40, (0.02, 200)); dof(cam, 2.0, 2.0)
    t36 = W('S03', 6.38)
    beam = bpy.data.objects['lost_beam']
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (0.1, 1.5, 0.75), (0.95, 3.2, 0.18)), (2.0, (0.25, 2.0, 0.62), (0.95, 3.2, 0.18))])
        k = 1.0 - ease((t - t36) / 1.1) * 0.95
        k *= 1.0 if t < t36 else (0.85 + 0.15 * math.sin(t * 40))
        beam.data.energy = 6.0 * k; set_em('NOEM_caplamp', 40.0 * k)
        vset('smk3', W=t * 0.2); lamp_flicker(E, t, 2, 0.1)
    UPD = upd


# ---------------------------------------------------------------- S04 dolly to the coal face
def sh_s04():
    global UPD
    E = tunnel_scene(22.0, -6.0, 0.02, face_y=15.5, lamp_w=16.0)
    spot('wl4', (1.4, 12.0, 2.4), (0, 15.5, 1.3), 900.0, (1.0, 0.85, 0.65), 45, 0.7, 0.1)
    cam = camera(26, (0.05, 200))
    tk = W('S04', 8.38)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (0.2, 4.0, 1.5), (0.0, 15.5, 1.5)), (1.8, (0.2, 9.0, 1.5), (0.0, 15.5, 1.4))], focus=False)
        lamp_flicker(E, t, 3, 0.7 if 0 < t - tk < 0.35 else 0.05)
    UPD = upd


# ---------------------------------------------------------------- S05 portal night, crane
def sh_s05():
    global UPD
    E = portal_env()
    m1 = miner('miner', (1.6, -4.2, 0), 20); m2 = miner('vest', (-1.4, -7.5, 0), -30, (0.92, 0.92, 0.88))
    cam = camera(28, (0.1, 800))
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (9.0, -30.0, 1.4), (1.5, 2.0, 3.0)), (4.7, (3.5, -22.0, 6.5), (0.5, 4.0, 6.0))], focus=False)
        fan_spin(E['fh']['fan'], t)
    UPD = upd


# ---------------------------------------------------------------- office / investigation table props
def table_scene():
    E = office_env()
    return E


def sh_s06():
    global UPD
    E = table_scene()
    g = grenade('gren', (0.05, 0.0, 0.81), 0.11, 30)
    s = char('suit', (0.55, 0.95, 0), 200); n = char('sci', (-0.75, 0.9, 0), 160)
    x = red_x('rx', (0.05, -0.02, 0.87), 0.13, (80, 0, 0), 6.0)
    cam = camera(50, (0.02, 100)); dof(cam, 0.6, 2.0)
    tb = W('S06', 14.82)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (0.36, -0.78, 1.06), (0.05, 0.0, 0.87)), (1.6, (0.26, -0.68, 1.02), (0.05, 0.0, 0.87))])
        grow(x, t, tb, 0.18)
    UPD = upd


def coal_core(loc):
    """earth core sample: stacked rock bands"""
    bands = [(0.05, 'elay1', 'coast_sand_rocks_02', (0.62, 0.52, 0.4)), (0.025, None, None, None), (0.04, 'elay3', 'dark_rock_02', (0.45, 0.43, 0.42)), (0.02, None, None, None), (0.05, 'elay5', 'rock_face', (0.55, 0.47, 0.38))]
    z = loc[2]
    for i, (h, nm_, tx, tint) in enumerate(bands):
        m = coal_mat('coreseam', 0.3, (0.05, 0.048, 0.046), 0.45) if tx is None else tm(nm_ + 'c', tx, 0.05, tint=tint, val=0.75)
        cyl(f'core{i}', 0.035, h, (loc[0], loc[1], z + h / 2), m, 32); z += h


def lump_mat():
    if 'lumpm' in _MC: return _MC['lumpm']
    m = tex_mat('lumpm', 'dark_rock', 6.0, tint=(0.05, 0.048, 0.046), rough_mul=0.55, nrm=0.6, sat=0.1, val=0.32)
    p = _principled(m); p.inputs['Specular IOR Level'].default_value = 0.55
    m['smart_done'] = 1; _MC['lumpm'] = m
    return m


def sh_s07():
    global UPD
    E = table_scene()
    lump = recenter(rock_lump('lump', 0.06, 4, lump_mat(), 5, 0.22, sharp=False))
    lump.location = (0.0, 0.0, 0.846); lump.scale = (1.2, 1.0, 0.85)
    bpy.context.view_layer.update()
    ev = lump.evaluated_get(bpy.context.evaluated_depsgraph_get())
    bb = [ev.matrix_world @ Vector(c) for c in ev.bound_box]; lc = sum(bb, Vector()) / 8.0
    print('DBG lump', tuple(lc), tuple(lump.dimensions))
    coal_core((0.22, 0.12, 0.81))
    rim = area('lrim', (0.4, 0.5, 1.1), (0, 0, 0.86), 25.0, (1.0, 0.75, 0.5), 0.4)
    cam = camera(60, (0.01, 100)); dof(cam, 0.4, 2.2)
    tj = W('S07', 17.88)
    def upd(fr):
        t = tfr(fr)
        a = math.radians(-70 + 30 * t / 2.9)
        campath(cam, t, [(0, (0.62 * math.cos(math.radians(-70)), 0.62 * math.sin(math.radians(-70)), 1.02), (-0.005, 0.0, 0.855)),
                         (2.9, (0.52 * math.cos(math.radians(-40)), 0.52 * math.sin(math.radians(-40)), 0.98), (0.01, 0.01, 0.855))])
        rim.data.energy = 25.0 + 60.0 * ramp(t, tj, tj + 0.6)
    UPD = upd


def sh_s08():
    global UPD
    E = table_scene()
    lump = recenter(rock_lump('lump', 0.06, 4, lump_mat(), 5, 0.22, sharp=False))
    lump.location = (0.0, 0.0, 0.846); lump.scale = (1.2, 1.0, 0.85)
    gm = gas_mat('gas8', 0.0); g = vol_obj('gas8o', (0, 0, 0.92), (0.11, 0.1, 0.12), gm)
    gl = point('gasglow', (0.0, -0.05, 0.9), 0.0, (0.35, 0.75, 1.0), 0.05)
    mol = ch4('mol', (0.0, 0.0, 1.05), 0.02)
    cam = camera(60, (0.01, 100)); dof(cam, 0.35, 2.4)
    tg, td = W('S08', 19.5), W('S08', 20.0)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (0.14, -0.48, 1.0), (0.0, 0.0, 0.95)), (2.8, (0.06, -0.42, 1.04), (0.0, 0.0, 0.99))])
        k = ramp(t, tg, tg + 0.6)
        vset('gas8', D=4.0 * k, W=t * 0.5, E=0.5 * k); gl.data.energy = 1.0 * k
        km = ramp(t, td, td + 0.7); mol.scale = (max(0.001, 0.016 * km),) * 3
        mol.location = (0.03, 0.0, 0.97 + 0.09 * km); mol.rotation_euler = (0.3, 0.2, t * 0.8)
    UPD = upd


def sh_s09():
    global UPD
    world_color((0.004, 0.006, 0.012), 1.0)
    mol = ch4('mol', (0, 0, 0), 1.0)
    # dark coal lumps out of focus behind
    for i in range(7):
        r = rock_lump(f'bl{i}', random.uniform(0.6, 1.2), 10 + i, coal_mat('blc', 0.6), 4, 0.35); r.location = (random.uniform(-5, 5), random.uniform(5, 9), random.uniform(-3, 3))
    area('k9', (-3, -4, 3), (0, 0, 0), 300.0, (0.8, 0.88, 1.0), 2.5)
    area('r9', (3.5, 2.5, 1.5), (0, 0, 0), 500.0, (0.35, 0.75, 1.0), 1.5)
    area('r9b', (-3.0, 3.0, -1.0), (0, 0, 0), 200.0, (1.0, 0.6, 0.3), 1.5)
    cam = camera(50, (0.05, 200)); dof(cam, 6.0, 2.8)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (0.6, -6.2, 0.9), (0, 0, 0.1)), (1.7, (0.0, -5.6, 0.6), (0, 0, 0.1))])
        mol.rotation_euler = (0.4, 0.15, 0.6 + t * 0.7)
    UPD = upd


# ---------------------------------------------------------------- S10 gas seeps from the face
def sh_s10():
    global UPD
    E = tunnel_scene(24.0, -6.0, 0.02, face_y=16.0, lamp_w=16.0)
    m = miner('miner', (-0.7, 14.3, 0), 195, lamp_w=6.0)
    gm = gas_mat('gas10', 0.0)
    g1 = vol_obj('gas10a', (0.4, 15.4, 1.7), (1.6, 0.9, 1.3), gm)
    g2 = vol_obj('gas10b', (-0.6, 15.2, 2.3), (1.3, 1.0, 0.8), gm)
    gl = point('gl10', (0.2, 15.0, 1.8), 0.0, (0.35, 0.75, 1.0), 0.4)
    cam = camera(30, (0.05, 200)); dof(cam, 5.0, 3.2)
    tr = W('S10', 25.2)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (1.3, 9.6, 1.25), (-0.2, 15.6, 1.6)), (2.8, (1.0, 11.0, 1.3), (-0.2, 15.6, 1.7))])
        k = 0.35 + 0.65 * ramp(t, tr - 0.8, tr + 0.4)
        vset('gas10', D=1.6 * k, W=t * 0.35, E=0.35 * k); gl.data.energy = 8.0 * k
        g1.location.y = 15.4 - 0.5 * k; g2.location.y = 15.2 - 0.7 * k
        lamp_flicker(E, t, 4, 0.05)
    UPD = upd


# ---------------------------------------------------------------- S11 detector + spark
def sh_s11():
    global UPD
    E = tunnel_scene(24.0, -6.0, 0.02, face_y=16.0, lamp_w=16.0)
    crate = box('crate', (0.5, 0.4, 0.5), (0.95, 11.9, 0.25), wood_mat('crate', (0.5, 0.4, 0.3), 1.0), 0.01)
    d = detector('det', (0.95, 11.85, 0.52), 20, 1.4); readout('ch4')
    area('s11d', (1.6, 11.0, 1.4), (0.95, 11.85, 0.6), 30.0, (1.0, 0.85, 0.7), 0.6)
    gm = gas_mat('gas11', 1.4); g1 = vol_obj('gas11a', (0.2, 15.0, 1.8), (1.8, 1.0, 1.2), gm)
    sp = sparks('spk', (0.1, 15.75, 1.3), 70, 5, st=90.0)
    fl = point('spkL', (0.1, 15.5, 1.3), 0.0, (1.0, 0.6, 0.25), 0.1)
    cam = camera(40, (0.02, 200)); dof(cam, 0.6, 2.0)
    tc = W('S11', 28.93)
    def upd(fr):
        t = tfr(fr)
        fd = 0.55 if t < tc - 0.5 else 0.55 + 3.6 * ramp(t, tc - 0.5, tc - 0.1)
        campath(cam, t, [(0, (1.25, 11.25, 0.75), (0.95, 11.9, 0.62)), (tc - 0.5, (1.2, 11.3, 0.78), (0.95, 11.9, 0.62)),
                         (tc, (1.1, 11.4, 0.95), (0.2, 15.6, 1.3)), (4.1, (1.05, 11.6, 1.0), (0.2, 15.6, 1.3))], focus=False)
        cam.data.dof.focus_distance = fd
        vset('gas11', W=t * 0.35, E=0.3)
        spark_upd(sp, t, tc)
        b = math.exp(-max(0.0, t - tc) * 5.0) if t >= tc else 0.0
        fl.data.energy = 4000.0 * b
        lamp_flicker(E, t, 5, 0.05)
    UPD = upd


# ---------------------------------------------------------------- S12 / S13 fan house
def sh_s12():
    global UPD
    E = portal_env()
    cam = camera(30, (0.1, 800))
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (3.0, -17.0, 1.6), (10.5, -0.8, 3.2)), (3.9, (8.0, -9.5, 2.3), (11.5, -0.8, 3.0))], focus=False)
        fan_spin(E['fh']['fan'], t, 7.0)
    UPD = upd


def sh_s13():
    global UPD
    E = portal_env(fog=0.0)
    gm = vol_mat('air13', (0.85, 0.88, 0.92), 0.25, 1.2, 0.5, 0.35, aniso=0.5, shape='box')
    a = vol_obj('air13o', (11.5, -2.6, 1.7), (1.7, 1.8, 1.7), gm, 'box')
    cam = camera(35, (0.05, 400)); dof(cam, 3.0, 4.0)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (13.6, -4.6, 1.5), (11.5, -1.0, 1.7)), (1.5, (13.2, -4.0, 1.55), (11.5, -1.0, 1.7))])
        fan_spin(E['fh']['fan'], t, 7.0)
        vset('air13', W=t * 0.9); a.location.y = -2.6 - 0.5 * t
    UPD = upd


# ---------------------------------------------------------------- S14 sick colleague
def sh_s14():
    global UPD
    E = tunnel_scene(30.0, -6.0, 0.025, lamp_w=14.0)
    # hunched miner: leaning forward, lowered behind a tub (legs hidden), friend beside
    a = miner('miner', (-0.95, 6.3, -0.38), -25, tilt=(-26, 6), lamp_w=4.0)
    b = miner('overall', (0.35, 6.9, 0), -55, (0.92, 0.92, 0.88), tilt=(-8, 0), lamp_w=4.0)
    cart = import_gltf(f'{A}/sf/cart/scene.gltf', (0.05, 5.0, 0.42 + 0.22), (0, 0, 90), 0.62, 'cart14')
    for o in kids(cart):
        if 'Rail' in o.name or any('Rails' in (s.material.name if s.material else '') for s in o.material_slots): o.hide_render = True
    gm = gas_mat('gas14', 0.9); g = vol_obj('gas14o', (-0.3, 7.2, 1.3), (1.9, 2.2, 1.1), gm)
    cam = camera(34, (0.05, 200)); dof(cam, 3.2, 2.8)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (1.45, 2.6, 1.15), (-0.2, 6.6, 0.9)), (5.2, (0.6, 2.4, 1.2), (-0.2, 6.6, 0.95))])
        vset('gas14', W=t * 0.3, E=0.25)
        a.rotation_euler.x = math.radians(-28 - 3 * max(0.0, math.sin(t * 5.0)) ** 4)   # cough jerk
        lamp_flicker(E, t, 6, 0.05)
    UPD = upd


# ---------------------------------------------------------------- S15 union warning letter
def letter(name, loc, rotz=0.0):
    m, nt = mat_new(name + 'm'); ti = nt.new('ShaderNodeTexImage'); ti.image = img(f'{A}/gen/letter.jpg')
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.75); nt.ln(ti, p, 0, 'Base Color'); o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    m['smart_done'] = 1
    pl = plane(name, 0.21, 0.297, (0, 0, 0), (0, 0, 0), m)
    pl.location = Vector(loc); pl.rotation_euler = (0, 0, math.radians(rotz))
    return pl


def sh_s15():
    global UPD
    E = table_scene()
    for o in list(bpy.data.objects):
        if o.name.startswith('pap'): o.hide_render = True
    L_ = letter('letter', (0.0, -0.35, 0.8125), 180)
    mgr = char('navy', (0.15, 0.95, 0), 5)
    wk = char('overall', (-0.5, -1.05, 0), 165)
    cam = camera(38, (0.02, 100)); dof(cam, 0.8, 2.4)
    t11, tw = W('S15', 41.13), W('S15', 42.55)
    def upd(fr):
        t = tfr(fr)
        k = ease((t - 0.1) / 1.6)
        L_.location = (0.0, -0.35 + 0.42 * k, 0.8125); L_.rotation_euler = (0, 0, math.radians(180 - 8 + 8 * k))
        campath(cam, t, [(0, (0.28, -0.75, 1.32), (0.0, -0.1, 0.82)), (1.8, (0.18, -0.45, 1.22), (0.0, 0.07, 0.81)), (2.6, (0.12, -0.32, 1.12), (0.02, 0.1, 0.81))])
    UPD = upd


# ---------------------------------------------------------------- S16 blasts per shift 4-5 -> 15-16
def sh_s16():
    global UPD
    E = table_scene()
    for o in list(bpy.data.objects):
        if o.name.startswith('pap'): o.hide_render = True
    src = dynamite('dyn0', (0, 0, -50))
    S_ = []
    for i in range(16):
        r, c = divmod(i, 4)
        d = dup(src, f'dy{i}', (-0.33 + 0.22 * c, -0.25 + 0.17 * r, 0.83), (0, 0, 90 + random.uniform(-4, 4)), 1.0)
        d.scale = (0.001,) * 3; S_.append(d)
    hide_all(src)
    cam = camera(32, (0.02, 100)); dof(cam, 1.2, 3.5)
    t5, t16 = W('S16', 44.69), W('S16', 46.11)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (0.0, -1.05, 1.62), (0.0, 0.0, 0.82)), (4.1, (0.12, -0.92, 1.5), (0.0, 0.0, 0.82))], focus=False)
        cam.data.dof.focus_distance = 1.15
        for i, d in enumerate(S_):
            ta = t5 + 0.1 * i if i < 5 else t16 + 0.07 * (i - 5)
            grow(d, t, ta, 0.15)
    UPD = upd


# ---------------------------------------------------------------- S17 argument at the rails
def sh_s17():
    global UPD
    E = portal_env()
    wa, ma = (0.55, -6.3, 0), (-0.45, -7.15, 0)
    wk = miner('overall', wa, face_to(wa, ma), (0.92, 0.92, 0.88), 3.0)
    mg = char('navy', ma, face_to(ma, wa) + 12)
    cam = camera(45, (0.1, 600)); dof(cam, 6.0, 2.8)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (3.2, -9.6, 1.45), (0.05, -6.7, 1.45)), (4.05, (2.4, -10.2, 1.5), (0.05, -6.7, 1.5))])
        fan_spin(E['fh']['fan'], t)
    UPD = upd


# ---------------------------------------------------------------- S18 shift sent in
def sh_s18():
    global UPD
    E = portal_env()
    P = [((-0.75, -2.4, 0), 'miner'), ((0.85, -3.0, 0), 'vest'), ((-0.8, -4.3, 0), 'overall'), ((0.8, -5.1, 0), 'vest2'), ((-0.7, -6.4, 0), 'point')]
    for i, (p, k) in enumerate(P):
        miner(k, p, 180 + random.uniform(-6, 6), (0.95, 0.75, 0.1) if i % 2 == 0 else (0.92, 0.92, 0.88), 6.0, name=f'mn{i}')
    cam = camera(30, (0.1, 600))
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (0.3, -13.0, 1.75), (0.0, 8.0, 0.4)), (1.85, (0.2, -9.6, 1.7), (0.0, 8.0, 0.3))], focus=False)
        fan_spin(E['fh']['fan'], t)
    UPD = upd


# ---------------------------------------------------------------- S19 charges in the gassy face -> blast
def sh_s19():
    global UPD
    E = tunnel_scene(24.0, -6.0, 0.02, face_y=16.0, lamp_w=14.0)
    rm = principled_mat('chg', (0.6, 0.08, 0.05), 0.5)
    wm = principled_mat('wire', (0.85, 0.7, 0.1), 0.4)
    for i, h in enumerate(E['holes']):
        p = recenter(h).location
        cyl(f'chg{i}', 0.018, 0.12, (p.x, p.y - 0.04, p.z), rm, 10, rot=(90, 0, 0))
        curve_obj(f'wr{i}', [(p.x, p.y - 0.1, p.z), (p.x * 0.6, p.y - 0.6, p.z * 0.5), (0.3, p.y - 1.5, 0.05)], 0.004, wm, sides=4)
    gm = gas_mat('gas19', 1.4); g = vol_obj('gas19o', (0.2, 15.0, 1.9), (1.9, 1.2, 1.2), gm)
    fm = flame_mat('fire19', 0.0, 2.2, 0.0); f = vol_obj('fire19o', (0, 15.0, 1.5), (0.5, 0.5, 0.5), fm)
    fl = nv_point('bL', (0.0, 14.8, 1.5), 0.0, (1.0, 0.75, 0.45), 0.5)
    cam = camera(30, (0.05, 200)); dof(cam, 6.0, 4.0)
    tb = W('S19', 55.71)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (0.9, 8.6, 1.35), (0.0, 16.0, 1.5)), (3.0, (0.7, 9.8, 1.35), (0.0, 16.0, 1.5))])
        u = t - tb
        vset('gas19', W=t * 0.3, E=0.3 if u < 0 else 0.0, D=1.4 if u < 0 else 0.0)
        if u >= 0:
            fl.data.energy = 9000.0 * math.exp(-u * 5.0) + 1200.0
            s_ = 0.5 + 9.0 * ease(u / 0.45); f.scale = (min(2.1, s_), s_ * 0.9, min(1.45, s_ * 0.6)); f.location.y = 15.4 - 0.4 * s_
            vset('fire19', D=6.0, E=30.0, W=t * 1.6)
        else:
            fl.data.energy = 0.0; f.scale = (0.001,) * 3
        lamp_flicker(E, t, 7, 0.9 if u > 0 else 0.04)
    UPD = upd


# ---------------------------------------------------------------- S20/S21 fireball + coal dust down the gallery
def fire_run(sid, y_a, y_b, ta, tb, dust_t, big=False):
    global UPD
    E = tunnel_scene(70.0, -10.0, 0.02, lamp_w=16.0)
    fm = flame_mat('fireR', 6.0, 2.2, 12.0)
    OFF = [(-0.9, 0.0, 1.0, 1.1), (0.9, 0.6, 1.1, 1.0), (0.0, 1.6, 1.9, 1.2), (-0.6, 3.2, 1.4, 1.3), (0.7, 4.4, 0.8, 1.1), (0.0, 6.0, 1.6, 1.4)]
    F = [vol_obj(f'fireR{i}', (0, 0, 1.5), (1.2, 1.6, 1.0), fm) for i in range(len(OFF))]
    dm = dust_mat('dustR', 0.0)
    D = [vol_obj(f'dustR{i}', (0, 0, 1.0), (2.2, 4.0, 1.2), dm) for i in range(2)]
    fl = nv_point('fL', (0, 0, 1.5), 0.0, (1.0, 0.45, 0.15), 1.0)
    cam = camera(26, (0.05, 300))
    def upd(fr):
        t = tfr(fr)
        u = ramp(t, ta, tb); yf = y_a + (y_b - y_a) * u
        for i, f in enumerate(F):
            ox, oy, oz, r = OFF[i]
            sc = (2.0 if big else 1.3 + 0.4 * u) * r
            f.location = (ox * (1.2 if big else 1.0), yf + oy * 1.6, oz + 0.08 * math.sin(t * 6 + i))
            f.scale = (1.25 * sc, 1.9 * sc, 0.95 * sc)
        vset('fireR', W=t * 1.8, D=5.0, E=float(os.environ.get('FE', '40')) * (1.2 if big else 1.0))
        fl.location = (0, yf - 2.0, 1.6); fl.data.energy = (3000.0 if big else 1500.0) * (0.85 + 0.15 * math.sin(t * 31))
        kd = ramp(t, dust_t, dust_t + 0.8)
        for i, d in enumerate(D): d.location = (0, yf + 9.0 + 5.0 * i, 0.9 + 0.5 * kd)
        vset('dustR', D=3.5 * kd, W=t * 0.6)
        campath(cam, t, [(0, (0.3, -8.0, 1.5), (0, 30, 1.4)), (NF / 25.0, (0.3, -8.6 if big else -8.4, 1.5), (0, 30, 1.4))], focus=False)
        for d_ in E['lamps']:
            lit = d_['y'] < yf - 1.0
            d_['l'].data.energy = d_['w'] if lit else 0.0
    UPD = upd
    return E


def sh_s20():
    fire_run('S20', 24.0, 0.0, 0.0, 3.2, W('S20', 58.69))


def sh_s21():
    fire_run('S21', 14.0, -2.0, 0.0, 1.6, 0.0, True)


# ---------------------------------------------------------------- cutaway long gallery (S22 wave, S28 progress)
def cut_scene(L=140.0):
    E = tunnel_env(L, -6.0, cut_x=0.6, lamps=True, lamp_every=10.0, lamp_w=14.0, duct=False)
    section_rock(0.6, -6.0, L - 6.0, 22.0, -22.0)
    world_color((0.004, 0.005, 0.01), 1.0)
    area('ckey', (14, 10, 12), (0, 30, 1), 30000.0, (0.7, 0.8, 1.0), 16.0)
    area('ckey2', (10, 60, 10), (0, 60, 0), 20000.0, (1.0, 0.75, 0.5), 16.0)
    return E


def mine_path(E, depth=34.0):
    P = [Vector((E['segs'][0][0][0], -0.12, E['segs'][0][0][1]))]
    for (xa, za), (xb, zb) in E['segs']: P.append(Vector((xb, -0.12, zb)))
    P.append(Vector((P[-1].x + (8.0 if P[-1].x < 0 else -8.0), -0.12, -depth - 0.4)))
    L = [0.0]
    for k in range(1, len(P)): L.append(L[-1] + (P[k] - P[k - 1]).length)
    def at(u):
        d = max(0.0, min(1.0, u)) * L[-1]
        for k in range(1, len(P)):
            if d <= L[k] or k == len(P) - 1:
                f = (d - L[k - 1]) / max(1e-6, L[k] - L[k - 1]); return P[k - 1].lerp(P[k], min(1.0, f))
    return at


def path_pieces(name, at, n, rad, mat):
    out = []
    for k in range(n):
        a, b = at(k / n), at((k + 1) / n)
        o = curve_obj(f'{name}{k}', [tuple(a), tuple(b)], rad, mat, sides=8); out.append((o, (k + 0.5) / n))
    return out


def earth_quiet(E):
    E['gauge'].scale = (1, 1, 0.001)
    bpy.data.objects['esurf2'].hide_render = True


def sh_s22():
    global UPD
    E = earth_section(); earth_quiet(E); at = mine_path(E)
    gm = glow_mat('NOEM_wave', (1.0, 0.45, 0.12), 30.0)
    tm_ = glow_mat('NOEM_wtrail', (1.0, 0.3, 0.06), 9.0)
    tr = path_pieces('wtr', at, 70, 0.24, tm_)
    hd = sph('wavehead', 0.55, (0, 0, 0), gm, 2)
    wl = nv_point('waveL', (0, -1.5, 0), 2500.0, (1.0, 0.5, 0.18), 0.6)
    pf = nv_point('puffL', (-10.6, -1.5, 0.6), 0.0, (1.0, 0.55, 0.2), 1.5)
    cam = camera(30, (0.1, 2000))
    t3 = W('S22', 62.17)
    def upd(fr):
        t = tfr(fr)
        u = 1.0 - ease(ramp(t, 0.15, 2.0))
        p = at(u); hd.location = p; wl.location = (p.x, -1.6, p.z)
        hd.scale = (1, 1, 1) if t < 2.05 else (0.001,) * 3
        for o, uu in tr: o.scale = (1, 1, 1) if (uu >= u and uu <= u + 0.35) else (0.001,) * 3
        wl.data.energy = 2500.0 if t < 2.05 else 0.0
        pf.data.energy = 6000.0 * math.exp(-max(0.0, t - 2.0) * 2.5) if t >= 1.95 else 0.0
        zt = at(1.0 - ease(ramp(t - 0.25, 0.15, 2.0))).z * 0.8 - 3.0
        look(cam, Vector((7.0 - 2.0 * t, -40.0, zt + 4.0)), Vector((0.0, 0.0, zt)))
    UPD = upd


def sh_s28():
    global UPD
    E = earth_section(); earth_quiet(E); at = mine_path(E)
    gm = glow_mat('NOEM_prog', (0.25, 1.0, 0.5), 10.0)
    tr = path_pieces('prg', at, 80, 0.23, gm)
    bm_ = glow_mat('NOEM_stopm', (1.0, 0.85, 0.5), 6.0)
    st_ = []
    for k in range(12):
        u = (k + 1) / 13.0; q = at(u)
        b = box(f'stp{k}', (0.12, 0.08, 0.75), (0, 0, 0), bm_); b.location = (q.x, -0.2, q.z + 0.1); b.scale = (1, 1, 0.001); st_.append((b, u))
    tip = sph('progtip', 0.5, (0, 0, 0), gm, 2)
    cam = camera(30, (0.1, 2000))
    def upd(fr):
        t = tfr(fr)
        u = ease(ramp(t, 0.0, 1.95)) * 0.97
        for o, uu in tr: o.scale = (1, 1, 1) if uu <= u else (0.001,) * 3
        for b, uu in st_: b.scale = (1, 1, 1.0 if uu <= u else 0.001)
        tip.location = at(u)
        zt = at(ease(ramp(t - 0.25, 0.0, 1.95)) * 0.97).z * 0.8 - 3.0
        look(cam, Vector((-7.0 + 2.0 * t, -40.0, zt + 4.0)), Vector((0.0, 0.0, zt)))
    UPD = upd


# ---------------------------------------------------------------- S23 fan house roof blows off
def sh_s23():
    global UPD
    E = portal_env()
    fh = E['fh']; slabs = fh['slabs']
    rnd = random.Random(23)
    for s_ in slabs: recenter(s_['o']); s_['p0'] = s_['o'].location.copy()
    for s_ in slabs: s_['v'] = Vector((rnd.uniform(-2, 2), rnd.uniform(-1.5, 2.5), rnd.uniform(7, 12))); s_['w'] = Vector((rnd.uniform(-4, 4), rnd.uniform(-4, 4), rnd.uniform(-2, 2)))
    dm = dust_mat('dust23', 0.0); d = vol_obj('dust23o', (11.5, 2.2, 6.0), (3.5, 3.0, 2.0), dm)
    sm = smoke_mat('smk23', 0.0, (0.12, 0.11, 0.1)); s = vol_obj('smk23o', (0, 1.0, 3.0), (2.4, 2.0, 2.4), sm)
    fl = point('fhL', (11.5, 2.2, 4.5), 0.0, (1.0, 0.5, 0.2), 1.0)
    cam = camera(30, (0.1, 800))
    tc = W('S23', 64.27) - 0.15
    def upd(fr):
        t = tfr(fr); u = t - tc
        campath(cam, t, [(0, (2.0, -16.0, 2.0), (10.5, 1.0, 4.5)), (1.6, (2.6, -17.0, 2.1), (10.5, 1.0, 5.0))], focus=False)
        fan_spin(fh['fan'], t, 6.0, tc, 2.0)
        for s_ in slabs:
            if u > 0:
                s_['o'].location = s_['p0'] + s_['v'] * u + Vector((0, 0, -4.9 * u * u)); s_['o'].rotation_euler = tuple(s_['w'] * u)
            else:
                s_['o'].location = s_['p0']; s_['o'].rotation_euler = (0, 0, 0)
        k = ramp(t, tc, tc + 0.7)
        vset('dust23', D=4.0 * k, W=t * 0.8); d.scale = (3.5 + 2.5 * k, 3.0 + 2.0 * k, 2.0 + 3.0 * k); d.location.z = 6.0 + 2.5 * k
        vset('smk23', D=2.0 * k, W=t * 0.5)
        fl.data.energy = 60000.0 * math.exp(-max(0, u) * 4.0) if u > 0 else 0.0
    UPD = upd


# ---------------------------------------------------------------- S24 fan stops, smoke from the mouth
def sh_s24():
    global UPD
    E = portal_env()
    for s_ in E['fh']['slabs']: s_['o'].hide_render = True
    sm = smoke_mat('smk24', 1.6, (0.4, 0.38, 0.36))
    s1 = vol_obj('smk24a', (0, -1.0, 3.2), (2.6, 2.6, 2.8), sm); s2 = vol_obj('smk24b', (0.8, -0.5, 7.5), (3.5, 3.5, 3.5), sm)
    s3 = vol_obj('smk24c', (11.5, 2.2, 7.0), (3.0, 3.0, 3.0), sm)
    cam = camera(28, (0.1, 800))
    tbd = W('S24', 65.64)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (7.0, -25.0, 2.4), (4.0, 2.0, 4.0)), (2.5, (6.0, -21.5, 2.6), (4.0, 2.0, 4.2))], focus=False)
        fan_spin(E['fh']['fan'], t, 3.0, tbd, 2.5)
        vset('smk24', W=t * 0.35)
        for o, z0 in ((s1, 3.2), (s2, 7.5), (s3, 7.0)): o.location.z = z0 + 0.5 * t
    UPD = upd


# ---------------------------------------------------------------- S25 smoke-filled gallery, CO readout
def sh_s25():
    global UPD
    E = tunnel_scene(30.0, -6.0, 0.0, lamp_w=8.0)
    for d_ in E['lamps'][3:]: d_['l'].data.energy = 0.0
    area('s25f', (-0.8, 0.0, 2.2), (0.9, 1.4, 0.5), 25.0, (1.0, 0.8, 0.6), 0.8)
    sm = smoke_mat('smk25', 0.9, (0.45, 0.45, 0.45)); s = vol_obj('smk25o', (0, 9, 1.6), (2.3, 15.0, 1.6), sm, 'box')
    crate = box('crate', (0.5, 0.4, 0.5), (0.9, 1.4, 0.25), wood_mat('crate', (0.5, 0.4, 0.3), 1.0), 0.01)
    d = detector('det', (0.9, 1.35, 0.52), 20, 1.4); readout('co')
    area('s25d', (1.5, 0.6, 1.4), (0.9, 1.35, 0.6), 18.0, (1.0, 0.85, 0.7), 0.6)
    for m in bpy.data.materials:
        if 'eadout' in m.name or 'creen' in m.name:
            for n in m.node_tree.nodes:
                if n.type == 'BSDF_PRINCIPLED':
                    n.inputs['Emission Color'].default_value = (1.0, 0.08, 0.04, 1)
    rl = point('rdL', (0.9, 1.2, 0.62), 0.0, (1.0, 0.1, 0.05), 0.05)
    hh = hat('lost25', (-0.6, 6.0, 0.2), (4, 82, -20), (0.95, 0.75, 0.1), True, 5.0)
    cam = camera(36, (0.02, 200)); dof(cam, 0.8, 2.0)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (1.3, 0.72, 0.78), (0.9, 1.35, 0.62)), (2.4, (1.25, 0.8, 0.8), (0.9, 1.35, 0.62)), (3.6, (1.2, 0.6, 0.95), (0.2, 5.0, 0.6)), (4.9, (1.15, 0.7, 0.95), (0.2, 5.0, 0.6))], focus=False)
        cam.data.dof.focus_distance = 0.72 if t < 2.4 else 0.72 + 4.0 * ramp(t, 2.4, 3.6)
        vset('smk25', W=t * 0.25)
        rl.data.energy = 2.0 * (0.5 + 0.5 * (math.sin(t * 9.0) > 0))
    UPD = upd


# ---------------------------------------------------------------- S26 rescue team at the smoking mouth
def sh_s26():
    global UPD
    E = portal_env()
    sm = smoke_mat('smk26', 1.6, (0.4, 0.38, 0.36))
    s1 = vol_obj('smk26a', (0, -0.8, 3.0), (2.6, 2.4, 2.8), sm); s2 = vol_obj('smk26b', (0.6, -0.3, 7.0), (3.5, 3.5, 3.5), sm)
    T = [ff('ff1', (-1.0, -4.6, 0), 175), ff('ff2', (0.4, -5.2, 0), 190), ff('ff3', (1.6, -6.1, 0), 200), ff('ff4', (-1.9, -6.6, 0), 165)]
    mg = char('navy', (3.6, -8.3, 0), 140)
    cam = camera(32, (0.1, 600)); dof(cam, 6.0, 3.2)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (-3.6, -12.8, 1.3), (0.2, -4.5, 1.6)), (2.4, (-2.6, -13.4, 1.35), (0.2, -4.5, 1.7))])
        vset('smk26', W=t * 0.35); s1.location.z = 3.0 + 0.4 * t
        fan_spin(E['fh']['fan'], t, 0.0)
    UPD = upd


# ---------------------------------------------------------------- S26B O2 + CH4 = fire
def o2_cyl(name, loc):
    root = link(bpy.data.objects.new(name, None)); root.location = Vector(loc)
    bm_ = principled_mat('o2body', (0.02, 0.02, 0.02), 0.35, 0.3)
    wm = principled_mat('o2shoulder', (0.9, 0.9, 0.88), 0.35)
    prof = [(0.0, 0.0), (0.12, 0.0), (0.13, 0.02), (0.13, 0.95), (0.12, 1.02), (0.08, 1.08), (0.03, 1.12), (0.0, 1.12)]
    b = lathe(name + '_b', prof, 48, bm_); b.parent = root
    sh_ = lathe(name + '_s', [(0.131, 0.93), (0.12, 1.02), (0.08, 1.08), (0.03, 1.121), (0.0, 1.122)], 48, wm, cap_bot=False); sh_.parent = root
    v = cyl(name + '_v', 0.025, 0.12, (0, 0, 1.17), principled_mat('brass', (0.8, 0.6, 0.25), 0.3, 1.0), 16); v.parent = root
    t = txt3(name + '_t', 'O₂', 0.12, (0, -0.135, 0.6), (90, 0, 0), principled_mat('o2txt', (0.95, 0.95, 0.92), 0.4), 'barlow.ttf'); t.parent = root
    return root


def sh_s26b():
    global UPD
    world_color((0.004, 0.005, 0.01), 1.0)
    fl_ = plane('flr', 20, 20, (0, 0, 0), mat=tm('studfl', 'dirty_concrete', 0.5, tint=(0.4, 0.4, 0.4), val=0.5))
    oc = o2_cyl('o2', (-0.7, 0, 0))
    mol = ch4('mol', (0.8, 0, 0.62), 0.16)
    fm = flame_mat('fire26', 0.0, 5.0, 0.0); f = vol_obj('fire26o', (0.0, 0, 0.7), (0.001, 0.001, 0.001), fm)
    fL = nv_point('f26L', (0, -0.2, 0.8), 0.0, (1.0, 0.5, 0.18), 0.2)
    area('k26', (-1.5, -2.5, 2.2), (0, 0, 0.6), 120.0, (0.8, 0.88, 1.0), 1.5)
    area('r26', (1.8, 1.8, 1.6), (0, 0, 0.6), 160.0, (0.35, 0.75, 1.0), 1.2)
    cam = camera(40, (0.02, 100)); dof(cam, 3.0, 3.5)
    ta = W('S26B', 76.52)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (0.0, -3.4, 0.95), (0, 0, 0.6)), (2.4, (0.0, -3.0, 0.9), (0, 0, 0.62))])
        u = ramp(t, 0.0, ta)
        oc.location.x = -0.7 + 0.32 * u; mol.location.x = 0.8 - 0.42 * u; mol.rotation_euler = (0.3, 0.2, t * 0.9)
        k = ramp(t, ta - 0.05, ta + 0.35)
        f.scale = (max(0.001, 0.2 * k), max(0.001, 0.2 * k), max(0.001, 0.42 * k)); f.location = (0.05, -0.05, 0.75 + 0.2 * k)
        vset('fire26', D=4.0 * k, E=float(os.environ.get('FE2', '80')) * k, W=t * 3.0); fL.data.energy = 900.0 * k * (0.85 + 0.15 * math.sin(t * 29))
    UPD = upd


# ---------------------------------------------------------------- S27 rescue team builds a stopping
def sh_s27():
    global UPD
    E = tunnel_scene(30.0, -6.0, 0.035, lamp_w=8.0)
    for d_ in E['lamps'][1:]: d_['l'].data.energy = 0.0
    T = [ff('ff1', (-0.8, 6.2, 0), 165), ff('ff2', (0.85, 5.6, 0), 195), ff('ff3', (0.2, 3.6, 0), 180)]
    for i, f in enumerate(T):
        for k, (dx, dz) in enumerate(((0.0, 0.0),)):
            pass
    wm = wood_mat('stopf', (0.5, 0.4, 0.28), 1.0); bm_ = tm('plyb', 'plywood', 0.6, tint=(0.75, 0.65, 0.5), val=0.8)
    yS = 8.0
    for sx in (-1, 1): box(f'post{sx}', (0.12, 0.12, 2.9), (sx * 1.9, yS, 1.45), wm)
    boards = []
    nb = 10
    for i in range(nb):
        z = 0.15 + i * 0.29; w = 2 * (gal_h(0) and 1) * 1.9
        hw = 1.95 if z < 2.0 else max(0.5, math.sqrt(max(0.0, 1.0 - ((z - 1.2) / 1.9) ** 2)) * 2.1)
        b = box(f'brd{i}', (2 * hw, 0.04, 0.27), (0, yS + 0.08, z), bm_, 0.005); boards.append((b, z, hw))
    lamps_ = [spot(f'ffL{i}', (f.location.x, f.location.y - 0.3, 1.75), (0, yS, 1.2), 1500.0, (1.0, 0.95, 0.88), 35, 0.6, 0.03) for i, f in enumerate(T)]
    area('s27b', (0.0, -1.0, 2.5), (0, yS, 1.2), 150.0, (0.8, 0.85, 1.0), 1.5)
    cam = camera(30, (0.05, 200)); dof(cam, 4.0, 3.5)
    td = W('S27', 80.7)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (-0.9, 0.6, 1.6), (0.1, 8.0, 1.2)), (4.3, (-0.5, 1.4, 1.55), (0.1, 8.0, 1.2))])
        for i, (b, z, hw) in enumerate(boards):
            ta = 0.3 + (td - 0.4) * i / (nb - 1)
            k = ease((t - ta) / 0.35)
            b.location.x = -3.5 * (1 - k) * (1 if i % 2 else -1); b.hide_render = k <= 0.0
    UPD = upd


# ---------------------------------------------------------------- S29 memorial: helmets with lamps on
def sh_s29():
    global UPD
    E = tunnel_scene(20.0, -6.0, 0.03, lamp_w=6.0)
    for d_ in E['lamps']: d_['l'].data.energy = 0.0
    set_em('NOEM_mlamp', 0.0)
    wb = wood_mat('memb', (0.42, 0.32, 0.22), 1.0)
    box('memb', (0.22, 9.0, 0.22), (-1.55, 4.5, 0.55), wb)
    for k in (0.5, 4.5, 8.5): box(f'memleg{k}', (0.16, 0.16, 0.45), (-1.55, k, 0.22), wb)
    H = []
    for i in range(12):
        col = (0.95, 0.75, 0.1) if i % 3 else (0.92, 0.92, 0.88)
        H.append(hat(f'mh{i}', (-1.55, 0.6 + i * 0.72, 0.66 + 0.085), (0, 0, 90 + random.uniform(-12, 12)), col, True, 2.5))
    for i in range(5):
        x_, y_ = -1.2 + random.uniform(-0.05, 0.05), 0.9 + i * 1.6
        cyl(f'cnd{i}', 0.025, 0.12, (x_, y_, 0.06), principled_mat('wax', (0.9, 0.86, 0.78), 0.5), 16)
        flame_obj(f'dy{i}', (x_, y_, 0.135), 0.012, 40.0)
        point(f'cndL{i}', (x_, y_, 0.2), 12.0, (1.0, 0.6, 0.25), 0.02)
    cam = camera(32, (0.02, 200)); dof(cam, 2.0, 2.0)
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (-0.55, -0.6, 0.95), (-1.55, 2.4, 0.72)), (3.6, (-0.35, 0.3, 0.92), (-1.55, 3.4, 0.72))])
        for i in range(5):
            try: flicker(bpy.data.objects[f'dy{i}'], fr, i)
            except Exception: pass
    UPD = upd


# ---------------------------------------------------------------- S30 1958 (sepia in edit), S31 CTA push
def sh_s30():
    global UPD
    E = portal_env(night=False, fog=0.006)
    sky_world(14.0, 230.0, 0.6, 1.0, 1.6, 3.0, 200, (0.9, 0.85, 0.75))
    sun(14, 230, 2.0, (1.0, 0.85, 0.65), 2.0)
    for i in range(2): bpy.data.objects[f'fl{i}'].data.energy = 0.0
    m = [char('overall', (-1.6, -5.2, 0), 15, name='hm0'), char('vest2', (2.2, -7.5, 0), -25, name='hm1')]
    cam = camera(32, (0.1, 800))
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (-6.0, -30.0, 2.0), (0.0, 4.0, 6.0)), (7.0, (-2.5, -22.0, 2.4), (0.0, 4.0, 6.5))], focus=False)
        fan_spin(E['fh']['fan'], t, 4.0)
    UPD = upd


def sh_s31():
    global UPD
    E = portal_env()
    cam = camera(30, (0.1, 800))
    def upd(fr):
        t = tfr(fr)
        campath(cam, t, [(0, (1.0, -16.0, 2.6), (0.0, 10.0, 1.2)), (3.4, (0.3, -4.0, 1.9), (0.0, 12.0, 0.6))], focus=False)
        fan_spin(E['fh']['fan'], t)
    UPD = upd


# ---------------------------------------------------------------- tests
def sh_t0():
    global UPD
    E = tunnel_env(30.0, -6.0)
    a = char('miner', (-1.2, 2.0, 0), 0); b = char('vest', (0.0, 2.0, 0), 0); c = char('point', (1.2, 2.0, 0), 0)
    helmet(a, (0.95, 0.75, 0.1))
    f = ff('ff1', (2.4, 2.0, 0), 0)
    cam = camera(32, (0.05, 300))
    area('tkey', (0, -3, 2.5), (0, 2, 1), 400.0, (1, 0.95, 0.9), 2.0)
    def upd(fr):
        look(cam, (0.3, -4.5, 1.5), (0.3, 2.0, 1.0))
    UPD = upd


def sh_t1():
    global UPD
    E = portal_env()
    m = char('miner', (1.5, -4.0, 0), 20); helmet(m, (0.95, 0.75, 0.1))
    cam = camera(30, (0.1, 600))
    def upd(fr):
        look(cam, (7.0, -26.0, 2.2), (3.0, 2.0, 5.0))
        fan_spin(E['fh']['fan'], tfr(fr))
    UPD = upd


def sh_t2():
    global UPD
    E = tunnel_env(50.0, -6.0)
    a = char('miner', (-0.9, 6.0, 0), 160); helmet(a, (0.95, 0.75, 0.1))
    b = char('overall', (1.0, 9.0, 0), 200); helmet(b, (0.92, 0.92, 0.88))
    fog_box('tfog', (0, 19, 1.6), (GW, 50, 3.2), 0.02, (0.8, 0.8, 0.8), 0.6)
    cam = camera(26, (0.05, 300)); dof(cam, 6.0, 2.8)
    def upd(fr):
        look(cam, (0.4, -2.5, 1.55), (0.0, 8.0, 1.3)); cam.data.dof.focus_distance = 8.5
    UPD = upd


def sh_t3():
    global UPD
    E = tunnel_scene(30.0, -6.0, 0.02, lamp_w=16.0)
    fm = flame_mat('fireT', 4.0, float(os.environ.get('FN', '3')), 8.0)
    f = vol_obj('fireTo', (0, 8.0, 1.5), (2.0, 2.6, 1.4), fm)
    fl = point('fTL', (0, 6.0, 1.5), float(os.environ.get('FL', '3000')), (1.0, 0.45, 0.15), 1.0)
    cam = camera(26, (0.05, 300))
    def upd(fr):
        look(cam, (0.3, -3.0, 1.5), (0, 8, 1.4))
        vset('fireT', D=float(os.environ.get('FD', '6')), E=float(os.environ.get('FE', '1')), W=0.3)
    UPD = upd

# ======================================================================= build + render
BUILD = {k: globals()['sh_' + k.lower()] for k in SHOTS if ('sh_' + k.lower()) in globals()}
BUILD[SID]()
smart_pass()
for _o in bpy.data.objects:
    if _o.type == 'LIGHT':
        try: _o.visible_camera = False
        except Exception: pass
S.frame_start, S.frame_end = 1, NF
EXT = 'jpg'
if SID in TRANSP:
    S.render.film_transparent = True
    S.render.image_settings.file_format = 'WEBP'; S.render.image_settings.color_mode = 'RGBA'; S.render.image_settings.quality = 94
    EXT = 'webp'
for m in bpy.data.materials:
    try:
        if m.name.startswith(NOEMIS): m.cycles.emission_sampling = 'NONE'
    except Exception: pass


def render_frame(f):
    S.frame_set(f); UPD(f)
    S.render.filepath = f'{OUT}/{SID}_{f:04d}.{EXT}'
    bpy.ops.render.render(write_still=True)


if os.environ.get("DBG"): exec(open(os.environ["DBG"]).read())
if MODE == "still":
    for fr in ([FRAME] if FRAME else [1, NF // 2, NF]):
        render_frame(fr)
    json.dump(TRACK, open(f'{OUT}/track_{SID}_still.json', 'w'))
elif MODE == 'anim':
    f0 = int(os.environ.get('FR0', 1)); f1 = int(os.environ.get('FR1', NF))
    for fr in range(f0, f1 + 1):
        render_frame(fr)
    json.dump(TRACK, open(f'{OUT}/track_{SID}_{f0}.json', 'w'))
elif MODE == 'track':
    for fr in range(1, NF + 1):
        S.frame_set(fr); UPD(fr); bpy.context.view_layer.update(); UPD(fr)
    json.dump(TRACK, open(f'{OUT}/track_{SID}.json', 'w'))
print('PLDONE')
