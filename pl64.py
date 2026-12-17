import bpy, sys, os, math, json, random
import numpy as np
from mathutils import Vector, Euler, Matrix, Quaternion

argv = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = argv[0], argv[1], float(argv[2]), int(argv[3])
FRAME = int(argv[4]) if len(argv) > 4 else None
A = os.environ.get('ASSETS', '/home/user/reel64/assets')
OUT = os.environ.get('OUT', f'/home/user/reel64/build/st')
LOW = bool(os.environ.get('LOWMEM'))
SHOTS = {'S01': (0, 114), 'S02': (114, 238), 'S03': (238, 288), 'S03J': (288, 326), 'S03B': (326, 382), 'S04': (382, 495),
         'S05': (495, 532), 'S05B': (532, 596), 'S06': (596, 717), 'S06B': (717, 780), 'S07E': (780, 823), 'S07': (823, 898),
         'S08': (898, 1072), 'S09': (1072, 1110), 'S10A': (1110, 1146), 'S10B': (1146, 1192), 'S10C': (1192, 1258), 'S11': (1258, 1430),
         'S12': (1430, 1624), 'S13': (1624, 1690), 'S14': (1690, 1749), 'S15': (1749, 1896), 'S16': (1896, 1958), 'T0': (0, 10)}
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
S.cycles.volume_step_rate = 4.0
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



# ======================================================================= globe (from reel57)
def soft_world(col=(0.62, 0.72, 0.88), strength=0.5):
    w = bpy.data.worlds.new('W'); S.world = w; w.use_nodes = True
    bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (*col, 1); bg.inputs[1].default_value = strength
    return w


# ======================================================================= globe
def dirll(lat, lon, r=1.0):
    la, lo = math.radians(lat), math.radians(lon)
    return Vector((math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la))) * r


def sphere(name, r, seg=256, ring=128):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=ring, radius=r)
    ob = bpy.context.object; ob.name = name
    me = ob.data
    vi = np.zeros(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', vi)
    co = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3) / r
    lon = np.arctan2(co[:, 1], co[:, 0]); lat = np.arcsin(np.clip(co[:, 2], -1, 1))
    u = (lon + np.pi) / (2 * np.pi); v = (lat + np.pi / 2) / np.pi
    uv = np.stack([u[vi], v[vi]], -1)
    ls = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('loop_start', ls)
    lt = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', lt)
    for s_, n_ in zip(ls, lt):
        us = uv[s_:s_ + n_, 0]
        if us.max() - us.min() > 0.5: uv[s_:s_ + n_, 0] = np.where(us < 0.5, us + 1, us)
    me.uv_layers[0].data.foreach_set('uv', uv.ravel())
    for p in me.polygons: p.use_smooth = True
    return ob


def patch(name, r, lat0, lat1, lon0, lon1, n=400):
    """spherical lat/lon patch with 0..1 uv"""
    la = np.linspace(lat1, lat0, n); lo = np.linspace(lon0, lon1, n)
    LO, LA = np.meshgrid(np.radians(lo), np.radians(la))
    co = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1).reshape(-1, 3) * r
    idx = np.arange(n * n, dtype=np.int32).reshape(n, n)
    q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(co)); me.vertices.foreach_set('co', co.astype(np.float32).ravel())
    nf = len(q)
    me.loops.add(nf * 4); me.loops.foreach_set('vertex_index', q.ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set('loop_start', np.arange(0, nf * 4, 4, dtype=np.int32))
    me.polygons.foreach_set('loop_total', np.full(nf, 4, dtype=np.int32))
    U, Vv = np.meshgrid(np.linspace(0, 1, n), np.linspace(1, 0, n))
    uv = np.stack([U.ravel(), Vv.ravel()], -1).astype(np.float32)
    me.uv_layers.new(name='UVMap'); me.uv_layers[0].data.foreach_set('uv', uv[q.ravel()].ravel())
    me.update(calc_edges=True); me.polygons.foreach_set('use_smooth', np.ones(nf, dtype=bool)); me.update()
    return link(bpy.data.objects.new(name, me))


def tex(nt, path, uv, nc=False, interp='Cubic'):
    t = nt.new('ShaderNodeTexImage'); t.image = img(path, nc=nc); t.interpolation = interp; nt.ln(uv, t); return t


def earth_mat():
    """realistic dark-ocean earth (reference look) + animatable snow / el nino / warming overlays"""
    m, nt = mat_new('earth')
    uv = nt.new('ShaderNodeUVMap')
    it = tex(nt, f'{A}/earth/day4k.jpg', uv)
    hs = nt.new('ShaderNodeHueSaturation', i_Saturation=1.12, i_Value=1.0); nt.l.new(it.outputs[0], hs.inputs['Color'])
    bc = nt.new('ShaderNodeBrightContrast', i_Bright=0.0, i_Contrast=0.12); nt.ln(hs, bc)
    col = bc.outputs[0]
    sp = tex(nt, f'{A}/earth/spec4k.png', uv, nc=True)
    # ocean: deep navy, slightly richer
    om = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(col, om.inputs[6]); om.inputs[7].default_value = (0.3, 0.42, 0.72, 1)
    ocm = nt.new('ShaderNodeMath', operation='MULTIPLY', name='oceank', i_1=1.0); nt.l.new(sp.outputs[0], ocm.inputs[0])
    ocol = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(ocm, ocol); nt.l.new(col, ocol.inputs[6]); nt.l.new(om.outputs[2], ocol.inputs[7])
    col = ocol.outputs[2]
    # fluffy noise used for all overlay edges
    fn = nt.new('ShaderNodeTexNoise', i_Scale=22.0, i_Detail=12.0, i_Roughness=0.62); nt.ln(uv, fn)
    fnm = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.34, i_2=-0.17); nt.ln(fn, fnm)
    # snow overlay (threshold animated) with fluffy edge
    sn = tex(nt, f'{A}/earth/snowP.png', uv, nc=True)
    snn = nt.new('ShaderNodeMath', operation='ADD'); nt.l.new(sn.outputs[0], snn.inputs[0]); nt.ln(fnm, snn, 0, 1)
    thr = nt.new('ShaderNodeValue', name='snowthr'); thr.outputs[0].default_value = 2.0
    thr2 = nt.new('ShaderNodeMath', operation='ADD', i_1=0.05); nt.ln(thr, thr2)
    smr = nt.new('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); nt.ln(snn, smr); nt.ln(thr, smr, 0, 1); nt.ln(thr2, smr, 0, 2)
    smix = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(smr, smix); nt.l.new(col, smix.inputs[6]); smix.inputs[7].default_value = (0.86, 0.89, 0.93, 1)
    col = smix.outputs[2]
    # el nino band + warming blobs: matte, fluffy, red core / orange-tan edge (like the reference)
    nn = tex(nt, f'{A}/earth/nino.png', uv, nc=True)
    gw = tex(nt, f'{A}/earth/gw.png', uv, nc=True)
    na = nt.new('ShaderNodeValue', name='nino'); na.outputs[0].default_value = 0.0
    ga = nt.new('ShaderNodeValue', name='gwk'); ga.outputs[0].default_value = 0.0
    n1 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.l.new(nn.outputs[0], n1.inputs[0]); nt.ln(na, n1, 0, 1)
    g1 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.l.new(gw.outputs[0], g1.inputs[0]); nt.ln(ga, g1, 0, 1)
    g2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.6); nt.ln(g1, g2)
    wsum = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.ln(n1, wsum); nt.ln(g2, wsum, 0, 1)
    wf = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(wsum, wf); nt.ln(fnm, wf, 0, 1)
    # only ocean
    wo = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(wf, wo); nt.l.new(sp.outputs[0], wo.inputs[1])
    ramp = nt.new('ShaderNodeValToRGB'); nt.ln(wo, ramp)
    el = ramp.color_ramp.elements
    el[0].position = 0.12; el[0].color = (0.62, 0.3, 0.1, 1); el[1].position = 0.6; el[1].color = (0.55, 0.04, 0.025, 1)
    e2 = el.new(0.3); e2.color = (0.7, 0.16, 0.06, 1)
    wk = nt.new('ShaderNodeMapRange', i_1=0.1, i_2=0.16, interpolation_type='SMOOTHSTEP'); nt.ln(wo, wk)
    wa = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.93); nt.ln(wk, wa)
    wmix = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(wa, wmix); nt.l.new(col, wmix.inputs[6]); nt.l.new(ramp.outputs[0], wmix.inputs[7])
    col = wmix.outputs[2]
    # legacy ripple nodes (kept for API, off)
    rc = nt.new('ShaderNodeCombineXYZ', name='ripc')
    for nm_, v_ in (('ripT', -5.0), ('ripA', 0.0)):
        vv = nt.new('ShaderNodeValue', name=nm_); vv.outputs[0].default_value = v_
    p = nt.new('ShaderNodeBsdfPrincipled'); nt.l.new(col, p.inputs['Base Color'])
    rr = nt.new('ShaderNodeMapRange', i_3=0.85, i_4=0.38); nt.l.new(sp.outputs[0], rr.inputs[0])
    rr2 = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.ln(rr, rr2); nt.ln(wa, rr2, 0, 1)
    nt.ln(rr2, p, 0, 'Roughness')
    p.inputs['Specular IOR Level'].default_value = 0.35
    hh = tex(nt, f'{A}/earth/earth_h.png', uv, nc=True)
    bp = nt.new('ShaderNodeBump', i_Strength=0.5, i_Distance=0.003); nt.ln(hh, bp, 0, 'Height')
    bp2 = nt.new('ShaderNodeBump', i_Strength=0.25, i_Distance=0.002); nt.ln(fn, bp2, 0, 'Height'); nt.ln(bp, bp2, 0, 'Normal')
    bpm = nt.new('ShaderNodeMix', data_type='VECTOR'); nt.ln(wa, bpm); nt.ln(bp, bpm, 0, 4); nt.ln(bp2, bpm, 0, 5)
    nt.l.new(bpm.outputs[1], p.inputs['Normal'])
    em = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.12); nt.ln(wa, em)
    nt.l.new(ramp.outputs[0], p.inputs['Emission Color']); nt.ln(em, p, 0, 'Emission Strength')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def cloud_mat(k=0.8):
    m, nt = mat_new('clouds')
    uv = nt.new('ShaderNodeUVMap')
    t = tex(nt, f'{A}/earth/clouds4k.jpg', uv, nc=True)
    cr = nt.new('ShaderNodeMapRange', i_1=0.25, i_2=0.9); nt.l.new(t.outputs[0], cr.inputs[0])
    kv = nt.new('ShaderNodeValue', name='cloudk'); kv.outputs[0].default_value = k
    mm0 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(cr, mm0); nt.ln(kv, mm0, 0, 1)
    nn = tex(nt, f'{A}/earth/nino.png', uv, nc=True)
    na = nt.new('ShaderNodeValue', name='cnino'); na.outputs[0].default_value = 0.0
    nm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.l.new(nn.outputs[0], nm.inputs[0]); nt.ln(na, nm, 0, 1)
    ni = nt.new('ShaderNodeMath', operation='SUBTRACT', i_0=1.0, use_clamp=True); nt.ln(nm, ni, 0, 1)
    mm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(mm0, mm); nt.ln(ni, mm, 0, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=1.0); p.inputs['Base Color'].default_value = (1, 1, 1, 1)
    tr = nt.new('ShaderNodeBsdfTransparent')
    mx = nt.new('ShaderNodeMixShader'); nt.ln(mm, mx); nt.ln(tr, mx, 0, 1); nt.ln(p, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    m.blend_method = 'HASHED'
    return m


def atmo_mat(sun_dir, col=(0.32, 0.58, 1.0), kk=2.0, pwr=5.0):
    m, nt = mat_new('atmo')
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.5)
    pw = nt.new('ShaderNodeMath', operation='POWER', i_1=pwr); nt.l.new(lw.outputs['Facing'], pw.inputs[0])
    geo = nt.new('ShaderNodeNewGeometry')
    dt = nt.new('ShaderNodeVectorMath', operation='DOT_PRODUCT'); nt.l.new(geo.outputs['Normal'], dt.inputs[0])
    dt.inputs[1].default_value = tuple(sun_dir)
    lit = nt.new('ShaderNodeMapRange', i_1=-0.5, i_2=0.5, i_3=0.35, i_4=1.0); nt.l.new(dt.outputs['Value'], lit.inputs[0])
    mm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(pw, mm); nt.ln(lit, mm, 0, 1)
    em = nt.new('ShaderNodeEmission', i_Color=(*col, 1))
    mm2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=kk, name='atk'); nt.ln(mm, mm2); nt.ln(mm2, em, 0, 'Strength')
    tr = nt.new('ShaderNodeBsdfTransparent')
    ad = nt.new('ShaderNodeAddShader'); nt.ln(tr, ad, 0, 0); nt.ln(em, ad, 0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(ad, o)
    m.blend_method = 'BLEND'
    return m


def india_mat():
    m, nt = mat_new('india')
    uv = nt.new('ShaderNodeUVMap')
    it = tex(nt, f'{A}/earth/india_rgba.png', uv)
    hs = nt.new('ShaderNodeHueSaturation', i_Saturation=1.2, i_Value=1.12); nt.l.new(it.outputs[0], hs.inputs['Color'])
    mk = tex(nt, f'{A}/earth/india_mask.png', uv, nc=True)
    # warm tint over india (warm nights)
    wv = nt.new('ShaderNodeValue', name='indwarm'); wv.outputs[0].default_value = 0.0
    wm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.l.new(mk.outputs[0], wm.inputs[0]); nt.ln(wv, wm, 0, 1)
    tint = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='OVERLAY'); nt.ln(wm, tint); nt.l.new(hs.outputs[0], tint.inputs[6])
    tint.inputs[7].default_value = (1.0, 0.45, 0.12, 1)
    # cool tint (cold wave)
    cv = nt.new('ShaderNodeValue', name='indcold'); cv.outputs[0].default_value = 0.0
    cm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.l.new(mk.outputs[0], cm.inputs[0]); nt.ln(cv, cm, 0, 1)
    tint2 = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='SCREEN'); nt.ln(cm, tint2); nt.l.new(tint.outputs[2], tint2.inputs[6])
    tint2.inputs[7].default_value = (0.45, 0.75, 1.0, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.85); nt.l.new(tint2.outputs[2], p.inputs['Base Color'])
    hh = tex(nt, f'{A}/earth/india_h.png', uv, nc=True)
    bp = nt.new('ShaderNodeBump', i_Strength=0.55, i_Distance=0.0025); nt.ln(hh, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
    e1 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.6); nt.ln(wm, e1)
    nt.ln(e1, p, 0, 'Emission Strength'); p.inputs['Emission Color'].default_value = (1.0, 0.42, 0.12, 1)
    # snow on himalaya (elevation from h png), threshold animated
    sv = nt.new('ShaderNodeValue', name='isnow'); sv.outputs[0].default_value = 0.62
    sm = nt.new('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); nt.ln(hh, sm); nt.ln(sv, sm, 0, 1)
    sv2 = nt.new('ShaderNodeMath', operation='ADD', i_1=0.06); nt.ln(sv, sv2); nt.ln(sv2, sm, 0, 2)
    smx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(sm, smx); nt.ln(tint2, smx, 2, 6); smx.inputs[7].default_value = (0.95, 0.97, 1.0, 1)
    nt.l.new(smx.outputs[2], p.inputs['Base Color'])
    tr = nt.new('ShaderNodeBsdfTransparent')
    iav = nt.new('ShaderNodeValue', name='indA'); iav.outputs[0].default_value = 1.0
    iam = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.l.new(it.outputs['Alpha'], iam.inputs[0]); nt.ln(iav, iam, 0, 1)
    # key out the patch's own ocean so the globe ocean (spec/fresnel) shows through: blue-dominant pixels -> transparent
    sepo = nt.new('ShaderNodeSeparateColor'); nt.l.new(it.outputs[0], sepo.inputs[0])
    bmr = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.l.new(sepo.outputs[2], bmr.inputs[0]); nt.l.new(sepo.outputs[0], bmr.inputs[1])
    okey = nt.new('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP', i_1=0.0, i_2=0.04, i_3=1.0, i_4=0.0); nt.ln(bmr, okey)
    iam2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(iam, iam2, 0, 0); nt.ln(okey, iam2, 0, 1); iam = iam2
    mx = nt.new('ShaderNodeMixShader'); nt.ln(iam, mx, 0, 0); nt.ln(tr, mx, 0, 1); nt.ln(p, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    m.blend_method = 'HASHED'
    return m


def build_globe(sun_ll=(18, 25), cloudk=0.55, india=False, seg=None):
    seg = seg or (384 if not LOW else 160)
    ea = sphere('earth', 1.0, seg, seg // 2); ea.data.materials.append(earth_mat())
    cl = sphere('clouds', 1.006, 192, 96); cl.data.materials.append(cloud_mat(cloudk)); cl.visible_shadow = False
    sun_dir = dirll(*sun_ll).normalized()
    at = sphere('atmo', 1.025, 192, 96); at.data.materials.append(atmo_mat(sun_dir)); at.visible_shadow = False
    sl = bpy.data.lights.new('Sun', 'SUN'); sl.energy = 4.2; sl.angle = math.radians(1.0); sl.color = (1.0, 0.97, 0.92)
    so = link(bpy.data.objects.new('Sun', sl)); so.rotation_euler = (-sun_dir).to_track_quat('-Z', 'Y').to_euler()
    soft_world((0.55, 0.65, 0.85), 0.28)
    R = dict(earth=ea, clouds=cl, atmo=at, sun=so)
    if india:
        ip = patch('india', 1.0015, 4.0, 40.0, 64.0, 100.0, 700 if not LOW else 300)
        ip.data.materials.append(india_mat()); R['india'] = ip
    return R


def sun_to(R, ll):
    d = dirll(*ll).normalized(); R['sun'].rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()


def orbit(c, lat, lon, dist, tgt_ll=None, tgt_r=0.0, up=(0, 0, 1), roll=0.0, tgt_off=(0, 0, 0)):
    loc = dirll(lat, lon, dist)
    tgt = dirll(*tgt_ll, tgt_r) if tgt_ll else Vector((0, 0, 0))
    tgt = tgt + Vector(tgt_off)
    look(c, loc, tgt, roll)
    return loc


def india_outline(r=1.0035, bev=0.0016, col=(1.0, 0.55, 0.15), st=6.0, name='indout', alpha='indoutA', shift=(0, 0)):
    d = json.load(open(f'{A}/geo/india.json'))
    pts = [tuple(dirll(la + shift[0], lo + shift[1], r)) for lo, la in d['india'][::2]]
    return curve_obj(name, pts, bev, glow_mat(name + 'm', col, st, alpha), cyclic=True)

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
import random

# ======================================================================= GOLGHAR (Patna granary, 1786) — procedural, real dimensions
# outer base radius ~20 m (426 ft circumference), height 29 m, wall 3.6 m at base -> 0.6 m at top,
# 2 exterior stairways x 145 steps, top platform with grain hole, plinth 0.6 m, arched doors.
GH = dict(R0=20.0, HT=28.55, ZT=27.75, A=2.05, B=0.56, PL=0.6, HOLE=0.42)


def gh_r(z):
    """outer radius at height z above plinth top"""
    return GH['R0'] * max(0.0, 1 - (max(z, 0) / GH['HT']) ** GH['A']) ** GH['B']


def gh_z_at_r(r):
    """height (above plinth top) of the outer surface at radius r (r <= R0)"""
    r = min(max(r, 0.0), GH['R0'])
    return GH['HT'] * max(0.0, 1 - (r / GH['R0']) ** (1 / GH['B'])) ** (1 / GH['A'])


def gh_wall(z):
    return 3.6 + (0.6 - 3.6) * clamp(z / GH['ZT'])


def gh_profile(n=90):
    """closed (r,z) loop: outer up -> top deck -> hole -> inner down -> floor"""
    PL = GH['PL']; ZT = GH['ZT']
    zs = [ZT * (1 - (1 - i / n) ** 1.6) for i in range(n + 1)]
    outer = [(gh_r(z), z) for z in zs]
    inner = []
    for i in range(len(outer)):
        a = outer[max(i - 1, 0)]; b = outer[min(i + 1, len(outer) - 1)]
        tx, tz = b[0] - a[0], b[1] - a[1]; L = math.hypot(tx, tz) or 1
        nx, nz = -tz / L, tx / L                       # inward normal
        t = gh_wall(outer[i][1])
        inner.append((outer[i][0] + nx * t, outer[i][1] + nz * t))
    inner = [p for p in inner if p[0] > GH['HOLE'] + 0.05 and p[1] < ZT - 0.35]
    # make inner monotone in z
    inner2 = []
    for p in inner:
        if not inner2 or p[1] > inner2[-1][1]: inner2.append(p)
    top_in_z = inner2[-1][1]
    loop = [(r, z + PL) for r, z in outer]
    loop += [(GH['HOLE'], ZT + PL), (GH['HOLE'], top_in_z + PL + 0.02)]
    loop += [(r, z + PL) for r, z in reversed(inner2)]
    loop += [(inner2[0][0], PL), (GH['R0'], PL)]
    return loop


def gh_plaster_mat(name='gh_plaster', tint=(0.66, 0.48, 0.33), age=1.0, scale=0.22, tex='clay_plaster', fresh=False):
    """surkhi-chuna lime plaster: photoscan base + repair-patch panels + rain streaks + damp base band + AO grime"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord'); ob = tc.outputs['Object']
    mp = nt.new('ShaderNodeMapping', i_Scale=(scale, scale, scale)); nt.l.new(ob, mp.inputs['Vector'])
    def T(kind, nc):
        t = nt.new('ShaderNodeTexImage'); t.image = img(f'{A}/tex/{tex}_{kind}.jpg', nc); t.projection = 'BOX'; t.projection_blend = 0.3
        nt.ln(mp, t); return t
    p = nt.new('ShaderNodeBsdfPrincipled')
    d = T('Diffuse', False)
    hs = nt.new('ShaderNodeHueSaturation', i_Saturation=0.0, i_Value=1.0); nt.l.new(d.outputs[0], hs.inputs['Color'])
    # contrast-normalise the photoscan, then tint
    bc = nt.new('ShaderNodeBrightContrast', i_Bright=0.08, i_Contrast=0.25); nt.ln(hs, bc)
    tm = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.ln(bc, tm, 0, 6); tm.inputs[7].default_value = (*tint, 1)
    cur = tm.outputs[2]
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(ob, sep.inputs[0])
    # repair-patch panels (large rectangles of slightly different plaster)
    br = nt.new('ShaderNodeTexBrick', i_Scale=1.0, i_Mortar__Size=0.0, i_Bias=0.0)
    bmp = nt.new('ShaderNodeMapping', i_Scale=(0.16, 0.16, 0.30)); nt.l.new(ob, bmp.inputs['Vector']); nt.ln(bmp, br)
    br.inputs['Color1'].default_value = (1, 1, 1, 1); br.inputs['Color2'].default_value = (0, 0, 0, 1); br.offset = 0.37
    wn = nt.new('ShaderNodeTexNoise', i_Scale=0.9, i_Detail=2.0); nt.l.new(ob, wn.inputs['Vector'])
    pm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.l.new(br.outputs['Fac'], pm.inputs[0]); nt.l.new(wn.outputs['Fac'], pm.inputs[1])
    pr = nt.new('ShaderNodeMapRange', i_1=0.22, i_2=0.25, i_3=0.0, i_4=0.75 * age); nt.ln(pm, pr)
    mpch = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(pr, mpch); nt.l.new(cur, mpch.inputs[6]); mpch.inputs[7].default_value = (tint[0] * 0.62, tint[1] * 0.60, tint[2] * 0.58, 1)
    cur = mpch.outputs[2]
    # vertical rain streaks
    sm = nt.new('ShaderNodeMapping', i_Scale=(2.2, 2.2, 0.07)); nt.l.new(ob, sm.inputs['Vector'])
    sn = nt.new('ShaderNodeTexNoise', i_Scale=1.6, i_Detail=6.0, i_Roughness=0.7); nt.ln(sm, sn)
    sr = nt.new('ShaderNodeMapRange', i_1=0.52, i_2=0.70, i_3=0.0, i_4=0.42 * age); nt.l.new(sn.outputs['Fac'], sr.inputs[0])
    ms_ = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); nt.ln(sr, ms_); nt.l.new(cur, ms_.inputs[6]); ms_.inputs[7].default_value = (0.42, 0.38, 0.34, 1)
    cur = ms_.outputs[2]
    # damp / algae band at the base
    bn = nt.new('ShaderNodeTexNoise', i_Scale=0.6, i_Detail=5.0); nt.l.new(ob, bn.inputs['Vector'])
    bz = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=2.2, i_2=0.0); nt.l.new(bn.outputs['Fac'], bz.inputs[0])
    bz2 = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.l.new(sep.outputs['Z'], bz2.inputs[0]); nt.ln(bz, bz2, 0, 1)
    br2 = nt.new('ShaderNodeMapRange', i_1=1.4, i_2=0.0, i_3=0.0, i_4=0.75 * age); nt.ln(bz2, br2)
    mb = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); nt.ln(br2, mb); nt.l.new(cur, mb.inputs[6]); mb.inputs[7].default_value = (0.30, 0.30, 0.26, 1)
    cur = mb.outputs[2]
    # AO grime in concave corners (stair junctions, plinth)
    ao = nt.new('ShaderNodeAmbientOcclusion', i_Distance=1.6); ao.samples = 6; ao.only_local = True
    ar = nt.new('ShaderNodeMapRange', i_1=0.25, i_2=0.95, i_3=0.55 * age, i_4=0.0); nt.l.new(ao.outputs['AO'], ar.inputs[0])
    ma = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); nt.ln(ar, ma); nt.l.new(cur, ma.inputs[6]); ma.inputs[7].default_value = (0.36, 0.32, 0.28, 1)
    cur = ma.outputs[2]
    nt.l.new(cur, p.inputs['Base Color'])
    r = T('Rough', True); rm = nt.new('ShaderNodeMapRange', i_3=0.72, i_4=0.98); nt.l.new(r.outputs[0], rm.inputs[0]); nt.ln(rm, p, 0, 'Roughness')
    n = T('nor_gl', True); nm = nt.new('ShaderNodeNormalMap', i_Strength=1.2); nt.l.new(n.outputs[0], nm.inputs['Color'])
    # macro undulation (hand-applied plaster)
    un = nt.new('ShaderNodeTexNoise', i_Scale=0.35, i_Detail=4.0); nt.l.new(ob, un.inputs['Vector'])
    bp = nt.new('ShaderNodeBump', i_Strength=0.25, i_Distance=0.08); nt.l.new(un.outputs['Fac'], bp.inputs['Height']); nt.ln(nm, bp, 0, 'Normal')
    # patch edges slightly raised
    bp2 = nt.new('ShaderNodeBump', i_Strength=0.35, i_Distance=0.01); nt.ln(pr, bp2, 0, 'Height'); nt.ln(bp, bp2, 0, 'Normal')
    nt.ln(bp2, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    m['smart_done'] = 1
    return m


def _prism(verts, faces, quad_bot, quad_top):
    """append a hexahedron given bottom & top quads (4 pts each, same winding)"""
    b = len(verts); verts += [tuple(v) for v in quad_bot] + [tuple(v) for v in quad_top]
    faces += [(b, b + 3, b + 2, b + 1), (b + 4, b + 5, b + 6, b + 7)]
    for i in range(4):
        j = (i + 1) % 4
        faces.append((b + i, b + j, b + 4 + j, b + 4 + i))


def gh_stair_path(az0, ccw=False, steps=145, run=0.215, r_start=None, off=1.25):
    """centre-line points (x,y,z) of tread tops. straight-line descent in r from outside the plinth to the top deck,
    never inside the dome surface; horizontal remainder of each tread run becomes the (gentle) spiral."""
    PL = GH['PL']; ZT = GH['ZT']
    zmax = ZT + PL
    rise = zmax / steps
    r0 = r_start or (GH['R0'] + 5.5)
    r1 = gh_r(ZT) + off
    pts = []
    th = math.radians(az0); sgn = 1 if ccw else -1
    r = r0
    for i in range(steps + 1):
        zz = i * rise
        u = i / steps
        r_line = r0 + (r1 - r0) * u
        r_surf = (gh_r(zz - PL) + off) if zz > PL else GH['R0'] + off
        rn = max(r_line, r_surf)
        if i > 0:
            dr = rn - r
            rem = math.sqrt(max(0.0, run * run - dr * dr))
            th += sgn * rem / max(rn, 1.5)
        r = rn
        pts.append(Vector((r * math.cos(th), r * math.sin(th), zz)))
    return pts


def gh_stairs(mat, cap_mat, az0, ccw=False, name='stair', width=2.1, spouts=False, wall_mat=None):
    PL = GH['PL']
    P = gh_stair_path(az0, ccw)
    verts, faces = [], []
    wv, wf = [], []
    n = len(P)
    for i in range(1, n):
        a, b = P[i - 1], P[i]
        d = Vector((b.x - a.x, b.y - a.y, 0));
        if d.length < 1e-4: d = Vector((-a.y, a.x, 0))
        d.normalize(); s = Vector((-d.y, d.x, 0))
        z = b.z
        rr = Vector((b.x, b.y, 0)).length
        # depth of skirt: down into the dome surface or to the ground
        inside = rr - 1.6 < GH['R0']
        zb = (gh_z_at_r(rr - 1.6) + PL - 0.6) if inside else -0.05
        zb = min(zb, z - 0.35)
        hw = width / 2
        q = [a + s * hw, b + s * hw, b - s * hw, a - s * hw]
        bot = [Vector((v.x, v.y, zb)) for v in q]; top = [Vector((v.x, v.y, z)) for v in q]
        _prism(verts, faces, bot, top)
        # buttress infill between the stair and the dome (solid masonry band, like the real granary)
        ra_ = Vector((a.x, a.y, 0)); rb_ = Vector((b.x, b.y, 0))
        rda = gh_r(max(a.z - PL, 0)) - 0.4; rdb = gh_r(max(b.z - PL, 0)) - 0.4
        if rb_.length - rdb > 0.3:
            ad = ra_.normalized() * rda; bd = rb_.normalized() * rdb
            zt_ = z - 0.22
            r_in = min(ra_.length, rb_.length) - 0.0
            zb_ = (gh_z_at_r(r_in) + PL - 1.2) if r_in < GH['R0'] else -0.05
            zb_ = max(-0.05, min(zb_, zt_ - 0.3))
            qi = [Vector((a.x, a.y, 0)), Vector((b.x, b.y, 0)), Vector((bd.x, bd.y, 0)), Vector((ad.x, ad.y, 0))]
            _prism(verts, faces, [Vector((v.x, v.y, zb_)) for v in qi], [Vector((v.x, v.y, zt_)) for v in qi])
        # parapet walls (sloped continuous, both sides)
        for side in (1, -1):
            o0 = a + s * side * (hw + 0.16); o1 = b + s * side * (hw + 0.16)
            t = 0.16
            w0 = [o0 - s * t, o1 - s * t, o1 + s * t, o0 + s * t]
            za, zb2 = a.z + 0.95, b.z + 0.95
            wbot = [Vector((v.x, v.y, min(zb, a.z - 0.3))) for v in w0]
            wtop = [Vector((w0[0].x, w0[0].y, za)), Vector((w0[1].x, w0[1].y, zb2)), Vector((w0[2].x, w0[2].y, zb2)), Vector((w0[3].x, w0[3].y, za))]
            _prism(wv, wf, wbot, wtop)
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in verts], [], faces); me.update()
    st = link(bpy.data.objects.new(name, me)); st.data.materials.append(mat)
    me2 = bpy.data.meshes.new(name + '_wall'); me2.from_pydata([tuple(v) for v in wv], [], wf); me2.update()
    wl = link(bpy.data.objects.new(name + '_wall', me2)); wl.data.materials.append(wall_mat or mat)
    for o in (st, wl):
        bv = o.modifiers.new('bv', 'BEVEL'); bv.width = 0.025; bv.segments = 1; bv.limit_method = 'ANGLE'
    out = [st, wl]
    if spouts:
        sv, sf = [], []
        for i in range(8, n - 4, 11):
            a, b = P[i - 1], P[i]
            d = (b - a); d.z = 0; d.normalize(); s = Vector((-d.y, d.x, 0))
            rr = Vector((b.x, b.y, 0)).normalized()
            side = 1 if s.dot(rr) > 0 else -1
            c = b + s * side * (width / 2 + 0.32) + Vector((0, 0, 0.35))
            L = 0.55
            q = [c - d * 0.09, c + d * 0.09, c + d * 0.09 + s * side * L, c - d * 0.09 + s * side * L]
            _prism(sv, sf, [v - Vector((0, 0, 0.07)) for v in q], [v + Vector((0, 0, 0.07)) for v in q])
        me3 = bpy.data.meshes.new(name + '_sp'); me3.from_pydata([tuple(v) for v in sv], [], sf)
        sp = link(bpy.data.objects.new(name + '_sp', me3)); sp.data.materials.append(cap_mat); out.append(sp)
    return out, P


def gh_door_cutter(az, w=1.7, h=2.7, depth=9.0, name='dcut'):
    """arched prism pointing radially, for boolean"""
    verts = []; faces = []
    prof = [(-w / 2, 0), (w / 2, 0)]
    for k in range(13):
        a = math.pi * k / 12
        prof.append((w / 2 * math.cos(a), h - w / 2 + w / 2 * math.sin(a)))
    prof = prof[:2] + prof[2:]
    # order: bottom-left, bottom-right, arc from right to left
    pr = [(-w / 2, -0.2), (w / 2, -0.2)] + [(w / 2 * math.cos(math.pi * k / 12), h - w / 2 + w / 2 * math.sin(math.pi * k / 12)) for k in range(13)]
    n = len(pr)
    for side in (0, 1):
        r = GH['R0'] - depth if side == 0 else GH['R0'] + 3
        for x, z in pr: verts.append((r, x, z + GH['PL']))
    faces.append(tuple(range(n)))
    faces.append(tuple(range(2 * n - 1, n - 1, -1)))
    for i in range(n):
        j = (i + 1) % n; faces.append((i, j, n + j, n + i))
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free(); me.update()
    ob = link(bpy.data.objects.new(name, me)); ob.rotation_euler = (0, 0, math.radians(az))
    return ob


def _recalc(ob):
    import bmesh
    bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(ob.data); bm.free(); ob.data.update()


def gh_bool(target, cutter, op='DIFFERENCE'):
    _recalc(target); _recalc(cutter)
    md = target.modifiers.new('b' + cutter.name, 'BOOLEAN'); md.object = cutter; md.operation = op; md.solver = 'EXACT'
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=md.name)
    bpy.data.objects.remove(cutter)


def build_golghar(tint=(0.80, 0.62, 0.45), age=1.0, cut=None, doors=(0, 180), seg=200, stairs=True, top=True, plaque=True,
                  door_open=0.0, fresh=False, door_out=False, brick=False):
    """returns dict of parts. cut: None | ('x', x0) -> remove x > x0 (section cut for x-ray / interior)"""
    pm = gh_plaster_mat('gh_plaster', tint, age)
    if brick: pm = brick_course_mat()
    capm = principled_mat('gh_cap', (0.80, 0.78, 0.72), 0.75)
    secm = gh_plaster_mat('gh_section', (0.55, 0.32, 0.22), 0.4, 0.3, tex='clay_plaster')   # brick-red core on section faces
    prof = gh_profile()
    if cut is None:
        dome = lathe('gh_dome', prof, seg, pm, cap_bot=False)
        import bmesh
        bm = bmesh.new(); bm.from_mesh(dome.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(dome.data); bm.free(); dome.data.update()
        for p_ in dome.data.polygons: p_.use_smooth = True
    else:
        dome = lathe('gh_dome', prof, seg // 2, pm, cap_bot=False, a0=math.pi / 2, a1=3 * math.pi / 2)
    parts = {'dome': dome, 'mat': pm}
    # interior floor
    flm = tex_mat('gh_floor', 'clay_plaster', 0.3, tint=(0.45, 0.38, 0.31))
    fl = cyl('gh_floor', GH['R0'] - 3.65, 0.1, (0, 0, GH['PL'] - 0.04), mat=flm, verts=96)
    parts['floor'] = fl
    # plinth ring
    pl = lathe('gh_plinth', [(GH['R0'] - 0.5, 0.0), (GH['R0'] + 1.6, 0.0), (GH['R0'] + 1.6, GH['PL']), (GH['R0'] - 0.5, GH['PL']), (GH['R0'] - 0.5, 0.0)], 160,
               tex_mat('gh_plinth_m', 'clay_plaster', 0.35, tint=(0.62, 0.50, 0.40)), cap_bot=False)
    parts['plinth'] = pl
    if cut is not None:
        pl.data.materials.clear(); bpy.data.objects.remove(pl)
        pl = lathe('gh_plinth', [(GH['R0'] - 0.5, 0.0), (GH['R0'] + 1.6, 0.0), (GH['R0'] + 1.6, GH['PL']), (GH['R0'] - 0.5, GH['PL']), (GH['R0'] - 0.5, 0.0)], 80,
                   bpy.data.materials['gh_plinth_m'], cap_bot=False, a0=math.pi / 2, a1=3 * math.pi / 2)
        parts['plinth'] = pl
        # solid section caps (show the 3.6 m wall), notched where a door sits on the cut plane
        zd = GH['PL'] + 2.7
        for k, a in enumerate((math.pi / 2, 3 * math.pi / 2)):
            azd = math.degrees(a) % 360
            pp = prof
            if any(abs(((d - azd) + 180) % 360 - 180) < 2 for d in doors):
                outer = [p for p in prof[:len(prof) // 2] if p[1] >= zd]
                pp = [(gh_r(zd - GH['PL']), zd)] + [p for p in prof if p[1] >= zd]
                ins = [p for p in prof[len(prof) // 2:] if p[1] < zd + 0.5]
                rin_ = min(p[0] for p in ins) if ins else GH['R0'] - 3.6
                pp.append((GH['R0'] - 3.6 + 0.3 * 0, zd))
            pp = [p for i_, p in enumerate(pp) if i_ == 0 or (abs(p[0] - pp[i_ - 1][0]) + abs(p[1] - pp[i_ - 1][1])) > 1e-4]
            if abs(pp[0][0] - pp[-1][0]) + abs(pp[0][1] - pp[-1][1]) < 1e-4: pp = pp[:-1]
            vs = [(r * math.cos(a), r * math.sin(a), z) for r, z in pp]
            me = bpy.data.meshes.new(f'gh_sec{k}'); me.from_pydata(vs, [], [list(range(len(vs)))]); me.update()
            so = link(bpy.data.objects.new(f'gh_sec{k}', me)); so.data.materials.append(secm)
            # plinth section
            vp = [(r * math.cos(a), r * math.sin(a), z) for r, z in [(GH['R0'] - 0.5, 0.0), (GH['R0'] + 1.6, 0.0), (GH['R0'] + 1.6, GH['PL']), (GH['R0'] - 0.5, GH['PL'])]]
            me2 = bpy.data.meshes.new(f'gh_psec{k}'); me2.from_pydata(vp, [], [[0, 1, 2, 3]]); me2.update()
            so2 = link(bpy.data.objects.new(f'gh_psec{k}', me2)); so2.data.materials.append(secm)
    elif doors:
        dm_ = pm.copy(); dm_.name = pm.name + '_dome'; dome.data.materials[0] = dm_; parts['mat'] = dm_
        door_mask(dm_, doors)
        plm = pl.data.materials[0]; door_mask(plm, doors, r0=GH['R0'] - 0.8, r1=GH['R0'] + 1.8)
        for i, az in enumerate(doors): gh_door_tunnel(az, pm, name=f'dtun{i}')
    # doors: wooden leaves hinged at the INNER face (open inward, per legend) — door_open rotates them
    wood = tex_mat('gh_wood', 'wood_table_worn', 0.8, tint=(0.55, 0.42, 0.32)) if os.path.exists(f'{A}/tex/wood_table_worn_Diffuse.jpg') else principled_mat('gh_wood', (0.18, 0.11, 0.06), 0.7)
    parts['doors'] = []
    for i, az in enumerate(doors):
        piv = link(bpy.data.objects.new(f'gh_dpiv{i}', None))
        rin = GH['R0'] - 3.4
        piv.location = (0, 0, 0); piv.rotation_euler = (0, 0, math.radians(az))
        hinge = link(bpy.data.objects.new(f'gh_hinge{i}', None)); hinge.parent = piv; hinge.location = ((GH['R0'] + 0.12) if door_out else rin, -0.84, GH['PL'])
        leaf = box(f'gh_door{i}', (0.09, 1.66, 2.05), (0, 0.83, 1.02), mat=wood)
        leaf.parent = hinge
        hinge['sign'] = 1 if door_out else -1
        hinge.rotation_euler = (0, 0, math.radians(hinge['sign'] * 100 * door_open))
        # iron strap bands on the leaf
        for zz in (0.35, 1.0, 1.65):
            bnd = box(f'gh_dband{i}_{zz}', (0.11, 1.5, 0.06), (0, 0.83, zz), mat=principled_mat('iron', (0.03, 0.028, 0.026), 0.55, 0.8)); bnd.parent = hinge
        parts['doors'].append(hinge)
    if stairs:
        lime = gh_plaster_mat('gh_lime', (0.90, 0.88, 0.82), 0.8, 0.5, tex='clay_plaster')
        parts['lime'] = lime
        s1, p1 = gh_stairs(pm, capm, 90, ccw=False, name='stairN', wall_mat=lime)
        s2, p2 = gh_stairs(pm, capm, 270, ccw=False, name='stairS', wall_mat=lime)
        parts['stairs'] = s1 + s2; parts['paths'] = (p1, p2)
    if top:
        zt = GH['ZT'] + GH['PL']; rt = gh_r(GH['ZT'])
        par = lathe('gh_toppar', [(rt - 0.05, zt - 0.3), (rt + 0.18, zt - 0.3), (rt + 0.18, zt + 1.0), (rt - 0.22, zt + 1.0), (rt - 0.22, zt), (rt - 0.05, zt - 0.3)], 96, parts.get('lime', pm), cap_bot=False)
        cap = lathe('gh_topcap', [(rt - 0.26, zt + 1.0), (rt + 0.22, zt + 1.0), (rt + 0.22, zt + 1.08), (rt - 0.26, zt + 1.08), (rt - 0.26, zt + 1.0)], 96, capm, cap_bot=False)
        hr = lathe('gh_holering', [(GH['HOLE'], zt), (GH['HOLE'] + 0.3, zt), (GH['HOLE'] + 0.3, zt + 0.25), (GH['HOLE'], zt + 0.25), (GH['HOLE'], zt)], 48, capm, cap_bot=False)
        parts['top'] = [par, cap, hr]
    if plaque:
        parts['plaque'] = gh_plaque_obj()
    if cut is not None:
        for mn in ('gh_plaster', 'gh_brick', 'gh_cap', 'gh_lime', 'gh_floor', 'gh_wood', 'iron'):
            m_ = bpy.data.materials.get(mn)
            if m_: add_clip(m_, 'cutx', axis='X'); m_.node_tree.nodes['cutx'].outputs[0].default_value = cut[1]
    return parts


# ---------------------------------------------------------------- inscription plaque (slate, "No I" tab), texture drawn with PIL-free numpy? -> use Blender text objects
PLAQUE_LINES = ['In part of a General Plan', 'Ordered by the GOVERNOR GENERAL and COUNCIL', 'on the 20th of January 1784',
                'For the perpetual prevention of Famine', 'in these Provinces', 'THIS GRANARY',
                'Was erected by CAPTAIN JOHN GARSTIN Engineer', 'Compleated on the 20th of July 1786', 'First filled and publicly closed by']
PLAQUE_SIZES = [0.085, 0.085, 0.085, 0.085, 0.085, 0.15, 0.10, 0.10, 0.095]


def slate_mat(name='slate'):
    if os.path.exists(f'{A}/tex/slate_floor_Diffuse.jpg'):
        m = tex_mat(name, 'slate_floor', 1.2, tint=(0.42, 0.46, 0.50), sat=0.3)
    else:
        m = principled_mat(name, (0.07, 0.08, 0.09), 0.6)
    return m


def gh_plaque_obj(az=-28.0, z=1.85, name='plaque', W=2.6, H=1.25, fontpath=None):
    """slate slab mounted on the dome wall near the door, engraved text (text meshes slightly inset, filled pale)"""
    root = link(bpy.data.objects.new(name, None))
    r = gh_r(z) + 0.02
    root.location = (r * math.cos(math.radians(az)), r * math.sin(math.radians(az)), z + GH['PL'])
    # face outward (local +Z = outward normal)
    root.rotation_euler = (math.radians(90), 0, math.radians(az + 90))
    sm = slate_mat()
    slab = box(name + '_slab', (W, H, 0.08), (0, 0, 0.04), mat=sm); slab.parent = root
    tab = box(name + '_tab', (0.62, 0.36, 0.08), (0, H / 2 + 0.17, 0.04), mat=sm); tab.parent = root
    engr = principled_mat('NOEM_engr', (0.62, 0.62, 0.58), 0.8)
    txts = []
    fnt = None
    for fp in [fontpath, f'{A}/fonts/serif.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf']:
        if fp and os.path.exists(fp):
            fnt = bpy.data.fonts.load(fp); break
    def T(s, y, size, nm):
        cu = bpy.data.curves.new(nm, 'FONT'); cu.body = s; cu.size = size; cu.align_x = 'CENTER'; cu.align_y = 'CENTER'
        if fnt: cu.font = fnt
        cu.extrude = 0.004
        ob = link(bpy.data.objects.new(nm, cu)); ob.parent = root; ob.location = (0, y, 0.081); ob.data.materials.append(engr)
        return ob
    txts.append(T('No I', H / 2 + 0.17, 0.2, name + '_no'))
    y = H / 2 - 0.13
    for i, (s, sz) in enumerate(zip(PLAQUE_LINES, PLAQUE_SIZES)):
        ob = T(s, y, sz, f'{name}_l{i}'); txts.append(ob)
        if i == len(PLAQUE_LINES) - 1:
            ob.data.align_x = 'LEFT'; ob.location.x = -W / 2 + 0.16
            root['last'] = (W / 2 - 0.16, y)
            # the blank, never-completed space (faint guide line)
            ln = box(name + '_blank', (0.62, 0.008, 0.003), (W / 2 - 0.5, y - sz * 0.42, 0.081), mat=engr); ln.parent = root
            root['blank'] = (W / 2 - 0.5, y)
        y -= sz * 1.18 + 0.012
    root['lines'] = [t.name for t in txts]
    return root


# ---------------------------------------------------------------- park / surroundings
def gh_grounds(r_plaza=34.0, size=900.0, lawn=True, modern=True, old=False):
    paving = tex_mat('gh_paving', 'rectangular_paving', 0.35, tint=(0.80, 0.62, 0.50)) if os.path.exists(f'{A}/tex/rectangular_paving_Diffuse.jpg') else principled_mat('gh_paving', (0.4, 0.33, 0.28), 0.8)
    if old:
        dm = tex_mat('gh_dirt', 'raked_dirt', 0.22, tint=(0.80, 0.68, 0.55))
        gm = tex_mat('gh_lawn', 'sparse_grass', 0.18, tint=(0.70, 0.78, 0.45), sat=1.2)
        gr = plane('gh_ground', size, size, (0, 0, -0.06), mat=gm)
        yd = cyl('gh_yard', r_plaza + 8, 0.04, (0, 0, -0.04), mat=dm, verts=128)
        _disp(yd, 3.0, 0.0, 1, 2)
        return [gr, yd] + gh_trees()
    pz = cyl('gh_plaza', r_plaza, 0.06, (0, 0, -0.03), mat=paving, verts=128)
    gm = tex_mat('gh_lawn', 'sparse_grass', 0.18, tint=(0.62, 0.82, 0.40), sat=1.5) if os.path.exists(f'{A}/tex/sparse_grass_Diffuse.jpg') else principled_mat('gh_lawn', (0.08, 0.12, 0.04), 0.9)
    gr = plane('gh_ground', size, size, (0, 0, -0.06), mat=gm)
    out = [pz, gr]
    if modern:
        # low red-brick kerb ring + hedges
        kerb = lathe('gh_kerb', [(r_plaza, 0), (r_plaza + 0.35, 0), (r_plaza + 0.35, 0.45), (r_plaza, 0.45), (r_plaza, 0)], 160,
                     principled_mat('gh_kerbm', (0.30, 0.14, 0.10), 0.8), cap_bot=False)
        hm = hedge_mat()
        hedge = lathe('gh_hedge', [(r_plaza + 0.5, 0), (r_plaza + 1.6, 0), (r_plaza + 1.6, 0.9), (r_plaza + 0.5, 0.9), (r_plaza + 0.5, 0)], 160, hm, cap_bot=False)
        _disp(hedge, 0.35, 0.30, 3, 3)
        out += [kerb, hedge]
        out += gh_lamps(r_plaza - 1.2)
        out += gh_trees()
        try:
            out.append(city(seed=5, rmin=230, rmax=1500, n=900, night=False, exclude_box=(-220, 220, -220, 220)))
        except Exception as e: print('city fail', e)
    return out


def gh_lamps(r, n=16, h=4.2):
    pm = principled_mat('lamp_post', (0.015, 0.015, 0.016), 0.45, 0.6)
    gl = principled_mat('lamp_glass', (0.9, 0.86, 0.75), 0.3, 0.0, emit=(1.0, 0.85, 0.6), es=0.0)
    obs = []
    import bmesh
    for i in range(n):
        a = math.tau * (i + 0.5) / n
        if min(abs(math.degrees(a) - d) % 360 for d in (90, 270)) < 14: continue   # keep stair feet clear
        x, y = r * math.cos(a), r * math.sin(a)
        obs.append(cyl(f'lp_b{i}', 0.16, 0.5, (x, y, 0.25), pm, 12))
        obs.append(cyl(f'lp_p{i}', 0.06, h, (x, y, h / 2), pm, 10))
        obs.append(box(f'lp_l{i}', (0.32, 0.32, 0.45), (x, y, h + 0.22), gl, 0.01))
        obs.append(cyl(f'lp_c{i}', 0.24, 0.08, (x, y, h + 0.48), pm, 4))
    return obs


def gh_trees(spots=None, seed=7):
    """instanced mango trees (Sketchfab CC-BY) on the lawn ring around the plaza"""
    p = f'{A}/sf/tree/scene.gltf'
    if not os.path.exists(p): return []
    root = import_gltf(p, name='treeA')
    meshes = [o for o in kids(root) if o.type == 'MESH']
    rnd = random.Random(seed)
    if spots is None:
        spots = []
        for i in range(26):
            a = math.tau * i / 26 + rnd.uniform(-0.08, 0.08)
            if min(abs((math.degrees(a) - d + 180) % 360 - 180) for d in (90, 270, 0, 180)) < 9: continue
            rr = rnd.uniform(40, 48); spots.append((rr * math.cos(a), rr * math.sin(a)))
        for i in range(110):
            a = rnd.uniform(0, math.tau); rr = rnd.uniform(58, 220); spots.append((rr * math.cos(a), rr * math.sin(a)))
    out = []
    for k, (x, y) in enumerate(spots):
        sc = rnd.uniform(1.15, 1.6)
        piv = link(bpy.data.objects.new(f'tr{k}', None)); piv.location = (x, y, -0.05); piv.rotation_euler = (0, 0, rnd.uniform(0, math.tau)); piv.scale = (sc, sc, sc * rnd.uniform(0.9, 1.15))
        for m in meshes:
            o = m.copy(); o.parent = piv; o.matrix_parent_inverse.identity(); o.matrix_basis = m.matrix_world.copy(); link(o)
        out.append(piv)
    for o in kids(root): o.hide_render = True; o.hide_viewport = True
    return out



# ---------------------------------------------------------------- shot helpers (reel61)
def add_clip(m, vname='clipz', above=True, axis='Z'):
    """make the material transparent above (or below) a world-z threshold held in a Value node named vname"""
    nt = m.node_tree; out = [n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'][0]
    src = out.inputs['Surface'].links[0].from_socket
    geo = nt.nodes.new('ShaderNodeNewGeometry'); sep = nt.nodes.new('ShaderNodeSeparateXYZ'); nt.links.new(geo.outputs['Position'], sep.inputs[0])
    v = nt.nodes.get(vname) or nt.nodes.new('ShaderNodeValue'); v.name = vname; v.outputs[0].default_value = 1000.0
    cmp = nt.nodes.new('ShaderNodeMath'); cmp.operation = 'GREATER_THAN' if above else 'LESS_THAN'
    nt.links.new(sep.outputs[axis], cmp.inputs[0]); nt.links.new(v.outputs[0], cmp.inputs[1])
    tr = nt.nodes.new('ShaderNodeBsdfTransparent'); mx = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(cmp.outputs[0], mx.inputs[0]); nt.links.new(src, mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs['Surface'])
    return m


def grain_mat(name='grain'):
    """heap of rice/wheat grains: fine voronoi bump + colour jitter"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeNewGeometry')          # world-space so grain size is independent of object scale (~7 mm)
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=140.0); nt.l.new(tc.outputs['Position'], vo.inputs['Vector'])
    vo.feature = 'F1'
    vo2 = nt.new('ShaderNodeTexVoronoi', i_Scale=140.0); nt.l.new(tc.outputs['Position'], vo2.inputs['Vector']); vo2.feature = 'DISTANCE_TO_EDGE'
    cr = nt.new('ShaderNodeValToRGB'); nt.l.new(vo.outputs['Color'], cr.inputs[0])
    cr.color_ramp.elements[0].color = (0.26, 0.15, 0.05, 1); cr.color_ramp.elements[1].color = (0.46, 0.31, 0.12, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.55)
    nt.l.new(cr.outputs[0], p.inputs['Base Color'])
    mr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.18, i_3=0.0, i_4=1.0); nt.l.new(vo2.outputs['Distance'], mr.inputs[0])
    bp = nt.new('ShaderNodeBump', i_Strength=0.9, i_Distance=0.004); nt.ln(mr, bp, 0, 'Height')
    nz = nt.new('ShaderNodeTexNoise', i_Scale=1.6, i_Detail=5.0, i_Roughness=0.6); nt.l.new(tc.outputs['Position'], nz.inputs['Vector'])   # slump ripples
    bp2 = nt.new('ShaderNodeBump', i_Strength=0.35, i_Distance=0.08); nt.ln(nz, bp2, 0, 'Height'); nt.ln(bp2, bp, 0, 'Normal')
    nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    m['smart_done'] = 1
    return m


def grain_heap(name, r, h, loc=(0, 0, 0), half=None, mat=None, seg=96):
    """conical heap (slightly rounded). half: None | 'xneg' (only x<0 half + flat section cap)"""
    prof = []
    for i in range(25):
        u = i / 24.0; rr = r * u
        z = h * (1 - u ** 1.25) * (1 - 0.08 * (1 - u) ** 6)
        prof.append((max(rr, 0.001), z))
    prof.append((r, 0.0))
    a0, a1 = (0.0, math.tau) if half is None else (math.pi / 2, 3 * math.pi / 2)
    ob = lathe(name, prof, seg, mat or grain_mat(), cap_bot=False, a0=a0, a1=a1)
    ob.location = Vector(loc)
    if half:
        me = bpy.data.meshes.new(name + '_cap')
        vs = [(0.0, -rr, z) for rr, z in prof] + [(0.0, rr, z) for rr, z in reversed(prof)]
        me.from_pydata(vs, [], [list(range(len(vs)))]); me.update()
        cap = link(bpy.data.objects.new(name + '_cap', me)); cap.data.materials.append(mat or bpy.data.materials.get('grain') or grain_mat()); cap.parent = ob
    _disp(ob, 1.5, h * 0.03, 2, 5)
    return ob


def worker(name, loc, face=0.0, pose='carry', sack=True, cloth=((0.86, 0.83, 0.74), (0.80, 0.74, 0.62)), scale=1.0):
    root = servitor(name, loc, face, pose, scale, cloth[0], cloth[1], wet=False, flat=True)
    if sack and os.path.exists(f'{A}/sf/sack/scene.gltf'):
        src = bpy.data.objects.get('SACKSRC')
        if src is None:
            src = import_gltf(f'{A}/sf/sack/scene.gltf', name='SACKSRC')
            for o in kids(src): o.hide_render = True
        sk = link(bpy.data.objects.new(name + '_sack', None))
        for m in kids(src):
            o = m.copy(); o.parent = sk; o.matrix_parent_inverse.identity(); o.matrix_basis = src.matrix_world.inverted() @ m.matrix_world; o.hide_render = False; link(o)
        sk.parent = root; sk.location = (0.0, 0.0, 3.52); sk.rotation_euler = (math.radians(90), 0, 0); sk.scale = (2.3, 2.3, 1.9)
        root['sack'] = sk.name
    return root


def door_mask(m, doors, w=1.7, h=2.7, r0=None, r1=None):
    """shader cut-out of arched doorways (no booleans): transparent inside the door prism"""
    r0 = GH['R0'] - 4.2 if r0 is None else r0; r1 = GH['R0'] + 0.6 if r1 is None else r1
    nt = m.node_tree; L = nt.links; N = nt.nodes.new
    out = [n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'][0]
    src = out.inputs['Surface'].links[0].from_socket
    tc = N('ShaderNodeTexCoord')
    def M(op, a, b=None, v=None):
        n = N('ShaderNodeMath'); n.operation = op
        (L.new(a, n.inputs[0]) if not isinstance(a, (int, float)) else n.inputs[0].__setattr__('default_value', a))
        if b is not None: (L.new(b, n.inputs[1]) if not isinstance(b, (int, float)) else n.inputs[1].__setattr__('default_value', b))
        return n.outputs[0]
    acc = None
    for az in doors:
        vr = N('ShaderNodeVectorRotate'); vr.rotation_type = 'Z_AXIS'; vr.inputs['Angle'].default_value = math.radians(-az)
        L.new(tc.outputs['Object'], vr.inputs['Vector'])
        sp = N('ShaderNodeSeparateXYZ'); L.new(vr.outputs[0], sp.inputs[0])
        x, y, z = sp.outputs['X'], sp.outputs['Y'], sp.outputs['Z']
        ay = M('ABSOLUTE', y)
        c1 = M('LESS_THAN', ay, w / 2)
        c2 = M('GREATER_THAN', x, r0); c3 = M('LESS_THAN', x, r1)
        # arch top: PL + h - w/2 + sqrt((w/2)^2 - y^2)
        y2 = M('MULTIPLY', y, y); q = M('SUBTRACT', (w / 2) ** 2, y2); q = M('MAXIMUM', q, 0.0); q = M('SQRT', q)
        top = M('ADD', q, GH['PL'] + h - w / 2)
        c4 = M('LESS_THAN', z, top); c5 = M('GREATER_THAN', z, GH['PL'] - 0.02)
        c = M('MULTIPLY', M('MULTIPLY', c1, c2), M('MULTIPLY', M('MULTIPLY', c3, c4), c5))
        acc = c if acc is None else M('MAXIMUM', acc, c)
    tr = N('ShaderNodeBsdfTransparent'); mx = N('ShaderNodeMixShader')
    L.new(acc, mx.inputs[0]); L.new(src, mx.inputs[1]); L.new(tr.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], out.inputs['Surface'])


def gh_door_tunnel(az, mat, w=1.7, h=2.7, name='dtun'):
    """inward-facing arched reveal through the wall thickness + threshold"""
    pr = [(-w / 2, 0.0), (w / 2, 0.0)] + [(w / 2 * math.cos(math.pi * k / 12), h - w / 2 + w / 2 * math.sin(math.pi * k / 12)) for k in range(13)]
    n = len(pr); verts = []
    for r in (GH['R0'] - 3.75, GH['R0'] + 0.05):
        for x, z in pr: verts.append((r, x, z + GH['PL']))
    faces = []
    for i in range(n):
        j = (i + 1) % n; faces.append((n + i, n + j, j, i))
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
    ob = link(bpy.data.objects.new(name, me)); ob.rotation_euler = (0, 0, math.radians(az)); ob.data.materials.append(mat)
    r0, r1 = GH['R0'] - 3.9, GH['R0'] + 1.62
    th = box(name + '_th', (r1 - r0, w + 0.02, GH['PL']), ((r0 + r1) / 2, 0, GH['PL'] / 2 - 0.005), mat)
    th.parent = ob; th.matrix_parent_inverse.identity()
    return ob


def hedge_mat(name='hedge'):
    """clipped ficus/duranta hedge: leafy voronoi clumps, colour variation, deep bump"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=9.0); nt.l.new(tc.outputs['Object'], vo.inputs['Vector'])
    no = nt.new('ShaderNodeTexNoise', i_Scale=1.2, i_Detail=4.0); nt.l.new(tc.outputs['Object'], no.inputs['Vector'])
    cr = nt.new('ShaderNodeValToRGB'); nt.l.new(vo.outputs['Distance'], cr.inputs[0])
    cr.color_ramp.elements[0].color = (0.10, 0.20, 0.04, 1); cr.color_ramp.elements[1].color = (0.015, 0.035, 0.01, 1)
    cr.color_ramp.elements[1].position = 0.75
    mx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); nt.l.new(no.outputs['Fac'], mx.inputs[0])
    nt.l.new(cr.outputs[0], mx.inputs[6]); mx.inputs[7].default_value = (0.75, 0.9, 0.55, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.6); nt.l.new(mx.outputs[2], p.inputs['Base Color'])
    p.inputs['Subsurface Weight'].default_value = 0.15
    bp = nt.new('ShaderNodeBump', i_Strength=1.0, i_Distance=0.06); nt.l.new(vo.outputs['Distance'], bp.inputs['Height']); nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    m['smart_done'] = 1
    return m


def brick_course_mat(name='gh_brick'):
    """unplastered surkhi brickwork under construction: photoscan bricks + visible horizontal courses + fresh mortar smears"""
    m = tex_mat(name, 'brick_wall_006', 0.9, tint=(0.62, 0.40, 0.31), sat=0.75)
    nt = m.node_tree; N = nt.nodes.new; L = nt.links
    p = [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'][0]
    src = p.inputs['Base Color'].links[0].from_socket
    tc = N('ShaderNodeTexCoord')
    wv = N('ShaderNodeTexWave'); wv.wave_type = 'BANDS'; wv.bands_direction = 'Z'; wv.inputs['Scale'].default_value = 0.9
    wv.inputs['Distortion'].default_value = 0.6; wv.inputs['Detail'].default_value = 1.0
    L.new(tc.outputs['Object'], wv.inputs['Vector'])
    mr = N('ShaderNodeMapRange'); mr.inputs[1].default_value = 0.0; mr.inputs[2].default_value = 0.05; mr.inputs[3].default_value = 0.55; mr.inputs[4].default_value = 1.0
    L.new(wv.outputs['Fac'], mr.inputs[0])
    mix = N('ShaderNodeMix'); mix.data_type = 'RGBA'; L.new(mr.outputs[0], mix.inputs[0])
    mix.inputs[6].default_value = (0.52, 0.42, 0.34, 1); L.new(src, mix.inputs[7])        # mortar bed joints (lime) every course
    no = N('ShaderNodeTexNoise'); no.inputs['Scale'].default_value = 0.4; L.new(tc.outputs['Object'], no.inputs['Vector'])
    mx2 = N('ShaderNodeMix'); mx2.data_type = 'RGBA'; mx2.blend_type = 'MULTIPLY'; L.new(no.outputs['Fac'], mx2.inputs[0])
    L.new(mix.outputs[2], mx2.inputs[6]); mx2.inputs[7].default_value = (0.80, 0.72, 0.66, 1)
    L.new(mx2.outputs[2], p.inputs['Base Color'])
    m['smart_done'] = 1
    return m

# ======================================================================= reel61 production shots A (S01-S09)
SERIF = f'{A}/fonts/serif.ttf'
SERIF_I = f'{A}/fonts/hand.ttf'


def gh_day(hdri='kloofendal_48d_partly_cloudy_puresky', sel=24, saz=120, sk=5.5, scol=(1.0, 0.86, 0.68), hstr=1.0, old=False, haze=(0.80, 0.80, 0.82), hk=1 / 900.0, **kw):
    world_hdri(hdri, hstr, math.radians(saz))
    sn = sun(sel, saz, sk, scol, 1.2)
    G = build_golghar(**kw)
    G['grounds'] = gh_grounds(old=old)
    for mn in ('town', 'gh_lawn', 'gh_dirt'):
        if mn in bpy.data.materials: add_haze(bpy.data.materials[mn], haze, hk)
    setv('townlit', 0.0)
    G['sun'] = sn
    return G


def clear_trees(pts, rad):
    dels = [o.name for o in bpy.data.objects if o.name.startswith('tr') and o.type == 'EMPTY'
            and min((Vector((o.location.x, o.location.y)) - Vector((p[0], p[1]))).length for p in pts) < rad]
    for nm in dels:
        o = bpy.data.objects[nm]
        for k_ in list(o.children): bpy.data.objects.remove(k_)
        bpy.data.objects.remove(o)


def prop(name, key, loc=(0, 0, 0), rot=(0, 0, 0), sc=1.0, ground=True, col=None):
    """import a Sketchfab prop, scale, rotate (deg), drop its lowest point onto loc.z"""
    root = import_gltf(f'{A}/sf/{key}/scene.gltf', name=name)
    root.scale = (sc, sc, sc); root.rotation_euler = Euler([math.radians(a) for a in rot])
    bpy.context.view_layer.update()
    if ground:
        vs = world_verts(kids(root))
        if len(vs):
            zmin = float(vs[:, 2].min()); cx = float(vs[:, 0].mean()); cy = float(vs[:, 1].mean())
            root.location = Vector(loc) + Vector((-cx, -cy, -zmin))
    else:
        root.location = Vector(loc)
    if col: recolor(root, col)
    return root


def inst(root, name, loc, rz=0.0, sc=1.0):
    """linked duplicate of an imported prop hierarchy"""
    piv = link(bpy.data.objects.new(name, None)); piv.location = Vector(loc); piv.rotation_euler = (0, 0, math.radians(rz)); piv.scale = (sc,) * 3
    inv = root.matrix_world.inverted()
    for m in kids(root):
        o = m.copy(); o.parent = piv; o.matrix_parent_inverse.identity(); o.matrix_basis = root.matrix_basis @ (inv @ m.matrix_world); link(o)
    return piv


def plq():
    P = bpy.data.objects['plaque']; bpy.context.view_layer.update()
    return P, P.matrix_world.copy()


def plq_pt(M, x, y, d=0.0):
    return M @ Vector((x, y, 0.09 + d))


def parchment_mat(name='parch'):
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    n = nt.new('ShaderNodeTexNoise', i_Scale=6.0, i_Detail=8.0, i_Roughness=0.6); nt.l.new(tc.outputs['Object'], n.inputs['Vector'])
    cr = nt.new('ShaderNodeValToRGB'); nt.l.new(n.outputs['Fac'], cr.inputs[0])
    cr.color_ramp.elements[0].color = (0.50, 0.38, 0.22, 1); cr.color_ramp.elements[1].color = (0.82, 0.72, 0.52, 1)
    cr.color_ramp.elements[0].position = 0.3; cr.color_ramp.elements[1].position = 0.62
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.85); nt.l.new(cr.outputs[0], p.inputs['Base Color'])
    p.inputs['Subsurface Weight'].default_value = 0.1
    bp = nt.new('ShaderNodeBump', i_Strength=0.15, i_Distance=0.002); nt.l.new(n.outputs['Fac'], bp.inputs['Height']); nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    m['smart_done'] = 1
    return m


def ink_text(s, loc, size, rotz=0.0, mat=None, font=SERIF_I, name='ink', align='LEFT', parent=None):
    cu = bpy.data.curves.new(name, 'FONT'); cu.body = s; cu.size = size; cu.align_x = align
    if os.path.exists(font): cu.font = bpy.data.fonts.load(font, check_existing=True)
    cu.extrude = 0.00005
    ob = link(bpy.data.objects.new(name, cu)); ob.location = Vector(loc); ob.rotation_euler = (0, 0, math.radians(rotz))
    ob.data.materials.append(mat or principled_mat('ink', (0.02, 0.015, 0.012), 0.35))
    if parent: ob.parent = parent
    return ob


def room(w=7.0, d=6.0, h=3.6, floor_z=0.0, window=True):
    """simple 18th-c. company office: lime walls, slate floor, deep window"""
    wm = tex_mat('room_wall', 'clay_plaster', 0.5, tint=(0.80, 0.72, 0.60))
    fm = tex_mat('room_floor', 'slate_floor', 0.8, tint=(0.55, 0.50, 0.46))
    out = [plane('rfloor', w, d, (0, 0, floor_z), mat=fm)]
    out.append(box('rwall_b', (w, 0.3, h), (0, d / 2, h / 2), wm))
    out.append(box('rwall_l', (0.3, d, h), (-w / 2, 0, h / 2), wm))
    out.append(box('rwall_r', (0.3, d, h), (w / 2, 0, h / 2), wm))
    out.append(box('rceil', (w, d, 0.2), (0, 0, h + 0.1), wm))
    if window:
        # opening in back wall (two boxes around a gap)
        bpy.data.objects.remove(out[1])
        out[1] = box('rwall_b1', (w / 2 - 0.7, 0.3, h), (-(w / 4 + 0.35), d / 2, h / 2), wm)
        out.append(box('rwall_b2', (w / 2 - 0.7, 0.3, h), ((w / 4 + 0.35), d / 2, h / 2), wm))
        out.append(box('rwall_b3', (1.4, 0.3, 1.0), (0, d / 2, 0.5), wm))
        out.append(box('rwall_b4', (1.4, 0.3, 0.8), (0, d / 2, h - 0.4), wm))
        wd = tex_mat('rwin_wood', 'wood_table_worn', 1.2, tint=(0.5, 0.38, 0.28))
        for x in (-0.35, 0.35): out.append(box(f'rbar{x}', (0.05, 0.08, 1.8), (x, d / 2, 1.9), wd))
        out.append(box('rbarh', (1.4, 0.08, 0.05), (0, d / 2, 1.9), wd))
    return out


def tabletop(w=1.9, d=1.0, z=0.76, loc=(0, 0)):
    wd = tex_mat('table_wood', 'wood_table_worn', 1.6, tint=(0.62, 0.46, 0.34))
    t = box('table', (w, d, 0.05), (loc[0], loc[1], z - 0.025), wd, 0.005)
    legs = [box(f'tleg{i}', (0.07, 0.07, z - 0.05), (loc[0] + sx * (w / 2 - 0.08), loc[1] + sy * (d / 2 - 0.08), (z - 0.05) / 2), wd)
            for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))]
    return t


# ---------------------------------------------------------------- S01 hook: dawn low-angle push on Golghar

# ======================================================================= reel63: Vijay Diwas 1971 — shared 3D environment
import bmesh
HDRI_SUN = {'belfast_sunset_puresky': 37.8, 'kloofendal_48d_partly_cloudy_puresky': 34.2, 'kloofendal_misty_morning_puresky': 42.5,
            'kloppenheim_02_puresky': 35.6, 'qwantani_dawn_puresky': 34.6, 'qwantani_dusk_2_puresky': 37.8,
            'qwantani_moonrise_puresky': 36.0, 'qwantani_sunset_puresky': 36.0, 'rogland_clear_night': -11.2,
            'satara_night': 43.2, 'syferfontein_1d_clear_puresky': 36.0}
OLIVE = (0.060, 0.068, 0.026)        # Indian Army 1971 olive drab (linear)
OLIVE_TEX = (0.16, 0.18, 0.07)       # multiplier for desaturated textures
SAND = (0.62, 0.45, 0.28)


def sky(name='qwantani_sunset_puresky', sun_az=-100.0, strength=1.0, tint=None, cam=None, stars=0.0):
    """HDRI rotated so that its sun sits at world azimuth sun_az (deg, 0=+X, 90=+Y)"""
    rot = (180.0 - HDRI_SUN[name]) - sun_az
    w = world_hdri(name, strength, math.radians(rot), tint=tint, cam=cam, stars=stars)
    w.cycles.sampling_method = 'MANUAL'; w.cycles.sample_map_resolution = 2048
    return w


def mats_of(root):
    out = []
    for o in kids(root):
        for ms in getattr(o, 'material_slots', []):
            if ms.material and ms.material not in out: out.append(ms.material)
    return out


def _principled(m):
    if not m.use_nodes: return None
    ps = [n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED']
    return ps[0] if ps else None


def army_paint(root, col=OLIVE, texcol=OLIVE_TEX, rough=0.62, dark=(), keep=(), kind='army', prefix='veh_'):
    """repaint a Sketchfab vehicle in olive drab; texture detail kept as luminance; `dark` name parts -> rubber/steel tracks"""
    seen = {}
    for o in kids(root):
        for ms in getattr(o, 'material_slots', []):
            m = ms.material
            if not m: continue
            if m.name in seen: ms.material = seen[m.name]; continue
            nm = m.copy(); nm.name = prefix + m.name; seen[m.name] = nm; ms.material = nm
            p = _principled(nm)
            if p is None: continue
            nt = NT(nm); bc = p.inputs['Base Color']
            k = m.name.lower()
            if any(d in k for d in keep): nm['sk'] = kind; continue
            if any(d in k for d in dark):
                tgt = (0.035, 0.032, 0.03); tt = (0.10, 0.095, 0.09); r_ = 0.75; met = 0.35
            else:
                tgt = col; tt = texcol; r_ = rough; met = 0.0
            if bc.links:
                src = bc.links[0].from_socket
                hs = nt.new('ShaderNodeHueSaturation', i_Saturation=0.0, i_Value=1.0); nt.l.new(src, hs.inputs['Color'])
                gm = nt.new('ShaderNodeGamma', i_Gamma=0.55); nt.l.new(hs.outputs[0], gm.inputs[0])
                mx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(gm.outputs[0], mx.inputs[6]); mx.inputs[7].default_value = (*tt, 1)
                nt.l.new(mx.outputs[2], bc)
            else:
                bc.default_value = (*tgt, 1)
            for l_ in list(p.inputs['Metallic'].links): nt.l.remove(l_)
            p.inputs['Metallic'].default_value = met
            if not p.inputs['Roughness'].links: p.inputs['Roughness'].default_value = r_
            p.inputs['Coat Weight'].default_value = 0.0
            nm['sk'] = kind
    return list(seen.values())


def camo_paint(root, c1=(0.045, 0.072, 0.032), c2=(0.115, 0.12, 0.125), under=(0.40, 0.42, 0.43), scale=0.18, rough=0.45, keep=(), prefix='jet_', nolum=('paint',)):
    """IAF-style two-tone disruptive camouflage (dark green / dark sea grey) on top, light grey underside, procedural, object space"""
    seen = {}
    for o in kids(root):
        for ms in getattr(o, 'material_slots', []):
            m = ms.material
            if not m: continue
            if m.name in seen: ms.material = seen[m.name]; continue
            nm = m.copy(); nm.name = prefix + m.name; seen[m.name] = nm; ms.material = nm
            p = _principled(nm)
            if p is None: continue
            k = m.name.lower()
            if any(d in k for d in keep): nm['sk'] = 'metal'; continue
            nt = NT(nm); bc = p.inputs['Base Color']
            lum = None
            if bc.links and not any(d in k for d in nolum):
                hs = nt.new('ShaderNodeHueSaturation', i_Saturation=0.0); nt.l.new(bc.links[0].from_socket, hs.inputs['Color'])
                gm = nt.new('ShaderNodeGamma', i_Gamma=0.35); nt.l.new(hs.outputs[0], gm.inputs[0]); lum = gm.outputs[0]
            elif not bc.links:
                c = bc.default_value
                if 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2] < 0.03:   # canopy / tyres / black details stay dark
                    nm['sk'] = 'metal'; continue
            tc = nt.new('ShaderNodeTexCoord'); geo = nt.new('ShaderNodeNewGeometry')
            nz = nt.new('ShaderNodeTexNoise', i_Scale=scale, i_Detail=2.0, i_Roughness=0.45)
            nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
            th = nt.new('ShaderNodeMapRange', i_1=0.49, i_2=0.51); nt.l.new(nz.outputs['Fac'], th.inputs[0])
            cm = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(th, cm); cm.inputs[6].default_value = (*c1, 1); cm.inputs[7].default_value = (*c2, 1)
            sz = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Normal'], sz.inputs[0])
            ud = nt.new('ShaderNodeMapRange', i_1=-0.25, i_2=0.05); nt.l.new(sz.outputs['Z'], ud.inputs[0])
            um = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(ud, um); um.inputs[6].default_value = (*under, 1); nt.l.new(cm.outputs[2], um.inputs[7])
            out = um.outputs[2]
            if lum is not None:
                mm = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(out, mm.inputs[6]); nt.l.new(lum, mm.inputs[7]); out = mm.outputs[2]
            for l_ in list(bc.links): nt.l.remove(l_)
            nt.l.new(out, bc)
            for inp in ('Metallic', 'Roughness'):
                for l_ in list(p.inputs[inp].links): nt.l.remove(l_)
            p.inputs['Metallic'].default_value = 0.0; p.inputs['Roughness'].default_value = rough
            p.inputs['Specular IOR Level'].default_value = 0.4
            nm['sk'] = 'painted'
    return list(seen.values())


def navy_paint(root, col=(0.20, 0.22, 0.235), hull_dark=(0.05, 0.03, 0.025), prefix='nav_'):
    """Indian Navy haze grey; boot-top / waterline dark"""
    seen = {}
    for o in kids(root):
        for ms in getattr(o, 'material_slots', []):
            m = ms.material
            if not m: continue
            if m.name in seen: ms.material = seen[m.name]; continue
            nm = m.copy(); nm.name = prefix + m.name; seen[m.name] = nm; ms.material = nm
            p = _principled(nm)
            if p is None: continue
            nt = NT(nm); bc = p.inputs['Base Color']
            tc = nt.new('ShaderNodeTexCoord'); sz = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sz.inputs[0])
            wl = nt.new('ShaderNodeMapRange', i_1=0.12, i_2=0.125); nt.l.new(sz.outputs['Z'], wl.inputs[0])
            mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(wl, mx); mx.inputs[6].default_value = (*hull_dark, 1); mx.inputs[7].default_value = (*col, 1)
            out = mx.outputs[2]
            if bc.links:
                hs = nt.new('ShaderNodeHueSaturation', i_Saturation=0.0); nt.l.new(bc.links[0].from_socket, hs.inputs['Color'])
                gm = nt.new('ShaderNodeGamma', i_Gamma=0.4); nt.l.new(hs.outputs[0], gm.inputs[0])
                mm = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(out, mm.inputs[6]); nt.l.new(gm.outputs[0], mm.inputs[7]); out = mm.outputs[2]
                for l_ in list(bc.links): nt.l.remove(l_)
            nt.l.new(out, bc)
            p.inputs['Roughness'].default_value = 0.5; p.inputs['Metallic'].default_value = 0.15
            nm['sk'] = 'metal'
    return list(seen.values())


def vehicle(key, name, loc=(0, 0, 0), yaw=0.0, sc=1.0, paint='army', **kw):
    """import vehicle, yaw in deg around Z (applied on root), grounded; returns root"""
    root = prop(name, key, loc=loc, rot=(0, 0, yaw), sc=sc)
    if paint == 'army': army_paint(root, **kw)
    elif paint == 'camo': camo_paint(root, **kw)
    elif paint == 'navy': navy_paint(root, **kw)
    return root


def decal_text(txt, loc, rot, size, col=(0.8, 0.78, 0.7), font='Cinzel[wght].ttf', name='decal', extrude=0.002, parent=None, align='CENTER'):
    cu = bpy.data.curves.new(name, 'FONT'); cu.body = txt; cu.size = size; cu.extrude = extrude
    cu.align_x = align; cu.align_y = 'CENTER'
    try: cu.font = bpy.data.fonts.load(f'{A}/fonts/{font}', check_existing=True)
    except Exception: pass
    ob = link(bpy.data.objects.new(name, cu)); ob.location = Vector(loc); ob.rotation_euler = Euler([math.radians(a) for a in rot])
    m = principled_mat(name + '_paint', col, rough=0.7); m['sk'] = 'army'; ob.data.materials.append(m)
    if parent: ob.parent = parent; ob.matrix_parent_inverse = parent.matrix_world.inverted()
    return ob


def ray_place(ob, origin, direction, offset=0.004, align=True, only=None, maxd=30.0):
    """drop a decal object onto the first surface hit along direction (world)"""
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    hit, loc, nrm, idx, hob, mw = S.ray_cast(dg, Vector(origin), Vector(direction).normalized(), distance=maxd)
    if not hit: return False
    if only is not None and hob.original.name not in only: return False
    ob.location = loc + nrm * offset
    if align: ob.rotation_euler = nrm.to_track_quat('Z', 'Y').to_euler()
    return True


def roundel(name, r=0.45, cols=((1.0, 0.33, 0.02), (0.85, 0.85, 0.82), (0.03, 0.30, 0.05))):
    """IAF roundel: saffron / white / green concentric discs, flat at origin facing +Z"""
    root = link(bpy.data.objects.new(name, None))
    for i, (rr, c) in enumerate(zip((1.0, 0.66, 0.33), cols)):
        bpy.ops.mesh.primitive_circle_add(vertices=48, radius=r * rr, fill_type='NGON', location=(0, 0, 0.0008 * i))
        d = bpy.context.active_object; d.name = f'{name}_{i}'
        m = principled_mat(f'{name}_m{i}', c, rough=0.55); m['sk'] = 'painted'; d.data.materials.append(m)
        d.parent = root
    return root


def place_roundel(name, origin, direction, r=0.45, only=None):
    ro = roundel(name, r)
    if not ray_place(ro, origin, direction, offset=0.006, only=only):
        for c in ro.children: c.hide_render = True
    return ro


# ---------------------------------------------------------------- soldiers (rigged generic man, olive uniform, helmet, rifle)
SERV_POSES.update({
    'attention': {'LeftArm': (0.08, 0, -1), 'LeftForeArm': (0.03, 0.05, -1), 'RightArm': (-0.08, 0, -1), 'RightForeArm': (-0.03, 0.05, -1)},
    'rifle_order': {'LeftArm': (0.08, 0, -1), 'LeftForeArm': (0.03, 0.05, -1), 'RightArm': (-0.12, -0.05, -1), 'RightForeArm': (-0.05, -0.2, -1)},
    'aim': {'Spine': (0, -0.15, 1), 'LeftArm': (0.15, -0.95, -0.15), 'LeftForeArm': (-0.05, -1, 0.1), 'RightArm': (-0.3, -0.55, -0.6), 'RightForeArm': (0.2, -0.9, 0.3), 'Head': (0, -0.25, 1)},
    'binocs': {'LeftArm': (0.25, -0.5, -0.5), 'LeftForeArm': (-0.25, -0.35, 0.9), 'RightArm': (-0.25, -0.5, -0.5), 'RightForeArm': (0.25, -0.35, 0.9)},
    'salute': {'LeftArm': (0.08, 0, -1), 'LeftForeArm': (0.03, 0.05, -1), 'RightArm': (-0.95, -0.1, 0.15), 'RightForeArm': (0.55, -0.25, 0.8)},
    'kneel': {'LeftArm': (0.15, -0.95, -0.15), 'LeftForeArm': (-0.05, -1, 0.1), 'RightArm': (-0.3, -0.55, -0.6), 'RightForeArm': (0.2, -0.9, 0.3),
              'LeftUpLeg': (0.1, -1, -0.05), 'LeftLeg': (0.0, 0.05, -1), 'RightUpLeg': (-0.1, 0.1, -1), 'RightLeg': (-0.05, 1, -0.1)},
})
HELMET_MAT = None


def helmet_mesh(name, r=0.145):
    """1960s Indian Army steel helmet (Mk-II-like dome with flared rim) with hessian net texture"""
    global HELMET_MAT
    if HELMET_MAT is None:
        HELMET_MAT, nt = mat_new('helmet_net')
        tc = nt.new('ShaderNodeTexCoord'); vo = nt.new('ShaderNodeTexVoronoi', i_Scale=95.0); vo.feature = 'DISTANCE_TO_EDGE'
        nt.l.new(tc.outputs['Object'], vo.inputs['Vector'])
        mr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.06); nt.l.new(vo.outputs['Distance'], mr.inputs[0])
        mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(mr, mx); mx.inputs[6].default_value = (0.11, 0.10, 0.05, 1); mx.inputs[7].default_value = (0.045, 0.05, 0.022, 1)
        p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.85); nt.l.new(mx.outputs[2], p.inputs['Base Color'])
        bp = nt.new('ShaderNodeBump', i_Strength=0.5); nt.ln(mr, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
        o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
        HELMET_MAT['sk'] = 'army'
    prof = [(0.0, r * 0.82), (r * 0.35, r * 0.78), (r * 0.65, r * 0.62), (r * 0.88, r * 0.35), (r * 0.98, r * 0.08), (r * 1.0, 0.0), (r * 1.18, -r * 0.08), (r * 1.2, -r * 0.1)]
    ob = lathe(name, prof, seg=40, mat=HELMET_MAT, cap_bot=False)
    return ob


def bone_world(arm, bname, tail=True):
    for pb in arm.pose.bones:
        if pb.name.split('_')[0] == bname:
            return arm.matrix_world @ (pb.tail if tail else pb.head)
    return None


SLR_SRC = None


def inst_local(root, name):
    """linked duplicate ignoring the source root's location/rotation (keeps its scale)"""
    piv = link(bpy.data.objects.new(name, None))
    inv = root.matrix_world.inverted(); sc = Matrix.Diagonal((*root.scale, 1.0))
    for m in kids(root):
        o = m.copy(); o.parent = piv; o.matrix_parent_inverse.identity(); o.matrix_basis = sc @ (inv @ m.matrix_world); link(o); o.hide_render = False
    return piv


JAWAN_SRC = {}
JAWAN_SC = 0.875            # 2.0-unit model -> 1.75 m
# per-pose arm rotations (deg): shoulder (rx, ry, rz) about pivot, elbow bend (rx, ry, rz) about elbow; for the +X (left-of-model) arm, mirrored for -X
JAWAN_POSES = {
    'attention': ((0, 82, 0), (0, 0, 0)),
    'rifle_order': ((0, 80, 0), (0, 0, 0)),
    'relaxed': ((6, 76, 0), (-14, 0, 0)),
    'aim': ((0, 18, -70), (0, 0, -55)),
    'binocs': ((0, 50, -55), (0, -10, -115)),
}


def _rotm(deg):
    return Euler([math.radians(a) for a in deg], 'XYZ').to_matrix()


def _sstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0); return t * t * (3 - 2 * t)


def _jawan_deform(co, pose):
    """linear-blend 2-bone arm skinning in model space (Z up, faces -Y, T-pose arms along +-X)"""
    R1d, R2d = JAWAN_POSES[pose]
    out = co.copy()
    for side in (1, -1):
        xs = co[:, 0] * side
        w1 = _sstep(xs, 0.15, 0.27) * _sstep(co[:, 2], 0.42, 0.52)
        w2 = _sstep(xs, 0.44, 0.53) * w1
        m = w1 > 1e-4
        if not m.any(): continue
        mir = np.diag([side, 1, 1])
        # mirror rotations for the other arm: flip y/z rotation sign
        r1 = (R1d[0], R1d[1] * side, R1d[2] * side); r2 = (R2d[0], R2d[1] * side, R2d[2] * side)
        R1 = np.array(_rotm(r1)); R2 = np.array(_rotm(r2))
        P1 = np.array([0.19 * side, 0.09, 0.59]); P2 = np.array([0.485 * side, 0.09, 0.59])
        c = co[m]
        a1 = (c - P1) @ R1.T + P1                      # whole arm rotated at shoulder
        P2r = (P2 - P1) @ R1.T + P1
        a2 = (a1 - P2r) @ (R1 @ R2 @ R1.T).T + P2r     # forearm additionally bent at (rotated) elbow
        wa = w1[m][:, None]; wb = (w2[m] / np.maximum(w1[m], 1e-6))[:, None]
        arm = a1 * (1 - wb) + a2 * wb
        out[m] = c * (1 - wa) + arm * wa
    return out


def jawan_src(pose):
    if pose in JAWAN_SRC: return JAWAN_SRC[pose]
    root = import_gltf(f'{A}/sf/soldier/scene.gltf', name='jsrc_' + pose)
    bpy.context.view_layer.update()
    for o in kids(root):
        if o.type != 'MESH': continue
        M = np.array(o.matrix_world); Mi = np.linalg.inv(M)
        n = len(o.data.vertices); co = np.zeros(n * 3); o.data.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        w = co @ M[:3, :3].T + M[:3, 3]
        w = _jawan_deform(w, pose)
        l = w @ Mi[:3, :3].T + Mi[:3, 3]
        o.data = o.data.copy(); o.data.vertices.foreach_set('co', l.ravel().astype(np.float32)); o.data.update()
        for ms in o.material_slots:
            if ms.material: ms.material['sk'] = 'prop'
    root.scale = (JAWAN_SC,) * 3
    root.location = (0, 0, JAWAN_SC * 1.0)          # feet (z=-1) on ground
    bpy.context.view_layer.update()
    for o in kids(root): o.hide_render = True
    JAWAN_SRC[pose] = root
    return root


def _slr_src():
    global SLR_SRC
    if SLR_SRC is None:
        SLR_SRC = import_gltf(f'{A}/sf/slr/scene.gltf', name='slr_src')
        army_paint(SLR_SRC, col=(0.03, 0.026, 0.02), texcol=(0.12, 0.10, 0.07), rough=0.5, kind='prop', prefix='slr_')
        SLR_SRC.scale = (1.0,) * 3
        bpy.context.view_layer.update()
        vs = world_verts(kids(SLR_SRC)); ext = vs.max(0) - vs.min(0)
        s = 1.14 / max(ext); SLR_SRC.scale = (s,) * 3
        bpy.context.view_layer.update()
        vs = world_verts(kids(SLR_SRC)); SLR_SRC['ctr'] = list((vs.min(0) + vs.max(0)) / 2)
        for o in kids(SLR_SRC): o.hide_render = True
    return SLR_SRC


def rifle(name, loc, rot):
    """SLR (muzzle along local +Y, top +Z) with its centre at loc, euler rot (deg)"""
    src = _slr_src()
    g = inst_local(src, name)
    piv = link(bpy.data.objects.new(name + '_piv', None))
    c = Vector(src['ctr']) - src.location
    g.parent = piv; g.location = -c
    piv.location = Vector(loc); piv.rotation_euler = Euler([math.radians(a) for a in rot])
    return piv


def soldier(name, loc, face_deg=0.0, pose='attention', scale=1.0, rifle_on=True, helmet=False):
    """Indian Army jawan (olive uniform, peaked cap, lanyard). face_deg = world heading he faces (0=+X, 90=+Y)."""
    src = jawan_src(pose)
    g = inst_local(src, name)
    g.location = Vector(loc) + Vector((0, 0, JAWAN_SC * scale)); g.rotation_euler = (0, 0, math.radians(face_deg + 90.0)); g.scale = (scale,) * 3
    fr = math.radians(face_deg)
    fwd = Vector((math.cos(fr), math.sin(fr), 0)); rgt = Vector((math.sin(fr), -math.cos(fr), 0))
    if helmet:
        h = helmet_mesh(name + '_helm', r=0.125 * scale)
        h.location = Vector(loc) + Vector((0, 0, 1.70 * scale)) + fwd * 0.0
    if rifle_on:
        if pose in ('attention', 'rifle_order'):
            # order arms: butt by the right boot, muzzle up past the shoulder
            p = Vector(loc) + rgt * (0.33 * scale) + fwd * 0.06 + Vector((0, 0, 0.60 * scale))
            rifle(name + '_slr', p, (90, 0, face_deg + 90 + 180))
        elif pose == 'aim':
            p = Vector(loc) + fwd * 0.45 * scale + rgt * 0.08 + Vector((0, 0, 1.42 * scale))
            rifle(name + '_slr', p, (0, 0, face_deg - 90))
    return g


# ---------------------------------------------------------------- volumetric fire / smoke / flashes
def _m(nt, op, a, b=None, c=None, **kw):
    n = nt.new('ShaderNodeMath', operation=op, **kw)
    for i, v in enumerate((a, b, c)):
        if v is None: continue
        if isinstance(v, (int, float)): n.inputs[i].default_value = v
        else: nt.l.new(v, n.inputs[i])
    return n.outputs[0]


def _mr(nt, v, a, b, c=0.0, d=1.0):
    n = nt.new('ShaderNodeMapRange', i_1=a, i_2=b, i_3=c, i_4=d); nt.l.new(v, n.inputs[0]); return n.outputs[0]


def _vol_coords(nt, name, rise, wk):
    """object coords rising with time; returns (p, x, y, z, t, w)"""
    tv = nt.new('ShaderNodeValue', name=name + '_t'); tv.outputs[0].default_value = 0.0
    tc = nt.new('ShaderNodeTexCoord'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sp.inputs[0])
    cm = nt.new('ShaderNodeCombineXYZ'); nt.l.new(_m(nt, 'MULTIPLY', tv.outputs[0], -rise), cm.inputs[2])
    ad = nt.new('ShaderNodeVectorMath', operation='ADD'); nt.l.new(tc.outputs['Object'], ad.inputs[0]); nt.ln(cm, ad, 0, 1)
    return ad.outputs[0], sp.outputs[0], sp.outputs[1], sp.outputs[2], tv.outputs[0], _m(nt, 'MULTIPLY', tv.outputs[0], wk)


def _warp_xy(nt, p, w, x, y, scale, amt, seed):
    """domain-warp the radial coordinates with a low-frequency noise so plume edges billow"""
    nz = nt.new('ShaderNodeTexNoise', i_Scale=scale, i_Detail=3.0, i_Roughness=0.55); nz.noise_dimensions = '4D'
    nt.l.new(p, nz.inputs['Vector']); nt.l.new(_m(nt, 'ADD', w, seed + 13.0), nz.inputs['W'])
    sc = nt.new('ShaderNodeSeparateColor'); nt.l.new(nz.outputs['Color'], sc.inputs[0])
    xw = _m(nt, 'ADD', x, _m(nt, 'MULTIPLY', _m(nt, 'SUBTRACT', sc.outputs[0], 0.5), amt * 2.0))
    yw = _m(nt, 'ADD', y, _m(nt, 'MULTIPLY', _m(nt, 'SUBTRACT', sc.outputs[1], 0.5), amt * 2.0))
    return xw, yw


def _noise4(nt, p, w, scale, detail=7.0, rough=0.6, dist=0.6, seed=0.0):
    nz = nt.new('ShaderNodeTexNoise', i_Scale=scale, i_Detail=detail, i_Roughness=rough, i_Distortion=dist); nz.noise_dimensions = '4D'
    nt.l.new(p, nz.inputs['Vector']); nt.l.new(_m(nt, 'ADD', w, seed), nz.inputs['W'])
    return nz.outputs['Fac']


def fire_mat(name, strength=12.0, dens=1.5, smoke=1.2, scale=3.2, rise=2.2, temp=(950.0, 2300.0), seed=0.0):
    """turbulent volumetric flame for a unit-cylinder domain (z -1..1); animate setv(name+'_t', seconds)"""
    m, nt = mat_new(name)
    p, x, y, z, t, w = _vol_coords(nt, name, rise, 0.9)
    n1 = _noise4(nt, p, w, scale, 8.0, 0.62, 0.9, seed)
    vs = nt.new('ShaderNodeVectorMath', operation='SCALE', i_Scale=2.3); nt.l.new(p, vs.inputs[0])
    n2 = _noise4(nt, vs.outputs[0], _m(nt, 'MULTIPLY', w, 1.6), scale, 5.0, 0.6, 0.4, seed + 7.0)
    n = _m(nt, 'ADD', _m(nt, 'MULTIPLY', n1, 0.7), _m(nt, 'MULTIPLY', n2, 0.3))
    fz = _mr(nt, z, -1.0, 1.0, 1.0, 0.0)                                       # 1 bottom -> 0 top
    x, y = _warp_xy(nt, p, w, x, y, 1.6, 0.9, seed)
    cxy = nt.new('ShaderNodeCombineXYZ'); nt.l.new(x, cxy.inputs[0]); nt.l.new(y, cxy.inputs[1])
    ln_ = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.ln(cxy, ln_)
    rad = _m(nt, 'DIVIDE', ln_.outputs['Value'], _m(nt, 'MULTIPLY_ADD', fz, 0.7, 0.3))
    fr = _mr(nt, rad, 1.0, 0.25)
    nn = _mr(nt, n, 0.38, 0.66)
    field = _m(nt, 'MULTIPLY', _m(nt, 'ADD', _m(nt, 'MULTIPLY', nn, 0.75), _m(nt, 'MULTIPLY', fz, 0.6)), fr)
    F = _mr(nt, field, 0.55, 1.1)
    es = _m(nt, 'MULTIPLY', _m(nt, 'POWER', F, 1.5), strength)
    tp = _mr(nt, F, 0.0, 1.0, temp[0], temp[1])
    Sm = _m(nt, 'MULTIPLY', _m(nt, 'MULTIPLY', _mr(nt, nn, 0.45, 0.8), fr), _m(nt, 'MULTIPLY', _mr(nt, z, -0.2, 0.5, 0.0, 1.0), _mr(nt, z, 0.6, 0.98)))
    dd = _m(nt, 'ADD', _m(nt, 'MULTIPLY', Sm, smoke), _m(nt, 'MULTIPLY', F, dens))
    pv = nt.new('ShaderNodeVolumePrincipled'); pv.inputs['Color'].default_value = (0.02, 0.018, 0.016, 1); pv.inputs['Absorption Color'].default_value = (0, 0, 0, 1)
    pv.inputs['Blackbody Intensity'].default_value = 0.0
    nt.l.new(dd, pv.inputs['Density'])
    bb = nt.new('ShaderNodeBlackbody'); nt.l.new(tp, bb.inputs[0])
    nt.ln(bb, pv, 0, 'Emission Color'); nt.l.new(es, pv.inputs['Emission Strength'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.l.new(pv.outputs[0], o.inputs['Volume'])
    return m


def smoke_mat(name, dens=2.5, col=(0.03, 0.028, 0.026), scale=2.6, rise=0.5, seed=0.0, glow=0.0, glow_col=(1.0, 0.38, 0.1), lo=0.40, hi=0.68, cone=0.3):
    """billowing smoke column widening with height for a unit cylinder (z -1..1); optional fire-lit base glow.
    animate: setv(name+'_t', seconds), density multiplier setv(name+'_d', v)"""
    m, nt = mat_new(name)
    p, x, y, z, t, w = _vol_coords(nt, name, rise, 0.12)
    n1 = _noise4(nt, p, w, scale, 6.0, 0.6, 0.7, seed)
    vs = nt.new('ShaderNodeVectorMath', operation='SCALE', i_Scale=3.1); nt.l.new(p, vs.inputs[0])
    n2 = _noise4(nt, vs.outputs[0], w, scale, 4.0, 0.55, 0.3, seed + 3.0)
    n = _m(nt, 'ADD', _m(nt, 'MULTIPLY', n1, 0.75), _m(nt, 'MULTIPLY', n2, 0.25))
    zn = _mr(nt, z, -1.0, 1.0, 0.0, 1.0)
    x, y = _warp_xy(nt, p, w, x, y, 1.3, 0.75, seed + 5.0)
    cxy = nt.new('ShaderNodeCombineXYZ'); nt.l.new(x, cxy.inputs[0]); nt.l.new(y, cxy.inputs[1])
    ln_ = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.ln(cxy, ln_)
    rad = _m(nt, 'DIVIDE', ln_.outputs['Value'], _m(nt, 'MULTIPLY_ADD', zn, 1.0 - cone, cone))
    fr = _mr(nt, rad, 1.0, 0.35)
    lo_e = _m(nt, 'SUBTRACT', lo, _m(nt, 'MULTIPLY', _m(nt, 'POWER', _m(nt, 'SUBTRACT', 1.0, zn), 3.0), 0.16))
    d0n = nt.new('ShaderNodeMapRange', i_2=hi); nt.l.new(n, d0n.inputs[0]); nt.l.new(lo_e, d0n.inputs[1]); d0 = d0n.outputs[0]
    top = _m(nt, 'POWER', _mr(nt, zn, 1.0, 0.5), 1.6); bot = _m(nt, 'POWER', _mr(nt, zn, 0.0, 0.06), 1.5)
    sh = _m(nt, 'MULTIPLY', _m(nt, 'MULTIPLY', d0, fr), _m(nt, 'MULTIPLY', top, bot))
    dv = nt.new('ShaderNodeValue', name=name + '_d'); dv.outputs[0].default_value = dens
    dd = _m(nt, 'MULTIPLY', sh, dv.outputs[0])
    pv = nt.new('ShaderNodeVolumePrincipled'); pv.inputs['Color'].default_value = (*col, 1); pv.inputs['Absorption Color'].default_value = (0, 0, 0, 1)
    nt.l.new(dd, pv.inputs['Density'])
    if glow > 0:
        g = _m(nt, 'MULTIPLY', _m(nt, 'POWER', _mr(nt, zn, 0.35, 0.0), 2.0), glow)
        nt.l.new(_m(nt, 'MULTIPLY', g, sh), pv.inputs['Emission Strength']); pv.inputs['Emission Color'].default_value = (*glow_col, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.l.new(pv.outputs[0], o.inputs['Volume'])
    return m


def vol_cyl(name, loc, r, h, mat, verts=24, tilt=(0, 0, 0)):
    """unit-cylinder volume domain scaled to radius r, height h; base at loc"""
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=1.0, depth=2.0, location=(0, 0, 0))
    ob = bpy.context.active_object; ob.name = name
    ob.scale = (r, r, h / 2.0); ob.rotation_euler = tilt
    ob.location = Vector(loc) + Euler(tilt).to_matrix() @ Vector((0, 0, h / 2.0))      # base stays anchored at loc when tilted
    ob.data.materials.append(mat); ob.visible_shadow = True
    return ob


def fire(name, loc, r=1.0, h=3.0, strength=10.0, smoke_h=0.0, smoke_r=None, smoke_dens=2.5, seed=0.0, light=1500.0, lcol=(1.0, 0.45, 0.12), tilt=(0, 0, 0), rise=2.2, glow=3.0, cone=0.12, smoke_tilt=None):
    """flame volume + optional smoke column + flickering point light. returns dict for anim(fire_tick)."""
    fm = fire_mat('NOEM_fire_' + name, strength=strength, seed=seed, rise=rise)
    fo = vol_cyl('fire_' + name, loc, r, h, fm, tilt=tilt)
    d = {'f': fm.name, 'obj': fo, 'seed': seed}
    if smoke_h > 0:
        sr = smoke_r or r * 2.2
        sm = smoke_mat('smk_' + name, dens=smoke_dens, seed=seed + 3.0, glow=0.0, rise=0.35, cone=cone)
        so = vol_cyl('smoke_' + name, Vector(loc) + Vector((0, 0, h * 0.5)), sr, smoke_h, sm, tilt=smoke_tilt if smoke_tilt is not None else tilt)
        d['s'] = sm.name; d['sobj'] = so
    if light > 0:
        L = point('L_' + name, Vector(loc) + Vector((0, 0, h * 0.4)), light, lcol, r=r * 0.8)
        d['L'] = L; d['Lw'] = light
    return d


def fire_tick(d, f, fps=25.0):
    t = f / fps
    setv(d['f'] + '_t', t + d['seed'])
    if 's' in d: setv(d['s'] + '_t', t + d['seed'])
    if 'L' in d:
        fl = 0.78 + 0.14 * math.sin(t * 13.1 + d['seed'] * 7) + 0.08 * math.sin(t * 29.3 + d['seed'] * 3)
        d['L'].data.energy = d['Lw'] * fl


def flash(name, loc, r=0.6, col=(1.0, 0.62, 0.25), strength=60.0):
    """muzzle / explosion flash: emissive noisy sphere + light; animate with flash_set(d, k)"""
    m, nt = mat_new('NOEM_flash_' + name)
    tc = nt.new('ShaderNodeTexCoord'); nz = nt.new('ShaderNodeTexNoise', i_Scale=3.0, i_Detail=4.0)
    nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    ln_ = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.l.new(tc.outputs['Object'], ln_.inputs[0])
    mr = nt.new('ShaderNodeMapRange', i_1=1.0, i_2=0.0); nt.l.new(ln_.outputs['Value'], mr.inputs[0])
    mu = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(mr, mu); nt.l.new(nz.outputs['Fac'], mu.inputs[1])
    th = nt.new('ShaderNodeMapRange', i_1=0.18, i_2=0.55); nt.ln(mu, th)
    kv = nt.new('ShaderNodeValue', name='NOEM_flash_' + name + '_k'); kv.outputs[0].default_value = 0.0
    k2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=strength); nt.ln(kv, k2)
    k3 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(th, k3); nt.ln(k2, k3, 0, 1)
    pv = nt.new('ShaderNodeVolumePrincipled'); pv.inputs['Density'].default_value = 0.0
    pv.inputs['Emission Color'].default_value = (*col, 1); nt.ln(k3, pv, 0, 'Emission Strength')
    o = nt.new('ShaderNodeOutputMaterial'); nt.l.new(pv.outputs[0], o.inputs['Volume'])
    s = sph('flash_' + name, r, loc, m, 3)
    L = point('Lf_' + name, (0, 0, 0), 0.0, col, r=r * 0.5); L.parent = s
    return {'m': m.name, 'L': L, 'o': s}


def flash_set(d, k, w=40000.0):
    setv(d['m'] + '_k', k); d['L'].data.energy = w * k; d['o'].hide_render = k <= 0.001


# ---------------------------------------------------------------- terrain
def grid_mesh(name, size, n, hfun, loc=(0, 0, 0), mat=None):
    xs = np.linspace(-size / 2, size / 2, n)
    X, Y = np.meshgrid(xs, xs)
    Z = hfun(X + loc[0], Y + loc[1])
    vs = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    idx = np.arange(n * n).reshape(n, n)
    fa = np.stack([idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()], 1)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(vs)); me.vertices.foreach_set('co', vs.astype(np.float32).ravel())
    me.loops.add(fa.size); me.loops.foreach_set('vertex_index', fa.astype(np.int32).ravel())
    me.polygons.add(len(fa)); me.polygons.foreach_set('loop_start', (np.arange(len(fa)) * 4).astype(np.int32)); me.polygons.foreach_set('loop_total', np.full(len(fa), 4, np.int32))
    me.update(); me.validate()
    me.polygons.foreach_set('use_smooth', np.ones(len(fa), bool))
    ob = link(bpy.data.objects.new(name, me)); ob.location = (loc[0], loc[1], loc[2])
    if mat: me.materials.append(mat)
    return ob


def _vn(x, y, s, seed=0):
    """cheap smooth value-noise in numpy (sum of rotated sines)"""
    r = np.zeros_like(x, dtype=float)
    rng = np.random.RandomState(seed)
    for k in range(6):
        a = rng.uniform(0, math.pi); f = s * (1.7 ** k) * rng.uniform(0.8, 1.2); ph = rng.uniform(0, 6.28)
        r += np.sin((x * math.cos(a) + y * math.sin(a)) * f + ph) / (1.6 ** k)
    return r / 2.2


def dune_h(x, y, amp=6.0, wl=140.0, seed=3):
    """Thar-style transverse dunes: asymmetric ridges (gentle windward, steep slip face) + swell"""
    u = (x * 0.94 + y * 0.34) / wl + 0.35 * _vn(x, y, 1 / 220.0, seed)
    saw = np.mod(u, 1.0); ridge = np.where(saw < 0.78, saw / 0.78, (1.0 - saw) / 0.22)
    ridge = ridge ** 1.6
    sw = 0.5 + 0.5 * _vn(x, y, 1 / 400.0, seed + 1)
    return amp * ridge * (0.45 + 0.55 * sw) + 2.5 * _vn(x, y, 1 / 90.0, seed + 2)


def sand_mat(name='sand', tint=(1.0, 0.86, 0.68), scale=0.35, ripple=0.35):
    m = tex_mat(name, 'sand_01', scale=scale, tint=tint, rough_mul=1.1, nrm=0.8)
    nt = NT(m); p = _principled(m)
    tc = nt.new('ShaderNodeTexCoord')
    mp = nt.new('ShaderNodeMapping', i_Scale=(1.0, 3.2, 1.0)); nt.l.new(tc.outputs['Object'], mp.inputs['Vector'])
    wv = nt.new('ShaderNodeTexWave', i_Scale=1.6, i_Distortion=6.0, i_Detail=3.0); nt.ln(mp, wv)
    bp = nt.new('ShaderNodeBump', i_Strength=ripple, i_Distance=0.05); nt.ln(wv, bp, 1, 'Height')
    s = p.inputs['Normal'].links[0].from_socket if p.inputs['Normal'].links else None
    if s is not None: nt.l.new(s, bp.inputs['Normal'])
    nt.ln(bp, p, 0, 'Normal')
    m['sk'] = 'surface'
    return m


def desert(size=3000.0, n=300, amp=6.0, flat_r=0.0, flat_c=(0, 0), z=0.0, seed=3, mat=None):
    def hf(X, Y):
        h = dune_h(X, Y, amp=amp, seed=seed)
        if flat_r > 0:
            d = np.sqrt((X - flat_c[0]) ** 2 + (Y - flat_c[1]) ** 2)
            k = np.clip((d - flat_r) / (flat_r * 1.5), 0, 1); k = k * k * (3 - 2 * k)
            h = h * k + (1 - k) * (0.4 * _vn(X, Y, 1 / 25.0, seed + 5))
        return h
    ob = grid_mesh('desert', size, n, hf, (0, 0, z), mat or sand_mat())
    ob['hf'] = 1
    return ob, hf


def haze_mat_all(col, k, exclude=('NOEM', 'fire', 'smk', 'flash')):
    """distance haze (aerial perspective / fog) mixed into every opaque material"""
    for m in list(bpy.data.materials):
        if not m.use_nodes or any(e in m.name for e in exclude): continue
        try: add_haze(m, col, k)
        except Exception as e: print('haze skip', m.name, e)


def prop_fit(name, key, size, loc=(0, 0, 0), rot=(0, 0, 0), ground=True, axis=None):
    """import prop scaled so that its largest (or given axis) extent == size metres"""
    root = prop(name, key, loc=(0, 0, 0), rot=rot, sc=1.0, ground=False)
    bpy.context.view_layer.update()
    vs = world_verts(kids(root)); ext = vs.max(0) - vs.min(0)
    s = size / (ext[axis] if axis is not None else max(ext))
    root.scale = (s,) * 3; bpy.context.view_layer.update()
    vs = world_verts(kids(root))
    if ground:
        root.location = Vector(loc) + Vector((-(vs[:, 0].min() + vs[:, 0].max()) / 2, -(vs[:, 1].min() + vs[:, 1].max()) / 2, -vs[:, 2].min()))
    else:
        root.location = Vector(loc)
    return root


def reveal_mat(name, col=(0.01, 0.012, 0.03), rough=0.25, prog='prog', emit=0.0, ecol=None):
    """tube material visible only where curve param u < prog (ink being drawn, arrows growing)"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sp.inputs[0])
    pv = nt.new('ShaderNodeValue', name=prog); pv.outputs[0].default_value = 1.0
    lt = nt.new('ShaderNodeMath', operation='LESS_THAN'); nt.l.new(sp.outputs[0], lt.inputs[0]); nt.ln(pv, lt, 0, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=rough); p.inputs['Base Color'].default_value = (*col, 1)
    if emit > 0: p.inputs['Emission Color'].default_value = (*(ecol or col), 1); p.inputs['Emission Strength'].default_value = emit
    tr = nt.new('ShaderNodeBsdfTransparent')
    mx = nt.new('ShaderNodeMixShader'); nt.ln(lt, mx); nt.ln(tr, mx, 0, 1); nt.ln(p, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    m['smart_done'] = 1
    return m


def _resample(P, n):
    P = np.asarray(P, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])], 1)


def signature_pts(seed=1, n=600, w=0.066, h=0.0075):
    """procedural cursive scrawl (letter-like strokes: loops, humps, ascenders, descenders, slant, flourish), arc-length resampled"""
    rng = np.random.RandomState(seed)
    P = []; x = 0.0
    def add(xs, ys):
        nonlocal P
        P += list(zip(xs, ys))
    # capital: tall loop
    t = np.linspace(0, 2 * np.pi * 1.05, 70)
    add(x + h * 0.9 * (0.5 - 0.5 * np.cos(t)) * 0.8, h * (1.2 * np.sin(t / 2.1) * 2.0 - 0.1))
    x += h * 1.0
    kinds = ['e', 'n', 'l', 'o', 'n', 'g', 'e', 'l', 'a']
    rng.shuffle(kinds)
    for k in kinds[:7]:
        t = np.linspace(0, 1, 40)
        if k == 'e':
            add(x + h * 0.7 * t + h * 0.25 * np.sin(t * 2 * np.pi), h * 0.55 * (np.sin(t * np.pi) ** 0.8)); x += h * 0.75
        elif k == 'n':
            add(x + h * 1.1 * t, h * 0.6 * np.abs(np.sin(t * 2 * np.pi))); x += h * 1.1
        elif k == 'l':
            add(x + h * 0.6 * t + h * 0.3 * np.sin(t * 2 * np.pi), h * 1.9 * np.sin(t * np.pi) ** 1.5); x += h * 0.65
        elif k == 'o':
            add(x + h * 0.4 * (1 - np.cos(t * 2 * np.pi)) + h * 0.5 * t, h * 0.3 + h * 0.3 * np.sin(t * 2 * np.pi - np.pi / 2) * -1); x += h * 0.95
        elif k == 'g':
            add(x + h * 0.5 * t + h * 0.25 * np.sin(t * 2 * np.pi), -h * 1.5 * np.sin(t * np.pi) ** 1.3 + h * 0.3 * t); x += h * 0.6
        elif k == 'a':
            add(x + h * 0.8 * t, h * 0.5 * (1 - np.cos(t * 2 * np.pi)) * 0.6); x += h * 0.8
    P = np.array(P)
    P[:, 0] += 0.32 * P[:, 1]                   # right slant
    P[:, 0] *= w / max(P[:, 0].max(), 1e-6) * 0.92
    # flourish underline sweeping back left
    tt = np.linspace(0, 1, 60)
    ux = P[-1, 0] + (w * 0.05) * np.sin(tt * np.pi) - w * 0.95 * tt ** 1.3
    uy = P[-1, 1] * (1 - tt) - h * 0.9 * np.sin(tt * np.pi * 0.5) - h * 0.2 * tt
    P = np.vstack([P, np.stack([ux, uy], 1)])
    P += rng.normal(0, h * 0.01, P.shape)
    return [tuple(p) for p in _resample(P, n)]


def doc_mat(name, image):
    m, nt = mat_new(name)
    t = nt.new('ShaderNodeTexImage'); t.image = img(image)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.78); nt.ln(t, p, 0, 'Base Color')
    p.inputs['Subsurface Weight'].default_value = 0.05
    if 'Sheen Weight' in p.inputs: p.inputs['Sheen Weight'].default_value = 0.3
    tc = nt.new('ShaderNodeTexCoord'); nz = nt.new('ShaderNodeTexNoise', i_Scale=900.0, i_Detail=4.0); nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    bp = nt.new('ShaderNodeBump', i_Strength=0.08, i_Distance=0.0005); nt.ln(nz, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    m['smart_done'] = 1
    return m


DOC_W, DOC_H = 0.215, 0.329


def document(name='doc', loc=(0, 0, 0.761), rz=0.0, image='instrument.jpg'):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=24, y_subdivisions=36, size=1, location=(0, 0, 0))
    ob = bpy.context.active_object; ob.name = name
    ob.scale = (DOC_W, DOC_H, 1); bpy.ops.object.transform_apply(scale=True)
    for v in ob.data.vertices:   # gentle paper waviness / curl at the edges
        x, y = v.co.x / DOC_W, v.co.y / DOC_H
        v.co.z = 0.0012 * math.sin(x * 5.0 + 1.0) * math.cos(y * 3.0) + 0.002 * max(0.0, abs(x) * 2 - 0.85) ** 2 * 40
    ob.location = Vector(loc); ob.rotation_euler = (0, 0, math.radians(rz))
    ob.data.materials.append(doc_mat(name + '_m', f'{A}/gen/{image}'))
    for p in ob.data.polygons: p.use_smooth = True
    return ob


def doc_pt(doc, u, v, dz=0.0006):
    """paper uv (0..1, v up) -> world"""
    bpy.context.view_layer.update()
    return doc.matrix_world @ Vector(((u - 0.5) * DOC_W, (v - 0.5) * DOC_H, 0.0012 + dz))


def signature(doc, u0, v0, seed=1, prog='sigp', col=(0.012, 0.016, 0.05)):
    m = reveal_mat('ink_' + prog, col, rough=0.15, prog=prog)
    pts = signature_pts(seed)
    W3 = [doc_pt(doc, u0 + x / DOC_W, v0 + y / DOC_H) for x, y in pts]
    ob = curve_obj('sig_' + prog, W3, 0.00035, m, sides=6)
    return ob, W3


CROWD = []


def crowd_src(i, top, bot):
    """posed generic civilian baked to a static mesh (for cheap instancing)"""
    r = servitor(f'csrc{i}', (0, 0, 0), face_deg=-90.0, pose='stand', top_col=top, bot_col=bot, wet=False)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    root = link(bpy.data.objects.new(f'crowd_src{i}', None))
    for o in kids(r):
        if o.type != 'MESH' or o.hide_render: continue
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        so = link(bpy.data.objects.new(o.name + '_st', me)); so.matrix_world = o.matrix_world.copy(); so.parent = root
        so.matrix_parent_inverse = root.matrix_world.inverted()
        for ms in so.material_slots:
            if ms.material: ms.material['sk'] = 'prop'
    for o in kids(r): o.hide_render = True; o.hide_viewport = True
    for o in kids(root): o.hide_render = True
    return root


def crowd_ring(center=(0, 0), r0=14.0, r1=30.0, n=160, seed=3, gap=None, face=(0, 0)):
    """dense standing crowd in a ring, everyone facing `face`; gap=(a0,a1) deg kept clear"""
    rng = random.Random(seed)
    if not CROWD:
        cols = [((0.82, 0.80, 0.74), (0.80, 0.78, 0.72)), ((0.55, 0.62, 0.70), (0.12, 0.12, 0.13)), ((0.70, 0.64, 0.52), (0.20, 0.18, 0.16)),
                ((0.86, 0.85, 0.82), (0.35, 0.30, 0.26)), ((0.40, 0.42, 0.40), (0.78, 0.76, 0.70)), ((0.62, 0.40, 0.30), (0.15, 0.14, 0.14))]
        for i, (t, b) in enumerate(cols): CROWD.append(crowd_src(i, t, b))
    out = []
    for k in range(n):
        for _ in range(30):
            a = rng.uniform(0, 360)
            if gap and gap[0] <= a <= gap[1]: continue
            break
        rr = math.sqrt(rng.uniform(r0 * r0, r1 * r1))
        x = center[0] + rr * math.cos(math.radians(a)); y = center[1] + rr * math.sin(math.radians(a))
        hd = math.degrees(math.atan2(face[1] - y, face[0] - x)) + rng.uniform(-25, 25)
        g = inst_local(CROWD[k % len(CROWD)], f'cr{k}')
        g.location = (x, y, 0); g.rotation_euler = (0, 0, math.radians(hd + 90.0)); s = rng.uniform(0.93, 1.06); g.scale = (s,) * 3
        out.append(g)
    return out


TREE_SRC = None


def tree_ring(center=(0, 0), r0=60.0, r1=110.0, n=40, seed=5, sc=(1.6, 2.6)):
    global TREE_SRC
    rng = random.Random(seed)
    if TREE_SRC is None:
        TREE_SRC = prop('tree_src', 'tree', loc=(0, 0, 0), sc=1.0)
        for o in kids(TREE_SRC): o.hide_render = True
    for k in range(n):
        a = rng.uniform(0, math.tau); rr = rng.uniform(r0, r1)
        g = inst_local(TREE_SRC, f'tr{k}')
        g.location = (center[0] + rr * math.cos(a), center[1] + rr * math.sin(a), 0); g.rotation_euler = (0, 0, rng.uniform(0, 6.28))
        s = rng.uniform(*sc); g.scale = (s,) * 3


def maidan(size=900.0):
    m = tex_mat('maidan', 'sparse_grass', scale=0.35, tint=(0.80, 0.86, 0.52), rough_mul=1.1, sat=0.9)
    m['sk'] = 'surface'
    g = plane('maidan', size, size, (0, 0, 0), mat=m)
    return g


def surrender_set(signed=1, pen=True, people=True, crowd=True):
    """Ramna Race Course, 16 Dec 1971, 16:31: small wooden table, two chairs, the Instrument, guard of honour, crowd"""
    maidan()
    t = tabletop(w=1.25, d=0.72, z=0.76)
    doc = document('doc', loc=(0.12, -0.06, 0.761), rz=-4.0)
    sig = {}
    info = json.load(open(f'{A}/gen/instrument.json'))
    uL, vL = info['sigL'][0] + 0.03, 1 - info['sigL'][1]
    uR, vR = info['sigR'][0] + 0.03, 1 - info['sigR'][1]
    sig['R'] = signature(doc, uR, vR, seed=2, prog='sigR')
    if signed >= 2: sig['L'] = signature(doc, uL, vL, seed=5, prog='sigL')
    # second sheet + folder
    d2 = document('doc2', loc=(-0.33, 0.05, 0.7605), rz=9.0)
    fm = principled_mat('folder', (0.23, 0.17, 0.10), 0.6); box('folder', (0.26, 0.36, 0.004), (-0.36, 0.06, 0.758), fm)
    for i, x in enumerate((-0.32, 0.36)):
        ch = prop_fit(f'chair{i}', 'chair', 0.95, loc=(x, -0.62, 0), axis=2)
        ch.rotation_euler = (0, 0, math.radians(180 + (-6 if i else 5)))
    if people:
        # officers & staff standing behind the table (generic, out of focus)
        for i, (x, y) in enumerate(((-1.2, 0.9), (-0.4, 1.1), (0.5, 1.05), (1.3, 0.85), (2.1, 0.5), (-2.0, 0.6))):
            soldier(f'off{i}', (x, y, 0), face_deg=-90 + (x * -8), pose='attention' if i % 2 else 'relaxed', rifle_on=False)
        # guard of honour: two files lining the approach to the table, facing each other
        for side in (-1, 1):
            for k in range(11):
                soldier(f'goh{side}_{k}', (side * 2.6, -2.6 - k * 1.15, 0), face_deg=0 if side < 0 else 180, pose='rifle_order', rifle_on=True)
    if crowd:
        crowd_ring(center=(0, 1.0), r0=8.5, r1=30.0, n=520, gap=(245, 295), face=(0, 0))
        tree_ring(center=(0, 0), r0=48, r1=150, n=130)
    return doc, sig


def sun_at(elev, az, strength=4.0, col=(1, 1, 1), angle=1.0):
    """sun located at azimuth az (deg, 0=+X, 90=+Y — same convention as sky()) and elevation elev"""
    l = bpy.data.lights.new('Sun', 'SUN'); l.energy = strength; l.color = col; l.angle = math.radians(angle)
    o = link(bpy.data.objects.new('Sun', l))
    e, a = math.radians(elev), math.radians(az)
    pos = Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)))
    o.rotation_euler = (-pos).to_track_quat('-Z', 'Y').to_euler()
    return o


def ramna_light(az=100.0, elev=12.0, k=1.0):
    """16:31 December, Dacca: low golden sun, warm haze"""
    sky('qwantani_sunset_puresky', sun_az=az, strength=0.6 * k, tint=(1.0, 0.92, 0.80))
    sun_at(elev, az, 4.5 * k, (1.0, 0.68, 0.40), angle=1.0)


# ---------------------------------------------------------------- 3D war maps (globe from reel57/62 + Natural Earth IND-POV borders)
SA = None


def sa_rings(code, k=1):
    global SA
    if SA is None: SA = json.load(open(f'{A}/geo/sa.json'))
    rs = sorted(SA[code], key=lambda r: -len(r))
    return rs[:k]


def route_mat(name, col, st, prog='rprog'):
    """growing emissive line with a bright head (arrow / thrust)"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sep.inputs[0])
    pv = nt.new('ShaderNodeValue', name=prog); pv.outputs[0].default_value = 0.0
    lt = nt.new('ShaderNodeMath', operation='LESS_THAN'); nt.l.new(sep.outputs[0], lt.inputs[0]); nt.ln(pv, lt, 0, 1)
    d = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.ln(pv, d, 0, 0); nt.l.new(sep.outputs[0], d.inputs[1])
    hd = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.06, i_3=4.0, i_4=1.0); nt.ln(d, hd)
    sm = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=st); nt.ln(hd, sm)
    e = nt.new('ShaderNodeEmission', i_Color=(*col, 1)); nt.ln(sm, e, 0, 'Strength')
    tr = nt.new('ShaderNodeBsdfTransparent'); mx = nt.new('ShaderNodeMixShader'); nt.ln(lt, mx); nt.ln(tr, mx, 0, 1); nt.ln(e, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o); m.blend_method = 'BLEND'
    return m


def sa_outline(code, r=1.0042, bev=0.0011, col=(1.0, 0.25, 0.08), st=8.0, alpha='bgA', step=2, k=1):
    out = []
    mn = 'NOEM_out_' + alpha
    for i, ring in enumerate(sa_rings(code, k)):
        pts = [tuple(dirll(la, lo, r)) for lo, la in ring[::step]]
        out.append(curve_obj(f'out_{code}{i}', pts, bev, bpy.data.materials.get(mn) or glow_mat(mn, col, st, alpha), cyclic=True, sides=6))
    return out


def sa_fill(code, r=1.0030, col=(1.0, 0.1, 0.04), st=2.5, alpha='bgF', step=2):
    ring = sa_rings(code, 1)[0][::step]
    if ring[0] == ring[-1]: ring = ring[:-1]
    bm = bmesh.new(); vs = [bm.verts.new(tuple(dirll(la, lo, r))) for lo, la in ring]
    try:
        fc = bm.faces.new(vs); bmesh.ops.triangulate(bm, faces=[fc], quad_method='BEAUTY', ngon_method='EAR_CLIP')
    except Exception as e: print('fill fail', code, e)
    me = bpy.data.meshes.new('fill_' + code); bm.to_mesh(me); bm.free()
    ob = link(bpy.data.objects.new('fill_' + code, me)); mn = 'NOEM_fill_' + alpha
    ob.data.materials.append(bpy.data.materials.get(mn) or glow_mat(mn, col, st, alpha))
    return ob


def arc_pts(ll0, ll1, n=60, lift=0.006, r=1.004):
    a = dirll(*ll0).normalized(); b = dirll(*ll1).normalized()
    out = []
    for i in range(n):
        t = i / (n - 1); p = slerp(a, b, t).normalized()
        out.append(tuple(p * (r + lift * math.sin(math.pi * t))))
    return out


def path_pts(lls, n=80, r=1.0045):
    """smooth path through (lat,lon) waypoints on the sphere (Catmull-Rom in lat/lon)"""
    P = [Vector((la, lo, 0)) for la, lo in lls]
    P = [P[0]] + P + [P[-1]]
    out = []
    seg = len(P) - 3
    for s_ in range(seg):
        p0, p1, p2, p3 = P[s_:s_ + 4]
        for i in range(n // seg):
            t = i / (n // seg)
            q = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
            out.append(tuple(dirll(q.x, q.y, r)))
    out.append(tuple(dirll(lls[-1][0], lls[-1][1], r)))
    return out


def war_globe(sun_ll=(8, 62), energy=1.5, ibev=0.0009):
    G = build_globe(sun_ll=sun_ll, cloudk=0.0, india=True)
    G['clouds'].hide_render = True
    G['sun'].data.energy = energy; G['sun'].data.color = (1.0, 0.80, 0.62)
    soft_world((0.015, 0.02, 0.035), 1.0)
    india_outline(bev=ibev, col=(1.0, 0.86, 0.62), st=1.8, alpha='indoutA')
    setv('indoutA', 0.75)
    return G


def pin(name, la, lo, col=(1.0, 0.92, 0.8), r=0.0024, st=5.0, alpha=None):
    al = alpha or f'pinA_{name}'
    sph(f'pin_{name}', r, tuple(dirll(la, lo, 1.0055)), glow_mat(f'NOEM_pin_{name}', col, st, al), 2)
    return al


def ring_pulse(name, la, lo, r=0.01, col=(1.0, 0.3, 0.15), st=6.0):
    """flat glowing ring on the surface (radius animated via scale)"""
    n = dirll(la, lo, 1.0).normalized()
    pts = []
    t1 = n.orthogonal().normalized(); t2 = n.cross(t1)
    for i in range(64):
        a = math.tau * i / 64; pts.append(tuple(n * 1.005 + (t1 * math.cos(a) + t2 * math.sin(a)) * 1.0))
    ob = curve_obj('ring_' + name, pts, 0.0006 / r, glow_mat('NOEM_ring_' + name, col, st, 'ringA_' + name), cyclic=True, sides=6)
    # rebuild about the centre so scaling works: pivot = n*1.005
    me = ob.data
    for v in me.vertices: v.co = (v.co - n * 1.005)
    ob.location = n * 1.005; ob.scale = (r,) * 3
    return ob


def arrow_head(name, pts, size=0.006, col=(1.0, 0.62, 0.18), st=8.0, alpha='ahA'):
    """cone at the end of a path, pointing along it"""
    p1, p0 = Vector(pts[-1]), Vector(pts[-4])
    bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=size * 0.55, depth=size, location=(0, 0, 0))
    ob = bpy.context.active_object; ob.name = name
    d = (p1 - p0).normalized(); ob.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); ob.location = p1 + d * size * 0.3
    mn = 'NOEM_' + alpha; ob.data.materials.append(bpy.data.materials.get(mn) or glow_mat(mn, col, st, alpha))
    return ob


def tint_paint(root, mul=(0.80, 0.92, 0.55), sat=0.85, val=0.9, kind='army', prefix='tp_', dark=()):
    """keep the model's own PBR texture (weathering), shift it toward Indian olive drab"""
    seen = {}
    for o in kids(root):
        for ms in getattr(o, 'material_slots', []):
            m = ms.material
            if not m: continue
            if m.name in seen: ms.material = seen[m.name]; continue
            nm = m.copy(); nm.name = prefix + m.name; seen[m.name] = nm; ms.material = nm
            p = _principled(nm)
            if p is None: continue
            nt = NT(nm); bc = p.inputs['Base Color']
            if any(d in m.name.lower() for d in dark):
                for l_ in list(bc.links): nt.l.remove(l_)
                bc.default_value = (0.03, 0.028, 0.026, 1); nm['sk'] = kind; continue
            if bc.links:
                hs = nt.new('ShaderNodeHueSaturation', i_Saturation=sat, i_Value=val); nt.l.new(bc.links[0].from_socket, hs.inputs['Color'])
                mx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(hs.outputs[0], mx.inputs[6]); mx.inputs[7].default_value = (*mul, 1)
                nt.l.new(mx.outputs[2], bc)
            nm['sk'] = kind
    return list(seen.values())


def centurion(name='cent', loc=(0, 0, 0), yaw=0.0, sc=1.12, decals=True):
    """Centurion Mk.7 of 17 Poona Horse — 'FAMAGUSTA' JX 202. Returns (root, turret_pivot, barrel_objs). Gun/front along local -Y."""
    root = prop(name, 'cent', loc=(0, 0, 0), rot=(0, 0, 0), sc=sc, ground=True)
    tint_paint(root, mul=(0.78, 0.92, 0.52), dark=('tire',))
    bpy.context.view_layer.update()
    tur = link(bpy.data.objects.new(name + '_tur', None))
    tur.location = Vector((0.0, 0.37 * sc, 1.62 * sc)) + root.location
    bpy.context.view_layer.update()
    barrel = []
    for o in kids(root):
        k = o.name.split('.')[0]
        if any(t in k for t in ('Aimer', 'Muzzle', 'Plane_Main')):
            mw = o.matrix_world.copy(); o.parent = tur; o.matrix_world = mw
            if k.startswith('Muzzle_') or k.startswith('Muzzle '): barrel.append(o)
    if decals:
        # white stencils: turret side name, hull side number
        bpy.context.view_layer.update()
        dt = decal_text('FAMAGUSTA', (0, 0, 0), (0, 0, 0), 0.22 * sc, col=(0.80, 0.78, 0.70), font='BarlowCondensed-Bold.ttf', name=name + '_fam', extrude=0.0)
        ray_place(dt, tur.location + Vector((2.5 * sc, -0.1 * sc, 0.25 * sc)), (-1, 0, 0), offset=0.006)
        dt.parent = tur; dt.matrix_parent_inverse = tur.matrix_world.inverted()
        dn = decal_text('JX 202', (0, 0, 0), (0, 0, 0), 0.18 * sc, col=(0.80, 0.78, 0.70), font='BarlowCondensed-Bold.ttf', name=name + '_jx', extrude=0.0)
        ray_place(dn, root.location + Vector((2.5 * sc, -1.9 * sc, 1.05 * sc)), (-1, 0, 0), offset=0.006)
        dn2 = decal_text('JX 202', (0, 0, 0), (0, 0, 0), 0.15 * sc, col=(0.80, 0.78, 0.70), font='BarlowCondensed-Bold.ttf', name=name + '_jx2', extrude=0.0)
        ray_place(dn2, root.location + Vector((0.55 * sc, -6.0 * sc, 1.05 * sc)), (0, 1, 0), offset=0.006)
        bpy.context.view_layer.update()
        for o_ in (dn, dn2): o_.parent = root; o_.matrix_parent_inverse = root.matrix_world.inverted()
    piv = link(bpy.data.objects.new(name + '_piv', None))
    bpy.context.view_layer.update()
    for o in [root, tur]: mw = o.matrix_world.copy(); o.parent = piv; o.matrix_world = mw
    piv.location = Vector(loc); piv.rotation_euler = (0, 0, math.radians(yaw))
    return piv, tur, barrel


def patton(name, loc, yaw=0.0, sc=0.87, col=(0.12, 0.11, 0.07)):
    root = vehicle('m48', name, loc, yaw=yaw, sc=sc, col=col, texcol=(col[0] * 2.4, col[1] * 2.4, col[2] * 2.4), dark=('29',))
    return root


def field_ground(size=1600.0, tint=(0.55, 0.50, 0.40)):
    """Punjab winter: ploughed/young-wheat fields — mud texture with green rows"""
    m = tex_mat('field', 'brown_mud_leaves_01', scale=0.3, tint=tint, rough_mul=1.0)
    nt = NT(m); p = _principled(m)
    tc = nt.new('ShaderNodeTexCoord')
    wv = nt.new('ShaderNodeTexWave', i_Scale=0.9, i_Distortion=2.5, i_Detail=2.0); wv.bands_direction = 'X'; nt.l.new(tc.outputs['Object'], wv.inputs['Vector'])
    rows = nt.new('ShaderNodeMapRange', i_1=0.55, i_2=0.85); nt.ln(wv, rows, 1, 0)
    nz = nt.new('ShaderNodeTexNoise', i_Scale=0.02, i_Detail=2.0); nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    pf = nt.new('ShaderNodeMapRange', i_1=0.45, i_2=0.55); nt.ln(nz, pf)
    k = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(rows, k); nt.ln(pf, k, 0, 1)
    src = p.inputs['Base Color'].links[0].from_socket
    k2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.28); nt.ln(k, k2)
    mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(k2, mx); nt.l.new(src, mx.inputs[6]); mx.inputs[7].default_value = (0.13, 0.15, 0.07, 1)
    nt.l.new(mx.outputs[2], p.inputs['Base Color'])
    m['sk'] = 'surface'
    g = grid_mesh('field', size, 120, lambda X, Y: 0.35 * _vn(X, Y, 1 / 60.0, 7), (0, 0, 0), m)
    return g


GRASS_SRC = None


def tufts(cx, cy, R, n, seed=2, sc=(0.8, 1.6), clear=()):
    """sarkanda / dry grass clumps scattered (instanced)"""
    global GRASS_SRC
    rng = random.Random(seed)
    if GRASS_SRC is None:
        GRASS_SRC = prop('grass_src', 'grass_medium_01', loc=(0, 0, 0), sc=1.0)
        tint_paint(GRASS_SRC, mul=(0.95, 0.85, 0.55), sat=0.7, val=1.0, kind='prop', prefix='gr_')
        for o in kids(GRASS_SRC): o.hide_render = True
    k = 0
    while k < n:
        x = cx + rng.uniform(-R, R); y = cy + rng.uniform(-R, R)
        if any((x - a) ** 2 + (y - b) ** 2 < r * r for a, b, r in clear): continue
        g = inst_local(GRASS_SRC, f'tuft{k}'); g.location = (x, y, 0); g.rotation_euler = (0, 0, rng.uniform(0, 6.28)); s = rng.uniform(*sc); g.scale = (s,) * 3
        k += 1


def trees_scatter(cx, cy, R, n, seed=5, sc=(1.4, 2.4), clear_r=0.0):
    global TREE_SRC
    rng = random.Random(seed)
    if TREE_SRC is None:
        TREE_SRC = prop('tree_src', 'tree', loc=(0, 0, 0), sc=1.0)
        for o in kids(TREE_SRC): o.hide_render = True
    k = 0
    while k < n:
        x = cx + rng.uniform(-R, R); y = cy + rng.uniform(-R, R)
        if math.hypot(x - cx, y - cy) < clear_r: continue
        if abs(x) < 48 and y < 230: continue
        if math.hypot(x, y) < 40: continue
        g = inst_local(TREE_SRC, f'trs{k}'); g.location = (x, y, 0); g.rotation_euler = (0, 0, rng.uniform(0, 6.28)); s = rng.uniform(*sc); g.scale = (s,) * 3
        k += 1


def muzzle_tip(barrel, d):
    bpy.context.view_layer.update()
    vs = world_verts(barrel); k = vs @ np.array(d[:3]); i = int(np.argmax(k))
    return Vector(vs[i])


def fog_box(name, center, size, dens=0.02, col=(0.85, 0.86, 0.88), aniso=0.3, top_fade=True):
    """low-lying volumetric fog (density fades with height)"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Generated'], sp.inputs[0])
    fz = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=1.0, i_3=1.0, i_4=0.0); nt.l.new(sp.outputs['Z'], fz.inputs[0])
    nz = nt.new('ShaderNodeTexNoise', i_Scale=4.0, i_Detail=3.0); nt.l.new(tc.outputs['Generated'], nz.inputs['Vector'])
    nm = nt.new('ShaderNodeMapRange', i_1=0.3, i_2=0.7, i_3=0.4, i_4=1.3); nt.ln(nz, nm)
    d1 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(fz, d1); nt.ln(nm, d1, 0, 1)
    dv = nt.new('ShaderNodeValue', name=name + '_d'); dv.outputs[0].default_value = dens
    d2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(d1, d2); nt.ln(dv, d2, 0, 1)
    vs = nt.new('ShaderNodeVolumeScatter', i_Anisotropy=aniso); vs.inputs['Color'].default_value = (*col, 1); nt.ln(d2, vs, 0, 'Density')
    o = nt.new('ShaderNodeOutputMaterial'); nt.l.new(vs.outputs[0], o.inputs['Volume'])
    b = box(name, size, center, m)
    b.visible_shadow = False
    return b


# ---------------------------------------------------------------- night airbase (S05)
def fin_flash(name, h=0.9, w=0.6, cols=((1.0, 0.33, 0.02), (0.85, 0.85, 0.82), (0.03, 0.30, 0.05))):
    """IAF tricolour fin flash: three vertical bands, flat at origin facing +Z (x = along fuselage)"""
    root = link(bpy.data.objects.new(name, None))
    for i, c in enumerate(cols):
        p = plane(f'{name}_{i}', w / 3, h, ((i - 1) * w / 3, 0, 0), mat=principled_mat(f'{name}_m{i}', c, 0.55))
        p.data.materials[0]['sk'] = 'painted'; p.parent = root
    return root


def iaf_jet(key, name, loc, yaw=0.0, sc=1.0, span=10.3, length=14.3, fin=(6.2, 2.9), wing=(3.4, 1.0)):
    """Hunter / Gnat in IAF camouflage with roundels + fin flash. Model nose along -Y (raw)."""
    root = prop(name, key, loc=(0, 0, 0), rot=(0, 0, 0), sc=sc)
    camo_paint(root, prefix=name + '_')
    bpy.context.view_layer.update()
    vs = world_verts(kids(root)); zt = vs[:, 2].max() + 1.0
    ex, ey = wing[0] * sc, wing[1] * sc
    only = {o.name for o in kids(root)}
    for sx in (-1, 1):
        place_roundel(f'{name}_rw{sx}', (sx * ex, ey, zt), (0, 0, -1), r=0.42 * sc, only=only)
    for sx in (-1, 1):
        place_roundel(f'{name}_rf{sx}', (sx * 3.0, 2.4 * sc, 1.5 * sc), (-sx, 0, 0), r=0.32 * sc, only=only)
        ff = fin_flash(f'{name}_ff{sx}', h=0.55 * sc, w=0.45 * sc)
        if not ray_place(ff, (sx * 3.0, fin[0] * sc, fin[1] * sc), (-sx, 0, 0), offset=0.008, only=only):
            for c in ff.children: c.hide_render = True
    piv = link(bpy.data.objects.new(name + '_piv', None))
    bpy.context.view_layer.update()
    for o in [root] + [bpy.data.objects[n] for n in bpy.data.objects.keys() if n.startswith(name + '_r') or n.startswith(name + '_ff')]:
        if o.parent is None:
            mw = o.matrix_world.copy(); o.parent = piv; o.matrix_world = mw
    piv.location = Vector(loc); piv.rotation_euler = (0, 0, math.radians(yaw))
    return piv


def beam_mat(name, col=(0.75, 0.85, 1.0), strength=1.2):
    """fake volumetric searchlight beam on a cone: brighter at the core and near the lamp, additive"""
    m, nt = mat_new(name)
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.5)
    tc = nt.new('ShaderNodeTexCoord'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Generated'], sp.inputs[0])
    core = _m(nt, 'POWER', _m(nt, 'SUBTRACT', 1.0, lw.outputs['Facing']), 2.5)
    along = _mr(nt, sp.outputs[2], 0.0, 1.0, 0.15, 1.0)        # cone tip (lamp) at z=1 after rotation
    k = _m(nt, 'MULTIPLY', core, along)
    nz = nt.new('ShaderNodeTexNoise', i_Scale=3.0, i_Detail=3.0); nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    k = _m(nt, 'MULTIPLY', k, _mr(nt, nz.outputs['Fac'], 0.3, 0.7, 0.6, 1.0))
    bv = nt.new('ShaderNodeValue', name=name + '_k'); bv.outputs[0].default_value = 1.0
    k = _m(nt, 'MULTIPLY', _m(nt, 'MULTIPLY', k, strength), bv.outputs[0])
    em = nt.new('ShaderNodeEmission'); em.inputs[0].default_value = (*col, 1); nt.l.new(k, em.inputs[1])
    tr = nt.new('ShaderNodeBsdfTransparent'); ad = nt.new('ShaderNodeAddShader'); nt.ln(em, ad, 0, 0); nt.ln(tr, ad, 0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(ad, o)
    m.blend_method = 'BLEND'; m['smart_done'] = 1
    return m


def beam(name, base, length=260.0, r_end=9.0, col=(0.75, 0.85, 1.0), strength=1.2):
    """cone with apex at the lamp, pointing +Z initially; returns pivot at the lamp (rotate pivot to aim)"""
    piv = link(bpy.data.objects.new(name + '_piv', None)); piv.location = Vector(base)
    bpy.ops.mesh.primitive_cone_add(vertices=40, radius1=r_end, radius2=0.35, depth=length, location=(0, 0, length / 2), end_fill_type='NOTHING')
    c = bpy.context.active_object; c.name = name
    c.data.materials.append(beam_mat(name + '_m', col, strength)); c.parent = piv
    c.visible_shadow = False; c.visible_diffuse = False; c.visible_glossy = False
    # generated z: 0 at wide end, 1 at lamp -> fine
    return piv


def aim(piv, az, el):
    """point a +Z object toward azimuth az (0=+X) and elevation el (deg)"""
    d = Vector((math.cos(math.radians(el)) * math.cos(math.radians(az)), math.cos(math.radians(el)) * math.sin(math.radians(az)), math.sin(math.radians(el))))
    piv.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()


def tracer_stream(name, base, az, el, n=10, spd=1.0, col=(1.0, 0.55, 0.15), st=40.0, seed=0):
    """AA tracer bullets: small glowing capsules flying along a slightly curving line; animate tracer_set"""
    rng = random.Random(seed)
    gm = glow_mat(name + '_m', col, st)
    obs = []
    for i in range(n):
        bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.22, depth=9.0, location=(0, 0, 0))
        o = bpy.context.active_object; o.name = f'{name}{i}'; o.data.materials.append(gm)
        o.visible_shadow = False; obs.append(o)
    return {'obs': obs, 'base': Vector(base), 'az': az, 'el': el, 'spd': spd, 'ph': rng.uniform(0, 1)}


def tracer_set(d, f, fps=25.0, burst=(0, 9999)):
    b = d['base']; n = len(d['obs'])
    for i, o in enumerate(d['obs']):
        t = (f / fps) * d['spd'] + i / n + d['ph']
        s = (t % 1.0); cyc = int(t)
        az = d['az'] + 6 * math.sin(cyc * 1.7 + i); el = d['el'] + 4 * math.cos(cyc * 2.3)
        dv = Vector((math.cos(math.radians(el)) * math.cos(math.radians(az)), math.cos(math.radians(el)) * math.sin(math.radians(az)), math.sin(math.radians(el))))
        dist = s * 900.0
        o.location = b + dv * dist - Vector((0, 0, 0.5 * 9.8 * (s * 1.4) ** 2 * 6))
        o.rotation_euler = dv.to_track_quat('Z', 'Y').to_euler()
        o.hide_render = not (burst[0] <= f <= burst[1]) or s > 0.85


# ---------------------------------------------------------------- navy (S06/S07)
def missile_mat(name, prog, col=(1.0, 0.55, 0.2), head=60.0, trail=1.2, decay=140.0, L=1.0):
    """Styx streak: blinding rocket flame at the head (u==prog), faint glowing exhaust trail behind (u = metres)"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sep.inputs[0])
    pv = nt.new('ShaderNodeValue', name=prog); pv.outputs[0].default_value = -1.0
    u = _m(nt, 'MULTIPLY', sep.outputs[0], L)
    lt = _m(nt, 'LESS_THAN', u, pv.outputs[0])
    d = _m(nt, 'SUBTRACT', pv.outputs[0], u)
    hd = _m(nt, 'MULTIPLY', _mr(nt, d, 0.0, 4.0, 1.0, 0.0), head)
    tl = _m(nt, 'MULTIPLY', _mr(nt, d, 0.0, decay, 1.0, 0.0), trail)
    e = nt.new('ShaderNodeEmission'); e.inputs[0].default_value = (*col, 1); nt.l.new(_m(nt, 'ADD', hd, tl), e.inputs[1])
    fac = _m(nt, 'MULTIPLY', lt, _m(nt, 'POWER', _mr(nt, d, 0.0, decay * 0.9, 1.0, 0.0), 1.6))
    tr = nt.new('ShaderNodeBsdfTransparent'); mx = nt.new('ShaderNodeMixShader'); nt.l.new(fac, mx.inputs[0]); nt.ln(tr, mx, 0, 1); nt.ln(e, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o); m.blend_method = 'BLEND'; m['smart_done'] = 1
    return m


def wake_mat(name='wake'):
    """white churned foam, alpha from noise and a soft V-shaped falloff (plane UV: u across, v along, v=1 at stern)"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sp.inputs[0])
    nz = nt.new('ShaderNodeTexNoise', i_Scale=14.0, i_Detail=8.0, i_Roughness=0.7); nt.l.new(tc.outputs['UV'], nz.inputs['Vector'])
    across = _m(nt, 'ABSOLUTE', _m(nt, 'SUBTRACT', sp.outputs[0], 0.5))
    width = _m(nt, 'MULTIPLY_ADD', sp.outputs[1], 0.35, 0.12)        # widens toward the far end (v=0)
    width = _m(nt, 'SUBTRACT', 0.5, _m(nt, 'MULTIPLY', sp.outputs[1], 0.33))
    edge = _mr(nt, _m(nt, 'DIVIDE', across, width), 1.0, 0.4)
    along = _m(nt, 'POWER', sp.outputs[1], 1.4)
    a = _m(nt, 'MULTIPLY', _m(nt, 'MULTIPLY', edge, along), _mr(nt, nz.outputs['Fac'], 0.38, 0.62))
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.6); p.inputs['Base Color'].default_value = (0.75, 0.78, 0.80, 1)
    tr = nt.new('ShaderNodeBsdfTransparent'); mx = nt.new('ShaderNodeMixShader'); nt.l.new(a, mx.inputs[0]); nt.ln(tr, mx, 0, 1); nt.ln(p, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o); m.blend_method = 'BLEND'; m['smart_done'] = 1
    return m


def osa_boat(name, loc, yaw=0.0, sc=11.8):
    """Vidyut-class (Osa I) missile boat in Indian Navy grey; bow +Y (raw)"""
    root = prop(name, 'osa', loc=(0, 0, 0), rot=(0, 0, 0), sc=sc, ground=False)
    navy_paint(root, col=(0.24, 0.26, 0.28), prefix=name + '_')
    wk = plane(name + '_wake', 16.0, 90.0, (0, -0.55 * sc * 1.54 - 45.0 + 4.0, 0.12), mat=bpy.data.materials.get('wake') or wake_mat())
    bow = plane(name + '_bow', 12.0, 26.0, (0, 1.74 * sc - 12.0, 0.14), mat=bpy.data.materials.get('wake') or wake_mat())
    piv = link(bpy.data.objects.new(name + '_piv', None))
    for o in (root, wk, bow): o.parent = piv
    piv.location = Vector(loc); piv.rotation_euler = (0, 0, math.radians(yaw))
    return piv


# ---------------------------------------------------------------- Longewala post (S08/S09)
SACK_SRC = None


def sack_src():
    global SACK_SRC
    if SACK_SRC is None:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=1.0, location=(0, 0, -50))
        o = bpy.context.active_object; o.name = 'sack_src'
        for v in o.data.vertices:
            x, y, z = v.co
            v.co = Vector((x * 0.31 * (1 - 0.12 * z * z), y * 0.20, z * 0.10 if z > 0 else z * 0.07))
        for p in o.data.polygons: p.use_smooth = True
        m = principled_mat('sackm', (0.22, 0.19, 0.13), 0.95); m['sk'] = 'prop'
        nt = NT(m); p = _principled(m)
        tc = nt.new('ShaderNodeTexCoord'); nz = nt.new('ShaderNodeTexNoise', i_Scale=60.0, i_Detail=6.0); nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
        bp = nt.new('ShaderNodeBump', i_Strength=0.35, i_Distance=0.01); nt.ln(nz, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
        o.data.materials.append(m); o.hide_render = True
        SACK_SRC = o
    return SACK_SRC


def sandbag_wall(name, p0, p1, courses=5, seed=1, zf=None):
    """staggered sandbag wall from p0 to p1 (xy); zf(x,y) ground height"""
    src = sack_src(); rng = random.Random(seed)
    a = Vector((p0[0], p0[1], 0)); b = Vector((p1[0], p1[1], 0)); d = b - a; L = d.length; d.normalize()
    yaw = math.atan2(d.y, d.x); n = max(1, int(L / 0.6))
    for c_ in range(courses):
        off = 0.3 if c_ % 2 else 0.0
        for i in range(n):
            t = (i * 0.6 + off + 0.3)
            if t > L: break
            q = a + d * t
            z0 = zf(q.x, q.y) if zf else 0.0
            nrm = Vector((-d.y, d.x, 0))
            for row in (0, 1):
                if c_ >= courses - 1 and row: continue
                o = bpy.data.objects.new(f'{name}_{c_}_{i}_{row}', src.data); link(o)
                qq = q + nrm * (row * 0.38 - 0.19)
                o.location = (qq.x + rng.uniform(-0.03, 0.03), qq.y + rng.uniform(-0.03, 0.03), z0 + 0.06 + c_ * 0.145)
                o.rotation_euler = (rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), yaw + rng.uniform(-0.08, 0.08))


def flare(name, loc, w=8.0e5):
    """parachute illumination flare: white-hot point + light; returns (sphere, light)"""
    s_ = sph(name, 0.5, loc, glow_mat('NOEM_flare', (1.0, 0.92, 0.75), 120.0), 2)
    L = point('L' + name, loc, w, (1.0, 0.9, 0.72), r=0.5); L.parent = s_; L.location = (0, 0, 0)
    return s_, L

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

# ======================================================================= reel64 shots
def sh_t0():
    """lookdev: GPS III over earth"""
    global UPD
    space_world(1.0)
    sd = Vector((0.55, -0.7, 0.25)).normalized()
    E = globe64(center=Vector((0, 0.55, -1)).normalized() * GPS_R, R=EARTH_R, sun_dir=sd, night_k=2.0)
    globe_face(E, 24, 80, (0, 0, 1), spin=float(os.environ.get('SPIN', '20')))
    kind = os.environ.get('KIND', 'gps3')
    G = gps_sat('gps', kind)
    wings_to_sun(G, sd)
    earthshine((0, 0, -20), (0, 0, 0), float(os.environ.get('ES', '400')), 30)
    c = camera(float(os.environ.get('LENS', '30')), (0.05, 6e7))
    tv = os.environ.get('TV', 'a')
    V_ = {'a': ((4.5, -7, 9.5), (0, 0, -0.5)), 'b': ((-3, -5, -4.5), (0, 0, -0.5)), 'c': ((12, 3, 4), (0, 0, -2))}[tv]
    look(c, V_[0], V_[1])
    def upd(f): pass
    UPD = upd


def hero_space(sd, earth_dir=(0, 0.55, -1), face=(26, 79), spin=20.0, night_k=2.0, es=None, stars=1.0):
    es = es if es is not None else float(os.environ.get('ES', '2500'))
    """meters scene: earth far away along earth_dir with (lat,lon) under the spacecraft"""
    space_world(stars)
    ed = Vector(earth_dir).normalized()
    E = globe64(center=ed * GPS_R, R=EARTH_R, sun_dir=sd, night_k=night_k)
    globe_face(E, face[0], face[1], -ed, spin=spin)
    earthshine(ed * 25, (0, 0, 0), es, 30)
    return E, ed


# ---------------------------------------------------------------- S02: "ye wahi GPS hai ... 1999 mein mana" (4.7-9.6 s)
def sh_s02():
    global UPD
    sd = Vector((-0.8, -0.35, 0.5)).normalized()
    E, ed = hero_space(sd, earth_dir=(0.15, 0.45, -1), face=(24, 78), spin=float(os.environ.get('SPIN', '-70')))
    G = gps_sat('gps', 'gps3')
    G['root'].rotation_euler = (0, 0, math.radians(25))
    wings_to_sun(G, sd)
    # India outline on the globe + signal beam from the antenna deck to Gurugram
    io = india_outline(r=1.0035, bev=0.0032, col=(0.25, 0.85, 1.0), st=5.0, name='indo', alpha='indoA'); io.parent = E['root']
    tgt = ll_world(E, 28.46, 77.03)
    bpy.context.view_layer.update()
    p0 = G['root'].matrix_world @ Vector((0, 0, -1.75))
    bm = beam_line_mat('beam', (0.25, 0.85, 1.0), 9.0, prog_name='beamP', alpha_name='beamA', dash=14.0)
    cone_tube_seg('beam', p0, tgt, 0.05, 28000.0, bm)
    c = camera(26, (0.05, 6e7))
    dof(c, 9.0, 4.0)
    cam0, cam1 = Vector((-4.5, -6.5, 5.2)), Vector((-2.2, -4.6, 2.2))
    def upd(f):
        t = tfr(f); T = NF / 25.0
        k = eio(t / T)
        loc = cam0.lerp(cam1, k)
        look(c, loc, Vector((0.3, 0.6, -1.4)).lerp(Vector((0.0, 1.2, -3.5)), k))
        c.data.dof.focus_distance = (loc - G['root'].location).length
        # beam grows 0..1.2s, travels, turns red at ~2.9s ("mana kar diya"), cut at 3.9s
        red = ramp(t, 2.8, 3.1)
        setv('beamP', ramp(t, 0.6, 1.6) if t < 4.0 else 1.0)
        setv('beamA', 1.0 - ramp(t, 4.15, 4.45))
        setv('beamD', t * 0.9)
        col = red_cyan(red)
        set_col(bm, col); set_col(bpy.data.materials['indom'], col)
        setv('indoA', ramp(t, 0.6, 1.4) * (1.0 + 0.6 * red * (0.5 + 0.5 * math.sin(t * 14))))
    UPD = upd


# ---------------------------------------------------------------- S05: GPS III hero + atomic clock cutaway (19.7-23.7 s)
def sh_s05():
    global UPD
    sd = Vector((0.9, 0.1, 0.45)).normalized()
    E, ed = hero_space(sd, earth_dir=(-0.2, 0.9, -0.7), face=(22, 80), spin=float(os.environ.get('SPIN', '0')))
    G = gps_sat('gps', 'gps3', hollow=True)
    wings_to_sun(G, sd)
    bx, by, bz = G['dims']
    AC = atomic_clock('ac0', (0.35, -0.05, 0.3), G['root'], col=(0.62, 0.38, 1.0))
    AC['root'].scale = (1.5,) * 3; AC['root'].rotation_euler = (0, 0, math.radians(90))
    for i, (y, z) in enumerate(((0.45, -0.55), (-0.45, -0.55))):
        a2 = atomic_clock(f'ac{i + 1}', (0.1, y, z), G['root'], col=(0.62, 0.38, 1.0)); a2['root'].scale = (0.85,) * 3; a2['root'].rotation_euler = (0, 0, math.radians(90))
        set_em(f'ac{i + 1}_glow', 6.0); a2['light'].data.energy = 8.0
    # electronics boxes
    for i in range(6):
        eb = box(f'eb{i}', (0.3, 0.35, 0.25), (-0.6, -0.55 + i * 0.22, 0.85 - (i % 2) * 0.3), mat=principled_mat(f'ebm{i}', (0.035, 0.037, 0.04), 0.35, 0.7)); eb.parent = G['root']
    inner = point('bay', (0.7, -0.3, 0.9), 22.0, (0.75, 0.85, 1.0), 0.3); inner.parent = G['root']
    c = camera(30, (0.02, 6e7))
    dof(c, 5.0, 5.6)
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        ang = math.radians(lerp(-62, -18, k))
        rad = lerp(7.5, 4.2, k)
        loc = Vector((rad * math.cos(ang), rad * math.sin(ang), lerp(1.6, 0.6, k)))
        look(c, loc, Vector((0.1, -0.1, lerp(-0.3, 0.1, k))))
        c.data.dof.focus_distance = loc.length
        G['door'].rotation_euler = (0, 0, -math.radians(115) * ramp(t, 0.0, 1.0))
        pulse = 0.6 + 0.4 * (0.5 + 0.5 * math.sin(t * math.tau * 2.0))
        set_em('ac0_glow', 60.0 * pulse * ramp(t, 0.25, 0.7) + 3.0)
        AC['light'].data.energy = 80.0 * pulse * ramp(t, 0.25, 0.7)
    UPD = upd


def unit_space(sd, night_k=2.2, stars=1.0, cloudk=0.55, sun_w=4.2, atmo_k=2.0):
    space_world(stars)
    E = globe64(center=(0, 0, 0), R=1.0, sun_dir=sd, night_k=night_k, cloudk=cloudk, sun_w=sun_w, atmo_k=atmo_k)
    return E


GPS_PLANES = [(i, math.radians(60 * i)) for i in range(6)]
GPS_COUNT = [6, 6, 5, 5, 5, 5]
GPS_RU = GPS_R / EARTH_R      # 4.17


def gps_constellation(sc=0.022, seed=3, ring_col=(0.55, 0.8, 1.0), ring_st=1.4, ring_bev=0.0045):
    """6 planes x 55 deg, 32 satellites; returns list of (root, tilt, raan, phase0)"""
    rnd = random.Random(seed)
    src = gps_sat('gsrc', 'gps3', sc=1.0, lod=1)
    src['root'].location = (0, 0, -9999)
    rings = []; sats = []
    for (i, raan), n in zip(GPS_PLANES, GPS_COUNT):
        tilt = math.radians(55)
        rm = glow_mat(f'NOEM_orb{i}', ring_col, ring_st, f'orbA{i}')
        rings.append(curve_obj(f'orb{i}', circle_pts(GPS_RU, 360, tilt, raan), ring_bev, rm, cyclic=True, sides=6))
        ph0 = rnd.uniform(0, math.tau)
        for j in range(n):
            ph = ph0 + j / n * math.tau + rnd.uniform(-0.15, 0.15)
            r_ = inst_tree(src['root'], f'gs{i}_{j}', sc)
            sats.append((r_, tilt, raan, ph))
    return sats, rings, src


def inst_tree(src_root, name, sc):
    """lightweight copy of a spacecraft hierarchy (linked mesh data) under a new empty"""
    root = link(bpy.data.objects.new(name, None)); root.scale = (sc,) * 3
    def rec(o, par):
        if o.type == 'MESH':
            n = bpy.data.objects.new(name + '_' + o.name, o.data)
        else:
            n = bpy.data.objects.new(name + '_' + o.name, None)
        link(n); n.parent = par; n.matrix_parent_inverse = Matrix(); n.location = o.location; n.rotation_euler = o.rotation_euler; n.scale = o.scale
        for m in o.modifiers:
            if m.type == 'SOLIDIFY':
                mm = n.modifiers.new('sd', 'SOLIDIFY'); mm.thickness = m.thickness
        for ch in o.children: rec(ch, n)
    for ch in src_root.children: rec(ch, root)
    return root


def place_on_orbit(r_, tilt, raan, ang, R=GPS_RU, sd=None):
    p = orbit_pos(R, tilt, raan, ang); v = orbit_vel(R, tilt, raan, ang)
    orient_sat(r_, p, v)
    return p


# ---------------------------------------------------------------- S04: 32-satellite constellation reveal (15.4-19.7 s)
def sh_s04():
    global UPD
    sd = Vector((0.85, -0.35, 0.25)).normalized()
    E = unit_space(sd)
    sats, rings, src = gps_constellation(sc=0.04, ring_st=0.9)
    c = camera(30, (0.002, 2000))
    ind = dirll(22, 79)
    g0 = dirll(GGN[0], GGN[1], 1.002); g1 = dirll(GGN[0], GGN[1], GPS_RU)
    am = beam_line_mat('NOEM_alt', (1.0, 0.82, 0.45), 7.0, prog_name='altP', alpha_name='altA', dash=0.0)
    alt = curve_obj('altl', [tuple(g0.lerp(g1, k_)) for k_ in np.linspace(0, 1, 60)], 0.006, am, sides=6)
    altp = pin('altp', GGN[0], GGN[1], col=(1.0, 0.85, 0.5), r=0.012, st=10.0)
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        for n_, (r_, tilt, raan, ph) in enumerate(sats):
            place_on_orbit(r_, tilt, raan, ph + t * 0.06)
            r_.scale = (0.04 * max(0.0005, ease((t - 2.8 - n_ * 0.045) / 0.2)),) * 3
        ka = ease((t - 1.0) / 1.6)
        setv('altA', ramp(t, 1.0, 1.2) * (1.0 - 0.6 * ramp(t, 3.4, 4.2))); setv('altP', ka)
        setv(altp, ramp(t, 0.8, 1.1))
        dist = lerp(2.6, 12.5, ease(t / T * 1.05))
        az = math.radians(lerp(79 - 18, 79 + 22, k)); el = math.radians(lerp(14, 26, k))
        loc = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))) * dist
        tgt = ind * lerp(0.95, 0.0, ease(t / T * 1.2))
        look(c, loc, tgt)
        for i in range(6): setv(f'orbA{i}', ramp(t, 0.6 + i * 0.25, 1.6 + i * 0.25))
    UPD = upd


# ---------------------------------------------------------------- S06: 4 satellites, signal spheres meet at Gurugram, 1 ns = 30 cm (23.7-30.7 s)
GGN = (28.46, 77.03)


def sh_s06():
    global UPD
    sd = Vector((0.55, 0.62, 0.55)).normalized()
    E = unit_space(sd, cloudk=0.35)
    src = gps_sat('gsrc', 'gps3', lod=1); src['root'].location = (0, 0, -9999)
    offs = [(28, -34), (-18, -22), (12, 36), (52, 18)]
    g = dirll(*GGN, 1.0035)
    sats = []; shells = []
    for i, (dl, dlon) in enumerate(offs):
        p = dirll(GGN[0] + dl, GGN[1] + dlon, GPS_RU * 0.62)
        r_ = inst_tree(src['root'], f'g4_{i}', 0.045)
        orient_sat(r_, p, Vector((0, 0, 1)).cross(p).normalized())
        sm = signal_shell_mat(f'NOEM_sh{i}', (0.3, 0.82, 1.0), 1.2, alpha_name=f'shA{i}', pwr=5.0)
        s_ = sph(f'sh{i}', 1.0, tuple(p), mat=sm, sub=5); s_.scale = (0.001,) * 3; s_.visible_shadow = False
        bl = beam_line_mat(f'NOEM_bl{i}', (0.3, 0.85, 1.0), 6.0, prog_name=f'blP{i}', alpha_name=f'blA{i}', dash=10.0)
        curve_obj(f'bl{i}', [tuple(p.lerp(g, k)) for k in np.linspace(0, 1, 40)], 0.004, bl, sides=6)
        sats.append(p); shells.append((s_, (p - g).length))
    pinA = pin('ggn', *GGN, col=(1.0, 0.95, 0.85), r=0.006, st=12.0)
    rp = ring_pulse('ggn', *GGN, r=0.02, col=(0.35, 0.9, 1.0), st=8.0)
    gh = pin('ghost', GGN[0] + 1.2, GGN[1] + 1.6, col=(1.0, 0.25, 0.12), r=0.005, st=10.0)
    c = camera(30, (0.002, 2000))
    def upd(f):
        t = tfr(f); T = NF / 25.0
        for i, (s_, d) in enumerate(shells):
            a, b = 0.75 + i * 0.3, 2.0 + i * 0.17
            k = ramp(t, a, b)
            s_.scale = (max(0.001, d * k),) * 3
            setv(f'shA{i}', (1.0 if t < b else 1.0 - 0.75 * ramp(t, b, b + 0.8)) * (k > 0) * (1.0 - ramp(t, 4.3, 4.8)))
            setv(f'blP{i}', k); setv(f'blA{i}', 0.9 * (1.0 - ramp(t, 4.3, 4.8))); setv(f'NOEM_bl{i}D', t)
        hit = ramp(t, 2.45, 2.65)
        setv(pinA, hit); setv(f'ringA_ggn', hit * (1.0 - ramp(t, 2.65, 3.9)))
        rp.scale = (0.02 + 0.09 * ramp(t, 2.5, 3.9),) * 3
        # 1 ns error: ghost pin appears and slides away (exaggerated), 4.9 s+
        setv(gh, ramp(t, 3.9, 4.2) * (0.6 + 0.4 * math.sin(t * 12)))
        # camera: wide (all 4 sats) then push toward India
        k1 = eio((t - 2.6) / 2.2)
        dist = lerp(8.2, 2.35, k1)
        dirc = dirll(GGN[0] + lerp(8, -10, k1), GGN[1] + lerp(-4, 2, k1))
        loc = dirc * dist
        tgt = dirll(GGN[0] + 10, GGN[1], 1.0) * lerp(0.35, 1.0, k1)
        look(c, loc, tgt)
    UPD = upd


# ---------------------------------------------------------------- spacetime scene (S07 + S08)
def spacetime_scene(sd, sat_sc=0.075):
    space_world(0.8)
    zE = well_z(0.0) + 1.02
    E = globe64(center=(0, 0, zE), R=1.0, sun_dir=sd, night_k=2.0, cloudk=0.45)
    globe_face(E, 22, 79, Vector((0.2, -1, 0.35)).normalized(), spin=0)
    spacetime_grid()
    rr = GPS_RU; zr = well_z(rr) + 0.45
    rm = glow_mat('NOEM_srb', (1.0, 0.78, 0.4), 1.2, 'srbA')
    curve_obj('srb', [(rr * math.cos(a), rr * math.sin(a), zr) for a in np.linspace(0, math.tau, 360)], 0.008, rm, cyclic=True, sides=6)
    G = gps_sat('gsat', 'gps3', lod=1, sc=sat_sc)
    wings_to_sun(G, sd)
    piv = link(bpy.data.objects.new('trailpiv', None)); piv.location = (0, 0, zr)
    tm = trail_mat('NOEM_trail', (0.6, 0.85, 1.0), 6.0, 'trA')
    arc = [(rr * math.cos(a), rr * math.sin(a), 0) for a in np.linspace(-0.9, 0.0, 120)]
    tr = curve_obj('trail', arc, 0.007, tm, sides=8); tr.parent = piv; tr.visible_shadow = False
    Cg = clock_face('cg', (0, 0, 0), 0.42, col=(0.35, 0.85, 1.0))
    Cs = clock_face('cs', (0, 0, 0), 0.42, col=(1.0, 0.75, 0.3))
    return dict(E=E, G=G, piv=piv, Cg=Cg, Cs=Cs, zr=zr, zE=zE, rr=rr)


def st_update(D, ang, cam_loc, tg, ts, cs_up=0.95):
    rr, zr = D['rr'], D['zr']
    p = Vector((rr * math.cos(ang), rr * math.sin(ang), zr))
    v = Vector((-math.sin(ang), math.cos(ang), 0))
    orient_sat(D['G']['root'], p, v, earth_c=(0, 0, D['zE']))
    D['piv'].rotation_euler = (0, 0, ang)
    # sat clock rides above the satellite, ground clock floats over India towards the camera
    D['Cs']['root'].location = p + Vector((0, 0, cs_up))
    cdir = (Vector(cam_loc) - Vector((0, 0, D['zE']))); cdir.z = 0; cdir.normalize()
    side = Vector((0, 0, 1)).cross(cdir)
    D['Cg']['root'].location = Vector((0, 0, D['zE'])) + cdir * 0.4 - side * 1.25 + Vector((0, 0, 1.05))
    for C in (D['Cg'], D['Cs']): face_cam(C['root'], cam_loc)
    set_clock(D['Cg'], tg); set_clock(D['Cs'], ts)
    return p


# S07: gravity well — upar time tez (30.7-35.4 s)
def sh_s07():
    global UPD
    sd = Vector((0.6, -0.65, 0.45)).normalized()
    D = spacetime_scene(sd)
    c = camera(28, (0.002, 2000))
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        az = math.radians(lerp(-112, -78, k)); dist = lerp(10.5, 8.6, k); h = lerp(2.4, 1.5, k)
        loc = Vector((dist * math.cos(az), dist * math.sin(az), h))
        look(c, loc, Vector((0, 0, lerp(-0.6, -0.2, k))))
        setv('gridA', ramp(t, 0.0, 0.8))
        st_update(D, math.radians(48 + t * 3), loc, 36000 + t * 5.0, 36000 + t * 10.0)
        setv('trA', 0.0)
    UPD = upd


# S08: speed slows the clock, gravity speeds it, net +38 us/day (35.4-42.0 s)
def sh_s08():
    global UPD
    sd = Vector((0.6, -0.65, 0.45)).normalized()
    D = spacetime_scene(sd)
    c = camera(32, (0.002, 2000))
    ang0 = math.radians(-150)
    def upd(f):
        t = tfr(f); T = NF / 25.0
        w = math.radians(lerp(38, 14, ramp(t, 2.4, 3.6)))
        ang = ang0 + (t * w if t < 2.4 else 2.4 * math.radians(38) + (t - 2.4) * w)
        p = Vector((D['rr'] * math.cos(ang), D['rr'] * math.sin(ang), D['zr']))
        vel = Vector((-math.sin(ang), math.cos(ang), 0))
        out = Vector((math.cos(ang), math.sin(ang), 0))
        # chase cam (outside the orbit, slightly behind) -> pull back to the wide two-clock view
        kb = eio((t - 2.8) / 3.4)
        near = p + out * 2.2 - vel * 1.4 + Vector((0, 0, 0.55))
        far = Vector((9.5 * math.cos(ang - 0.55), 9.5 * math.sin(ang - 0.55), 3.2))
        loc = near.lerp(far, kb)
        tgt = (p + Vector((0, 0, 0.3))).lerp(Vector((0, 0, -0.4)) * 0.5 + p * 0.5, kb)
        look(c, loc, tgt)
        setv('trA', 1.0 - ramp(t, 3.2, 4.4))
        rate = 0.75 if t < 2.8 else 1.6
        ts = 36000 + (t * 0.75 * 6 if t < 2.8 else 2.8 * 0.75 * 6 + (t - 2.8) * 1.6 * 6)
        D['Cs']['root'].scale = (lerp(0.22, 0.42, kb),) * 3
        st_update(D, ang, loc, 36000 + t * 6.0, ts, cs_up=lerp(0.42, 0.95, kb))
        k = ramp(t, 2.6, 3.2)
        set_col(D['Cs']['sec'], tuple(lerp(a, b, k) for a, b in zip((0.3, 0.65, 1.0), (1.0, 0.75, 0.3))))
    UPD = upd


# ---------------------------------------------------------------- S09: NTS-2, 23 June 1977 (42.0-45.1 s)
def sh_s09():
    global UPD
    sd = Vector((-0.85, -0.2, 0.5)).normalized()
    E, ed = hero_space(sd, earth_dir=(0.45, 0.75, -1), face=(30, -80), spin=float(os.environ.get('SPIN', '10')), night_k=1.4)
    G = nts2_sat('nts')
    G['root'].rotation_euler = (0, 0, math.radians(-20))
    wings_to_sun(G, sd)
    c = camera(30, (0.02, 6e7))
    dof(c, 6.0, 5.6)
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        az = math.radians(lerp(-140, -112, k)); rad = lerp(6.6, 5.4, k)
        loc = Vector((rad * math.cos(az), rad * math.sin(az), lerp(2.6, 1.6, k)))
        look(c, loc, Vector((0, 0, -0.6)))
        c.data.dof.focus_distance = loc.length
    UPD = upd


# ---------------------------------------------------------------- NavIC scene (S12 decay, S14 revival)
NAVIC = [('1B', 22, 55.0), ('1C', 0, 83.0), ('1D', -18, 111.75), ('1E', 25, 111.75), ('1F', 0, 32.5), ('1G', 0, 129.5), ('1I', -20, 55.0)]
GEO_RU = 42164e3 / EARTH_R


def navic_scene(sd, sc=0.42):
    E = unit_space(sd, cloudk=0.4, night_k=2.4)
    src = gps_sat('nsrc', 'navic', lod=1); src['root'].location = (0, 0, -9999)
    ind = dirll(22, 80, 1.003)
    io = india_outline(r=1.0035, bev=0.004, col=(1.0, 0.62, 0.2), st=4.0, name='indo', alpha='indoA')
    items = []
    for i, (nm, la, lo) in enumerate(NAVIC):
        p = dirll(la, lo, GEO_RU)
        r_ = inst_tree(src['root'], f'nv{i}', sc)
        orient_sat(r_, p, Vector((0, 0, 1)).cross(p).normalized())
        sl, sm = status_light(f'nv{i}', p + p.normalized() * 0.8, r=0.11)
        bl = beam_line_mat(f'NOEM_nb{i}', (0.2, 1.0, 0.45), 4.0, prog_name=f'nbP{i}', alpha_name=f'nbA{i}', dash=12.0)
        curve_obj(f'nb{i}', [tuple(p.lerp(ind, k)) for k in np.linspace(0, 1, 60)], 0.012, bl, sides=6)
        items.append(dict(p=p, sm=sm, bl=bl, i=i, r=r_))
    # geo ring
    rm = glow_mat('NOEM_geo', (0.6, 0.75, 1.0), 0.7, 'geoA')
    curve_obj('geo', circle_pts(GEO_RU, 400), 0.01, rm, cyclic=True, sides=6)
    return E, items


def navic_state(items, t, alive, colk):
    """alive: list of 0..1 per sat, colk: per-sat 0 green .. 1 red .. (alive 0 -> off)"""
    for it in items:
        i = it['i']; a = alive[i]; ck = colk[i]
        col = tuple(lerp(x, y, ck) for x, y in zip((0.2, 1.0, 0.4), (1.0, 0.12, 0.05)))
        set_col(it['sm'], col); set_col(it['bl'], col)
        setv(f'stA_nv{i}', a * (0.75 + 0.25 * math.sin(t * 6 + i)))
        setv(f'nbA{i}', a * 0.8); setv(f'NOEM_nb{i}D', t * 0.8)


# S12: clocks fail one by one -> only 3 left (56.6-63.9 s)
def sh_s12():
    global UPD
    sd = Vector((0.4, 0.75, 0.45)).normalized()
    E, items = navic_scene(sd)
    c = camera(25, (0.002, 3000))
    die = {4: 4.42, 1: 4.78, 0: 5.14, 6: 5.56}      # four satellites go dark, 3 remain
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        loc = dirll(lerp(52, 44, k), lerp(74, 86, k), lerp(17.0, 15.5, k))
        look(c, loc, dirll(0, 80, 3.0))
        setv('indoA', ramp(t, 0.3, 1.2)); setv('geoA', ramp(t, 0.0, 1.0))
        alive = []; colk = []
        for i in range(7):
            on = ramp(t, 0.5 + i * 0.3, 0.9 + i * 0.3)
            if i in die:
                d = die[i]; ck = ramp(t, d - 0.35, d)
                a = on * (1.0 - ramp(t, d, d + 0.25)) * (1.0 if t < d - 0.35 else (0.5 + 0.5 * math.sin(t * 40)))
            else:
                ck = 0.55 * ramp(t, 6.3, 6.9); a = on
            alive.append(a); colk.append(ck)
            setv(f'nbP{i}', on)
        navic_state(items, t, alive, colk)
    UPD = upd


# S14: NVS-03 joins -> 4 satellites, NavIC alive again (66.4-68.9 s)
def sh_s14():
    global UPD
    sd = Vector((0.4, 0.75, 0.45)).normalized()
    E, items = navic_scene(sd)
    c = camera(27, (0.002, 3000))
    keep = (2, 3, 5)
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        loc = dirll(lerp(40, 46, k), lerp(92, 82, k), lerp(15.0, 14.0, k))
        look(c, loc, dirll(0, 80, 3.0))
        # NVS-03 glides into the IRNSS-1C slot
        it1 = items[1]; pa = it1['p']; arr = eio(t / 1.2)
        p_now = pa + (pa.normalized().cross(Vector((0, 0, 1))).normalized() * 1.6 + pa.normalized() * 0.8) * (1 - arr)
        it1['r'].location = p_now
        setv('indoA', 1.0); setv('geoA', 1.0)
        alive = []; colk = []
        for i in range(7):
            if i in keep: a = 1.0 + 0.6 * ramp(t, 1.6, 1.75) * (1 - ramp(t, 1.75, 2.2)); ck = 0.55 * (1.0 - ramp(t, 1.5, 1.75))
            elif i == 1: a = ramp(t, 1.0, 1.3); ck = 0.0           # NVS-03 in place, lights up
            else: a = 0.0; ck = 1.0
            alive.append(a); colk.append(ck)
            setv(f'nbP{i}', 1.0 if i != 1 else ramp(t, 1.1, 1.6))
        navic_state(items, t, alive, colk)
    UPD = upd


# ---------------------------------------------------------------- S15: ISS over the sunrise limb (68.9-74.0 s)
def sh_s15():
    global UPD
    sd = Vector((0.65, -0.3, 0.5)).normalized()
    space_world(0.7)
    alt = 420e3
    E = globe64(center=(0, 0, -(EARTH_R + alt)), R=EARTH_R, sun_dir=sd, night_k=2.6, cloudk=0.6, atmo_k=1.1, india=True)
    globe_face(E, 16, 80, (0.0, 0.0, 1.0), spin=float(os.environ.get('SPIN', '0')))
    iss = prop_fit('iss', 'iss', 109.0, loc=(0, 0, 0), ground=False)
    bpy.context.view_layer.update()
    vs = world_verts(kids(iss)); ctr = Vector(((vs[:, 0].min() + vs[:, 0].max()) / 2, (vs[:, 1].min() + vs[:, 1].max()) / 2, (vs[:, 2].min() + vs[:, 2].max()) / 2))
    iss.location = -ctr
    piv = link(bpy.data.objects.new('isspiv', None)); iss.parent = piv
    piv.rotation_euler = (0, 0, math.radians(20))
    earthshine((0, 0, -600), (0, 0, 0), 4.0e5, 400)
    CK = clock_face('ck', (0, 0, 0), 1.0, col=(1.0, 0.78, 0.35))
    c = camera(32, (0.5, 3e7))
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        az = math.radians(lerp(-112, -88, k))
        loc = Vector((175 * math.cos(az), 175 * math.sin(az), lerp(26, 14, k)))
        tgt = Vector((0, 0, lerp(-38, -30, k)))
        look(c, loc, tgt)
        # floating clock near the cupola side, pops on 'astronaut' (71.56 s -> t 1.6), ticks slowly
        bpy.context.view_layer.update()
        fw = (tgt - loc).normalized(); rt = fw.cross(Vector((0, 0, 1))).normalized(); up = rt.cross(fw)
        CK['root'].location = loc + fw * 55.0 - rt * 8.0 + up * 11.0 + Vector((0, 0, 0.4 * math.sin(t * 1.3)))
        sc_ = 3.4 * ease((t - 1.6) / 0.35) + 1e-3
        CK['root'].scale = (sc_,) * 3
        face_cam(CK['root'], loc); CK['root'].rotation_euler.rotate_axis('Z', math.radians(8 * math.sin(t * 0.7)))
        set_clock(CK, 10 * 3600 + 42 * 60 + t * 1.0)
    UPD = upd


# ---------------------------------------------------------------- S03: Kargil 1999 — IAF Mirage down the Drass valley (9.56-15.4 s)
def mirage_iaf(name='mir'):
    j = iaf_jet('mirage', name, (0, 0, 0), yaw=0.0, sc=1.0, wing=(2.9, 2.0), fin=(4.7, 2.3))
    # IAF Mirage 2000H: darker air-superiority grey (multiply every base colour on the airframe)
    seen = set()
    for o in [j] + list(j.children_recursive):
        for sl in getattr(o, 'material_slots', []):
            m = sl.material
            if not m or m.name in seen or not m.node_tree: continue
            seen.add(m.name); nt_ = m.node_tree
            for nd in list(nt_.nodes):
                if nd.type != 'BSDF_PRINCIPLED': continue
                bc = nd.inputs['Base Color']
                mul = nt_.nodes.new('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'
                mul.inputs[0].default_value = 1.0; mul.inputs[7].default_value = (0.42, 0.45, 0.5, 1)
                if bc.is_linked:
                    src = bc.links[0].from_socket; nt_.links.new(src, mul.inputs[6])
                else:
                    mul.inputs[6].default_value = bc.default_value
                nt_.links.new(mul.outputs[2], bc)
                nd.inputs['Roughness'].default_value = 0.5
    return j


def path_eval(P, s):
    """P list of Vectors (polyline), s in [0, total length] -> (pos, tangent)"""
    L = [0.0]
    for a, b in zip(P[:-1], P[1:]): L.append(L[-1] + (b - a).length)
    s = max(0.0, min(L[-1] - 1e-3, s))
    for i in range(len(P) - 1):
        if L[i + 1] >= s:
            k = (s - L[i]) / (L[i + 1] - L[i]); return P[i].lerp(P[i + 1], k), (P[i + 1] - P[i]).normalized()
    return P[-1], (P[-1] - P[-2]).normalized()


def sh_s03j():
    """aerial chase: IAF Mirage 2000 threading the Drass valley at dawn, snow peaks either side"""
    global UPD
    H = kg_h()
    VP = valley_path(H, step=8, sm=9)
    AGL = float(os.environ.get('AGL', '650'))
    VP = [v + Vector((0, 0, AGL)) for v in VP]
    zs = np.convolve(np.pad([v.z for v in VP], (6, 6), mode='edge'), np.ones(13) / 13, 'valid')
    for v, z in zip(VP, zs): v.z = float(z)
    H, near, far, sn = kargil_night()
    jet = mirage_iaf()
    s_mark = float(os.environ.get('SMK', '4200'))
    c = camera(40, (0.5, 80000))
    L = [0.0]
    for a_, b_ in zip(VP[:-1], VP[1:]): L.append(L[-1] + (b_ - a_).length)
    s0 = L[-1] * float(os.environ.get('SC', '0.18'))
    v = 220.0
    pa, tga = path_eval(VP, s0 + s_mark)
    best = None
    best = (pa.x, pa.y, kg_height(pa.x, pa.y, H))
    MK = target_marker('mk', Vector(best))
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        s = s0 + v * t
        mk_a = ramp(t, 0.5, 0.7) * (0.75 + 0.25 * math.sin(t * 14))
        setv('mkA', mk_a); face_cam(MK['q'], c.location)

        p, tg = path_eval(VP, s)
        p2, tg2 = path_eval(VP, s + 150.0)
        fwd = (p2 - p).normalized()
        turn = tg.cross(tg2).z
        bank = max(-0.7, min(0.7, -turn * 10.0))
        q = fwd.to_track_quat('-Y', 'Z') @ Quaternion((0, -1, 0), bank)
        jet.rotation_mode = 'QUATERNION'; jet.rotation_quaternion = q; jet.location = p
        right = fwd.cross(Vector((0, 0, 1))).normalized()
        off = -fwd * lerp(34, 21, k) + right * lerp(10, 24, k) + Vector((0, 0, lerp(7, 3.0, k)))
        look(c, p + off, p + fwd * lerp(14, 4, k) + Vector((0, 0, -1.5)))
        c.data.lens = lerp(32, 38, k)
    UPD = upd
    upd(NF // 2); MK_place(MK, c, H, jet.location.copy())



# ======================================================================= reel64 storyboard v3 shots (part B)
import json as _json


def _vm(nt, op, a, b=None, val=None):
    n = nt.new('ShaderNodeVectorMath', operation=op)
    _in(nt, n, 0, a); 
    if b is not None: _in(nt, n, 1, b)
    return n


def _pm(nt, op, a, b=None, clamp=False):
    n = nt.new('ShaderNodeMath', operation=op); n.use_clamp = clamp
    _in(nt, n, 0, a)
    if b is not None: _in(nt, n, 1, b)
    return n


def _in(nt, n, i, a):
    if isinstance(a, (int, float)): n.inputs[i].default_value = a
    elif isinstance(a, tuple): n.inputs[i].default_value = a
    elif hasattr(a, 'outputs'):
        out = a.outputs['Value'] if ('Value' in a.outputs and a.type not in ('VECT_MATH',)) else a.outputs[0]
        if a.type == 'VECT_MATH': out = a.outputs['Vector'] if n.inputs[i].type == 'VECTOR' else a.outputs['Value']
        nt.l.new(out, n.inputs[i])
    else: nt.l.new(a, n.inputs[i])


def _val(nt, name, v=0.0):
    n = nt.new('ShaderNodeValue', name=name); n.outputs[0].default_value = v; return n


def _cxyz(nt, x, y, z=0.0):
    n = nt.new('ShaderNodeCombineXYZ')
    for i, a in enumerate((x, y, z)): _in(nt, n, i, a)
    return n


def _mixc(nt, fac, a, b):
    n = nt.new('ShaderNodeMix', data_type='RGBA')
    _in(nt, n, 0, fac)
    for i, c in ((6, a), (7, b)):
        if isinstance(c, tuple): n.inputs[i].default_value = (*c, 1) if len(c) == 3 else c
        else: nt.l.new(c.outputs[2] if c.type == 'MIX' else c.outputs[0], n.inputs[i])
    return n


MAPM = None


def map_meta():
    global MAPM
    if MAPM is None: MAPM = _json.load(open(f'{A}/gen/ggn_map.json'))
    return MAPM


def map_wh_km():
    M = map_meta(); kx = math.cos(math.radians((M['S'] + M['N']) / 2))
    return (M['E'] - M['W']) * 111.32 * kx, (M['N'] - M['S']) * 110.57


def ll2muv(lat, lon):
    M = map_meta(); return ((lon - M['W']) / (M['E'] - M['W']), (lat - M['S']) / (M['N'] - M['S']))


def phone_screen_mat(asp):
    """maps-app screen: OSM dark map (pan/zoom via values) + blue location dot + red drift trail + UI overlay, glossy glass"""
    m, nt = mat_new('phscr')
    WK, HK = map_wh_km()
    uv = nt.new('ShaderNodeTexCoord'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(uv.outputs['UV'], sp.inputs[0])
    u = sp.outputs[0]; v = sp.outputs[1]
    X = _val(nt, 'mpX', 0.5); Y = _val(nt, 'mpY', 0.5); Sk = _val(nt, 'mpS', 2.0)
    du = _pm(nt, 'SUBTRACT', u, 0.5); dv = _pm(nt, 'SUBTRACT', v, 0.5)
    sx = _pm(nt, 'MULTIPLY', Sk, 1.0 / WK); sy = _pm(nt, 'MULTIPLY', Sk, asp / HK)
    mu = _pm(nt, 'MULTIPLY_ADD', du, sx); _in(nt, mu, 2, X)
    mv = _pm(nt, 'MULTIPLY_ADD', dv, sy); _in(nt, mv, 2, Y)
    mt = nt.new('ShaderNodeTexImage'); mt.image = img(f'{A}/gen/ggn_map.png'); mt.extension = 'EXTEND'; mt.interpolation = 'Cubic'
    nt.l.new(_cxyz(nt, mu, mv).outputs[0], mt.inputs[0])
    col = mt
    # q space: x = u, y = v*asp
    q = _cxyz(nt, u, _pm(nt, 'MULTIPLY', v, asp))
    def pt(nu, nv, d0=0.5):
        a = _val(nt, nu, d0); b = _val(nt, nv, d0)
        return _cxyz(nt, a, _pm(nt, 'MULTIPLY', b, asp))
    D = pt('dotU', 'dotV'); S0 = pt('stU', 'stV')
    # trail = distance to segment S0-D
    pa = _vm(nt, 'SUBTRACT', q, S0); ba = _vm(nt, 'SUBTRACT', D, S0)
    h = _pm(nt, 'DIVIDE', _vm(nt, 'DOT_PRODUCT', pa, ba), _pm(nt, 'ADD', _vm(nt, 'DOT_PRODUCT', ba, ba), 1e-6), clamp=True)
    hb = _vm(nt, 'SCALE', ba); _in(nt, hb, 3, h) if False else nt.l.new(h.outputs[0], hb.inputs['Scale'])
    dseg = _vm(nt, 'LENGTH', _vm(nt, 'SUBTRACT', pa, hb))
    trw = _pm(nt, 'LESS_THAN', dseg, 0.0075)
    dash = _pm(nt, 'GREATER_THAN', _pm(nt, 'FRACT', _pm(nt, 'MULTIPLY', _vm(nt, 'LENGTH', _vm(nt, 'SUBTRACT', q, S0)), 22.0)), 0.35)
    trA = _val(nt, 'trA', 0.0)
    trm = _pm(nt, 'MULTIPLY', _pm(nt, 'MULTIPLY', trw, dash), trA)
    col = _mixc(nt, trm, col, (0.95, 0.18, 0.15))
    # dot: halo, white ring, blue core
    dd = _vm(nt, 'LENGTH', _vm(nt, 'SUBTRACT', q, D))
    hR = _val(nt, 'dotH', 0.09)
    halo = _pm(nt, 'MULTIPLY', _pm(nt, 'LESS_THAN', dd, hR), 0.28)
    col = _mixc(nt, halo, col, (0.26, 0.52, 0.96))
    ring = _pm(nt, 'LESS_THAN', dd, 0.036)
    col = _mixc(nt, ring, col, (1.0, 1.0, 1.0))
    core = _pm(nt, 'LESS_THAN', dd, 0.027)
    col = _mixc(nt, core, col, (0.02, 0.22, 1.0))
    # ui overlay
    ui = nt.new('ShaderNodeTexImage'); ui.image = img(f'{A}/gen/ui.png'); ui.extension = 'CLIP'
    nt.l.new(uv.outputs['UV'], ui.inputs[0])
    uiA = _val(nt, 'uiA', 1.0)
    uf = _pm(nt, 'MULTIPLY', ui.outputs['Alpha'] if False else _pm(nt, 'ADD', 0.0, 0.0), 1.0)
    nt.l.new(ui.outputs['Alpha'], uf.inputs[0]); uf.inputs[1].default_value = 1.0
    uf2 = _pm(nt, 'MULTIPLY', uf, uiA)
    mxu = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(uf2.outputs[0], mxu.inputs[0]); nt.l.new(col.outputs[2], mxu.inputs[6]); nt.l.new(ui.outputs['Color'], mxu.inputs[7])
    col = mxu
    # Einstein ghost reflection on the glass (fades in on 'Einstein')
    eim = nt.new('ShaderNodeTexImage'); eim.image = img(f'{A}/gen/einstein.jpg'); eim.extension = 'CLIP'
    eu = _pm(nt, 'MULTIPLY_ADD', du, 1.25); _in(nt, eu, 2, 0.5)
    ev_ = _pm(nt, 'MULTIPLY_ADD', _pm(nt, 'SUBTRACT', v, 0.16), 1.25 * asp * 423 / 612); _in(nt, ev_, 2, 0.5 - 0.5 * 1.25 * asp * 423 / 612 + 0.5)
    nt.l.new(_cxyz(nt, _pm(nt, 'SUBTRACT', 1.0, eu), ev_).outputs[0], eim.inputs[0])
    ebw = nt.new('ShaderNodeRGBToBW'); nt.l.new(eim.outputs[0], ebw.inputs[0])
    eA = _val(nt, 'einA', 0.0)
    rl = _vm(nt, 'LENGTH', _vm(nt, 'SUBTRACT', _cxyz(nt, eu, ev_), (0.5, 0.56, 0.0)))
    vg = nt.new('ShaderNodeMapRange', i_1=0.14, i_2=0.42, i_3=1.0, i_4=0.0); nt.l.new(rl.outputs['Value'], vg.inputs[0])
    ek = _pm(nt, 'MULTIPLY', _pm(nt, 'MULTIPLY', ebw, eA), _pm(nt, 'MULTIPLY', vg, 0.5))
    adde = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='SCREEN'); nt.l.new(ek.outputs[0], adde.inputs[0]); nt.l.new(col.outputs[2], adde.inputs[6]); adde.inputs[7].default_value = (0.85, 0.9, 1.0, 1)
    col = adde
    # rounded-corner mask
    rr = 0.075
    ax = _pm(nt, 'SUBTRACT', _pm(nt, 'ABSOLUTE', du), 0.5 - rr)
    ay = _pm(nt, 'SUBTRACT', _pm(nt, 'ABSOLUTE', _pm(nt, 'MULTIPLY', dv, asp)), asp / 2 - rr)
    qq = _cxyz(nt, _pm(nt, 'MAXIMUM', ax, 0.0), _pm(nt, 'MAXIMUM', ay, 0.0))
    inside = _pm(nt, 'LESS_THAN', _vm(nt, 'LENGTH', qq), rr)
    E = _val(nt, 'scrE', 1.7)
    es = _pm(nt, 'MULTIPLY', inside, E)
    p = nt.new('ShaderNodeBsdfPrincipled')
    p.inputs['Base Color'].default_value = (0.0, 0.0, 0.0, 1); p.inputs['Roughness'].default_value = 0.06
    p.inputs['Coat Weight'].default_value = 1.0; p.inputs['Coat Roughness'].default_value = 0.02
    nt.l.new(col.outputs[2], p.inputs['Emission Color']); nt.l.new(es.outputs[0], p.inputs['Emission Strength'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    m['sk'] = 'clean'
    return m


def phone_rig():
    """iPhone on a scooter handlebar mount, night street, Maps screen. returns dict"""
    ph = import_gltf(f'{A}/sf/iphone/scene.gltf', name='phone')
    bpy.context.view_layer.update()
    wp = [o for o in kids(ph) if 'Wallpaper' in o.name]
    for o in kids(ph):
        if 'Wallpaper' in o.name or 'Screen Glass' in o.name: o.hide_render = True
    vs = world_verts(wp) if wp else np.array([[-0.215, 0.025, -0.47], [0.215, 0.027, 0.47]])
    x0, x1 = float(vs[:, 0].min()), float(vs[:, 0].max()); z0, z1 = float(vs[:, 2].min()), float(vs[:, 2].max()); y1 = float(vs[:, 1].max())
    W_, H_ = x1 - x0, z1 - z0; asp = H_ / W_
    me = bpy.data.meshes.new('scr')
    me.from_pydata([(x0, y1 + 0.0012, z0), (x1, y1 + 0.0012, z0), (x1, y1 + 0.0012, z1), (x0, y1 + 0.0012, z1)], [], [(0, 1, 2, 3)])
    uvl = me.uv_layers.new(name='UVMap')
    for li, uvv in zip(range(4), ((1, 0), (0, 0), (0, 1), (1, 1))): uvl.data[li].uv = uvv
    scr = link(bpy.data.objects.new('scr', me)); scr.data.materials.append(phone_screen_mat(asp))
    scr.parent = ph
    # rain droplets on the glass
    dm = glass_mat('drop', (1, 1, 1), 0.0, 1.33); dm['sk'] = 'clean'
    rnd = random.Random(5)
    for i in range(34):
        r_ = rnd.uniform(0.004, 0.013)
        d = sph(f'drop{i}', r_, (rnd.uniform(x0 + 0.02, x1 - 0.02), y1 + 0.0015, rnd.uniform(z0 + 0.02, z1 - 0.02)), mat=dm, sub=2)
        d.scale = (1, 0.28, 1.0 + rnd.uniform(0, 0.5)); d.parent = ph
    # mount: rubber cradle + claws + stem, handlebar
    rub = principled_mat('mount', (0.018, 0.018, 0.02), 0.55); rub['sk'] = 'rubber'
    cr = box('cradle', (0.36, 0.06, 0.62), (0, -0.075, 0), mat=rub, bevel=0.02); cr.parent = ph
    for sx_ in (-1, 1):
        for sz in (-1, 1):
            cl = box(f'claw{sx_}{sz}', (0.06, 0.1, 0.08), (sx_ * 0.245, -0.03, sz * 0.36), mat=rub, bevel=0.012); cl.parent = ph
    stem = cyl('stem', 0.035, 0.42, (0, -0.16, -0.48), mat=rub, rot=(25, 0, 0)); stem.parent = ph
    chrome = principled_mat('hbar', (0.6, 0.6, 0.62), 0.22, 1.0); chrome['sk'] = 'metal'
    hb = cyl('hbar', 0.07, 5.0, (0, -0.3, -0.72), mat=chrome, rot=(0, 90, 0)); hb.parent = ph
    grip = principled_mat('grip', (0.02, 0.02, 0.02), 0.7); grip['sk'] = 'rubber'
    for sx_ in (-1, 1):
        g = cyl(f'grip{sx_}', 0.085, 1.0, (sx_ * 2.2, -0.3, -0.72), mat=grip, rot=(0, 90, 0)); g.parent = ph
    ph.scale = (0.161,) * 3; ph.rotation_euler = (math.radians(12), 0, 0)
    bpy.context.view_layer.update()
    # counter text (red pill) and einstein reflection plate
    fnt = bpy.data.fonts.load(f'{A}/fonts/uix.ttf')
    def txt(name, body, size, loc, col, st):
        cu = bpy.data.curves.new(name, 'FONT'); cu.body = body; cu.font = fnt; cu.size = size; cu.align_x = 'CENTER'; cu.align_y = 'CENTER'
        ob = link(bpy.data.objects.new(name, cu)); ob.parent = ph
        ob.location = loc; ob.rotation_euler = (math.radians(90), 0, math.radians(180))
        ob.data.materials.append(glow_mat('NOEM_' + name, col, st, name + 'A'))
        return ob
    zc = z0 + 0.27 * H_
    pill_m = glow_mat('NOEM_pill', (0.9, 0.04, 0.03), 1.3, 'pillA')
    pill = box('pill', (0.21, 0.004, 0.07), (-0.085, y1 + 0.0022, zc), mat=pill_m, bevel=0.03); pill.parent = ph
    ctr = txt('ctr', '+0.0 km', 0.048, (-0.085, y1 + 0.0042, zc - 0.002), (1.0, 1.0, 1.0), 4.0)
    ein = plane('einp', 0.3, 0.38, (0, 0, -50), mat=None)
    em_, ent = mat_new('einm')
    it = ent.new('ShaderNodeTexImage'); it.image = img(f'{A}/gen/einstein.jpg')
    ev = ent.new('ShaderNodeValue', name='einA'); ev.outputs[0].default_value = 0.0
    e = ent.new('ShaderNodeEmission'); ent.ln(it, e)
    mlt = ent.new('ShaderNodeMath', operation='MULTIPLY', i_1=float(os.environ.get('EINK', '6'))); ent.ln(ev, mlt); ent.l.new(mlt.outputs[0], e.inputs['Strength'])
    o = ent.new('ShaderNodeOutputMaterial'); ent.ln(e, o)
    em_['sk'] = 'clean'; ein.data.materials.append(em_); ein.visible_camera = False; ein.visible_shadow = False
    return dict(ph=ph, scr=scr, asp=asp, ctr=ctr, ein=ein, x0=x0, x1=x1, z0=z0, z1=z1, y1=y1)


def screen_world(P, u, v):
    """world point of screen uv"""
    x = lerp(P['x1'], P['x0'], u); z = lerp(P['z0'], P['z1'], v)
    return P['ph'].matrix_world @ Vector((x, P['y1'] + 0.0012, z))


def street_night():
    world_hdri('shanghai_bund', strength=float(os.environ.get('HDK', '0.5')), rot=math.radians(float(os.environ.get('HROT', '120'))))
    # sodium street lamp key + cool rim
    area('key', (-0.35, 0.25, 0.55), (0, 0, 0), float(os.environ.get('KEYW', '6')), (1.0, 0.62, 0.32), 0.25)
    area('rim', (0.4, -0.35, 0.25), (0, 0, 0), 4.0, (0.45, 0.6, 1.0), 0.3)
    wet = tex_mat('wet', 'asphalt_02', scale=0.7, rough_mul=0.25, val=0.5) if 'asphalt_02' else None
    g = plane('road', 200, 200, (0, 0, -1.05), mat=wet)
    # city bokeh: street lamps, shop signs, car tail/head lights (far, defocused)
    rnd = random.Random(11)
    cols = [(1.0, 0.55, 0.22), (1.0, 0.7, 0.4), (0.5, 0.7, 1.0), (1.0, 0.15, 0.1), (0.95, 0.9, 0.8), (0.3, 1.0, 0.7)]
    mats = [glow_mat(f'NOEM_bk{i}', c_, 14.0) for i, c_ in enumerate(cols)]
    for i in range(110):
        y = -rnd.uniform(2.5, 60); x = rnd.uniform(-0.45, 0.45) * (-y) + rnd.uniform(-2, 2)
        kind = rnd.random()
        if kind < 0.3:   # tail lights pairs on road
            for dx in (-0.7, 0.7): sph(f'bk{i}{dx}', 0.09, (x + dx, y, -0.4), mat=mats[3], sub=2)
        elif kind < 0.45:
            for dx in (-0.7, 0.7): sph(f'bk{i}{dx}', 0.12, (x + dx, y, -0.35), mat=mats[4], sub=2)
        else:
            sph(f'bk{i}', rnd.uniform(0.12, 0.4), (x, y, rnd.uniform(0.5, 7.0)), mat=mats[rnd.choice([0, 0, 1, 1, 2, 5])], sub=2)


def phone_state(P, t_drift, S_km, wig=0.0, t=0.0):
    """t_drift 0..1 = dot progress from start to 11 km end. sets map, dot, trail, counter"""
    M = map_meta(); st = M['start']; en = M['end']
    # gentle S-curve drift path
    k = t_drift
    lat = lerp(st[0], en[0], k); lon = lerp(st[1], en[1], k) + 0.012 * math.sin(math.pi * k)
    lat += wig * 0.0018 * math.sin(t * 9.0); lon += wig * 0.0022 * math.sin(t * 7.0 + 1.0)
    su, sv = ll2muv(*st); du_, dv_ = ll2muv(lat, lon)
    cu, cv = lerp(su, du_, 0.5), lerp(sv, dv_, 0.5)
    cv += 0.0 if k > 0.01 else 0.0
    WK, HK = map_wh_km()
    setv('mpX', cu); setv('mpY', cv); setv('mpS', S_km)
    def to_scr(mu_, mv_): return 0.5 + (mu_ - cu) * WK / S_km, 0.5 + (mv_ - cv) * HK / (S_km * P['asp'])
    a, b = to_scr(su, sv); c, d = to_scr(du_, dv_)
    # keep dot in the lower-middle area (nav camera style): shift everything down by 0.12
    sh = -0.08
    setv('stU', a); setv('stV', b + sh); setv('dotU', c); setv('dotV', d + sh)
    setv('mpY', cv - sh * S_km * P['asp'] / HK)
    km = 11.0 * k
    P['ctr'].data.body = f'+{km:.1f} km'
    return c, d + sh


def sh_s01():
    """B1-B2: night macro, phone on scooter mount. Einstein reflection on 'Einstein', dot slides 0->11 km on 'Google Maps..gyarah km'"""
    global UPD
    street_night()
    P = phone_rig()
    c = camera(60, (0.005, 500))
    dof(c, 0.3, 2.0)
    def cam_at(t):
        k1 = eio(t / 2.2); k2 = eio((t - 1.9) / 2.0); k3 = ease((t - 3.95) / 0.61)
        a = Vector((0.15, 0.38, 0.05)).lerp(Vector((0.035, 0.24, 0.05)), k1)
        b = a.lerp(Vector((0.01, 0.20, 0.07)), k2)
        return b, k3
    def upd(f):
        t = tfr(f)
        kd = ease((t - 1.9) / 2.0)
        S_km = lerp(1.4, 7.8, eio((t - 1.8) / 2.3))
        du_, dv_ = phone_state(P, kd, S_km)
        setv('dotH', 0.06 + 0.03 * (0.5 + 0.5 * math.sin(t * 6.0)))
        setv('trA', ramp(t, 1.95, 2.1)); setv('pillA', ramp(t, 1.9, 2.1)); setv('ctrA', ramp(t, 1.9, 2.1))
        loc, k3 = cam_at(t)
        scr_c = screen_world(P, 0.5, 0.45)
        dotw = screen_world(P, du_, dv_)
        tgt = scr_c.lerp(dotw, ease((t - 3.4) / 1.0))
        # dive: move toward the dot (match-cut to the GPS satellite light)
        loc = loc.lerp(dotw + (loc - dotw).normalized() * 0.012, k3)
        look(c, loc, tgt)
        c.data.dof.focus_distance = (loc - tgt).length
        setv('einA', ramp(t, 0.35, 1.0) * (1.0 - ramp(t, 2.1, 2.8)))
    UPD = upd


def sh_s16():
    """B36: match cut back to the phone; dot wiggles on 'galat location', ends on S01 frame 1"""
    global UPD
    street_night()
    P = phone_rig()
    c = camera(60, (0.005, 500))
    dof(c, 0.3, 2.0)
    end = Vector((0.15, 0.38, 0.05))
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        wig = ramp(t, 0.3, 0.6) * (1.0 - ramp(t, 1.5, 2.0))
        phone_state(P, 0.0, lerp(2.2, 1.4, k), wig=wig, t=t)
        setv('dotH', 0.06 + 0.03 * (0.5 + 0.5 * math.sin(t * 6.0)))
        setv('trA', 0.0); setv('pillA', 0.0); setv('ctrA', 0.0); setv('einA', 0.0)
        loc = Vector((0.06, 0.19, 0.12)).lerp(end, k)
        tgt = screen_world(P, 0.5, 0.45)
        look(c, loc, tgt); c.data.dof.focus_distance = (loc - tgt).length
    UPD = upd


# ---------------------------------------------------------------- Kargil 1999 at night (B6-B9)
def kargil_night(moon_elev=None, moon_rot=None):
    me = float(os.environ.get('MEL', '38')) if moon_elev is None else moon_elev
    mr = float(os.environ.get('MROT', '150')) if moon_rot is None else moon_rot
    H, near, far, sn = kargil_env(sun_elev=me, sun_rot=mr)
    world_hdri('rogland_clear_night', strength=float(os.environ.get('NHK', '0.3')), rot=0.0, tint=(0.45, 0.6, 1.0), stars=float(os.environ.get('NST', '3.0')))
    sn.data.energy = float(os.environ.get('MOONW', '2.6')); sn.data.color = (0.62, 0.72, 1.0); sn.data.angle = math.radians(0.6)
    # replace the HDRI's tree-line (below ~14 deg) with a smooth night-sky gradient; procedural stars stay
    wt = S.world.node_tree
    bg = [n for n in wt.nodes if n.type == 'BACKGROUND' and n.inputs['Color'].links][0]
    src = bg.inputs['Color'].links[0].from_socket
    tcw = [n for n in wt.nodes if n.type == 'TEX_COORD'][0]
    sp = wt.nodes.new('ShaderNodeSeparateXYZ'); wt.links.new(tcw.outputs['Generated'], sp.inputs[0])
    mr_ = wt.nodes.new('ShaderNodeMapRange'); mr_.inputs[1].default_value = 0.14; mr_.inputs[2].default_value = 0.36; mr_.inputs[3].default_value = 1.0; mr_.inputs[4].default_value = 0.0
    wt.links.new(sp.outputs[2], mr_.inputs[0])
    hc = [float(x) for x in os.environ.get('HZC', '0.09,0.1,0.21').split(',')]
    mx = wt.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'; wt.links.new(mr_.outputs[0], mx.inputs[0]); wt.links.new(src, mx.inputs[6]); mx.inputs[7].default_value = (*hc, 1)
    wt.links.new(mx.outputs[2], bg.inputs['Color'])
    for m in bpy.data.materials:
        if m.node_tree and 'haze_em' in m.node_tree.nodes:
            m.node_tree.nodes['haze_em'].inputs[0].default_value = (0.03, 0.045, 0.08, 1)
    return H, near, far, sn


def target_marker(name, p, col=(1.0, 0.08, 0.05)):
    """enemy position marker on a peak: ground ring + vertical beam + '?'"""
    mat = glow_mat('NOEM_' + name, col, 10.0, 'mkA')
    ring = curve_obj(name + 'r', [(p.x + 170 * math.cos(a), p.y + 170 * math.sin(a), p.z + 20) for a in np.linspace(0, math.tau, 96)], 7.0, mat, cyclic=True, sides=6)
    ring2 = curve_obj(name + 'r2', [(p.x + 90 * math.cos(a), p.y + 90 * math.sin(a), p.z + 25) for a in np.linspace(0, math.tau, 64)], 4.0, mat, cyclic=True, sides=6)
    beam = curve_obj(name + 'b', [(p.x, p.y, p.z + 20 + k_ * 700) for k_ in np.linspace(0, 1, 12)], 5.0, mat, sides=8)
    fnt = bpy.data.fonts.load(f'{A}/fonts/uix.ttf')
    cu = bpy.data.curves.new(name + 'q', 'FONT'); cu.body = '?'; cu.font = fnt; cu.size = 320; cu.align_x = 'CENTER'; cu.align_y = 'CENTER'
    q = link(bpy.data.objects.new(name + 'q', cu)); q.location = (p.x, p.y, p.z + 950); q.data.materials.append(mat)
    return dict(q=q, p=p)


def sh_s03():
    """B6: 'Kargil ki chotiyon par jung chal rahi thi' — moonlit wide over the Drass ridges, artillery flashes on 'jung'"""
    global UPD
    H = kg_h()
    VP = valley_path(H, step=8, sm=9)
    H, near, far, sn = kargil_night()
    L = [0.0]
    for a_, b_ in zip(VP[:-1], VP[1:]): L.append(L[-1] + (b_ - a_).length)
    s0 = L[-1] * float(os.environ.get('SC', '0.18'))
    pc, tc_ = path_eval(VP, s0 - 1500); pt, tt = path_eval(VP, s0 + 7000)
    right = tt.cross(Vector((0, 0, 1))).normalized()
    # artillery positions on ridges either side, ahead
    rnd = random.Random(4); fl = []
    for i, (dx, ds, tt0) in enumerate(((-2200, 4500, 1.22), (1900, 5600, 1.40), (-1400, 6800, 1.62), (2600, 3800, 1.80), (-2800, 7600, 0.55), (-900, 5200, 1.30), (1300, 7000, 1.52), (2200, 6200, 1.72), (-1800, 3600, 0.85))):
        pp, tp = path_eval(VP, s0 + ds); rr_ = tp.cross(Vector((0, 0, 1))).normalized()
        x, y = (pp + rr_ * dx).x, (pp + rr_ * dx).y; z = kg_height(x, y, H) + 30
        em = glow_mat(f'NOEM_fl{i}', (1.0, 0.62, 0.3), 0.0)
        b = sph(f'fl{i}', 26.0, (x, y, z), mat=em, sub=2); b.visible_shadow = False
        lt = point(f'fll{i}', (x, y, z + 60), 0.0, (1.0, 0.5, 0.2), 30.0)
        fl.append((em, lt, tt0))
    c = camera(35, (2.0, 120000))
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        a = pc + Vector((0, 0, 1350)) - right * 300
        loc = a.lerp(a + tc_ * 900 + Vector((0, 0, -150)), k)
        look(c, loc, pt + Vector((0, 0, 900)))
        for em, lt, t0 in fl:
            x = max(0.0, t - t0); fv = math.exp(-x * 14.0) if t >= t0 else 0.0
            set_em(em.name, 1500.0 * fv); lt.data.energy = 2.0e8 * fv; bpy.data.objects[em.name[5:]].hide_render = fv < 0.02
    UPD = upd


def MK_place(MK, c, H, jet_p):
    """move the marker to the highest peak that projects into the upper-middle of the frame"""
    bpy.context.view_layer.update()
    fwd = (c.matrix_world.to_3x3() @ Vector((0, 0, -1))); fwd.z = 0; fwd.normalize()
    rgt = fwd.cross(Vector((0, 0, 1)))
    best = None
    for d in np.linspace(2500, 7000, 19):
        for lat_ in np.linspace(-3000, 3000, 25):
            q = jet_p + fwd * d + rgt * lat_
            z = kg_height(q.x, q.y, H) + KG_Z0 * 0
            pr = proj(Vector((q.x, q.y, z)))
            if 380 < pr[0] < 820 and 300 < pr[1] < 820 and pr[2] > 0:
                if best is None or z > best[2]: best = (q.x, q.y, z)
    if best is None: return
    off = Vector(best) - MK['p']
    for nm in ('mkr', 'mkr2', 'mkb', 'mkq'):
        bpy.data.objects[nm].location += off
    MK['p'] = Vector(best)


# ---------------------------------------------------------------- B8-B9 cockpit: taped handheld GPS, SEARCHING -> NO SIGNAL
def _txt(name, body, size, loc, rot, mat, font='mono.ttf', parent=None, align='CENTER'):
    fnt = bpy.data.fonts.load(f'{A}/fonts/{font}', check_existing=True)
    cu = bpy.data.curves.new(name, 'FONT'); cu.body = body; cu.font = fnt; cu.size = size; cu.align_x = align; cu.align_y = 'CENTER'
    ob = link(bpy.data.objects.new(name, cu)); ob.location = loc; ob.rotation_euler = rot
    if parent: ob.parent = parent
    ob.data.materials.append(mat)
    return ob


def sh_s03b():
    global UPD
    world_hdri('rogland_clear_night', strength=0.25, tint=(0.45, 0.6, 1.0), stars=2.0)
    moon = sun(40, 150, 0.8, (0.62, 0.72, 1.0), 0.6)
    pm = principled_mat('panel', (0.035, 0.037, 0.04), 0.6); pm['sk'] = 'metal'
    panel = box('panel', (0.9, 0.06, 0.42), (0, 0, 0), mat=pm, bevel=0.01); panel.rotation_euler = (math.radians(-18), 0, 0)
    root = link(bpy.data.objects.new('panelroot', None)); panel.parent = root
    # round gauges with faint green/amber dials
    gm = principled_mat('gbez', (0.01, 0.01, 0.012), 0.4); gm['sk'] = 'clean'
    for i, (x, z, r) in enumerate(((-0.33, 0.1, 0.055), (-0.2, 0.12, 0.05), (0.2, 0.12, 0.05), (0.33, 0.1, 0.055), (-0.3, -0.07, 0.045), (0.3, -0.07, 0.045), (-0.17, -0.1, 0.04), (0.17, -0.1, 0.04))):
        g = cyl(f'g{i}', r, 0.02, (x, 0.035, z), mat=gm, rot=(90, 0, 0)); g.parent = panel
        dm = glow_mat(f'NOEM_gd{i}', (0.35, 1.0, 0.45) if i % 3 else (1.0, 0.7, 0.3), 0.9)
        for k_ in range(12):
            a = k_ / 12 * math.tau
            t_ = box(f'gt{i}_{k_}', (0.003, 0.002, 0.012), (x + 0.8 * r * math.sin(a), 0.046, z + 0.8 * r * math.cos(a)), mat=dm); t_.rotation_euler = (0, a, 0); t_.parent = panel
        nd = box(f'gn{i}', (0.003, 0.002, 0.7 * r), (x, 0.047, z + 0.3 * r), mat=dm); nd.rotation_euler = (0, 0.6 + i, 0); nd.parent = panel
    # handheld GPS (90s style) taped on the panel centre
    gp = link(bpy.data.objects.new('gps', None)); gp.parent = panel; gp.location = (0.0, 0.05, 0.0)
    bm_ = principled_mat('gpsbody', (0.06, 0.065, 0.07), 0.45); bm_['sk'] = 'plastic'
    body = box('gpsb', (0.075, 0.03, 0.15), (0, 0.015, 0), mat=bm_, bevel=0.008); body.parent = gp
    ant = cyl('gpsant', 0.009, 0.06, (0.025, 0.015, 0.1), mat=bm_); ant.parent = gp
    lcd = principled_mat('lcd', (0.0, 0.0, 0.0), 0.15)
    nt = NT(lcd); p_ = [n for n in nt.n if n.type == 'BSDF_PRINCIPLED'][0]
    p_.inputs['Emission Color'].default_value = (0.5, 0.8, 0.4, 1); p_.inputs['Emission Strength'].default_value = 1.2; lcd['sk'] = 'clean'
    scrn = box('gpss', (0.058, 0.002, 0.06), (0, 0.031, 0.025), mat=lcd); scrn.parent = gp
    km = principled_mat('keys', (0.12, 0.12, 0.13), 0.5)
    for j in range(6):
        kk = box(f'gk{j}', (0.016, 0.006, 0.009), (-0.02 + (j % 3) * 0.02, 0.032, -0.03 - (j // 3) * 0.02), mat=km, bevel=0.002); kk.parent = gp
    ink = principled_mat('ink', (0.01, 0.012, 0.01), 0.6); ink['sk'] = 'clean'
    rot = (math.radians(90), 0, math.radians(180))
    t1 = _txt('lt1', 'GPS 12', 0.006, (0.0, 0.0335, 0.048), rot, ink, parent=gp)
    t2 = _txt('lt2', 'SEARCHING', 0.009, (0.0, 0.0335, 0.03), rot, ink, parent=gp)
    t3 = _txt('lt3', 'SKY . . .', 0.007, (0.0, 0.0335, 0.017), rot, ink, parent=gp)
    bars = []
    for j in range(8):
        b_ = box(f'gbar{j}', (0.004, 0.001, 0.001), (-0.021 + j * 0.006, 0.0335, 0.004), mat=ink); b_.parent = gp; bars.append(b_)
    led = glow_mat('NOEM_led', (1.0, 0.06, 0.03), 0.0)
    ld = sph('led', 0.003, (0.03, 0.033, 0.06), mat=led, sub=2); ld.parent = gp
    tape = principled_mat('tape', (0.42, 0.42, 0.43), 0.55, 0.3); tape['sk'] = 'cloth'
    for j, z in enumerate((0.072, -0.064)):
        tp = box(f'tape{j}', (0.16, 0.004, 0.028), (0.0, 0.032 + 0.002 * j, z), mat=tape, bevel=0.001); tp.parent = gp; tp.rotation_euler = (0, math.radians(8 - 16 * j), 0)
    # canopy frame silhouette
    cm = principled_mat('canopy', (0.02, 0.02, 0.022), 0.5)
    for x in (-0.55, 0.55):
        cb = cyl(f'cf{x}', 0.025, 1.2, (x, 0.5, 0.45), mat=cm, rot=(50, 0, 0))
    glow = area('panelglow', (0, 0.35, 0.25), (0, 0, 0), 0.6, (0.4, 1.0, 0.5), 0.3)
    red = area('redflood', (0.3, 0.3, -0.1), (0, 0, 0), 0.0, (1.0, 0.1, 0.05), 0.2)
    c = camera(50, (0.01, 5000)); dof(c, 0.35, 2.8)
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        tgt = gp.matrix_world @ Vector((0, 0.03, 0.02))
        loc = tgt + Vector((0.12, 0.46, 0.16)).lerp(Vector((0.05, 0.24, 0.07)), k)
        look(c, loc, tgt); c.data.dof.focus_distance = (loc - tgt).length
        nos = ramp(t, 1.83, 1.9)
        dots = int(t * 4) % 4
        t2.data.body = 'NO SIGNAL' if nos > 0.5 else 'SEARCHING'
        t3.data.body = 'GPS DATA DENIED' if nos > 0.5 else ('SKY ' + '. ' * dots)
        blink = 1.0 if nos <= 0.5 else (0.6 + 0.4 * (int(t * 8) % 2))
        col = tuple(lerp(a, b, nos) for a, b in zip((0.5, 0.8, 0.4), (1.0, 0.25, 0.12)))
        p_.inputs['Emission Color'].default_value = (*col, 1); p_.inputs['Emission Strength'].default_value = 1.2 * blink
        set_em('NOEM_led', 20.0 * nos * blink); red.data.energy = 3.0 * nos * blink
    UPD = upd


# ---------------------------------------------------------------- B14 'har pal batati hai: main kahan hoon, aur abhi time kya hai'
def sh_s05b():
    global UPD
    sd = Vector((-0.8, -0.35, 0.5)).normalized()
    E, ed = hero_space(sd, earth_dir=(0.15, 0.45, -1), face=(24, 78), spin=-70)
    G = gps_sat('gps', 'gps3'); G['root'].rotation_euler = (0, 0, math.radians(25)); wings_to_sun(G, sd)
    bpy.context.view_layer.update()
    p0 = G['root'].matrix_world @ Vector((0, 0, -1.75))
    shells = []
    for i in range(3):
        sm = signal_shell_mat(f'NOEM_ps{i}', (0.3, 0.82, 1.0), 2.0, alpha_name=f'psA{i}', pwr=6.0)
        s_ = sph(f'ps{i}', 1.0, tuple(p0), mat=sm, sub=5); s_.scale = (0.01,) * 3; s_.visible_shadow = False
        shells.append(s_)
    cyan = glow_mat('NOEM_lbl1', (0.45, 0.9, 1.0), 6.0, 'lb1A')
    gold = glow_mat('NOEM_lbl2', (1.0, 0.82, 0.45), 6.0, 'lb2A')
    l1 = _txt('lb1', '28.46°N  77.03°E', 0.62, (0, 0, 0), (0, 0, 0), cyan, font='uix.ttf')
    l2 = _txt('lb2', '10:42:07.000000001', 0.62, (0, 0, 0), (0, 0, 0), gold, font='mono.ttf')
    c = camera(30, (0.05, 6e7)); dof(c, 11.0, 5.6)
    cam0, cam1 = Vector((-6.0, -9.0, 4.4)), Vector((-4.6, -9.6, 1.6))
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        loc = cam0.lerp(cam1, k)
        tgt = p0 + ed * 2.2
        look(c, loc, tgt); c.data.dof.focus_distance = (loc - p0).length
        for i, s_ in enumerate(shells):
            ph = (t - i * 0.6) % 1.8 if t >= i * 0.6 else -1
            r_ = 0.3 + ph * 2.6 if ph >= 0 else 0.01
            s_.scale = (max(0.01, r_),) * 3
            setv(f'psA{i}', (1.0 - ph / 1.8) ** 1.5 if ph >= 0 else 0.0)
        right = (tgt - loc).cross(Vector((0, 0, 1))).normalized()
        up = right.cross(tgt - loc).normalized()
        b1 = p0 + ed * 3.4 + right * 0.6
        l1.location = b1 + up * 0.45; l2.location = b1 - up * 0.45
        for L_ in (l1, l2): face_cam(L_, loc)
        setv('lb1A', ease((t - 0.7) / 0.25)); setv('lb2A', ease((t - 1.8) / 0.25))
        l2.data.body = f'10:42:07.{int(1 + max(0.0, t - 1.8) * 397):09d}'
    UPD = upd


# ---------------------------------------------------------------- B17 '...location tees centimetre khisak jaati hai' — ground-level 30 cm ruler
def map_pin(name, col, h=0.085, r=0.022, es=0.0):
    prof = []
    zc = h - r
    for i in range(14):
        z = zc * i / 13; prof.append((r * 0.98 * (z / zc) ** 0.75, z))
    for i in range(1, 13):
        a = -math.pi / 2 + math.pi * i / 12 * 0.5 + 0.0
        a = math.pi * i / 24
        prof.append((r * math.cos(a), zc + r * math.sin(a)))
    prof.append((0.0, h))
    m = principled_mat(name + 'm', col, 0.18, 0.0); m['sk'] = 'plastic'
    if es:
        p_ = [n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'][0]
        p_.inputs['Emission Color'].default_value = (*col, 1); p_.inputs['Emission Strength'].default_value = es
    ob = lathe(name, prof, seg=48, mat=m, cap_bot=False, cap_top=False)
    wm = principled_mat(name + 'w', (0.9, 0.9, 0.9), 0.3)
    d = sph(name + 'd', r * 0.42, (0, -r * 0.72, zc), mat=wm, sub=3); d.parent = ob
    return ob


def sh_s06b():
    global UPD
    street_night()
    road = bpy.data.objects['road']; road.location.z = 0.0
    for o in list(bpy.data.objects):
        if o.name.startswith('bk'): o.location.z += 1.05; o.location.y = o.location.y * 0.6 - 1.5
    key = bpy.data.objects['key']; key.location = (0.5, 0.45, 0.6); key.data.energy = 1.6
    bpy.data.objects['rim'].location = (0.6, -0.5, 0.25); bpy.data.objects['rim'].data.energy = 1.5
    for n in S.world.node_tree.nodes:
        if n.type == 'BACKGROUND': n.inputs['Strength'].default_value = 0.22
    pA = map_pin('pinA', (0.08, 0.32, 1.0), es=0.4)
    pB = map_pin('pinB', (1.0, 0.1, 0.06), es=0.6)
    gA = glow_mat('NOEM_gA', (0.3, 0.75, 1.0), 6.0, 'gAA')
    ringA = curve_obj('ringA', [(0.03 * math.cos(a), 0.03 * math.sin(a), 0.0015) for a in np.linspace(0, math.tau, 64)], 0.0018, gA, cyclic=True, sides=6)
    gB = glow_mat('NOEM_gB', (1.0, 0.18, 0.1), 6.0, 'gBA')
    ringB = curve_obj('ringB', [(0.03 * math.cos(a), 0.03 * math.sin(a), 0.0015) for a in np.linspace(0, math.tau, 64)], 0.0018, gB, cyclic=True, sides=6)
    # steel ruler with engraved cm ticks
    rul = link(bpy.data.objects.new('ruler', None))
    sm_ = principled_mat('steel', (0.62, 0.63, 0.65), 0.28, 1.0); sm_['sk'] = 'metal'
    body = box('rbody', (0.36, 0.034, 0.0022), (0.15, 0.0, 0.0011), mat=sm_, bevel=0.0004); body.parent = rul
    ink = principled_mat('rink', (0.01, 0.01, 0.012), 0.6); ink['sk'] = 'clean'
    for i in range(0, 31):
        L = 0.012 if i % 10 == 0 else (0.008 if i % 5 == 0 else 0.005)
        tk = box(f'tk{i}', (0.0006, L, 0.0004), (i * 0.01, 0.017 - L / 2, 0.0023), mat=ink); tk.parent = rul
    for v in (0, 10, 20, 30):
        tx = _txt(f'rn{v}', str(v), 0.0065, (v * 0.01, 0.002, 0.0024), (0, 0, 0), ink, font='uix.ttf'); tx.parent = rul
    tx = _txt('rcm', 'cm', 0.005, (0.33, -0.008, 0.0024), (0, 0, 0), ink, font='uix.ttf'); tx.parent = rul
    rul.location = (0.0, -0.06, 0.0)
    # measure line + label
    ml = beam_line_mat('NOEM_ml', (0.35, 0.9, 1.0), 8.0, prog_name='mlP', alpha_name='mlA', dash=0.0)
    curve_obj('mline', [(x, -0.035, 0.012) for x in np.linspace(0, 0.30, 40)], 0.0012, ml, sides=6)
    lab = glow_mat('NOEM_lab', (1.0, 0.85, 0.5), 7.0, 'labA')
    lb = _txt('lab', '30 cm', 0.035, (0.17, -0.035, 0.05), (0, 0, 0), lab, font='uix.ttf')
    c = camera(42, (0.005, 500)); dof(c, 0.5, 3.5)
    T0 = 0.82
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        loc = Vector((-0.36, -0.30, 0.19)).lerp(Vector((-0.30, -0.33, 0.15)), k)
        tgt = Vector((0.10, -0.03, 0.015))
        look(c, loc, tgt); c.data.dof.focus_distance = (loc - Vector((0.15, -0.03, 0.02))).length
        slide = eio((t - (T0 - 0.15)) / 0.75)
        pB.location = (0.30 * slide, 0.0, 0.0); ringB.location = pB.location
        setv('gAA', 1.0); setv('gBA', ramp(t, T0 - 0.3, T0))
        pB.scale = (max(0.001, ramp(t, T0 - 0.3, T0 - 0.05)),) * 3
        rk = eio((t - 0.55) / 0.45)
        rul.location = (0.0, lerp(-0.25, -0.06, rk), 0.0)
        setv('mlP', ramp(t, T0 - 0.15, T0 + 0.6)); setv('mlA', 1.0)
        setv('labA', ease((t - T0 - 0.35) / 0.3)); face_cam(lb, loc)
    UPD = upd


# ---------------------------------------------------------------- B18 'Aur yahin aate hain Einstein' — photo on a glass plate in space, spacetime grid behind
def photo_mat(name, img, alpha_name, sepia=(1.0, 0.9, 0.75), es=1.6):
    m, nt = mat_new(name)
    ti = nt.new('ShaderNodeTexImage'); ti.image = bpy.data.images.load(img); ti.extension = 'CLIP'
    bw = nt.new('ShaderNodeRGBToBW'); nt.l.new(ti.outputs['Color'], bw.inputs[0])
    gm = nt.new('ShaderNodeMath', operation='POWER', i_1=1.15); nt.ln(bw, gm)
    tint = nt.new('ShaderNodeMix'); tint.data_type = 'RGBA'; tint.blend_type = 'MULTIPLY'; tint.inputs[0].default_value = 1.0
    nt.l.new(gm.outputs[0], tint.inputs[6]); tint.inputs[7].default_value = (*sepia, 1)
    av = nt.new('ShaderNodeValue', name=alpha_name); av.outputs[0].default_value = 1.0
    st = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=es); nt.ln(av, st)
    em = nt.new('ShaderNodeEmission'); nt.l.new(tint.outputs[2], em.inputs[0]); nt.l.new(st.outputs[0], em.inputs[1])
    tr = nt.new('ShaderNodeBsdfTransparent')
    mx = nt.new('ShaderNodeMixShader'); nt.ln(av, mx); nt.ln(tr, mx, 0, 1); nt.ln(em, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    m['sk'] = 'clean'
    return m


def sh_s07e():
    global UPD
    space_world(0.9)
    grid = spacetime_grid(n=33, size=24.0, A=0.0, st=0.7, bev=0.006)
    sd = Vector((0.6, 0.9, 0.25)).normalized()
    E = globe64(center=(-6, 60, -26), R=24.0, sun_dir=sd, night_k=2.0, cloudk=0.45)
    globe_face(E, 22, 79, Vector((0.3, -1, 0.6)).normalized(), spin=0)
    groot = link(bpy.data.objects.new('groot', None))
    for g in grid: g.parent = groot
    groot.location = (0, 6.0, -2.2)
    gl = glass_mat('plateg', (0.92, 0.96, 1.0), rough=0.04, ior=1.5); gl['sk'] = 'clean'
    plate = box('plate', (1.5, 0.03, 2.05), (0, 0, 0), mat=gl, bevel=0.006)
    ph = plane('photo', 1.3, 1.88, (0, 0.0, 0), rot=(90, 0, 0), mat=photo_mat('NOEM_photo', f'{A}/gen/einstein.jpg', 'phA'))
    # thin glowing edge on the glass (catches light)
    em = glow_mat('NOEM_edge', (0.75, 0.88, 1.0), 4.0, 'edA')
    w, h = 0.75, 1.025
    curve_obj('edge', [(-w, -0.016, -h), (w, -0.016, -h), (w, -0.016, h), (-w, -0.016, h)], 0.0022, em, cyclic=True, sides=6)
    rim = area('rimL', (-2.5, 1.5, 1.8), (0, 0, 0), 120.0, (0.55, 0.7, 1.0), 1.0)
    sweep = area('sweep', (-3.0, -2.0, 0.0), (0, 0, 0), 0.0, (1.0, 0.92, 0.8), 0.5)
    c = camera(40, (0.01, 2000)); dof(c, 4.0, 4.0)
    TE = 1.1
    SVGP = os.environ.get('EINSVG', f'{A}/svg/einstein')
    LAY = []
    if os.path.exists(SVGP):           # Baidu Unlimited-SVG layered redraw of the portrait -> real stacked 3D relief
        if os.path.isdir(SVGP): svr, LAY = svg_relief_layers(SVGP, height=1.86, depth=float(os.environ.get('SVD', '0.22')))
        else: svr, LAY = svg_relief(SVGP, height=1.86, depth=float(os.environ.get('SVD', '0.22')))
        svr.rotation_euler = (math.radians(90), 0, 0); svr.location = (0, -0.03, 0)
        ph.hide_render = True
        key = area('svkey', (-1.9, -3.0, 1.7), (0, 0, 0.1), 0.0, (1.0, 0.93, 0.84), 1.0)
        fil = area('svfill', (2.2, -2.6, -0.6), (0, 0, 0), 0.0, (0.6, 0.75, 1.0), 2.0)
    NL = max(1, len(LAY))
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        loc = Vector((1.3, -5.2, 0.5)).lerp(Vector((0.9, -4.2, 0.3)), k)
        look(c, loc, Vector((0.0, 0, 0.05))); c.data.dof.focus_distance = loc.length
        rv = ease((t - (TE - 0.15)) / 0.45)
        setv('phA', rv); setv('edA', 0.12 + 0.4 * rv)
        if LAY:
            kl = ease(t / 0.4); key.data.energy = float(os.environ.get('SVK', '300')) * kl; fil.data.energy = 0.2 * key.data.energy
        for i, (o, z0) in enumerate(LAY):      # layers fly in back-to-front and lock into the stack
            ti = 0.05 + 0.85 * i / NL; e = eio((t - ti) / 0.35)
            o.hide_render = t < ti
            o.location.z = z0 + (1.0 - e) * 0.9
        sx = lerp(-3.0, 3.0, ease((t - (TE - 0.2)) / 0.7))
        sweep.location = (sx, -2.0, 0.6); sweep.data.energy = 400.0 * math.sin(math.pi * ease((t - (TE - 0.2)) / 0.7))
        setv('gridA', 0.15 + 0.85 * ease((t - 0.0) / 1.4))
        groot.scale = (lerp(0.55, 1.0, eio(t / 1.6)),) * 3
    UPD = upd


# ---------------------------------------------------------------- B23-B25 1977 NTS-2 ground station: CRT, relativity switch, day counter
def crt_screen_mat(name='NOEM_crt', col=(0.25, 1.0, 0.45)):
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sep.inputs[0])
    sc = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=520.0); nt.l.new(sep.outputs[1], sc.inputs[0])
    sn = nt.new('ShaderNodeMath', operation='SINE'); nt.ln(sc, sn)
    sl = nt.new('ShaderNodeMapRange', i_1=-1.0, i_2=1.0, i_3=0.55, i_4=1.0); nt.ln(sn, sl)
    # radial vignette
    cx = nt.new('ShaderNodeVectorMath', operation='SUBTRACT'); nt.l.new(tc.outputs['UV'], cx.inputs[0]); cx.inputs[1].default_value = (0.5, 0.5, 0)
    ln = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.ln(cx, ln)
    vg = nt.new('ShaderNodeMapRange', i_1=0.25, i_2=0.72, i_3=1.0, i_4=0.15); nt.l.new(ln.outputs['Value'], vg.inputs[0])
    mu = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(sl, mu); nt.ln(vg, mu, 0, 1)
    k = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.07); nt.ln(mu, k)
    em = nt.new('ShaderNodeEmission'); em.inputs[0].default_value = (*col, 1); nt.ln(k, em, 0, 'Strength')
    gl = nt.new('ShaderNodeBsdfPrincipled'); gl.inputs['Base Color'].default_value = (0.004, 0.008, 0.006, 1); gl.inputs['Roughness'].default_value = 0.08
    ad = nt.new('ShaderNodeAddShader'); nt.ln(gl, ad, 0, 0); nt.ln(em, ad, 0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(ad, o)
    m['sk'] = 'clean'
    return m


def control_room():
    world_hdri('satara_night', strength=0.08)
    paint = principled_mat('c70', (0.16, 0.18, 0.15), 0.5); paint['sk'] = 'paint'
    dark = principled_mat('c70d', (0.05, 0.05, 0.052), 0.5); dark['sk'] = 'plastic'
    alum = principled_mat('alu', (0.7, 0.7, 0.72), 0.3, 1.0); alum['sk'] = 'metal'
    desk = box('desk', (2.4, 0.8, 0.75), (0, 0.15, -0.38), mat=paint, bevel=0.01)
    slope = box('slope', (2.4, 0.5, 0.04), (0, 0, 0), mat=paint, bevel=0.005); slope.rotation_euler = (math.radians(28), 0, 0); slope.location = (0, -0.05, 0.08)
    back = box('back', (2.4, 0.3, 1.0), (0, 0.45, 0.5), mat=paint, bevel=0.01)
    # CRT housing + bulged screen
    crt = link(bpy.data.objects.new('crt', None)); crt.location = (-0.35, 0.28, 0.45)
    hs = box('crth', (0.5, 0.42, 0.4), (0, 0.18, 0), mat=dark, bevel=0.02); hs.parent = crt
    bez = box('crtb', (0.46, 0.02, 0.36), (0, -0.03, 0), mat=dark, bevel=0.012); bez.parent = crt
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=24, y_subdivisions=24, size=1.0); sc = bpy.context.object; sc.name = 'crts'
    for v in sc.data.vertices:
        x, y = v.co.x * 0.38, v.co.y * 0.29
        v.co = Vector((x, -0.025 * (1 - (2 * x / 0.38) ** 2) * (1 - (2 * y / 0.29) ** 2), y))
    sc.data.materials.append(crt_screen_mat()); sc.parent = crt; sc.location = (0, -0.042, 0)
    for p_ in sc.data.polygons: p_.use_smooth = True
    # graph on CRT (local frame: x right, z up, on the glass)
    gph = link(bpy.data.objects.new('graph', None)); gph.parent = crt; gph.location = (0, -0.071, 0)
    gax = glow_mat('NOEM_gax', (0.3, 1.0, 0.5), 1.2)
    curve_obj('gaxis', [(-0.15, 0, 0.11), (-0.15, 0, -0.1), (0.16, 0, -0.1)], 0.0012, gax, sides=4).parent = gph
    for i in range(1, 6):
        curve_obj(f'gtk{i}', [(-0.15 + i * 0.055, 0, -0.1), (-0.15 + i * 0.055, 0, -0.094)], 0.0008, gax, sides=4).parent = gph
    pred = beam_line_mat('NOEM_pred', (1.0, 0.7, 0.25), 1.6, prog_name='prP', alpha_name='prA', dash=26.0)
    pr = curve_obj('pred', [(-0.15 + 0.3 * u, 0, -0.1 + 0.19 * u) for u in np.linspace(0, 1, 60)], 0.0014, pred, sides=4); pr.parent = gph
    meas = beam_line_mat('NOEM_meas', (0.3, 1.0, 0.45), 1.2, prog_name='msP', alpha_name='msA', dash=0.0)
    rnd = random.Random(5); pts = []
    for u in np.linspace(0, 1, 90):
        wob = 0.012 * math.sin(u * 37) * math.exp(-u * 5) + rnd.uniform(-0.0015, 0.0015)
        pts.append((-0.15 + 0.3 * u, 0, -0.1 + 0.19 * u + wob - 0.004 * (1 - u)))
    ms = curve_obj('meas', pts, 0.0016, meas, sides=4); ms.parent = gph
    qm = glow_mat('NOEM_q', (1.0, 0.7, 0.25), 2.0, 'qA')
    q = _txt('qmark', '?', 0.09, (0.09, 0, 0.02), (math.radians(90), 0, 0), qm, font='mono.ttf'); q.parent = gph
    ck = glow_mat('NOEM_ck', (0.3, 1.0, 0.45), 2.5, 'ckA')
    curve_obj('check', [(0.07, 0, -0.02), (0.095, 0, -0.045), (0.145, 0, 0.03)], 0.0035, ck, sides=6).parent = gph
    lbm = glow_mat('NOEM_glb', (0.3, 1.0, 0.5), 1.5)
    _txt('glb1', 'NTS-2  CLOCK OFFSET', 0.014, (-0.14, 0, 0.122), (math.radians(90), 0, 0), lbm, font='mono.ttf', parent=gph, align='LEFT')
    _txt('glb2', 'DAYS', 0.011, (0.13, 0, -0.115), (math.radians(90), 0, 0), lbm, font='mono.ttf', parent=gph)
    # relativity switch panel on the slope
    sw = link(bpy.data.objects.new('swp', None)); sw.location = (0.35, -0.0608, 0.1003); sw.rotation_euler = (math.radians(28), 0, 0)
    pl = box('swplate', (0.22, 0.14, 0.006), (0, 0, 0), mat=principled_mat('swpl', (0.015, 0.015, 0.017), 0.35, 0.6), bevel=0.002); pl.parent = sw; pl.data.materials[0]['sk'] = 'clean'
    ink = principled_mat('swink', (0.85, 0.84, 0.8), 0.5); ink['sk'] = 'clean'
    _txt('swt1', 'REL. CORRECTION', 0.016, (0, 0.045, 0.004), (0, 0, 0), ink, font='mono.ttf', parent=sw)
    _txt('swt2', 'ON', 0.015, (0, 0.025, 0.004), (0, 0, 0), ink, font='mono.ttf', parent=sw)
    _txt('swt3', 'OFF', 0.015, (0, -0.052, 0.004), (0, 0, 0), ink, font='mono.ttf', parent=sw)
    base = cyl('swbase', 0.014, 0.012, (0, -0.012, 0.008), mat=alum); base.parent = sw
    lev = link(bpy.data.objects.new('lever', None)); lev.parent = sw; lev.location = (0, -0.012, 0.012)
    lv = cyl('swlev', 0.0045, 0.045, (0, 0, 0.0225), mat=alum, verts=16); lv.parent = lev
    tip = sph('swtip', 0.0065, (0, 0, 0.046), mat=alum, sub=2); tip.parent = lev
    lampm = glow_mat('NOEM_lamp', (1.0, 0.12, 0.05), 0.0)
    gl2 = glass_mat('lampg', (1.0, 0.3, 0.2), rough=0.2)
    lamp = sph('lamp', 0.009, (0.07, -0.012, 0.006), mat=lampm, sub=2); lamp.parent = sw
    lampg = glow_mat('NOEM_lampgr', (0.2, 1.0, 0.3), 0.0)
    lamp2 = sph('lamp2', 0.009, (-0.07, -0.012, 0.006), mat=lampg, sub=2); lamp2.parent = sw
    # mechanical day counter (two drums) on the back panel
    dc = link(bpy.data.objects.new('dctr', None)); dc.location = (0.42, 0.29, 0.55)
    hz = box('dch', (0.24, 0.08, 0.13), (0, 0.03, 0), mat=dark, bevel=0.006); hz.parent = dc
    drum_m = principled_mat('drum', (0.02, 0.02, 0.022), 0.4); drum_m['sk'] = 'clean'
    dig_m = principled_mat('digit', (0.85, 0.83, 0.76), 0.5); dig_m['sk'] = 'clean'
    drums = []
    for j, x in enumerate((-0.035, 0.035)):
        d = link(bpy.data.objects.new(f'drum{j}', None)); d.parent = dc; d.location = (x, -0.012, 0)
        cy = cyl(f'drc{j}', 0.045, 0.06, (0, 0, 0), mat=drum_m, rot=(0, 90, 0)); cy.parent = d
        for i in range(10):
            a = math.radians(36 * i)
            tx = _txt(f'dg{j}_{i}', str(i), 0.05, (0, -0.0455 * math.cos(a), -0.0455 * math.sin(a)), (math.radians(90) + a, 0, 0), dig_m, font='mono.ttf'); tx.parent = d
        drums.append(d)
    for z_ in (0.043, -0.043):
        mk_ = box(f'dcm{z_}', (0.2, 0.006, 0.045), (0, -0.056, z_), mat=dark, bevel=0.002); mk_.parent = dc
    for x_ in (-0.088, 0.0, 0.088):
        mk_ = box(f'dcv{x_}', (0.016 if x_ else 0.008, 0.006, 0.05), (x_, -0.056, 0), mat=dark); mk_.parent = dc
    win = box('dcw', (0.16, 0.004, 0.06), (0, -0.058, 0), mat=glass_mat('dcg', rough=0.05)); win.parent = dc
    _txt('dcl', 'DAYS  OFF', 0.014, (0, -0.062, 0.052), (math.radians(90), 0, 0), dig_m, font='mono.ttf', parent=dc)
    # reel-to-reel recorder + station plate (late-70s tracking station dressing)
    tr_ = link(bpy.data.objects.new('tape', None)); tr_.location = (0.05, 0.29, 0.62)
    box('tph', (0.36, 0.06, 0.3), (0, 0.02, 0), mat=dark, bevel=0.006).parent = tr_
    reels = []
    for j, x in enumerate((-0.085, 0.085)):
        rl = link(bpy.data.objects.new(f'reel{j}', None)); rl.parent = tr_; rl.location = (x, -0.015, 0.04); reels.append(rl)
        d_ = cyl(f'rld{j}', 0.075, 0.004, (0, 0, 0), mat=alum, rot=(90, 0, 0)); d_.parent = rl
        tp = cyl(f'rlt{j}', 0.05 if j else 0.035, 0.006, (0, 0.001, 0), mat=principled_mat('tapem', (0.06, 0.035, 0.02), 0.4), rot=(90, 0, 0)); tp.parent = rl
        for h_ in range(3):
            a_ = h_ * math.tau / 3
            hb = box(f'rlh{j}{h_}', (0.02, 0.008, 0.035), (0.04 * math.cos(a_), -0.003, 0.04 * math.sin(a_)), mat=dark); hb.rotation_euler = (0, -a_ + math.pi / 2, 0); hb.parent = rl
    for i in range(5):
        vm = box(f'vu{i}', (0.05, 0.01, 0.03), (-0.12 + i * 0.06, -0.012, -0.09), mat=glow_mat(f'NOEM_vu{i}', (1.0, 0.75, 0.4), 1.4)); vm.parent = tr_
    plq = principled_mat('plq', (0.55, 0.5, 0.38), 0.35, 1.0); plq['sk'] = 'clean'
    box('stpl', (0.42, 0.01, 0.05), (-0.35, 0.29, 0.73), mat=plq, bevel=0.002)
    _txt('stpt', 'NTS-2  TIMING  1977', 0.022, (-0.35, 0.283, 0.73), (math.radians(90), 0, 0), principled_mat('stink', (0.02, 0.02, 0.02), 0.5), font='mono.ttf')
    # small indicator lamps & knobs
    rnd = random.Random(9)
    for i in range(26):
        x = rnd.uniform(-1.1, 1.1)
        if -0.62 < x < -0.08: continue
        colr = rnd.choice([(1.0, 0.6, 0.15), (0.2, 1.0, 0.3), (1.0, 0.15, 0.08), (0.9, 0.9, 0.8)])
        sph(f'il{i}', 0.008, (x, rnd.uniform(0.29, 0.3), rnd.uniform(0.15, 0.95)), mat=glow_mat(f'NOEM_il{i}', colr, rnd.uniform(2, 9)), sub=1)
    for i in range(10):
        k_ = cyl(f'kn{i}', 0.016, 0.02, (-1.0 + i * 0.2 if abs(-1.0 + i * 0.2 - 0.35) > 0.15 else -1.0, -0.15, 0.03), mat=dark, rot=(62, 0, 0))
    # lighting: tungsten overhead + crt glow + cool fill
    spot('tung', (0.4, -0.5, 1.7), (0.2, 0.1, 0.1), 140.0, (1.0, 0.68, 0.4), ang=48, blend=0.6, r=0.1)
    cg_ = point('crtglow', (-0.35, -0.2, 0.45), 1.5, (0.3, 1.0, 0.5), 0.1); cg_.visible_glossy = False
    dl_ = point('dclight', (0.42, -0.2, 0.66), 4.0, (1.0, 0.85, 0.7), 0.02); dl_.visible_glossy = False
    fl_ = area('fill', (-1.5, -1.2, 0.8), (0, 0, 0.3), 2.5, (0.5, 0.6, 0.9), 1.5); fl_.visible_glossy = False
    floor = plane('floor', 12, 12, (0, 0, -0.76), mat=tex_mat('lino', 'concrete_floor_worn_001', scale=2.0, val=0.4))
    wall = plane('wall', 12, 6, (0, 1.6, 2.0), rot=(90, 0, 0), mat=principled_mat('wallp', (0.04, 0.045, 0.04), 0.8))
    return dict(crt=crt, gph=gph, sw=sw, lev=lev, drums=drums, dc=dc, reels=reels)


def set_counter(R, v):
    fl = math.floor(v); fr = v - fl; s = ease((fr - 0.6) / 0.4)
    u = (fl % 10) + s
    tens = (fl // 10) + (s if fl % 10 == 9 else 0.0)
    R['drums'][1].rotation_euler = (-math.radians(36 * u), 0, 0)
    R['drums'][0].rotation_euler = (-math.radians(36 * tens), 0, 0)


def sh_s10a():
    """B23 'Einstein par shak tha' — slow push into the CRT; predicted dotted line, '?' blinks on 'shak'"""
    global UPD
    R = control_room()
    c = camera(38, (0.01, 100)); dof(c, 1.0, 2.8)
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        loc = Vector((0.25, -1.55, 0.78)).lerp(Vector((-0.12, -0.95, 0.56)), k)
        tgt = Vector((-0.25, 0.2, 0.47)).lerp(Vector((-0.33, 0.2, 0.45)), k)
        for j, rl in enumerate(R['reels']): rl.rotation_euler = (0, t * (2.6 if j else 3.4), 0)
        look(c, loc, tgt); c.data.dof.focus_distance = (loc - tgt).length
        setv('prP', ramp(t, 0.0, 0.8)); setv('prA', 1.0); setv('msP', 0.0); setv('msA', 0.0)
        setv('qA', (ramp(t, 0.9, 0.95)) * (1.0 if int(t * 6) % 2 == 0 else 0.35)); setv('ckA', 0.0)
        set_counter(R, 0)
        R['lev'].rotation_euler = (math.radians(-35), 0, 0)
        set_em('NOEM_lampgr', 6.0)
    UPD = upd


def sh_s10b():
    """B24 'switch bees din band rakha' — macro: toggle clacks OFF on 'switch', then day counter 1 -> 20"""
    global UPD
    R = control_room()
    c = camera(60, (0.005, 100)); dof(c, 0.3, 6.0)
    TS = 0.54; C0, C1 = 0.78, 1.76
    def upd(f):
        t = tfr(f); T = NF / 25.0
        sw_k = ease((t - TS) / 0.08)
        R['lev'].rotation_euler = (math.radians(lerp(-35, 35, sw_k)), 0, 0)
        set_em('NOEM_lampgr', 6.0 * (1 - sw_k)); set_em('NOEM_lamp', 14.0 * sw_k)
        v = 0.0 if t < C0 else 1.0 + 19.0 * min(1.0, (t - C0) / (C1 - C0))
        set_counter(R, v)
        setv('prP', 1.0); setv('prA', 1.0); setv('msP', 0.0); setv('msA', 0.0); setv('qA', 0.0); setv('ckA', 0.0)
        swp = R['sw'].matrix_world @ Vector((0, -0.012, 0.03)); dcp = R['dc'].matrix_world @ Vector((0, -0.06, 0.0))
        m = eio((t - 0.64) / 0.22)
        tgt = swp.lerp(dcp, m)
        loc = tgt + Vector((0.09, -0.2, 0.2)).lerp(Vector((0.03, -0.36, 0.01)), m)
        look(c, loc, tgt); c.data.dof.focus_distance = (loc - tgt).length
    UPD = upd


def sh_s10c():
    """B25 'ghadi theek utni hi bhaagi' — CRT close: measured trace draws and lands on Einstein's line, check mark"""
    global UPD
    R = control_room()
    c = camera(40, (0.005, 100)); dof(c, 0.75, 5.6)
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        tgt = R['crt'].matrix_world @ Vector((0.012, -0.07, -0.005))
        loc = tgt + Vector((0.15, -0.78, 0.05)).lerp(Vector((0.06, -0.66, 0.02)), k)
        look(c, loc, tgt); c.data.dof.focus_distance = (loc - tgt).length
        setv('prP', 1.0); setv('prA', 1.0); setv('qA', 0.0)
        setv('msP', ramp(t, 0.15, 1.05)); setv('msA', 1.0)
        setv('ckA', ease((t - 1.1) / 0.15))
        set_counter(R, 20); R['lev'].rotation_euler = (math.radians(35), 0, 0); set_em('NOEM_lamp', 14.0)
    UPD = upd


# ---------------------------------------------------------------- B26-B28 Gurugram at night: dot drifts 11 km to Dwarka, home pin gets a red X
GG0 = (28.4950, 77.0890)                      # DLF Cyber City
GHOME = (28.4905, 77.0935)                    # home (DLF Ph-3)
GLOST = (28.5810, 77.0330)                    # 11 km NNW (Dwarka)
_KX = 111320.0 * math.cos(math.radians(GG0[0])); _KY = 110540.0


def gxy(lat, lon):
    return Vector(((lon - GG0[1]) * _KX, (lat - GG0[0]) * _KY, 0.0))


def dist_haze(nt, shader_col_socket, haze=(0.012, 0.02, 0.035), d0=6000.0, d1=26000.0):
    cd = nt.new('ShaderNodeCameraData')
    mr = nt.new('ShaderNodeMapRange', i_1=d0, i_2=d1, i_3=0.0, i_4=0.92); nt.l.new(cd.outputs['View Distance'], mr.inputs[0])
    mx = nt.new('ShaderNodeMix'); mx.data_type = 'RGBA'; nt.l.new(mr.outputs[0], mx.inputs[0])
    nt.l.new(shader_col_socket, mx.inputs[6]); mx.inputs[7].default_value = (*haze, 1)
    return mx.outputs[2], mr.outputs[0]


def ggn_ground():
    G = json.load(open(f'{A}/geo/ggn/s2.json'))
    S_, W_, N_, E_ = 28.45, 77.02, 28.60, 77.14
    n2 = 2 ** G['z']
    def uv(lat, lon):
        tx = (lon + 180) / 360 * n2; ty = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n2
        return ((tx - G['X0']) * 256 / G['w'], 1 - (ty - G['Y0']) * 256 / G['h'])
    NX, NY = 120, 160; verts = []; uvs = []
    for j in range(NY + 1):
        for i in range(NX + 1):
            lat = S_ + (N_ - S_) * j / NY; lon = W_ + (E_ - W_) * i / NX
            verts.append(tuple(gxy(lat, lon))); uvs.append(uv(lat, lon))
    faces = [(j * (NX + 1) + i, j * (NX + 1) + i + 1, (j + 1) * (NX + 1) + i + 1, (j + 1) * (NX + 1) + i) for j in range(NY) for i in range(NX)]
    me = bpy.data.meshes.new('ggnG'); me.from_pydata(verts, [], faces); me.update()
    ul = me.uv_layers.new(name='UVMap')
    for p in me.polygons:
        for li in p.loop_indices: ul.data[li].uv = uvs[me.loops[li].vertex_index]
    ob = link(bpy.data.objects.new('ggnG', me))
    m, nt = mat_new('ggnGm')
    ti = nt.new('ShaderNodeTexImage'); ti.image = bpy.data.images.load(f'{A}/geo/ggn/s2.jpg')
    # night grade: very dark, cool; bright (built-up) pixels get a faint sodium glow
    bw = nt.new('ShaderNodeRGBToBW'); nt.l.new(ti.outputs['Color'], bw.inputs[0])
    urb = nt.new('ShaderNodeMapRange', i_1=0.22, i_2=0.42, i_3=0.0, i_4=1.0); nt.ln(bw, urb)
    dk = nt.new('ShaderNodeMix'); dk.data_type = 'RGBA'; dk.blend_type = 'MULTIPLY'; dk.inputs[0].default_value = 1.0
    nt.l.new(ti.outputs['Color'], dk.inputs[6]); dk.inputs[7].default_value = (0.05, 0.065, 0.1, 1)
    emc = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=float(os.environ.get('URB', '0.35'))); nt.ln(urb, emc)
    col, hz = dist_haze(nt, dk.outputs[2])
    em = nt.new('ShaderNodeEmission'); em.inputs[0].default_value = (1.0, 0.55, 0.22, 1); nt.ln(emc, em, 0, 'Strength')
    em2 = nt.new('ShaderNodeEmission', i_Strength=1.0); nt.l.new(col, em2.inputs[0])
    hzm = nt.new('ShaderNodeMath', operation='SUBTRACT', i_0=1.0); nt.l.new(hz, hzm.inputs[1])
    em3 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(hzm, em3); nt.ln(emc, em3, 0, 1)
    nt.ln(em3, em, 0, 'Strength')
    ad = nt.new('ShaderNodeAddShader'); nt.ln(em2, ad, 0, 0); nt.ln(em, ad, 0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(ad, o)
    m['sk'] = 'clean'; me.materials.append(m)
    out = plane('ggnOut', 400000, 400000, (0, 0, -3), mat=glow_mat('NOEM_out', (0.012, 0.02, 0.035), 1.0))
    return ob


def ggn_roads():
    R = json.load(open(f'{A}/geo/ggn/roads.json'))
    W = {'motorway': 26, 'trunk': 22, 'primary': 16, 'secondary': 11, 'tertiary': 7}
    verts = []; faces = []; cols = []
    for r in R:
        k = r['k'].replace('_link', ''); w = W.get(k, 6) * (0.6 if '_link' in r['k'] else 1.0)
        pts = [gxy(a, b) for a, b in r['g']]
        if len(pts) < 2: continue
        base = len(verts)
        for i, p in enumerate(pts):
            d = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]); d.z = 0
            if d.length < 1e-6: d = Vector((1, 0, 0))
            nrm = Vector((-d.y, d.x, 0)).normalized() * (w / 2)
            verts += [tuple(p - nrm + Vector((0, 0, 1.0))), tuple(p + nrm + Vector((0, 0, 1.0)))]
        for i in range(len(pts) - 1):
            a = base + 2 * i; faces.append((a, a + 1, a + 3, a + 2))
    me = bpy.data.meshes.new('ggnR'); me.from_pydata(verts, [], faces); me.update()
    ob = link(bpy.data.objects.new('ggnR', me))
    m, nt = mat_new('NOEM_roads')
    nz = nt.new('ShaderNodeTexNoise', i_Scale=0.004, i_Detail=2.0)
    mr = nt.new('ShaderNodeMapRange', i_1=0.35, i_2=0.65, i_3=0.55, i_4=1.25); nt.l.new(nz.outputs['Fac'], mr.inputs[0])
    st = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=float(os.environ.get('RDS', '3.2'))); nt.ln(mr, st)
    cd = nt.new('ShaderNodeCameraData')
    fd = nt.new('ShaderNodeMapRange', i_1=8000.0, i_2=30000.0, i_3=1.0, i_4=0.35); nt.l.new(cd.outputs['View Distance'], fd.inputs[0])
    st2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(st, st2); nt.ln(fd, st2, 0, 1)
    em = nt.new('ShaderNodeEmission'); em.inputs[0].default_value = (1.0, 0.52, 0.18, 1); nt.ln(st2, em, 0, 'Strength')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(em, o)
    me.materials.append(m)
    return ob


def ggn_buildings(radius=4200.0, maxn=26000):
    B = json.load(open(f'{A}/geo/ggn/bld.json'))
    rnd = random.Random(3)
    verts = []; faces = []; n = 0
    for b in B:
        g = b['g']
        if len(g) < 4: continue
        pts = [gxy(a, c) for a, c in g[:-1]]
        cx = sum((p.x for p in pts), 0.0) / len(pts); cy = sum((p.y for p in pts), 0.0) / len(pts)
        dh = math.hypot(cx - gxy(*GHOME).x * 0.5, cy)
        if dh > radius: continue
        area = 0.5 * abs(sum(pts[i].x * pts[i - 1].y - pts[i - 1].x * pts[i].y for i in range(len(pts))))
        h = b['h'] or (rnd.uniform(35, 95) if area > 1800 else (rnd.uniform(14, 40) if area > 600 else rnd.uniform(6, 14)))
        base = len(verts); k = len(pts)
        for p in pts: verts.append((p.x, p.y, 0.0))
        for p in pts: verts.append((p.x, p.y, h))
        for i in range(k):
            j = (i + 1) % k; faces.append((base + i, base + j, base + k + j, base + k + i))
        faces.append(tuple(base + k + i for i in range(k)))
        n += 1
        if n >= maxn: break
    me = bpy.data.meshes.new('ggnB'); me.from_pydata(verts, [], faces); me.update()
    me.validate()
    ob = link(bpy.data.objects.new('ggnB', me))
    m, nt = mat_new('NOEM_bld')
    tc = nt.new('ShaderNodeTexCoord'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sp.inputs[0])
    ad_ = nt.new('ShaderNodeMath', operation='ADD'); nt.l.new(sp.outputs[0], ad_.inputs[0]); nt.l.new(sp.outputs[1], ad_.inputs[1])
    cv = nt.new('ShaderNodeCombineXYZ'); nt.ln(ad_, cv, 0, 0); nt.l.new(sp.outputs[2], cv.inputs[1])
    br = nt.new('ShaderNodeTexBrick', i_Scale=1.0); br.inputs['Mortar Size'].default_value = 0.35; br.inputs['Brick Width'].default_value = 2.6; br.inputs['Row Height'].default_value = 3.4
    br.inputs['Color1'].default_value = (1.0, 0.7, 0.4, 1); br.inputs['Color2'].default_value = (0.75, 0.85, 1.0, 1)
    nt.ln(cv, br, 0, 'Vector')
    nz = nt.new('ShaderNodeTexWhiteNoise'); nz.noise_dimensions = '3D'
    fl = nt.new('ShaderNodeVectorMath', operation='FLOOR'); sc_ = nt.new('ShaderNodeVectorMath', operation='SCALE'); sc_.inputs[3].default_value = 1 / 3.0
    nt.ln(cv, sc_); nt.ln(sc_, fl); nt.ln(fl, nz)
    lit = nt.new('ShaderNodeMath', operation='GREATER_THAN', i_1=0.72); nt.l.new(nz.outputs['Value'], lit.inputs[0])
    win = nt.new('ShaderNodeMath', operation='SUBTRACT', i_0=1.0); nt.l.new(br.outputs['Fac'], win.inputs[1])
    mu = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(lit, mu); nt.ln(win, mu, 0, 1)
    # roofs/top faces dark: use normal z
    gm = nt.new('ShaderNodeNewGeometry'); nsp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(gm.outputs['Normal'], nsp.inputs[0])
    side = nt.new('ShaderNodeMath', operation='LESS_THAN', i_1=0.5); nt.l.new(nsp.outputs[2], side.inputs[0])
    mu2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(mu, mu2); nt.ln(side, mu2, 0, 1)
    st = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=float(os.environ.get('WIN', '1.6'))); nt.ln(mu2, st)
    em = nt.new('ShaderNodeEmission'); nt.l.new(br.outputs['Color'], em.inputs[0]); nt.ln(st, em, 0, 'Strength')
    bs = nt.new('ShaderNodeBsdfPrincipled'); bs.inputs['Base Color'].default_value = (0.03, 0.035, 0.045, 1); bs.inputs['Roughness'].default_value = 0.35
    ad = nt.new('ShaderNodeAddShader'); nt.ln(bs, ad, 0, 0); nt.ln(em, ad, 0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(ad, o)
    me.materials.append(m)
    return ob


def sh_s11():
    global UPD
    world_hdri('satara_night', strength=0.02)
    space_world(0.0) if False else None
    ggn_ground(); ggn_roads(); ggn_buildings()
    moon = sun(35, 140, 0.05, (0.6, 0.7, 1.0), 0.5)
    pH = gxy(*GHOME); pL = gxy(*GLOST)
    # home pin (gold) + blue dot + red trail + km label
    home = map_pin('home', (1.0, 0.72, 0.25), es=5.0)
    hx = glow_mat('NOEM_hx', (1.0, 0.1, 0.05), 12.0, 'hxA')
    xr = link(bpy.data.objects.new('hxroot', None))
    curve_obj('hx1', [(-1, 0, -1), (1, 0, 1)], 0.16, hx, sides=6).parent = xr
    curve_obj('hx2', [(-1, 0, 1), (1, 0, -1)], 0.16, hx, sides=6).parent = xr
    dm = glow_mat('NOEM_dot', (0.05, 0.35, 1.0), 16.0)
    dot = sph('dot', 1.0, (0, 0, 0), mat=dm, sub=3)
    halo = glow_mat('NOEM_halo', (0.2, 0.55, 1.0), 3.0, 'haloA')
    hr = curve_obj('halo', [(math.cos(a), math.sin(a), 0) for a in np.linspace(0, math.tau, 64)], 0.08, halo, cyclic=True, sides=6)
    # drift path: slight curve
    path = []
    for u in np.linspace(0, 1, 120):
        p = pH.lerp(pL, u) + Vector((700 * math.sin(math.pi * u), 0, 0)) ; p.z = 30
        path.append(p)
    tr = beam_line_mat('NOEM_trl', (1.0, 0.16, 0.08), 10.0, prog_name='trP', alpha_name='trA', dash=60.0)
    trail = curve_obj('trail', [tuple(p) for p in path], 22.0, tr, sides=6)
    lab = glow_mat('NOEM_klab', (1.0, 0.82, 0.45), 9.0, 'klA')
    kl = _txt('klab', '+0.0 km', 1.0, (0, 0, 0), (0, 0, 0), lab, font='uix.ttf')
    c = camera(30, (5.0, 200000))
    TD0, TD1 = 2.25, 3.65; TX = 5.94
    def ppos(u):
        u = clamp(u); i = min(int(u * 119), 118); f_ = u * 119 - i
        return path[i].lerp(path[i + 1], f_)
    def upd(f):
        t = tfr(f); T = NF / 25.0
        u = eio((t - TD0) / (TD1 - TD0))
        dp = ppos(u)
        # camera: oblique over Cyber City -> follow -> rise to show both
        k1 = eio((t - 2.0) / 2.0); k2 = eio((t - 3.9) / 2.6)
        tgtA = pH + Vector((0, 300, 0)); tgtB = dp; tgtC = pH.lerp(pL, 0.5)
        tgt = tgtA.lerp(tgtB, k1).lerp(tgtC, k2)
        offA = Vector((1500, -2600, 1500)) + Vector((-300, 500, -250)) * clamp(t / 2.0)
        offB = Vector((3500, -7000, 6500)); offC = Vector((5000, -13000, 15500))
        off = offA.lerp(offB, k1).lerp(offC, k2)
        loc = tgt + off
        look(c, loc, tgt)
        # marker sizes stay readable
        def scl(p, k_): return (loc - p).length * k_
        s_d = scl(dp, 0.009)
        dot.location = dp + Vector((0, 0, s_d)); dot.scale = (s_d,) * 3
        pulse = ramp(t, 2.05, 2.15) * (1 - ramp(t, 2.15, 2.9))
        hr.location = dp + Vector((0, 0, 5)); hr.scale = (s_d * (1.6 + 3.5 * (t % 1.0 if t < TD0 else 0.6) + 4 * pulse),) * 3
        setv('haloA', 0.8 * (1 - (t % 1.0)) if t < TD0 else 0.5 + pulse)
        s_h = scl(pH, 0.0016) / 0.085
        home.location = pH + Vector((scl(pH, 0.03), scl(pH, 0.012), 0)); home.scale = (s_h * 0.085 / 0.085,) * 3
        home.scale = (scl(pH, 0.05) / 0.085,) * 3
        xr.location = home.location + Vector((0, 0, scl(pH, 0.035))); xr.scale = (scl(pH, 0.022),) * 3
        face_cam(xr, loc); xr.rotation_euler.rotate_axis('X', math.radians(90))
        setv('hxA', ease((t - TX) / 0.12))
        setv('trP', u * 0.999); setv('trA', ramp(t, TD0, TD0 + 0.1))
        km = 11.0 * u
        kl.data.body = f'+{km:.1f} km'
        kl.location = dp + Vector((0, 0, scl(dp, 0.075))); kl.scale = (scl(dp, 0.06),) * 3; face_cam(kl, loc)
        setv('klA', ramp(t, TD0, TD0 + 0.15))
    UPD = upd


# ---------------------------------------------------------------- B32 Sriharikota night: GSLV-F18 ignition on '3 December', liftoff on 'NVS-03'
def gslv(name='gslv'):
    root = link(bpy.data.objects.new(name, None))
    wh = principled_mat('gs_white', (0.78, 0.78, 0.76), 0.42); wh['sk'] = 'paint'
    gr = principled_mat('gs_grey', (0.32, 0.33, 0.34), 0.5); gr['sk'] = 'paint'
    bk = principled_mat('gs_black', (0.02, 0.02, 0.022), 0.5)
    ns = principled_mat('gs_nozzle', (0.18, 0.15, 0.13), 0.35, 1.0); ns['sk'] = 'metal'
    def part(nm, prof, mat):
        o = lathe(nm, prof, seg=48, mat=mat, cap_bot=True, cap_top=True); o.parent = root; return o
    # core S139 (2.8 m) + GS2 (2.8 m) + CUS (2.8 m) + 3.4 m ogive fairing; overall ~51 m
    part('core', [(1.4, 2.0), (1.4, 22.0)], gr)
    part('inter1', [(1.4, 22.0), (1.42, 23.0)], wh)
    part('gs2', [(1.42, 23.0), (1.42, 34.5)], wh)
    part('inter2', [(1.42, 34.5), (1.42, 35.2)], bk)
    part('cus', [(1.42, 35.2), (1.42, 41.0), (1.7, 42.2)], wh)
    fp = [(1.7, 42.2), (1.7, 46.5)] + [(1.7 * math.cos(a) ** 0.9, 46.5 + 5.0 * math.sin(a)) for a in np.linspace(0.05, math.pi / 2 - 0.02, 14)] + [(0.0, 51.6)]
    part('fairing', fp, wh)
    part('noz0', [(0.5, 2.0), (0.9, 0.4)], ns)
    # 4 L40 strap-ons
    for i in range(4):
        a = math.pi / 4 + i * math.pi / 2
        x, y = 2.55 * math.cos(a), 2.55 * math.sin(a)
        sb = lathe(f'L40_{i}', [(1.05, 2.0), (1.05, 19.0)] + [(1.05 * math.cos(q), 19.0 + 3.0 * math.sin(q)) for q in np.linspace(0.1, math.pi / 2 - 0.02, 10)] + [(0.0, 22.0)], seg=40, mat=wh, cap_bot=True, cap_top=True)
        sb.parent = root; sb.location = (x, y, 0)
        nz = lathe(f'L40n_{i}', [(0.45, 2.0), (0.75, 0.6)], seg=32, mat=ns, cap_bot=False); nz.parent = root; nz.location = (x, y, 0)
        st = box(f'L40b_{i}', (0.25, 0.25, 1.0), (x * 0.78, y * 0.78, 18.5), mat=gr); st.parent = root
    # markings
    blu = principled_mat('gs_ink', (0.02, 0.06, 0.25), 0.5); blu['sk'] = 'clean'
    t = _txt('gsl_isro', 'ISRO', 1.05, (0, -1.73, 45.0), (math.radians(90), 0, 0), blu, font='uix.ttf'); t.parent = root
    t.rotation_euler = (math.radians(90), math.radians(90), 0)
    t.location = (0, -1.715, 44.2); t.rotation_euler = (math.radians(90), 0, 0)
    t2 = _txt('gsl_name', 'GSLV', 0.9, (0, -1.44, 30.0), (math.radians(90), 0, 0), blu, font='uix.ttf'); t2.parent = root
    t2.rotation_euler = (math.radians(90), 0, math.radians(0)); t2.data.body = 'G\nS\nL\nV'; t2.data.space_line = 0.85
    t2.location = (0, -1.435, 29.5)
    # tricolour band on CUS
    for k, cc in enumerate(((1.0, 0.45, 0.1), (0.9, 0.9, 0.88), (0.05, 0.45, 0.1))):
        part(f'flag{k}', [(1.425, 39.4 - k * 0.35), (1.425, 39.75 - k * 0.35)], principled_mat(f'gs_f{k}', cc, 0.45))
    return root


def launch_tower(x0):
    st = principled_mat('twr', (0.32, 0.12, 0.08), 0.55, 0.3); st['sk'] = 'metal'
    tw = link(bpy.data.objects.new('tower', None))
    W, H = 9.0, 62.0
    for cx in (-W / 2, W / 2):
        for cy in (-W / 2, W / 2):
            box(f'tc{cx}{cy}', (0.5, 0.5, H), (x0 + cx, cy, H / 2), mat=st).parent = tw
    for z in np.arange(3.0, H, 4.0):
        for (a, b) in (((-1, -1), (1, -1)), ((-1, 1), (1, 1)), ((-1, -1), (-1, 1)), ((1, -1), (1, 1))):
            p0 = Vector((x0 + a[0] * W / 2, a[1] * W / 2, z)); p1 = Vector((x0 + b[0] * W / 2, b[1] * W / 2, z))
            curve_obj(f'tb{z}{a}{b}', [tuple(p0), tuple(p1)], 0.14, st, sides=4).parent = tw
            curve_obj(f'td{z}{a}{b}', [tuple(p0), tuple(p1 + Vector((0, 0, 4.0)))], 0.08, st, sides=4).parent = tw
    for z in (24.0, 36.0, 46.0):
        arm = box(f'arm{z}', (x0 - 2.0, 1.2, 0.8), ((x0 - W / 2) / 2 + 0.5, 0, z), mat=st); arm.parent = tw
    for z in np.arange(6.0, H, 9.0):
        point(f'twl{z}', (x0 - W / 2 - 0.4, -W / 2 - 0.4, z), 900.0, (1.0, 0.85, 0.6), 0.3)
    return tw


def sh_s13():
    global UPD
    world_hdri('rogland_clear_night', strength=0.12, tint=(0.5, 0.6, 1.0), stars=2.5)
    pad = box('pad', (60, 60, 2.0), (0, 0, -1.0), mat=tex_mat('padc', 'concrete_floor_worn_001', scale=0.08, val=0.6))
    gnd = plane('gnd', 3000, 3000, (0, 0, -1.5), mat=principled_mat('scrub', (0.02, 0.025, 0.018), 0.9))
    pit = box('pit', (14, 30, 6), (0, 12, -3.5), mat=principled_mat('pitm', (0.05, 0.05, 0.05), 0.8))
    R = gslv(); R.location = (0, 0, 2.0)
    launch_tower(13.5)
    # floodlights from far masts (blue-white) + warm fill
    for i, (x, y) in enumerate(((-120, -80), (110, -90), (-60, 140))):
        spot(f'flood{i}', (x, y, 45), (0, 0, 26), 9e6, (0.8, 0.88, 1.0), ang=10, blend=0.4, r=2.0)
    # exhaust: core + strap-on flames (emissive cones) and billowing glowing smoke clouds
    fl = glow_mat('NOEM_flame', (1.0, 0.72, 0.35), 0.0)
    flames = []
    for i, (x, y) in enumerate([(0, 0)] + [(2.55 * math.cos(math.pi / 4 + k * math.pi / 2), 2.55 * math.sin(math.pi / 4 + k * math.pi / 2)) for k in range(4)]):
        fo = lathe(f'flame{i}', [(0.7, 0.0), (1.1, -3.0), (0.9, -7.0), (0.3, -12.0), (0.0, -14.0)], seg=24, mat=fl, cap_bot=False, cap_top=True)
        fo.parent = R; fo.location = (x, y, 0.5); fo.scale = (1, 1, 0.01); flames.append(fo)
    sm1 = smoke_mat('smkL', dens=3.5, col=(0.75, 0.72, 0.7), scale=1.6, rise=0.25, seed=2.0, glow=14.0, glow_col=(1.0, 0.45, 0.15), cone=0.6)
    s1 = vol_cyl('smkL', (0, -18, -2), 26.0, 26.0, sm1, tilt=(math.radians(68), 0, 0))
    sm2 = smoke_mat('smkR', dens=3.0, col=(0.75, 0.72, 0.7), scale=1.6, rise=0.25, seed=7.0, glow=10.0, glow_col=(1.0, 0.45, 0.15), cone=0.6)
    s2 = vol_cyl('smkR', (0, 18, -2), 26.0, 26.0, sm2, tilt=(math.radians(-68), 0, 0))
    vent = smoke_mat('vent', dens=0.8, col=(0.9, 0.92, 0.95), scale=2.2, rise=0.4, seed=11.0, cone=0.4)
    v1 = vol_cyl('vent', (1.5, -1.5, 41.5), 1.2, 9.0, vent, tilt=(math.radians(25), math.radians(-40), 0))
    fire_l = point('firel', (0, 0, -1.0), 0.0, (1.0, 0.55, 0.2), 3.0)
    c = camera(28, (0.5, 8000))
    TI, TL = 0.44, 2.02
    def upd(f):
        t = tfr(f); T = NF / 25.0; k = eio(t / T)
        ig = ease((t - TI) / 0.25)
        lift = 0.0 if t < TL else 0.5 * 22.0 * (t - TL) ** 2
        R.location.z = 2.0 + lift
        fl_ = 0.85 + 0.15 * math.sin(t * 47) * math.sin(t * 31)
        set_em('NOEM_flame', 60.0 * ig * fl_)
        for fo in flames: fo.scale = (1.0, 1.0, max(0.01, ig * (0.7 + 0.3 * fl_) * (1.0 + 0.6 * ramp(t, TL - 0.3, TL + 0.3))))
        fire_l.data.energy = 2.5e6 * ig * fl_
        for nm, s_ in (('smkL', s1), ('smkR', s2)):
            setv(nm + '_t', t); setv(nm + '_d', 3.5 * ramp(t, TI + 0.05, TI + 0.9))
            s_.hide_render = t < TI + 0.02
            g = ramp(t, TI, TI + 1.2); s_.scale = (lerp(4.0, 26.0, g), lerp(4.0, 26.0, g), lerp(2.0, 13.0, g))
        setv('vent_t', t); setv('vent_d', 0.8 * (1 - ramp(t, TI, TI + 0.6)))
        # low hero angle, tilt up from engines to fairing as it lifts
        loc = Vector((-34.0, -72.0, 1.2)).lerp(Vector((-30.0, -64.0, 0.8)), k)
        tgt = Vector((0, 0, lerp(14.0, 31.0, eio((t - 0.2) / (T - 0.2))) + lift * 0.8))
        look(c, loc, tgt)
    UPD = upd


# ---------------------------------------------------------------- Unlimited-SVG (Baidu) layered portrait -> stacked 3D relief
def svg_relief(path, height=1.88, depth=0.16, ext=0.0009, rough=0.55):
    """import a layered SVG (from baidu/Unlimited-SVG), normalise it to `height`, and stack every path as its own
    extruded slab in document order (back -> front along local +Z). Returns (root, [(obj, z_rest), ...])."""
    before = set(bpy.data.objects)
    bpy.ops.import_curve.svg(filepath=path)
    objs = [o for o in bpy.data.objects if o not in before and o.type == 'CURVE']
    objs.sort(key=lambda o: int(o.name.rsplit('.', 1)[1]) if '.' in o.name and o.name.rsplit('.', 1)[1].isdigit() else 0)
    root = link(bpy.data.objects.new('svroot', None))
    if not objs: return root, []
    xs, ys = [], []
    for o in objs:
        for c in o.bound_box: v = o.matrix_world @ Vector(c); xs.append(v.x); ys.append(v.y)
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2; s = height / max(1e-6, max(ys) - min(ys))
    N = len(objs); dz = depth / max(1, N - 1); out = []; mcache = {}
    for i, o in enumerate(objs):
        for c_ in bpy.context.scene.collection.children:
            if o.name in c_.objects: c_.objects.unlink(o)
        if o.name not in bpy.context.scene.collection.objects: bpy.context.scene.collection.objects.link(o)
        o.data.dimensions = '2D'; o.data.fill_mode = 'BOTH'; o.data.extrude = ext; o.data.resolution_u = 6
        col = tuple(o.data.materials[0].diffuse_color[:3]) if o.data.materials else (0.5, 0.5, 0.5)
        key = tuple(round(c, 2) for c in col)
        if key not in mcache:
            m = principled_mat(f'svl_{len(mcache)}', col, rough); m['sk'] = 'clean'; mcache[key] = m
        o.data.materials.clear(); o.data.materials.append(mcache[key])
        o.parent = root; o.location = ((o.location.x - cx) * s, (o.location.y - cy) * s, i * dz); o.scale = (s, s, s)
        o.visible_glossy = False
        out.append((o, i * dz))
    print('SVGRELIEF', N, 'scale', round(s, 2), [round(v, 3) for v in objs[-1].dimensions], flush=True)
    return root, out


def _srgb2lin(h):
    c = [int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c)


def svg_relief_layers(d, height=1.86, depth=0.22, ext=0.0035, min_op=0.2):
    """build a Baidu Unlimited-SVG redraw (split by svg/split.py) as a physical layered relief:
    fills -> extruded slabs, strokes -> bevelled tubes, stacked back->front in drawing order."""
    meta = json.load(open(f'{d}/layers.json')); L = meta['layers']
    root = link(bpy.data.objects.new('svroot', None)); out = []; mats = {}
    px = 0.0254 / 90.0
    keep = [l for l in L if l['op'] >= (min_op if l['kind'] == 'fill' else 0.3) and not l.get('filt') and l.get('gid') not in ('cheek', 'vignette')]
    N = len(keep); dz = depth / max(1, N - 1)
    built = []
    for i, l in enumerate(keep):
        before = set(bpy.data.objects)
        bpy.ops.import_curve.svg(filepath=f"{d}/{l['file']}")
        new = [o for o in bpy.data.objects if o not in before and o.type == 'CURVE']
        for c_ in list(bpy.data.collections):
            if c_.name.startswith(l['file']): 
                for o in list(c_.objects): c_.objects.unlink(o)
                bpy.data.collections.remove(c_)
        for o in new:
            if o.name not in bpy.context.scene.collection.objects: bpy.context.scene.collection.objects.link(o)
            built.append((o, l, i))
    if not built: return root, []
    bg = [o for o, l, i in built if l['file'] == 'L0000.svg'] or [built[0][0]]
    bb = [bg[0].matrix_world @ Vector(c) for c in bg[0].bound_box]
    x0, x1 = min(v.x for v in bb), max(v.x for v in bb); y0, y1 = min(v.y for v in bb), max(v.y for v in bb)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; s = height / max(1e-6, y1 - y0)
    for o, l, i in built:
        key = (l['col'], l['op'])
        if key not in mats:
            m = principled_mat(f'svl_{len(mats)}', _srgb2lin(l['col']), 0.62); m['sk'] = 'clean'
            bs = m.node_tree.nodes.get('Principled BSDF')
            if bs and l['op'] < 0.98: bs.inputs['Alpha'].default_value = l['op']
            mats[key] = m
        cu = o.data; cu.materials.clear(); cu.materials.append(mats[key]); cu.resolution_u = 8
        if l['kind'] == 'stroke':
            cu.dimensions = '3D'; cu.fill_mode = 'FULL'; cu.extrude = 0.0
            cu.bevel_depth = max(0.4, l['sw']) * px / 2.0; cu.bevel_resolution = 2
        else:
            cu.dimensions = '2D'; cu.fill_mode = 'BOTH'; cu.extrude = ext / s
        o.parent = root; o.scale = (s, s, s)
        o.location = (o.location.x * s - cx * s, o.location.y * s - cy * s, i * dz)
        o.visible_glossy = False
        out.append((o, i * dz))
    print('SVGLAYERS', len(L), 'kept', N, 'objs', len(out), 'scale', round(s, 2), flush=True)
    return root, out

# ======================================================================= build + render
BUILD = {k: globals()['sh_' + k.lower()] for k in SHOTS if ('sh_' + k.lower()) in globals()}
BUILD[SID]()
smart_pass()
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
