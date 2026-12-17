import bpy, sys, os, math, json, random
import numpy as np
from mathutils import Vector, Euler, Matrix, Quaternion

argv = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = argv[0], argv[1], float(argv[2]), int(argv[3])
FRAME = int(argv[4]) if len(argv) > 4 else None
A = os.environ.get('ASSETS', '/home/user/reel63/assets')
OUT = os.environ.get('OUT', f'/home/user/reel63/build/st')
LOW = bool(os.environ.get('LOWMEM'))
SHOTS = {'S01': (0, 122), 'S02': (122, 200), 'S03': (200, 316), 'S04': (316, 446), 'S05': (446, 596), 'S06': (596, 678),
         'S07': (678, 780), 'S08': (780, 928), 'S09': (928, 995), 'S10': (995, 1110), 'S11': (1110, 1235), 'S12': (1235, 1360),
         'S13': (1360, 1486), 'S14': (1486, 1712), 'T0': (0, 10), 'T1': (0, 10), 'T2': (0, 10), 'T3': (0, 10)}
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

# ======================================================================= reel63 shots
def sh_t0():
    """model lineup test: olive repaint, camo, soldiers"""
    global UPD
    sky('kloofendal_48d_partly_cloudy_puresky', sun_az=-60, strength=1.0)
    sun(35, -60, 4.0, (1.0, 0.9, 0.78))
    g = plane('gnd', 400, 400, (0, 0, 0), mat=tex_mat('gnd', 'raked_dirt', scale=0.25))
    c1 = vehicle('cent', 'cent', (-9, 0, 0), yaw=-90, dark=('tire',))
    m48 = vehicle('m48', 'm48', (0, 0, 0), yaw=-90, col=(0.11, 0.10, 0.06), texcol=(0.26, 0.24, 0.15), dark=('29',))
    t59 = vehicle('t59', 't59', (9, 0, 0), yaw=90, col=(0.10, 0.11, 0.06), texcol=(0.25, 0.26, 0.14))
    hu = vehicle('hunter', 'hunter', (-6, 14, 0), yaw=0, paint='camo')
    gn = vehicle('gnat', 'gnat', (8, 14, 0), yaw=0, paint='camo')
    for i, ps in enumerate(['attention', 'relaxed', 'aim', 'binocs']):
        soldier(f'sol{i}', (-3 + i * 1.2, -6, 0), face_deg=-90, pose=ps, helmet=(i == 2))
    c = camera(40)
    tv = os.environ.get('TV', 'all')
    V_ = {'all': ((6, -34, 9), (0, 3, 1.2), 40), 'cent': ((-15, -9, 3), (-9, 0, 1.4), 50), 'm48': ((5, -9, 2.5), (0, 0, 1.4), 45),
          'hunter': ((-12, 4, 5), (-6, 14, 1.4), 45), 'gnat': ((14, 6, 4), (8, 14, 1.4), 45), 'sol': ((-0.6, -12, 1.4), (-1.2, -6, 0.9), 45), 'sols': ((3.5, -8.5, 1.4), (-1.2, -6, 0.9), 40)}[tv]
    c.data.lens = V_[2]; look(c, V_[0], V_[1])
    def upd(f): pass
    UPD = upd


def sh_t1():
    """fire / smoke / desert test"""
    global UPD
    sky('qwantani_dawn_puresky', sun_az=150, strength=1.0)
    sun(8, 150, 3.0, (1.0, 0.7, 0.45))
    d, hf = desert(size=1200, n=200, amp=5.0, flat_r=40)
    c1 = vehicle('t59', 't59', (0, 0, float(hf(np.array([0.0]), np.array([0.0]))[0]) - 0.2), yaw=30, col=(0.10, 0.11, 0.06), texcol=(0.25, 0.26, 0.14))
    fd = fire('a', (0, 0, 2.0), r=1.1, h=3.2, strength=14, smoke_h=24, smoke_r=6.0, seed=1.0)
    c = camera(50)
    look(c, (14, -24, 3), (0, 0, 6.0))
    if os.environ.get('HIDE'): fd[os.environ['HIDE']].hide_render = True
    def upd(f): fire_tick(fd, f)
    UPD = upd


# ---------------------------------------------------------------- S01: macro — the Instrument, a signature (0-4.9 s)
def sh_s01():
    global UPD
    ramna_light(az=200.0, elev=13.0, k=0.9)
    doc, sig = surrender_set(signed=1, people=True, crowd=False)
    crowd_ring(center=(0, 1.0), r0=12.0, r1=22.0, n=70, gap=(240, 300), face=(0, 0))
    tree_ring(center=(0, 0), r0=70, r1=140, n=30)
    pen = prop_fit('pen', 'pen', 0.142, loc=(0, 0, 0), ground=False)
    pen.rotation_euler = (0, 0, math.radians(-40))
    obS, W3 = sig['R']
    info = json.load(open(f'{A}/gen/instrument.json'))
    t0 = doc_pt(doc, 0.5, 0.925); t1 = W3[len(W3) // 2]
    c = camera(60, (0.005, 2000))
    F0, F1 = 74, 116
    def pen_at(f):
        if f < F0:
            k = ease((f - 40) / (F0 - 40))
            return W3[0] + Vector((0.05, -0.03, 0.06)) * (1 - k)
        if f <= F1:
            p = (f - F0) / (F1 - F0); fi = p * (len(W3) - 1); i = min(len(W3) - 2, int(fi))
            return W3[i].lerp(W3[i + 1], fi - i)
        k = ease((f - F1) / 6.0)
        return W3[-1] + Vector((0.01, -0.01, 0.03)) * k
    def upd(f):
        u = eio(f / NF)
        p = clamp((f - F0) / (F1 - F0)); setv('sigR', p if f >= F0 else -0.01)
        pen.location = pen_at(f)
        tgt = t0.lerp(t1, eio(clamp((f - 4) / 92.0)))
        tgt = tgt.lerp(pen.location, 0.25 * ease((f - 70) / 30.0))
        off = Vector((-0.07, -0.16, 0.075)).lerp(Vector((-0.05, -0.13, 0.06)), u)
        look(c, tgt + off, tgt)
        dof(c, off.length, 2.8)
    UPD = upd


# ---------------------------------------------------------------- S02: crane-out over Ramna Race Course — "93,000" (4.9-8.0 s)
def sh_s02():
    global UPD
    ramna_light(az=200.0, elev=13.0)
    doc, sig = surrender_set(signed=1, people=True, crowd=True)
    setv('sigR', 1.0)
    pen = prop_fit('pen', 'pen', 0.142, loc=(0, 0, 0), ground=False)
    bpy.context.view_layer.update()
    pen.rotation_euler = (math.radians(-58), 0, math.radians(30)); pen.location = doc_pt(doc, 0.78, 0.30) + Vector((0, 0, 0.004))
    c = camera(30, (0.02, 5000))
    t0 = doc_pt(doc, 0.6, 0.4)
    haze_mat_all((0.95, 0.72, 0.50), 1 / 380.0)
    def upd(f):
        u = 1 - (1 - clamp(f / NF)) ** 2.4          # crane accelerates out then settles
        loc = Vector((0.16, -0.30, 1.40)).lerp(Vector((5.5, -19.0, 8.5)), u)
        tgt = t0.lerp(Vector((0.0, 2.0, 0.9)), min(1.0, u * 1.25))
        look(c, loc, tgt); c.data.lens = lerp(30, 34, u)
    UPD = upd


# ---------------------------------------------------------------- S13: Niazi's revolver on the signed Instrument (54.4-59.4 s)
def sh_s13():
    global UPD
    ramna_light(az=200.0, elev=12.0)
    doc, sig = surrender_set(signed=2, people=True, crowd=True)
    setv('sigR', 1.0); setv('sigL', 1.0)
    gun = prop_fit('webley', 'webley', 0.26, loc=(0, 0, 0), ground=False)
    bpy.context.view_layer.update()
    vs = world_verts(kids(gun)); zmin = vs[:, 2].min()
    gun.rotation_euler = (math.radians(90), 0, math.radians(-25))
    bpy.context.view_layer.update()
    vs = world_verts(kids(gun)); ctr = (vs.min(0) + vs.max(0)) / 2
    pc = doc_pt(doc, 0.45, 0.52)
    gun.location = gun.location + Vector((pc.x - ctr[0], pc.y - ctr[1], pc.z + 0.002 - vs[:, 2].min()))
    # lanyard: green cord coiled beside the butt
    lm = principled_mat('lanyard', (0.10, 0.16, 0.07), 0.8); lm['sk'] = 'prop'
    bpy.context.view_layer.update()
    vs = world_verts(kids(gun)); b = Vector((vs[:, 0].min(), (vs[:, 1].min() + vs[:, 1].max()) / 2, pc.z + 0.004))
    pts = [b + Vector((-0.02 - 0.05 * math.sin(t * 2.1) * (1 + t * 0.2), 0.04 * math.cos(t * 2.1) * (1 + 0.25 * t) - 0.01 * t, 0.003 * (1 + math.sin(t * 4)))) for t in np.linspace(0, 6.0, 120)]
    curve_obj('lanyard', pts, 0.0022, lm, sides=8)
    c = camera(55, (0.005, 3000))
    tg = Vector((pc.x, pc.y, pc.z + 0.02))
    def upd(f):
        u = eio(f / NF)
        a = math.radians(lerp(-130, -84, u)); r = lerp(0.66, 0.56, u); z = lerp(0.30, 0.24, u)
        loc = tg + Vector((math.cos(a) * r, math.sin(a) * r, z))
        look(c, loc, tg); dof(c, (loc - tg).length, 2.4)
    UPD = upd


# ---------------------------------------------------------------- S03: map — Operation Searchlight, 1 crore refugees (8.0-12.65 s)
REFUGEE_DEST = [(22.57, 88.36), (22.9, 88.0), (23.4, 88.5), (24.1, 88.25), (25.0, 88.1), (26.32, 89.45), (26.7, 88.4), (26.02, 89.97),
                (26.14, 91.74), (25.57, 91.89), (25.3, 90.6), (25.1, 92.4), (23.83, 91.28), (24.3, 91.9), (23.3, 91.5), (24.9, 92.8)]
REFUGEE_SRC = [(23.81, 90.41), (23.2, 89.2), (24.4, 88.9), (25.6, 89.3), (24.9, 90.4), (24.9, 91.8), (23.5, 91.1), (22.8, 89.6), (24.2, 90.0), (23.9, 89.5)]


def sh_s03():
    global UPD
    G = war_globe(ibev=0.0006)
    sa_outline('PAK', col=(1.0, 0.30, 0.18), st=5.0, alpha='pakA', step=2, bev=0.0009)
    sa_outline('BGD', col=(1.0, 0.22, 0.10), st=9.0, alpha='bgdA', step=1, k=3, bev=0.0008)
    sa_fill('BGD', col=(1.0, 0.08, 0.03), st=2.2, alpha='bgdF', step=1)
    rng = random.Random(11)
    flows = []
    for k, d in enumerate(REFUGEE_DEST):
        for j in range(2):
            s_ = REFUGEE_SRC[(k * 3 + j * 5) % len(REFUGEE_SRC)]
            s_ = (lerp(d[0], 23.81 + (s_[0] - 23.81) * 0.3, 0.55), lerp(d[1], 90.41 + (s_[1] - 90.41) * 0.3, 0.55))
            s2 = (s_[0] + rng.uniform(-0.12, 0.12), s_[1] + rng.uniform(-0.12, 0.12))
            d2 = (d[0] + rng.uniform(-0.15, 0.15), d[1] + rng.uniform(-0.15, 0.15))
            nm = f'fl{k}_{j}'
            curve_obj(nm, arc_pts(s2, d2, 50, lift=0.004, r=1.0045), 0.00045, flow_mat('NOEM_' + nm, (1.0, 0.78, 0.40), 7.0, nm + '_ph', 'flowA'), sides=5)
            flows.append((nm + '_ph', rng.uniform(0, 1), rng.uniform(0.5, 0.8)))
    camps = []
    for k, d in enumerate(REFUGEE_DEST):
        camps.append(pin(f'camp{k}', d[0], d[1], col=(1.0, 0.85, 0.6), r=0.0022, st=7.0, alpha='campA'))
    pin('dacca', 23.81, 90.41, col=(1.0, 0.35, 0.2), r=0.003, st=9.0, alpha='dacA')
    c = camera(35, (0.001, 100))
    def upd(f):
        u = eio(f / NF)
        orbit(c, lerp(16.0, 19.5, u), lerp(83.0, 88.6, u), lerp(2.05, 1.36, u), tgt_ll=(lerp(25.0, 24.3, u), lerp(80.5, 90.0, u)), tgt_r=lerp(0.85, 0.99, u))
        setv('pakA', 0.6 * (1 - ease((f - 40) / 30.0)) + 0.2)
        pulse = 0.75 + 0.25 * math.sin(f * 0.35)
        setv('bgdA', ease(f / 14.0) * pulse); setv('bgdF', 0.2 * ease(f / 20.0) * pulse); setv('dacA', ease(f / 10.0))
        fa = ease((f - 58) / 14.0); setv('flowA', fa)
        for ph, o, sp in flows: setv(ph, (o + f * sp / 25.0) % 1.0)
        setv('campA', ease((f - 70) / 20.0))
    UPD = upd


# ---------------------------------------------------------------- S12: map — Dacca encircled, 30 minutes (49.4-54.4 s)
THRUSTS = [
    [(23.40, 88.55), (23.17, 89.21), (23.45, 89.80), (23.72, 90.25)],     # II Corps — west (Jessore axis)
    [(25.90, 88.90), (25.20, 89.25), (24.80, 89.55), (24.10, 90.05)],     # XXXIII Corps — north-west
    [(25.50, 90.20), (24.90, 89.95), (24.25, 89.92), (23.95, 90.30)],     # 101 Comm Zone — north (Tangail)
    [(23.85, 91.30), (24.02, 91.00), (23.95, 90.75), (23.84, 90.52)],     # IV Corps — east (Meghna)
]


def sh_s12():
    global UPD
    G = war_globe(ibev=0.00035)
    sa_outline('BGD', col=(1.0, 0.86, 0.62), st=2.5, alpha='bgdA', step=1, k=3, bev=0.0004)
    sa_fill('BGD', col=(0.35, 0.05, 0.02), st=0.8, alpha='bgdF', step=1)
    heads = []
    for i, th in enumerate(THRUSTS):
        pts = path_pts(th, 90, r=1.0048)
        curve_obj(f'th{i}', pts, 0.0008, route_mat(f'NOEM_th{i}', (1.0, 0.55, 0.12), 2.5, f'thp{i}'), sides=8)
        heads.append(arrow_head(f'ah{i}', pts, size=0.005, alpha=f'ahA{i}', st=3.0, col=(1.0, 0.55, 0.12)))
    # naval blockade: dotted arc across the Bay
    bl = arc_pts((21.4, 88.6), (21.0, 92.0), 70, lift=0.0, r=1.0045)
    curve_obj('block', bl, 0.0005, flow_mat('NOEM_block', (0.55, 0.8, 1.0), 5.0, 'blk_ph', 'blkA'), sides=5)
    pin('dacca', 23.81, 90.41, col=(1.0, 0.95, 0.85), r=0.0032, st=10.0, alpha='dacA')
    pin('tangail', 24.25, 89.92, col=(0.7, 0.9, 1.0), r=0.0022, st=7.0, alpha='tanA')
    rp = ring_pulse('dacca', 23.81, 90.41, r=0.01, col=(1.0, 0.35, 0.15), st=8.0)
    # Tangail para-drop: canopies descending (small glowing domes)
    paras = []
    rng = random.Random(4)
    for k in range(9):
        la, lo = 24.25 + rng.uniform(-0.12, 0.12), 89.92 + rng.uniform(-0.12, 0.12)
        s_ = sph(f'para{k}', 0.0014, (0, 0, 0), glow_mat(f'NOEM_para', (0.85, 0.95, 1.0), 6.0, 'paraA'), 2)
        paras.append((s_, la, lo, rng.uniform(0, 12)))
    c = camera(35, (0.001, 100))
    def upd(f):
        u = eio(f / NF)
        orbit(c, lerp(19.0, 21.2, u), lerp(88.0, 89.6, u), lerp(1.30, 1.155, u), tgt_ll=(lerp(23.9, 23.85, u), lerp(90.0, 90.35, u)), tgt_r=1.0)
        setv('bgdA', 0.8); setv('bgdF', 0.35); setv('dacA', 1.0)
        for i in range(4):
            pr = ease((f - 6 - i * 7) / 55.0); setv(f'thp{i}', pr); setv(f'ahA{i}', ease((pr - 0.9) / 0.1))
        setv('blkA', ease((f - 20) / 20.0)); setv('blk_ph', (f / 40.0) % 1.0)
        k = ((f - 60) % 25) / 25.0 if f > 60 else 0.0
        rp.scale = (0.004 + 0.022 * k,) * 3; setv('ringA_dacca', (1 - k) * ease((f - 60) / 6.0))
        setv('tanA', ease((f - 15) / 10.0)); setv('paraA', ease((f - 12) / 8.0) * (1 - ease((f - 70) / 15.0)))
        for s_, la, lo, o in paras:
            h = max(0.0, 0.03 - (f - 12 - o) * 0.0006)
            s_.location = dirll(la, lo, 1.0055 + h)
    UPD = upd


# ---------------------------------------------------------------- Basantar, 16 Dec 1971 — Famagusta in the fog
def basantar_set(fire_k=1.0):
    sky('kloofendal_misty_morning_puresky', sun_az=60, strength=0.9, tint=(0.95, 0.97, 1.0))
    sun_at(14, 60, 0.9, (1.0, 0.85, 0.7), angle=6.0)
    field_ground()
    piv, tur, barrel = centurion('cent', (0, 0, 0), yaw=180.0)
    # Pattons emerging from the fog (heading toward -Y, i.e. at the Centurion)
    pts = [(-9, 46), (8, 62), (24, 88), (-24, 96), (40, 120)]
    pat = [patton(f'pat{i}', (x, y, 0), yaw=lerp(-8, 12, i / 4)) for i, (x, y) in enumerate(pts)]
    # burning Patton (already hit) on the right
    trees_scatter(0, 120, 160, 60, seed=9, clear_r=60)
    tufts(0, 20, 45, 160, seed=3, clear=((0, 0, 7.0),) + tuple((x, y, 5.0) for x, y in pts))
    # engine-deck fire (rear deck = world -Y side after yaw 180)
    fd = fire('deck', (0.2, -2.9, 1.98), r=0.85, h=2.2, strength=16.0 * fire_k, smoke_h=26.0, smoke_r=5.5, smoke_dens=3.2, seed=2.0, light=700 * fire_k)
    fd2 = fire('deck2', (-0.5, -3.6, 1.95), r=0.55, h=1.5, strength=12.0 * fire_k, seed=5.0, light=0)
    # a hit Patton burning in the distance
    fp = fire('patfire', (-26, 70, 1.6), r=1.0, h=3.0, strength=12.0, smoke_h=30.0, smoke_r=6.0, smoke_dens=3.0, seed=7.0, light=3000)
    haze_mat_all((0.62, 0.64, 0.66), 1 / 140.0)
    return piv, tur, barrel, pat, pts, [fd, fd2, fp]


def sh_s10():
    """wide low hero angle: burning Famagusta, Pattons out of the fog (39.8-44.4 s)"""
    global UPD
    piv, tur, barrel, pat, pts, fires = basantar_set()
    c = camera(26, (0.05, 3000))
    def upd(f):
        u = eio(f / NF)
        tur.rotation_euler = (0, 0, math.radians(lerp(-6, 2, ease((f - 10) / 90.0))))
        for i, p in enumerate(pat):
            p.location.y = pts[i][1] - f * 0.075
        for d in fires: fire_tick(d, f)
        look(c, Vector((-6.4, -12.6, 0.9)).lerp(Vector((-5.4, -10.6, 1.05)), u), Vector((0.6, 4.0, 2.4)).lerp(Vector((0.8, 6.0, 2.4)), u))
    UPD = upd


def sh_s11():
    """close on the turret: FAMAGUSTA, flames, the gun still firing (44.4-49.4 s)"""
    global UPD
    piv, tur, barrel, pat, pts, fires = basantar_set()
    bpy.context.view_layer.update()
    gun_dir = Vector((0, 1, 0))
    tip0 = muzzle_tip(barrel, gun_dir)
    fl = flash('muz', tip0 + gun_dir * 0.5, r=0.7, strength=60.0)
    TI = 1
    tgt_pat = pat[TI]
    ex = flash('hit', Vector((pts[TI][0], pts[TI][1], 1.8)), r=2.0, strength=40.0, col=(1.0, 0.55, 0.2))
    hy = pts[TI][1] - 8.6 - (96 + 9) * 0.075
    hf = fire('hitf', (pts[TI][0], hy, 1.6), r=1.0, h=2.6, strength=14.0, smoke_h=30.0, smoke_r=4.5, smoke_dens=1.0, seed=11.0, light=0, cone=0.25, smoke_tilt=(0, math.radians(10), 0))
    for o_ in (hf['obj'], hf['sobj']): o_.hide_render = True
    sm_m = smoke_mat('smk_muz', dens=0.0, col=(0.5, 0.48, 0.45), scale=1.5, rise=0.3, seed=1.0)
    smo = vol_cyl('muzsmoke', tip0 + gun_dir * 1.5 - Vector((0, 0, 1.6)), 2.5, 4.0, sm_m)
    c = camera(26, (0.05, 3000))
    FIRE = 96
    tipL = tur.matrix_world.inverted() @ (tip0 + gun_dir * 0.5)
    smL = tur.matrix_world.inverted() @ smo.location
    b0 = [o.location.copy() for o in barrel]
    def upd(f):
        u = eio(f / NF)
        tur.rotation_euler = (0, 0, math.radians(lerp(3.0, -8.4, eio(f / 85.0))))
        bpy.context.view_layer.update()
        fl['o'].location = tur.matrix_world @ tipL; smo.location = tur.matrix_world @ smL
        for i, p in enumerate(pat): p.location.y = pts[i][1] - 8.6 - min(f, 105 if i == TI else 9999) * 0.075
        for d in fires + [hf]: fire_tick(d, f)
        for o_ in (hf['obj'], hf['sobj']): o_.hide_render = f < 106
        setv(hf['s'] + '_d', 0.9 * ease((f - 106) / 18.0))
        # recoil
        k = 0.0
        if f >= FIRE: k = ease((f - FIRE) / 2.0) * (1 - ease((f - FIRE - 3) / 18.0))
        for o, l0 in zip(barrel, b0): o.location = l0 + Vector((0, 0.38 * k, 0))
        flash_set(fl, max(0.0, 1 - (f - FIRE) / 4.0) if f >= FIRE else 0.0, w=6000.0)
        setv('smk_muz_d', 1.1 * ease((f - FIRE) / 3.0) * (1 - ease((f - FIRE - 10) / 30.0)) if f >= FIRE else 0.0); setv('smk_muz_t', f / 25.0)
        ex['o'].location = tgt_pat.location + Vector((0, 0, 1.8))
        flash_set(ex, max(0.0, 1 - (f - FIRE - 9) / 8.0) if f >= FIRE + 9 else 0.0, w=60000.0)
        cam = Vector((-3.3, -10.2, 4.7)).lerp(Vector((-2.8, -9.0, 4.45)), u)
        tg = Vector((2.5, 10.0, 2.2))
        look(c, cam, tg)
        dof(c, (cam - Vector((-1.64, 0.37, 2.16))).length, 5.6)
    UPD = upd


# ---------------------------------------------------------------- S04: war room — "give me till winter" (12.6-17.8 s)
def outside_mat(name='outside'):
    """window backdrop: monsoon rain streaks -> winter fog (rainK 1->0), animate rain_t"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    tv = nt.new('ShaderNodeValue', name='rain_t')
    cm = nt.new('ShaderNodeCombineXYZ'); nt.l.new(_m(nt, 'MULTIPLY', tv.outputs[0], 9.0), cm.inputs[1])
    ad = nt.new('ShaderNodeVectorMath', operation='ADD'); nt.l.new(tc.outputs['Object'], ad.inputs[0]); nt.ln(cm, ad, 0, 1)
    mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (45.0, 0.9, 1.0); nt.l.new(ad.outputs[0], mp.inputs[0])
    nz = nt.new('ShaderNodeTexNoise', i_Scale=1.0, i_Detail=2.0); nt.ln(mp, nz)
    st = _mr(nt, nz.outputs['Fac'], 0.66, 0.78)
    sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sp.inputs[0])
    grad = _mr(nt, sp.outputs[1], -0.5, 0.5, 0.0, 1.0)
    rk = nt.new('ShaderNodeValue', name='rainK'); rk.outputs[0].default_value = 1.0
    sky_r = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(grad, sky_r.inputs[0])
    sky_r.inputs[6].default_value = (0.16, 0.19, 0.23, 1); sky_r.inputs[7].default_value = (0.30, 0.34, 0.40, 1)
    wet = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(_m(nt, 'MULTIPLY', st, 0.9), wet.inputs[0])
    nt.l.new(sky_r.outputs[2], wet.inputs[6]); wet.inputs[7].default_value = (0.75, 0.80, 0.86, 1)
    fog = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(grad, fog.inputs[0])
    fog.inputs[6].default_value = (0.78, 0.76, 0.72, 1); fog.inputs[7].default_value = (0.92, 0.90, 0.86, 1)
    mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(rk, mx, 0, 0); nt.l.new(fog.outputs[2], mx.inputs[6]); nt.l.new(wet.outputs[2], mx.inputs[7])
    em = nt.new('ShaderNodeEmission'); nt.l.new(mx.outputs[2], em.inputs[0])
    sv = nt.new('ShaderNodeValue', name='outS'); sv.outputs[0].default_value = 1.0; nt.ln(sv, em, 0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(em, o)
    m['smart_done'] = 1
    return m


def peaked_cap(name, loc, rz=0.0, s=1.0):
    """Indian Army officer's peaked cap (Service Dress): khaki crown, dark band, black visor, gilt badge"""
    crown_m = principled_mat(name + '_cr', (0.30, 0.27, 0.17), 0.85); crown_m['sk'] = 'prop'
    band_m = principled_mat(name + '_bd', (0.06, 0.05, 0.04), 0.6); band_m['sk'] = 'prop'
    vis_m = principled_mat(name + '_vs', (0.01, 0.01, 0.01), 0.18); vis_m['smart_done'] = 1
    gold = principled_mat(name + '_au', (0.85, 0.62, 0.25), 0.3, metal=1.0); gold['smart_done'] = 1
    root = link(bpy.data.objects.new(name, None))
    band = lathe(name + '_band', [(0.095 * s, 0.0), (0.097 * s, 0.045 * s)], 48, band_m, cap_bot=False)
    crown = lathe(name + '_crown', [(0.097 * s, 0.045 * s), (0.118 * s, 0.075 * s), (0.135 * s, 0.092 * s), (0.128 * s, 0.10 * s), (0.06 * s, 0.103 * s), (0.0, 0.104 * s)], 48, crown_m, cap_bot=False)
    # visor: flattened half-disc in front (+X), tilted down
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.098 * s, depth=0.004 * s, location=(0.045 * s, 0, 0.004 * s))
    vz = bpy.context.active_object; vz.name = name + '_visor'; vz.scale = (0.75, 1.0, 1.0); vz.rotation_euler = (0, math.radians(14), 0)
    vz.data.materials.append(vis_m)
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.017 * s, depth=0.004 * s, location=(0.098 * s, 0, 0.068 * s), rotation=(0, math.radians(72), 0))
    bd = bpy.context.active_object; bd.name = name + '_badge'; bd.data.materials.append(gold)
    for o in (band, crown, vz, bd): o.parent = root
    root.location = Vector(loc); root.rotation_euler = (0, 0, math.radians(rz))
    return root


def calendar_stack(loc, w=0.34, h=0.47, months=(4, 6, 8, 10, 12)):
    """wall calendar: pages hinge at the top edge; returns list of (pivot, page) front-first"""
    out = []
    for i, mo in enumerate(months):
        piv = link(bpy.data.objects.new(f'calp{mo}', None)); piv.location = Vector(loc) + Vector((0, -0.002 * (len(months) - i), 0))
        pg = plane(f'cal{mo}', w, h, (0, 0, 0), rot=(90, 0, 0), mat=doc_mat(f'calm{mo}', f'{A}/gen/cal_{mo:02d}.jpg'))
        pg.parent = piv; pg.location = (0, 0, -h / 2)
        out.append((piv, pg))
    # backing board + nail
    wm = principled_mat('calbk', (0.12, 0.09, 0.06), 0.7); wm['sk'] = 'prop'
    box('calback', (w + 0.02, 0.006, h + 0.03), Vector(loc) + Vector((0, 0.004, -h / 2)), wm)
    return out


def sh_s04():
    global UPD
    sky('qwantani_dusk_2_puresky', sun_az=90, strength=0.08)
    room(w=6.4, d=6.0, h=3.4)                      # back wall (window) at y=+3.0
    # outside backdrop behind the window
    out = plane('outside', 4.0, 3.2, (0, 3.9, 1.9), rot=(90, 0, 0), mat=outside_mat())
    win = area('Lwin', (0, 3.05, 1.95), (0, 0, 1.0), 260.0, (0.72, 0.80, 0.95), size=1.4, shape='RECTANGLE')
    win.data.size_y = 2.0
    # map table
    T = tabletop(w=2.3, d=1.6, z=0.80, loc=(0, 0.3))
    wmap = plane('warmap', 1.76, 1.32, (0, 0.3, 0.802), mat=doc_mat('warmap_m', f'{A}/gen/warmap.jpg'))
    wmap.rotation_euler = (0, 0, math.radians(1.5))
    # props on the table
    peaked_cap('cap', (0.78, -0.18, 0.80), rz=-150)
    stk = principled_mat('baton', (0.18, 0.08, 0.04), 0.35); stk['sk'] = 'prop'
    tip = principled_mat('baton_tip', (0.8, 0.78, 0.72), 0.25, metal=1.0); tip['smart_done'] = 1
    bt = cyl('baton', 0.0105, 0.56, (0.42, -0.25, 0.8105), stk, 24, rot=(0, 90, 18))
    for sx in (-1, 1):
        cyl(f'btip{sx}', 0.0125, 0.035, Vector((0.42, -0.25, 0.8105)) + Vector((math.cos(math.radians(18)), math.sin(math.radians(18)), 0)) * (0.28 * sx), tip, 24, rot=(0, 90, 18))
    ft = prop_fit('ftel', 'ftel', 0.30, loc=(-0.85, -0.15, 0.80))
    ft.rotation_euler = (0, 0, math.radians(30))
    lp = prop_fit('lamp', 'lamp', 0.55, loc=(-0.9, 0.85, 0.80))
    point('Llamp', (-0.9, 0.80, 1.22), 35.0, (1.0, 0.72, 0.42), r=0.05)
    bn = prop_fit('binoc', 'binoc', 0.17, loc=(0.55, 0.75, 0.80))
    # wooden pointer stick + red pins on the map
    pm = principled_mat('pinred', (0.6, 0.03, 0.02), 0.3); pm['smart_done'] = 1
    for k, (u, v) in enumerate(((0.56, 0.49), (0.48, 0.62), (0.64, 0.58), (0.40, 0.40), (0.60, 0.70))):
        x, y = (u - 0.5) * 1.76, 0.3 + (v - 0.5) * 1.32
        cyl(f'pinS{k}', 0.0012, 0.035, (x, y, 0.82), pm, 8); sph(f'pinH{k}', 0.006, (x, y, 0.838), pm, 2)
    # chairs
    for i, (x, y, r) in enumerate(((-0.6, -0.95, 10), (0.7, 1.45, 185))):
        ch = prop_fit(f'wchair{i}', 'chair', 0.95, loc=(x, y, 0), axis=2); ch.rotation_euler = (0, 0, math.radians(r))
    # the General: back to camera, looking out of the window
    soldier('gen', (0.25, 2.35, 0), face_deg=90.0, pose='relaxed', rifle_on=False)
    bpy.context.view_layer.update()
    gk = [o for o in bpy.data.objects['gen'].children_recursive if o.type == 'MESH']
    vs = world_verts(gk); zt = vs[:, 2].max(); top = vs[vs[:, 2] > zt - 0.06]
    cx, cy = top[:, 0].mean(), top[:, 1].mean()
    peaked_cap('gencap', (cx, cy + 0.01, zt - 0.075), rz=90, s=1.12)
    cals = calendar_stack((-1.25, 2.83, 2.35), w=0.46, h=0.64)
    c = camera(28, (0.02, 200))
    FL = [44, 62, 80, 98]
    def upd(f):
        u = eio(f / NF)
        setv('rain_t', f / 25.0)
        rk = 1.0 - ease((f - 40) / 70.0); setv('rainK', rk)
        setv('outS', lerp(0.55, 1.5, 1 - rk)); win.data.energy = lerp(110.0, 240.0, 1 - rk)
        win.data.color = Vector((0.72, 0.80, 0.95)).lerp(Vector((0.95, 0.92, 0.86)), 1 - rk)
        for i, (piv, pg) in enumerate(cals[:-1]):
            k = ease((f - FL[i]) / 7.0)
            piv.rotation_euler = (math.radians(-175 * k), 0, 0)
            pg.hide_render = k > 0.98
        cam = Vector((0.55, -0.55, 1.62)).lerp(Vector((-0.55, -2.55, 1.42)), u)
        tg = Vector((0.15, 0.45, 0.80)).lerp(Vector((-0.45, 2.4, 1.40)), ease(clamp((f - 10) / (NF - 10))))
        look(c, cam, tg)
        dof(c, (cam - tg).length, 4.0)
    UPD = upd


# ---------------------------------------------------------------- S05: 3 Dec 1971, dusk-night: PAF strikes 11 airbases (18.0-23.5 s)
def blast_pen(name, loc, yaw=0.0, w=17.0, d=17.0, h=3.4):
    """U-shaped earth revetment, open toward local -Y"""
    m = tex_mat('berm', 'mud_cracked_dry_03', 0.25, tint=(0.55, 0.50, 0.42))
    root = link(bpy.data.objects.new(name, None))
    parts = [((w + 6, 4.0, h), (0, d / 2 + 2.0, h / 2)), ((4.0, d, h), (-w / 2 - 2.0, 0, h / 2)), ((4.0, d, h), (w / 2 + 2.0, 0, h / 2))]
    for i, (sz, p) in enumerate(parts):
        b = box(f'{name}_{i}', sz, p, m, 1.2); b.parent = root
        bm = b.modifiers.new('sub', 'SUBSURF'); bm.levels = 1; bm.render_levels = 2
        dm = b.modifiers.new('disp', 'DISPLACE'); tx = bpy.data.textures.new(f'{name}_tx', 'CLOUDS'); tx.noise_scale = 1.5; dm.texture = tx; dm.strength = 0.35
    root.location = Vector(loc); root.rotation_euler = (0, 0, math.radians(yaw))
    return root


def sh_s05():
    global UPD
    sky('satara_night', sun_az=-60, strength=0.35, tint=(0.75, 0.85, 1.0))
    sun_at(28, -60, 0.10, (0.6, 0.7, 1.0), angle=1.0)        # moonlight
    ap = tex_mat('apron', 'concrete_floor_worn_001', 0.12, tint=(0.55, 0.55, 0.56))
    plane('apron', 900, 900, (0, 0, 0), mat=ap)
    # Hunter in its pen, nose toward the camera side (-Y)
    blast_pen('pen1', (0, 1.5, 0))
    hj = iaf_jet('hunter', 'hun', (0, 0.8, 0), yaw=0.0)
    blast_pen('pen2', (-30, 8.0, 0), yaw=8)
    gj = iaf_jet('gnat', 'gna', (-30, 7.0, 0), yaw=8, sc=0.8, span=7.4, length=11.0, fin=(4.6, 2.5), wing=(2.4, 1.0))
    # hangars (corrugated iron) far behind
    hm = tex_mat('hangar', 'corrugated_iron', 0.2, tint=(0.35, 0.36, 0.36))
    for i, x in enumerate((-80, -30, 30)):
        box(f'hangar{i}', (40, 30, 14), (x, 140, 7), hm)
    # runway edge lights receding
    rl = glow_mat('rwl', (1.0, 0.75, 0.35), 25.0)
    for k in range(40):
        for sx in (-1, 1):
            sph(f'rwl{k}_{sx}', 0.18, (60 + sx * 22, -120 + k * 12, 0.3), rl, 1)
    # sodium apron lamps on poles
    pm = principled_mat('pole', (0.08, 0.08, 0.08), 0.6)
    for i, (x, y) in enumerate(((14, -10), (-16, -14), (-44, -6), (9, -30))):
        cyl(f'pole{i}', 0.1, 9.0, (x, y, 4.5), pm, 12)
        point(f'Lsod{i}', (x, y, 9.0), 14000.0, (1.0, 0.55, 0.22), r=0.3)
        sph(f'sodb{i}', 0.25, (x, y, 9.0), glow_mat('sod', (1.0, 0.6, 0.3), 30.0), 2)
    # searchlights: beams sweeping the night sky
    beams = []
    for i, (x, y, a0, sp) in enumerate(((40, 60, 110, 0.6), (-60, 90, 70, -0.5), (90, 160, 130, 0.4), (-110, 30, 60, 0.35))):
        bp = beam(f'beam{i}', (x, y, 1.5), length=700, r_end=5.5, strength=0.45)
        beams.append((bp, a0, sp, i))
        sph(f'slamp{i}', 0.9, (x, y, 1.5), glow_mat('slampm', (0.85, 0.92, 1.0), 40.0), 2)
    # AA guns firing (tracers)
    tr = [tracer_stream('trA', (70, 40, 1.0), 120, 52, n=12, spd=0.9, seed=1), tracer_stream('trB', (-70, 70, 1.0), 60, 58, n=12, spd=0.8, seed=2),
          tracer_stream('trC', (20, 200, 1.0), 95, 45, n=10, spd=1.0, seed=3)]
    # bomb strike on the far runway at f42 -> fire
    ex = flash('bomb', Vector((-14, 95, 4.0)), r=7.0, strength=40.0, col=(1.0, 0.5, 0.15))
    fb = fire('rw', (-14, 95, 6.5), r=5.0, h=12.0, strength=16.0, smoke_h=75.0, smoke_r=12.0, smoke_dens=0.35, seed=3.0, light=2.0e4, cone=0.35, smoke_tilt=(math.radians(-14), math.radians(-6), 0))
    for o_ in (fb['obj'], fb['sobj']): o_.hide_render = True
    Lb = point('Lbomb', (-13, 88, 8.0), 0.0, (1.0, 0.5, 0.18), r=3.0)
    # jawan at the pen mouth looking up with binoculars
    soldier('j1', (4.2, -11.5, 0), face_deg=120.0, pose='binocs', rifle_on=False, helmet=True)
    soldier('j2', (-4.0, -10.0, 0), face_deg=80.0, pose='aim', rifle_on=True, helmet=True)
    haze_mat_all((0.03, 0.035, 0.05), 1 / 260.0)
    c = camera(36, (0.05, 4000))
    def upd(f):
        u = eio(f / NF)
        for bp, a0, sp, i in beams:
            aim(bp, a0 + 22 * math.sin(f / 25.0 * sp + i), 55 + 12 * math.sin(f / 25.0 * sp * 0.7 + i * 2))
        for d in tr: tracer_set(d, f, burst=(0, 9999))
        k = max(0.0, 1 - (f - 42) / 10.0) if f >= 42 else 0.0
        flash_set(ex, k, w=4.0e6)
        for o_ in (fb['obj'], fb['sobj']): o_.hide_render = f < 43
        fire_tick(fb, f)
        Lb.data.energy = (2.5e5 * ease((f - 42) / 4.0) * (0.85 + 0.15 * math.sin(f * 1.3))) if f >= 42 else 0.0
        cam = Vector((2.6, -24.0, 0.7)).lerp(Vector((1.2, -18.5, 1.0)), u)
        tg = Vector((0.0, 0.0, 4.6)).lerp(Vector((-2.0, 40.0, 16.0)), ease(clamp((f - 40) / (NF - 40))))
        look(c, cam, tg)
    UPD = upd


# ---------------------------------------------------------------- S06: Operation Trident — 3 missile boats at night (24.0-27.1 s)
def night_sea(hdri='qwantani_moonrise_puresky', moon_az=90.0, k=0.04, moon=False):
    sky(hdri, sun_az=moon_az, strength=k, tint=(0.6, 0.7, 1.0), stars=2.5)
    sun_at(14, moon_az, 0.7, (0.65, 0.72, 1.0), angle=0.6)
    if moon:
        d = Vector((math.cos(math.radians(14)) * math.cos(math.radians(moon_az)), math.cos(math.radians(14)) * math.sin(math.radians(moon_az)), math.sin(math.radians(14))))
        sph('moon', 28.0, d * 3000.0, glow_mat('NOEM_moon', (0.9, 0.93, 1.0), 6.0), 3)
    oc, md = storm_ocean(size=300.0, rep=4, scale=2.0, chop=1.2, wind=16.0, loc=(0, 150, 0), foam=False)
    return oc, md


def sh_s06():
    global UPD
    oc, md = night_sea(moon_az=60.0)
    SP = 0.62                                   # m / frame (~30 kn)
    boats = [osa_boat('osa0', (0, 0, -0.35)), osa_boat('osa1', (-34, -46, -0.35)), osa_boat('osa2', (30, -88, -0.35))]
    # Styx launch from the lead boat at f40: climbs then skims toward Karachi (+Y)
    L0 = Vector((0, 8.0, 3.5))
    mp = [L0 + Vector((-0.9 * d, 0.2 * d, 55 * (1 - math.exp(-d / 100.0)) - 0.00001 * d * d)) for d in np.linspace(0, 1500, 220)]
    lens = np.cumsum([0] + [(mp[i + 1] - mp[i]).length for i in range(len(mp) - 1)])
    smat = missile_mat('NOEM_styx', 'styxp', L=1.0, head=300.0, trail=2.5, decay=120.0)
    MP = np.array([tuple(p) for p in mp])
    def arc(sv): return Vector([float(np.interp(sv, lens, MP[:, k])) for k in range(3)])
    state = {'o': None}
    tcn = [n_ for n_ in smat.node_tree.nodes if n_.bl_idname == 'ShaderNodeSeparateXYZ'][0]
    umul = [l_.to_node for l_ in smat.node_tree.links if l_.from_node == tcn and l_.from_socket.name == 'X']
    ml = point('Lstyx', L0, 0.0, (1.0, 0.6, 0.25), r=0.6)
    c = camera(30, (0.05, 6000))
    def upd(f):
        u = eio(f / NF)
        md.time = f / 25.0
        dy = f * SP
        for b in boats:
            if 'y0' not in b: b['y0'] = b.location.y - dy
            b.location.y = b['y0'] + dy
            b.rotation_euler = (math.radians(0.8 * math.sin(f * 0.21 + b['y0'])), math.radians(1.2 * math.sin(f * 0.17 + b['y0'] * 0.3)), 0)
        # missile progress (metres along the curve), launched from the moving boat — curve parented offset
        if state['o'] is not None:
            me_ = state['o'].data; bpy.data.objects.remove(state['o']); bpy.data.meshes.remove(me_); state['o'] = None
        if f >= 40:
            s_ = (f - 40) * 2.5 + 0.5 * 0.35 * (f - 40) ** 2
            s0 = max(0.0, s_ - 170.0); s1 = max(s_, s0 + 0.6)
            o_ = curve_obj('styx', [arc(v) for v in np.linspace(s0, s1, 48)], 0.2, smat, sides=8)
            o_.location.y = 40 * SP; state['o'] = o_
            setv('styxp', s1 - s0)          # head at the end of the sub-tube; u * Lsub = metres
            umul[0].inputs[1].default_value = s1 - s0
            i = int(np.searchsorted(lens, s_)); i = min(i, len(mp) - 1)
            ml.location = mp[i] + Vector((0, 40 * SP, 0)); ml.data.energy = 2.0e5 * (1.0 if f > 41 else 0.5)
        else:
            setv('styxp', -1.0); ml.data.energy = 0.0
        cam = Vector((24.0, 70.0 + 0.85 * dy, 1.6)).lerp(Vector((21.0, 66.0 + 0.85 * dy, 2.0)), u)
        tg = Vector((-2.0, -20.0 + dy, 5.0)).lerp(Vector((-3.0, -18.0 + dy, 8.0)), ease(clamp((f - 36) / 44.0)))
        look(c, cam, tg)
    UPD = upd


# ---------------------------------------------------------------- S07: Khaibar sinks, Karachi burns (27.2-31.3 s)
def sh_s07():
    global UPD
    oc, md = night_sea(moon_az=150.0)
    # PNS Khaibar: burning, listing, settling by the bow (bow -Y raw)
    ds = prop('khaibar', 'destroyer', loc=(0, 0, 0), rot=(0, 0, 0), sc=1.6, ground=False)
    navy_paint(ds, col=(0.17, 0.18, 0.19), prefix='kh_')
    dpiv = link(bpy.data.objects.new('kh_piv', None))
    ds.parent = dpiv; dpiv.location = (0, 0, -1.6); dpiv.rotation_euler = (0, 0, math.radians(-62))
    f1 = fire('kh1', (0, 0, 0), r=3.2, h=9.0, strength=16.0, smoke_h=80.0, smoke_r=18.0, smoke_dens=2.6, seed=4.0, light=0, cone=0.3)
    f2 = fire('kh2', (0, 0, 0), r=2.2, h=6.0, strength=14.0, seed=9.0, light=0)
    for d_, ly in ((f1, -6.0), (f2, 14.0)):
        for k_ in ('obj', 'sobj'):
            if k_ in d_: d_[k_].parent = dpiv; d_[k_].location = Vector((0, ly, 7.0 + (0 if k_ == 'obj' else 4.0))) + (Vector((0, 0, d_[k_].scale.z)) if True else Vector())
    Lk = point('Lkh', (0, 0, 0), 9.0e4, (1.0, 0.45, 0.15), r=4.0); Lk.parent = dpiv; Lk.location = (0, 0, 14.0)
    # Karachi: Kemari oil tanks burning on the horizon
    tk_fires = []
    OIL = [(-260, 1300, 1.0, 380, 95, 30), (-150, 1390, 0.7, 260, 70, 24), (40, 1330, 1.25, 460, 120, 36), (150, 1440, 0.55, 220, 60, 20),
           (320, 1360, 0.9, 340, 85, 28)]
    for i, (x, y, k, sh_, sr_, lean) in enumerate(OIL):
        t_ = prop(f'oil{i}', 'tanks', loc=(x, y, 0), rot=(0, 0, i * 37), sc=1.6)
        tk_fires.append(fire(f'oilf{i}', (x, y, 14.0), r=14.0 * k ** 0.5, h=40.0 * k, strength=12.0, smoke_h=sh_, smoke_r=sr_, smoke_dens=0.45 + 0.1 * (i % 2),
                             seed=20 + i * 7.3, light=0, cone=0.22 + 0.04 * i, smoke_tilt=(math.radians(-6 + 3 * i), math.radians(lean), 0)))
    Lc = point('Lkar', (0, 1300, 60), 1.4e7, (1.0, 0.42, 0.12), r=40.0)
    land = tex_mat('kland', 'sand_01', 0.05, tint=(0.25, 0.22, 0.2))
    plane('karachi_shore', 3000, 800, (0, 1700, 0.6), mat=land)
    for i in range(60):
        x = -900 + i * 30 + (i * 37 % 11)
        box(f'kb{i}', (18, 20, 6 + (i * 13 % 17)), (x, 1500 + (i * 53 % 120), 4), principled_mat('kbld', (0.05, 0.045, 0.04), 0.9))
    ex = flash('styxhit', Vector((0, 0, 8.0)), r=9.0, strength=60.0, col=(1.0, 0.6, 0.25))
    ex['o'].parent = dpiv
    c = camera(35, (0.1, 9000))
    def upd(f):
        u = eio(f / NF)
        md.time = f / 25.0
        # list to starboard and settle by the bow
        dpiv.rotation_euler = (math.radians(-3.0 - 4.0 * u), math.radians(6.0 + 7.0 * u), math.radians(-62))
        dpiv.location.z = -1.6 - 2.4 * u
        for d_ in [f1, f2] + tk_fires: fire_tick(d_, f)
        flash_set(ex, max(0.0, 1 - f / 10.0), w=5.0e6)
        Lk.data.energy = 9.0e4 * (0.8 + 0.2 * math.sin(f * 1.1))
        cam = Vector((-70.0, -95.0, 4.0)).lerp(Vector((-48.0, -70.0, 6.5)), u)
        tg = Vector((-16.0, 0.0, 9.0)).lerp(Vector((-10.0, 220.0, 34.0)), ease(clamp((f - 30) / (NF - 30))))
        look(c, cam, tg)
    UPD = upd


# ---------------------------------------------------------------- S08: Longewala, night of 4-5 Dec — 120 vs 40 tanks (31.2-37.1 s)
TANK_COL = [(-14, 95), (6, 115), (-30, 140), (22, 160), (-8, 185), (36, 205), (-40, 220), (10, 245), (-22, 270), (48, 290)]


def longewala_set(night=True):
    d, hf = desert(size=2400, n=220, amp=4.0, flat_r=60, flat_c=(0, 0))
    zf = lambda x, y: float(hf(np.array([float(x)]), np.array([float(y)]))[0])
    # the post: crescent of sandbags facing north (+Y)
    for i, (a0, a1) in enumerate(((30, 65), (65, 115), (115, 150))):
        r = 5.0
        p0 = (r * math.cos(math.radians(a0)), r * math.sin(math.radians(a0)) - 2.2)
        p1 = (r * math.cos(math.radians(a1)), r * math.sin(math.radians(a1)) - 2.2)
        sandbag_wall(f'sb{i}', p0, p1, courses=7, seed=i, zf=zf)
    jawans = []
    for i, (x, y, pose) in enumerate(((-1.9, 1.75, 'aim'), (0.9, 2.15, 'aim'), (3.1, 1.15, 'binocs'))):
        soldier(f'lj{i}', (x, y, zf(x, y)), face_deg=90.0 + (x * -4), pose=pose, rifle_on=(pose == 'aim'), helmet=True)
    # Jonga with the 106 mm RCL
    jp = vehicle('jeep', 'jonga', (7.5, 0.5, zf(7.5, 0.5)), yaw=90.0, col=(0.07, 0.08, 0.045), texcol=(0.2, 0.21, 0.12))
    rcl = principled_mat('rcl', (0.06, 0.065, 0.045), 0.5); rcl['sk'] = 'army'
    cyl('rcl_tube', 0.085, 3.4, (7.5, 0.3, zf(7.5, 0.5) + 1.95), rcl, 24, rot=(-88, 0, 0))
    tanks = []
    for i, (x, y) in enumerate(TANK_COL):
        t = vehicle('t59', f'tk{i}', (x, y, zf(x, y) - 0.15), yaw=180.0 + (i % 3 - 1) * 6, col=(0.20, 0.19, 0.13), texcol=(0.32, 0.30, 0.2))
        tanks.append(t)
    return d, hf, zf, tanks


def sh_s08():
    global UPD
    sky('qwantani_moonrise_puresky', sun_az=120, strength=0.04, tint=(0.6, 0.7, 1.0), stars=2.5)
    sun_at(18, 120, 0.5, (0.6, 0.7, 1.0))
    d, hf, zf, tanks = longewala_set()
    # tank headlights / commander lamps
    for i, (x, y) in enumerate(TANK_COL[:7]):
        bpy.context.view_layer.update()
        for o_ in (spot(f'hl{i}', (x, y - 3.2, zf(x, y) + 1.4), (x * 0.6, y - 60, 0), 1.2e4, (1.0, 0.85, 0.6), ang=40, blend=0.6, r=0.2),
                   sph(f'hlb{i}', 0.18, (x, y - 3.4, zf(x, y) + 1.4), glow_mat('hlg', (1.0, 0.88, 0.65), 120.0), 2)):
            mw = o_.matrix_world.copy(); o_.parent = tanks[i]; o_.matrix_world = mw
    fl = [flare(f'fl{i}', (x, y, 160.0)) for i, (x, y) in enumerate(((-45, 90), (40, 150), (-5, 230)))]
    tr = [tracer_stream('ltr', (-1.0, 3.0, 1.5), 85, 1.2, n=8, spd=1.6, seed=5, col=(1.0, 0.4, 0.15))]
    haze_mat_all((0.03, 0.03, 0.04), 1 / 420.0)
    c = camera(32, (0.05, 5000))
    def upd(f):
        u = eio(f / NF)
        for i, t in enumerate(tanks):
            t.location.y = TANK_COL[i][1] - f * 0.05
        for i, (s_, L) in enumerate(fl):
            s_.location.z = 120.0 - (f + i * 40) * 0.25
            L.data.energy = 3.5e5 * (0.85 + 0.15 * math.sin(f * 0.9 + i))
        for d_ in tr: tracer_set(d_, f, burst=(60, 120))
        cam = Vector((-3.6, -4.6, zf(-3.6, -4.6) + 1.65)).lerp(Vector((-2.3, -3.0, zf(-2.3, -3.0) + 1.75)), u)
        tg = Vector((5.0, 60.0, 1.2)).lerp(Vector((5.5, 80.0, 2.2)), u)
        look(c, cam, tg)
        dof(c, (cam - Vector((1.0, 1.8, 1.4))).length, 5.6)
    UPD = upd


# ---------------------------------------------------------------- S09: dawn — Hunters strike the tank column (37.2-39.9 s)
def sh_s09():
    global UPD
    sky('qwantani_dawn_puresky', sun_az=-10, strength=0.9)
    sun_at(6, -10, 2.5, (1.0, 0.68, 0.42))
    d, hf, zf, tanks = longewala_set()
    fires = []
    for i in (0, 2, 3, 5):
        x, y = TANK_COL[i]
        fires.append(fire(f'tf{i}', (x, y - 1.0, zf(x, y) + 1.6), r=1.1, h=3.0, strength=12.0, smoke_h=40.0, smoke_r=8.0, smoke_dens=2.2, seed=i * 3.0, light=1500, cone=0.3))
    jets = [iaf_jet('hunter', f'hj{k}', (0, 0, 0), yaw=0.0) for k in range(2)]
    # rockets from the lead jet at f30 toward tank 4
    tx, ty = TANK_COL[4]
    rk = []
    for j in range(2):
        rm = None
        rk.append(rm)
    ex = flash('rkhit', Vector((tx, ty, zf(tx, ty) + 2.0)), r=4.0, strength=50.0)
    hf4 = fire('tf4', (tx, ty - 1.0, zf(tx, ty) + 1.6), r=1.3, h=3.5, strength=14.0, smoke_h=30.0, smoke_r=8.0, smoke_dens=2.0, seed=40.0, light=0, cone=0.3)
    for o_ in (hf4['obj'], hf4['sobj']): o_.hide_render = True
    haze_mat_all((0.62, 0.52, 0.45), 1 / 900.0)
    c = camera(45, (0.1, 8000))
    P0 = Vector((-380.0, 110.0, 24.0)); V = Vector((8.5, 0.9, -0.06))
    rpaths = []
    for j in range(2):
        s0 = P0 + V * 30 + Vector((0, 0, -1.5)) + Vector((0, (j - 0.5) * 3.0, 0))
        e0 = Vector((tx + (j - 0.5) * 2.0, ty, zf(tx, ty) + 1.0))
        pts = [s0.lerp(e0, t) for t in np.linspace(0, 1, 40)]
        RL = (e0 - s0).length
        rpaths.append(RL); curve_obj(f'rk{j}', pts, 0.12, missile_mat(f'NOEM_rk{j}', f'rkp{j}', col=(1.0, 0.7, 0.35), head=250.0, trail=1.0, decay=25.0, L=RL), sides=6)
    def upd(f):
        for i, t in enumerate(tanks): t.location.y = TANK_COL[i][1]
        for k, j in enumerate(jets):
            p = P0 + V * f + Vector((-28.0 * k, -22.0 * k, 6.0 * k))
            j.location = p
            j.rotation_euler = (math.radians(4), math.radians(-6 + 3 * math.sin(f * 0.08)), math.atan2(V.y, V.x) + math.pi / 2)
        for j in range(2):
            pr = clamp((f - 30 - j) / 9.0); setv(f'rkp{j}', pr * rpaths[j] if f >= 30 else -1.0)
        flash_set(ex, max(0.0, 1 - (f - 39) / 8.0) if f >= 39 else 0.0, w=6.0e5)
        for o_ in (hf4['obj'], hf4['sobj']): o_.hide_render = f < 40
        for d_ in fires + [hf4]: fire_tick(d_, f)
        cam = Vector((30.0, 50.0, zf(30, 50) + 1.6))
        jp = P0 + V * f
        tg = jp.lerp(Vector((tx, ty, 4.0)), 0.15 + 0.45 * ease(clamp((f - 25) / 30.0)))
        look(c, cam, tg)
    UPD = upd


# ---------------------------------------------------------------- S14: memorial — 3,843 veer, salute, Jai Hind (59.9-68.5 s)
def sh_s14():
    global UPD
    sky('qwantani_dusk_2_puresky', sun_az=-90, strength=0.55)
    sun_at(3, -90, 1.6, (1.0, 0.55, 0.3), angle=2.0)
    pav = tex_mat('mem_pave', 'large_floor_tiles_02', 0.35, tint=(0.42, 0.38, 0.34))
    plane('mem_ground', 300, 300, (0, 0, 0), mat=pav)
    blk = principled_mat('mem_black', (0.012, 0.012, 0.013), 0.12); blk['sk'] = 'metal'
    steps = ((3.4, 0.22), (2.8, 0.22), (1.5, 1.05))
    z = 0.0
    for i, (w, h) in enumerate(steps):
        box(f'plinth{i}', (w, w, h), (0, 0, z + h / 2), blk, 0.01); z += h
    ztop = z
    # inverted SLR with a helmet on the butt
    rifle('mem_slr', (0, 0, ztop + 0.52), (-90, 0, 90))
    hm = helmet_mesh('mem_helm', r=0.15); hm.location = (0, 0, ztop + 1.05)
    gold = principled_mat('mem_gold', (0.8, 0.58, 0.25), 0.3, metal=1.0); gold['smart_done'] = 1
    decal_text('AMAR JAWAN', (0, -0.752, 0.22 + 0.22 + 0.62), (90, 0, 0), 0.16, col=(0.8, 0.6, 0.28), font='BebasNeue-Regular.ttf', name='mem_txt', extrude=0.003)
    # bronze urns with eternal flames at the corners
    brz = principled_mat('bronze', (0.35, 0.22, 0.10), 0.35, metal=1.0); brz['sk'] = 'metal'
    flames = []
    for i, (x, y) in enumerate(((-1.45, -1.45), (1.45, -1.45), (-1.45, 1.45), (1.45, 1.45))):
        lathe(f'urn{i}', [(0.0, 0.0), (0.13, 0.0), (0.09, 0.18), (0.12, 0.45), (0.24, 0.64), (0.26, 0.68), (0.0, 0.68)], 40, brz)
        bpy.data.objects[f'urn{i}'].location = (x, y, 0.22)
        flames.append(fire(f'ef{i}', (x, y, 0.88), r=0.2, h=0.7, strength=14.0, seed=i * 2.0, light=200.0))
    # wall of names behind
    wm = doc_mat('names_m', f'{A}/gen/names_wall.jpg'); wm['smart_done'] = 1
    nt = wm.node_tree; p = [n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'][0]
    p.inputs['Roughness'].default_value = 0.3; p.inputs['Metallic'].default_value = 0.0
    wall = plane('names_wall', 24.0, 12.0, (0, 14.0, 6.0), rot=(90, 0, 0), mat=wm)
    box('wall_back', (24.4, 0.5, 12.4), (0, 14.27, 6.0), blk)
    for n_ in nt.nodes:
        if n_.bl_idname == 'ShaderNodeTexImage': im_ = n_
    hs_ = nt.nodes.new('ShaderNodeHueSaturation'); hs_.inputs['Value'].default_value = 0.55; nt.links.new(im_.outputs[0], hs_.inputs['Color']); nt.links.new(hs_.outputs[0], p.inputs['Base Color'])
    # guard of honour at attention
    soldier('g1', (-2.5, -0.9, 0.0), face_deg=-90.0, pose='rifle_order', rifle_on=True)
    soldier('g2', (2.5, -0.9, 0.0), face_deg=-90.0, pose='rifle_order', rifle_on=True)
    # marigold petals drifting down
    pm = principled_mat('marigold', (0.95, 0.42, 0.02), 0.6); pm['sk'] = 'prop'
    pm2 = principled_mat('marigold2', (0.98, 0.62, 0.05), 0.6); pm2['sk'] = 'prop'
    rng = random.Random(3); petals = []
    for k in range(170):
        bpy.ops.mesh.primitive_circle_add(vertices=8, radius=0.028, fill_type='NGON', location=(0, 0, 0))
        o = bpy.context.active_object; o.name = f'pet{k}'; o.data.materials.append(pm if k % 3 else pm2)
        petals.append((o, rng.uniform(-3.0, 3.0), rng.uniform(-6.0, 1.5), rng.uniform(0, 8), rng.uniform(0.02, 0.035), rng.uniform(0, 6.28), rng.uniform(1, 3)))
    haze_mat_all((0.35, 0.22, 0.16), 1 / 300.0)
    c = camera(40, (0.05, 2000))
    def upd(f):
        u = eio(f / NF)
        for d_ in flames: fire_tick(d_, f)
        for o, x, y, z0, sp, ph, w in petals:
            z = (z0 - f * sp) % 8.0
            o.location = (x + 0.25 * math.sin(f * 0.05 * w + ph), y + 0.2 * math.cos(f * 0.04 * w + ph), z + 0.02)
            o.rotation_euler = (f * 0.08 * w + ph, f * 0.06 * w, ph)
        cam = Vector((1.2, -10.5, 0.85)).lerp(Vector((0.45, -4.4, 1.45)), u)
        tg = Vector((0, 0, 1.55)).lerp(Vector((0, 0, 2.0)), u)
        look(c, cam, tg)
        dof(c, (cam - Vector((0, 0, 2.0))).length, 3.2)
    UPD = upd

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
