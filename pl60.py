import bpy, sys, os, math, json, random
import numpy as np
from mathutils import Vector, Euler, Matrix, Quaternion

argv = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = argv[0], argv[1], float(argv[2]), int(argv[3])
FRAME = int(argv[4]) if len(argv) > 4 else None
A = os.environ.get('ASSETS', '/home/user/reel60/assets')
OUT = os.environ.get('OUT', f'/home/user/reel60/st')
LOW = bool(os.environ.get('LOWMEM'))
SHOTS = {'S01': (0, 150), 'S02': (150, 320), 'S03': (320, 500), 'S04': (500, 640), 'S05': (640, 760), 'S06': (760, 875),
         'S07': (875, 1015), 'S08': (1015, 1190), 'S09': (1190, 1350), 'S10': (1350, 1520), 'S11': (1520, 1655), 'S12': (1655, 1745),
         'S13': (1745, 1960), 'S14': (1960, 2110), 'S15': (2110, 2268), 'T0': (0, 10), 'T1': (0, 10), 'T2': (0, 10)}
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
S.view_settings.exposure = float(os.environ.get('EXPO', '0'))
S.cycles.use_auto_tile = False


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
    return link(bpy.data.objects.new(name, l))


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
    'industry': dict(dirt=0.70, dust=0.20, wear=0.45, rvar=0.35, bump=0.07, aod=2.50, bev=0.060),
}
SMART_SCALE = {'S02': 'clean', 'S10': 'clean'}  # shots where the airliner dominates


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

# ======================================================================= reel60: procedural Shree Jagannath temple (Puri)
# Rekha deula (Bada Deula, 65 m / 214 ft), Jagamohana pidha deula, Neelachakra, Patitapabana bana,
# courtyard + Meghanada pacheri, town, sea. Units = metres. Main tower centred at origin, east = -Y.
TOWER_H = 65.0
Z_AMLA = 56.4          # amalaka centre
Z_CHAKRA = 63.2        # neelachakra centre
CHAKRA_R = 1.72
MAST_TOP = 69.5


def mesh_from_np(name, co, faces, mat=None, smooth=True, uvs=None):
    me = bpy.data.meshes.new(name)
    co = np.asarray(co, np.float32); faces = np.asarray(faces, np.int32)
    me.vertices.add(len(co)); me.vertices.foreach_set('co', co.ravel())
    nf, k = faces.shape
    me.loops.add(nf * k); me.loops.foreach_set('vertex_index', faces.ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set('loop_start', np.arange(0, nf * k, k, dtype=np.int32))
    me.polygons.foreach_set('loop_total', np.full(nf, k, dtype=np.int32))
    if uvs is not None:
        me.uv_layers.new(name='UVMap'); me.uv_layers[0].data.foreach_set('uv', np.asarray(uvs, np.float32)[faces.ravel()].ravel())
    me.update(calc_edges=True)
    me.polygons.foreach_set('use_smooth', np.full(nf, smooth, dtype=bool)); me.update()
    ob = link(bpy.data.objects.new(name, me))
    if mat: ob.data.materials.append(mat)
    return ob


def grid_faces(nr, nc, cyclic=True):
    """quad faces for nr rings x nc columns (ring-major)"""
    i = np.arange(nr - 1)[:, None]; j = np.arange(nc)[None, :]
    j2 = (j + 1) % nc if cyclic else j + 1
    if not cyclic: j = j[:, :-1]; j2 = j2[:, :-1]
    a = i * nc + j; b = i * nc + j2; c = (i + 1) * nc + j2; d = (i + 1) * nc + j
    return np.stack([a, b, c, d], -1).reshape(-1, 4)


def smooth_by_angle(ob, deg=38):
    for e in ob.data.edges: e.use_edge_sharp = False
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.selected_objects: o.select_set(False)
    ob.select_set(True)
    try:
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(deg))
    except Exception:
        try: bpy.ops.object.shade_auto_smooth(angle=math.radians(deg))
        except Exception as e: print('autosmooth fail', e)


# ---------------------------------------------------------------- plan of a pancharatha / saptaratha rekha
def rekha_plan(nsub=3):
    """returns unit plan polygon (half-width 1) as list of (x, y, ratha_id), counter-clockwise.
    ratha ids: 0 raha (centre), 1 anuratha, 2 anuratha-2, 3 kanika (corner)"""
    # one eighth: from face centre (x=1,y=0) to corner diagonal, x = offset, y = span
    steps = [(1.00, 0.00, 0), (1.00, 0.17, 0), (0.955, 0.17, 1), (0.955, 0.33, 1), (0.915, 0.33, 2), (0.915, 0.50, 2),
             (0.87, 0.50, 3), (0.87, 0.87, 3)]
    pts = []
    for k in range(len(steps) - 1):
        x0, y0, r0 = steps[k]; x1, y1, r1 = steps[k + 1]
        n = nsub if (y1 - y0) > 0.05 else 1
        for s_ in range(n):
            t = s_ / n
            pts.append((lerp(x0, x1, t), lerp(y0, y1, t), r0 if x0 == x1 else max(r0, r1)))
    eighth = pts + [(0.87, 0.87, 3)]
    # mirror to quarter: (x,y) -> (y,x) reversed
    q = eighth[:-1] + [(y, x, r) for (x, y, r) in reversed(eighth)]
    q = q[:-1]
    full = []
    for k in range(4):
        a = k * math.pi / 2; ca, sa = math.cos(a), math.sin(a)
        for x, y, r in q: full.append((x * ca - y * sa, x * sa + y * ca, r))
    # first quarter starts at y=0; start at angle -pi/4 symmetric -> fine as cyclic
    full2 = []
    for x, y, r in full:  # mirror lower half-face too: the generated quarter only covers y>=0 of +x face
        full2.append((x, y, r))
    # build complete ring: face +x has y from -..+; we generated from y=0 upward then rotated, so add mirrored -y part
    ring = []
    for k in range(4):
        a = k * math.pi / 2; ca, sa = math.cos(a), math.sin(a)
        half = [(x, -y, r) for (x, y, r) in reversed(eighth[1:])] + eighth[:-1]   # face centred, from -corner to +corner (excl corner)
        for x, y, r in half: ring.append((x * ca - y * sa, x * sa + y * ca, r))
    return ring


def deula_profile(z):
    """half-width of the main tower at height z (m)"""
    if z < 2.2: return 13.2          # pitha platform
    if z < 19.5: return 11.6          # bada (vertical walls)
    if z < 54.4:
        t = (z - 19.5) / (54.4 - 19.5)
        return 11.3 - 5.2 * (t ** 1.85)   # rekha curve (gandi)
    return 5.6                          # beki base


def deula_offsets(z, rid):
    """extra outward offset for mouldings / courses"""
    o = 0.0
    if z < 2.2:
        o += 0.25 * (1 - abs(math.sin(z * math.pi / 0.55))) - 0.25
    elif z < 6.5:   # pabhaga: five mouldings (khura, kumbha, pata, kani, basanta)
        u = (z - 2.2) / 4.3 * 5
        f = u - math.floor(u)
        o += 0.42 * math.sin(math.pi * f) ** 0.6 - 0.1
    elif z < 15.5:   # jangha (wall) with a bandhana band in the middle
        if 10.4 < z < 11.6: o += 0.28 * math.sin(math.pi * (z - 10.4) / 1.2) ** 0.5
        else: o -= 0.06
    elif z < 19.5:   # baranda mouldings
        u = (z - 15.5) / 4.0 * 7; f = u - math.floor(u)
        o += 0.30 * (f if f < 0.8 else (1 - f) * 4) + 0.1 * (z - 15.5)
    elif z < 54.4:   # gandi: horizontal courses, bhumi-amlas on kanika
        f = (z * 2.1) % 1.0
        o += 0.13 * (f if f < 0.82 else (1 - f) * 4.5)
        if rid == 3:
            bh = (z - 19.5) / (54.4 - 19.5) * 10
            fb = bh - math.floor(bh)
            if fb > 0.82: o += 0.42 * math.sin(math.pi * (fb - 0.82) / 0.18) ** 1.2   # bhumi amla discs
        if rid == 0:
            o += 0.25   # raha projects
    return o


def build_deula(mat, mat_white=None, zres=0.09, nsub=3, lowpoly=False):
    if lowpoly: zres = 0.3; nsub = 1
    ring = rekha_plan(nsub)
    nc = len(ring)
    zs = np.concatenate([np.arange(0.0, 54.4, zres), [54.4, 54.9, 55.3]])
    co = []
    for z in zs:
        W = deula_profile(min(z, 54.39))
        for x, y, r in ring:
            d = math.hypot(x, y)
            off = deula_offsets(min(z, 54.39), r)
            if z > 54.4:   # beki: round off towards cylinder
                t = clamp((z - 54.4) / 0.9)
                rr = lerp(W + off, 5.4, t)
                ang = math.atan2(y, x); xx = lerp(x * (W + off), math.cos(ang) * d * 5.4 / 1.0, t); yy = lerp(y * (W + off), math.sin(ang) * d * 5.4, t)
                co.append((xx, yy, z))
            else:
                k = W + off
                co.append((x * k, y * k, z))
    co = np.array(co, np.float32)
    faces = grid_faces(len(zs), nc)
    # top cap
    top0 = (len(zs) - 1) * nc
    ob = mesh_from_np('deula', co, faces, mat, smooth=True)
    smooth_by_angle(ob, 40)
    return ob


# ---------------------------------------------------------------- lathe (radial) helpers with ribs
def ribbed_lathe(name, prof, nseg=360, ribs=0, rib_depth=0.0, mat=None, rib_pow=0.5):
    """prof: list of (r, z). ribs modulate radius by angle"""
    th = np.linspace(0, math.tau, nseg, endpoint=False)
    rm = np.ones(nseg)
    if ribs:
        rm = 1.0 - rib_depth * (1 - np.abs(np.cos(th * ribs / 2)) ** rib_pow)
    co = []
    for r, z in prof:
        for k in range(nseg): co.append((r * rm[k] * math.cos(th[k]), r * rm[k] * math.sin(th[k]), z))
    faces = grid_faces(len(prof), nseg)
    return mesh_from_np(name, co, faces, mat, True)


def amalaka_prof(R=7.1, H=2.9, z0=Z_AMLA - 1.45, n=40):
    pr = [(R * 0.62, z0 - 0.05)]
    for k in range(n + 1):
        t = k / n; a = -math.pi / 2 + math.pi * t
        r = R * (0.70 + 0.30 * math.cos(a) ** 0.8)
        pr.append((r, z0 + H * (0.5 + 0.5 * math.sin(a))))
    pr.append((R * 0.6, z0 + H + 0.02))
    return pr


def build_top(mat_stone, mat_white, mat_metal, mat_gold, low=False):
    """beki, amalaka, khapuri, kalasa, ayudha (neelachakra on pole) — returns dict"""
    R = {}
    ns = 180 if low else 512
    # beki (neck): slightly waisted cylinder with mouldings
    bek = [(5.5, 55.2), (5.25, 55.4), (5.15, 55.7), (5.3, 55.8), (5.3, 55.95), (5.6, 56.0)]
    beki = ribbed_lathe('beki', bek, ns // 2, 0, 0, mat_stone)
    # amalaka: big ribbed cushion, painted white (lime)
    am = ribbed_lathe('amalaka', amalaka_prof(), ns, ribs=56, rib_depth=0.075, mat=mat_white, rib_pow=0.45)
    smooth_by_angle(am, 50)
    zt = Z_AMLA + 1.45
    # khapuri (skull dome) + mouldings + kalasa (pot)
    kp = [(4.6, zt), (4.9, zt + 0.15), (4.8, zt + 0.35), (4.3, zt + 0.4)]
    for k in range(13):
        t = k / 12; a = math.pi / 2 * t
        kp.append((4.25 * math.cos(a) ** 0.9 + 0.05, zt + 0.4 + 1.85 * math.sin(a)))
    kh = ribbed_lathe('khapuri', kp, ns // 2, ribs=32, rib_depth=0.02, mat=mat_white)
    z1 = zt + 2.25
    kl = [(0.9, z1), (1.35, z1 + 0.15), (1.38, z1 + 0.3), (1.0, z1 + 0.35), (1.25, z1 + 0.6), (1.32, z1 + 0.85), (1.2, z1 + 1.1),
          (0.7, z1 + 1.3), (0.55, z1 + 1.4), (0.75, z1 + 1.5), (0.78, z1 + 1.62), (0.35, z1 + 1.7), (0.25, z1 + 1.9)]
    kal = ribbed_lathe('kalasa', kl, ns // 3, ribs=16, rib_depth=0.04, mat=mat_white)
    R.update(beki=beki, amalaka=am, khapuri=kh, kalasa=kal)
    # ayudha pole
    zp0 = z1 + 1.7; zp1 = Z_CHAKRA - CHAKRA_R + 0.05
    pole = cyl('chakra_pole', 0.2, zp1 - zp0, (0, 0, (zp0 + zp1) / 2), mat_metal, 24)
    cl = ribbed_lathe('chakra_collar', [(0.0, zp1 - 0.35), (0.32, zp1 - 0.35), (0.38, zp1 - 0.2), (0.26, zp1 - 0.05), (0.16, zp1 + 0.08), (0.0, zp1 + 0.1)], 48, mat=mat_metal)
    R['pole'] = pole
    R['chakra'] = build_neelachakra(mat_metal, low)
    # flag mast (tall bamboo pole tied to the chakra, goes above it)
    mast = cyl('flag_mast', 0.075, MAST_TOP - (Z_CHAKRA - 1.2), (0.0, 0.3, (MAST_TOP + Z_CHAKRA - 1.2) / 2), mat_metal, 12)
    R['mast'] = mast
    return R


def build_neelachakra(mat, low=False):
    """8-spoked wheel of ashtadhatu, axis along Y (faces east-west), centred at (0,0,Z_CHAKRA)"""
    parts = []
    Rr = CHAKRA_R
    nseg = 96 if low else 192
    # outer rim: two concentric tori + decorative scallops (lotus petals) on outside
    bpy.ops.mesh.primitive_torus_add(major_radius=Rr, minor_radius=0.07, major_segments=nseg, minor_segments=12, location=(0, 0, Z_CHAKRA), rotation=(math.pi / 2, 0, 0))
    parts.append(bpy.context.object)
    bpy.ops.mesh.primitive_torus_add(major_radius=Rr - 0.22, minor_radius=0.05, major_segments=nseg, minor_segments=10, location=(0, 0, Z_CHAKRA), rotation=(math.pi / 2, 0, 0))
    parts.append(bpy.context.object)
    # flat band between rims
    bpy.ops.mesh.primitive_cylinder_add(radius=Rr - 0.02, depth=0.07, vertices=nseg, location=(0, 0, Z_CHAKRA), rotation=(math.pi / 2, 0, 0))
    band = bpy.context.object
    bpy.ops.mesh.primitive_cylinder_add(radius=Rr - 0.2, depth=0.2, vertices=nseg, location=(0, 0, Z_CHAKRA), rotation=(math.pi / 2, 0, 0))
    cut = bpy.context.object
    md = band.modifiers.new('b', 'BOOLEAN'); md.object = cut; md.operation = 'DIFFERENCE'
    bpy.context.view_layer.objects.active = band; bpy.ops.object.modifier_apply(modifier='b')
    bpy.data.objects.remove(cut)
    parts.append(band)
    # outer ornament: 16 lotus buds on rim + inner beads
    for k in range(16):
        a = math.tau * k / 16
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.085, segments=16, ring_count=10, location=(math.cos(a) * (Rr + 0.11), 0, Z_CHAKRA + math.sin(a) * (Rr + 0.11)))
        o = bpy.context.object; o.scale = (1.0, 0.7, 1.0); parts.append(o)
    for k in range(32):
        a = math.tau * (k + 0.5) / 32
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.045, segments=12, ring_count=8, location=(math.cos(a) * (Rr - 0.11), 0, Z_CHAKRA + math.sin(a) * (Rr - 0.11)))
        parts.append(bpy.context.object)
    # 8 spokes: lathed baluster shape along radial direction
    sp_prof = [(0.0, 0.25), (0.1, 0.25), (0.13, 0.42), (0.08, 0.58), (0.15, 0.78), (0.16, 0.9), (0.09, 1.04), (0.08, 1.22), (0.13, 1.34), (0.1, Rr - 0.3), (0.12, Rr - 0.22), (0.0, Rr - 0.18)]
    for k in range(8):
        a = math.tau * k / 8 + math.pi / 8
        th = np.linspace(0, math.tau, 16, endpoint=False)
        co = []
        for r, d in sp_prof:
            for t_ in th: co.append((d, r * math.cos(t_), r * math.sin(t_) * 0.75))
        o = mesh_from_np(f'spoke{k}', co, grid_faces(len(sp_prof), 16), None, True)
        o.location = (0, 0, Z_CHAKRA); o.rotation_euler = (0, -a, 0)
        # x-axis radial in XZ plane: rotate around Y
        parts.append(o)
    # hub: lotus boss
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.3, segments=32, ring_count=16, location=(0, 0, Z_CHAKRA)); hub = bpy.context.object; hub.scale = (1, 0.55, 1); parts.append(hub)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.32, minor_radius=0.05, location=(0, 0, Z_CHAKRA), rotation=(math.pi / 2, 0, 0)); parts.append(bpy.context.object)
    for o in parts:
        o.select_set(True)
        if not o.data.materials: o.data.materials.append(mat)
        else: o.data.materials[0] = mat
    bpy.context.view_layer.objects.active = parts[0]
    for o in bpy.context.selected_objects:
        if o not in parts: o.select_set(False)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    bpy.ops.object.join()
    ch = bpy.context.object; ch.name = 'neelachakra'
    for p_ in ch.data.polygons: p_.use_smooth = True
    return ch


# ---------------------------------------------------------------- pidha deula (Jagamohana etc.)
def build_pidha(name, cx, cy, W, wall_h, tiers, mat, mat_white, top_scale=1.0, low=False):
    """stepped pyramidal roof: list of tiers each with n slabs"""
    obs = []
    ring = rekha_plan(1 if low else 2)
    nc = len(ring)
    zs = []; ws = []; rr = []
    # walls with mouldings
    z = 0.0
    prof = []
    for zz in np.arange(0, wall_h, 0.15 if not low else 0.5):
        o = 0.0
        if zz < 3.0: o = 0.25 * math.sin(math.pi * ((zz / 0.75) % 1.0)) ** 0.6
        elif zz > wall_h - 2.0: o = 0.35 * ((zz - (wall_h - 2.0)) / 2.0)
        prof.append((zz, W + o))
    # roof: tiers of projecting slabs, overall pyramid
    z = wall_h; w = W + 0.6
    ntier = len(tiers)
    for ti, nsl in enumerate(tiers):
        for s_ in range(nsl):
            prof.append((z, w + 0.55)); prof.append((z + 0.55, w + 0.55)); prof.append((z + 0.62, w - 0.15)); prof.append((z + 1.05, w - 0.15))
            z += 1.05; w -= 0.62 * top_scale
        # recess (kanthi) between tiers
        prof.append((z, w - 0.4)); prof.append((z + 1.0, w - 0.4)); z += 1.0
    co = []
    for zz, ww in prof:
        for x, y, r in ring:
            k = ww + (0.18 if r == 0 else 0.0)
            co.append((cx + x * k, cy + y * k, zz))
    ob = mesh_from_np(name, co, grid_faces(len(prof), nc), mat, True)
    smooth_by_angle(ob, 35); obs.append(ob)
    # ghanta (bell) + amalaka + kalasa crown
    zb = z; wb = max(w, 1.5)
    bell = [(wb * 0.95, zb)]
    for k in range(12):
        t = k / 11; bell.append((wb * (0.95 - 0.55 * t ** 1.4), zb + 3.2 * math.sin(t * math.pi / 2) * 0.9 + 0.3 * t))
    gb = ribbed_lathe(name + '_ghanta', bell, 96 if low else 192, ribs=24, rib_depth=0.03, mat=mat)
    gb.location = (cx, cy, 0); obs.append(gb)
    z2 = zb + 3.2
    am = ribbed_lathe(name + '_amla', [(r * wb * 0.42 / 7.1, zz - Z_AMLA + 1.45 + z2) for r, zz in amalaka_prof(n=16)], 96 if low else 192, ribs=40, rib_depth=0.08, mat=mat_white)
    am.scale = (1, 1, 0.55); am.location = (cx, cy, z2 * 0.45)
    obs.append(am)
    kl = [(0.0, z2 + 1.0), (0.55, z2 + 1.05), (0.75, z2 + 1.4), (0.45, z2 + 1.9), (0.3, z2 + 2.2), (0.0, z2 + 2.6)]
    k_ = ribbed_lathe(name + '_kal', kl, 48, mat=mat_white); k_.location = (cx, cy, 0); obs.append(k_)
    return obs, z2 + 2.6


# ---------------------------------------------------------------- materials
def stone_mat(name, tname, tint, scale=0.35, wet=0.0, val=1.0, sat=0.6, streak=0.6, moss=0.25, blocks=False):
    """dark khondalite / laterite with weathering, rain streaks, moss in crevices, wetness factor (value node 'wet')"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord'); mp = nt.new('ShaderNodeMapping', i_Scale=(scale, scale, scale))
    nt.l.new(tc.outputs['Object'], mp.inputs['Vector'])
    def T(kind, nc):
        t = nt.new('ShaderNodeTexImage'); t.image = img(f'{A}/tex/{tname}_{kind}.jpg', nc); t.projection = 'BOX'; t.projection_blend = 0.3
        nt.ln(mp, t); return t
    d = T('Diffuse', False); r = T('Rough', True); n = T('nor_gl', True)
    hs = nt.new('ShaderNodeHueSaturation', i_Saturation=sat, i_Value=val); nt.l.new(d.outputs[0], hs.inputs['Color'])
    mx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.ln(hs, mx, 0, 6); mx.inputs[7].default_value = (*tint, 1)
    col = mx.outputs[2]
    # large-scale tonal variation (blocks / repairs)
    ob = tc.outputs['Object']
    vn = nt.new('ShaderNodeTexNoise', i_Scale=0.08, i_Detail=4.0, i_Roughness=0.6); nt.l.new(ob, vn.inputs['Vector'])
    vr = nt.new('ShaderNodeMapRange', i_1=0.35, i_2=0.65, i_3=0.72, i_4=1.18); nt.l.new(vn.outputs['Fac'], vr.inputs[0])
    vm = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(col, vm.inputs[6]); nt.l.new(vr.outputs[0], vm.inputs[7])
    col = vm.outputs[2]
    # vertical rain streaks (stretched noise in Z)
    sep = nt.new('ShaderNodeMapping', i_Scale=(1.6, 1.6, 0.06)); nt.l.new(ob, sep.inputs['Vector'])
    sn = nt.new('ShaderNodeTexNoise', i_Scale=3.0, i_Detail=6.0, i_Roughness=0.7); nt.ln(sep, sn)
    sr = nt.new('ShaderNodeMapRange', i_1=0.45, i_2=0.75, i_3=1.0, i_4=1.0 - 0.45 * streak); nt.l.new(sn.outputs['Fac'], sr.inputs[0])
    sm = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(col, sm.inputs[6]); nt.l.new(sr.outputs[0], sm.inputs[7])
    col = sm.outputs[2]
    # cavity (AO) darkening + moss/lichen in crevices
    ao = nt.new('ShaderNodeAmbientOcclusion', samples=8, i_Distance=0.6)
    aor = nt.new('ShaderNodeMapRange', i_1=0.25, i_2=0.95, i_3=0.35, i_4=1.0); nt.l.new(ao.outputs['AO'], aor.inputs[0])
    am = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(col, am.inputs[6]); nt.l.new(aor.outputs[0], am.inputs[7])
    col = am.outputs[2]
    mn = nt.new('ShaderNodeTexNoise', i_Scale=1.3, i_Detail=8.0, i_Roughness=0.7); nt.l.new(ob, mn.inputs['Vector'])
    mi = nt.new('ShaderNodeMath', operation='SUBTRACT', i_0=1.0); nt.l.new(ao.outputs['AO'], mi.inputs[1])
    mm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(mi, mm); nt.l.new(mn.outputs['Fac'], mm.inputs[1])
    mr = nt.new('ShaderNodeMapRange', i_1=0.12, i_2=0.3, i_3=0.0, i_4=moss); nt.ln(mm, mr)
    mc = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(mr, mc); nt.l.new(col, mc.inputs[6]); mc.inputs[7].default_value = (0.05, 0.07, 0.03, 1)
    col = mc.outputs[2]
    # wetness: darker albedo, low roughness
    wv = nt.new('ShaderNodeValue', name='wet'); wv.outputs[0].default_value = wet
    wn = nt.new('ShaderNodeTexNoise', i_Scale=0.6, i_Detail=3.0); nt.l.new(ob, wn.inputs['Vector'])
    wr = nt.new('ShaderNodeMapRange', i_1=0.3, i_2=0.6, i_3=0.55, i_4=1.0); nt.l.new(wn.outputs['Fac'], wr.inputs[0])
    wk = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(wv, wk); nt.ln(wr, wk, 0, 1)
    dk = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); nt.ln(wk, dk); nt.l.new(col, dk.inputs[6]); dk.inputs[7].default_value = (0.55, 0.55, 0.57, 1)
    col = dk.outputs[2]
    p = nt.new('ShaderNodeBsdfPrincipled'); nt.l.new(col, p.inputs['Base Color'])
    rgh = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=1.0); nt.l.new(r.outputs[0], rgh.inputs[0])
    rw = nt.new('ShaderNodeMix', data_type='FLOAT'); nt.ln(wk, rw); nt.ln(rgh, rw, 0, 2); rw.inputs[3].default_value = 0.12
    nt.l.new(rw.outputs[0], p.inputs['Roughness'])
    nm = nt.new('ShaderNodeNormalMap', i_Strength=1.3); nt.l.new(n.outputs[0], nm.inputs['Color'])
    if blocks:
        # ashlar block joints: brick texture in object space (xy wrapped by both axes), course height ~0.48 m
        bm_ = nt.new('ShaderNodeMapping', i_Scale=(0.42, 0.42, 1.0)); nt.l.new(ob, bm_.inputs['Vector'])
        sx = nt.new('ShaderNodeSeparateXYZ'); nt.ln(bm_, sx)
        ad = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(sx, ad, 0, 0); nt.ln(sx, ad, 1, 1)
        cb = nt.new('ShaderNodeCombineXYZ'); nt.ln(ad, cb, 0, 0); nt.ln(sx, cb, 2, 1)
        bk = nt.new('ShaderNodeTexBrick', i_Scale=1.0, i_Mortar__Size=0.025, i_Mortar__Smooth=0.4, i_Brick__Width=2.6, i_Row__Height=0.476)
        bk.inputs['Color1'].default_value = (1, 1, 1, 1); bk.inputs['Color2'].default_value = (0.8, 0.8, 0.8, 1); bk.inputs['Mortar'].default_value = (0, 0, 0, 1)
        nt.ln(cb, bk)
        bp_ = nt.new('ShaderNodeBump', i_Strength=0.55, i_Distance=0.04); nt.l.new(bk.outputs['Fac'], bp_.inputs['Height']); nt.ln(nm, bp_, 0, 'Normal')
        jm = nt.new('ShaderNodeMapRange', i_3=0.62, i_4=1.0); nt.l.new(bk.outputs['Fac'], jm.inputs[0])
        jc = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(p.inputs['Base Color'].links[0].from_socket, jc.inputs[6]); nt.ln(jm, jc, 0, 7)
        nt.l.new(jc.outputs[2], p.inputs['Base Color'])
        nt.ln(bp_, p, 0, 'Normal')
    else:
        nt.ln(nm, p, 0, 'Normal')
    p.inputs['Specular IOR Level'].default_value = 0.5
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    m['smart_done'] = 1
    return m


def lime_mat(name='lime_white', wet=0.0, grime=0.5):
    """whitewash lime plaster (amalaka / kalasa), stained by monsoon"""
    m = stone_mat(name, 'white_plaster_02', (1.0, 0.98, 0.94), scale=0.35, wet=wet, val=1.25, sat=0.25, streak=grime, moss=0.1)
    return m


def metal_mat(name, col=(0.18, 0.2, 0.24), rough=0.38, metal=1.0, patina=0.4):
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    n1 = nt.new('ShaderNodeTexNoise', i_Scale=6.0, i_Detail=10.0, i_Roughness=0.65); nt.l.new(tc.outputs['Object'], n1.inputs['Vector'])
    cr = nt.new('ShaderNodeValToRGB'); nt.l.new(n1.outputs['Fac'], cr.inputs[0])
    cr.color_ramp.elements[0].position = 0.35; cr.color_ramp.elements[0].color = (*col, 1)
    cr.color_ramp.elements[1].position = 0.75; cr.color_ramp.elements[1].color = (col[0] * 0.55 + 0.04 * patina, col[1] * 0.6 + 0.08 * patina, col[2] * 0.6 + 0.06 * patina, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Metallic=metal); nt.ln(cr, p, 0, 'Base Color')
    rr = nt.new('ShaderNodeMapRange', i_3=rough * 0.7, i_4=rough * 1.5); nt.l.new(n1.outputs['Fac'], rr.inputs[0]); nt.ln(rr, p, 0, 'Roughness')
    bp = nt.new('ShaderNodeBump', i_Strength=0.25, i_Distance=0.01); nt.l.new(n1.outputs['Fac'], bp.inputs['Height']); nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def cloth_mat(name, col, sheen=0.4, trans=0.25, pattern=None):
    m, nt = mat_new(name)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.75)
    tc = nt.new('ShaderNodeTexCoord')
    base = (*col, 1)
    n1 = nt.new('ShaderNodeTexNoise', i_Scale=40.0, i_Detail=4.0); nt.l.new(tc.outputs['UV'], n1.inputs['Vector'])
    cr = nt.new('ShaderNodeMapRange', i_3=0.85, i_4=1.05); nt.l.new(n1.outputs['Fac'], cr.inputs[0])
    mx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); mx.inputs[6].default_value = base; nt.l.new(cr.outputs[0], mx.inputs[7])
    colo = mx.outputs[2]
    if pattern == 'bana':
        # Patitapabana: border band + sun & crescent moon emblem near the hoist (UV x along fly, y across)
        sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sep.inputs[0])
        bd = nt.new('ShaderNodeMath', operation='LESS_THAN', i_1=0.06); nt.l.new(sep.outputs[1], bd.inputs[0])
        bd2 = nt.new('ShaderNodeMath', operation='GREATER_THAN', i_1=0.94); nt.l.new(sep.outputs[1], bd2.inputs[0])
        bb = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.ln(bd, bb); nt.ln(bd2, bb, 0, 1)
        bm = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(bb, bm); nt.l.new(colo, bm.inputs[6]); bm.inputs[7].default_value = (0.95, 0.62, 0.08, 1)
        colo = bm.outputs[2]
        # emblem: crescent moon (opening up) with the sun disc above it, near the hoist
        def disc(cx, cy, r):
            vm = nt.new('ShaderNodeVectorMath', operation='SUBTRACT'); nt.l.new(tc.outputs['UV'], vm.inputs[0]); vm.inputs[1].default_value = (cx, cy, 0)
            sc = nt.new('ShaderNodeVectorMath', operation='MULTIPLY'); nt.ln(vm, sc); sc.inputs[1].default_value = (1.0, 0.42, 1)
            ln = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.ln(sc, ln)
            c = nt.new('ShaderNodeMath', operation='LESS_THAN', i_1=r); nt.ln(ln, c, 1, 0)
            return c
        m1 = disc(0.17, 0.36, 0.085); m2 = disc(0.17, 0.46, 0.08)
        inv = nt.new('ShaderNodeMath', operation='SUBTRACT', i_0=1.0); nt.ln(m2, inv, 0, 1)
        cres = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(m1, cres); nt.ln(inv, cres, 0, 1)
        sun_ = disc(0.17, 0.66, 0.045)
        em = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.ln(cres, em); nt.ln(sun_, em, 0, 1)
        emc = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(em, emc); nt.l.new(colo, emc.inputs[6]); emc.inputs[7].default_value = (0.95, 0.85, 0.7, 1)
        colo = emc.outputs[2]
    nt.l.new(colo, p.inputs['Base Color'])
    p.inputs['Sheen Weight'].default_value = sheen
    p.inputs['Subsurface Weight'].default_value = 0.0
    # thin cloth: translucency so backlight shines through
    tl = nt.new('ShaderNodeBsdfTranslucent'); nt.l.new(colo, tl.inputs['Color'])
    mxs = nt.new('ShaderNodeMixShader', i_Fac=trans); nt.ln(p, mxs, 0, 1); nt.ln(tl, mxs, 0, 2)
    wv = nt.new('ShaderNodeBump', i_Strength=0.15, i_Distance=0.002)
    wt = nt.new('ShaderNodeTexWave', i_Scale=300.0); nt.l.new(tc.outputs['UV'], wt.inputs['Vector']); nt.l.new(wt.outputs['Fac'], wv.inputs['Height']); nt.ln(wv, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mxs, o)
    m['smart_done'] = 1
    return m


# ---------------------------------------------------------------- flag (procedural wind animation)
class Flag:
    """cloth strip attached at hoist edge (line from p_top to p_bot); flies along direction `wind` (unit, horizontal)
    with travelling waves + flutter. Vertex positions recomputed per frame (deterministic, no baking)."""
    def __init__(self, name, hoist_top, hoist_bot, length, mat, nx=60, ny=14, taper=0.55, seed=1, droop=0.15, amp=0.22, freq=2.2, speed=9.0):
        self.ht = Vector(hoist_top); self.hb = Vector(hoist_bot); self.L = length; self.nx = nx; self.ny = ny
        self.taper = taper; self.seed = seed; self.droop = droop; self.amp = amp; self.freq = freq; self.speed = speed
        co = np.zeros((nx * ny, 3), np.float32)
        U, Vv = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny))
        uv = np.stack([U.ravel(), Vv.ravel()], -1)
        faces = grid_faces(ny, nx, cyclic=False)
        self.ob = mesh_from_np(name, co, faces, mat, True, uvs=uv)
        sm = self.ob.modifiers.new('sol', 'SOLIDIFY'); sm.thickness = 0.006
        self.u = U; self.v = Vv

    def update(self, t, wind=(1, 0, 0), strength=1.0, hoist_top=None, hoist_bot=None):
        if hoist_top is not None: self.ht = Vector(hoist_top)
        if hoist_bot is not None: self.hb = Vector(hoist_bot)
        w = Vector(wind); w.z = 0; w.normalize()
        up = (self.ht - self.hb); H = up.length; upn = up.normalized()
        side = upn.cross(w).normalized()
        u = self.u; v = self.v
        L = self.L * (0.92 + 0.08 * strength)
        s = self.seed
        ph = self.freq * u * 6.28 - t * self.speed * (0.6 + 0.4 * strength)
        a = self.amp * strength * (u ** 1.15)
        wave = a * (np.sin(ph) + 0.45 * np.sin(2.3 * ph + s + v * 1.7) + 0.2 * np.sin(5.1 * ph + 3 * v + 2 * s))
        flut = 0.06 * strength * u ** 2 * np.sin(t * 31 + u * 40 + v * 9 + s) 
        # vertical: taper (triangular-ish), droop when wind weak, lift waves
        span = (1 - v) * H * (1 - self.taper * u)            # distance from bottom along hoist dir
        span = span + (self.taper * u) * H * 0.5              # tapered towards mid-line
        drop = self.droop * (1.0 - 0.7 * strength) * L * u ** 1.6
        vert = 0.12 * strength * a * np.cos(ph * 0.7 + v * 2)
        x_along = u * L * (1 - 0.06 * strength * np.abs(np.sin(ph)) * u)
        hb = np.array(self.hb); W_ = np.array(w); UP = np.array(upn); SD = np.array(side)
        P = (hb[None, None, :] + W_[None, None, :] * x_along[..., None] +
             UP[None, None, :] * (span - drop + vert)[..., None] + SD[None, None, :] * (wave + flut)[..., None])
        self.ob.data.vertices.foreach_set('co', P.reshape(-1, 3).astype(np.float32).ravel())
        self.ob.data.update()


# ---------------------------------------------------------------- small flags on ropes from mast to amalaka rim
def rope_flags(mat_rope, mats, n_ropes=10, per=14, seed=3, low=False):
    rnd = random.Random(seed)
    ropes = []; flags = []
    top = Vector((0, 0.3, MAST_TOP - 0.6))
    for k in range(n_ropes):
        a = math.tau * k / n_ropes + rnd.uniform(-0.1, 0.1)
        end = Vector((math.cos(a) * 7.2, math.sin(a) * 7.2, Z_AMLA + 0.2))
        pts = []
        for j in range(25):
            t = j / 24
            p_ = top.lerp(end, t); p_.z -= math.sin(math.pi * t) * 1.2
            pts.append(p_)
        ropes.append(curve_obj(f'rope{k}', pts, 0.015, mat_rope, sides=6))
        for j in range(per):
            t = (j + 0.5) / per
            p_ = top.lerp(end, t); p_.z -= math.sin(math.pi * t) * 1.2
            flags.append((p_, rnd.choice(mats), rnd.random()))
    return ropes, flags


def tri_flag_mesh(name, p, mat, size=0.55, rot=0.0):
    co = [(0, 0, 0), (0, 0, -size * 0.9), (size * 1.3, 0, -size * 0.45)]
    me = bpy.data.meshes.new(name); me.from_pydata(co, [], [(0, 1, 2)])
    ob = link(bpy.data.objects.new(name, me)); ob.data.materials.append(mat)
    ob.location = p; ob.rotation_euler = (0, 0, rot)
    return ob


# ---------------------------------------------------------------- whole temple complex
def build_temple(low=False, wet=0.0, far=False):
    T = {}
    st = stone_mat('khondalite', 'old_stone_wall_02', (0.62, 0.58, 0.55), scale=0.22, wet=wet, val=0.78, sat=0.45, blocks=False)
    st2 = stone_mat('laterite', 'old_sandstone_02', (0.62, 0.48, 0.40), scale=0.3, wet=wet, val=0.9, sat=0.6)
    wh = lime_mat('lime_white', wet=wet)
    mt = metal_mat('ashtadhatu', (0.075, 0.085, 0.10), 0.5, 0.85, 1.2)
    T['mats'] = dict(stone=st, lat=st2, white=wh, metal=mt)
    T['deula'] = build_deula(st, lowpoly=low or far)
    T.update(build_top(st, wh, mt, None, low or far))
    # Jagamohana (east, -Y), Nata mandapa, Bhoga mandapa
    jm, jz = build_pidha('jagamohana', 0, -27.0, 9.6, 13.5, [5, 5, 4], st, wh, 1.0, low or far)
    nm, nz = build_pidha('natamandapa', 0, -47.0, 8.2, 9.5, [3, 3], st, wh, 1.0, low or far)
    bm, bz = build_pidha('bhogamandapa', 0, -63.0, 7.0, 8.5, [3, 2], st, wh, 1.0, low or far)
    T['jaga'] = jm; T['nata'] = nm; T['bhoga'] = bm
    # connecting walls between halls
    box('link1', (12.0, 6.0, 13.0), (0, -16.5, 6.5), st)
    box('link2', (11.0, 6.0, 9.0), (0, -38.5, 4.5), st)
    box('link3', (9.0, 6.0, 8.0), (0, -55.5, 4.0), st)
    return T


def courtyard(wet=0.0, low=False, n_shrines=10, shrine_path=None, seed=5):
    """paved inner courtyard, Kurma bheda inner wall, Meghanada pacheri outer wall, subsidiary shrines"""
    pav = stone_mat('paving', 'red_sandstone_pavement', (0.75, 0.66, 0.58), scale=0.25, wet=wet, val=0.85, sat=0.5, streak=0.0, moss=0.1)
    fl = plane('court', 420, 420, (0, -20, 0.0), mat=pav)
    wall = stone_mat('wallstone', 'seaworn_sandstone_brick', (0.75, 0.62, 0.52), scale=0.3, wet=wet, val=0.85, sat=0.5)
    obs = [fl]
    for (sx, sy, cx, cy, h, th) in [(96, 1.6, 0, 30, 7.0, 0), (96, 1.6, 0, -80, 7.0, 0), (1.6, 110, -48, -25, 7.0, 0), (1.6, 110, 48, -25, 7.0, 0),
                                    (200, 2.2, 0, 72, 7.6, 0), (200, 2.2, 0, -122, 7.6, 0), (2.2, 194, -100, -25, 7.6, 0), (2.2, 194, 100, -25, 7.6, 0)]:
        b = box(f'wall_{cx}_{cy}', (sx, sy, h), (cx, cy, h / 2), wall); obs.append(b)
        # crenellation band
        b2 = box(f'wallcap_{cx}_{cy}', (sx + 0.6 if sx > 3 else sx + 0.6, sy + 0.6 if sy > 3 else sy + 0.6, 0.5), (cx, cy, h + 0.25), wall); obs.append(b2)
    return obs, pav, wall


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


def lion(name, loc, face_deg, scale=3.0, mat=None):
    """photoscanned Indian temple guardian lion (Ukhimath, CC-BY), wall backing cropped; faces +X before rotation"""
    root = import_gltf(f'{A}/sf/lion/scene.gltf', name=name)
    for o in kids(root):
        bpy.context.view_layer.update()
        M = o.matrix_world.copy()
        import bmesh
        bm = bmesh.new(); bm.from_mesh(o.data)
        kill = [v for v in bm.verts if (M @ v.co).x < 0.13 or (M @ v.co).z < 0.03]
        bmesh.ops.delete(bm, geom=kill, context='VERTS'); bm.to_mesh(o.data); bm.free()
        if mat is not None:
            o.data.materials.clear(); o.data.materials.append(mat)
    root.location = Vector(loc); root.rotation_euler = (0, 0, math.radians(face_deg)); root.scale = (scale,) * 3
    return root


def tower_lions(mat, low=False):
    out = []
    # jhapa simha: projecting lions on the four raha faces of the gandi
    for k in range(4):
        a = k * 90
        d = deula_profile(40.0) + 0.6
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        out.append(lion(f'jsim{k}', (ca * (d - 0.4 * 3.2) - sa * (-0.35 * 3.2), sa * (d - 0.4 * 3.2) + ca * (-0.35 * 3.2), 40.2), a, 3.2, mat))
    # dopichha lions on the corners at the beki, holding up the amalaka
    for k in range(4):
        a = 45 + k * 90
        d = 6.4
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        out.append(lion(f'dsim{k}', (ca * (d - 0.4 * 2.6) - sa * (-0.35 * 2.6), sa * (d - 0.4 * 2.6) + ca * (-0.35 * 2.6), 53.6), a, 2.6, mat))
    return out


def shrines(n=10, seed=8, mat=None, ring=(30, 44)):
    rnd = random.Random(seed); out = []
    spots = [(-34, 18), (34, 18), (-38, -6), (38, -6), (-36, -38), (36, -36), (-34, -62), (34, -64), (-20, 24), (22, 24), (-40, -50), (40, -20)]
    src = import_gltf(f'{A}/sf/shrine/scene.gltf', name='shrine0')
    src.location = (spots[0][0], spots[0][1], -2.0 * 0.45); src.scale = (0.45,) * 3
    out.append(src)
    meshes = kids(src)
    bpy.context.view_layer.update()
    rels = [src.matrix_world.inverted() @ mo.matrix_world for mo in meshes]
    for i, (x, y) in enumerate(spots[1:n]):
        r = link(bpy.data.objects.new(f'shrine{i + 1}', None))
        for mo, rel in zip(meshes, rels):
            c = mo.copy(); link(c); c.parent = r; c.matrix_parent_inverse = Matrix.Identity(4)
            c.matrix_basis = rel
        # copy hierarchy transform of src root children
        sc = rnd.uniform(0.33, 0.5)
        r.location = (x, y, -2.0 * sc); r.scale = (sc,) * 3; r.rotation_euler = (0, 0, rnd.choice([0, 1.5708, 3.1416, 4.712]))
        out.append(r)
    return out


def motif_proto(name, mat, h=2.6, w=1.0):
    """miniature rekha tower relief (anga-shikhara) used as carved motif on the raha / anuratha faces"""
    ring = rekha_plan(1); nc = len(ring)
    prof = []
    for k in range(18):
        t = k / 17; z = t * h
        if t < 0.3: ww = w * 0.5 * (1.0 + (0.12 if (k % 2) else 0.0))
        else: ww = w * 0.5 * (1.0 - 0.55 * ((t - 0.3) / 0.7) ** 1.6) * (1.0 + (0.06 if (k % 2) else 0.0))
        prof.append((z, ww))
    prof.append((h + 0.05, w * 0.28)); prof.append((h + 0.18, w * 0.25)); prof.append((h + 0.2, 0.01))
    co = [(x * ww, y * ww * 0.55, z) for z, ww in prof for x, y, r in ring]
    ob = mesh_from_np(name, co, grid_faces(len(prof), nc), mat, True)
    smooth_by_angle(ob, 35)
    return ob


def tower_motifs(mat, low=False):
    """instances of the mini-shikhara relief on each bhumi of the gandi + niche figures on the bada"""
    if low: return []
    protos = [motif_proto('motifA', mat, 2.7, 1.5), motif_proto('motifB', mat, 1.9, 0.95)]
    out = []
    for lv in range(10):
        z0 = 19.5 + (54.4 - 19.5) * lv / 10 + 0.25
        for k in range(4):
            a = k * math.pi / 2; ca, sa = math.cos(a), math.sin(a)
            W = deula_profile(z0 + 1.0)
            for (yy, pr, xoff) in [(0.0, 0, 0.25 + 0.2), (0.25, 1, 0.955 - 1.0 + 0.08), (-0.25, 1, 0.955 - 1.0 + 0.08)]:
                if lv >= 8 and pr == 1: continue
                if lv == 5 and pr == 0: continue    # jhapa simha level
                o = bpy.data.objects.new(f'mot{lv}_{k}_{yy}', protos[pr].data); link(o)
                x = W * (1.0 + (0 if pr == 0 else -0.045)) + (0.62 if pr == 0 else 0.38)
                y = W * yy
                o.location = (x * ca - y * sa, x * sa + y * ca, z0)
                o.rotation_euler = (0, 0, a + math.pi / 2)
                o.scale = (1.0 - 0.03 * lv,) * 3
                out.append(o)
    # bada: deep niches (parsva devata) on the raha of the jangha
    for k in range(4):
        a = k * math.pi / 2; ca, sa = math.cos(a), math.sin(a)
        x = 11.6 + 0.2
        o = box(f'niche{k}', (3.2, 0.9, 4.6), (x * ca, x * sa, 10.0), mat)
        o.rotation_euler = (0, 0, a + math.pi / 2)
        o2 = bpy.data.objects.new(f'nichetop{k}', protos[0].data); link(o2)
        o2.location = ((x + 0.1) * ca, (x + 0.1) * sa, 12.3); o2.rotation_euler = (0, 0, a + math.pi / 2); o2.scale = (1.4, 1.4, 1.2)
        out += [o, o2]
    for p_ in protos: p_.location = (0, 0, -500)
    return out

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


def servitor(name, loc, face_deg=0.0, pose='stand', scale=1.0, top_col=(0.85, 0.82, 0.74), bot_col=(0.75, 0.32, 0.06), wet=True):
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
                    if bc.links:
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

# ======================================================================= reel60 shots A
def sh_t0():
    global UPD
    world_hdri('kloofendal_misty_morning_puresky', 1.0, math.radians(120))
    sun(28, 120, 3.5, (1.0, 0.86, 0.7), 1.5)
    T = build_temple(low=False)
    courtyard()
    ground()
    tower_lions(T['mats']['stone'])
    tower_motifs(T['mats']['stone'])
    shrines(10)
    city(n=900, night=False)
    c = camera(30, (0.5, 8000))
    flag = Flag('bana', (0, 0.25, MAST_TOP - 0.1), (0, 0.25, MAST_TOP - 2.6), 6.5, cloth_mat('bana_m', (0.62, 0.02, 0.02), pattern='bana'), seed=2)
    v = int(os.environ.get('VIEW', '0'))
    def upd(f):
        flag.update(f / 25.0, (1, -0.3, 0), 1.0)
        if v == 0: look(c, (120, -170, 40), (0, -20, 28))
        elif v == 1: look(c, (14, -16, 66), (0, 0, 60)); c.data.lens = 35
        elif v == 2: look(c, (4.5, -5.5, 64.5), (0, 0, Z_CHAKRA)); c.data.lens = 28
        elif v == 3: look(c, (30, -30, 36), (0, 0, 42)); c.data.lens = 30
        else: look(c, (26, -9, 34), (0, 0, 36)); c.data.lens = 40
    UPD = upd


def sh_t1():
    global UPD
    v = int(os.environ.get('VIEW', '0'))
    storm_world(0.05)
    dome, _ = storm_sky()
    T = build_temple(low=False, wet=1.0)
    courtyard(wet=1.0); ground(wet=1.0)
    tower_lions(T['mats']['stone']); tower_motifs(T['mats']['stone'])
    if not LOW: shrines(10)
    city(n=1200 if not LOW else 400, night=True)
    floodlights(); courtyard_lamps()
    lsun = sun(30, 0, 0.0, (0.7, 0.78, 1.0), 3.0)
    flag = Flag('bana', (0, 0.3, MAST_TOP - 0.1), (0, 0.3, MAST_TOP - 2.6), 6.5, cloth_mat('bana_m', (0.62, 0.02, 0.02), pattern='bana'), seed=2)
    sv = servitor('sev1', (2.2, -6.6, Z_AMLA + 0.6), 160, 'climb_a')
    sv2 = servitor('sev2', (0.3, 0.6, Z_CHAKRA - 2.3), 200, 'tie_flag')
    dy = diya_lamp('dy1', (1.6, -6.4, Z_AMLA + 1.35), 1.6, 1.0, 120)
    c = camera(30, (0.1, 9000))
    rain = Rain()
    flashes = [(1, 1.0, 40)]
    def upd(f):
        t = f / 25.0
        flag.update(t, (1, -0.3, 0), 1.3)
        setv('cloudt', t * 0.02)
        if v == 0: look(c, (7.5, -14, 60.5), (0.5, -2, 60.2)); c.data.lens = 30
        elif v == 1: look(c, (40, -110, 1.8), (0, -10, 34)); c.data.lens = 24
        else: look(c, (3.2, -9.6, 58.5), (2.2, -6.6, 57.6)); c.data.lens = 35
        set_lightning(f if os.environ.get('FL') else 100, flashes, lsun, 5.0)
        flicker(dy, f, 1, 1.5)
        rain.update(t, c, (4.0, 1.0))
    UPD = upd


def sh_t2():
    global UPD
    world_color((0.6, 0.62, 0.66), 1.0)
    sun(40, 200, 3.0)
    ps = ['climb_a', 'climb_b', 'hold_lamp', 'lamp_up', 'tie_flag', 'pranam', 'carry']
    for i, p_ in enumerate(ps):
        servitor(f's{i}', ((i - 3) * 1.3, 0, 0), 0, p_)
    plane('fl', 30, 30, (0, 0, 0), mat=principled_mat('flm', (0.4, 0.4, 0.4), 0.8))
    c = camera(40)
    side = int(os.environ.get('VIEW', '0'))
    def upd(f):
        if side: look(c, (14, -6, 1.5), (-2, 0, 0.9)); c.data.lens = 30
        else: look(c, (0, -16, 1.3), (0, 0, 0.9)); c.data.lens = 26
    UPD = upd

# ======================================================================= reel60 production shots
FLAGDIR = (-1.0, -0.25, 0.0)     # flag flies this way (against the storm wind)
WIND = (5.0, 1.25)               # storm wind (rain drift) m/s, blowing +X


def storm_set(wet=1.0, city_n=1600, shr=True, lamps=True, flood=1.0, rope=True, seaside=None, motifs=True, lions=True):
    """full night-storm temple environment. returns dict"""
    R = {}
    storm_world(0.045)
    R['dome'], _ = storm_sky()
    T = build_temple(low=False, wet=wet); R['T'] = T
    courtyard(wet=wet); ground(wet=wet)
    if lions: tower_lions(T['mats']['stone'])
    if motifs: tower_motifs(T['mats']['stone'])
    if shr and not LOW: shrines(10)
    R['city'] = city(n=city_n if not LOW else 400, night=True, sea_y=seaside)
    if 'ground' in bpy.data.materials: add_haze(bpy.data.materials['ground'], (0.012, 0.014, 0.02), 1 / 280.0)
    if flood: floodlights(flood)
    if lamps: courtyard_lamps()
    R['lsun'] = sun(30, 0, 0.0, (0.7, 0.78, 1.0), 3.0)
    R['flag'] = Flag('bana', (0, 0.3, MAST_TOP - 0.1), (0, 0.3, MAST_TOP - 2.7), 6.8, cloth_mat('bana_m', (0.62, 0.02, 0.02), pattern='bana'), seed=2)
    R['small'] = []
    if rope:
        R['small'] = mast_flags()
    return R


def mast_flags():
    """a few smaller red / yellow flags tied on the chakra and mast (as offered by devotees)"""
    out = []
    spec = [((0.0, 0.3, MAST_TOP - 3.0), 1.4, 3.2, (0.7, 0.05, 0.03)), ((0.0, 0.3, MAST_TOP - 4.3), 1.1, 2.6, (0.85, 0.55, 0.03)),
            ]
    for i, (top, h, L, col) in enumerate(spec):
        f_ = Flag(f'mf{i}', top, (top[0], top[1], top[2] - h), L, cloth_mat(f'mf_m{i}', col), nx=50, ny=10, taper=0.7, seed=11 + i, amp=0.13)
        out.append(f_)
    return out


def upd_storm(R, f, t, flashes=(), strength=1.3, rain=None, cam=None, wind=WIND, bolt=None):
    R['flag'].update(t, FLAGDIR, strength)
    for f_ in R['small']: f_.update(t + f_.seed, FLAGDIR, strength)
    setv('cloudt', t * 0.035)
    v = set_lightning(f, list(flashes), R['lsun'], 6.0, bolt)
    if rain is not None and cam is not None: rain.update(t, cam, wind)
    return v


def place_on_gandi(z, face=-90, extra=0.45):
    """point on the raha (centre projection) of the given face (deg, -90 = east/-Y) at height z"""
    W = deula_profile(z) + 0.25 + 0.13 + extra
    a = math.radians(face)
    return Vector((math.cos(a) * W, math.sin(a) * W, z))


def gandi_slope(z):
    d = (deula_profile(z + 0.5) - deula_profile(z - 0.5))
    return math.degrees(math.atan2(-d, 1.0))


# ---------------------------------------------------------------- S01 hook: storm, lit shikhara, lightning
def sh_s01():
    global UPD
    R = storm_set()
    c = camera(20, (0.2, 9000))
    rain = Rain(n=10000)
    bolt = bolt_obj('bolt1', (-260, 760, 900), (-200, 700, 0), 5, 7, 1.6)
    fl = [(16, 1.0, 120), (104, 0.85, 100)]
    def upd(f):
        t = f / 25.0; u = eio(f / NF)
        look(c, lv((31, -44, 3.5), (21, -29, 9.5), u), lv((0, 0, 34), (0, 0, 60), u))
        c.data.lens = lerp(19, 24, u)
        upd_storm(R, f, t, fl, 1.4, rain, c, bolt=bolt)
    UPD = upd


# ---------------------------------------------------------------- S02 cyclone Arnab over the Bay of Bengal
def sh_s02():
    global UPD
    G = build_globe(sun_ll=(12, 70), cloudk=0.45, india=True)
    S.world.node_tree.nodes['Background'].inputs[1].default_value = 0.05
    cp = patch('cyclone', 1.011, 5.0, 28.0, 75.5, 98.5, 260 if LOW else 420)
    cp.data.materials.append(cyclone_mat()); cp.visible_shadow = True
    od = state_outline('Orissa'); of = state_fill('Orissa')
    ap = state_outline('Andhra Pradesh', col=(1.0, 0.45, 0.1), st=5.0, alpha='apA')
    c = camera(35, (0.001, 100))
    soft_world((0.02, 0.03, 0.05), 1.0)
    def upd(f):
        t = f / 25.0; u = eio(f / NF)
        orbit(c, lerp(2.0, 9.0, u), lerp(84.0, 86.0, u), lerp(2.35, 1.42, u), tgt_ll=(lerp(15.0, 18.0, u), lerp(85.0, 85.8, u)), tgt_r=lerp(0.6, 0.98, u))
        setv('cyc_t', -0.22 * t)
        k = ease((f - 74) / 18.0)
        setv('odA', k); setv('odF', 0.32 * k * (0.75 + 0.25 * math.sin(f * 0.35)))
        setv('apA', 0.6 * ease((f - 95) / 18.0))
    UPD = upd


# ---------------------------------------------------------------- S03 storm sea at Puri, reveal of the temple
def sh_s03():
    global UPD
    R = storm_set(seaside=-470, flood=1.2)
    oc, md = storm_ocean(loc=(0, -1050, -0.6))
    g_ = bpy.data.objects['ground']; g_.scale.y = (4500 + 445) / 9000.0; g_.location.y = (4500 - 445) / 2.0
    moon = sun(8, 10, 0.9, (0.6, 0.7, 1.0), 3.0)
    sand = principled_mat('sand', (0.11, 0.095, 0.08), 0.3)
    plane('beach', 2400, 90, (0, -440, 0.02), mat=sand)
    rnd = random.Random(4)
    spots = [(rnd.uniform(-260, 260), rnd.uniform(-420, -395), 0) for _ in range(24)] + [(rnd.uniform(-60, 140), rnd.uniform(-405, -380), 0) for _ in range(10)]
    pv = palms(spots, 0.5)
    c = camera(24, (0.3, 12000))
    rain = Rain(n=12000, box=(44, 44, 30))
    bolt = bolt_obj('bolt3', (420, 900, 900), (380, 860, 0), 9, 7, 2.2)
    fl = [(56, 0.32, 95), (150, 0.28, 70)]
    def upd(f):
        t = f / 25.0; u = eio(f / NF)
        md.time = 3.0 + t * 1.0
        look(c, lv((60, -760, 5.0), (30, -560, 18), u), lv((20, -380, 10), (0, 0, 44), ease(u * 1.15)))
        c.data.lens = lerp(22, 30, u)
        sway_palms(pv, t, WIND, 1.6)
        upd_storm(R, f, t, fl, 1.4, rain, c, bolt=bolt)
    UPD = upd


# ---------------------------------------------------------------- S04 daily seva: golden-hour drone orbit (calm)
def day_set(hdri='belfast_sunset_puresky', sun_el=14, sun_az=250, strength=1.0, sun_k=3.2, rope=True):
    R = {}
    world_hdri(hdri, strength, math.radians(sun_az - 90))
    R['sun'] = sun(sun_el, sun_az, sun_k, (1.0, 0.78, 0.55), 1.2)
    T = build_temple(low=False, wet=0.0); R['T'] = T
    courtyard(); ground()
    tower_lions(T['mats']['stone']); tower_motifs(T['mats']['stone'])
    if not LOW: shrines(10)
    R['city'] = city(n=3200 if not LOW else 500, night=False, rmax=1100)
    setv('townlit', 0.0)
    for mn in ('town', 'ground'):
        if mn in bpy.data.materials: add_haze(bpy.data.materials[mn], (0.78, 0.66, 0.58), 1 / 700.0)
    R['flag'] = Flag('bana', (0, 0.3, MAST_TOP - 0.1), (0, 0.3, MAST_TOP - 2.7), 6.8, cloth_mat('bana_m', (0.62, 0.02, 0.02), pattern='bana'), seed=2, amp=0.18)
    R['small'] = []
    if rope:
        R['small'] = mast_flags()
    return R


def upd_day(R, t, strength=0.8, fdir=(1, -0.4, 0)):
    R['flag'].update(t, fdir, strength)
    for f_ in R['small']: f_.update(t + f_.seed, fdir, strength)


def sh_s04():
    global UPD
    R = day_set(sun_el=12, sun_az=225, strength=0.42, sun_k=11.0); R["sun"].data.color = (1.0, 0.62, 0.34)
    c = camera(26, (0.5, 12000))
    def upd(f):
        t = f / 25.0; u = eio(f / NF)
        a = math.radians(lerp(-130, -100, u)); rr = lerp(78, 66, u)
        look(c, (math.cos(a) * rr, math.sin(a) * rr - 10, lerp(12, 22, u)), (0, -6, lerp(36, 42, u)))
        upd_day(R, t)
    UPD = upd


# ---------------------------------------------------------------- S05 servitor climbs with the new flags (day)
def sh_s05():
    global UPD
    R = day_set(sun_el=18, sun_az=200)
    sv = servitor('sev', (0, 0, 0), 0, 'climb_a', top_col=(0.9, 0.88, 0.8), bot_col=(0.85, 0.42, 0.06), wet=False)
    arm = bpy.data.objects[sv['arm']]
    bund = sph('bundle', 0.16, (0, 0, 0), cloth_mat('bund_m', (0.72, 0.05, 0.03)), 3); bund.scale = (1.3, 0.6, 1.1)
    sv2 = servitor('sev2', (0, 0, 0), 0, 'climb_b', top_col=(0.8, 0.78, 0.72), bot_col=(0.8, 0.12, 0.05), wet=False)
    arm2 = bpy.data.objects[sv2['arm']]
    c = camera(32, (0.2, 12000))
    def upd(f):
        t = f / 25.0; u = f / NF
        z = lerp(43.0, 46.2, u)
        p = place_on_gandi(z, -76, 0.55)
        sv.location = p; sv.rotation_euler = (math.radians(gandi_slope(z) + 8), 0, math.radians(194))
        ph = (t / 1.3) % 2.0
        set_pose(arm, 'climb_a', 'climb_b', ease(ph) if ph < 1 else ease(2 - ph))
        bpy.context.view_layer.update()
        sp2 = arm.pose.bones[[b.name for b in arm.pose.bones if b.name.startswith('Spine2_')][0]]
        bund.location = arm.matrix_world @ sp2.head - (p - Vector((0, 0, p.z))).normalized() * -0.0 + (Vector((p.x, p.y, 0)).normalized() * 0.17)
        z2 = z + 3.4; p2 = place_on_gandi(z2, -104, 0.55)
        sv2.location = p2; sv2.rotation_euler = (math.radians(gandi_slope(z2) + 8), 0, math.radians(166))
        set_pose(arm2, 'climb_b', 'climb_a', ease((ph + 0.5) % 1.0))
        look(c, (p.x + lerp(3.0, 1.6, u), p.y - lerp(6.5, 5.5, u), z - lerp(1.6, 0.6, u)), (p.x - 0.4, p.y + 0.2, z + lerp(1.6, 2.4, u)))
        upd_day(R, t)
    UPD = upd


# ---------------------------------------------------------------- S06 18 years: Singhadwara doors close
def sh_s06():
    global UPD
    world_hdri('overcast_soil_puresky', 0.22, 0.0, tint=(0.75, 0.78, 0.9))
    sun(6, 250, 0.6, (1.0, 0.6, 0.35), 2.0)
    T = build_temple(low=True); courtyard(); ground()
    G = singhadwara()
    city(n=500 if not LOW else 200, night=False); setv('townlit', 0.0)
    c = camera(28, (0.2, 9000))
    fy = G['fy']
    def upd(f):
        t = f / 25.0; u = eio(f / NF)
        set_doors(G, (f - 12) / (NF - 40))
        look(c, lv((4.2, fy - 15.5, 1.5), (2.2, fy - 10.5, 2.0), u), lv((0, fy, 4.6), (0, fy, 4.2), u))
    UPD = upd


# ---------------------------------------------------------------- S07 courtyard in heavy rain (night)
def sh_s07():
    global UPD
    R = storm_set()
    rnd = random.Random(7)
    pv = palms([(rnd.uniform(26, 44), rnd.uniform(-70, 20), 0) for _ in range(6)] + [(rnd.uniform(-44, -26), rnd.uniform(-70, 20), 0) for _ in range(6)], 0.36)
    c = camera(20, (0.1, 9000))
    rain = Rain(n=12000, box=(30, 30, 24), length=0.7)
    bolt = bolt_obj('bolt7', (-380, 820, 900), (-330, 760, 0), 13, 7, 1.8)
    fl = [(92, 1.0, 110)]
    def upd(f):
        t = f / 25.0; u = eio(f / NF)
        look(c, lv((34, -22, 0.8), (28, -16, 1.3), u), lv((0, -6, 22), (0, -2, 30), u))
        sway_palms(pv, t, WIND, 1.7)
        upd_storm(R, f, t, fl, 1.4, rain, c, bolt=bolt)
    UPD = upd


# ---------------------------------------------------------------- S08 214 ft: tilt up the tower with climbing servitors
def sh_s08():
    global UPD
    R = storm_set()
    svs = []
    for i, (z0, xo, ph) in enumerate([(30.0, 0.0, 0.0), (37.5, 1.4, 0.5)]):
        sv = servitor(f'sev{i}', (0, 0, 0), 0, 'climb_a', top_col=(0.8, 0.78, 0.72), bot_col=(0.8, 0.3, 0.05))
        dy = diya_lamp(f'dy{i}', (0, 0, 0), 1.6, 1.4, 160)
        svs.append((sv, bpy.data.objects[sv['arm']], dy, z0, xo, ph))
    c = camera(18, (0.2, 9000))
    rain = Rain(n=10000)
    bolt = bolt_obj('bolt8', (300, 800, 900), (260, 760, 0), 21, 7, 1.8)
    fl = [(18, 0.9, 70), (128, 1.0, 85)]
    def upd(f):
        t = f / 25.0; u = eio(f / NF)
        look(c, lv((24, -30, 3.0), (17, -23, 26), u), lv((0, -6, 14), (0, -3, 60), u))
        c.data.lens = lerp(17, 22, u)
        for sv, arm, dy, z0, xo, ph in svs:
            z = z0 + 0.8 * u
            p = place_on_gandi(z, -90, 0.32) + Vector((xo, 0, 0))
            sv.location = p; sv.rotation_euler = (math.radians(-gandi_slope(z) - 8), 0, 0)
            q = ((t / 1.4) + ph) % 2.0
            set_pose(arm, 'climb_a', 'climb_b', ease(q) if q < 1 else ease(2 - q))
            dy['root'].location = p + Vector((0.35, -0.55, 0.95))
            flicker(dy, f, int(z0), 1.5)
        upd_storm(R, f, t, fl, 1.4, rain, c, bolt=bolt)
    UPD = upd


# ---------------------------------------------------------------- S09 the seva goes on: flag changed at the Neelachakra
def sh_s09():
    global UPD
    R = storm_set(shr=False)
    old = Flag('bana_old', (0, 0.3, MAST_TOP - 0.1), (0, 0.3, MAST_TOP - 2.7), 6.0, cloth_mat('old_m', (0.38, 0.05, 0.04), pattern='bana'), seed=5, nx=40, ny=10)
    sv = servitor('sevA', (0.35, 0.95, Z_CHAKRA - CHAKRA_R - 0.15), 180, 'tie_flag', top_col=(0.78, 0.76, 0.7), bot_col=(0.8, 0.3, 0.05))
    sv2 = servitor('sevB', (2.9, -2.6, Z_AMLA + 1.45 + 0.6), 140, 'lamp_up', top_col=(0.75, 0.72, 0.66), bot_col=(0.75, 0.1, 0.04))
    arm2 = bpy.data.objects[sv2['arm']]
    dy = diya_lamp('dyB', (0, 0, 0), 1.6, 1.4, 220)
    c = camera(26, (0.1, 9000))
    rain = Rain(n=9500)
    fl = [(40, 0.8, 60), (140, 0.9, 90)]
    def upd(f):
        t = f / 25.0; u = eio(f / NF)
        a = math.radians(lerp(-70, -25, u)); rr = lerp(9.5, 7.5, u)
        look(c, (math.cos(a) * rr, math.sin(a) * rr, lerp(Z_CHAKRA - 1.5, Z_CHAKRA + 0.6, u)), (0, 0, lerp(Z_CHAKRA + 0.5, Z_CHAKRA + 2.4, u)))
        # old flag lowered (0..0.45), new flag hoisted (0.35..0.9)
        lo = ease(f / (NF * 0.45)); hi = ease((f - NF * 0.35) / (NF * 0.5))
        zo = lerp(MAST_TOP - 0.1, Z_CHAKRA + 0.2, lo)
        old.update(t, FLAGDIR, 1.2, (0, 0.3, zo), (0, 0.3, zo - 2.4))
        old.ob.hide_render = lo > 0.98
        zn = lerp(Z_CHAKRA + 0.4, MAST_TOP - 0.1, hi)
        R['flag'].hb = Vector((0, 0.3, zn - 2.7)); R['flag'].ht = Vector((0, 0.3, zn))
        upd_storm(R, f, t, fl, 1.4 * (0.25 + 0.75 * hi), rain, c)
        R['flag'].ob.hide_render = hi < 0.02
        bpy.context.view_layer.update()
        hb = arm2.pose.bones[[b.name for b in arm2.pose.bones if b.name.startswith('LeftHand_')][0]]
        dy['root'].location = arm2.matrix_world @ hb.tail + Vector((0, 0, 0.05))
        flicker(dy, f, 3, 1.6)
    UPD = upd


# ---------------------------------------------------------------- S10 the miracle: flag flies against the wind
def sh_s10():
    global UPD
    R = storm_set(shr=False)
    c = camera(30, (0.1, 9000))
    rain = Rain(n=11000, speed=8.0, length=1.2)
    fl = [(30, 0.7, 80), (122, 1.0, 100)]
    def upd(f):
        t = f / 25.0; u = eio(f / NF)
        look(c, lv((3.0, -12.0, MAST_TOP - 6.0), (1.5, -9.8, MAST_TOP - 5.0), u), lv((-2.2, 0.3, MAST_TOP - 0.6), (-2.6, 0.3, MAST_TOP - 0.4), u))
        upd_storm(R, f, t, fl, 1.5, rain, c, wind=(9.0, 2.0))
        setv('cloudt', t * 0.09)
    UPD = upd


# ---------------------------------------------------------------- S11 night drone orbit of the dome, flag flying proudly
def sh_s11():
    global UPD
    R = storm_set()
    c = camera(24, (0.2, 9000))
    rain = Rain(n=9500)
    bolt = bolt_obj('bolt11', (-500, -700, 900), (-450, -640, 0), 31, 7, 2.0)
    fl = [(38, 1.0, -120), (118, 0.7, 60)]
    def upd(f):
        t = f / 25.0; u = eio(f / NF)
        a = math.radians(lerp(-150, -80, u)); rr = lerp(30, 24, u)
        look(c, (math.cos(a) * rr, math.sin(a) * rr, lerp(70, 66, u)), (0, 0, lerp(61, 63, u)))
        upd_storm(R, f, t, fl, 1.4, rain, c, bolt=bolt)
    UPD = upd


# ---------------------------------------------------------------- S12 macro: a diya flame refuses to die in the rain
def sh_s12():
    global UPD
    R = storm_set(shr=False, rope=False)
    p0 = Vector((math.cos(math.radians(-100)) * 5.15, math.sin(math.radians(-100)) * 5.15, Z_AMLA + 1.44))
    dy = diya_lamp('dyM', p0, 1.6, 1.0, 7)
    dy2 = diya_lamp('dyM2', p0 + Vector((-0.9, 0.25, 0)), 1.6, 1.0, 7)
    dy3 = diya_lamp('dyM3', p0 + Vector((1.0, 0.3, 0)), 1.6, 1.0, 7)
    c = camera(60, (0.01, 9000))
    dof(c, 0.75, 2.0)
    rain = Rain(n=7000, box=(5, 5, 5), length=0.5, width=0.0014, speed=8.0, near=0.12)
    setv('rainE', 1.3); setv('rainA', 0.55); rain.fwd = 1.3
    fl = [(60, 0.6, 80)]
    def upd(f):
        t = f / 25.0; u = eio(f / NF)
        look(c, p0 + lv((0.18, -0.95, 0.12), (0.08, -0.62, 0.12), u), p0 + Vector((0.05, 0, 0.24)))
        c.data.dof.focus_distance = (c.location - (p0 + Vector((0.08, 0, 0.2)))).length
        for i, d_ in enumerate((dy, dy2, dy3)): flicker(d_, f, i * 3 + 1, 1.7)
        upd_storm(R, f, t, fl, 1.4, rain, c, wind=(1.8, 0.5))
    UPD = upd


# ---------------------------------------------------------------- S13 servitors with burning lamps on the amalaka in the storm
def sh_s13():
    global UPD
    R = storm_set(shr=False)
    dys = []
    for k in range(9):
        a = math.radians(-150 + k * 16)
        dys.append(diya_lamp(f'dyr{k}', (math.cos(a) * 5.15, math.sin(a) * 5.15, Z_AMLA + 1.44), 1.6, 1.4, 120))
    sv = servitor('sevL', (math.cos(math.radians(-70)) * 5.9, math.sin(math.radians(-70)) * 5.9, Z_AMLA + 1.1), 200, 'lamp_up', top_col=(0.8, 0.78, 0.72), bot_col=(0.8, 0.3, 0.05))
    sv2 = servitor('sevM', (math.cos(math.radians(-118)) * 5.2, math.sin(math.radians(-118)) * 5.2, Z_AMLA + 1.45), 150, 'hold_lamp', top_col=(0.72, 0.7, 0.64), bot_col=(0.75, 0.1, 0.04))
    arms = [bpy.data.objects[sv['arm']], bpy.data.objects[sv2['arm']]]
    hd = [diya_lamp('dyh0', (0, 0, 0), 1.6, 1.5, 240), diya_lamp('dyh1', (0, 0, 0), 1.6, 1.5, 240)]
    c = camera(28, (0.1, 9000))
    rain = Rain(n=10000)
    bolt = bolt_obj('bolt13', (450, 820, 900), (400, 760, 0), 41, 7, 2.0)
    fl = [(98, 1.0, 70)]
    def upd(f):
        t = f / 25.0; u = eio(f / NF)
        a = math.radians(lerp(-120, -62, u)); rr = lerp(12.5, 10.0, u)
        look(c, (math.cos(a) * rr, math.sin(a) * rr, lerp(Z_AMLA + 2.6, Z_AMLA + 4.2, u)), (math.cos(a) * 4.0, math.sin(a) * 4.0, Z_AMLA + 2.0))
        bpy.context.view_layer.update()
        for arm, d_ in zip(arms, hd):
            hb = arm.pose.bones[[b.name for b in arm.pose.bones if b.name.startswith('LeftHand_')][0]]
            d_['root'].location = arm.matrix_world @ hb.tail + Vector((0, 0, 0.04))
        for i, d_ in enumerate(dys + hd): flicker(d_, f, i * 2 + 1, 1.6)
        upd_storm(R, f, t, fl, 1.4, rain, c, bolt=bolt)
    UPD = upd


# ---------------------------------------------------------------- S14 dawn after the storm: devotees bow
def sh_s14():
    global UPD
    R = day_set('belfast_sunset_puresky', sun_el=5, sun_az=95, strength=0.9, sun_k=3.0)
    if 'shrine3' in bpy.data.objects: bpy.data.objects['shrine3'].location = (48.0, 22.0, bpy.data.objects['shrine3'].location.z)
    for m in ('khondalite', 'laterite', 'lime_white', 'paving', 'wallstone'):
        setv('wet', 0.85, [bpy.data.materials[m]] if m in bpy.data.materials else None)
    cols = [((0.92, 0.9, 0.82), (0.85, 0.4, 0.05)), ((0.85, 0.3, 0.05), (0.92, 0.9, 0.82)), ((0.75, 0.08, 0.05), (0.9, 0.85, 0.75)), ((0.95, 0.75, 0.1), (0.85, 0.82, 0.75))]
    rnd = random.Random(14)
    for i in range(10 if not LOW else 3):
        tc, bc = cols[i % 4]
        x = 24 + (i % 5) * 1.4 + rnd.uniform(-0.3, 0.3); y = -6 + (i // 5) * 1.8 + (i % 5) * 0.9 + rnd.uniform(-0.3, 0.3)
        servitor(f'dev{i}', (x, y, 0), 90 + rnd.uniform(-8, 8), 'pranam', top_col=tc, bot_col=bc, wet=False)
    c = camera(26, (0.2, 9000))
    def upd(f):
        t = f / 25.0; u = eio(f / NF)
        look(c, lv((37, -4.0, 1.4), (44, -9, 9.0), u), lv((26, -2.5, 1.6), (0, 0, 34), ease(u * 1.1)))
        upd_day(R, t, 0.6)
    UPD = upd


# ---------------------------------------------------------------- S15 CTA: Neelachakra at sunrise, Jai Jagannath
def sh_s15():
    global UPD
    R = day_set('belfast_sunset_puresky', sun_el=8, sun_az=110, strength=1.0, sun_k=3.5)
    c = camera(30, (0.1, 9000))
    def upd(f):
        t = f / 25.0; u = eio(f / NF)
        a = math.radians(lerp(-125, -100, u)); rr = lerp(7.5, 6.6, u)
        look(c, (math.cos(a) * rr, math.sin(a) * rr, lerp(Z_CHAKRA - 2.6, Z_CHAKRA - 1.6, u)), (0, 0, lerp(Z_CHAKRA + 0.8, Z_CHAKRA + 1.6, u)))
        upd_day(R, t, 0.9)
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
