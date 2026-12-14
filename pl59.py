import bpy, sys, os, math, json, random
import numpy as np
from mathutils import Vector, Euler, Matrix, Quaternion

argv = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = argv[0], argv[1], float(argv[2]), int(argv[3])
FRAME = int(argv[4]) if len(argv) > 4 else None
A = os.environ.get('ASSETS', '/home/user/reel59/assets')
OUT = os.environ.get('OUT', f'/home/user/reel59/st')
LOW = bool(os.environ.get('LOWMEM'))
SHOTS = {'S01': (0, 96), 'S02': (96, 224), 'S03': (224, 308), 'S04': (308, 459), 'S05': (459, 552), 'S06': (552, 620),
         'S07': (620, 790), 'S08': (790, 1032), 'S09': (1032, 1108), 'S10': (1108, 1185), 'S11': (1185, 1244), 'S12': (1244, 1385),
         'S13': (1385, 1585), 'S14': (1585, 1685), 'S15': (1685, 1785)}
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

# ======================================================================= ROOM (S01, S06, S15)
KERO = (0.12, 0.45, 1.0)


def room_set(lpg=False, bulb=False):
    floor = plane('floor', 7, 7, (0, 0, 0), mat=tex_mat('mud', 'brown_mud_02', 0.9, tint=(0.95, 0.85, 0.72)))
    wm = tex_mat('wall', 'plastered_wall_04', 0.55, tint=(1.0, 0.86, 0.68), nrm=1.4)
    # back wall at y=1.0 with window hole x[-0.38,0.38] z[1.12,1.78]
    WY = 1.0; X0, X1, Z0, Z1 = -0.38, 0.38, 1.12, 1.78
    for nm, xa, xb, za, zb in (('wl', -3.5, X0, 0, 3.2), ('wr', X1, 3.5, 0, 3.2), ('wb', X0, X1, 0, Z0), ('wt', X0, X1, Z1, 3.2)):
        box(nm, (xb - xa, 0.22, zb - za), ((xa + xb) / 2, WY + 0.11, (za + zb) / 2), wm)
    box('wside', (0.22, 6, 3.2), (-2.2, -1.5, 1.6), wm)
    wood = tex_mat('woodfr', 'wood_table_worn', 1.6, tint=(0.55, 0.4, 0.28))
    # window frame + iron bars
    for nm, sz, lc in (('fb', (0.86, 0.26, 0.05), (0, WY + 0.11, Z0)), ('ft', (0.86, 0.26, 0.05), (0, WY + 0.11, Z1)),
                       ('fl', (0.05, 0.26, 0.7), (X0, WY + 0.11, (Z0 + Z1) / 2)), ('fr', (0.05, 0.26, 0.7), (X1, WY + 0.11, (Z0 + Z1) / 2))):
        box(nm, sz, lc, wood, 0.006)
    iron = principled_mat('iron', (0.05, 0.05, 0.05), 0.45, 0.9)
    for k in range(5):
        cyl(f'bar{k}', 0.007, Z1 - Z0, (X0 + (X1 - X0) * (k + 1) / 6, WY + 0.06, (Z0 + Z1) / 2), iron, 12)
    # table
    tb = import_gltf(f'{A}/ph/WoodenTable_01/WoodenTable_01.gltf', name='table')
    mn, mx = bbox(kids(tb)); sx = 1.25 / (mx.x - mn.x)
    tb.scale = (sx, sx * 1.0, 0.78 / (mx.z - mn.z)); tb.location = (0, 0.62, 0)
    bpy.context.view_layer.update(); mn, mx = bbox(kids(tb)); TT = mx.z
    # props
    lan = import_gltf(f'{A}/ph/Lantern_01/Lantern_01.gltf', (0.2, 0.62, TT), (0, 0, 20), 1.15, 'lantern')
    gl = [o for o in kids(lan) if any(ms.material and 'glass' in ms.material.name.lower() for ms in o.material_slots)]
    gmn, gmx = bbox(gl if gl else kids(lan)); fc = (gmn + gmx) / 2; fc.z = gmn.z + (gmx.z - gmn.z) * 0.42
    lg = glass_mat('langlass', (1.0, 0.97, 0.92), 0.04)
    for o in gl:
        o.visible_shadow = False
        for ms in o.material_slots:
            if ms.material and 'glass' in ms.material.name.lower(): ms.material = lg
    fl = flame_obj('flame', fc, 0.014, 220.0)
    wick = cyl('wick', 0.004, 0.012, fc - Vector((0, 0, 0.016)), principled_mat('wickm', (0.05, 0.04, 0.03), 0.9))
    pl = point('flameL', fc, 6.0, (1.0, 0.52, 0.2), 0.012); pl.location = fc
    liq = liquid_mat('kero', (0.05, 0.32, 1.0), 2.0, 1.39, emit=0.25, ecol=(0.1, 0.4, 1.0))
    bt, lq = bottle('bottle', (-0.13, 0.52, TT), 0.8, liq)
    tin = import_gltf(f'{A}/ph/oil_tin/oil_tin.gltf', (-0.42, 0.75, TT), (0, 0, -25), 1.0, 'tin')
    jug = import_gltf(f'{A}/ph/metal_jug/metal_jug.gltf', (0.48, 0.8, TT), (0, 0, 150), 0.9, 'jug')
    # outside: night sky through window + soft moonlight
    world_hdr('dikhololo_night', 0.22, 120)
    area('moon', (0.3, 4.0, 2.6), (0, 0.5, 0.9), 18.0, (0.45, 0.6, 1.0), 1.2)
    area('fill', (-1.6, -1.5, 1.6), (0, 0.6, 0.9), 1.2, (0.5, 0.6, 0.9), 1.5)
    R = dict(TT=TT, flame=fl, fc=fc, light=pl, lantern=lan, bottle=bt, tin=tin)
    if lpg:
        cy = import_gltf(f'{A}/ph/small_lpg_tank/small_lpg_tank.gltf', (0.95, 0.35, 0), (0, 0, 200), 1.12, 'lpg')
        R['lpg'] = cy
        # 2-burner stove on a stool-ish crate
        cr = import_gltf(f'{A}/ph/wooden_crate_01/wooden_crate_01.gltf', (1.05, 0.62, 0), (0, 0, 5), 1.0, 'crate')
    if bulb:
        bz = 2.25
        wire = cyl('wire', 0.003, 3.2 - bz, (0.05, 0.35, bz + (3.2 - bz) / 2), principled_mat('wirem', (0.02, 0.02, 0.02), 0.5))
        bl = import_gltf(f'{A}/ph/lightbulb_01/lightbulb_01.gltf', (0.05, 0.35, bz), (180, 0, 0), 1.6, 'bulb')
        bmn, bmx = bbox(kids(bl)); bc = (bmn + bmx) / 2
        fil = sph('filament', 0.012, bc + Vector((0, 0, -0.01)), glow_mat('NOEM_fil', (1.0, 0.75, 0.45), 0.0))
        fil.visible_shadow = False
        bL = point('bulbL', bc, 0.0, (1.0, 0.82, 0.62), 0.03)
        R.update(bulbL=bL, fil=fil, bc=bc)
    return R


def flicker(f, seed=3):
    return 1.0 + 0.10 * math.sin(f * 1.7 + seed) + 0.06 * math.sin(f * 4.3 + 2 * seed) + 0.04 * math.sin(f * 9.1)


def set_flame(R, f, k=1.0):
    fk = flicker(f) * k
    R['light'].data.energy = 14.0 * fk
    setv('flamek', fk)
    R['flame'].scale = (0.55, 0.55, 1.6 * (0.9 + 0.1 * flicker(f, 7)) * max(k, 0.05))


def sh_s01():
    global UPD
    R = room_set()
    c = camera(42, (0.01, 300)); TT = R['TT']
    bp = R['bottle'].location
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        tgt = lv((bp.x + 0.01, bp.y, TT + 0.1), (0.04, 0.6, TT + 0.15), ease((f - 10) / 80))
        loc = lv((-0.25, 0.2, TT + 0.07), (0.03, -0.72, TT + 0.3), t)
        look(c, loc, tgt)
        dof(c, (Vector(tgt) - Vector(loc)).length, lerp(1.8, 3.2, t))
        set_flame(R, f)
        trk('bottle', f, (bp.x, bp.y, TT + 0.12)); trk('lantern', f, R['fc'] + Vector((0, 0, 0.12)))
    UPD = upd


def sh_s06():
    global UPD
    R = room_set(lpg=True, bulb=True)
    c = camera(30, (0.01, 300)); TT = R['TT']
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        loc = lv((-0.9, -2.1, 1.25), (-0.55, -1.75, 1.35), t)
        look(c, loc, (0.35, 0.55, 1.0))
        dof(c, (Vector((0.35, 0.55, 1.0)) - Vector(loc)).length, 4.0)
        on = 0.0 if f < 37 else (0.35 if f in (37, 38, 41) else (0.0 if f in (39, 40) else 1.0))
        R['bulbL'].data.energy = 95.0 * on
        set_em('NOEM_fil', 180.0 * on)
        set_flame(R, f, 1.0 - ease((f - 44) / 14))
        trk('lpg', f, Vector((0.95, 0.35, 0.72))); trk('bulb', f, R['bc'])
    UPD = upd


def sh_s15():
    global UPD
    R = room_set()
    c = camera(40, (0.01, 3000)); TT = R['TT']
    # far-away airliner nav lights crossing the window
    pr = sph('NOEM_navr', 0.9, (0, 0, 0), glow_mat('NOEM_navr', (1.0, 0.1, 0.05), 900.0))
    pg = sph('NOEM_navg', 0.9, (0, 0, 0), glow_mat('NOEM_navg', (0.1, 1.0, 0.3), 900.0))
    pw = sph('NOEM_navw', 1.1, (0, 0, 0), glow_mat('NOEM_navw', (1.0, 1.0, 1.0), 2500.0))
    for o in (pr, pg, pw): o.visible_shadow = False; o.visible_diffuse = False; o.visible_glossy = False
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        loc = lv((0.0, -0.95, TT + 0.12), (0.05, -0.55, TT + 0.2), t)
        look(c, loc, lv((0.1, 0.8, TT + 0.42), (0.05, 0.8, TT + 0.48), t))
        dof(c, 1.45, 4.0)
        set_flame(R, f)
        u = (f - 1) / (NF - 1)
        p = Vector((lerp(-260, 220, u), 900, lerp(330, 390, u)))
        pr.location = p + Vector((0, 0, 0)); pg.location = p + Vector((-34, -3, 0)); pw.location = p + Vector((-17, 18, 3))
        pw.hide_render = not (f % 25 in (0, 1))
        trk('plane', f, p); trk('lantern', f, R['fc'] + Vector((0, 0, 0.13)))
    UPD = upd


# ======================================================================= AIRLINER (S02, S09, S10)
def airliner(loc=(0, 0, 0), yaw=0.0, gear_ground=False):
    pl = import_gltf(f'{A}/sf/a320neo/scene.gltf', (0, 0, 0), (0, 0, 0), 0.5, 'a320')
    ks = kids(pl); v = world_verts(ks)
    mn = v.min(0); mx = v.max(0)
    ctr = Vector(((mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, 0))
    xm = mx[0]
    tipL = Vector(v[v[:, 0] > xm * 0.97].mean(0)); tipR = Vector(v[v[:, 0] < -xm * 0.97].mean(0))
    tail = Vector(v[v[:, 2] > mx[2] - 0.4].mean(0))
    nose = Vector(v[v[:, 1] < mn[1] + 0.3].mean(0))
    # engines: densest region near x=+-5.7, below wing -> pick verts with |x| in [4,7.5] and lowest z
    sel = v[(np.abs(v[:, 0] - 5.75) < 1.4)]
    eng = Vector(sel[sel[:, 2] < np.percentile(sel[:, 2], 8)].mean(0)) if len(sel) else Vector((5.7, -6, -1))
    holder = link(bpy.data.objects.new('plane_root', None))
    pl.parent = holder
    off = -ctr
    if gear_ground: off.z = -mn[2]
    pl.location = off
    holder.location = Vector(loc); holder.rotation_euler = (0, 0, math.radians(yaw))
    P = dict(root=holder, tipL=tipL + off, tipR=tipR + off, tail=tail + off, nose=nose + off, eng=eng + off, mn=Vector(mn) + off, mx=Vector(mx) + off)
    # nav lights (local -> parented)
    for nm, key, col, s in (('NOEM_nl', 'tipL', (1.0, 0.08, 0.04), 60.0), ('NOEM_nr', 'tipR', (0.1, 1.0, 0.3), 60.0), ('NOEM_ns', 'tail', (1, 1, 1), 0.0)):
        b = sph(nm, 0.12, P[key], glow_mat(nm, col, s)); b.parent = holder; b.visible_shadow = False; P[nm] = b
    return P


def lw(P, key):
    return P['root'].matrix_world @ P[key]


def sun_from(d, strength=4.0, col=(1, 0.8, 0.6), angle=1.0):
    l = bpy.data.lights.new('Sun', 'SUN'); l.energy = strength; l.color = col; l.angle = math.radians(angle)
    o = link(bpy.data.objects.new('Sun', l)); o.rotation_euler = (-Vector(d).normalized()).to_track_quat('-Z', 'Y').to_euler()
    return o




def contrail_mat():
    m, nt = mat_new('NOEM_contrail')
    tc = nt.new('ShaderNodeTexCoord'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sep.inputs[0])
    fade = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=1.0, i_3=0.0, i_4=0.75); nt.l.new(sep.outputs[0], fade.inputs[0])
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.45); fr = nt.new('ShaderNodeMath', operation='SUBTRACT', i_0=1.0); nt.l.new(lw.outputs['Facing'], fr.inputs[1])
    a = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(fade, a); nt.ln(fr, a, 0, 1)
    d = nt.new('ShaderNodeBsdfDiffuse'); d.inputs['Color'].default_value = (1, 0.97, 0.94, 1)
    tr = nt.new('ShaderNodeBsdfTransparent'); mx = nt.new('ShaderNodeMixShader'); nt.ln(a, mx); nt.ln(tr, mx, 0, 1); nt.ln(d, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o); m.blend_method = 'BLEND'
    return m


def sh_s02():
    global UPD
    P = airliner()
    sky_world(2.0, 282, 0.32, 1.0, 3.0, 3.0, alt=10500, tint=(1.0, 0.92, 0.85))
    sun_lamp(2.0, 282, 4.5, (1.0, 0.62, 0.35), 0.8)
    cloud_deck(-520, haze_col=(0.80, 0.86, 0.97), hk=1 / 9000.0)
    # contrails from both engines, trailing behind (+y)
    cm = contrail_mat()
    for sx in (1, -1):
        e = P['eng'].copy(); e.x *= sx if sx < 0 else 1
        e.x = abs(P['eng'].x) * sx
        pts = [(e.x * (1 + 0.15 * u), e.y + 6 + 900 * u, e.z + 0.3 - 4 * u) for u in np.linspace(0, 1, 60)]
        tr = curve_obj(f'contrail{sx}', pts, 1.0, cm, sides=16)
        # taper: thin near engine, wide far away
        me = tr.data
        for v in me.vertices:
            u = clamp((v.co.y - e.y - 6) / 900)
            ctr = Vector((e.x * (1 + 0.15 * u), e.y + 6 + 900 * u, e.z + 0.3 - 4 * u))
            v.co = ctr + (v.co - ctr) * (0.25 + 9.0 * u ** 0.8)
        tr.parent = P['root']; tr.visible_shadow = False
    c = camera(30, (0.1, 150000))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        P['root'].location = Vector((0, 0, 0.35 * math.sin(f * 0.05)))
        P['root'].rotation_euler = (math.radians(0.6 * math.sin(f * 0.04)), math.radians(1.2 * math.sin(f * 0.03 + 1)), 0)
        # low angle: camera below & beside the jet, looking up at it ("sir ke upar")
        loc = lv((40, 70, -9), (52, 10, -6), t)
        tgt = lv((0, -2, 2), (2, -2, 1), t)
        look(c, loc, tgt)
        set_em('NOEM_ns', 400.0 if f % 25 in (0, 1) else 0.0)
        bpy.context.view_layer.update()
        trk('eng', f, lw(P, 'eng')); trk('plane', f, P['root'].matrix_world.translation + Vector((0, 0, 3)))
    UPD = upd


def sh_s09():
    global UPD
    P = airliner(gear_ground=True, yaw=-35)
    sky_world(1.2, 333, 0.22, 1.0, 2.5, 3.0, tint=(0.9, 0.9, 1.0))
    sun_lamp(1.2, 333, 1.0, (1.0, 0.6, 0.35), 2.0)
    apron_env()
    area('flood', (-30, -40, 25), (0, 0, 3), 5000, (1.0, 0.8, 0.55), 6)
    jc = import_gltf(f'{A}/ph/metal_jerrycan/metal_jerrycan.gltf', (0, 0, 0), (0, 0, 35), 1.0, 'jcan')
    recolor(jc, None, hue=0.12)
    c = camera(30, (0.05, 8000))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        loc = lv((-3.0, -42, 1.3), (-2.0, -38.5, 1.25), t)
        look(c, loc, lv((0, 0, 4.0), (1, 0, 4.2), t))
        # jerrycan sits in the foreground, lower-left of frame
        d = (Vector((0, 0, 4)) - Vector(loc)).normalized()
        jc.location = Vector(loc) + d * 3.4 + Vector((-0.5, 0, 0)); jc.location.z = 0
        dof(c, 40, 5.6)
        trk('jcan', f, jc.location + Vector((0, 0, 0.5))); trk('plane', f, lw(P, 'eng'))
    UPD = upd


def sh_s10():
    global UPD
    P = airliner()
    sky_world(2.5, 282, 0.3, 1.0, 2.5, 3.0, alt=10500, tint=(0.95, 0.95, 1.0))
    sun_lamp(2.5, 282, 3.5, (1.0, 0.75, 0.55), 0.8)
    cloud_deck(-1400, haze_col=(0.82, 0.87, 0.97), hk=1 / 6000.0)
    # ice crystals streaming past the wing
    icem = principled_mat('ice', (0.9, 0.95, 1.0), 0.05, 0.0, emit=(0.7, 0.85, 1.0), es=0.6)
    rnd = random.Random(5); ice = []
    for k in range(90):
        o = sph(f'ice{k}', rnd.uniform(0.008, 0.02), (0, 0, 0), icem, 1); o.scale = (1, 4.0, 1); ice.append((o, rnd.random(), rnd.uniform(1.5, 16), rnd.uniform(-1.5, 3.5)))
    c = camera(24, (0.05, 150000))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        eng = lw(P, 'eng'); tip = lw(P, 'tipL')
        loc = lv((2.2, 3.5, 3.3), (2.6, 2.2, 3.0), t)
        look(c, loc, lv(tip * 0.55 + Vector((0, -3, -0.5)), tip * 0.7 + Vector((0, -4, -0.6)), t))
        for o, ph, x, z in ice:
            y = ((ph - f * 0.045) % 1.0) * 30 - 18
            o.location = (x, y, z)
        trk('wing', f, tip * 0.5 + Vector((0, -1.0, 0.6))); trk('eng', f, eng)
    UPD = upd

# ======================================================================= STUDIO helpers
def studio_world(cam=(0.012, 0.018, 0.03), strength=0.35, hdr='studio_small_08'):
    return world_hdr(hdr, strength, 0, cam_col=cam, cam_strength=1.0)


def dark_floor(col=(0.02, 0.025, 0.03), rough=0.18, size=60):
    return plane('sfloor', size, size, (0, 0, 0), mat=principled_mat('sfloor', col, rough, 0.0))


def mol_mats():
    C = principled_mat('atomC', (0.035, 0.035, 0.04), 0.22, 0.0)
    Hm = principled_mat('atomH', (0.85, 0.87, 0.9), 0.18, 0.0)
    Sm = principled_mat('atomS', (1.0, 0.78, 0.08), 0.25, 0.0, emit=(1.0, 0.7, 0.05), es=0.6)
    Bm = principled_mat('bond', (0.55, 0.57, 0.6), 0.25, 1.0)
    return C, Hm, Sm, Bm


def bond(a, b, r, mat, name='bond'):
    a, b = Vector(a), Vector(b); d = b - a
    o = cyl(name, r, d.length, (a + b) / 2, mat, 16)
    o.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
    return o


def alkane(n, root, C, Hm, Bm, sc=1.0, cc=1.54, s_end=False, Sm=None):
    """zig-zag alkane CnH2n+2 (optionally last C replaced by S-H : thiol) parented to root"""
    ang = math.radians(109.5 / 2)
    dx = cc * math.sin(ang); dy = cc * math.cos(ang)
    P = [Vector(((i - (n - 1) / 2) * dx, (dy / 2 if i % 2 else -dy / 2), 0)) * sc for i in range(n)]
    obs = {'C': [], 'H': [], 'S': None, 'Hs': []}
    for i, p in enumerate(P):
        isS = s_end and i == n - 1
        a = sph(f'C{i}', (0.55 if isS else 0.42) * sc, p, Sm if isS else C, 3); a.parent = root
        (obs.__setitem__('S', a) if isS else obs['C'].append(a))
        if i: b = bond(P[i - 1], p, 0.11 * sc, Bm); b.parent = root
        s = 1 if i % 2 else -1
        hs = []
        if not isS:
            hs += [Vector((0, s * 0.55, 0.83)), Vector((0, s * 0.55, -0.83))]
        if i == 0: hs.append(Vector((-0.9, -0.43 * 0 + s * 0.35, 0)).normalized())
        if i == n - 1: hs.append(Vector((0.9, s * 0.35, 0)).normalized())
        for k, hd in enumerate(hs):
            hp = p + hd.normalized() * 1.09 * sc
            h = sph(f'H{i}_{k}', 0.25 * sc, hp, Hm, 3); h.parent = root
            bb = bond(p, hp, 0.08 * sc, Bm); bb.parent = root
            obs['H'].append(h)
            if isS: obs['Hs'] += [h, bb]
    return obs, P


# ======================================================================= S03 molecule
def sh_s03():
    global UPD
    studio_world((0.008, 0.012, 0.022), 0.25)
    C, Hm, Sm, Bm = mol_mats()
    root = link(bpy.data.objects.new('mol', None))
    alkane(12, root, C, Hm, Bm, 0.6)
    area('kL', (-5, 1.5, 2), (0, 0, 0), 2500, (0.25, 0.55, 1.0), 2)
    area('kR', (5, 1.5, -1.5), (0, 0, 0), 2500, (1.0, 0.55, 0.15), 2)
    area('top', (-1, -4, 5), (0, 0, 0), 500, (1, 0.97, 0.95), 2)
    # dust motes
    dm = glow_mat('NOEM_dust', (0.6, 0.75, 1.0), 2.0)
    rnd = random.Random(3)
    for k in range(70):
        o = sph(f'dust{k}', rnd.uniform(0.006, 0.018), (rnd.uniform(-7, 7), rnd.uniform(-2, 6), rnd.uniform(-5, 5)), dm, 1); o.visible_shadow = False
    c = camera(40, (0.05, 200))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        root.rotation_euler = Euler((math.radians(-30 + 80 * t), 0, 0), 'XYZ')
        root.rotation_euler.rotate(Euler((0, math.radians(-62), 0)))
        look(c, lv((0.6, -8.2, 0.6), (0.2, -6.6, 0.3), t), (0, 0, 0))
        dof(c, 7.0, 5.6)
        bpy.context.view_layer.update()
        trk('molL', f, root.matrix_world @ Vector((-3.0, 0, 0))); trk('molR', f, root.matrix_world @ Vector((3.0, 0, 0)))
    UPD = upd


# ======================================================================= S04 distillation column (over refinery plate)
FRAC = [  # name, colour, tray range
    ('diesel', (1.0, 0.42, 0.06), range(0, 5)),
    ('kero', (0.15, 0.5, 1.0), range(5, 10)),
    ('petrol', (1.0, 0.8, 0.22), range(10, 15)),
]


def _clad_bump(m, n_sheets, strength):
    nt = NT(m); p = [x for x in nt.n if x.type == 'BSDF_PRINCIPLED'][0]
    tc = nt.new('ShaderNodeTexCoord'); sx = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sx.inputs[0])
    at = nt.new('ShaderNodeMath', operation='ARCTAN2'); nt.l.new(sx.outputs['Y'], at.inputs[0]); nt.l.new(sx.outputs['X'], at.inputs[1])
    mu = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=n_sheets / math.tau); nt.ln(at, mu)
    fr = nt.new('ShaderNodeMath', operation='FRACT'); nt.ln(mu, fr)
    sm = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.04); nt.ln(fr, sm)
    hz = nt.new('ShaderNodeMath', operation='FRACT'); zz = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=1 / 1.2); nt.l.new(sx.outputs['Z'], zz.inputs[0]); nt.ln(zz, hz)
    hs = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.02); nt.ln(hz, hs)
    mn = nt.new('ShaderNodeMath', operation='MINIMUM'); nt.ln(sm, mn); nt.ln(hs, mn, 0, 1)
    bp = nt.new('ShaderNodeBump', i_Strength=strength, i_Distance=0.02); nt.ln(mn, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')


def _boil_bump(m):
    nt = NT(m); p = [x for x in nt.n if x.type == 'BSDF_PRINCIPLED'][0]
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=9.0); vo.feature = 'SMOOTH_F1' if hasattr(vo, 'feature') else vo.feature
    nz = nt.new('ShaderNodeTexNoise', i_Scale=5.0, i_Detail=6.0)
    ad = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.5); nt.l.new(vo.outputs['Distance'], ad.inputs[0]); nt.l.new(nz.outputs['Fac'], ad.inputs[2])
    bp = nt.new('ShaderNodeBump', i_Strength=0.25, i_Distance=0.05); nt.ln(ad, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')


def sh_s04():
    global UPD
    RC, HC = 2.4, 34.0
    steel = principled_mat('steel', (0.55, 0.56, 0.58), 0.35, 0.9)
    insul = principled_mat('insul', (0.36, 0.37, 0.38), 0.32, 0.75)
    _clad_bump(insul, 96, 0.35)
    inner = principled_mat('inner', (0.035, 0.035, 0.04), 0.45, 0.8)
    cutA, cutB = -math.pi / 2 - 0.95, -math.pi / 2 + 0.95       # removed wedge facing camera (-y)
    a0, a1 = cutB, cutA + math.tau
    sh = lathe('shell', [(RC, 0.0), (RC, HC)], 96, insul, cap_bot=False, a0=a0, a1=a1)
    md = sh.modifiers.new('sol', 'SOLIDIFY'); md.thickness = 0.12; md.offset = 1
    sh.data.materials.append(inner); md.material_offset = 1
    # cut-edge glow trim
    trimm = glow_mat('NOEM_trim', (1.0, 0.6, 0.25), 0.9)
    for a in (a0, a1):
        o = box('trim', (0.05, 0.05, HC), (RC * math.cos(a), RC * math.sin(a), HC / 2), trimm); o.visible_shadow = False
    dome = lathe('dome', [(RC, HC), (RC * 0.92, HC + 0.9), (RC * 0.6, HC + 1.6), (0.01, HC + 1.9)], 64, steel, cap_bot=False)
    cyl('vent', 0.25, 3.0, (0.6, 0, HC + 3.0), steel, 24)
    for z in (6, 12, 18, 24, 30):     # insulation bands
        b = lathe('band', [(RC + 0.03, z - 0.08), (RC + 0.07, z), (RC + 0.03, z + 0.08)], 96, steel, cap_bot=False, a0=a0, a1=a1)
    # platforms with railings (half rings at back)
    for z in (9.5, 17.5, 26.5):
        pl_ = lathe('plat', [(RC, z), (RC + 1.3, z), (RC + 1.3, z + 0.12), (RC, z + 0.12)], 64, steel, cap_bot=False, a0=0.15, a1=math.pi - 0.15)
        rl = lathe('rail', [(RC + 1.25, z + 1.05), (RC + 1.3, z + 1.1)], 64, steel, cap_bot=False, a0=0.15, a1=math.pi - 0.15)
    # trays + liquid pools
    tray = principled_mat('tray', (0.16, 0.16, 0.17), 0.45, 0.9)
    pools = []
    for k in range(15):
        z = 3.0 + k * 1.95
        lathe(f'tray{k}', [(0.01, z), (RC - 0.05, z), (RC - 0.05, z + 0.08), (0.01, z + 0.08)], 64, tray, cap_bot=False)
        lathe(f'weir{k}', [(RC - 0.6, z), (RC - 0.6, z + 0.35), (RC - 0.55, z + 0.35)], 32, tray, cap_bot=False,
              a0=(0.2 if k % 2 else math.pi + 0.2), a1=(math.pi - 0.2 if k % 2 else math.tau - 0.2))
        for bi in range(10):
            ba = bi * math.tau / 10 + k * 0.3; br_ = (RC - 0.9) * (0.45 + 0.5 * ((bi * 7) % 3) / 2)
            cyl(f'bcap{k}_{bi}', 0.16, 0.22, (br_ * math.cos(ba), br_ * math.sin(ba), z + 0.3), tray, 16)
        for nm, col, rg in FRAC:
            if k in rg:
                m = principled_mat(f'NOEM_pool{k}', tuple(x * 0.25 for x in col), 0.06, 0.0, emit=col, es=2.0)
                _boil_bump(m)
                p = lathe(f'pool{k}', [(0.01, z + 0.08), (RC - 0.07, z + 0.08), (RC - 0.07, z + 0.24), (0.01, z + 0.24)], 64, m, cap_bot=False, cap_top=True)
                pools.append((p, m, nm, col))
    # crude in sump, glowing hot
    sump = principled_mat('NOEM_sump', (0.25, 0.08, 0.02), 0.1, 0.0, emit=(1.0, 0.3, 0.05), es=0.35)
    lathe('sump', [(0.01, 0.3), (RC - 0.08, 0.3), (RC - 0.08, 1.8), (0.01, 1.8)], 64, sump, cap_bot=False, cap_top=True)
    # vapour bubbles rising
    vm = glow_mat('NOEM_vap', (1.0, 0.8, 0.55), 2.5)
    rnd = random.Random(11); vap = []
    for k in range(160):
        a = rnd.uniform(0, math.tau); r = rnd.uniform(0.2, RC - 0.3)
        o = sph(f'vap{k}', rnd.uniform(0.025, 0.05), (0, 0, 0), vm, 1); o.visible_shadow = False
        vap.append((o, r * math.cos(a), r * math.sin(a), rnd.random(), rnd.uniform(0.7, 1.3)))
    # side draw pipes with coloured flow
    draws = {}
    for nm, col, rg in FRAC:
        z = 3.0 + (rg[0] + 2) * 1.95 + 0.4
        pts = [(RC + 0.05, 0.6, z), (RC + 3.0, 0.6, z), (RC + 3.6, 0.6, z - 0.6), (RC + 3.6, 0.6, 0.5)]
        curve_obj(f'pipe_{nm}', pts, 0.32, steel, sides=20)
        fm = flow_mat(f'NOEM_flow_{nm}', col, 12.0, f'ph_{nm}', f'fa_{nm}')
        curve_obj(f'flow_{nm}', pts, 0.34, fm, sides=20)
        draws[nm] = Vector((RC + 2.0, 0.6, z + 0.5))
    # furnace feed at base
    furn = box('furnace', (5, 4, 6), (-9, 3, 3), principled_mat('furn', (0.08, 0.08, 0.085), 0.5, 0.8))
    box('furnwin', (1.6, 0.05, 0.8), (-9, 0.98, 1.6), principled_mat('NOEM_fw', (0.1, 0.03, 0.0), 0.5, 0.0, emit=(1.0, 0.3, 0.05), es=3.0))
    curve_obj('feed', [(-6.5, 3, 2.0), (-4, 1.5, 2.0), (-RC, 0.6, 2.0)], 0.4, steel, sides=20)
    curve_obj('feedflow', [(-6.5, 3, 2.0), (-4, 1.5, 2.0), (-RC, 0.6, 2.0)], 0.42, flow_mat('NOEM_flow_feed', (1.0, 0.35, 0.05), 10.0, 'ph_feed', 'fa_feed'), sides=20)
    # lighting: dusk refinery
    sky_world(0.6, 20, 0.25, 1.2, 3.0, 4.0, tint=(1.0, 0.85, 0.85))
    sun_lamp(0.6, 20, 1.2, (1.0, 0.5, 0.25), 2.0)
    refinery_bg()
    point('inL1', (0, 0.5, 12), 40, (1.0, 0.75, 0.5), 0.5)
    point('inL2', (0, 0.5, 24), 40, (1.0, 0.8, 0.6), 0.5)
    area('key', (-14, -20, 20), (0, 0, 15), 9000, (1.0, 0.72, 0.45), 8)
    c = camera(35, (0.1, 20000))
    zP, zK, zD = [3.0 + (rg[0] + 2) * 1.95 for _, _, rg in FRAC][::-1]  # petrol, kero, diesel
    def upd(f):
        # camera path: wide -> petrol (f45-60) -> diesel (f80-95) -> kerosene (f115+)
        k1 = eio((f - 8) / 42); k2 = eio((f - 64) / 24); k3 = eio((f - 98) / 28)
        loc = lv((10, -58, 17), (6, -26, zP + 2.0), k1)
        loc = loc.lerp(Vector((6, -26, zD + 2.5)), k2)
        loc = loc.lerp(Vector((4.5, -19, zK + 1.5)), k3)
        tgt = lv((0, 0, 17), (0.6, 0, zP), k1).lerp(Vector((0.6, 0, zD)), k2).lerp(Vector((0.8, 0, zK)), k3)
        look(c, loc, tgt)
        hi = {'petrol': env1(f, 46, 999), 'diesel': env1(f, 82, 999), 'kero': env1(f, 120, 999)}
        for p, m, nm, col in pools:
            pb = [n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'][0]
            base = 0.7 if f < 40 else 0.35
            pb.inputs['Emission Strength'].default_value = base + (1.6 if nm == 'kero' else 1.1) * hi[nm] * (1 if f < 120 or nm == 'kero' else 0.4)
        for nm in ('petrol', 'kero', 'diesel', 'feed'):
            setv(f'ph_{nm}', f * 0.02); setv(f'fa_{nm}', 1.0 if nm == 'feed' else clamp(0.15 + hi[nm]))
        for o, x, y, ph, sp in vap:
            z = ((ph + f * 0.006 * sp) % 1.0) * (HC - 2) + 1.8
            o.location = (x, y, z)
        trk('petrol', f, draws['petrol']); trk('kero', f, draws['kero']); trk('diesel', f, draws['diesel'])
        trk('col_top', f, (0, 0, HC + 2))
    UPD = upd


def env1(f, a, b, fi=8):
    return clamp((f - a) / fi) * clamp((b - f) / fi)


# ======================================================================= S05 india households
def sh_s05():
    global UPD
    R = build_globe((8, 30), 0.25, india=True); cam_bg()
    # household lights inside india mask
    im = img(f'{A}/earth/india_mask.png', True)
    w, h = im.size; buf = np.empty(w * h * im.channels, np.float32); im.pixels.foreach_get(buf); px = buf.reshape(h, w, -1)[..., 0].copy(); del buf
    rnd = np.random.RandomState(4)
    ys, xs = np.where(px > 0.5)
    sel = rnd.choice(len(xs), 2600, replace=False)
    lat = 4.0 + (ys[sel] + rnd.rand(len(sel))) / h * 36.0     # pixels row 0 = bottom (blender)
    lon = 64.0 + (xs[sel] + rnd.rand(len(sel))) / w * 36.0
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=1.0)
    proto = bpy.context.object; pv = np.array([v.co[:] for v in proto.data.vertices]); pf = [tuple(p.vertices) for p in proto.data.polygons]
    bpy.data.objects.remove(proto)
    V = []; F = []; AT = []
    # appear time: spread outwards from centre (Delhi-ish) with noise
    for k in range(len(sel)):
        c = dirll(lat[k], lon[k], 1.0045); r = 0.0008 + 0.0007 * rnd.rand()
        d = math.hypot(lat[k] - 24, lon[k] - 79) / 22.0
        at = clamp(0.15 + 0.6 * d + 0.25 * rnd.rand(), 0, 1)
        b = len(V)
        for v in pv: V.append(tuple(c + Vector(v) * r)); AT.append(at)
        for p in pf: F.append(tuple(b + i for i in p))
    me = bpy.data.meshes.new('homes'); me.from_pydata(V, [], F); me.update()
    at = me.attributes.new('at', 'FLOAT', 'POINT'); at.data.foreach_set('value', np.array(AT, np.float32))
    m, nt = mat_new('NOEM_homes')
    an = nt.new('ShaderNodeAttribute', attribute_name='at')
    tv = nt.new('ShaderNodeValue', name='tnow'); tv.outputs[0].default_value = 0.0
    sub = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.ln(tv, sub, 0, 0); nt.l.new(an.outputs['Fac'], sub.inputs[1])
    mr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.06); nt.ln(sub, mr)
    e = nt.new('ShaderNodeEmission', i_Strength=4.0); e.inputs['Color'].default_value = (0.1, 0.45, 1.0, 1)
    tr = nt.new('ShaderNodeBsdfTransparent'); mx = nt.new('ShaderNodeMixShader'); nt.ln(mr, mx); nt.ln(tr, mx, 0, 1); nt.ln(e, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o); m.blend_method = 'BLEND'
    ho = link(bpy.data.objects.new('homes', me)); ho.data.materials.append(m); ho.visible_shadow = False
    india_outline(1.0035, 0.0014, (0.4, 0.7, 1.0), 5.0)
    c = camera(35, (0.01, 100))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        orbit(c, lerp(6, 10, t), lerp(76, 82, t), lerp(1.95, 1.62, t), tgt_ll=(22, 80), tgt_r=1.0)
        sun_to(R, (8, lerp(28, 34, t)))
        setv('tnow', lerp(-0.05, 1.08, ease((f - 4) / 70)))
        setv('indoutA', ease((f - 2) / 14) * 0.9)
        setv('indA', 1.0)
        trk('india', f, dirll(23, 79, 1.0))
    UPD = upd


# ======================================================================= S07 black market pour
def sh_s07():
    global UPD
    plane('ground', 14, 14, (0, 0, 0), mat=tex_mat('asph', 'asphalt_02', 0.8, rough_mul=0.35, val=0.7))
    box('wall', (12, 0.3, 5), (0, 2.4, 2.5), tex_mat('corr', 'corrugated_iron', 0.6, tint=(0.75, 0.55, 0.4)))
    br = import_gltf(f'{A}/ph/Barrel_01/Barrel_01.gltf', (0, 0.4, 0), (0, 0, 70), 1.0, 'barrel')
    recolor(br, (0.18, 0.2, 0.22))
    bmn, bmx = bbox(kids(br)); top = bmx.z
    steel = principled_mat('funnel', (0.6, 0.6, 0.62), 0.3, 1.0)
    fn = lathe('funnel', [(0.02, top + 0.0), (0.03, top + 0.08), (0.17, top + 0.26), (0.18, top + 0.28)], 48, steel, cap_bot=False)
    fn.location = (0.08, 0.4 + 0.05, 0); fn.modifiers.new('s', 'SOLIDIFY').thickness = 0.004
    jc = import_gltf(f'{A}/ph/metal_jerrycan/metal_jerrycan.gltf', (0, 0, 0), (0, 0, 0), 1.0, 'jcan')
    recolor(jc, None, rough=0.5, hue=0.12)
    jc.location = (0.42, 0.42, top + 0.42); jc.rotation_euler = (math.radians(0), math.radians(-118), math.radians(0))
    # crates + stacked tins in the background
    for k, (x, y, r) in enumerate(((-1.3, 1.6, 10), (-1.1, 1.75, -8), (1.5, 1.8, 20))):
        import_gltf(f'{A}/ph/wooden_crate_01/wooden_crate_01.gltf', (x, y, 0), (0, 0, r), 1.0, f'crate{k}')
    for k in range(6):
        import_gltf(f'{A}/ph/oil_tin/oil_tin.gltf', (-1.6 + 0.16 * k, 1.1 + 0.05 * (k % 2), 0), (0, 0, 15 * k), 1.0, f'tin{k}')
    j2 = import_gltf(f'{A}/ph/plastic_jerrycan/plastic_jerrycan.gltf', (1.1, 1.0, 0), (0, 0, -30), 1.0, 'pj')
    recolor(j2, (0.1, 0.3, 0.85))
    # pouring stream
    bpy.context.view_layer.update()
    vj = world_verts(kids(jc)); spv = Vector(vj[np.argmin(vj[:, 2])])
    want = Vector((0.11, 0.45, top + 0.58)); jc.location += want - spv; bpy.context.view_layer.update()
    sp = want + Vector((0, 0, -0.01)); fe = Vector((0.08, 0.45, top + 0.06))
    pts = [sp.lerp(fe, u) + Vector((0.05 * math.sin(u * math.pi) * (1 - u), 0, 0)) for u in np.linspace(0, 1, 30)]
    liq = liquid_mat('kero7', (0.02, 0.25, 1.0), 1.5, 1.39, emit=0.9, ecol=(0.05, 0.35, 1.0))
    st = curve_obj('stream', [tuple(p) for p in pts], 0.016, liq, sides=12)
    dm = st.modifiers.new('d', 'DISPLACE'); tx = bpy.data.textures.new('stx', 'CLOUDS'); tx.noise_scale = 0.03; dm.texture = tx; dm.strength = 0.006
    emp = link(bpy.data.objects.new('stxE', None)); dm.texture_coords = 'OBJECT'; dm.texture_coords_object = emp
    # lights: sodium street lamp + cold rim
    world_color((0.004, 0.006, 0.012), 1.0)
    spot('sodium', (-1.6, -0.8, 4.2), (0.1, 0.4, 0.9), 1600, (1.0, 0.6, 0.3), 55, 0.6, 0.15)
    spot('cool', (1.2, -1.5, 2.5), (0.1, 0.4, 1.0), 300, (0.6, 0.75, 1.0), 40, 0.7, 0.1)
    area('rim', (1.8, 3.0, 2.5), (0, 0.4, 1.0), 400, (0.35, 0.55, 1.0), 2.0)
    area('fill', (0.5, -3, 1.2), (0, 0.4, 0.9), 25, (0.4, 0.5, 0.8), 2.0)
    c = camera(32, (0.02, 200))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        loc = lv((-0.95, -1.25, 0.6), (0.7, -1.15, 0.85), t)
        look(c, loc, lv((0.1, 0.4, top + 0.05), (0.1, 0.4, top + 0.15), t))
        dof(c, (Vector(loc) - Vector((0.1, 0.4, top))).length, 2.8)
        emp.location = (0, 0, -f * 0.03)
        # pour stops at local ~105 (subsidy band): stream retracts downward
        k = ease((f - 103) / 10)
        st.hide_render = k >= 0.99
        st.scale = (1, 1, 1)
        if 0 < k < 0.99:
            st.hide_render = False
        jc.rotation_euler.y = math.radians(lerp(-118, -80, k))
        trk('jcan', f, jc.location + Vector((0, 0, 0.1))); trk('barrel', f, (0, 0.4, top * 0.55)); trk('stream', f, tuple(pts[15]))
    UPD = upd


# ======================================================================= S08 glass tanks data
def sh_s08():
    global UPD
    studio_world((0.01, 0.014, 0.024), 0.3)
    dark_floor((0.015, 0.018, 0.022), 0.12)
    steel = principled_mat('steel8', (0.6, 0.62, 0.65), 0.25, 1.0)
    gm = glass_mat('tankglass', (0.97, 0.99, 1.0), 0.01, 1.03)
    K = 0.27; RT, HT = 0.95, 4.8
    tanks = {}
    for nm, x, col, emc in (('kero', -1.35, (0.06, 0.36, 1.0), (0.15, 0.45, 1.0)), ('atf', 1.35, (1.0, 0.68, 0.15), (1.0, 0.62, 0.15))):
        g = lathe(f'g_{nm}', [(RT, 0.18), (RT, HT)], 96, gm, cap_bot=False); g.location.x = x
        g.modifiers.new('s', 'SOLIDIFY').thickness = 0.03
        lathe(f'base_{nm}', [(0.01, 0), (RT + 0.12, 0), (RT + 0.12, 0.2), (0.01, 0.2)], 96, steel, cap_bot=False).location.x = x
        lathe(f'cap_{nm}', [(0.01, HT), (RT + 0.1, HT), (RT + 0.1, HT + 0.16), (0.01, HT + 0.16)], 96, steel, cap_bot=False).location.x = x
        for a in range(4):
            aa = a * math.pi / 2 + math.pi / 4
            cyl(f'rod_{nm}{a}', 0.025, HT, (x + (RT + 0.08) * math.cos(aa), (RT + 0.08) * math.sin(aa), HT / 2), steel, 12)
        lm = principled_mat(f'liq_{nm}', col, 0.12, 0.0, emit=emc, es=1.6)
        lq = lathe(f'l_{nm}', [(0.01, 0.2), (RT - 0.04, 0.2), (RT - 0.04, 1.2), (0.01, 1.2)], 96, lm, cap_bot=False, cap_top=True)
        lq.location.x = x
        tanks[nm] = lq
    # level ticks (5 MT steps) on a back ruler
    tickm = glow_mat('NOEM_tick', (0.7, 0.75, 0.85), 1.2)
    for v in range(0, 18, 2):
        box(f'tick{v}', (5.2 if v % 4 == 0 else 4.9, 0.01, 0.012), (0, 1.6, 0.2 + v * K), tickm)
    area('top', (0, -1, 9), (0, 0, 2), 1500, (1, 1, 1), 6, 'RECTANGLE')
    area('rimL', (-6, 3, 4), (0, 0, 2), 900, (0.3, 0.55, 1.0), 3)
    area('rimR', (6, 3, 4), (0, 0, 2), 900, (1.0, 0.6, 0.25), 3)
    c = camera(30, (0.05, 200))
    def lvl(nm, f):
        if nm == 'kero': return lerp(7.6, 1.0, eio((f - 89) / 42))
        return lerp(10.8, 16.4, eio((f - 189) / 26))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        look(c, lv((-2.2, -9.6, 3.4), (1.8, -8.8, 3.0), t), lv((-0.3, 0, 2.35), (0.3, 0, 2.45), t))
        for nm, lq in tanks.items():
            L = lvl(nm, f) * K
            lq.scale.z = L / 1.0; lq.location.z = 0.2 - 0.2 * lq.scale.z
            x = lq.location.x
            trk(f'{nm}_top', f, (x, -RT, 0.2 + L)); trk(f'{nm}_base', f, (x, -RT - 0.2, 0.0))
    UPD = upd


# ======================================================================= S11 hydrotreating: H2 strips sulphur
def sh_s11():
    global UPD
    studio_world((0.03, 0.012, 0.006), 0.2)
    C, Hm, Sm, Bm = mol_mats()
    root = link(bpy.data.objects.new('mol', None))
    obs, P = alkane(7, root, C, Hm, Bm, 0.6, s_end=True, Sm=Sm)
    sgrp = [obs['S']] + obs['Hs']
    # a bond between last C and S is part of root; find it and keep (it fades with S group)
    # H2 molecules flying in
    h2 = []
    for k in range(2):
        e = link(bpy.data.objects.new(f'h2_{k}', None))
        a = sph(f'h2a{k}', 0.15, (-0.22, 0, 0), Hm, 3); b = sph(f'h2b{k}', 0.15, (0.22, 0, 0), Hm, 3)
        bb = bond((-0.22, 0, 0), (0.22, 0, 0), 0.05, Bm)
        for o in (a, b, bb): o.parent = e
        h2.append(e)
    # hot catalyst bed behind (out of focus)
    cat = principled_mat('cat', (0.08, 0.09, 0.12), 0.35, 0.3, emit=(1.0, 0.35, 0.08), es=0.25)
    rnd = random.Random(2)
    for k in range(140):
        sph(f'pel{k}', 0.25, (rnd.uniform(-10, 10), rnd.uniform(8, 16), rnd.uniform(-8, 4)), cat, 2)
    point('hot', (0, 4, -3), 3000, (1.0, 0.4, 0.1), 2)
    area('key', (-4, -6, 4), (0, 0, 0), 700, (1.0, 0.85, 0.7), 3)
    area('rim', (5, 2, 3), (0, 0, 0), 600, (0.4, 0.6, 1.0), 3)
    c = camera(45, (0.05, 200))
    S_end = root.matrix_world @ P[-1]
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        root.rotation_euler = (math.radians(12), 0, math.radians(lerp(-6, 6, t)))
        look(c, lv((0.8, -9.5, 1.0), (1.4, -8.6, 0.8), t), (1.0, 0, 0))
        dof(c, 9.0, 2.0)
        bpy.context.view_layer.update()
        sw = root.matrix_world @ P[-1]
        for k, e in enumerate(h2):
            kk = ease((f - 4 - 6 * k) / 20)
            start = Vector((6.5, -1.5 + 2.5 * k, 2.2 - 3.5 * k)); end = sw + Vector((0.55, 0.0, 0.55 - 1.1 * k))
            e.location = start.lerp(end, kk); e.rotation_euler = (f * 0.08 + k, f * 0.05, 0)
        # after f30 the S group + H2s detach and drift up-right as H2S
        dk = ease((f - 30) / 25)
        off = Vector((1.8, 0.3, 2.4)) * dk
        for o in sgrp:
            if 'base' not in o: o['base'] = list(o.location)
            o.location = Vector(o['base']) + root.matrix_world.inverted().to_3x3() @ off
        for k, e in enumerate(h2):
            if f > 30: e.location = e.location + off
        trk('S', f, sw + off); trk('h2', f, h2[0].location); trk('chain', f, root.matrix_world @ P[2])
    UPD = upd


# ======================================================================= S12 freeze test + batch certification
def sh_s12():
    global UPD
    world_hdr('studio_small_08', 0.08, 30, cam_col=(0.01, 0.014, 0.022))
    bench = box('bench', (6, 2.5, 0.06), (0, 0.6, -0.03), principled_mat('benchm', (0.3, 0.32, 0.34), 0.32, 1.0))
    box('backw', (8, 0.1, 4), (0, 1.9, 2.0), principled_mat('backm', (0.02, 0.025, 0.035), 0.6, 0.0))
    atf = liquid_mat('atfliq', (1.0, 0.8, 0.38), 1.2, 1.44, emit=0.12, ecol=(1.0, 0.7, 0.3))
    bots = []
    for k in range(6):
        x = -0.15 + k * 0.17
        b, _ = bottle(f'sb{k}', (x, 0.35 + 0.02 * (k % 2), 0), 0.82, atf, 0.2, 0.034)
        bots.append(b)
    # cold block around hero bottle 0 + frost shell
    alu = principled_mat('alu', (0.35, 0.38, 0.42), 0.45, 1.0)
    blk = box('cold', (0.16, 0.16, 0.07), (-0.15, 0.35, 0.035), alu, 0.005)
    bots[0].location.z = 0.07
    fm, nt = mat_new('frost')
    tc = nt.new('ShaderNodeTexCoord'); nz = nt.new('ShaderNodeTexNoise', i_Scale=90.0, i_Detail=8.0); nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=260.0); nt.l.new(tc.outputs['Object'], vo.inputs['Vector'])
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sep.inputs[0])
    fr_ = nt.new('ShaderNodeValue', name='frostk'); fr_.outputs[0].default_value = 0.0
    zz = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=-2.5); nt.l.new(sep.outputs[2], zz.inputs[0])
    a1 = nt.new('ShaderNodeMath', operation='ADD'); nt.l.new(nz.outputs[0], a1.inputs[0]); nt.ln(zz, a1, 0, 1)
    a2 = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(a1, a2); nt.ln(fr_, a2, 0, 1)
    mr = nt.new('ShaderNodeMapRange', i_1=0.55, i_2=0.7, interpolation_type='SMOOTHSTEP'); nt.ln(a2, mr)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.6); p.inputs['Base Color'].default_value = (0.92, 0.95, 1.0, 1)
    p.inputs['Subsurface Weight'].default_value = 0.3
    bp = nt.new('ShaderNodeBump', i_Strength=0.6); nt.l.new(vo.outputs['Distance'], bp.inputs['Height']); nt.ln(bp, p, 0, 'Normal')
    tr = nt.new('ShaderNodeBsdfTransparent'); mx = nt.new('ShaderNodeMixShader'); nt.ln(mr, mx); nt.ln(tr, mx, 0, 1); nt.ln(p, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o); fm.blend_method = 'HASHED'
    prof = [(0.0365, 0.0), (0.0375, 0.006), (0.0375, 0.116), (0.0335, 0.136), (0.017, 0.16)]
    fs = lathe('frostshell', prof, 64, fm, cap_bot=False); fs.location = bots[0].location.copy()
    # cold vapour wisps (thin emissive-free volumes skipped) -> 2D
    spot('lab', (-0.6, -0.8, 1.2), (0.1, 0.35, 0.08), 22, (0.85, 0.92, 1.0), 35, 0.7, 0.2)
    area('soft', (0.8, -0.6, 0.9), (0.2, 0.35, 0.1), 5, (1.0, 0.95, 0.9), 0.8)
    area('rimb', (0, 1.0, 0.5), (0.2, 0.35, 0.1), 14, (0.4, 0.6, 1.0), 0.6)
    c = camera(50, (0.01, 50))
    def upd(f):
        k = eio((f - 70) / 50)
        loc = Vector((-0.12, -0.36, 0.13)).lerp(Vector((0.18, -0.62, 0.24)), k)
        tgt = Vector((-0.15, 0.35, 0.085)).lerp(Vector((0.3, 0.38, 0.09)), k)
        loc += Vector((0.01 * math.sin(f * 0.03), 0, 0))
        look(c, loc, tgt)
        dof(c, (tgt - loc).length, lerp(2.4, 4.5, k))
        setv('frostk', lerp(-0.6, 0.75, ease((f - 2) / 90)))
        trk('hero', f, bots[0].location + Vector((0, 0, 0.21))); trk('row', f, bots[3].location + Vector((0, 0, 0.21)))
        trk('liq', f, bots[0].location + Vector((0, -0.035, 0.08)))
    UPD = upd


# ======================================================================= S13 export globe + Hormuz
DEST = [('AFRICA', (-1.3, 36.8)), ('EUROPE', (51.9, 4.5)), ('GULF', (25.2, 55.3)), ('SE ASIA', (1.3, 103.8)), ('AUSTRALIA', (-33.9, 151.2)), ('W AFRICA', (6.5, 3.4))]
JAM = (22.47, 70.06)
HORMUZ = (26.57, 56.25)


def arc_pts(a, b, n=90, hmax=0.12):
    A_ = dirll(*a); B_ = dirll(*b); out = []
    for i in range(n):
        u = i / (n - 1); d = slerp(A_, B_, u)
        out.append(tuple(d * (1.003 + hmax * math.sin(math.pi * u))))
    return out


def sh_s13():
    global UPD
    R = build_globe((15, 60), 0.25, india=True); cam_bg()
    india_outline(1.0035, 0.0012, (1.0, 0.7, 0.25), 4.0)
    arcs = []
    for k, (nm, ll) in enumerate(DEST):
        d = math.degrees(dirll(*JAM).angle(dirll(*ll)))
        pts = arc_pts(JAM, ll, 120, 0.04 + d / 900)
        fm = flow_mat(f'NOEM_arc{k}', (1.0, 0.72, 0.25), 14.0, f'aph{k}', f'aa{k}')
        o = curve_obj(f'arc{k}', pts, 0.0035, fm, sides=8)
        arcs.append((o, pts, k))
        sph(f'dst{k}', 0.008, dirll(*ll, 1.004), glow_mat(f'NOEM_dst{k}', (1.0, 0.75, 0.3), 12.0, f'da{k}'))
    sph('jam', 0.012, dirll(*JAM, 1.004), glow_mat('NOEM_jam', (1.0, 0.85, 0.4), 30.0))
    # hormuz red block
    hm = glow_mat('NOEM_hz', (1.0, 0.08, 0.04), 20.0, 'hzA')
    hc = dirll(*HORMUZ, 1.004); e1 = dirll(HORMUZ[0] + 1.2, HORMUZ[1] - 1.2, 1.004); e2 = dirll(HORMUZ[0] - 1.2, HORMUZ[1] + 1.2, 1.004)
    e3 = dirll(HORMUZ[0] + 1.2, HORMUZ[1] + 1.2, 1.004); e4 = dirll(HORMUZ[0] - 1.2, HORMUZ[1] - 1.2, 1.004)
    curve_obj('hx1', [tuple(e1), tuple(e2)], 0.0035, hm); curve_obj('hx2', [tuple(e3), tuple(e4)], 0.0035, hm)
    ring = [tuple(dirll(HORMUZ[0] + 2.2 * math.sin(a), HORMUZ[1] + 2.2 * math.cos(a) / math.cos(math.radians(HORMUZ[0])), 1.004)) for a in np.linspace(0, math.tau, 80)]
    curve_obj('hring', ring, 0.0025, hm, cyclic=True)
    c = camera(35, (0.01, 100))
    def upd(f):
        k = eio((f - 128) / 30)
        lat = lerp(lerp(14, 8, eio(f / 120)), 24, k); lon = lerp(lerp(62, 70, eio(f / 120)), 57, k)
        dist = lerp(lerp(3.3, 3.0, eio(f / 120)), 1.75, k)
        orbit(c, lat, lon, dist, tgt_ll=(lerp(12, 25.5, k), lerp(65, 56.5, k)), tgt_r=lerp(0.0, 1.0, k))
        sun_to(R, (lat + 10, lon - 25))
        for o, pts, i in arcs:
            a0 = 8 + 7 * i
            setv(f'aph{i}', f * 0.025); setv(f'aa{i}', ease((f - a0) / 14) * (1 - 0.8 * k))
            setv(f'da{i}', ease((f - a0 - 14) / 8) * (1 - 0.8 * k))
        setv('hzA', ease((f - 150) / 8) * (0.75 + 0.25 * math.sin(f * 0.5)))
        trk('jam', f, dirll(*JAM, 1.0)); trk('hormuz', f, dirll(*HORMUZ, 1.0))
        for i, (nm, ll) in enumerate(DEST): trk(f'd{i}', f, dirll(*ll, 1.0))
    UPD = upd


# ======================================================================= S14 kerosene back at petrol pumps
def sh_s14():
    global UPD
    gs = import_gltf(f'{A}/sf/gas/scene.gltf', (-5.75, 3.85, 0), (0, 0, 0), 1.0, 'gas')
    bpy.context.view_layer.update()
    for o in kids(gs):
        nm = (o.name + ' ' + ' '.join(ms.material.name for ms in o.material_slots if ms.material)).lower()
        if any(k in nm for k in ('tree', 'background', 'bush')) or o.name.startswith('6twelve_Sign_6twelve'): o.hide_render = True
    for o in kids(gs):
        if any(ms.material and 'sign' in ms.material.name.lower() for ms in o.material_slots):
            sub = link(bpy.data.objects.new('tmp_root', None)); op = o.parent; o.parent = sub
            recolor(sub, None, hue=0.68); o.parent = op
    world_hdr('satara_night_no_lamps', 0.3, 160)
    lp = principled_mat('NOEM_canlight', (1, 1, 1), 0.3, 0.0, emit=(0.95, 0.97, 1.0), es=25.0)
    for x in (-7, -2.3, 2.3, 7):
        for y in (-5, 0, 5):
            pl_ = plane('cpan', 1.2, 0.5, (x, y, 6.45), (180, 0, 0), lp); pl_.visible_shadow = False
            area(f'can{x}{y}', (x, y, 6.3), (x, y, 0), 700, (0.95, 0.97, 1.0), 1.2, 'RECTANGLE')
    # store glow
    area('store', (0, 14, 3), (0, 6, 1), 2500, (1.0, 0.92, 0.75), 6)
    drums = []
    for k in range(3):
        d = import_gltf(f'{A}/ph/Barrel_01/Barrel_01.gltf', (2.8 + 0.75 * k, -9.4 + 0.2 * k, 0), (0, 0, 30 * k), 1.0, f'drum{k}')
        recolor(d, (0.08, 0.25, 0.75), rough=0.4); drums.append(d)
    sb = box('sign', (2.2, 0.08, 1.0), (3.2, -11.0, 1.9), principled_mat('NOEM_sign', (0.03, 0.2, 0.8), 0.4, 0.0, emit=(0.1, 0.42, 1.0), es=1.0))
    cyl('signpost', 0.05, 1.4, (3.2, -11.0, 0.7), principled_mat('post', (0.3, 0.3, 0.3), 0.4, 0.9), 12)
    c = camera(28, (0.05, 2000))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        loc = lv((11, -26, 1.8), (8.0, -18.5, 1.7), t)
        look(c, loc, lv((1.5, -3, 3.2), (2.6, -6, 2.4), t))
        trk('sign', f, (3.2, -11.0, 2.5)); trk('drums', f, (3.6, -9.3, 1.0)); trk('pump', f, (0, -3, 7.5))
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
