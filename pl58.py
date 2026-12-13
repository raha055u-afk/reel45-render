import bpy, sys, os, math, json, random
import numpy as np
from mathutils import Vector, Euler, Matrix, Quaternion

argv = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = argv[0], argv[1], float(argv[2]), int(argv[3])
FRAME = int(argv[4]) if len(argv) > 4 else None
A = os.environ.get('ASSETS', '/home/user/reel56/assets')
OUT = os.environ.get('OUT', '/home/user/reel56/st')
LOW = bool(os.environ.get('LOWMEM'))
SHOTS = {'S01': (0, 125), 'S02': (125, 215), 'S03': (215, 375), 'S04': (375, 468), 'S05': (468, 585),
         'S06': (585, 715), 'S07': (715, 915), 'S08': (915, 1095), 'S09': (1095, 1273), 'S10': (1273, 1473),
         'S11': (1473, 1538), 'S12': (1538, 1620), 'S13': (1620, 1750)}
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
    em = nt.new('ShaderNodeEmission', i_Color=(*col, 1), i_Strength=strength * HSTR[0])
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


import bmesh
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
    uvl = bm.loops.layers.uv.new('UVMap')
    bmesh.ops.create_grid(bm, x_segments=max(1, sub), y_segments=max(1, sub), size=0.5, calc_uvs=True)
    bm.to_mesh(me); bm.free()
    me.transform(Matrix.Diagonal((sx, sy, 1, 1)))
    o = link(bpy.data.objects.new(name, me)); o.location = loc
    return o


def set_mat(o, m):
    o.data.materials.clear(); o.data.materials.append(m)


def subsurf(o, lv=2, render=None):
    md = o.modifiers.new('ss', 'SUBSURF'); md.levels = lv; md.render_levels = render if render is not None else lv
    return md

# ---------------- reel56 world: Kedarnath valley, town, temple, flood, lake, boulder ----------------
import bmesh
from bpy_extras.object_utils import world_to_camera_view

UPD = None
TRACK = {}
MATS = {}
HK = [0.0005]
HSTR = [1.0]
HAZE = [(0.62, 0.64, 0.66)]


_PF = [None]


def proj(p, f=None):
    if f is None or _PF[0] != f:
        bpy.context.view_layer.update(); _PF[0] = f
    co = world_to_camera_view(S, S.camera, Vector(p))
    return [round(co.x * 1080, 1), round((1 - co.y) * 1920, 1), round(co.z, 3)]


def trk(key, f, p):
    TRACK.setdefault(key, {})[f] = proj(p, f)


def mesh_np(name, V, F, mat=None, attrs=None, uvs=None, link_=True):
    me = bpy.data.meshes.new(name)
    V = np.asarray(V, np.float32).reshape(-1, 3); F = np.asarray(F, np.int32)
    nv, nf = len(V), len(F); k = F.shape[1]
    me.vertices.add(nv); me.vertices.foreach_set('co', V.ravel())
    me.loops.add(nf * k); me.loops.foreach_set('vertex_index', F.ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set('loop_start', np.arange(0, nf * k, k, dtype=np.int32))
    me.polygons.foreach_set('loop_total', np.full(nf, k, np.int32))
    me.update(calc_edges=True); me.validate()
    for an, arr in (attrs or {}).items():
        at = me.attributes.new(an, 'FLOAT', 'POINT'); at.data.foreach_set('value', np.asarray(arr, np.float32).ravel())
    for un, arr in (uvs or {}).items():   # per-vertex uv (N,2) -> loops
        ul = me.uv_layers.new(name=un)
        arr = np.asarray(arr, np.float32).reshape(-1, 2)
        ul.data.foreach_set('uv', arr[F.ravel()].ravel())
    o = bpy.data.objects.new(name, me)
    if link_: link(o)
    if mat: o.data.materials.append(mat)
    return o


def smooth(o):
    o.data.polygons.foreach_set('use_smooth', np.ones(len(o.data.polygons), bool))


# ---------- terrain ----------
TER = {}
CORE = dict(x0=-1600.0, y0=-1800.0, st=6.0)
TOWN = dict(x0=-330.0, y0=-600.0, st=1.5)


def ter_grid(name):
    if name not in TER: TER[name] = np.load(f'{A}/terrain/{name}.npy')
    return TER[name]


def _bil(H, g, x, y):
    fx = (x - g['x0']) / g['st']; fy = (y - g['y0']) / g['st']
    ny, nx = H.shape
    ix = int(max(0, min(nx - 2, math.floor(fx)))); iy = int(max(0, min(ny - 2, math.floor(fy))))
    tx = min(1, max(0, fx - ix)); ty = min(1, max(0, fy - iy))
    return float((H[iy, ix] * (1 - tx) + H[iy, ix + 1] * tx) * (1 - ty) + (H[iy + 1, ix] * (1 - tx) + H[iy + 1, ix + 1] * tx) * ty)


def hgt(x, y):
    if -328 < x < 328 and -598 < y < 378: return _bil(ter_grid('town'), TOWN, x, y)
    return _bil(ter_grid('core'), CORE, x, y)


def grid_rect(name, H, g, mat, hole=None, attrs=None, step=1, skirt=0):
    H = H[::step, ::step]; st = g['st'] * step
    ny, nx = H.shape
    xs = g['x0'] + np.arange(nx, dtype=np.float32) * st; ys = g['y0'] + np.arange(ny, dtype=np.float32) * st
    X, Y = np.meshgrid(xs, ys)
    V = np.stack([X, Y, H], -1).reshape(-1, 3)
    i = np.arange(nx - 1); j = np.arange(ny - 1); I, J = np.meshgrid(i, j)
    a = (J * nx + I).ravel(); F = np.stack([a, a + 1, a + nx + 1, a + nx], -1)
    if hole is not None:
        cx = (X[:-1, :-1] + X[1:, 1:]).ravel() / 2; cy = (Y[:-1, :-1] + Y[1:, 1:]).ravel() / 2
        x0, x1, y0, y1 = hole
        F = F[~((cx > x0) & (cx < x1) & (cy > y0) & (cy < y1))]
    at = {k: (v[::step, ::step] if v.ndim == 2 else v) for k, v in (attrs or {}).items()}
    if skirt:
        ring = list(range(nx)) + [j * nx + nx - 1 for j in range(1, ny)] + [(ny - 1) * nx + i for i in range(nx - 2, -1, -1)] + [j * nx for j in range(ny - 2, 0, -1)]
        ring = np.array(ring + [ring[0]]); nv = len(V)
        SV = V[ring[:-1]].copy(); SV[:, 2] -= skirt
        V = np.concatenate([V, SV]); m = len(ring) - 1
        k = np.arange(m); a0 = ring[:-1]; a1 = ring[1:]; b0 = nv + k; b1 = nv + (k + 1) % m
        F = np.concatenate([F, np.stack([a1, a0, b0, b1], -1)])
        at = {kk: np.concatenate([vv.ravel(), vv.ravel()[ring[:-1]]]) for kk, vv in at.items()}
    o = mesh_np(name, V, F, mat, at); smooth(o)
    return o


def noise_node(nt, vec, scale, detail=6, rough=0.55, dim='3D'):
    n = nt.new('ShaderNodeTexNoise', i_Scale=scale, i_Detail=detail, i_Roughness=rough)
    n.noise_dimensions = dim
    nt.l.new(vec, n.inputs['Vector']); return n


def ramp(nt, src, stops):
    r = nt.new('ShaderNodeValToRGB'); nt.l.new(src, r.inputs[0])
    cr = r.color_ramp
    while len(cr.elements) < len(stops): cr.elements.new(0.5)
    for e, (p, c) in zip(cr.elements, stops): e.position = p; e.color = (*c, 1)
    return r


def mixc(nt, fac, a, b, blend='MIX'):
    m = nt.new('ShaderNodeMix', data_type='RGBA', blend_type=blend)
    if isinstance(fac, (int, float)): m.inputs[0].default_value = fac
    else: nt.l.new(fac, m.inputs[0])
    for idx, s in ((6, a), (7, b)):
        if isinstance(s, tuple): m.inputs[idx].default_value = (*s, 1)
        else: nt.l.new(s, m.inputs[idx])
    return m.outputs[2]


def mrange(nt, src, a, b, c=0.0, d=1.0):
    m = nt.new('ShaderNodeMapRange', i_1=a, i_2=b, i_3=c, i_4=d); nt.l.new(src, m.inputs[0]); return m.outputs[0]


def mth(nt, op, a, b=None):
    m = nt.new('ShaderNodeMath', operation=op)
    for i, s in enumerate((a, b)):
        if s is None: continue
        if isinstance(s, (int, float)): m.inputs[i].default_value = s
        else: nt.l.new(s, m.inputs[i])
    return m.outputs[0]


def valnode(nt, name, v):
    n = nt.new('ShaderNodeValue'); n.name = name; n.label = name; n.outputs[0].default_value = v; return n.outputs[0]


def terrain_mat(name='terrain'):
    """alpine: meadow on gentle low slopes, grey rock on steep, scree, snow high; glacier attr -> ice"""
    m, nt = mat_new(name)
    geo = nt.new('ShaderNodeNewGeometry')
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Normal'], sep.inputs[0])
    psep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Position'], psep.inputs[0])
    pos = geo.outputs['Position']
    n_big = noise_node(nt, pos, 0.003, 4); n_mid = noise_node(nt, pos, 0.02, 6); n_fine = noise_node(nt, pos, 0.25, 8, 0.6)
    n_xf = noise_node(nt, pos, 2.2, 4, 0.6)
    slope = mrange(nt, sep.outputs['Z'], 0.5, 0.8)       # 0 steep 1 flat
    sl = mrange(nt, mth(nt, 'ADD', slope, mth(nt, 'MULTIPLY', mth(nt, 'SUBTRACT', n_mid.outputs['Fac'], 0.5), 0.8)), 0.25, 0.75)
    # rock
    rock = ramp(nt, n_fine.outputs['Fac'], [(0.3, (0.1, 0.1, 0.105)), (0.7, (0.3, 0.29, 0.28))])
    rock2 = mixc(nt, mrange(nt, n_big.outputs['Fac'], 0.4, 0.6), rock.outputs[0], (0.2, 0.17, 0.14), 'MULTIPLY')
    rockc = mixc(nt, 0.35, rock.outputs[0], rock2)
    wv_ = nt.new('ShaderNodeTexWave', i_Scale=0.006, i_Distortion=14.0, i_Detail=6.0); wv_.wave_type = 'BANDS'; wv_.bands_direction = 'Z'
    nt.l.new(pos, wv_.inputs['Vector'])
    strata = ramp(nt, wv_.outputs['Fac'], [(0.2, (0.86, 0.86, 0.86)), (0.8, (1.08, 1.06, 1.04))])
    rockc = mixc(nt, 1.0, rockc, strata.outputs[0], 'MULTIPLY')
    # meadow (june, wet): green with brown patches
    mead = ramp(nt, n_mid.outputs['Fac'], [(0.35, (0.1, 0.15, 0.04)), (0.55, (0.15, 0.2, 0.06)), (0.7, (0.22, 0.2, 0.11))])
    meadc = mixc(nt, mrange(nt, n_xf.outputs['Fac'], 0.3, 0.7, 0.75, 1.15), mead.outputs[0], (1, 1, 1), 'MULTIPLY')
    col = mixc(nt, sl, rockc, meadc)
    # scree / moraine grey on the valley floor upstream (low slopes, z>60)
    scr = mth(nt, 'MULTIPLY', mth(nt, 'MULTIPLY', mrange(nt, psep.outputs['Z'], 15, 60), mrange(nt, psep.outputs['Z'], 700, 520)), mrange(nt, mth(nt, 'ADD', n_big.outputs['Fac'], mth(nt, 'MULTIPLY', slope, 0.4)), 0.5, 0.75))
    scrc = ramp(nt, n_xf.outputs['Fac'], [(0.3, (0.19, 0.185, 0.18)), (0.7, (0.4, 0.39, 0.37))])
    col = mixc(nt, mth(nt, 'MULTIPLY', scr, 0.6), col, scrc.outputs[0])
    # snow: height + flatness + noise, controllable
    sv = valnode(nt, 'snowz', 950.0)
    sh = mth(nt, 'SUBTRACT', psep.outputs['Z'], sv)
    shn = mth(nt, 'ADD', sh, mth(nt, 'MULTIPLY', mth(nt, 'SUBTRACT', n_mid.outputs['Fac'], 0.5), 700.0))
    snow = mth(nt, 'MULTIPLY', mrange(nt, shn, 0, 160), mrange(nt, sep.outputs['Z'], 0.35, 0.6))
    snowc = ramp(nt, n_fine.outputs['Fac'], [(0.4, (0.86, 0.89, 0.93)), (0.6, (0.97, 0.98, 1.0))])
    col = mixc(nt, snow, col, snowc.outputs[0])
    # glacier
    ga = nt.new('ShaderNodeAttribute'); ga.attribute_name = 'glac'
    gl = ramp(nt, n_mid.outputs['Fac'], [(0.35, (0.34, 0.35, 0.37)), (0.6, (0.6, 0.63, 0.68))])
    col = mixc(nt, ga.outputs['Fac'], col, gl.outputs[0])
    # wetness darkening (rain)
    wv = valnode(nt, 'wet', 0.0)
    col = mixc(nt, wv, col, mixc(nt, 1.0, col, (0.6, 0.6, 0.6), 'MULTIPLY'))
    bsdf = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.9)
    nt.l.new(col, bsdf.inputs['Base Color'])
    rgh = mrange(nt, wv, 0, 1, 0.92, 0.55); nt.l.new(rgh, bsdf.inputs['Roughness'])
    bh = mth(nt, 'ADD', n_fine.outputs['Fac'], mth(nt, 'MULTIPLY', n_xf.outputs['Fac'], 0.3))
    bump = nt.new('ShaderNodeBump', i_Strength=0.5, i_Distance=0.6); nt.l.new(bh, bump.inputs['Height'])
    # rugged mid-scale relief only on steep rock
    n_rg = noise_node(nt, pos, 0.045, 10, 0.62)
    rg = mth(nt, 'MULTIPLY', n_rg.outputs['Fac'], mth(nt, 'SUBTRACT', 1.0, sl))
    bump2 = nt.new('ShaderNodeBump', i_Strength=0.8, i_Distance=6.0); nt.l.new(rg, bump2.inputs['Height']); nt.l.new(bump.outputs[0], bump2.inputs['Normal'])
    nt.l.new(bump2.outputs[0], bsdf.inputs['Normal'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(bsdf, o)
    add_haze(m, HAZE[0], HK[0], 1.0)
    return m


def town_ground_mat(name='townground'):
    """gravel fan: grey-brown gravel, darker wet mud, paths"""
    m, nt = mat_new(name)
    geo = nt.new('ShaderNodeNewGeometry'); pos = geo.outputs['Position']
    n1 = noise_node(nt, pos, 0.04, 5); n2 = noise_node(nt, pos, 0.6, 6, 0.6); n3 = noise_node(nt, pos, 6.0, 3, 0.5)
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=9.0, i_Randomness=1.0); nt.l.new(pos, vo.inputs['Vector'])
    base = ramp(nt, n2.outputs['Fac'], [(0.3, (0.19, 0.175, 0.15)), (0.7, (0.4, 0.37, 0.33))])
    peb = mrange(nt, vo.outputs['Distance'], 0.0, 0.5, 1.25, 0.8)
    col = mixc(nt, 1.0, base.outputs[0], (1, 1, 1), 'MULTIPLY')
    cc = nt.new('ShaderNodeCombineColor'); [nt.l.new(peb, cc.inputs[k]) for k in range(3)]
    col = mixc(nt, 1.0, col, cc.outputs[0], 'MULTIPLY')
    grass = ramp(nt, n1.outputs['Fac'], [(0.44, (0.0, 0.0, 0.0)), (0.58, (1, 1, 1))])
    col = mixc(nt, mth(nt, 'MULTIPLY', grass.outputs[0], 0.7), col, (0.13, 0.21, 0.05))
    debris = valnode(nt, 'mud', 0.0)
    mud = ramp(nt, n3.outputs['Fac'], [(0.3, (0.27, 0.23, 0.18)), (0.7, (0.45, 0.39, 0.31))])
    col = mixc(nt, debris, col, mud.outputs[0])
    wv = valnode(nt, 'wet', 0.0)
    col = mixc(nt, wv, col, mixc(nt, 1.0, col, (0.6, 0.6, 0.6), 'MULTIPLY'))
    bsdf = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.9); nt.l.new(col, bsdf.inputs['Base Color'])
    nt.l.new(mrange(nt, wv, 0, 1, 0.9, 0.45), bsdf.inputs['Roughness'])
    bump = nt.new('ShaderNodeBump', i_Strength=0.35, i_Distance=0.05); nt.l.new(mth(nt, 'ADD', vo.outputs['Distance'], n3.outputs['Fac']), bump.inputs['Height'])
    nt.l.new(bump.outputs[0], bsdf.inputs['Normal'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(bsdf, o)
    add_haze(m, HAZE[0], HK[0], 1.0)
    return m


def build_terrain(outer=True, town=True):
    import importlib
    tm = terrain_mat(); MATS['terrain'] = tm
    H = ter_grid('core'); G = ter_grid('core_glac')
    step = 2 if LOW else 1
    hole = (-316.0, 316.0, -586.0, 366.0) if town else None
    ter = grid_rect('terrain', H, CORE, tm, hole=hole, attrs={'glac': G}, step=step, skirt=200)
    if town:
        gm = town_ground_mat(); MATS['townground'] = gm
        Ht = ter_grid('town')
        # blend: town ground material on the fan floor, terrain material on the walls -> use two objects? keep one with mix by slope
        t = grid_rect('town', Ht, TOWN, gm, step=2 if LOW else 1, skirt=25)
        t.data.materials.append(tm)
        # assign terrain material on steep / high faces
        n = len(t.data.polygons)
        nz = np.zeros(n * 3, np.float32); t.data.polygons.foreach_get('normal', nz); nz = nz.reshape(-1, 3)[:, 2]
        ce = np.zeros(n * 3, np.float32); t.data.polygons.foreach_get('center', ce); ce = ce.reshape(-1, 3)
        idx = ((nz < 0.93) | (ce[:, 2] > 14 + 0.035 * ce[:, 1] + 6)).astype(np.int32)
        t.data.polygons.foreach_set('material_index', idx)
    if outer:
        Ho = ter_grid('outer') - 0.8
        go = dict(x0=-24000.0, y0=-20000.0, st=80.0)
        grid_rect('terrain_outer', Ho, go, tm, hole=(-1580, 1580, -1780, 4180))
    return ter


# ---------- sky / light ----------
def sky_overcast(strength=1.0, top=(0.42, 0.46, 0.52), hor=(0.7, 0.72, 0.75), sun_str=0.8, sun_dir=(0.3, -0.5, 0.8)):
    w = bpy.data.worlds.new('W'); S.world = w; w.use_nodes = True
    nt = NT(w)
    for nd in list(nt.n): nt.n.remove(nd)
    tc = nt.new('ShaderNodeTexCoord'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Generated'], sep.inputs[0])
    nrm = nt.new('ShaderNodeVectorMath', operation='NORMALIZE'); nt.l.new(tc.outputs['Generated'], nrm.inputs[0])
    sp2 = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(nrm.outputs[0], sp2.inputs[0])
    f = mrange(nt, sp2.outputs['Z'], -0.05, 0.6)
    col = mixc(nt, f, hor, top)
    bg = nt.new('ShaderNodeBackground', i_Strength=strength); nt.l.new(col, bg.inputs[0])
    out = nt.new('ShaderNodeOutputWorld'); nt.ln(bg, out)
    l = bpy.data.lights.new('Sun', 'SUN'); l.energy = sun_str; l.color = (0.95, 0.97, 1.0); l.angle = math.radians(25)
    so = link(bpy.data.objects.new('Sun', l)); so.rotation_euler = (-Vector(sun_dir)).to_track_quat('-Z', 'Y').to_euler()
    return w, so


def sky_sun(elev=28.0, rot=150.0, strength=0.35, sun_str=4.5, sun_col=(1.0, 0.92, 0.8), dust=1.2, air=1.0):
    w = bpy.data.worlds.new('W'); S.world = w; w.use_nodes = True
    nt = NT(w)
    for nd in list(nt.n): nt.n.remove(nd)
    sk = nt.new('ShaderNodeTexSky'); sk.sky_type = 'NISHITA'
    sk.sun_elevation = math.radians(elev); sk.sun_rotation = math.radians(rot); sk.sun_disc = True
    sk.sun_size = math.radians(1.0); sk.sun_intensity = 0.3
    sk.altitude = 3600; sk.air_density = air; sk.dust_density = dust; sk.ozone_density = 1.0
    bg = nt.new('ShaderNodeBackground', i_Strength=strength); nt.ln(sk, bg)
    out = nt.new('ShaderNodeOutputWorld'); nt.ln(bg, out)
    l = bpy.data.lights.new('Sun', 'SUN'); l.energy = sun_str; l.color = sun_col; l.angle = math.radians(1.2)
    so = link(bpy.data.objects.new('Sun', l))
    az = math.radians(rot)
    d = Vector((math.sin(az) * math.cos(math.radians(elev)), math.cos(az) * math.cos(math.radians(elev)), math.sin(math.radians(elev))))
    so.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
    return w, so


# ---------- clouds / mist cards ----------
def cloud_mat(name='cloud', dens=1.0, col=(0.85, 0.86, 0.88), em=0.35, seed=0.0, emcol=None, stretch=1.0):
    m, nt = mat_new(name)
    m.blend_method = 'BLEND'
    tc = nt.new('ShaderNodeTexCoord')
    mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1, stretch, 1); nt.l.new(tc.outputs['UV'], mp.inputs[0])
    n1 = nt.new('ShaderNodeTexNoise', i_Scale=2.2, i_Detail=8, i_Roughness=0.6); n1.noise_dimensions = '4D'
    n1.inputs['W'].default_value = seed; n1.name = 'cn'
    nt.ln(mp, n1)
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sep.inputs[0])
    dx = mth(nt, 'SUBTRACT', sep.outputs[0], 0.5); dy = mth(nt, 'SUBTRACT', sep.outputs[1], 0.5)
    cx = nt.new('ShaderNodeCombineXYZ'); nt.l.new(dx, cx.inputs[0]); nt.l.new(dy, cx.inputs[1])
    ln = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.ln(cx, ln)
    fo = mrange(nt, ln.outputs['Value'], 0.5, 0.12)
    nm = mrange(nt, n1.outputs['Fac'], 0.42, 0.75)
    a = mth(nt, 'MULTIPLY', nm, fo)
    a2n = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=dens); a2n.name = 'dens'; nt.l.new(a, a2n.inputs[0])
    tr = nt.new('ShaderNodeBsdfTransparent')
    df = nt.new('ShaderNodeBsdfDiffuse'); df.inputs[0].default_value = (*col, 1)
    tl = nt.new('ShaderNodeBsdfTranslucent'); tl.inputs[0].default_value = (*col, 1)
    em_ = nt.new('ShaderNodeEmission', i_Strength=em); em_.inputs[0].default_value = (*(emcol or col), 1)
    ad = nt.new('ShaderNodeAddShader'); nt.ln(df, ad, 0, 0); nt.ln(tl, ad, 0, 1)
    ad2 = nt.new('ShaderNodeAddShader'); nt.ln(ad, ad2, 0, 0); nt.ln(em_, ad2, 0, 1)
    mx = nt.new('ShaderNodeMixShader'); nt.ln(a2n, mx, 0, 0); nt.ln(tr, mx, 0, 1); nt.ln(ad2, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    return m


CLOUDS = []


def cloud_card(loc, sx, sy, rot=(0, 0, 0), mat=None, drift=(0, 0, 0)):
    o = plane('cloud', sx, sy, loc); o.rotation_euler = rot
    set_mat(o, mat)
    o.visible_shadow = False
    o['base'] = list(loc); o['drift'] = list(drift)
    CLOUDS.append(o)
    return o


def clouds_update(f, speed=1.0):
    for o in CLOUDS:
        b = o['base']; d = o['drift']
        o.location = (b[0] + d[0] * f * speed, b[1] + d[1] * f * speed, b[2] + d[2] * f * speed)
        for ms in o.data.materials:
            n = ms.node_tree.nodes.get('cn')
            if n: n.inputs['W'].default_value = (hash(o.name) % 100) * 0.37 + f * 0.004


def low_clouds(n=30, xr=(-900, 900), yr=(-1500, 3000), zr=(500, 900), size=(700, 400), dens=0.8, seed=3, em=0.5, col=(0.82, 0.84, 0.87), vertical=False):
    r = random.Random(seed)
    mats = [cloud_mat(f'lc{seed}_{i}', dens, col, em, seed=i * 3.1 + seed) for i in range(4)]
    for i in range(n):
        x = r.uniform(*xr); y = r.uniform(*yr); z = r.uniform(*zr); s = r.uniform(0.7, 1.3)
        rot = (math.pi / 2 if vertical else r.uniform(-0.06, 0.06), 0, r.uniform(-0.4, 0.4) if vertical else r.uniform(0, 3.14))
        cloud_card((x, y, z), size[0] * s, size[1] * s, rot, mats[i % 4], drift=(r.uniform(-0.3, 0.3), r.uniform(-0.6, 0.2), 0))


# ---------- temple ----------
def stone_mat(name='stone', col=(0.52, 0.5, 0.46), block=(1.1, 0.48), dark=0.55):
    """granite ashlar: object-space brick pattern"""
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    pos = tc.outputs['Object']
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(pos, sep.inputs[0])
    geo = nt.new('ShaderNodeNewGeometry'); ns = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Normal'], ns.inputs[0])
    # horizontal coordinate along wall: use x if wall faces y, else y
    ax = mth(nt, 'ABSOLUTE', ns.outputs['X']); ay = mth(nt, 'ABSOLUTE', ns.outputs['Y'])
    selx = mth(nt, 'GREATER_THAN', ay, ax)
    u = mixc(nt, selx, (0, 0, 0), (0, 0, 0))  # placeholder not used
    hu = nt.new('ShaderNodeMix', data_type='FLOAT'); nt.l.new(selx, hu.inputs[0]); nt.l.new(sep.outputs['Y'], hu.inputs[2]); nt.l.new(sep.outputs['X'], hu.inputs[3])
    cmb = nt.new('ShaderNodeCombineXYZ'); nt.l.new(hu.outputs[0], cmb.inputs[0]); nt.l.new(sep.outputs['Z'], cmb.inputs[1])
    br = nt.new('ShaderNodeTexBrick', i_Scale=1.0, i_Mortar__Size=0.025, i_Bias=0.0, i_Brick__Width=block[0], i_Row__Height=block[1])
    br.offset = 0.5; br.squash = 1.0
    br.inputs['Color1'].default_value = (1, 1, 1, 1); br.inputs['Color2'].default_value = (0.75, 0.75, 0.75, 1)
    br.inputs['Mortar'].default_value = (dark * 0.5, dark * 0.5, dark * 0.5, 1)
    nt.l.new(cmb.outputs[0], br.inputs['Vector'])
    n1 = noise_node(nt, pos, 1.5, 6); n2 = noise_node(nt, pos, 18.0, 4)
    var = ramp(nt, n1.outputs['Fac'], [(0.3, (0.75, 0.73, 0.7)), (0.7, (1.15, 1.12, 1.08))])
    col_ = mixc(nt, 1.0, br.outputs['Color'], (col), 'MULTIPLY')
    col_ = mixc(nt, 1.0, col_, var.outputs[0], 'MULTIPLY')
    stain = mrange(nt, sep.outputs['Z'], 0.0, 4.0, 0.55, 1.0)
    cc = nt.new('ShaderNodeCombineColor'); [nt.l.new(stain, cc.inputs[k]) for k in range(3)]
    col_ = mixc(nt, 1.0, col_, cc.outputs[0], 'MULTIPLY')
    wv = valnode(nt, 'wet', 0.0)
    col_ = mixc(nt, wv, col_, mixc(nt, 1.0, col_, (0.74, 0.74, 0.74), 'MULTIPLY'))
    bsdf = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.8); nt.l.new(col_, bsdf.inputs['Base Color'])
    nt.l.new(mrange(nt, wv, 0, 1, 0.82, 0.4), bsdf.inputs['Roughness'])
    bh = mth(nt, 'ADD', mth(nt, 'MULTIPLY', br.outputs['Fac'], -1.0), mth(nt, 'MULTIPLY', n2.outputs['Fac'], 0.25))
    bump = nt.new('ShaderNodeBump', i_Strength=0.7, i_Distance=0.04); nt.l.new(bh, bump.inputs['Height'])
    nt.l.new(bump.outputs[0], bsdf.inputs['Normal'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(bsdf, o)
    add_haze(m, HAZE[0], HK[0], 1.0)
    return m


TEMPLE_SCALE = 18.5


def import_gltf(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o not in before]


def build_temple(loc=(0, 0, 0)):
    """Kedarnath temple model; front (mandap) faces -Y (south), shikhara at +Y side"""
    objs = import_gltf(f'{A}/models/temple/scene.gltf')
    meshes = [o for o in objs if o.type == 'MESH']
    for o in meshes:
        bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
        dz = max(v.z for v in bb) - min(v.z for v in bb)
        dx = max(v.x for v in bb) - min(v.x for v in bb); dy = max(v.y for v in bb) - min(v.y for v in bb)
        if dz < 0.03 and dx * dy > 1.0: o.hide_render = True; o.hide_viewport = True; o['base'] = 1
    keep = [o for o in meshes if not o.get('base')]
    # join
    bpy.ops.object.select_all(action='DESELECT')
    for o in keep: o.select_set(True)
    bpy.context.view_layer.objects.active = keep[0]
    bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
    bpy.ops.object.join()
    t = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    names = [o.name for o in bpy.data.objects if o.name != t.name and o.type != 'MESH' or o.get('base')]
    for o in list(bpy.data.objects):
        if o != t and (o.type != 'MESH' or o.get('base')) and o.type not in ('CAMERA', 'LIGHT'): bpy.data.objects.remove(o, do_unlink=True)
    me = t.data
    V = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3)
    # model: front +X, tower centre ~x=-0.42. rotate -90deg about z: (x,y)->(y,-x)  => front -> -Y
    cx = -0.05
    X = V[:, 0] - cx; Y = V[:, 1]
    V2 = np.stack([Y, -X, V[:, 2] - V[:, 2].min()], -1) * TEMPLE_SCALE
    me.vertices.foreach_set('co', V2.ravel()); me.update()
    t.location = loc
    me.materials.clear(); MATS['stone'] = MATS.get('stone') or stone_mat(); me.materials.append(MATS['stone'])
    smooth_off = np.zeros(len(me.polygons), bool); me.polygons.foreach_set('use_smooth', smooth_off)
    t.name = 'temple'
    bpy.context.view_layer.update()
    bb = [t.matrix_world @ Vector(c) for c in t.bound_box]
    print('TEMPLE BB', [round(min(v[i] for v in bb), 1) for i in range(3)], [round(max(v[i] for v in bb), 1) for i in range(3)])
    # plinth / courtyard flagstones
    pm = stone_mat('flag', (0.64, 0.61, 0.56), (1.6, 1.0), 0.85)
    pl = plane('plinth', 46, 70, (loc[0], loc[1] - 4, loc[2] + 0.05)); set_mat(pl, pm)
    return t


# ---------- boulder (Bhim Shila) + rock pieces ----------
ROCKS = {}


def rock_mat(name='rockscan', tint=(1, 1, 1), tilak=False):
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (0.45, 0.45, 0.45); nt.l.new(tc.outputs['Object'], mp.inputs[0])
    bc = nt.new('ShaderNodeTexImage'); bc.image = img(f'{A}/models/rocks/textures/rocks_01_baseColor.jpeg'); bc.projection = 'BOX'; bc.projection_blend = 0.3; nt.ln(mp, bc)
    nn_ = noise_node(nt, tc.outputs['Object'], 9.0, 8, 0.6); vv_ = nt.new('ShaderNodeTexVoronoi', i_Scale=3.0); nt.l.new(tc.outputs['Object'], vv_.inputs['Vector'])
    nmap = nt.new('ShaderNodeBump', i_Strength=0.6, i_Distance=0.03); nt.l.new(mth(nt, 'ADD', nn_.outputs['Fac'], mth(nt, 'MULTIPLY', vv_.outputs['Distance'], 0.6)), nmap.inputs['Height'])
    col = mixc(nt, 1.0, bc.outputs['Color'], tint, 'MULTIPLY')
    # desaturate toward grey granite
    hsv = nt.new('ShaderNodeHueSaturation', i_Saturation=0.4, i_Value=1.25); nt.l.new(col, hsv.inputs['Color']); col = hsv.outputs[0]
    if tilak:
        sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sep.inputs[0])
        # vermilion patch on the south face, centre near object (0,-? ,mid)
        d = nt.new('ShaderNodeVectorMath', operation='DISTANCE'); nt.l.new(tc.outputs['Object'], d.inputs[0])
        d.inputs[1].default_value = (0.0, -2.2, 1.6); d.name = 'tilakc'
        rr = valnode(nt, 'tilakr', 0.3)
        nn = noise_node(nt, tc.outputs['Object'], 6.0, 4)
        dd = mth(nt, 'ADD', mth(nt, 'DIVIDE', d.outputs['Value'], rr), mth(nt, 'MULTIPLY', nn.outputs['Fac'], 1.3))
        msk = mrange(nt, dd, 1.2, 1.0)
        tv = valnode(nt, 'tilak', 1.0)
        msk = mth(nt, 'MULTIPLY', msk, tv)
        col = mixc(nt, mth(nt, 'MULTIPLY', msk, 0.85), col, (0.45, 0.03, 0.01))
        msk2 = mth(nt, 'MULTIPLY', mrange(nt, dd, 1.75, 1.55), mth(nt, 'SUBTRACT', 1.0, mrange(nt, dd, 1.35, 1.25)))
        col = mixc(nt, mth(nt, 'MULTIPLY', msk2, mth(nt, 'MULTIPLY', tv, 0.7)), col, (0.7, 0.32, 0.04))
    wv = valnode(nt, 'wet', 0.0)
    col = mixc(nt, wv, col, mixc(nt, 1.0, col, (0.6, 0.6, 0.6), 'MULTIPLY'))
    bsdf = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.78); nt.l.new(col, bsdf.inputs['Base Color'])
    nt.l.new(mrange(nt, wv, 0, 1, 0.8, 0.35), bsdf.inputs['Roughness'])
    nt.l.new(nmap.outputs[0], bsdf.inputs['Normal'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(bsdf, o)
    add_haze(m, HAZE[0], HK[0], 1.0)
    return m


def proc_rock(name, seed, sub=5, ncut=9, rough=0.12):
    """faceted granite boulder (unit size ~2, bottom flattened)"""
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0); bm.to_mesh(me); bm.free()
    V = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3)
    rs = np.random.RandomState(seed)
    V *= np.array([1.0, rs.uniform(0.7, 0.9), rs.uniform(0.55, 0.75)], np.float32)
    # angular facets: clip by random planes
    for k in range(ncut):
        n = rs.normal(size=3); n[2] *= 0.6; n /= np.linalg.norm(n)
        d = rs.uniform(0.62, 0.85)
        h = V @ n - d
        m = h > 0
        V[m] -= np.outer(h[m] * rs.uniform(0.75, 0.95), n)
    # bumpy surface noise
    nrm = V / np.linalg.norm(V, axis=1, keepdims=True)
    f = np.zeros(len(V), np.float32)
    for o, (sc, amp) in enumerate(((1.6, 0.6), (3.5, 0.3), (8.0, 0.12), (18.0, 0.05))):
        f += amp * (wnoise(V[:, 0] * sc + V[:, 2] * 0.7 * sc, V[:, 1] * sc - V[:, 2] * 0.4 * sc, seed * 7 + o) - 0.5)
    V += nrm * f[:, None] * rough * 2
    zmin = V[:, 2].min(); flat = zmin + 0.18 * (V[:, 2].max() - zmin)
    V[:, 2] = np.where(V[:, 2] < flat, flat - (flat - V[:, 2]) * 0.15, V[:, 2])
    V[:, 2] -= V[:, 2].min()
    me.vertices.foreach_set('co', V.ravel()); me.update()
    o = bpy.data.objects.new(name, me); link(o)
    o.data.polygons.foreach_set('use_smooth', np.ones(len(o.data.polygons), bool))
    return o


def load_rocks():
    if ROCKS: return ROCKS
    ROCKS[0] = proc_rock('rock0', 11, 6, 11, 0.1)
    for i in range(1, 6):
        ROCKS[i] = proc_rock(f'rock{i}', 20 + i, 4, 12 + 2 * i, 0.16)
    for i, p in ROCKS.items(): p.location = (0, 0, -5000 - i * 20)
    MATS['rock'] = rock_mat()
    for p in ROCKS.values(): p.data.materials.clear(); p.data.materials.append(MATS['rock'])
    return ROCKS


def bhim_shila(loc=(0, 14.0, 0.0), rotz=0.0, tilak=False):
    R = load_rocks()
    src = R[0]
    b = src.copy(); b.data = src.data.copy(); link(b)
    dims = src.dimensions.copy()
    co = np.zeros(len(b.data.vertices) * 3, np.float32); b.data.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    s = 8.5 / max(dims.x, dims.y)
    co *= np.array([s, s, 4.6 / dims.z], np.float32)
    co[:, 2] -= 0.35
    b.data.vertices.foreach_set('co', co.ravel()); b.data.update(); b.scale = (1, 1, 1)
    if dims.y > dims.x: rotz += math.pi / 2
    b.rotation_euler = (0, 0, rotz)
    b.location = loc
    b.name = 'bhim'
    if tilak:
        b.data.materials.clear(); m = rock_mat('rocktilak', tilak=True); b.data.materials.append(m)
    return b


def scatter_rocks(target, density_attr, density=0.02, scale=(0.4, 2.2), name='rscat', seed=0):
    R = load_rocks()
    coll = bpy.data.collections.new(name + '_c'); S.collection.children.link(coll)
    protos = []
    for i in range(1, min(5, len(R))):
        p = R[i].copy(); p.data = R[i].data; coll.objects.link(p); p.location = (0, 0, 0)
        d = max(p.dimensions); p.scale = (1 / d,) * 3; protos.append(p)
    coll.hide_render = True
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = ng.nodes; L = ng.links
    gi = N.new('NodeGroupInput'); go = N.new('NodeGroupOutput')
    na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = 'FLOAT'; na.inputs['Name'].default_value = density_attr
    mul = N.new('ShaderNodeMath'); mul.operation = 'MULTIPLY'; mul.inputs[1].default_value = density
    L.new(na.outputs['Attribute'], mul.inputs[0])
    dp = N.new('GeometryNodeDistributePointsOnFaces'); dp.distribute_method = 'RANDOM'; dp.inputs['Seed'].default_value = seed
    L.new(gi.outputs[0], dp.inputs['Mesh']); L.new(mul.outputs[0], dp.inputs['Density'])
    ci = N.new('GeometryNodeCollectionInfo'); ci.inputs['Collection'].default_value = coll
    ci.inputs['Separate Children'].default_value = True; ci.inputs['Reset Children'].default_value = True
    ip = N.new('GeometryNodeInstanceOnPoints'); ip.inputs['Pick Instance'].default_value = True
    ri = N.new('FunctionNodeRandomValue'); ri.data_type = 'INT'; ri.inputs['Min'].default_value = 0; ri.inputs['Max'].default_value = len(protos) - 1
    rr = N.new('FunctionNodeRandomValue'); rr.data_type = 'FLOAT_VECTOR'
    rr.inputs['Max'].default_value = (0.35, 0.35, 6.28); rr.inputs['Min'].default_value = (0, 0, 0)
    rs = N.new('FunctionNodeRandomValue'); rs.data_type = 'FLOAT'; rs.inputs[2].default_value = scale[0]; rs.inputs[3].default_value = scale[1]
    pw = N.new('ShaderNodeMath'); pw.operation = 'POWER'; pw.inputs[1].default_value = 3.0; L.new(rs.outputs[1], pw.inputs[0])
    L.new(dp.outputs['Points'], ip.inputs['Points']); L.new(ci.outputs[0], ip.inputs['Instance'])
    L.new(ri.outputs[2], ip.inputs['Instance Index']); L.new(rr.outputs[0], ip.inputs['Rotation']); L.new(pw.outputs[0], ip.inputs['Scale'])
    jg = N.new('GeometryNodeJoinGeometry')
    L.new(gi.outputs[0], jg.inputs[0]); L.new(ip.outputs[0], jg.inputs[0])
    L.new(jg.outputs[0], go.inputs[0])
    md = target.modifiers.new(name, 'NODES'); md.node_group = ng
    return md


# ---------- town ----------
BLD = {}


def wall_mat(name='plaster'):
    m, nt = mat_new(name)
    at = nt.new('ShaderNodeAttribute'); at.attribute_name = 'tint'; at.attribute_type = 'GEOMETRY'
    uvn = nt.new('ShaderNodeUVMap'); uvn.uv_map = 'wuv'
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(uvn.outputs[0], sep.inputs[0])
    fu = mth(nt, 'FRACT', mth(nt, 'DIVIDE', sep.outputs[0], 3.2)); fv = mth(nt, 'FRACT', mth(nt, 'DIVIDE', sep.outputs[1], 3.0))
    wu = mth(nt, 'MULTIPLY', mth(nt, 'GREATER_THAN', fu, 0.3), mth(nt, 'LESS_THAN', fu, 0.7))
    wvv = mth(nt, 'MULTIPLY', mth(nt, 'GREATER_THAN', fv, 0.38), mth(nt, 'LESS_THAN', fv, 0.8))
    low = mth(nt, 'GREATER_THAN', sep.outputs[1], 0.9)
    win = mth(nt, 'MULTIPLY', mth(nt, 'MULTIPLY', wu, wvv), low)
    band = mth(nt, 'LESS_THAN', fv, 0.1)
    band = mth(nt, 'MULTIPLY', band, low)
    pal = ramp(nt, at.outputs['Fac'], [(0.0, (0.78, 0.75, 0.68)), (0.2, (0.82, 0.7, 0.48)), (0.4, (0.55, 0.66, 0.78)), (0.6, (0.8, 0.6, 0.55)), (0.8, (0.72, 0.72, 0.7)), (0.9, (0.6, 0.74, 0.62))])
    pal.color_ramp.interpolation = 'CONSTANT'
    n1 = noise_node(nt, uvn.outputs[0], 0.6, 5)
    dirt = mrange(nt, sep.outputs[1], 0.0, 2.5, 0.55, 1.0)
    cc = nt.new('ShaderNodeCombineColor'); [nt.l.new(dirt, cc.inputs[k]) for k in range(3)]
    col = mixc(nt, 1.0, pal.outputs[0], cc.outputs[0], 'MULTIPLY')
    col = mixc(nt, 0.25, col, n1.outputs['Color'], 'MULTIPLY')
    col = mixc(nt, mth(nt, 'MULTIPLY', band, 0.6), col, (0.18, 0.17, 0.16))
    col = mixc(nt, win, col, (0.07, 0.09, 0.12))
    wv = valnode(nt, 'wet', 0.0)
    col = mixc(nt, wv, col, mixc(nt, 1.0, col, (0.7, 0.7, 0.7), 'MULTIPLY'))
    bsdf = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.85); nt.l.new(col, bsdf.inputs['Base Color'])
    nt.l.new(mrange(nt, win, 0, 1, 0.85, 0.1), bsdf.inputs['Roughness'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(bsdf, o)
    add_haze(m, HAZE[0], HK[0], 1.0)
    return m


def roof_mat(name='tin'):
    m, nt = mat_new(name)
    at = nt.new('ShaderNodeAttribute'); at.attribute_name = 'tint'; at.attribute_type = 'GEOMETRY'
    pal = ramp(nt, at.outputs['Fac'], [(0.0, (0.04, 0.2, 0.62)), (0.3, (0.07, 0.42, 0.15)), (0.5, (0.62, 0.08, 0.05)), (0.7, (0.62, 0.62, 0.64)), (0.85, (0.08, 0.3, 0.68))])
    pal.color_ramp.interpolation = 'CONSTANT'
    uvn = nt.new('ShaderNodeUVMap'); uvn.uv_map = 'wuv'
    wave = nt.new('ShaderNodeTexWave', i_Scale=1.0, i_Distortion=0.0); wave.wave_type = 'BANDS'; wave.bands_direction = 'X'
    mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (6.0, 6.0, 1); nt.l.new(uvn.outputs[0], mp.inputs[0]); nt.ln(mp, wave)
    n1 = noise_node(nt, uvn.outputs[0], 0.8, 6)
    rust = mrange(nt, n1.outputs['Fac'], 0.55, 0.7)
    col = mixc(nt, mth(nt, 'MULTIPLY', rust, 0.6), pal.outputs[0], (0.25, 0.12, 0.06))
    bsdf = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.45, i_Metallic=0.5); nt.l.new(col, bsdf.inputs['Base Color'])
    bump = nt.new('ShaderNodeBump', i_Strength=0.35, i_Distance=0.05); nt.l.new(wave.outputs['Fac'], bump.inputs['Height'])
    nt.l.new(bump.outputs[0], bsdf.inputs['Normal'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(bsdf, o)
    add_haze(m, HAZE[0], HK[0], 1.0)
    return m


def gen_buildings(seed=5, mode='2013'):
    """layout: lanes around the temple axis; returns list of dicts"""
    r = random.Random(seed)
    B = []
    def ok(x, y, w, d):
        if abs(x) < 34 and -48 < y < 40: return False      # temple plaza
        if abs(x) < 9 and y < -40: return False             # main approach lane
        for fx in (mand_x_py(y), sara_x_py(y)):
            if abs(x - fx) < 26 + max(w, d) / 2: return False
        if x < mand_x_py(y) or x > sara_x_py(y): return False
        for b in B:
            if abs(b['x'] - x) < (b['w'] + w) / 2 + 1.8 and abs(b['y'] - y) < (b['d'] + d) / 2 + 1.8: return False
        return True
    tries = 0
    while len(B) < (260 if mode == '2013' else 110) and tries < 20000:
        tries += 1
        y = r.uniform(-520, 120 if mode == '2013' else -60)
        x = r.uniform(-170, 170)
        # buildings cluster along the approach lane
        if r.random() < 0.55: x = r.choice([-1, 1]) * r.uniform(12, 40)
        w = r.uniform(8, 18); d = r.uniform(7, 14)
        if abs(x) < 50: w, d = d, w
        if not ok(x, y, w, d): continue
        h = r.choice([5.5, 8.5, 8.5, 11.5, 11.5, 14.5])
        B.append(dict(x=x, y=y, w=w, d=d, h=h, rot=r.uniform(-0.04, 0.04), wt=r.random(), rt=r.random(), gable=r.random() < 0.7,
                      doom=r.random(), z=hgt(x, y)))
    return B


def mand_x_py(y):
    x = -205 + 14 * math.sin(y / 90.0) + 8 * math.sin(y / 37.0)
    if y < -420:
        t = max(0, min(1, (y + 680) / 260)); x = x * t - 10 * (1 - t)
    return x


def sara_x_py(y):
    x = 190 + 12 * math.sin(y / 80.0 + 1) + 6 * math.sin(y / 31.0)
    if y < -420:
        t = max(0, min(1, (y + 680) / 260)); x = x * t - 10 * (1 - t)
    return x


def box_geo(b):
    """returns walls verts/faces/uv and roof verts/faces/uv in local coords (centre bottom)"""
    w, d, h = b['w'] / 2, b['d'] / 2, b['h']
    WV, WF, WU = [], [], []
    corners = [(-w, -d), (w, -d), (w, d), (-w, d)]
    acc = 0.0
    for i in range(4):
        (x0, y0), (x1, y1) = corners[i], corners[(i + 1) % 4]
        L = math.hypot(x1 - x0, y1 - y0); k = len(WV)
        WV += [(x0, y0, -3.0), (x1, y1, -3.0), (x1, y1, h), (x0, y0, h)]
        WU += [(acc, -3.0), (acc + L, -3.0), (acc + L, h), (acc, h)]
        WF.append((k, k + 1, k + 2, k + 3)); acc += L
    k = len(WV); WV += [(-w, -d, h), (w, -d, h), (w, d, h), (-w, d, h)]; WU += [(0, 0)] * 4; WF.append((k, k + 1, k + 2, k + 3))
    RV, RF, RU = [], [], []
    ov = 0.6
    if b['gable']:
        rh = min(w, d) * 0.45
        if w >= d:
            RV = [(-w - ov, -d - ov, h - 0.2), (w + ov, -d - ov, h - 0.2), (w + ov, 0, h + rh), (-w - ov, 0, h + rh),
                  (-w - ov, d + ov, h - 0.2), (w + ov, d + ov, h - 0.2)]
            RF = [(0, 1, 2, 3), (5, 4, 3, 2)]
            sl = math.hypot(d + ov, rh)
            RU = [(0, 0), (2 * w + 2 * ov, 0), (2 * w + 2 * ov, sl), (0, sl), (0, 0), (2 * w + 2 * ov, 0)]
            # gable end walls
            k = len(WV); WV += [(-w, -d, h), (-w, d, h), (-w, 0, h + rh), (w, d, h), (w, -d, h), (w, 0, h + rh)]
            WU += [(0, h), (2 * d, h), (d, h + rh), (0, h), (2 * d, h), (d, h + rh)]
            WF += [(k, k + 1, k + 2, k + 2), (k + 3, k + 4, k + 5, k + 5)]
        else:
            RV = [(-w - ov, -d - ov, h - 0.2), (0, -d - ov, h + rh), (0, d + ov, h + rh), (-w - ov, d + ov, h - 0.2),
                  (w + ov, -d - ov, h - 0.2), (w + ov, d + ov, h - 0.2)]
            RF = [(0, 1, 2, 3), (4, 5, 2, 1)]
            sl = math.hypot(w + ov, rh)
            RU = [(0, 0), (sl, 0), (sl, 2 * d + 2 * ov), (0, 2 * d + 2 * ov), (0, 0), (0, 2 * d + 2 * ov)]
            k = len(WV); WV += [(-w, -d, h), (w, -d, h), (0, -d, h + rh), (w, d, h), (-w, d, h), (0, d, h + rh)]
            WU += [(0, h), (2 * w, h), (w, h + rh), (0, h), (2 * w, h), (w, h + rh)]
            WF += [(k, k + 1, k + 2, k + 2), (k + 3, k + 4, k + 5, k + 5)]
    else:
        RV = [(-w - 0.3, -d - 0.3, h), (w + 0.3, -d - 0.3, h), (w + 0.3, d + 0.3, h + 0.15), (-w - 0.3, d + 0.3, h + 0.15)]
        RF = [(0, 1, 2, 3)]; RU = [(0, 0), (2 * w, 0), (2 * w, 2 * d), (0, 2 * d)]
    return (WV, WF, WU), (RV, RF, RU)


class Town:
    def __init__(self, B, wmat, rmat):
        self.B = B
        WV, WF, WU, WT, WI = [], [], [], [], []
        RV, RF, RU, RT, RI = [], [], [], [], []
        for i, b in enumerate(B):
            (wv, wf, wu), (rv, rf, ru) = box_geo(b)
            k = len(WV); WV += wv; WF += [tuple(k + j for j in f) for f in wf]; WU += wu; WT += [b['wt']] * len(wv); WI += [i] * len(wv)
            k = len(RV); RV += rv; RF += [tuple(k + j for j in f) for f in rf]; RU += ru; RT += [b['rt']] * len(rv); RI += [i] * len(rv)
        self.WL = np.array(WV, np.float32); self.RL = np.array(RV, np.float32)
        self.WI = np.array(WI); self.RI = np.array(RI)
        self.walls = mesh_np('bwalls', self.WL, np.array(WF), wmat, {'tint': WT}, {'wuv': WU})
        self.roofs = mesh_np('broofs', self.RL, np.array(RF), rmat, {'tint': RT}, {'wuv': RU})
        self.set_state(None)

    def xf(self, L, I, st):
        out = np.empty_like(L)
        for i, b in enumerate(self.B):
            m = I == i
            sink, tilt, dx, dy = st[i] if st is not None else (0, 0, 0, 0)
            p = L[m].copy()
            c, s = math.cos(b['rot']), math.sin(b['rot'])
            if tilt:
                ca, sa = math.cos(tilt), math.sin(tilt)
                yy = p[:, 1] * ca - p[:, 2] * sa; zz = p[:, 1] * sa + p[:, 2] * ca; p[:, 1] = yy; p[:, 2] = zz
            x = p[:, 0] * c - p[:, 1] * s; y = p[:, 0] * s + p[:, 1] * c
            out[m, 0] = x + b['x'] + dx; out[m, 1] = y + b['y'] + dy; out[m, 2] = p[:, 2] + b['z'] - sink
        return out

    def set_state(self, st):
        self.walls.data.vertices.foreach_set('co', self.xf(self.WL, self.WI, st).ravel()); self.walls.data.update()
        self.roofs.data.vertices.foreach_set('co', self.xf(self.RL, self.RI, st).ravel()); self.roofs.data.update()


def build_town(seed=5, mode='2013'):
    MATS['plaster'] = wall_mat(); MATS['tin'] = roof_mat()
    B = gen_buildings(seed, mode)
    return Town(B, MATS['plaster'], MATS['tin'])


# ---------- flood water ----------
FL = {}


def flow_uv(X, Y, obst):
    """potential flow toward -Y around circular obstacles -> (phi, psi, speed)"""
    zeta = (-Y) + 1j * X           # s = downstream, n = across
    w = zeta.copy(); dw = np.ones_like(zeta)
    for (ox, oy, R) in obst:
        z0 = (-oy) + 1j * ox
        dz = zeta - z0
        dz = np.where(np.abs(dz) < R * 0.6, R * 0.6 * np.exp(1j * np.angle(dz)), dz)
        w += R * R / dz; dw -= R * R / dz ** 2
    return w.real, w.imag, np.abs(dw)


def water_mat(name='flood'):
    m, nt = mat_new(name)
    ua = nt.new('ShaderNodeUVMap'); ua.uv_map = 'fa'
    ub = nt.new('ShaderNodeUVMap'); ub.uv_map = 'fb'
    split = valnode(nt, 'split', 0.0); tm = valnode(nt, 'time', 0.0)
    def streaks(uvsock, seed):
        mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (0.05, 0.55, 1)
        nt.l.new(uvsock, mp.inputs[0])
        off = nt.new('ShaderNodeCombineXYZ'); nt.l.new(mth(nt, 'MULTIPLY', tm, -1.0), off.inputs[0]); off.inputs[2].default_value = seed
        ad = nt.new('ShaderNodeVectorMath', operation='ADD'); nt.ln(mp, ad, 0, 0); nt.ln(off, ad, 0, 1)
        n = nt.new('ShaderNodeTexNoise', i_Scale=2.5, i_Detail=8, i_Roughness=0.62); nt.ln(ad, n)
        mp2 = nt.new('ShaderNodeMapping'); mp2.inputs['Scale'].default_value = (0.16, 1.6, 1); nt.l.new(uvsock, mp2.inputs[0])
        off2 = nt.new('ShaderNodeCombineXYZ'); nt.l.new(mth(nt, 'MULTIPLY', tm, -2.6), off2.inputs[0]); off2.inputs[2].default_value = seed + 3
        ad2 = nt.new('ShaderNodeVectorMath', operation='ADD'); nt.ln(mp2, ad2, 0, 0); nt.ln(off2, ad2, 0, 1)
        n2 = nt.new('ShaderNodeTexNoise', i_Scale=3.0, i_Detail=6, i_Roughness=0.6); nt.ln(ad2, n2)
        return mth(nt, 'ADD', mth(nt, 'MULTIPLY', n.outputs['Fac'], 0.65), mth(nt, 'MULTIPLY', n2.outputs['Fac'], 0.35))
    sa = streaks(ua.outputs[0], 0.0); sb = streaks(ub.outputs[0], 7.0)
    st = nt.new('ShaderNodeMix', data_type='FLOAT'); nt.l.new(split, st.inputs[0]); nt.l.new(sa, st.inputs[2]); nt.l.new(sb, st.inputs[3])
    s = st.outputs[0]
    sp = nt.new('ShaderNodeAttribute'); sp.attribute_name = 'spd'
    fo = nt.new('ShaderNodeAttribute'); fo.attribute_name = 'foam'
    thr = mrange(nt, sp.outputs['Fac'], 0.6, 1.8, 0.66, 0.5)
    foam = mrange(nt, mth(nt, 'SUBTRACT', s, thr), 0.0, 0.08)
    foam = mth(nt, 'MAXIMUM', foam, mrange(nt, mth(nt, 'MULTIPLY', fo.outputs['Fac'], mth(nt, 'MULTIPLY', s, 1.7)), 0.45, 0.9))
    fv = valnode(nt, 'foamamt', 1.0); foam = mth(nt, 'MULTIPLY', foam, fv)
    mud = ramp(nt, s, [(0.3, (0.1, 0.078, 0.055)), (0.7, (0.25, 0.2, 0.14))])
    col = mixc(nt, foam, mud.outputs[0], (0.92, 0.91, 0.88))
    bsdf = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.2); nt.l.new(col, bsdf.inputs['Base Color'])
    nt.l.new(mrange(nt, foam, 0, 1, 0.16, 0.8), bsdf.inputs['Roughness'])
    bump = nt.new('ShaderNodeBump', i_Strength=0.45, i_Distance=0.3); nt.l.new(s, bump.inputs['Height'])
    nt.l.new(bump.outputs[0], bsdf.inputs['Normal'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(bsdf, o)
    add_haze(m, HAZE[0], HK[0], 1.0)
    return m


def build_flood(x0=-300, x1=300, y0=-700, y1=1950, st=2.5, obst_a=((0, 0, 13.0),), obst_b=((0, 15.0, 8.0), (0, 0, 13.0))):
    xs = np.arange(x0, x1 + 0.01, st, dtype=np.float32); ys = np.arange(y0, y1 + 0.01, st, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys); nx = len(xs)
    i = np.arange(nx - 1); j = np.arange(len(ys) - 1); I, J = np.meshgrid(i, j)
    a = (J * nx + I).ravel(); F = np.stack([a, a + 1, a + nx + 1, a + nx], -1)
    Xr, Yr = X.ravel(), Y.ravel()
    pa, qa, sa = flow_uv(Xr, Yr, obst_a)
    pb, qb, sb = flow_uv(Xr, Yr, obst_b)
    base = np.array([floor_base(y) for y in ys], np.float32)[:, None].repeat(nx, 1).ravel()
    V = np.stack([Xr, Yr, base - 50], -1)
    o = mesh_np('flood', V, F, MATS.setdefault('flood', water_mat()),
                {'spd': np.clip(sa, 0, 3), 'foam': np.zeros_like(Xr)}, {'fa': np.stack([pa, qa], -1), 'fb': np.stack([pb, qb], -1)})
    smooth(o)
    o.visible_shadow = False
    FL.update(o=o, X=Xr, Y=Yr, base=base, pa=pa, qa=qa, pb=pb, qb=qb, sa=sa, sb=sb, n=len(Xr))
    return o


def floor_base(y):
    """smooth valley floor (matches terrain_gen.floor_z without noise)"""
    def ss(a, b, x):
        t = max(0.0, min(1.0, (x - a) / (b - a))); return t * t * (3 - 2 * t)
    if y < -600: z = -21 + 0.16 * (y + 600)
    else: z = 0.035 * y
    if y > 250: z = 8.75 + 381 * ss(250, 1850, y) ** 1.05
    if y > 1850: z = 390 + 0.12 * max(0, y - 2250)
    return z


_WN = {}


def wnoise(a, b, seed):
    if seed not in _WN: _WN[seed] = np.random.default_rng(seed).random((512, 512)).astype(np.float32)
    g = _WN[seed]
    fx = a + 1000.0; fy = b + 1000.0
    ix = np.floor(fx).astype(np.int64); iy = np.floor(fy).astype(np.int64); tx = fx - ix; ty = fy - iy
    tx = tx * tx * (3 - 2 * tx); ty = ty * ty * (3 - 2 * ty); ix %= 511; iy %= 511
    return (g[iy, ix] * (1 - tx) + g[iy, ix + 1] * tx) * (1 - ty) + (g[iy + 1, ix] * (1 - tx) + g[iy + 1, ix + 1] * tx) * ty


def flood_update(f, front_y, depth, split=0.0, tsec=None, wave=1.0, foam_front=1.0, depth_fn=None, top_y=None, bulge_h=1.6):
    """front_y: water exists for Y > front_y (front travels toward -Y). depth: metres above floor_base."""
    o = FL['o']; X, Y = FL['X'], FL['Y']
    t = (f / 25.0) if tsec is None else tsec
    D = np.full_like(X, depth) if depth_fn is None else depth_fn(X, Y)
    # across-valley profile: shallower near the walls (terrain hides most anyway)
    ramp_ = np.clip((Y - front_y) / 18.0, 0, 1)
    bulge = np.exp(-((Y - front_y - 10) / (6.0 + 2.5 * bulge_h)) ** 2) * bulge_h
    if top_y is not None: ramp_ = ramp_ * np.clip((top_y - Y) / 25.0, 0, 1)
    p = FL['pa'] * (1 - split) + FL['pb'] * split; q = FL['qa'] * (1 - split) + FL['qb'] * split
    spd = FL['sa'] * (1 - split) + FL['sb'] * split
    h = (wnoise(p * 0.11 + t * 1.6, q * 0.35, 3) - 0.5) * 1.1 + (wnoise(p * 0.35 + t * 3.5, q * 0.9, 7) - 0.5) * 0.45
    h *= wave * (0.6 + 0.5 * np.clip(spd, 0, 2))
    # standing pile-up upstream of obstacles
    z = FL['base'] + D * ramp_ + h * ramp_ + bulge * (ramp_ > 0.01) - (1 - ramp_) * 6.0
    co = np.stack([X, Y, z], -1).astype(np.float32)
    o.data.vertices.foreach_set('co', co.ravel()); o.data.update()
    fo = np.clip(bulge / max(bulge_h, 0.1) * foam_front + (1 - ramp_) * 0.0, 0, 1)
    o.data.attributes['foam'].data.foreach_set('value', fo.astype(np.float32))
    o.data.attributes['spd'].data.foreach_set('value', np.clip(spd, 0, 3).astype(np.float32))
    m = MATS['flood']
    m.node_tree.nodes['split'].outputs[0].default_value = split
    m.node_tree.nodes['time'].outputs[0].default_value = t * 1.9


# ---------- lake + moraine dam ----------
LK = dict(x=-70.0, y=2040.0, rx=125.0, ry=78.0)


def lake_mat():
    m, nt = mat_new('lake')
    geo = nt.new('ShaderNodeNewGeometry')
    n = noise_node(nt, geo.outputs['Position'], 0.15, 6)
    tv = valnode(nt, 'time', 0.0)
    bsdf = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.12)
    bsdf.inputs['Base Color'].default_value = (0.12, 0.36, 0.38, 1)
    bsdf.inputs['Subsurface Weight'].default_value = 0.0
    bump = nt.new('ShaderNodeBump', i_Strength=0.18, i_Distance=0.2); nt.l.new(n.outputs['Fac'], bump.inputs['Height'])
    nt.l.new(bump.outputs[0], bsdf.inputs['Normal'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(bsdf, o)
    add_haze(m, HAZE[0], HK[0], 1.0)
    return m


def build_lake(level=386.0):
    L = LK
    me = bpy.data.meshes.new('lake'); bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, segments=96, radius=1.0)
    bm.to_mesh(me); bm.free()
    o = link(bpy.data.objects.new('lake', me)); o.scale = (L['rx'] * 1.35, L['ry'] * 1.35, 1); o.location = (L['x'], L['y'], level)
    set_mat(o, lake_mat())
    return o


def moraine_mat():
    m, nt = mat_new('moraine')
    geo = nt.new('ShaderNodeNewGeometry'); pos = geo.outputs['Position']
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=0.9); nt.l.new(pos, vo.inputs['Vector'])
    n = noise_node(nt, pos, 0.5, 6)
    c = ramp(nt, n.outputs['Fac'], [(0.3, (0.17, 0.165, 0.16)), (0.7, (0.38, 0.37, 0.35))])
    peb = mrange(nt, vo.outputs['Distance'], 0, 0.6, 1.3, 0.6)
    cc = nt.new('ShaderNodeCombineColor'); [nt.l.new(peb, cc.inputs[k]) for k in range(3)]
    col = mixc(nt, 1.0, c.outputs[0], cc.outputs[0], 'MULTIPLY')
    bsdf = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.9); nt.l.new(col, bsdf.inputs['Base Color'])
    bump = nt.new('ShaderNodeBump', i_Strength=1.0, i_Distance=0.4); nt.l.new(vo.outputs['Distance'], bump.inputs['Height'])
    nt.l.new(bump.outputs[0], bsdf.inputs['Normal'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(bsdf, o)
    add_haze(m, HAZE[0], HK[0], 1.0)
    return m


DAM = {}


def build_dam():
    """terminal moraine across the south end of the lake (y~1950), crest 397"""
    xs = np.linspace(-230, 110, 171).astype(np.float32); ss_ = np.linspace(-1, 1, 41).astype(np.float32)
    X, Sg = np.meshgrid(xs, ss_)
    cy = LK['y'] - LK['ry'] * 1.05 - 8 + 0.0004 * (X - LK['x']) ** 2
    Y = cy + Sg * 45
    o = mesh_np('dam', np.stack([X, Y, np.zeros_like(X)], -1).reshape(-1, 3),
                np.array([(j * 171 + i, j * 171 + i + 1, (j + 1) * 171 + i + 1, (j + 1) * 171 + i) for j in range(40) for i in range(170)]),
                moraine_mat())
    smooth(o)
    gz = np.array([hgt(x, y) for x, y in zip(X.ravel(), Y.ravel())], np.float32).reshape(X.shape)
    DAM.update(o=o, X=X, Y=Y, S=Sg, gz=gz)
    dam_update(0.0)
    return o


def dam_update(breach, nx=-45.0):
    X, Sg, gz = DAM['X'], DAM['S'], DAM['gz']
    prof = np.exp(-(Sg / 0.55) ** 2)
    crest = 398.0 + (wnoise(X * 0.08, Sg * 3, 11) - 0.5) * 3
    ends = np.clip((X + 230) / 40, 0, 1) * np.clip((110 - X) / 40, 0, 1)
    z = gz + (crest - gz) * prof * ends
    notch = breach * np.exp(-((X - nx) / (10 + 22 * breach)) ** 2)
    z = z - notch * (z - (gz - 4)) * prof
    z = np.maximum(z, gz - 3)
    DAM['o'].data.vertices.foreach_set('co', np.stack([X, DAM['Y'], z], -1).astype(np.float32).ravel()); DAM['o'].data.update()


# ---------- ice (little ice age) ----------
def ice_mat():
    m, nt = mat_new('ice')
    geo = nt.new('ShaderNodeNewGeometry'); pos = geo.outputs['Position']
    ns = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Normal'], ns.inputs[0])
    n = noise_node(nt, pos, 0.05, 6); n2 = noise_node(nt, pos, 0.9, 5)
    top = mrange(nt, mth(nt, 'ADD', ns.outputs['Z'], mth(nt, 'MULTIPLY', mth(nt, 'SUBTRACT', n.outputs['Fac'], 0.5), 0.5)), 0.72, 0.9)
    snow = ramp(nt, n2.outputs['Fac'], [(0.35, (0.72, 0.76, 0.8)), (0.65, (0.9, 0.92, 0.95))])
    icec = ramp(nt, n.outputs['Fac'], [(0.35, (0.22, 0.4, 0.52)), (0.65, (0.45, 0.62, 0.72))])
    dirt = mrange(nt, n2.outputs['Fac'], 0.62, 0.75)
    side = mixc(nt, dirt, icec.outputs[0], (0.25, 0.25, 0.26))
    col = mixc(nt, top, side, snow.outputs[0])
    bsdf = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.5)
    nt.l.new(col, bsdf.inputs['Base Color'])
    nt.l.new(mrange(nt, top, 0, 1, 0.2, 0.7), bsdf.inputs['Roughness'])
    bsdf.inputs['Subsurface Weight'].default_value = 0.25; bsdf.inputs['Subsurface Radius'].default_value = (0.4, 0.8, 1.2)
    bump = nt.new('ShaderNodeBump', i_Strength=0.5, i_Distance=0.8); nt.l.new(n2.outputs['Fac'], bump.inputs['Height'])
    nt.l.new(bump.outputs[0], bsdf.inputs['Normal'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(bsdf, o)
    add_haze(m, HAZE[0], HK[0], 1.0)
    return m


ICE = {}


def build_ice():
    """glacier tongue as heightfield over terrain; ice_update(snout_y) retreats it"""
    xs = np.arange(-420, 420.01, 4.0, dtype=np.float32); ys = np.arange(-240, 1800.01, 4.0, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys); nx = len(xs)
    i = np.arange(nx - 1); j = np.arange(len(ys) - 1); I, J = np.meshgrid(i, j)
    a = (J * nx + I).ravel(); F = np.stack([a, a + 1, a + nx + 1, a + nx], -1)
    G = np.array([hgt(x, y) for x, y in zip(X.ravel(), Y.ravel())], np.float32)
    o = mesh_np('ice', np.stack([X.ravel(), Y.ravel(), G - 5], -1), F, ice_mat()); smooth(o)
    fb = np.array([floor_base(y) for y in Y.ravel()], np.float32)
    cr = np.maximum(0, np.sin(Y.ravel() / 14.0 + 3 * wnoise(X.ravel() * 0.02, Y.ravel() * 0.01, 5) + X.ravel() * 0.004)) ** 12
    rough = (wnoise(X.ravel() * 0.05, Y.ravel() * 0.05, 21) - 0.5) * 6 + (wnoise(X.ravel() * 0.2, Y.ravel() * 0.2, 22) - 0.5) * 1.5
    ICE.update(o=o, X=X.ravel(), Y=Y.ravel(), G=G, fb=fb, cr=cr, rough=rough)
    ice_update(-200.0)
    return o


def ice_update(snout_y, thick=70.0):
    X, Y, G, fb = ICE['X'], ICE['Y'], ICE['G'], ICE['fb']
    t = np.clip((Y - snout_y) / 140.0, 0, 1); t = np.sqrt(t * (2 - t))
    surf = fb + thick * t + 0.015 * np.clip(Y - snout_y, 0, None) + ICE['rough'] * t - ICE['cr'] * 7 * t
    z = np.where(surf > G + 0.3, surf, G - 3)
    ICE['o'].data.vertices.foreach_set('co', np.stack([X, Y, z], -1).astype(np.float32).ravel()); ICE['o'].data.update()


# ---------- protection walls (today) ----------
def concrete_mat(name='concrete', col=(0.42, 0.41, 0.39)):
    m, nt = mat_new(name)
    geo = nt.new('ShaderNodeNewGeometry'); n = noise_node(nt, geo.outputs['Position'], 0.8, 6)
    c = ramp(nt, n.outputs['Fac'], [(0.3, tuple(x * 0.75 for x in col)), (0.7, col)])
    bsdf = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.85); nt.l.new(c.outputs[0], bsdf.inputs['Base Color'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(bsdf, o)
    add_haze(m, HAZE[0], HK[0], 1.0)
    return m


def build_walls(ys=(100.0, 230.0, 380.0), heights=(2.2, 2.4, 3.0)):
    cm = concrete_mat(); out = []
    for k, (y0, hh) in enumerate(zip(ys, heights)):
        pts = []
        for x in np.linspace(-300, 300, 241):
            y = y0 - 0.0006 * x * x * (1 if k < 2 else 0.6)
            z = hgt(x, y)
            if z > floor_base(y) + 9: continue
            pts.append((x, y, z))
        if len(pts) < 2: continue
        V, F = [], []
        for i, (x, y, z) in enumerate(pts):
            V += [(x, y - 0.6, z - 1.5), (x, y + 0.6, z - 1.5), (x, y + 0.5, z + hh), (x, y - 0.5, z + hh)]
            if i:
                a = (i - 1) * 4; b = i * 4
                F += [(a, b, b + 3, a + 3), (a + 1, a + 2, b + 2, b + 1), (a + 3, b + 3, b + 2, a + 2)]
        o = mesh_np(f'pwall{k}', V, F, cm); out.append((o, pts))
    return out

# ---------------- reel56 shots ----------------
CLAMP = [True]


def hermite_path(keys, f):
    fs = [k[0] for k in keys]; vs = [Vector(k[1]) for k in keys]
    if f <= fs[0]: return vs[0].copy()
    if f >= fs[-1]: return vs[-1].copy()
    i = max(j for j in range(len(fs) - 1) if fs[j] <= f)
    t = (f - fs[i]) / (fs[i + 1] - fs[i])
    def tan(j):
        if j == 0: return (vs[1] - vs[0])
        if j == len(vs) - 1: return (vs[-1] - vs[-2])
        return (vs[j + 1] - vs[j - 1]) * 0.5 * (fs[j + 1] - fs[j]) / ((fs[j + 1] - fs[j - 1]) * 0.5)
    m0, m1 = tan(i), tan(i + 1)
    t2, t3 = t * t, t * t * t
    return vs[i] * (2 * t3 - 3 * t2 + 1) + m0 * (t3 - 2 * t2 + t) + vs[i + 1] * (-2 * t3 + 3 * t2) + m1 * (t3 - t2)


def campath(c, f, keys, ease_all=None, clearance=6.0):
    ff = f
    if ease_all:
        a, b = keys[0][0], keys[-1][0]; ff = a + (b - a) * ease_all((f - a) / (b - a))
    loc = hermite_path([(k[0], k[1]) for k in keys], ff)
    tgt = hermite_path([(k[0], k[2]) for k in keys], ff)
    lens = hermite_path([(k[0], (k[3], 0, 0)) for k in keys], ff).x
    c.data.lens = lens
    if CLAMP[0] and abs(loc.x) < 1550 and -1750 < loc.y < 4150: loc.z = max(loc.z, hgt(loc.x, loc.y) + clearance)
    look(c, loc, tgt)
    return loc, tgt


def set_val(name, v, mats=None):
    for m in (mats or bpy.data.materials):
        if m.node_tree and name in m.node_tree.nodes:
            m.node_tree.nodes[name].outputs[0].default_value = v


T_TOP = (0, 9.0, 26.0)     # temple spire approx
T_REAR = (0, 12.5, 2.0)
B_POS = (0.0, 24.0)
OB_A = ((0, 6.0, 7.5), (0, -6.0, 7.5))
OB_B = ((0, 24.0, 5.5), (0, 6.0, 7.5), (0, -6.0, 7.5))


def weather(kind):
    if kind == 'storm':
        HK[0] = 0.00042; HAZE[0] = (0.5, 0.52, 0.55)
    elif kind == 'sun':
        HK[0] = 0.00009; HAZE[0] = (0.62, 0.7, 0.82)
    elif kind == 'ice':
        HK[0] = 0.00022; HAZE[0] = (0.72, 0.78, 0.85)
    elif kind == 'grey':
        HK[0] = 0.0003; HAZE[0] = (0.55, 0.56, 0.58)


def env(kind='storm', town=True, town_mode='2013', temple=True, flood=False, flood_kw=None, outer=True, clouds=True, rocks_floor=False, rocks_town=False):
    weather(kind)
    if kind == 'storm': sky_overcast(0.75, top=(0.3, 0.33, 0.37), hor=(0.55, 0.57, 0.6), sun_str=0.6)
    elif kind == 'grey': sky_overcast(0.9, top=(0.4, 0.42, 0.45), hor=(0.62, 0.63, 0.65), sun_str=0.9)
    elif kind == 'ice': sky_overcast(1.1, top=(0.48, 0.55, 0.65), hor=(0.78, 0.82, 0.88), sun_str=1.4, sun_dir=(0.4, -0.6, 0.6))
    else: sky_sun(27, 205, 0.2, 2.8); S.view_settings.exposure = -1.3
    ter = build_terrain(outer=outer, town=True)
    R = {'ter': ter}
    if rocks_floor or rocks_town:
        # density attribute for scattered boulders
        for ob, on in ((ter, rocks_floor), (bpy.data.objects.get('town'), rocks_town)):
            if ob is None or not on: continue
            me = ob.data; n = len(me.vertices)
            co = np.zeros(n * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
            fb = np.array([floor_base(y) for y in co[:, 1]], np.float32)
            d = np.clip(1 - np.abs(co[:, 2] - fb) / 12.0, 0, 1)
            if ob is ter: d *= np.clip((co[:, 1] - 300) / 200, 0, 1) * np.clip((1930 - co[:, 1]) / 40, 0, 1)
            else: d *= (np.abs(co[:, 0]) > 30) | (co[:, 1] > 45) | (co[:, 1] < -50)
            at = me.attributes.new('rk', 'FLOAT', 'POINT'); at.data.foreach_set('value', d.astype(np.float32))
            scatter_rocks(ob, 'rk', 0.0045 if ob is ter else 0.007, (0.5, 1.9) if ob is ter else (0.4, 1.4), name='rs' + ob.name)
    if temple: R['temple'] = build_temple()
    if town: R['town'] = build_town(5, town_mode)
    if flood: R['flood'] = build_flood(obst_a=OB_A, obst_b=OB_B, **(flood_kw or {}))
    wet = 1.0 if kind == 'storm' else (0.5 if kind == 'grey' else 0.0)
    set_val('wet', wet)
    if kind == 'ice': set_val('snowz', -300.0)
    return R


def mist_cards(n=24, yr=(-300, 200), xr=(-160, 160), z=6.0, size=(60, 26), dens=0.55, seed=4, col=(0.94, 0.95, 0.97)):
    r = random.Random(seed)
    mats = [cloud_mat(f'mist{seed}_{i}', dens * 0.6, col, 0.12, seed=i * 2.3 + seed, stretch=1.0) for i in range(4)]
    for i in range(n):
        x = r.uniform(*xr); y = r.uniform(*yr); s = r.uniform(0.7, 1.3)
        cloud_card((x, y, floor_base(y) + z + r.uniform(-1, 3)), size[0] * s, size[1] * s, (math.radians(90 - r.uniform(0, 20)), 0, r.uniform(-0.5, 0.5)),
                   mats[i % 4], drift=(r.uniform(-0.05, 0.05), -r.uniform(0.3, 0.9), 0))


def wall_clouds(seed=8, n=26):
    """cloud banks hugging the valley walls (rainy monsoon look)"""
    r = random.Random(seed)
    mats = [cloud_mat(f'wc{seed}_{i}', 0.85, (0.95, 0.96, 0.98), 0.5, seed=i * 4.1 + seed) for i in range(4)]
    for i in range(n):
        y = r.uniform(-1400, 2600); side = r.choice([-1, 1])
        x = side * r.uniform(330, 650); z = floor_base(y) + r.uniform(220, 700)
        s = r.uniform(0.8, 1.4)
        cloud_card((x, y, z), 520 * s, 230 * s, (math.radians(90), 0, math.radians(90) + r.uniform(-0.3, 0.3)), mats[i % 4],
                   drift=(0, r.uniform(-0.4, 0.4), 0))


def hide_near(T, pts, r):
    for b in T.B:
        for p in pts:
            if math.hypot(b['x'] - p[0], b['y'] - p[1]) < r + max(b['w'], b['d']) / 2: b['hid'] = True


def doom_state(T, f, front_fn, frac=0.55, gone=False):
    st = []
    for b in T.B:
        if b.get('hid'): st.append((b['h'] + 60, 0, 0, 0)); continue
        if gone:
            if b['doom'] < frac: st.append((b['h'] + 6, 0, 0, 0))
            else: st.append((r_off(b, 0.6), 0.08 * (b['doom'] - 0.5), 0, 0))
            continue
        if b['doom'] >= frac: st.append((0, 0, 0, 0)); continue
        tf = front_fn(b['y'])      # frame front passes this building
        if tf is None or f < tf + 4: st.append((0, 0, 0, 0)); continue
        u = min(1.0, (f - tf - 4) / (25 + 30 * b['doom']))
        u = u * u * (3 - 2 * u)
        st.append((u * (b['h'] * 0.85 + 3), u * (0.25 + 0.3 * b['doom']) * (1 if b['x'] > 0 else -1), 0, -u * 6))
    T.set_state(st)


def r_off(b, k): return k * (b['doom'] - 0.5) * 2


# ---- S01 hook: flood engulfs Kedarnath, temple stands ----
def sh_hook():
    global UPD
    R = env('storm', flood=True)
    T = R['town']
    mist_cards(30, (-450, 120), (-200, 200), 4.0, (70, 30), 0.5)
    wall_clouds()
    c = camera(26, (1, 60000))
    def fy(f): return 70 - 4.4 * (f - 1)            # front position
    def front_frame(y):
        if y > 70: return 0
        return 1 + (70 - y) / 4.4
    def upd(f):
        campath(c, f, [(1, (62, -200, 62), (0, 0, 10), 24), (125, (44, -150, 46), (0, 0, 11), 25)], ease_all=eio)
        flood_update(f, fy(f), 4.2, 0.0)
        doom_state(T, f, front_frame)
        clouds_update(f, 1.0)
        trk('temple', f, T_TOP); trk('tbase', f, (0, -12, 3)); trk('front', f, (0, fy(f), 4))
    UPD = upd


# ---- S02 temple standing in the torrent, low angle ----
def sh_stand():
    global UPD
    R = env('storm', flood=True, flood_kw=dict(x0=-160, x1=160, y0=-260, y1=400, st=1.25))
    T = R['town']
    mist_cards(26, (-160, 120), (-120, 120), 3.0, (40, 18), 0.5, seed=6)
    wall_clouds()
    c = camera(22, (0.5, 60000))
    hide_near(T, [(-44, -78), (-37, -72), (-30, -66)], 22)
    def upd(f):
        campath(c, f, [(1, (-44, -78, 7.5), (0, -2, 15), 21), (90, (-30, -66, 8.5), (0, 0, 16), 23)], ease_all=eio, clearance=1.5)
        flood_update(f + 300, -2000, 2.6, 0.0)
        doom_state(T, 400, lambda y: 0)
        clouds_update(f, 1.0)
        trk('temple', f, T_TOP); trk('tbase', f, (0, -12, 3))
    UPD = upd


# ---- S03 fly up the valley to Chorabari lake (pre-breach) ----
def sh_lake():
    global UPD
    R = env('storm', flood=False, rocks_floor=True)
    lk = build_lake(386.0); build_dam()
    wall_clouds(9, 34)
    low_clouds(16, (-500, 500), (2300, 4200), (650, 1100), (900, 500), 0.8, 5)
    c = camera(24, (1, 80000))
    def upd(f):
        campath(c, f, [(1, (40, -160, 95), (0, 300, 20), 22), (55, (10, 500, 160), (-30, 1300, 220), 22),
                       (160, (40, 1800, 455), (-70, 2040, 386), 27)], ease_all=eio, clearance=25)
        lv = 386.0 + 7.0 * eio((f - 60) / 95.0)
        lk.location.z = lv
        clouds_update(f, 1.0)
        trk('temple', f, T_TOP); trk('lake', f, (LK['x'], LK['y'], lv)); trk('lakeN', f, (LK['x'], LK['y'] + 60, lv))
        trk('dam', f, (-45, 1957, 397)); trk('lvl', f, (LK['x'] + 110, LK['y'] - 40, lv))
    UPD = upd


# ---- S05 breach: moraine fails, lake drains ----
def sh_breach():
    global UPD
    R = env('storm', town=False, temple=False, flood=True, flood_kw=dict(x0=-260, x1=200, y0=1150, y1=1990, st=2.0), rocks_floor=True)
    lk = build_lake(393.0); build_dam()
    wall_clouds(10, 30)
    low_clouds(14, (-500, 500), (2200, 4000), (600, 1000), (900, 500), 0.85, 6)
    mist_cards(8, (1820, 1950), (-160, 80), 6.0, (70, 34), 0.4, seed=12)
    c = camera(24, (1, 80000))
    def upd(f):
        loc, _ = campath(c, f, [(1, (175, 1770, 565), (-50, 1965, 392), 24), (117, (160, 1760, 545), (-50, 1950, 386), 23)], ease_all=eio, clearance=25)
        br = eo((f - 14) / 45.0)
        dam_update(br)
        lv = 393.0 - 19.0 * ease((f - 22) / 95.0)
        lk.location.z = lv
        fy = 1975 - 7.5 * max(0, f - 16)
        flood_update(f, fy, 6.5 * min(1, max(0, (f - 14) / 20.0)) + 0.01, 0.0, wave=1.6, top_y=1985)
        cam_shake(c, f, 0.5 * clamp((f - 14) / 10) * clamp((70 - f) / 30))
        clouds_update(f, 1.0)
        trk('notch', f, (-45, 1958, 396)); trk('lake', f, (LK['x'], LK['y'], lv)); trk('front', f, (-45, fy, floor_base(fy) + 5))
    UPD = upd


def cam_shake(c, f, amp, seed=3):
    c.location += shake(f, amp, seed, 0.9)


# ---- S06 torrent with boulders racing down the valley ----
def sh_torrent():
    global UPD
    R = env('storm', town=False, temple=False, flood=True, flood_kw=dict(x0=-260, x1=200, y0=500, y1=1990, st=2.0), rocks_floor=True)
    wall_clouds(11, 30)
    mist_cards(20, (700, 1800), (-150, 80), 7.0, (80, 36), 0.55, seed=13)
    RK = load_rocks()
    bould = []
    r = random.Random(4)
    for i in range(9):
        src = RK[1 + i % 4]; b = src.copy(); b.data = src.data; link(b)
        s = r.uniform(6.0, 12.0) / max(src.dimensions); b.scale = (s, s, s)
        bould.append((b, r.uniform(-45, 25), r.uniform(-30, 30), r.uniform(0.6, 1.4), r.uniform(0, 6)))
    c = camera(22, (1, 80000))
    def fyf(f): return 1720 - 8.0 * f
    SPR = []
    sm = [cloud_mat(f'spray{i}', 0.7, (0.55, 0.52, 0.48), 0.25, seed=i * 5.0) for i in range(3)]
    for k in range(12):
        sp = plane('spray', r.uniform(60, 110), r.uniform(25, 45)); sp.rotation_euler = (math.radians(80), 0, r.uniform(-0.3, 0.3)); set_mat(sp, sm[k % 3])
        sp.visible_shadow = False; sp['bx'] = r.uniform(-140, 80); sp['by'] = r.uniform(5, 40); sp['bz'] = r.uniform(6, 16); SPR.append(sp)
    def upd(f):
        fy0 = fyf(f)
        cy = fy0 - 170 - 0.5 * f
        campath(c, f, [(f, (95, cy, floor_base(cy) + 75 - 0.2 * f), (-25, fy0 + 120, floor_base(fy0 + 120) + 6), 26)], clearance=20)
        for k, sp in enumerate(SPR): sp.location = (sp['bx'], fy0 + sp['by'], floor_base(fy0 + sp['by']) + sp['bz'])
        fy = fyf(f)
        flood_update(f, fy, 8.0, 0.0, wave=2.2, bulge_h=5.0)
        for (b, xo, yo, sp, ph) in bould:
            y = fy + 18 + yo + (f * 0.0)
            x = -35 + xo * 0.6 + 12 * math.sin(y / 60 + ph)
            b.location = (x, y, floor_base(y) + 6.5 + math.sin(f * 0.3 + ph) * 1.2)
            b.rotation_euler = (f * 0.18 * sp + ph, ph, f * 0.05)
        cam_shake(c, f, 0.35)
        clouds_update(f, 1.0)
        trk('front', f, (-35, fy + 10, floor_base(fy) + 6))
    UPD = upd


# ---- S07 the boulder arrives and stops behind the temple ----
def sh_boulder():
    global UPD
    R = env('storm', flood=True, flood_kw=dict(x0=-150, x1=150, y0=-200, y1=420, st=1.25))
    T = R['town']
    B = bhim_shila((0, 300, 0))
    mist_cards(20, (-120, 260), (-110, 110), 3.0, (40, 18), 0.45, seed=7)
    wall_clouds()
    c = camera(26, (0.5, 60000))
    hide_near(T, [(40, 120), (38, 90), (36, 66), (30, 52)], 26)
    P0 = Vector((-12, 175, 0)); P1 = Vector((B_POS[0], B_POS[1], 0))
    def bpos(f):
        u = eo(clamp((f - 1) / 120.0))
        p = P0.lerp(P1, u)
        p.x += 6 * math.sin(u * 5.0) * (1 - u)
        return p, u
    def upd(f):
        p, u = bpos(f)
        bt = Vector((p.x, p.y, hgt(p.x, p.y) + 2.5)).lerp(Vector((0, 17, 4)), ease(clamp((f - 120) / 70.0)))
        loc = hermite_path([(1, (40, 120, 15)), (110, (36, 66, 13)), (200, (30, 52, 11))], 1 + 199 * eio((f - 1) / 199.0))
        c.data.lens = 24 + 2 * clamp((f - 110) / 90.0); look(c, loc, bt)
        z = hgt(p.x, p.y) - 0.2 + (1 - u) * 1.2 * abs(math.sin(f * 0.25))
        B.location = (p.x, p.y, z)
        roll = (1 - u) ** 1.2 * 9.0
        B.rotation_euler = (roll * (1 - u), 0.15 * math.sin(f * 0.2) * (1 - u), (1 - u) * 1.2)
        sp = ease(clamp((f - 105) / 50.0))
        flood_update(f + 600, -2000, 1.5, sp)
        doom_state(T, 400, lambda y: 0)
        clouds_update(f, 1.0)
        trk('boulder', f, (p.x, p.y, z + 4.6)); trk('bfront', f, (p.x, p.y - 3.0, z + 1.5)); trk('trear', f, T_REAR)
        trk('bL', f, (p.x - 4.5, p.y, z + 2)); trk('bR', f, (p.x + 4.5, p.y, z + 2)); trk('temple', f, T_TOP)
    UPD = upd


# ---- S08 top-down: flow splits around the rock ----
def streamlines():
    lines = []
    for x0 in np.linspace(-34, 34, 14):
        if abs(x0) < 1.0: x0 = 1.2 if x0 >= 0 else -1.2
        x, y = float(x0), 70.0; pts = []
        for k in range(120):
            zeta = (-y) + 1j * x; dw = 1.0 + 0j
            for (ox, oy, R) in OB_B:
                z0 = (-oy) + 1j * ox; dz = zeta - z0; dw -= R * R / dz ** 2
            vs, vn = dw.real, -dw.imag
            vx, vy = vn, -vs
            n = math.hypot(vx, vy) + 1e-6
            x += vx / n * 1.2; y += vy / n * 1.2
            pts.append((x, y))
            if y < -60: break
        lines.append(pts[::2])
    return lines


def sh_split():
    global UPD
    R = env('storm', flood=True, flood_kw=dict(x0=-120, x1=120, y0=-160, y1=200, st=1.0))
    T = R['town']
    B = bhim_shila((B_POS[0], B_POS[1], hgt(*B_POS) - 0.2))
    mist_cards(10, (-120, 160), (-90, 90), 3.0, (30, 14), 0.35, seed=8)
    c = camera(30, (0.5, 60000))
    SL = streamlines()
    def upd(f):
        a = math.radians(-8 + 10 * eio(f / 180.0))
        loc = Vector((0 + 40 * math.sin(a), 6 - 30 * math.cos(a) * 0.3, 150 - 18 * eio(f / 180.0)))
        look(c, loc, (0, 4, 0))
        c.rotation_euler.rotate_axis('Z', a)
        flood_update(f + 900, -2000, 1.5, 1.0)
        doom_state(T, 400, lambda y: 0)
        clouds_update(f, 1.0)
        trk('boulder', f, (B_POS[0], B_POS[1], 4.5)); trk('temple', f, T_TOP); trk('tbase', f, (0, 0, 3))
        for i, ln in enumerate(SL):
            for k, (x, y) in enumerate(ln):
                trk(f'sl{i}_{k}', f, (x, y, floor_base(y) + 3.6))
    UPD = upd


# ---- S10 400 years under ice ----
def sh_ice():
    global UPD
    R = env('ice', town=False, flood=False)
    bpy.data.objects['plinth'].hide_render = True
    ice = build_ice()
    if os.environ.get('ICECL'): low_clouds(10, (-600, 600), (-800, 2600), (650, 1000), (900, 500), 0.35, 9, col=(0.95, 0.96, 0.98))
    c = camera(24, (1, 80000))
    def upd(f):
        campath(c, f, [(1, (150, -260, 95), (0, 30, 18), 24), (200, (60, -190, 70), (0, 10, 16), 26)], ease_all=eio, clearance=10)
        u = ease(clamp((f - 60) / 130.0))
        ice_update(-200 + 1500 * u)
        set_val('snowz', -300 + 1100 * ease(clamp((f - 120) / 80.0)))
        clouds_update(f, 1.0)
        trk('temple', f, T_TOP); trk('icetop', f, (0, 0, 70))
    UPD = upd


# ---- S11 aftermath ----
def sh_after():
    global UPD
    R = env('grey', flood=False, rocks_town=True)
    T = R['town']
    B = bhim_shila((B_POS[0], B_POS[1], hgt(*B_POS) - 0.2))
    set_val('mud', 1.0)
    doom_state(T, 0, None, gone=True)
    wall_clouds(12, 24)
    HL = build_heli()
    c = camera(28, (0.5, 60000))
    def upd(f):
        campath(c, f, [(1, (80, -175, 38), (0, 0, 8), 28), (65, (72, -160, 34), (0, 2, 8), 29)], ease_all=eio, clearance=4)
        u = f / 65.0
        hp = (-2 + 54 * u, -86 + 28 * u, 41 + 4 * u)
        heli_pose(*HL, f, hp, math.atan2(28, 54) + math.pi / 2, 0.08, 0.05)
        trk('heli', f, (hp[0], hp[1], hp[2] + 4))
        clouds_update(f, 0.6)
        trk('temple', f, T_TOP); trk('boulder', f, (B_POS[0], B_POS[1], 4.5))
    UPD = upd


# ---- S12 today: three-tier protection walls ----
def sh_walls():
    global UPD
    R = env('sun', town_mode='today', flood=False)
    B = bhim_shila((B_POS[0], B_POS[1], hgt(*B_POS) - 0.2), tilak=True)
    W = build_walls()
    c = camera(24, (1, 80000))
    def upd(f):
        campath(c, f, [(1, (40, -330, 230), (0, -70, 0), 24), (82, (30, -300, 215), (0, -70, 0), 25)], ease_all=eio, clearance=10)
        trk('temple', f, T_TOP)
        for k, (o, pts) in enumerate(W):
            P = pts[len(pts) // 2]
            trk(f'w{k}', f, (P[0], P[1], P[2] + 3))
            trk(f'w{k}a', f, pts[2]); trk(f'w{k}b', f, pts[-3])
    UPD = upd


# ---- S13 Bhim Shila today -> loop to opening aerial ----
def sh_shila():
    global UPD
    R = env('sun', town_mode='today', flood=False)
    B = bhim_shila((B_POS[0], B_POS[1], hgt(*B_POS) - 0.2), tilak=True)
    # tilak on the south face (towards the temple / devotees)
    nt_ = bpy.data.materials['rocktilak'].node_tree
    d = B.data; co = np.zeros(len(d.vertices) * 3, np.float32); d.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    dl = B.rotation_euler.to_matrix().inverted() @ Vector((-1, -0.5, 0.1))
    zr = co[:, 2].max(); band = (co[:, 2] > 0.35 * zr) & (co[:, 2] < 0.6 * zr)
    cand = co[band]; k = int(np.argmax(cand @ np.array(dl, np.float32)))
    nt_.nodes['tilakc'].inputs[1].default_value = tuple(float(v) for v in cand[k])
    nt_.nodes['tilakr'].outputs[0].default_value = 0.08 * float(max(np.ptp(co[:, 0]), np.ptp(co[:, 1])))
    c = camera(30, (0.3, 80000))
    def upd(f):
        campath(c, f, [(1, (-16, 19, 2.2), (0, 23, 2.4), 30), (75, (-24, 12, 5.5), (0, 21, 3.5), 28), (105, (-50, -25, 42), (0, 0, 10), 24),
                       (130, (62, -200, 62), (0, 0, 10), 24)], ease_all=None, clearance=1.2)
        trk('boulder', f, (B_POS[0], B_POS[1] - 2.5, 3.2)); trk('temple', f, T_TOP)
    UPD = upd


BUILD = {'S01': sh_hook, 'S02': sh_stand, 'S03': sh_lake, 'S05': sh_breach, 'S06': sh_torrent, 'S07': sh_boulder,
         'S08': sh_split, 'S10': sh_ice, 'S11': sh_after, 'S12': sh_walls, 'S13': sh_shila}

# ---------------- reel56 schematic / studio shots ----------------
def studio_world(col=(0.012, 0.016, 0.024), strength=1.0):
    w = bpy.data.worlds.new('W'); S.world = w; w.use_nodes = True
    bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (*col, 1); bg.inputs[1].default_value = strength
    return w


def area_light(loc, tgt, energy, size=4.0, col=(1, 1, 1)):
    l = bpy.data.lights.new('A', 'AREA'); l.energy = energy; l.size = size; l.color = col
    o = link(bpy.data.objects.new('A', l)); o.location = loc
    o.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return o


def glow_mat(name, col, strength=3.0):
    m, nt = mat_new(name)
    e = nt.new('ShaderNodeEmission', i_Strength=strength); e.inputs[0].default_value = (*col, 1)
    e.name = 'em'
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(e, o)
    return m


def box(name, sx, sy, sz, loc=(0, 0, 0), mat=None, bevel=0.0):
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0); bm.to_mesh(me); bm.free()
    me.transform(Matrix.Diagonal((sx, sy, sz, 1)))
    o = link(bpy.data.objects.new(name, me)); o.location = loc
    if mat: set_mat(o, mat)
    if bevel:
        b = o.modifiers.new('bv', 'BEVEL'); b.width = bevel; b.segments = 2
    return o


# ---- S04 cross-section: lake held back by a loose moraine wall ----
def sh_moraine():
    global UPD
    CLAMP[0] = False
    HK[0] = 0.0; HAZE[0] = (0, 0, 0)
    studio_world((0.62, 0.7, 0.8), 1.0)
    area_light((-30, -60, 70), (10, 0, 5), 45000, 40, (1.0, 0.97, 0.92))
    area_light((80, -30, 30), (10, 0, 5), 15000, 30, (1.0, 0.85, 0.7))
    fl = principled_mat('sfloor', (0.72, 0.76, 0.82), 0.8); plane('sfloor', 3000, 3000, (0, 0, -12.05), 0); set_mat(bpy.data.objects['sfloor'], fl)
    # bedrock slab (cut section)
    rockm = principled_mat('bed', (0.34, 0.33, 0.32), 0.9)
    box('bed', 220, 40, 12, (0, 0, -6), rockm)
    # moraine trapezoid body
    morm = moraine_mat()
    V = [(0, -20, 0), (60, -20, 0), (36, -20, 30), (12, -20, 30), (0, 20, 0), (60, 20, 0), (36, 20, 30), (12, 20, 30)]
    Fc = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    dam = mesh_np('dam', V, Fc, morm)
    ss = subsurf(dam, 2); dam.modifiers[-1].subdivision_type = 'SIMPLE'
    dsp = dam.modifiers.new('d', 'DISPLACE'); tx = bpy.data.textures.new('dt', 'CLOUDS'); tx.noise_scale = 3.0; dsp.texture = tx; dsp.strength = 1.6
    # boulders on/in the moraine section
    R = load_rocks()
    r = random.Random(3)
    for i in range(70):
        src = R[1 + i % 4]; b = src.copy(); b.data = src.data; link(b)
        zz = r.uniform(0.5, 28); half = 30 - zz * 0.8
        x = 30 + r.uniform(-half, half)
        s = r.uniform(0.8, 3.2) / max(src.dimensions); b.scale = (s, s, s)
        b.location = (x, -20 - r.uniform(-0.5, 1.2), zz); b.rotation_euler = (r.uniform(0, 6), r.uniform(0, 6), r.uniform(0, 6))
    # lake water block (left of dam)
    wm, nt = mat_new('swater')
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.05, i_IOR=1.33)
    p.inputs['Base Color'].default_value = (0.1, 0.45, 0.55, 1); p.inputs['Transmission Weight'].default_value = 0.5
    e = nt.new('ShaderNodeEmission', i_Strength=0.35); e.inputs[0].default_value = (0.1, 0.5, 0.6, 1)
    ad = nt.new('ShaderNodeAddShader'); nt.ln(p, ad, 0, 0); nt.ln(e, ad, 0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(ad, o)
    water = mesh_np('water', [(0,0,0)]*8, Fc, wm)
    # glacier on the far left
    icem = ice_mat()
    ice = box('glacier', 60, 40, 46, (-95, 0, 23), icem, 2.0)
    # wedge-shaped water: verts follow the dam's upstream slope
    c = camera(30, (1, 5000))
    def set_water(level):
        xr = level / 30.0 * 12.0
        Vw = [(-65, -19.7, 0), (0, -19.7, 0), (xr, -19.7, level), (-65, -19.7, level), (-65, 19.7, 0), (0, 19.7, 0), (xr, 19.7, level), (-65, 19.7, level)]
        water.data.vertices.foreach_set('co', np.array(Vw, np.float32).ravel()); water.data.update()
    def upd(f):
        look(c, (85 - 8 * eio(f / 93), -150 + 12 * eio(f / 93), 62), (-8, 0, 10))
        lv = 16 + 9 * eio((f - 10) / 60.0)
        set_water(lv)
        trk('dam', f, (30, -20, 31)); trk('damface', f, (6, -20, 12)); trk('lvl', f, (-30, -20, lv)); trk('lvl0', f, (-30, -20, 16))
        trk('ice', f, (-95, -20, 47)); trk('seep', f, (40, -20, 4)); trk('bed', f, (60, -20, -3))
    UPD = upd


# ---- S09 why the temple itself held: 1 m walls, interlocked blocks, iron clamps ----
def sh_wall():
    global UPD
    CLAMP[0] = False
    HK[0] = 0.0; HAZE[0] = (0, 0, 0)
    studio_world((0.62, 0.7, 0.8), 0.5)
    area_light((-6, -8, 9), (0, 0, 1.2), 1500, 6, (1.0, 0.97, 0.92))
    area_light((7, -3, 4), (0, 0, 1.2), 700, 4, (1.0, 0.8, 0.6))
    area_light((0, 8, 6), (0, 0, 1.2), 500, 6, (0.8, 0.88, 1.0))
    sm = stone_mat('wstone', (0.5, 0.47, 0.42), (9.0, 9.0), 0.65)
    BL = []
    L, Hh, D = 1.3, 0.55, 0.5
    for row in range(4):
        off = (L / 2) if row % 2 else 0
        for k in range(-2, 3):
            for side in (0, 1):
                x = k * L + off; y = (side - 0.5) * D; z = row * Hh + Hh / 2
                b = box(f'blk{row}{k}{side}', L - 0.02, D - 0.02, Hh - 0.02, (x, y, z), sm, 0.015)
                b['home'] = (x, y, z); b['row'] = row; BL.append(b)
    # iron clamps (I/dovetail) on top of course 3 joints, glowing when revealed
    cm, nt = mat_new('iron')
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.35, i_Metallic=1.0); p.inputs['Base Color'].default_value = (0.25, 0.22, 0.2, 1)
    e = nt.new('ShaderNodeEmission', i_Strength=0.0); e.inputs[0].default_value = (1.0, 0.42, 0.08, 1); e.name = 'em'
    ad = nt.new('ShaderNodeAddShader'); nt.ln(p, ad, 0, 0); nt.ln(e, ad, 0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(ad, o)
    CL = []
    top = 3 * Hh
    for k in range(-2, 2):
        for side in (0, 1):
            x = k * L + L / 2 + L / 2 * 0; y = (side - 0.5) * D
            x = (k + 0.5) * L + (L / 2)
            parts = [box('cl', 0.36, 0.06, 0.04, (x, y, top), cm), box('cl', 0.05, 0.16, 0.04, (x - 0.18, y, top), cm), box('cl', 0.05, 0.16, 0.04, (x + 0.18, y, top), cm)]
            for pp in parts: pp['home'] = tuple(pp.location); CL.append(pp)
    # ground
    gm = principled_mat('gnd', (0.72, 0.76, 0.82), 0.85)
    plane('gnd', 400, 400, (0, 0, 0), 0); set_mat(bpy.data.objects['gnd'], gm)
    c = camera(32, (0.05, 500))
    def upd(f):
        a = math.radians(-35 + 25 * eio(f / 178.0))
        dist = 10.5 - 1.5 * eio(f / 178.0)
        loc = Vector((math.sin(a) * dist, -math.cos(a) * dist, 2.9 + 0.6 * eio(f / 178)))
        look(c, loc, (0.4, 0, 1.0))
        lift = eio(clamp((f - 30) / 40.0)) * (1 - eio(clamp((f - 120) / 35.0)))
        for b in BL:
            hx, hy, hz = b['home']
            if b['row'] == 3: b.location = (hx, hy, hz + 0.9 * lift)
            elif b['row'] == 2: b.location = (hx, hy + (0.12 if hy > 0 else -0.12) * lift, hz + 0.25 * lift)
        for pp in CL:
            hx, hy, hz = pp['home']; pp.location = (hx, hy, hz + 0.45 * lift)
        bpy.data.materials['iron'].node_tree.nodes['em'].inputs['Strength'].default_value = 6.0 * lift
        trk('wall', f, (-2.6, -0.25, 1.1)); trk('thick0', f, (-3.3, -0.25, 2.25)); trk('thick1', f, (-3.3, 0.25, 2.25))
        trk('clamp', f, (0.65 * 1 + 0.65, -0.25, top + 0.45 * lift)); trk('blk', f, (-1.3, -0.25, 0.8)); trk('topc', f, (0, -0.25, 2.2 + 0.9 * lift))
    UPD = upd


BUILD.update({'S04': sh_moraine, 'S09': sh_wall})

# ================= v2: bright clean daylight + Sketchfab assets =================
SF = f'{A}/sf/clean'


def _fix_imported_mats(objs, metal0=True, bright=1.0):
    done = set()
    for o in objs:
        if o.type != 'MESH': continue
        for m in o.data.materials:
            if m is None or m.name in done: continue
            done.add(m.name)
            m.blend_method = 'OPAQUE'
            try: m.surface_render_method = 'DITHERED'
            except Exception: pass
            nt = m.node_tree; p = nt.nodes.get('Principled BSDF')
            if p is None: continue
            for l in list(p.inputs['Alpha'].links): nt.links.remove(l)
            p.inputs['Alpha'].default_value = 1.0
            if metal0:
                for l in list(p.inputs['Metallic'].links): nt.links.remove(l)
                p.inputs['Metallic'].default_value = 0.0
            if bright != 1.0 and p.inputs['Base Color'].links:
                src = p.inputs['Base Color'].links[0].from_socket
                hs = nt.nodes.new('ShaderNodeHueSaturation'); hs.inputs['Value'].default_value = bright; hs.inputs['Saturation'].default_value = 1.08
                nt.links.new(src, hs.inputs['Color']); nt.links.new(hs.outputs[0], p.inputs['Base Color'])
            add_haze(m, HAZE[0], HK[0], 1.0)


def import_glb(fn):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f'{SF}/{fn}.glb')
    objs = [o for o in bpy.data.objects if o not in before]
    for o in objs:
        if o.parent: o.parent = None
    return objs


# ---------- sky ----------
def weather(kind):
    HSTR[0] = float(os.environ.get('V2H', '1.7'))
    if kind in ('storm', 'grey'):
        HK[0] = 0.00012; HAZE[0] = (0.8, 0.86, 0.94)
    elif kind == 'ice':
        HK[0] = 0.00007; HAZE[0] = (0.82, 0.88, 0.96)
    else:
        HK[0] = 0.00010; HAZE[0] = (0.78, 0.85, 0.95)


def sky_bright(elev=40.0, rot=200.0, sky=1.0, sun_str=4.0, sun_col=(1.0, 0.95, 0.88), expo=-0.6):
    w, so = sky_sun(elev, rot, sky, sun_str, sun_col, dust=0.5, air=1.0)
    so.data.angle = math.radians(2.5)
    S.view_settings.exposure = expo + float(os.environ.get('EXPO', '0'))
    return w, so


def env(kind='storm', town=True, town_mode='2013', temple=True, flood=False, flood_kw=None, outer=True, clouds=True, rocks_floor=False, rocks_town=False):
    weather(kind)
    E = float(os.environ.get('V2E', '-1.7'))
    if kind == 'storm': sky_bright(36, 200, SKYK[0], 3.2, (1.0, 0.96, 0.9), E)
    elif kind == 'grey': sky_bright(40, 210, SKYK[0], 3.3, (1.0, 0.95, 0.88), E)
    elif kind == 'ice': sky_bright(34, 160, SKYK[0], 3.2, (1.0, 0.97, 0.93), E - 1.0)
    else: sky_bright(38, 215, SKYK[0], 3.4, (1.0, 0.93, 0.84), E)
    ter = build_terrain(outer=outer, town=True)
    R = {'ter': ter}
    if rocks_floor or rocks_town:
        for ob, on in ((ter, rocks_floor), (bpy.data.objects.get('town'), rocks_town)):
            if ob is None or not on: continue
            me = ob.data; n = len(me.vertices)
            co = np.zeros(n * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
            fb = np.array([floor_base(y) for y in co[:, 1]], np.float32)
            d = np.clip(1 - np.abs(co[:, 2] - fb) / 12.0, 0, 1)
            if ob is ter: d *= np.clip((co[:, 1] - 300) / 200, 0, 1) * np.clip((1930 - co[:, 1]) / 40, 0, 1)
            else: d *= (np.abs(co[:, 0]) > 30) | (co[:, 1] > 45) | (co[:, 1] < -50)
            at = me.attributes.new('rk', 'FLOAT', 'POINT'); at.data.foreach_set('value', d.astype(np.float32))
            scatter_rocks(ob, 'rk', 0.0045 if ob is ter else 0.007, (0.5, 1.9) if ob is ter else (0.4, 1.4), name='rs' + ob.name)
    if temple: R['temple'] = build_temple()
    if town: R['town'] = build_town(5, town_mode)
    if flood: R['flood'] = build_flood(obst_a=OB_A, obst_b=OB_B, **(flood_kw or {}))
    set_val('wet', 0.12 if kind == 'storm' else 0.0)
    if kind == 'ice': set_val('snowz', -300.0)
    return R


SKYK = [float(os.environ.get('V2S', '0.4'))]


# ---------- Sketchfab houses in the town ----------
HOUSES = []


def load_houses():
    if HOUSES: return HOUSES
    for fn, br in (('h_uk', 1.15), ('h_desi', 1.1), ('h_nepal', 1.05)):
        objs = import_glb(fn)
        ms = [o for o in objs if o.type == 'MESH']
        _fix_imported_mats(ms, True, br)
        o = ms[0]
        for x in objs:
            if x is not o: bpy.data.objects.remove(x, do_unlink=True)
        o.location = (0, 0, -9000); o.hide_render = True; o.hide_viewport = True
        HOUSES.append((o.data, Vector(o.dimensions)))
    return HOUSES


class Town2(Town):
    def __init__(self, B, wmat, rmat):
        H = load_houses()
        r = random.Random(77)
        self.inst = {}
        for i, b in enumerate(B):
            if not ((b['gable'] and r.random() < 0.85) or r.random() < 0.4): continue
            k = r.choice([0, 0, 1, 2])
            me, dm = H[k]
            rot90 = (b['w'] >= b['d']) != (dm.x >= dm.y)
            mx, my = (dm.y, dm.x) if rot90 else (dm.x, dm.y)
            s = math.sqrt(b['w'] * b['d'] / (mx * my))
            sx = min(max(b['w'] / mx, s * 0.82), s * 1.22); sy = min(max(b['d'] / my, s * 0.82), s * 1.22)
            sz = min(max((b['h'] + 2.5) / dm.z, s * 0.85), s * 1.35)
            ob = bpy.data.objects.new(f'house{i}', me); link(ob)
            flip = r.choice([0, math.pi])
            self.inst[i] = (ob, (sx, sy, sz) if not rot90 else (sy, sx, sz), (math.pi / 2 if rot90 else 0.0) + flip)
        Town.__init__(self, B, wmat, rmat)

    def set_state(self, st):
        st = list(st) if st is not None else [(0, 0, 0, 0)] * len(self.B)
        st2 = list(st)
        for i in self.inst: st2[i] = (500.0, 0, 0, 0)
        Town.set_state(self, st2)
        for i, (ob, sc, rz) in self.inst.items():
            b = self.B[i]
            sink, tilt, dx, dy = st[i]
            M = (Matrix.Translation((b['x'] + dx, b['y'] + dy, b['z'] - sink - 0.35)) @ Matrix.Rotation(b['rot'], 4, 'Z') @
                 Matrix.Rotation(tilt, 4, 'X') @ Matrix.Rotation(rz, 4, 'Z') @ Matrix.Diagonal((*sc, 1.0)))
            ob.matrix_world = M
            ob.hide_render = sink > b['h'] + 5


def build_town(seed=5, mode='2013'):
    MATS['plaster'] = wall_mat(); MATS['tin'] = roof_mat()
    B = gen_buildings(seed, mode)
    return Town2(B, MATS['plaster'], MATS['tin'])


# ---------- Sketchfab photoscan boulders ----------
def cliff_mat(name='cliff', tilak=False):
    m, nt = mat_new(name)
    T = f'{A}/sf/cliffrock/textures/CliffRock_0006_120kHigh_Material_'
    uv = nt.new('ShaderNodeUVMap')
    bc = nt.new('ShaderNodeTexImage'); bc.image = img(T + 'baseColor.jpeg'); nt.ln(uv, bc)
    nm_i = nt.new('ShaderNodeTexImage'); nm_i.image = img(T + 'normal.jpeg', nc=True); nt.ln(uv, nm_i)
    nmap = nt.new('ShaderNodeNormalMap', i_Strength=1.0); nt.l.new(nm_i.outputs['Color'], nmap.inputs['Color'])
    hsv = nt.new('ShaderNodeHueSaturation', i_Saturation=0.75, i_Value=1.45); nt.l.new(bc.outputs['Color'], hsv.inputs['Color'])
    col = hsv.outputs[0]
    col = mixc(nt, 1.0, col, (1.0, 0.97, 0.92), 'MULTIPLY')
    if tilak:
        tc = nt.new('ShaderNodeTexCoord')
        d = nt.new('ShaderNodeVectorMath', operation='DISTANCE'); nt.l.new(tc.outputs['Object'], d.inputs[0])
        d.inputs[1].default_value = (0.0, -2.2, 1.6); d.name = 'tilakc'
        rr = valnode(nt, 'tilakr', 0.3)
        nn = noise_node(nt, tc.outputs['Object'], 6.0, 4)
        dd = mth(nt, 'ADD', mth(nt, 'DIVIDE', d.outputs['Value'], rr), mth(nt, 'MULTIPLY', nn.outputs['Fac'], 1.3))
        msk = mrange(nt, dd, 1.2, 1.0)
        tv = valnode(nt, 'tilak', 1.0)
        msk = mth(nt, 'MULTIPLY', msk, tv)
        col = mixc(nt, mth(nt, 'MULTIPLY', msk, 0.9), col, (0.62, 0.04, 0.012))
        msk2 = mth(nt, 'MULTIPLY', mrange(nt, dd, 1.75, 1.55), mth(nt, 'SUBTRACT', 1.0, mrange(nt, dd, 1.35, 1.25)))
        col = mixc(nt, mth(nt, 'MULTIPLY', msk2, mth(nt, 'MULTIPLY', tv, 0.75)), col, (0.85, 0.42, 0.04))
    wv = valnode(nt, 'wet', 0.0)
    col = mixc(nt, wv, col, mixc(nt, 1.0, col, (0.6, 0.6, 0.6), 'MULTIPLY'))
    bsdf = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.82); nt.l.new(col, bsdf.inputs['Base Color'])
    nt.l.new(mrange(nt, wv, 0, 1, 0.82, 0.35), bsdf.inputs['Roughness'])
    nt.l.new(nmap.outputs[0], bsdf.inputs['Normal'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(bsdf, o)
    add_haze(m, HAZE[0], HK[0], 1.0)
    return m


def load_rocks():
    if ROCKS: return ROCKS
    MATS['rock'] = cliff_mat()
    hi = import_glb('cliff_hi'); hi = [o for o in hi if o.type == 'MESH'][0]
    lo = import_glb('cliff_lo'); lo = [o for o in lo if o.type == 'MESH'][0]
    for o in (hi, lo):
        o.data.materials.clear(); o.data.materials.append(MATS['rock'])
        o.data.polygons.foreach_set('use_smooth', np.ones(len(o.data.polygons), bool))
    ROCKS[0] = hi
    rs = np.random.RandomState(5)
    for i in range(1, 6):
        me = lo.data.copy()
        V = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3)
        a = rs.uniform(0, 6.28); b = rs.uniform(-0.5, 0.5) if i > 2 else 0.0
        Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]], np.float32)
        Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]], np.float32)
        V = V @ (Rx @ Rz).T * np.array([rs.uniform(0.85, 1.15), rs.uniform(0.85, 1.15), rs.uniform(0.7, 1.05)], np.float32)
        V[:, 2] -= np.percentile(V[:, 2], 4)
        me.vertices.foreach_set('co', V.ravel()); me.update()
        o = bpy.data.objects.new(f'rock{i}', me); link(o); ROCKS[i] = o
    bpy.data.objects.remove(lo, do_unlink=True)
    for i, p in ROCKS.items(): p.location = (0, 0, -5000 - i * 20)
    return ROCKS


def rock_mat(name='rockscan', tint=(1, 1, 1), tilak=False):
    return cliff_mat(name, tilak)


# ---------- helicopter (rescue airlift) ----------
def build_heli(scale=1.0):
    objs = import_glb('heli')
    ms = [o for o in objs if o.type == 'MESH']
    _fix_imported_mats(ms, False, 1.0)
    root = bpy.data.objects.new('heli_root', None); link(root)
    parts = {}
    for o in ms:
        o.parent = root
        parts[o.name.split('.')[0]] = o
    rot = parts.get('heli_rotor'); tail = parts.get('heli_tail')
    # pivot rotors about their hub centres
    for p in (rot, tail):
        if p is None: continue
        me = p.data; V = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3)
        c = np.median(V, 0)
        if p is rot: c[2] = V[:, 2].min()
        me.vertices.foreach_set('co', (V - c).ravel()); me.update(); p.location = Vector(c.tolist())
    root.scale = (scale,) * 3
    return root, rot, tail


def heli_pose(root, rot, tail, f, loc, yaw, pitch=0.0, roll=0.0):
    root.location = loc
    root.rotation_euler = (pitch, roll, yaw)
    if rot: rot.rotation_euler = (0, 0, f * 1.9)
    if tail: tail.rotation_euler = (f * 2.7, 0, 0)
BUILD[SID]()
for _m in bpy.data.materials:
    try: _m.cycles.emission_sampling = 'NONE'
    except Exception: pass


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
