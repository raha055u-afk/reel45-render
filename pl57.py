import bpy, sys, os, math, json, random
import numpy as np
from mathutils import Vector, Euler, Matrix, Quaternion

argv = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = argv[0], argv[1], float(argv[2]), int(argv[3])
FRAME = int(argv[4]) if len(argv) > 4 else None
A = os.environ.get('ASSETS', '/home/user/reel55/assets')
OUT = os.environ.get('OUT', '/home/user/reel55/st')
LOW = bool(os.environ.get('LOWMEM'))
SHOTS = {'S01': (0, 109), 'S02': (109, 264), 'S03': (264, 355), 'S04': (355, 506), 'S05': (506, 788),
         'S06': (788, 900), 'S07': (900, 1063), 'S08': (1063, 1250), 'S09': (1250, 1413), 'S10': (1413, 1655),
         'S11': (1655, 1744), 'S12': (1744, 1933), 'S13': (1933, 2040), 'S14': (2040, 2313)}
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

# ---------------- reel55 world: terrain, sky, clouds, Chenab bridge, train ----------------
import bmesh
from bpy_extras.object_utils import world_to_camera_view

UPD = None
TRACK = {}
RX, RY = S.render.resolution_x, S.render.resolution_y


def proj(p):
    bpy.context.view_layer.update()
    co = world_to_camera_view(S, S.camera, Vector(p))
    return [round(co.x * 1080, 1), round((1 - co.y) * 1920, 1), round(co.z, 3)]


def trk(key, f, p):
    TRACK.setdefault(key, {})[f] = proj(p)


def mesh_np(name, V, F, mat=None, attrs=None):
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
    o = link(bpy.data.objects.new(name, me))
    if mat: o.data.materials.append(mat)
    return o


def smooth(o):
    o.data.polygons.foreach_set('use_smooth', np.ones(len(o.data.polygons), bool))


# ---------- terrain ----------
TER = {}


def ter_grid(name):
    if name not in TER: TER[name] = np.load(f'{A}/terrain/{name}.npy')
    return TER[name]


def hgt(x, y):
    H = ter_grid('core_low'); n = H.shape[0]; half = 2000.0; st = 2 * half / (n - 1)
    fx = (x + half) / st; fy = (y + half) / st
    ix, iy = int(math.floor(fx)), int(math.floor(fy)); tx, ty = fx - ix, fy - iy
    ix = max(0, min(n - 2, ix)); iy = max(0, min(n - 2, iy))
    return float((H[iy, ix] * (1 - tx) + H[iy, ix + 1] * tx) * (1 - ty) + (H[iy + 1, ix] * (1 - tx) + H[iy + 1, ix + 1] * tx) * ty)


def grid_mesh(name, H, half, mat, hole=None, attrs_fn=None):
    n = H.shape[0]; v = np.linspace(-half, half, n, dtype=np.float32)
    X, Y = np.meshgrid(v, v)
    V = np.stack([X, Y, H], -1).reshape(-1, 3)
    i = np.arange(n - 1); I, J = np.meshgrid(i, i)
    a = (J * n + I).ravel(); F = np.stack([a, a + 1, a + n + 1, a + n], -1)
    if hole is not None:
        cx = (X[:-1, :-1] + X[1:, 1:]).ravel() / 2; cy = (Y[:-1, :-1] + Y[1:, 1:]).ravel() / 2
        F = F[~((np.abs(cx) < hole) & (np.abs(cy) < hole))]
    attrs = attrs_fn(X, Y, H) if attrs_fn else None
    o = mesh_np(name, V, F, mat, attrs); smooth(o)
    return o


def terrain_mat(name='terrain', haze=(0.5, 0.42, 0.36), hk=0.00022, snow=True):
    m, nt = mat_new(name)
    geo = nt.new('ShaderNodeNewGeometry')
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Normal'], sep.inputs[0])
    psep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Position'], psep.inputs[0])
    pos = geo.outputs['Position']
    # noises
    def noise(scale, detail=6, rough=0.55, vec=pos):
        n = nt.new('ShaderNodeTexNoise', i_Scale=scale, i_Detail=detail, i_Roughness=rough)
        nt.l.new(vec, n.inputs['Vector']); return n
    n_big = noise(0.004, 4); n_mid = noise(0.03, 6); n_fine = noise(0.35, 8, 0.6); n_tree = noise(0.08, 5, 0.6)
    # slope factor: steep -> rock
    slope = nt.new('ShaderNodeMapRange', i_1=0.6, i_2=0.8); nt.l.new(sep.outputs['Z'], slope.inputs[0])
    sl2 = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(slope, sl2); nt.l.new(n_mid.outputs['Fac'], sl2.inputs[1])
    sl3 = nt.new('ShaderNodeMapRange', i_1=0.95, i_2=1.35); nt.ln(sl2, sl3)  # 0 rock 1 veg
    # rock colour with strata bands
    wave = nt.new('ShaderNodeTexWave', i_Scale=0.012, i_Distortion=14.0, i_Detail=6.0)
    wave.bands_direction = 'Z'; nt.l.new(pos, wave.inputs['Vector'])
    rock = nt.new('ShaderNodeValToRGB'); nt.l.new(wave.outputs['Fac'], rock.inputs[0])
    cr = rock.color_ramp; cr.elements[0].color = (0.11, 0.095, 0.08, 1); cr.elements[1].color = (0.27, 0.235, 0.2, 1)
    rmix = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=0.6)
    rock2 = nt.new('ShaderNodeValToRGB'); nt.l.new(n_mid.outputs['Fac'], rock2.inputs[0])
    c2 = rock2.color_ramp; c2.elements[0].color = (0.1, 0.088, 0.075, 1); c2.elements[1].color = (0.3, 0.27, 0.23, 1)
    nt.l.new(rock2.outputs[0], rmix.inputs[6]); nt.l.new(n_fine.outputs['Color'], rmix.inputs[7])
    # vegetation colour: dry golden scrub vs green
    veg = nt.new('ShaderNodeValToRGB'); nt.l.new(n_tree.outputs['Fac'], veg.inputs[0])
    cv = veg.color_ramp; cv.elements[0].position = 0.45; cv.elements[0].color = (0.085, 0.07, 0.033, 1)
    cv.elements[1].position = 0.6; cv.elements[1].color = (0.03, 0.048, 0.016, 1)
    vor = nt.new('ShaderNodeTexVoronoi', i_Scale=0.25); nt.l.new(pos, vor.inputs['Vector'])
    vr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.9, i_3=0.25, i_4=1.0); nt.l.new(vor.outputs['Distance'], vr.inputs[0])
    vcc = nt.new('ShaderNodeCombineColor'); [nt.l.new(vr.outputs[0], vcc.inputs[k]) for k in range(3)]
    vmix = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0)
    nt.l.new(veg.outputs[0], vmix.inputs[6]); nt.l.new(vcc.outputs[0], vmix.inputs[7])
    col = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(sl3.outputs[0], col.inputs[0])
    nt.l.new(rmix.outputs[2], col.inputs[6]); nt.l.new(vmix.outputs[2], col.inputs[7])
    src = col.outputs[2]
    # wet dark river edge
    edge = nt.new('ShaderNodeMapRange', i_1=-2.0, i_2=6.0, i_3=0.35, i_4=1.0); nt.l.new(psep.outputs['Z'], edge.inputs[0])
    dk = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0)
    nt.l.new(src, dk.inputs[6]); nt.l.new(edge.outputs[0], dk.inputs[7]); dk.inputs[7].default_value = (1, 1, 1, 1)
    # map range float -> colour: use combine
    cc = nt.new('ShaderNodeCombineColor'); nt.l.new(edge.outputs[0], cc.inputs[0]); nt.l.new(edge.outputs[0], cc.inputs[1]); nt.l.new(edge.outputs[0], cc.inputs[2])
    nt.l.new(cc.outputs[0], dk.inputs[7]); src = dk.outputs[2]
    if snow:
        sn = nt.new('ShaderNodeMapRange', i_1=1350.0, i_2=1600.0); nt.l.new(psep.outputs['Z'], sn.inputs[0])
        sn2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(sn, sn2); nt.l.new(sep.outputs['Z'], sn2.inputs[1])
        smx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(sn2, smx, 0, 0); nt.l.new(src, smx.inputs[6]); smx.inputs[7].default_value = (0.85, 0.87, 0.9, 1)
        src = smx.outputs[2]
    bsdf = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.92)
    nt.l.new(src, bsdf.inputs['Base Color'])
    # bump
    bh = nt.new('ShaderNodeMath', operation='ADD'); nt.l.new(n_fine.outputs['Fac'], bh.inputs[0]); nt.l.new(n_mid.outputs['Fac'], bh.inputs[1])
    bump = nt.new('ShaderNodeBump', i_Strength=0.6, i_Distance=0.8); nt.ln(bh, bump, 0, 'Height')
    nt.l.new(bump.outputs[0], bsdf.inputs['Normal'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(bsdf, o)
    add_haze(m, haze, hk, 1.0)
    return m


def tree_protos():
    coll = bpy.data.collections.new('trees'); S.collection.children.link(coll)
    LC = bpy.context.view_layer.layer_collection.children['trees']; LC.exclude = False
    coll.hide_render = False
    mats = [principled_mat('leafA', (0.035, 0.06, 0.025), 0.8), principled_mat('leafB', (0.06, 0.07, 0.025), 0.8),
            principled_mat('leafC', (0.09, 0.075, 0.035), 0.85)]
    protos = []
    for k in range(3):
        bm = bmesh.new()
        if k == 0:  # pine: stacked cones
            for j, (z0, r, hh) in enumerate([(2.0, 3.2, 6.0), (5.0, 2.5, 5.5), (8.0, 1.6, 5.0)]):
                bmesh.ops.create_cone(bm, cap_ends=True, segments=7, radius1=r, radius2=0.1, depth=hh,
                                      matrix=Matrix.Translation((0, 0, z0 + hh / 2)))
        else:  # broadleaf blob
            r = 3.5 if k == 1 else 2.6
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=r, matrix=Matrix.Translation((0, 0, r + 1.5)))
            for v in bm.verts:
                v.co += v.co.normalized() * random.uniform(-0.6, 0.6); v.co.z *= 0.8
        bmesh.ops.create_cone(bm, cap_ends=False, segments=5, radius1=0.35, radius2=0.25, depth=3.0,
                              matrix=Matrix.Translation((0, 0, 0.5)))
        me = bpy.data.meshes.new(f'tree{k}'); bm.to_mesh(me); bm.free()
        o = bpy.data.objects.new(f'tree{k}', me); coll.objects.link(o); o.data.materials.append(mats[k])
        o.location = (0, 0, -9000)
        protos.append(o)
    return coll


def scatter(ter, coll, density=0.006, name='scatter'):
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = ng.nodes; L = ng.links
    gi = N.new('NodeGroupInput'); go = N.new('NodeGroupOutput')
    na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = 'FLOAT'; na.inputs['Name'].default_value = 'tree'
    mul = N.new('ShaderNodeMath'); mul.operation = 'MULTIPLY'; mul.inputs[1].default_value = density
    L.new(na.outputs['Attribute'], mul.inputs[0])
    dp = N.new('GeometryNodeDistributePointsOnFaces'); dp.distribute_method = 'RANDOM'
    L.new(gi.outputs[0], dp.inputs['Mesh']); L.new(mul.outputs[0], dp.inputs['Density'])
    ci = N.new('GeometryNodeCollectionInfo'); ci.inputs['Collection'].default_value = coll
    ci.inputs['Separate Children'].default_value = True; ci.inputs['Reset Children'].default_value = True
    ip = N.new('GeometryNodeInstanceOnPoints'); ip.inputs['Pick Instance'].default_value = True
    ri = N.new('FunctionNodeRandomValue'); ri.data_type = 'INT'; ri.inputs['Min'].default_value = 0; ri.inputs['Max'].default_value = 2
    rr = N.new('FunctionNodeRandomValue'); rr.data_type = 'FLOAT_VECTOR'
    rr.inputs['Max'].default_value = (0.08, 0.08, 6.28); rr.inputs['Min'].default_value = (-0.08, -0.08, 0)
    rs = N.new('FunctionNodeRandomValue'); rs.data_type = 'FLOAT'; rs.inputs[2].default_value = 0.55; rs.inputs[3].default_value = 1.35
    L.new(dp.outputs['Points'], ip.inputs['Points']); L.new(ci.outputs[0], ip.inputs['Instance'])
    L.new(ri.outputs[2], ip.inputs['Instance Index']); L.new(rr.outputs[0], ip.inputs['Rotation']); L.new(rs.outputs[1], ip.inputs['Scale'])
    jg = N.new('GeometryNodeJoinGeometry')
    L.new(gi.outputs[0], jg.inputs[0]); L.new(ip.outputs[0], jg.inputs[0])
    L.new(jg.outputs[0], go.inputs[0])
    md = ter.modifiers.new('scatter', 'NODES'); md.node_group = ng
    return md


def tree_attr(X, Y, H):
    gy, gx = np.gradient(H, X[0, 1] - X[0, 0])
    nz = 1 / np.sqrt(1 + gx * gx + gy * gy)
    d = np.clip((nz - 0.55) / 0.2, 0, 1)
    rng = np.random.default_rng(3)
    patch = np.sin(X / 97.0 + np.sin(Y / 61.0) * 2) * np.sin(Y / 83.0 + np.cos(X / 71.0) * 2)
    d *= np.clip(0.75 + patch, 0.15, 1)
    d *= np.clip((H - 6) / 15, 0, 1) * np.clip((1450 - H) / 200, 0, 1)
    # keep the track clear
    near = (np.abs(Y) < 26) & (X > -960) & (X < 440)
    d[near] = 0
    return {'tree': d}


def build_terrain(trees=True, outer=True, hk=0.00022, haze=(0.5, 0.42, 0.36)):
    m = terrain_mat(hk=hk, haze=haze)
    name = 'core_low' if LOW else os.environ.get('CORE', 'core')
    H = ter_grid(name)
    ter = grid_mesh('terrain', H, 2000.0, m, attrs_fn=tree_attr)
    if trees and not os.environ.get('NOTREES'):
        scatter(ter, tree_protos(), float(os.environ.get('TREED', 0.016 if not LOW else 0.006)))
    if outer:
        Ho = ter_grid('outer') - 1.5
        grid_mesh('terrain_outer', Ho, 14000.0, m, hole=1930.0)
    # river
    wm, nt = mat_new('water')
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.12, i_IOR=1.33)
    p.inputs['Base Color'].default_value = (0.02, 0.045, 0.035, 1)
    tc = nt.new('ShaderNodeTexCoord'); nz = nt.new('ShaderNodeTexNoise', i_Scale=0.08, i_Detail=8)
    mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1, 0.25, 1)
    nt.l.new(tc.outputs['Object'], mp.inputs[0]); nt.ln(mp, nz)
    bp = nt.new('ShaderNodeBump', i_Strength=0.12); nt.l.new(nz.outputs['Fac'], bp.inputs['Height']); nt.l.new(bp.outputs[0], p.inputs['Normal'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    add_haze(wm, haze, hk, 1.0)
    w = plane('river', 4000, 4000, (0, 0, -4.0)); set_mat(w, wm)
    return ter


def sky(elev=7.0, rot=200.0, strength=0.28, sun_str=4.0, sun_col=(1.0, 0.78, 0.55), dust=2.5, air=1.0):
    w = bpy.data.worlds.new('W'); S.world = w; w.use_nodes = True
    nt = NT(w)
    for nd in list(nt.n): nt.n.remove(nd)
    sk = nt.new('ShaderNodeTexSky'); sk.sky_type = 'NISHITA'
    sk.sun_elevation = math.radians(elev); sk.sun_rotation = math.radians(rot); sk.sun_disc = True
    sk.sun_size = math.radians(1.2); sk.sun_intensity = 0.4
    sk.altitude = 1200; sk.air_density = air; sk.dust_density = dust; sk.ozone_density = 1.0
    bg = nt.new('ShaderNodeBackground', i_Strength=strength); nt.ln(sk, bg)
    out = nt.new('ShaderNodeOutputWorld'); nt.ln(bg, out)
    # sun lamp aligned with sky sun
    l = bpy.data.lights.new('Sun', 'SUN'); l.energy = sun_str; l.color = sun_col; l.angle = math.radians(1.5)
    so = link(bpy.data.objects.new('Sun', l))
    az = math.radians(rot)
    d = Vector((math.sin(az) * math.cos(math.radians(elev)), math.cos(az) * math.cos(math.radians(elev)), math.sin(math.radians(elev))))
    # blender sky: rotation measured from +Y? use direction toward sun: (sin r, cos r)
    so.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
    return w, so, d


def cloud_mat(name='cloud', dens=1.0, col=(1.0, 0.93, 0.85), em=0.25, seed=0.0, emcol=None):
    m, nt = mat_new(name)
    m.blend_method = 'BLEND'
    tc = nt.new('ShaderNodeTexCoord')
    n1 = nt.new('ShaderNodeTexNoise', i_Scale=2.2, i_Detail=8, i_Roughness=0.6); n1.noise_dimensions = '4D'
    n1.inputs['W'].default_value = seed; n1.name = 'cn'
    nt.l.new(tc.outputs['UV'], n1.inputs['Vector'])
    # radial falloff
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['UV'], sep.inputs[0])
    dx = nt.new('ShaderNodeMath', operation='SUBTRACT', i_1=0.5); nt.l.new(sep.outputs[0], dx.inputs[0])
    dy = nt.new('ShaderNodeMath', operation='SUBTRACT', i_1=0.5); nt.l.new(sep.outputs[1], dy.inputs[0])
    cx = nt.new('ShaderNodeCombineXYZ'); nt.ln(dx, cx, 0, 0); nt.ln(dy, cx, 0, 1)
    ln = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.ln(cx, ln)
    fo = nt.new('ShaderNodeMapRange', i_1=0.5, i_2=0.15); nt.l.new(ln.outputs['Value'], fo.inputs[0])
    nm = nt.new('ShaderNodeMapRange', i_1=0.42, i_2=0.75); nt.l.new(n1.outputs['Fac'], nm.inputs[0])
    a = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(nm, a); nt.ln(fo, a, 0, 1)
    a2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=dens); a2.name = 'dens'; nt.ln(a, a2)
    tr = nt.new('ShaderNodeBsdfTransparent')
    df = nt.new('ShaderNodeBsdfDiffuse'); df.inputs[0].default_value = (*col, 1)
    tl = nt.new('ShaderNodeBsdfTranslucent'); tl.inputs[0].default_value = (*col, 1)
    em_ = nt.new('ShaderNodeEmission', i_Strength=em); em_.inputs[0].default_value = (*(emcol or col), 1)
    ad = nt.new('ShaderNodeAddShader'); nt.ln(df, ad, 0, 0); nt.ln(tl, ad, 0, 1)
    ad2 = nt.new('ShaderNodeAddShader'); nt.ln(ad, ad2, 0, 0); nt.ln(em_, ad2, 0, 1)
    mx = nt.new('ShaderNodeMixShader'); nt.ln(a2, mx, 0, 0); nt.ln(tr, mx, 0, 1); nt.ln(ad2, mx, 0, 2)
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


def valley_fog(n=26, zr=(120, 300), yr=(-900, 1100), dens=0.6, seed=1, size=(380, 260), em=0.55, col=(0.95, 0.93, 0.92), xr=None):
    r = random.Random(seed)
    mats = [cloud_mat(f'cl{seed}_{i}', dens, col, em, seed=i * 3.7 + seed) for i in range(4)]
    for i in range(n):
        y = r.uniform(*yr); z = r.uniform(*zr)
        # stay inside the gorge: width grows with height
        x0 = river_x(y)
        half = 40 + z * 0.75
        x = x0 + (r.uniform(*xr) if xr else r.uniform(-half * 0.5, half * 0.5))
        s = r.uniform(0.7, 1.3)
        cloud_card((x, y, z), size[0] * s, size[1] * s, (r.uniform(-0.05, 0.05), r.uniform(-0.05, 0.05), r.uniform(0, 3.14)),
                   mats[i % 4], drift=(r.uniform(-1, 1) * 0.6, r.uniform(0.6, 1.6), 0))


def river_x(y):
    return 70 * math.sin(y / 760.0) + 28 * math.sin(y / 270.0 + 1.0) - 28 * math.sin(1.0)


def clouds_update(f, speed=1.0):
    for o in CLOUDS:
        b = o['base']; d = o['drift']
        o.location = (b[0] + d[0] * f * speed, b[1] + d[1] * f * speed, b[2] + d[2] * f * speed)


# ---------- beams ----------
class Beams:
    def __init__(self):
        self.V = []; self.F = []; self.ax = []

    def add(self, p0, p1, w, h, up=(0, 0, 1), tag=None):
        p0 = Vector(p0); p1 = Vector(p1); d = p1 - p0
        if d.length < 1e-4: return
        dn = d.normalized(); up = Vector(up)
        if abs(dn.dot(up)) > 0.97: up = Vector((1, 0, 0)) if abs(dn.x) < 0.9 else Vector((0, 1, 0))
        s = dn.cross(up).normalized(); u = s.cross(dn).normalized()
        b = len(self.V)
        for p in (p0, p1):
            for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                self.V.append(tuple(p + s * (a * w / 2) + u * (c * h / 2)))
        self.F += [(b, b + 1, b + 2, b + 3), (b + 7, b + 6, b + 5, b + 4), (b, b + 4, b + 5, b + 1),
                   (b + 1, b + 5, b + 6, b + 2), (b + 2, b + 6, b + 7, b + 3), (b + 3, b + 7, b + 4, b)]
        t = abs((p0.x + p1.x) / 2) if tag is None else tag
        self.ax += [t] * 8

    def obj(self, name, mat, bevel=0.0):
        if not self.V: return None
        o = mesh_np(name, self.V, self.F, mat, {'ax': self.ax})
        if bevel > 0:
            b = o.modifiers.new('bv', 'BEVEL'); b.width = bevel; b.segments = 1; b.limit_method = 'ANGLE'
            b.harden_normals = False
        return o


def steel_mat(name='steel', col=(0.36, 0.37, 0.38), haze=(0.5, 0.42, 0.36), hk=0.00022):
    m, nt = mat_new(name)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.42, i_Metallic=0.15)
    p.inputs['Coat Weight'].default_value = 0.25
    tc = nt.new('ShaderNodeTexCoord')
    nz = nt.new('ShaderNodeTexNoise', i_Scale=0.25, i_Detail=6, i_Roughness=0.6); nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    cr = nt.new('ShaderNodeValToRGB'); nt.l.new(nz.outputs['Fac'], cr.inputs[0])
    e = cr.color_ramp.elements; e[0].position = 0.3; e[0].color = (col[0] * 0.75, col[1] * 0.74, col[2] * 0.72, 1)
    e[1].position = 0.75; e[1].color = (col[0] * 1.08, col[1] * 1.08, col[2] * 1.06, 1)
    nt.l.new(cr.outputs[0], p.inputs['Base Color'])
    rr = nt.new('ShaderNodeMapRange', i_3=0.32, i_4=0.6); nt.l.new(nz.outputs['Fac'], rr.inputs[0]); nt.l.new(rr.outputs[0], p.inputs['Roughness'])
    # glow channel (for diagram highlights): emission strength driven by value node
    ev = nt.new('ShaderNodeValue', name='glow'); ev.outputs[0].default_value = 0.0
    p.inputs['Emission Color'].default_value = (1.0, 0.38, 0.06, 1)
    nt.l.new(ev.outputs[0], p.inputs['Emission Strength'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    add_haze(m, haze, hk, 1.0)
    return m


def concrete_mat(name='concrete', col=(0.4, 0.385, 0.36), haze=(0.5, 0.42, 0.36), hk=0.00022):
    m, nt = mat_new(name)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.88)
    tc = nt.new('ShaderNodeTexCoord')
    nz = nt.new('ShaderNodeTexNoise', i_Scale=0.6, i_Detail=8, i_Roughness=0.65); nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    cr = nt.new('ShaderNodeValToRGB'); nt.l.new(nz.outputs['Fac'], cr.inputs[0])
    e = cr.color_ramp.elements; e[0].color = (col[0] * 0.7, col[1] * 0.7, col[2] * 0.7, 1); e[1].color = (*col, 1)
    nt.l.new(cr.outputs[0], p.inputs['Base Color'])
    bp = nt.new('ShaderNodeBump', i_Strength=0.2); nt.l.new(nz.outputs['Fac'], bp.inputs['Height']); nt.l.new(bp.outputs[0], p.inputs['Normal'])
    ev = nt.new('ShaderNodeValue', name='glow'); ev.outputs[0].default_value = 0.0
    p.inputs['Emission Color'].default_value = (1.0, 0.38, 0.06, 1)
    nt.l.new(ev.outputs[0], p.inputs['Emission Strength'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    add_haze(m, haze, hk, 1.0)
    return m


def set_glow(m, v):
    n = m.node_tree.nodes.get('glow')
    if n: n.outputs[0].default_value = v


# ---------- Chenab bridge geometry (metres; X along bridge, Bakkal -X, Kauri +X) ----------
ARCH_HALF = 233.5
ZS = 222.0          # springing level
RB = 112.0          # rise of the lower chord
DECK_TOP = 357.0    # top of deck truss (rail ~358)
DECK_BOT = 349.5
RAIL_Z = 358.15
XB, XK = -905.0, 392.0
DECK_Y = 6.0
PIERS_B = [-250, -315, -380, -445, -510, -575, -640, -705, -770, -835]
PIERS_K = [250, 305, 350]
COLS = [-195, -156, -117, -78, -39, 39, 78, 117, 156, 195]


def zb(x):
    u = x / ARCH_HALF; return ZS + RB * (1 - u * u)


def depth(x):
    u = x / ARCH_HALF; return 10.0 + 13.0 * u * u


def zt(x): return zb(x) + depth(x)


def yr(x, side, top=False):
    u = x / ARCH_HALF; y = 8.0 + 14.0 * u * u
    if top: y -= 0.06 * depth(x)
    return side * y


def build_bridge(arch=True, deck=True, piers=True, cols=True, ohe=True, deck_range=(XB, XK), mats=None, skip_pier=None, only_piers=None, sfx=''):
    sm = mats['steel'] if mats else steel_mat()
    cm = mats['concrete'] if mats else concrete_mat()
    out = {}
    if arch:
        ch, web, br = Beams(), Beams(), Beams()
        N = 36
        xs = [-ARCH_HALF + 2 * ARCH_HALF * i / N for i in range(N + 1)]
        for side in (-1, 1):
            for i in range(N):
                xa, xb_ = xs[i], xs[i + 1]
                pb0 = (xa, yr(xa, side), zb(xa)); pb1 = (xb_, yr(xb_, side), zb(xb_))
                pt0 = (xa, yr(xa, side, True), zt(xa)); pt1 = (xb_, yr(xb_, side, True), zt(xb_))
                ch.add(pb0, pb1, 2.8, 3.2); ch.add(pt0, pt1, 2.8, 3.0)
                web.add(pb0, pt0, 1.3, 1.3, up=(1, 0, 0))
                if i % 2 == 0: web.add(pb0, pt1, 1.1, 1.1, up=(0, 1, 0))
                else: web.add(pt0, pb1, 1.1, 1.1, up=(0, 1, 0))
            web.add((xs[-1], yr(xs[-1], side), zb(xs[-1])), (xs[-1], yr(xs[-1], side, True), zt(xs[-1])), 1.3, 1.3, up=(1, 0, 0))
        # lateral bracing between ribs (top and bottom chord planes)
        for i in range(N + 1):
            x = xs[i]
            br.add((x, yr(x, -1, True), zt(x)), (x, yr(x, 1, True), zt(x)), 1.0, 1.0)
            if i % 2 == 0: br.add((x, yr(x, -1), zb(x)), (x, yr(x, 1), zb(x)), 1.0, 1.0)
            if i < N:
                xn = xs[i + 1]
                br.add((x, yr(x, -1, True), zt(x)), (xn, yr(xn, 1, True), zt(xn)), 0.7, 0.7)
                br.add((x, yr(x, 1, True), zt(x)), (xn, yr(xn, -1, True), zt(xn)), 0.7, 0.7)
                if i % 2 == 0:
                    xn2 = xs[min(N, i + 2)]
                    br.add((x, yr(x, -1), zb(x)), (xn2, yr(xn2, 1), zb(xn2)), 0.7, 0.7)
                    br.add((x, yr(x, 1), zb(x)), (xn2, yr(xn2, -1), zb(xn2)), 0.7, 0.7)
        out['chords'] = ch.obj('arch_chords', sm, 0.12)
        out['web'] = web.obj('arch_web', sm, 0.06)
        out['brace'] = br.obj('arch_brace', sm, 0.04)
        # springing pedestals
        ped = Beams()
        for sx in (-1, 1):
            x = sx * ARCH_HALF
            for side in (-1, 1):
                y = yr(x, side)
                g = min(hgt(x + sx * 6, y), hgt(x, y)) - 8
                ped.add((x + sx * 5, y, g), (x + sx * 5, y, ZS + 4), 16, 14, up=(1, 0, 0), tag=999)
        out['ped'] = ped.obj('arch_ped', cm, 0.3)
    if cols:
        cb = Beams()
        for x in COLS:
            ztop = zt(x) + 1.5
            for side in (-1, 1):
                cb.add((x, yr(x, side, True), ztop), (x, side * DECK_Y, DECK_BOT), 2.2, 2.6, up=(1, 0, 0))
            hh = DECK_BOT - ztop
            nlev = max(1, int(hh / 14))
            for k in range(nlev + 1):
                t = k / nlev
                z = ztop + hh * t; y = lerp(yr(x, 1, True), DECK_Y, t)
                cb.add((x, -y, z), (x, y, z), 1.0, 1.2)
                if k < nlev:
                    t2 = (k + 1) / nlev; z2 = ztop + hh * t2; y2 = lerp(yr(x, 1, True), DECK_Y, t2)
                    cb.add((x, -y, z), (x, y2, z2), 0.7, 0.7); cb.add((x, y, z), (x, -y2, z2), 0.7, 0.7)
        out['cols'] = cb.obj('arch_cols', sm, 0.06)
    if piers:
        sp, cp = Beams(), Beams()
        for x in (only_piers or PIERS_B + PIERS_K):
            if skip_pier is not None and x == skip_pier: continue
            g = min(hgt(x, -8), hgt(x, 8), hgt(x, 0))
            h = DECK_BOT - g
            if h < 4: continue
            if h > 55:  # steel trestle pier on concrete pedestal
                pz = g + 12
                cp.add((x, 0, g - 6), (x, 0, pz), 14, 26, up=(1, 0, 0), tag=x)
                hh = DECK_BOT - pz; spread = DECK_Y + hh * 0.06
                for side in (-1, 1):
                    for dx in (-2.6, 2.6):
                        sp.add((x + dx * (1 + hh / 140), side * spread, pz), (x + dx, side * DECK_Y, DECK_BOT), 1.9, 1.9, up=(1, 0, 0), tag=x)
                nlev = max(2, int(hh / 15))
                for k in range(nlev + 1):
                    t = k / nlev; z = pz + hh * t; y = lerp(spread, DECK_Y, t); dxk = lerp(2.6 * (1 + hh / 140), 2.6, t)
                    for dx in (-dxk, dxk):
                        sp.add((x + dx, -y, z), (x + dx, y, z), 0.9, 0.9, tag=x)
                    for side in (-1, 1):
                        sp.add((x - dxk, side * y, z), (x + dxk, side * y, z), 0.9, 0.9, up=(0, 1, 0), tag=x)
                    if k < nlev:
                        t2 = (k + 1) / nlev; z2 = pz + hh * t2; y2 = lerp(spread, DECK_Y, t2); dx2 = lerp(2.6 * (1 + hh / 140), 2.6, t2)
                        for dx, dxx in ((-dxk, -dx2), (dxk, dx2)):
                            sp.add((x + dx, -y, z), (x + dxx, y2, z2), 0.65, 0.65, tag=x)
                            sp.add((x + dx, y, z), (x + dxx, -y2, z2), 0.65, 0.65, tag=x)
            else:  # concrete pier
                cp.add((x, 0, g - 4), (x, 0, g + 3), 12, 18, up=(1, 0, 0), tag=x)
                cp.add((x, 0, g + 3), (x, 0, DECK_BOT - 1.5), 5.5 + h * 0.03, 11 + h * 0.05, up=(1, 0, 0), tag=x)
                cp.add((x, 0, DECK_BOT - 1.6), (x, 0, DECK_BOT), 6.5, 15, up=(1, 0, 0), tag=x)
        out['spier'] = sp.obj('steel_piers' + sfx, sm, 0.05)
        out['cpier'] = cp.obj('concrete_piers' + sfx, cm, 0.25)
    if deck:
        dk, sl = Beams(), Beams()
        x0, x1 = deck_range
        P = 12.0
        n = int((x1 - x0) / P)
        xs = [x0 + (x1 - x0) * i / n for i in range(n + 1)]
        for side in (-1, 1):
            y = side * DECK_Y
            for i in range(n):
                a, b = xs[i], xs[i + 1]
                dk.add((a, y, DECK_TOP), (b, y, DECK_TOP), 1.2, 1.4); dk.add((a, y, DECK_BOT), (b, y, DECK_BOT), 1.2, 1.4)
                dk.add((a, y, DECK_BOT), (a, y, DECK_TOP), 0.8, 0.8, up=(1, 0, 0))
                if i % 2 == 0: dk.add((a, y, DECK_BOT), (b, y, DECK_TOP), 0.75, 0.75, up=(0, 1, 0))
                else: dk.add((a, y, DECK_TOP), (b, y, DECK_BOT), 0.75, 0.75, up=(0, 1, 0))
        for i in range(n + 1):
            a = xs[i]
            dk.add((a, -DECK_Y, DECK_BOT), (a, DECK_Y, DECK_BOT), 0.7, 0.9)
            if i < n:
                b = xs[i + 1]
                dk.add((a, -DECK_Y, DECK_BOT), (b, DECK_Y, DECK_BOT), 0.45, 0.45); dk.add((a, DECK_Y, DECK_BOT), (b, -DECK_Y, DECK_BOT), 0.45, 0.45)
        # slab, track plinth, rails, walkway railing
        sl.add((x0, 0, DECK_TOP + 0.3), (x1, 0, DECK_TOP + 0.3), 14.2, 0.7, tag=0)
        sl.add((x0, 0, DECK_TOP + 0.85), (x1, 0, DECK_TOP + 0.85), 3.4, 0.4, tag=0)
        out['deck'] = dk.obj('deck_truss' + sfx, sm, 0.04)
        out['slab'] = sl.obj('deck_slab' + sfx, cm, 0.05)
        rl = Beams()
        for y in (-0.76, 0.76):
            rl.add((x0, y, RAIL_Z - 0.1), (x1, y, RAIL_Z - 0.1), 0.12, 0.18, tag=0)
        rm = principled_mat('rail', (0.5, 0.5, 0.52), 0.25, 1.0)
        out['rails'] = rl.obj('rails' + sfx, rm)
        hr = Beams()
        for side in (-1, 1):
            y = side * 6.9
            for z in (DECK_TOP + 1.65, DECK_TOP + 1.05):
                hr.add((x0, y, z), (x1, y, z), 0.08, 0.08, tag=0)
            nx = int((x1 - x0) / 2.5)
            for i in range(nx + 1):
                xx = x0 + i * 2.5; hr.add((xx, y, DECK_TOP + 0.6), (xx, y, DECK_TOP + 1.7), 0.07, 0.07, tag=0)
        ym = principled_mat('rail_yel', (0.6, 0.45, 0.06), 0.5)
        out['hand'] = hr.obj('handrail' + sfx, sm)
        if ohe:
            oh = Beams()
            for i, xx in enumerate(np.arange(x0 + 20, x1, 48.0)):
                side = 1 if i % 2 == 0 else -1
                oh.add((xx, side * 5.6, DECK_TOP + 0.6), (xx, side * 5.6, DECK_TOP + 9.5), 0.35, 0.35, tag=0)
                oh.add((xx, side * 5.6, DECK_TOP + 8.6), (xx, -side * 0.4, DECK_TOP + 7.8), 0.14, 0.14, tag=0)
                oh.add((xx, side * 5.6, DECK_TOP + 9.4), (xx, -side * 0.4, DECK_TOP + 7.9), 0.1, 0.1, tag=0)
            for z, w in ((RAIL_Z + 5.5, 0.03), (RAIL_Z + 6.6, 0.03)):
                oh.add((x0, 0, z), (x1, 0, z), w, w, tag=0)
            out['ohe'] = oh.obj('ohe' + sfx, principled_mat('ohe', (0.3, 0.3, 0.3), 0.5, 0.6))
    return out


def clip_mod(o, invert=False, name='clip'):
    """delete geometry whose |x| (attribute ax) < gap/2 (invert: keep only those)."""
    if o is None: return None
    gname = 'clipgap_inv' if invert else 'clipgap'
    ng = bpy.data.node_groups.get(gname)
    if ng is None:
        ng = bpy.data.node_groups.new(gname, 'GeometryNodeTree')
        ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
        ng.interface.new_socket('Gap', in_out='INPUT', socket_type='NodeSocketFloat')
        ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
        N = ng.nodes; L = ng.links
        gi = N.new('NodeGroupInput'); go = N.new('NodeGroupOutput')
        na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = 'FLOAT'; na.inputs['Name'].default_value = 'ax'
        h = N.new('ShaderNodeMath'); h.operation = 'MULTIPLY'; h.inputs[1].default_value = 0.5
        L.new(gi.outputs[1], h.inputs[0])
        cmp = N.new('FunctionNodeCompare'); cmp.data_type = 'FLOAT'; cmp.operation = 'GREATER_EQUAL' if invert else 'LESS_THAN'
        L.new(na.outputs['Attribute'], cmp.inputs[0]); L.new(h.outputs[0], cmp.inputs[1])
        dg = N.new('GeometryNodeDeleteGeometry'); dg.domain = 'POINT'
        L.new(gi.outputs[0], dg.inputs['Geometry']); L.new(cmp.outputs[0], dg.inputs['Selection'])
        L.new(dg.outputs[0], go.inputs[0])
    md = o.modifiers.new(name, 'NODES'); md.node_group = ng
    # move before bevel
    while o.modifiers.find(md.name) > 0:
        bpy.context.view_layer.objects.active = o
        with bpy.context.temp_override(object=o):
            bpy.ops.object.modifier_move_up(modifier=md.name)
    key = [k for k in md.keys() if k.startswith('Socket_')]
    md['_gapkey'] = key[0] if key else 'Socket_1'
    return md


def set_gap(md, g):
    if md is None: return
    md[md['_gapkey']] = float(g)
    md.id_data.update_tag()


# ---------- train ----------
def train(x0=0.0, scale=2.05):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f'{A}/models/vb2/scene.gltf')
    new = [o for o in bpy.data.objects if o not in before]
    root = link(bpy.data.objects.new('train_root', None))
    for o in new:
        if o.parent is None: o.parent = root
    for o in new:
        if o.type == 'MESH':
            for ms in o.data.materials:
                if not ms or not ms.use_nodes: continue
                p = ms.node_tree.nodes.get('Principled BSDF')
                if p:
                    p.inputs['Roughness'].default_value = min(p.inputs['Roughness'].default_value, 0.35)
                    p.inputs['Coat Weight'].default_value = 0.6
    root.scale = (scale,) * 3
    root.location = (x0, 0, RAIL_Z + 1.22 * scale - 0.05)
    root['len'] = 65.3 * scale
    return root


def add_fade(m, v=1.0):
    nt = NT(m)
    out = [n for n in nt.n if n.type == 'OUTPUT_MATERIAL'][0]
    src = out.inputs['Surface'].links[0].from_socket
    fv = nt.new('ShaderNodeValue', name='fade'); fv.outputs[0].default_value = v
    tr = nt.new('ShaderNodeBsdfTransparent'); mx = nt.new('ShaderNodeMixShader')
    nt.l.new(fv.outputs[0], mx.inputs[0]); nt.l.new(tr.outputs[0], mx.inputs[1]); nt.l.new(src, mx.inputs[2])
    nt.l.new(mx.outputs[0], out.inputs['Surface'])
    m.blend_method = 'BLEND'
    return fv


def glow_color(m, col):
    nt = m.node_tree
    for n in nt.nodes:
        if n.type == 'BSDF_PRINCIPLED': n.inputs['Emission Color'].default_value = (*col, 1)


def lattice_tower(B, x, y, z0, h, w0, w1, tag=0, leg=1.4, br=0.6):
    """4-leg lattice tower (pylon / temporary tower) into Beams B"""
    nl = max(3, int(h / 10))
    def corner(t, sx, sy):
        w = lerp(w0, w1, t) / 2
        return (x + sx * w, y + sy * w, z0 + h * t)
    cs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    for sx, sy in cs:
        B.add(corner(0, sx, sy), corner(1, sx, sy), leg, leg, up=(1, 0, 0), tag=tag)
    for k in range(nl + 1):
        t = k / nl
        for i in range(4):
            a, b = cs[i], cs[(i + 1) % 4]
            B.add(corner(t, *a), corner(t, *b), br, br, tag=tag)
            if k < nl:
                t2 = (k + 1) / nl
                B.add(corner(t, *a), corner(t2, *b), br * 0.8, br * 0.8, tag=tag)

# ---------------- reel55 3D shots ----------------
MATS = {}
CLAMP = [True]
SUN_ELEV = float(os.environ.get('SUNE', 6.0))
SUN_ROT = float(os.environ.get('SUNR', 25.0))
HK = 0.00013


def hermite_path(keys, f):
    """keys: [(frame, value-tuple)], Catmull-Rom through keys in frame space"""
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


def campath(c, f, keys, ease_all=None):
    """keys: [(frame, loc, tgt, lens)]"""
    ff = f
    if ease_all:
        a, b = keys[0][0], keys[-1][0]; ff = a + (b - a) * ease_all((f - a) / (b - a))
    loc = hermite_path([(k[0], k[1]) for k in keys], ff)
    tgt = hermite_path([(k[0], k[2]) for k in keys], ff)
    lens = hermite_path([(k[0], (k[3], 0, 0)) for k in keys], ff).x
    c.data.lens = lens
    if CLAMP[0] and abs(loc.x) < 1990 and abs(loc.y) < 1990: loc.z = max(loc.z, hgt(loc.x, loc.y) + 12)
    look(c, loc, tgt)
    return loc, tgt


def env(fog=True, trees=True, bridge_kw=None, elev=None, rot=None, sun_str=4.2, fogkw=None, bridge=True):
    sky(elev if elev is not None else SUN_ELEV, rot if rot is not None else SUN_ROT, sun_str=sun_str)
    build_terrain(trees=trees, hk=HK)
    MATS['steel'] = steel_mat(hk=HK); MATS['concrete'] = concrete_mat(hk=HK)
    B = build_bridge(mats=MATS, **(bridge_kw or {})) if bridge else {}
    if fog: valley_fog(**(fogkw or {}))
    return B


def xtrain(T, x):
    T.location.x = x


def cam_shake(c, f, amp, seed=3):
    c.location += shake(f, amp, seed, 0.35)


# ---- S01 hook: train on the deck, pull out to reveal the 359 m drop ----
def sh_hook():
    global UPD
    env(fogkw=dict(n=30, zr=(150, 290), dens=0.75))
    T = train(-470)
    c = camera(26, (1, 40000))
    def xt(f): return -470 + 0.9 * f
    OFF = [(1, (150, -24, 362.5), (95, 1, 359.5), 30), (40, (156, -50, 366), (108, 0, 352), 28),
           (109, (225, -240, 352), (300, 0, 120), 22)]
    def upd(f):
        x = xt(f)
        lo = hermite_path([(k[0], k[1]) for k in OFF], f); tg = hermite_path([(k[0], k[2]) for k in OFF], f)
        c.data.lens = hermite_path([(k[0], (k[3], 0, 0)) for k in OFF], f).x
        look(c, lo + Vector((x, 0, 0)), tg + Vector((x, 0, 0)))
        xtrain(T, x)
        clouds_update(f, 0.6)
        trk('rail', f, (0, 0, RAIL_Z)); trk('river', f, (river_x(0), 0, -4)); trk('nose', f, (x + 128, 0, RAIL_Z + 3))
    UPD = upd


# ---- S02 side elevation: 467 m, no piers in river, where does the weight go ----
def sh_span():
    global UPD
    env(fogkw=dict(n=22, zr=(110, 260), dens=0.6))
    T = train(-330)
    c = camera(24, (1, 40000))
    def upd(f):
        campath(c, f, [(1, (-120, -960, 235), (0, 0, 222), 19), (155, (-95, -820, 250), (0, 0, 232), 19.5)], ease_all=eio)
        xtrain(T, -330 + 0.9 * f)
        clouds_update(f, 0.5)
        trk('spL', f, (-ARCH_HALF, yr(-ARCH_HALF, -1), ZS)); trk('spR', f, (ARCH_HALF, yr(ARCH_HALF, -1), ZS))
        trk('river', f, (river_x(-60), -60, -4)); trk('crown', f, (0, -8, zb(0)))
        trk('train', f, (-330 + 0.9 * f + 65, 0, RAIL_Z + 2))
        trk('deck0', f, (-330 + 0.9 * f + 65, 0, DECK_BOT))
    UPD = upd


BUILD = {'S01': sh_hook, 'S02': sh_span}


# ---- S03 wind question: under the deck, clouds racing past, train overhead ----
def sh_windq():
    global UPD
    env(fogkw=dict(n=34, zr=(250, 345), yr=(-500, 500), dens=0.55, size=(260, 180), xr=(-150, 250)))
    T = train(-120)
    c = camera(20, (1, 40000))
    def upd(f):
        campath(c, f, [(1, (52, -40, 318), (95, 6, 356), 18), (91, (78, -34, 324), (112, 6, 358), 19)])
        cam_shake(c, f, 0.35)
        xtrain(T, -120 + 1.0 * f)
        clouds_update(f, -5.0)
        trk('deck', f, (100, 0, RAIL_Z)); trk('crown', f, (60, -10, zt(60)))
    UPD = upd


# ---- S04 title + Eiffel comparison ----
def sh_eiffel():
    global UPD
    env(fogkw=dict(n=24, zr=(120, 250), dens=0.55))
    T = train(-700)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f'{A}/models/eiffel/scene.gltf')
    new = [o for o in bpy.data.objects if o not in before]
    E = link(bpy.data.objects.new('eiffel', None))
    em = principled_mat('eiffel_paint', (0.16, 0.1, 0.065), 0.55, 0.3)
    add_haze(em, (0.5, 0.42, 0.36), HK, 1.0)
    for o in new:
        if o.parent is None: o.parent = E
        if o.type == 'MESH':
            o.data.materials.clear(); o.data.materials.append(em)
    sc = 330.0 / 120.9
    E.scale = (sc,) * 3
    E.location = (river_x(0) - 2, 0, -400)
    c = camera(22, (1, 40000))
    def upd(f):
        campath(c, f, [(1, (560, -700, 640), (-40, 60, 250), 22), (45, (330, -830, 480), (0, 0, 230), 21),
                       (151, (-80, -840, 215), (0, 0, 205), 19)])
        k = eio((f - 48) / 62)
        E.location.z = lerp(-400, -4, k)
        xtrain(T, -700 + 0.9 * f)
        clouds_update(f, 0.5)
        trk('etop', f, (0, 0, E.location.z + 330)); trk('deck', f, (-130, 0, RAIL_Z)); trk('decktop', f, (0, 0, RAIL_Z))
        trk('river', f, (0, 0, -4)); trk('bridge', f, (0, 0, 250))
    UPD = upd


# ---- construction (S08 wide crane, S09 gap closes + last piece) ----
PYL_B, PYL_K = (-470.0, 105.0), (445.0, 127.0)


def construction_scene():
    B = env(bridge_kw=dict(cols=False, deck=False, ohe=False), fogkw=dict(n=18, zr=(100, 220), dens=0.5))
    mods = [clip_mod(B[k]) for k in ('chords', 'web', 'brace')]
    sm = MATS['steel']
    # last piece copies (keep only crown)
    piece = link(bpy.data.objects.new('piece', None))
    pmods = []
    for k in ('chords', 'web', 'brace'):
        o = B[k].copy(); o.data = B[k].data; link(o)
        for md in list(o.modifiers):
            if md.type == 'NODES': o.modifiers.remove(md)
        pmods.append(clip_mod(o, invert=True)); o.parent = piece
    # pylons + temporary towers (static)
    Pb = Beams()
    zb_ = hgt(PYL_B[0], 0) - 2; zk_ = hgt(PYL_K[0], 0) - 2
    lattice_tower(Pb, PYL_B[0], 0, zb_, PYL_B[1], 22, 8, leg=1.6)
    lattice_tower(Pb, PYL_K[0], 0, zk_, PYL_K[1], 24, 8, leg=1.6)
    for sx in (-1, 1):
        x = sx * 262; g = hgt(x, 0)
        lattice_tower(Pb, x, 0, g - 2, 452 - g, 18, 7, leg=1.2, br=0.5)
    Pb.obj('pylons', principled_mat('pylon', (0.55, 0.3, 0.08), 0.5, 0.2), 0.04)
    topB = Vector((PYL_B[0], 0, zb_ + PYL_B[1])); topK = Vector((PYL_K[0], 0, zk_ + PYL_K[1]))
    cab = Beams()
    def cpos(u, y):
        p = topB.lerp(topK, u); p.z -= 4 * 38 * u * (1 - u); p.y = y; return p
    for y in (-5, 5):
        for i in range(60):
            cab.add(cpos(i / 60, y), cpos((i + 1) / 60, y), 0.3, 0.3, tag=0)
    # back-stays of pylons
    for top, sx in ((topB, -1), (topK, 1)):
        for y in (-12, 12):
            g = Vector((top.x + sx * 160, y, hgt(top.x + sx * 160, y) - 1))
            cab.add(top, g, 0.3, 0.3, tag=0)
    cm_ = principled_mat('cable', (0.08, 0.08, 0.08), 0.4, 0.8)
    cab.obj('crane_cables', cm_)
    # trolley + hanging segment
    tro = link(bpy.data.objects.new('trolley', None))
    tb = Beams(); tb.add((-4, 0, 0), (4, 0, 0), 3, 14, tag=0)
    to = tb.obj('trolley_box', principled_mat('troll', (0.6, 0.45, 0.05), 0.5)); to.parent = tro
    seg = Beams()
    seg.add((-6, -5, -60), (6, -5, -60), 2.6, 3.0, tag=0); seg.add((-6, 5, -60), (6, 5, -60), 2.6, 3.0, tag=0)
    seg.add((-6, -5, -60), (-6, 5, -60), 1.0, 1.0, tag=0); seg.add((6, -5, -60), (6, 5, -60), 1.0, 1.0, tag=0)
    so = seg.obj('seg', sm, 0.08); so.parent = tro
    rope = Beams()
    for xx in (-5, 5):
        for yy in (-5, 5): rope.add((xx * 0.4, yy * 0.4, 0), (xx, yy, -58.5), 0.12, 0.12, tag=0)
    ro = rope.obj('ropes', cm_); ro.parent = tro
    st = {'stays': None}
    def stays(gap):
        if st['stays']: bpy.data.objects.remove(st['stays'], do_unlink=True)
        b = Beams()
        for sx in (-1, 1):
            top = Vector((sx * 262, 0, 452))
            for k in range(1, 7):
                xa = sx * (ARCH_HALF - k * 32)
                if abs(xa) < gap / 2 + 1: continue
                for side in (-1, 1):
                    b.add(top + Vector((0, side * 3, 0)), (xa, yr(xa, side, True), zt(xa) + 1.5), 0.22, 0.22, tag=0)
            for side in (-1, 1):
                g = Vector((sx * 380, side * 20, hgt(sx * 380, side * 20)))
                b.add(top, g, 0.3, 0.3, tag=0)
        st['stays'] = b.obj('stays', cm_)
    return dict(mods=mods, pmods=pmods, piece=piece, tro=tro, cpos=cpos, stays=stays, topB=topB, topK=topK)


def sh_crane():
    global UPD
    C = construction_scene()
    for md in C['mods']: set_gap(md, 150)
    for md in C['pmods']: set_gap(md, 0)
    C['stays'](150)
    c = camera(22, (1, 40000))
    def upd(f):
        campath(c, f, [(1, (-260, -800, 560), (0, 0, 330), 20), (187, (-120, -700, 500), (0, 0, 320), 20)], ease_all=eio)
        u = lerp(0.12, 0.42, eio(f / 187))
        C['tro'].location = C['cpos'](u, 0)
        clouds_update(f, 0.4)
        trk('pylK', f, tuple(C['topK'])); trk('pylB', f, tuple(C['topB']))
        trk('pylKb', f, (PYL_K[0], 0, hgt(PYL_K[0], 0))); trk('pylBb', f, (PYL_B[0], 0, hgt(PYL_B[0], 0)))
        trk('cmid', f, tuple(C['cpos'](0.5, 0)))
    UPD = upd


def sh_close():
    global UPD
    C = construction_scene()
    c = camera(24, (1, 40000))
    last = {'g': None}
    def upd(f):
        g = lerp(150, 26, eio(f / 75)) if f < 75 else 26
        if last['g'] != g:
            for md in C['mods']: set_gap(md, g)
            C['stays'](g); last['g'] = g
        for md in C['pmods']: set_gap(md, 26)
        # last piece: hangs from trolley above crown, lowers in f 75..110
        k = eio((f - 70) / 42)
        drop = lerp(70, 0, k)
        C['piece'].location = (0, 0, drop)
        C['tro'].location = (0, 0, zt(0) + 1.5 + drop + 64)
        C['tro'].hide_render = f > 118
        for o in C['tro'].children: o.hide_render = f > 118 or o.name.startswith('seg')
        campath(c, f, [(1, (-260, -720, 470), (0, 0, 320), 24), (75, (-140, -420, 400), (0, 0, 335), 26),
                       (163, (-45, -150, 352), (0, 0, 340), 28)])
        clouds_update(f, 0.4)
        trk('joint', f, (0, -8, zt(0)))
    UPD = upd


# ---- S10 wind: 266 km/h, ribs lean inward (cut to orthographic end view at f126) ----
def sh_wind():
    global UPD
    B = env(fogkw=dict(n=30, zr=(150, 300), yr=(-600, 250), dens=0.6))
    T = train(-500)
    rm = steel_mat('steel_rib', hk=HK)
    for k in ('chords', 'web', 'brace'):
        B[k].data.materials[0] = rm
    c = camera(19, (1, 40000))
    CUT = 126
    def upd(f):
        if f < CUT:
            c.data.type = 'PERSP'
            campath(c, f, [(1, (60, 640, 330), (0, 0, 290), 18), (125, (40, 520, 322), (0, 0, 292), 18)], ease_all=eio)
            cam_shake(c, f, 0.6)
        else:
            c.data.type = 'ORTHO'; c.data.ortho_scale = lerp(250, 215, eio((f - CUT) / 116))
            c.data.clip_start = 1
            look(c, (-205, 0, 268 + 4 * eio((f - CUT) / 116)), (500, 0, 268 + 4 * eio((f - CUT) / 116)))
        clouds_update(f, -4.5)
        for o in CLOUDS: o.hide_render = f >= CUT
        xtrain(T, -500 + 0.8 * f)
        set_glow(rm, eio((f - 150) / 30) * 3.0)
        trk('crown', f, (0, 0, zt(0))); trk('ribL', f, (100, yr(100, -1), zb(100))); trk('ribR', f, (100, yr(100, 1), zb(100)))
        trk('spL', f, (ARCH_HALF, yr(ARCH_HALF, -1), ZS)); trk('spR', f, (ARCH_HALF, yr(ARCH_HALF, 1), ZS))
        trk('ctop', f, (0, 0, DECK_TOP + 6))
    UPD = upd


# ---- S11 anemometer + signal ----
def sh_signal():
    global UPD
    env(fogkw=dict(n=20, zr=(200, 330), dens=0.5))
    X0 = 150.0
    gm = principled_mat('anemo', (0.75, 0.75, 0.76), 0.3, 0.6)
    pole = Beams(); pole.add((X0, 6.9, DECK_TOP + 0.5), (X0, 6.9, DECK_TOP + 6.2), 0.14, 0.14, tag=0)
    pole.obj('anemo_pole', gm)
    rot = link(bpy.data.objects.new('anemo_rot', None)); rot.location = (X0, 6.9, DECK_TOP + 6.4)
    hub = uv_sphere('hub', 0.12, 16, 8); set_mat(hub, gm); hub.parent = rot
    for i in range(3):
        a = i * 2 * math.pi / 3
        arm = Beams(); arm.add((0, 0, 0), (0.55 * math.cos(a), 0.55 * math.sin(a), 0), 0.03, 0.03, tag=0)
        ao = arm.obj('arm', gm); ao.parent = rot
        cup = uv_sphere('cup', 0.13, 20, 10, (0.55 * math.cos(a), 0.55 * math.sin(a), 0)); cup.scale = (1, 1, 1)
        cup.rotation_euler = (0, math.pi / 2, a + math.pi / 2)
        bm_ = bmesh.new(); bm_.from_mesh(cup.data)
        bmesh.ops.delete(bm_, geom=[v for v in bm_.verts if v.co.z > 0.01], context='VERTS'); bm_.to_mesh(cup.data); bm_.free()
        sol = cup.modifiers.new('s', 'SOLIDIFY'); sol.thickness = 0.01
        set_mat(cup, gm); cup.parent = rot
    vane = Beams(); vane.add((0, 0, -0.35), (0, 0, -0.15), 0.05, 0.05, tag=0); vane.obj('vane', gm).parent = rot
    # signal
    blk = principled_mat('sigblk', (0.01, 0.01, 0.01), 0.5)
    sg = Beams(); xs = X0 + 3.2; ys = 3.4
    sg.add((xs, ys, DECK_TOP + 0.6), (xs, ys, DECK_TOP + 5.6), 0.22, 0.22, tag=0)
    sg.add((xs, ys, DECK_TOP + 4.0), (xs, ys, DECK_TOP + 6.2), 0.25, 0.8, up=(1, 0, 0), tag=0)
    sg.obj('signal', blk)
    lamps = {}
    for nm, z, col in (('red', DECK_TOP + 5.75, (1.0, 0.04, 0.02)), ('green', DECK_TOP + 4.45, (0.1, 1.0, 0.35))):
        l = uv_sphere('lamp_' + nm, 0.17, 20, 10, (xs - 0.14, ys, z)); l.scale = (0.4, 1, 1)
        m = emission_mat('lm_' + nm, col, 0.0); set_mat(l, m); lamps[nm] = m
        hood = Beams(); hood.add((xs - 0.13, ys, z + 0.2), (xs - 0.5, ys, z + 0.2), 0.45, 0.05, tag=0); hood.obj('hood', blk)
    c = camera(40, (0.1, 40000))
    c.data.dof.use_dof = True; c.data.dof.aperture_fstop = 2.0
    TF = 57
    def upd(f):
        campath(c, f, [(1, (X0 - 5.0, 1.6, DECK_TOP + 3.0), (X0, 6.9, DECK_TOP + 6.1), 52),
                       (36, (X0 - 4.7, 1.4, DECK_TOP + 3.1), (X0, 6.9, DECK_TOP + 6.1), 50),
                       (54, (X0 - 4.5, 1.2, DECK_TOP + 3.2), (xs, ys, DECK_TOP + 5.1), 44),
                       (89, (X0 - 4.3, 1.0, DECK_TOP + 3.3), (xs, ys, DECK_TOP + 5.15), 46)])
        tgt = Vector((X0, 6.9, DECK_TOP + 6.3)) if f < TF - 12 else Vector((xs, ys, DECK_TOP + 5.2))
        c.data.dof.focus_distance = (tgt - c.location).length
        rot.rotation_euler = (0, 0, f * 0.85)
        on_r = 1.0 if f >= TF else 0.0
        lamps['red'].node_tree.nodes['Emission'].inputs[1].default_value = 22.0 * on_r
        lamps['green'].node_tree.nodes['Emission'].inputs[1].default_value = 16.0 * (1 - on_r)
        clouds_update(f, -3)
        trk('anemo', f, (X0, 6.9, DECK_TOP + 6.4)); trk('sig', f, (xs, ys, DECK_TOP + 5.75)); trk('sigg', f, (xs, ys, DECK_TOP + 4.45))
    UPD = upd


# ---- S13 one pier removed ----
def sh_pier():
    global UPD
    PX = -445
    B = env(bridge_kw=dict(skip_pier=PX))
    sm2 = steel_mat('steel_p', hk=HK); cm2 = concrete_mat('conc_p', hk=HK)
    glow_color(sm2, (1.0, 0.05, 0.03)); glow_color(cm2, (1.0, 0.05, 0.03))
    fs = add_fade(sm2); fc = add_fade(cm2)
    build_bridge(arch=False, deck=False, cols=False, mats={'steel': sm2, 'concrete': cm2}, only_piers=[PX], sfx='_x')
    T = train(-760)
    c = camera(24, (1, 40000))
    def upd(f):
        campath(c, f, [(1, (-520, -125, 318), (-445, 0, 322), 24), (107, (-510, -140, 324), (-435, 0, 334), 24)], ease_all=eio)
        g = eio(f / 18) * 9.0
        a = 1 - eio((f - 30) / 22)
        set_glow(sm2, g); set_glow(cm2, g)
        fs.outputs[0].default_value = a; fc.outputs[0].default_value = a
        xtrain(T, -640 + 0.36 * f)
        clouds_update(f, 0.4)
        trk('pier', f, (PX, 0, 300)); trk('pierb', f, (PX, 0, hgt(PX, 0))); trk('train', f, (-640 + 0.36 * f + 65, 0, RAIL_Z + 3))
    UPD = upd


# ---- S14 ending: sea of clouds, shoulders of the mountains, loop back to the train ----
def sh_end():
    global UPD
    B = env(elev=4.5, fogkw=dict(n=70, zr=(235, 335), yr=(-1500, 1500), dens=0.9, size=(520, 360), em=0.7, col=(1.0, 0.92, 0.84)))
    T = train(-716)
    rm = steel_mat('steel_rib', hk=HK); B['chords'].data.materials[0] = rm
    pm = concrete_mat('ped_g', hk=HK); B['ped'].data.materials[0] = pm
    c = camera(24, (1, 40000))
    def xt(f): return -470 + 0.9 * (f - 273)
    OFF = (150, -24, 362.5); TOFF = (95, 1, 359.5)
    def upd(f):
        x = xt(f)
        if f <= 175:
            campath(c, f, [(1, (-200, -560, 455), (0, 60, 300), 22), (175, (-80, -1350, 560), (0, 40, 280), 22)], ease_all=eio)
        else:
            k = eio((f - 175) / 98)
            l0 = Vector((-80, -1350, 560)); t0 = Vector((0, 40, 280))
            l1 = Vector((x + OFF[0], OFF[1], OFF[2])); t1 = Vector((x + TOFF[0], TOFF[1], TOFF[2]))
            mid = (l0 + l1) / 2 + Vector((0, 0, 60))
            lo = (1 - k) ** 2 * l0 + 2 * (1 - k) * k * mid + k * k * l1
            look(c, lo, t0.lerp(t1, k)); c.data.lens = lerp(22, 30, k)
        g = eio((f - 115) / 30) * (1 - eio((f - 185) / 30)) * 3.5
        set_glow(rm, g); set_glow(pm, g * 1.3)
        xtrain(T, x)
        clouds_update(f, 0.5)
        trk('spL', f, (-ARCH_HALF - 5, 0, ZS)); trk('spR', f, (ARCH_HALF + 5, 0, ZS)); trk('crown', f, (0, 0, zt(0)))
    UPD = upd


BUILD.update({'S03': sh_windq, 'S04': sh_eiffel, 'S08': sh_crane, 'S09': sh_close, 'S10': sh_wind,
              'S11': sh_signal, 'S13': sh_pier, 'S14': sh_end})

# ---------------- reel55 schematic / studio shots ----------------
ORANGE = (1.0, 0.36, 0.06)
PALE = (0.55, 0.72, 1.0)


def schem_world(col=(0.006, 0.010, 0.018), strength=1.0):
    CLAMP[0] = False
    w = world_color(col, strength)
    S.view_settings.look = 'AgX - Medium High Contrast'
    return w


def curve_obj(name, pts, bevel, mat, closed=False, res=2):
    cd = bpy.data.curves.new(name, 'CURVE'); cd.dimensions = '3D'
    sp = cd.splines.new('POLY'); sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts): sp.points[i].co = (*p, 1)
    sp.use_cyclic_u = closed
    cd.bevel_depth = bevel; cd.bevel_resolution = res; cd.use_fill_caps = True
    o = link(bpy.data.objects.new(name, cd)); o.data.materials.append(mat)
    return o


def emis(name, col, s): return emission_mat(name, col, s)


def set_emis(m, s):
    m.node_tree.nodes['Emission'].inputs[1].default_value = s


def slate_mat(name='slate', col=(0.035, 0.045, 0.06), alpha=None):
    m = principled_mat(name, col, 0.65)
    return m


def cone_obj(name, r, h, mat, loc, direction):
    bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=r, radius2=0, depth=h,
                                            matrix=Matrix.Translation((0, 0, -h / 2)))
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = link(bpy.data.objects.new(name, me)); o.data.materials.append(mat)
    o.location = loc
    o.rotation_euler = Vector(direction).to_track_quat('Z', 'Y').to_euler()  # tip points along direction
    return o


def arrow(name, p_tip, direction, length, r, mat):
    d = Vector(direction).normalized(); tip = Vector(p_tip)
    head = cone_obj(name + '_h', r * 2.4, r * 5, mat, tip, d)
    shaft = curve_obj(name + '_s', [tuple(tip - d * (r * 4.5)), tuple(tip - d * length)], r, mat)
    return head, shaft


# ---- S05: beam vs arch, compression into the rock ----
def sh_schem_arch():
    global UPD
    schem_world()
    # gorge section slab from the real terrain profile
    xs = np.linspace(-640, 640, 161)
    prof = [(float(x), max(-7.0, hgt(float(x), 0))) for x in xs]
    bot = -90
    verts = []
    for x, z in prof:
        verts += [(x, -40, z), (x, 40, z), (x, -40, bot), (x, 40, bot)]
    F = []
    n = len(prof)
    for i in range(n - 1):
        a, b = 4 * i, 4 * (i + 1)
        F += [(a, b, b + 1, a + 1), (a + 2, a, b, b + 2), (a + 1, b + 1, b + 3, a + 3), (a + 2, b + 2, b + 3, a + 3)]
    slab = mesh_np('gorge_slab', verts, F, slate_mat('slab', (0.03, 0.04, 0.055)))
    line_m = emis('pale', PALE, 1.6)
    outline = curve_obj('outline', [(x, -41, z) for x, z in prof], 1.4, line_m)
    river = curve_obj('river', [(-58, -41.5, -6), (58, -41.5, -6)], 2.5, emis('riv', (0.2, 0.55, 1.0), 4))
    # flat beam + load
    bm_m = principled_mat('beam', (0.08, 0.1, 0.13), 0.5, 0.0, emit=(1.0, 0.08, 0.03), es=0.0)
    xsb = np.linspace(-430, 430, 87)
    bv = []
    for x in xsb: bv += [(x, -8, 350), (x, 8, 350), (x, 8, 360), (x, -8, 360)]
    bf = []
    for i in range(len(xsb) - 1):
        a, b = 4 * i, 4 * (i + 1)
        bf += [(a, b, b + 1, a + 1), (a + 1, b + 1, b + 2, a + 2), (a + 2, b + 2, b + 3, a + 3), (a + 3, b + 3, b, a)]
    beam = mesh_np('beam', bv, bf, bm_m)
    BV0 = np.array(bv, np.float32)
    load = mesh_np('load', [(-30, -8, 360), (30, -8, 360), (30, 8, 360), (-30, 8, 360), (-30, -8, 378), (30, -8, 378), (30, 8, 378), (-30, 8, 378)],
                   [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], emis('loadm', ORANGE, 3))
    # ghost pillars
    pil_m = emis('pil', (1.0, 0.12, 0.08), 2.0); pf = add_fade(pil_m, 0.6)
    pillars = []
    for x in (-150, 0, 150):
        g = max(-7, hgt(x, 0))
        p = mesh_np(f'pil{x}', [(x - 9, -10, 0), (x + 9, -10, 0), (x + 9, 10, 0), (x - 9, 10, 0), (x - 9, -10, 1), (x + 9, -10, 1), (x + 9, 10, 1), (x - 9, 10, 1)],
                    [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], pil_m)
        p.location.z = g; p['g'] = g; pillars.append(p)
    # arch (orange) + deck + columns (pale)
    or_m = emis('orange', ORANGE, 0.0)
    N = 60
    left = [(-ARCH_HALF + ARCH_HALF * i / N, -42, zb(-ARCH_HALF + ARCH_HALF * i / N) + 6) for i in range(N + 1)]
    right = [(ARCH_HALF - ARCH_HALF * i / N, -42, zb(ARCH_HALF - ARCH_HALF * i / N) + 6) for i in range(N + 1)]
    aL = curve_obj('archL', left, 5.0, or_m); aR = curve_obj('archR', right, 5.0, or_m)
    for a in (aL, aR): a.data.bevel_factor_end = 0.0
    dk_m = emis('deckm', PALE, 0.0)
    deck = curve_obj('deckline', [(-640, -42, 354), (640, -42, 354)], 3.0, dk_m)
    colsc = []
    for x in COLS + [-250, 250]:
        z0 = zt(x) if abs(x) < ARCH_HALF else hgt(x, 0)
        colsc.append(curve_obj(f'col{x}', [(x, -42, z0), (x, -42, 352)], 1.4, dk_m))
    # pulses travelling crown -> springings, thrust arrows, rock glow
    pul_m = emis('pulse', (1.0, 0.6, 0.2), 0.0)
    pulses = [uv_sphere(f'pu{i}', 7, 16, 8) for i in range(12)]
    for p in pulses: set_mat(p, pul_m)
    th_m = emis('thrust', ORANGE, 0.0)
    arrows = []
    for sx in (-1, 1):
        x = sx * ARCH_HALF
        slope = Vector((sx * 1.0, 0, -2 * RB / ARCH_HALF)).normalized()
        h, s_ = arrow(f'thr{sx}', (x + slope.x * 40, -44, ZS + 6 + slope.z * 40), slope, 95, 4.0, th_m)
        arrows += [h, s_]
    rg_m = emis('rockglow', ORANGE, 0.0)
    rg = []
    for sx in (-1, 1):
        d = uv_sphere(f'rg{sx}', 1.0, 32, 16, (sx * (ARCH_HALF + 30), -40.5, ZS - 35)); d.scale = (70, 0.2, 55)
        rm = emission_mat(f'rgm{sx}', ORANGE, 0.0)
        # radial falloff via transparent mix on object coords
        nt = NT(rm); out = [n_ for n_ in nt.n if n_.type == 'OUTPUT_MATERIAL'][0]
        em = nt.n['Emission']; tc = nt.new('ShaderNodeTexCoord'); ln = nt.new('ShaderNodeVectorMath', operation='LENGTH')
        nt.l.new(tc.outputs['Object'], ln.inputs[0]); mr = nt.new('ShaderNodeMapRange', i_1=1.0, i_2=0.0)
        nt.l.new(ln.outputs['Value'], mr.inputs[0]); pw = nt.new('ShaderNodeMath', operation='POWER', i_1=2.0); nt.ln(mr, pw)
        tr = nt.new('ShaderNodeBsdfTransparent'); mx = nt.new('ShaderNodeMixShader')
        nt.ln(pw, mx, 0, 0); nt.ln(tr, mx, 0, 1); nt.ln(em, mx, 0, 2); nt.ln(mx, out, 0, 0)
        set_mat(d, rm); rg.append(rm)
    c = camera(60, (1, 20000))
    def upd(f):
        campath(c, f, [(1, (0, -1650, 170), (0, 0, 175), 52), (110, (-60, -1600, 190), (0, 0, 180), 52),
                       (282, (30, -1560, 200), (0, 0, 195), 54)])
        outline.data.bevel_factor_end = eio(f / 28)
        # beam + load
        vis_b = 1.0 if f < 112 else 0.0
        beam.hide_render = f >= 116 or f < 14; load.hide_render = beam.hide_render
        lx = lerp(-520, 0, eio((f - 30) / 40))
        load.location.x = lx; load.location.y = -1
        sag = 46 * eio((f - 55) / 40)
        V = BV0.copy(); V[:, 2] -= sag * np.clip(1 - (V[:, 0] / 430.0) ** 2, 0, 1)
        beam.data.vertices.foreach_set('co', V.ravel()); beam.data.update()
        load.location.z = -sag * max(0, 1 - (lx / 430.0) ** 2)
        bm_m.node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value = 4.0 * eio((f - 70) / 25)
        # pillars try (rise), then fade
        for i, p in enumerate(pillars):
            k = eio((f - 82 - i * 4) / 18)
            p.scale.z = max(0.001, k * (352 - p['g']))
            p.hide_render = f < 82 or f > 128
        pf.outputs[0].default_value = 0.6 * (1 - eio((f - 112) / 14))
        # arch draws
        k = eio((f - 116) / 38)
        for a in (aL, aR): a.data.bevel_factor_end = k
        set_emis(or_m, 6.0 * min(1, k * 3) + (3.0 * eio((f - 170) / 20)))
        set_emis(dk_m, 1.6 * eio((f - 140) / 22))
        for o_ in colsc + [deck]: o_.hide_render = f < 140
        # pulses
        on = eio((f - 168) / 10)
        set_emis(pul_m, 14 * on)
        for i, p in enumerate(pulses):
            side = -1 if i % 2 else 1
            t = ((f - 168) / 46.0 + (i // 2) / 6.0) % 1.0
            x = side * ARCH_HALF * t
            p.location = (x, -46, zb(x) + 6)
            p.scale = (1, 1, 1) if f >= 168 else (0.001,) * 3
        set_emis(th_m, 9 * eio((f - 196) / 20))
        for a in arrows: a.hide_render = f < 196
        for m in rg: set_emis(m, (6.0 + 2.0 * math.sin(f * 0.25)) * eio((f - 206) / 25))
        trk('springL', f, (-ARCH_HALF, -42, ZS)); trk('springR', f, (ARCH_HALF, -42, ZS)); trk('crown', f, (0, -42, zt(0)))
        trk('beam', f, (0, -42, 350 - sag)); trk('pil', f, (0, -42, 180)); trk('deck', f, (0, -42, 354))
    UPD = upd


# ---- S06: fort stone arch, every stone presses the next ----
def stone_mat(name, base=(0.36, 0.3, 0.23)):
    m, nt = mat_new(name)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.85)
    tc = nt.new('ShaderNodeTexCoord')
    nz = nt.new('ShaderNodeTexNoise', i_Scale=3.0, i_Detail=10, i_Roughness=0.7); nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=6.0); nt.l.new(tc.outputs['Object'], vo.inputs['Vector'])
    cr = nt.new('ShaderNodeValToRGB'); nt.l.new(nz.outputs['Fac'], cr.inputs[0])
    cr.color_ramp.elements[0].color = (base[0] * 0.55, base[1] * 0.55, base[2] * 0.55, 1); cr.color_ramp.elements[1].color = (*base, 1)
    nt.l.new(cr.outputs[0], p.inputs['Base Color'])
    ad = nt.new('ShaderNodeMath', operation='ADD'); nt.l.new(nz.outputs['Fac'], ad.inputs[0]); nt.l.new(vo.outputs['Distance'], ad.inputs[1])
    bp = nt.new('ShaderNodeBump', i_Strength=0.5, i_Distance=0.05); nt.ln(ad, bp, 0, 'Height'); nt.l.new(bp.outputs[0], p.inputs['Normal'])
    ev = nt.new('ShaderNodeValue', name='glow'); ev.outputs[0].default_value = 0.0
    p.inputs['Emission Color'].default_value = (*ORANGE, 1); nt.l.new(ev.outputs[0], p.inputs['Emission Strength'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def block(name, x0, x1, z0, z1, y0, y1, mat, bev=0.04, jitter=0.0):
    V = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    o = mesh_np(name, V, [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], mat)
    if bev:
        b = o.modifiers.new('bv', 'BEVEL'); b.width = bev; b.segments = 2
    return o


def sh_stone():
    global UPD
    schem_world((0.004, 0.006, 0.011))
    R1, R2, D = 3.2, 4.7, 2.2
    NV = 15
    vmats = []
    vous = []
    for i in range(NV):
        a0 = math.pi * i / NV + 0.006; a1 = math.pi * (i + 1) / NV - 0.006
        V = []
        for (r, a) in ((R1, a0), (R1, a1), (R2, a1), (R2, a0)):
            V.append((r * math.cos(a), -D / 2, 4.0 + r * math.sin(a)))
        V += [(v[0], D / 2, v[2]) for v in V]
        m = stone_mat(f'vs{i}', (0.42, 0.35, 0.27))
        o = mesh_np(f'vous{i}', V, [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], m)
        b = o.modifiers.new('bv', 'BEVEL'); b.width = 0.05; b.segments = 2
        vmats.append(m); vous.append(o)
    wm = stone_mat('wall', (0.3, 0.26, 0.21))
    r = random.Random(4)
    for row in range(16):
        z0 = row * 0.62; z1 = z0 + 0.58
        off = 0.6 if row % 2 else 0.0
        x = -10.5 - off
        while x < 10.5:
            w = r.uniform(0.9, 1.5); xc = x + w / 2; zc = (z0 + z1) / 2
            inside = (abs(xc) < R2 + 0.15 and zc < 4.0) or (math.hypot(xc, zc - 4.0) < R2 + 0.15 and zc >= 4.0)
            if not inside:
                block('wb', x + 0.03, x + w - 0.03, z0, z1, -D / 2 + r.uniform(0, 0.06), D / 2, wm, 0.03)
            x += w
    pm = stone_mat('pier', (0.34, 0.29, 0.23))
    pms = []
    for sx in (-1, 1):
        for row in range(6):
            z0 = row * 0.66; m_ = stone_mat(f'pr{sx}{row}', (0.36, 0.3, 0.24)); pms.append((sx, row, m_))
            block('pierb', sx * R1 if sx > 0 else -R2, sx * R2 if sx > 0 else -R1, z0, z0 + 0.62, -D / 2, D / 2, m_, 0.04)
    ground = plane('ground', 60, 40, (0, 0, 0)); set_mat(ground, stone_mat('gnd', (0.12, 0.11, 0.1)))
    # lights
    l1 = bpy.data.lights.new('key', 'AREA'); l1.energy = 1200; l1.size = 6; l1.color = (1.0, 0.8, 0.6)
    lo = link(bpy.data.objects.new('key', l1)); look(lo, (-9, -10, 12), (0, 0, 4))
    l2 = bpy.data.lights.new('fill', 'AREA'); l2.energy = 600; l2.size = 10; l2.color = (0.5, 0.65, 1.0)
    lo2 = link(bpy.data.objects.new('fill', l2)); look(lo2, (12, -8, 5), (0, 0, 4))
    c = camera(35, (0.05, 500))
    order = [7]
    for k in range(1, 8): order += [7 - k, 7 + k]
    def upd(f):
        campath(c, f, [(1, (-3.0, -19.5, 3.2), (0, 0, 4.3), 35), (112, (-1.2, -15.0, 3.6), (0, 0, 4.5), 36)], ease_all=eio)
        for j, i in enumerate(order):
            t0 = 10 + (j + 1) // 2 * 7
            set_glow(vmats[i], 0.9 * eio((f - t0) / 8) * (0.75 + 0.25 * math.sin((f - t0) * 0.3)))
        for sx, row, m_ in pms:
            t0 = 10 + 8 * 7 + (5 - row) * 4
            set_glow(m_, 0.8 * eio((f - t0) / 8))
        trk('key', f, (0, -D / 2, 4.0 + R2)); trk('spL', f, (-R2, -D / 2, 4.0)); trk('spR', f, (R2, -D / 2, 4.0))
    UPD = upd


# ---- S07: hollow steel box + concrete, then the can test ----
def can_mesh(name, r=0.6, h=1.6, seg=40, rings=28):
    V = []
    for j in range(rings + 1):
        z = h * j / rings
        for i in range(seg):
            a = 2 * math.pi * i / seg; V.append((r * math.cos(a), r * math.sin(a), z))
    V.append((0, 0, 0)); ci = len(V) - 1
    F = []
    for j in range(rings):
        for i in range(seg):
            a = j * seg + i; b = j * seg + (i + 1) % seg
            F.append((a, b, b + seg, a + seg))
    F2 = [(ci, (i + 1) % seg, i) for i in range(seg)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(V, [], [tuple(f) for f in F] + F2); me.update()
    o = link(bpy.data.objects.new(name, me)); smooth(o)
    sol = o.modifiers.new('s', 'SOLIDIFY'); sol.thickness = 0.02
    return o, np.array(V, np.float32)


def can_mat(name):
    m, nt = mat_new(name)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.25, i_Metallic=1.0)
    tc = nt.new('ShaderNodeTexCoord'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sp.inputs[0])
    band = nt.new('ShaderNodeMapRange', i_1=0.25, i_2=0.27); nt.l.new(sp.outputs['Z'], band.inputs[0])
    band2 = nt.new('ShaderNodeMapRange', i_1=1.35, i_2=1.33); nt.l.new(sp.outputs['Z'], band2.inputs[0])
    mn = nt.new('ShaderNodeMath', operation='MINIMUM'); nt.ln(band, mn, 0, 0); nt.ln(band2, mn, 0, 1)
    mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(mn, mx, 0, 0)
    mx.inputs[6].default_value = (0.8, 0.8, 0.82, 1); mx.inputs[7].default_value = (0.75, 0.2, 0.03, 1)
    nt.l.new(mx.outputs[2], p.inputs['Base Color'])
    mt = nt.new('ShaderNodeMapRange', i_3=1.0, i_4=0.3); nt.ln(mn, mt); nt.l.new(mt.outputs[0], p.inputs['Metallic'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def sh_box():
    global UPD
    schem_world((0.01, 0.014, 0.022))
    sm = steel_mat('boxsteel', (0.33, 0.35, 0.37), haze=(0, 0, 0), hk=0.0)
    cm = concrete_mat('fill', (0.5, 0.49, 0.46), haze=(0, 0, 0), hk=0.0)
    # part A: hollow box (4 plates), axis along X
    o_, t = 1.5, 0.14
    A = link(bpy.data.objects.new('boxA', None))
    for (y0, y1, z0, z1) in ((-o_, o_, -o_, -o_ + t), (-o_, o_, o_ - t, o_), (-o_, -o_ + t, -o_, o_), (o_ - t, o_, -o_, o_)):
        b = block('plate', 0, 9, z0, z1, y0, y1, sm, 0.02); b.parent = A
    # stiffeners inside
    for x in (2.5, 5.5):
        for (y0, y1, z0, z1) in ((-o_ + t, o_ - t, -o_ + t, -o_ + t + 0.25),):
            pass
    fill = block('fillc', 0.02, 8.98, -o_ + t, -o_ + t + 0.001, -o_ + t + 0.005, o_ - t - 0.005, cm, 0.0); fill.parent = A
    FV = np.array([v.co[:] for v in fill.data.vertices], np.float32)
    l1 = bpy.data.lights.new('key', 'AREA'); l1.energy = 900; l1.size = 4; l1.color = (1.0, 0.85, 0.7)
    lo = link(bpy.data.objects.new('key', l1)); look(lo, (-5, -6, 6), (2, 0, 0))
    l2 = bpy.data.lights.new('rim', 'AREA'); l2.energy = 700; l2.size = 3; l2.color = (1.0, 0.45, 0.15)
    lo2 = link(bpy.data.objects.new('rim', l2)); look(lo2, (6, 5, 3), (2, 0, 0))
    # part B: cans (placed far away)
    BX = 100.0
    base = block('plateB', BX - 4, BX + 4, -0.3, 0.0, -2.2, 2.2, sm, 0.03)
    canL, VL = can_mesh('canL'); canR, VR = can_mesh('canR')
    canL.location = (BX - 1.6, 0, 0); canR.location = (BX + 1.6, 0, 0)
    set_mat(canL, can_mat('canmL')); set_mat(canR, can_mat('canmR'))
    core = bpy.data.objects.new('core', bpy.data.meshes.new('core')); link(core)
    bmc = bmesh.new(); bmesh.ops.create_cone(bmc, cap_ends=True, segments=40, radius1=0.57, radius2=0.57, depth=1.5, matrix=Matrix.Translation((0, 0, 0.77)))
    bmc.to_mesh(core.data); bmc.free(); core.location = (BX + 1.6, 0, 0); set_mat(core, cm)
    platL = block('platL', -1.0, 1.0, 0, 0.5, -1.0, 1.0, sm, 0.03); platR = block('platR', -1.0, 1.0, 0, 0.5, -1.0, 1.0, sm, 0.03)
    rodm = principled_mat('rod', (0.8, 0.8, 0.82), 0.12, 1.0)
    rodL = block('rodL', -0.25, 0.25, 0.5, 6.0, -0.25, 0.25, rodm, 0.05); rodR = block('rodR', -0.25, 0.25, 0.5, 6.0, -0.25, 0.25, rodm, 0.05)
    rodL.parent = platL; rodR.parent = platR
    platL.location = (BX - 1.6, 0, 1.6); platR.location = (BX + 1.6, 0, 2.6)
    for nm, e, sz, col, lp in (('keyB', 1400, 5, (1.0, 0.88, 0.75), (BX - 5, -7, 7)), ('rimB', 900, 4, (1.0, 0.45, 0.15), (BX + 6, 4, 4)), ('fillB', 300, 8, (0.5, 0.65, 1.0), (BX + 7, -6, 3))):
        lb = bpy.data.lights.new(nm, 'AREA'); lb.energy = e; lb.size = sz; lb.color = col
        lob = link(bpy.data.objects.new(nm, lb)); look(lob, lp, (BX, 0, 1))
    frame_m = principled_mat('frame', (0.6, 0.3, 0.05), 0.5)
    block('beamTop', BX - 4, BX + 4, 5.0, 5.8, -0.8, 0.8, frame_m, 0.05)
    for sx in (-1, 1): block('post', BX + sx * 3.8 - 0.3, BX + sx * 3.8 + 0.3, 0, 5.0, -0.5, 0.5, frame_m, 0.05)
    c = camera(35, (0.05, 500))
    CUT = 81
    def upd(f):
        if f < CUT:
            campath(c, f, [(1, (-7.5, -4.2, 2.6), (2.0, 0, -0.4), 30), (80, (-5.6, -2.6, 1.6), (1.5, 0, -0.5), 32)], ease_all=eio)
            k = eio((f - 16) / 52)
            hgt_ = max(0.001, k * (2 * (o_ - t)))
            V = FV.copy(); top = V[:, 2] > (-o_ + t + 0.0005); V[top, 2] = -o_ + t + hgt_
            fill.data.vertices.foreach_set('co', V.ravel()); fill.data.update()
        else:
            g = f - CUT
            campath(c, g, [(0, (BX - 0.4, -10.5, 3.6), (BX, 0, 1.0), 33), (82, (BX, -9.6, 3.2), (BX, 0, 0.95), 34)])
            k = eio((g - 8) / 40)
            hL = lerp(1.6, 0.42, k)
            hR = 1.6 - 0.02 * min(1, max(0, (g - 30) / 8))
            platL.location = (BX - 1.6, 0, hL + 0.0); platR.location = (BX + 1.6, 0, max(hR, lerp(2.6, 1.6, eio((g - 8) / 22))))
            if g > 30: platR.location.z += 0.01 * math.sin(g * 3.0)
            # crush deformation of left can
            ratio = hL / 1.6; amt = 1 - ratio
            V = VL.copy()
            ang = np.arctan2(V[:, 1], V[:, 0]); z = V[:, 2]
            fold = np.sin(z / 1.6 * math.pi * 5 + ang * 3) * 0.5 + 0.5
            rr = 1 + amt * (0.35 * np.sin(ang * 6 + z * 7) * np.sin(z / 1.6 * math.pi) + 0.22 * fold)
            V[:, 0] *= rr; V[:, 1] *= rr; V[:, 2] = z * ratio + np.sin(ang * 4 + z * 5) * 0.05 * amt
            canL.data.vertices.foreach_set('co', V.ravel()); canL.data.update()
        trk('box', f, (0, -o_, o_)); trk('canL', f, (BX - 1.6, -0.6, 1.7)); trk('canR', f, (BX + 1.6, -0.6, 1.7))
        trk('canLb', f, (BX - 1.6, -0.6, 0)); trk('canRb', f, (BX + 1.6, -0.6, 0))
    UPD = upd


# ---- S12: zone V, fractured rock, rock bolts ----
def sh_rock():
    global UPD
    schem_world((0.006, 0.009, 0.016))
    # slope block: top surface z = 0.8*x + noise over x in [-20,20], y in [-14,14]; bottom z=-20
    nx, ny = 81, 57
    xs = np.linspace(-20, 20, nx); ys = np.linspace(-14, 14, ny)
    rng = np.random.default_rng(5)
    def top(x, y): return 6 + 0.75 * x + 0.9 * np.sin(x * 0.45 + y * 0.3) + 0.5 * np.sin(y * 0.7 + x * 0.2) + 0.15 * np.sin(x * 1.9 + y * 1.3)
    X, Y = np.meshgrid(xs, ys); Z = top(X, Y)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    i = np.arange(nx - 1); I, J = np.meshgrid(i, np.arange(ny - 1)); a = (J * nx + I).ravel()
    F = np.stack([a, a + 1, a + nx + 1, a + nx], -1)
    rock_top = mesh_np('rocktop', V, F, None); smooth(rock_top)
    tm = stone_mat('rtop', (0.25, 0.22, 0.19)); set_mat(rock_top, tm)
    # front cut face (y=-14) as a separate mesh with crack shader
    fv = []
    for x in xs: fv += [(x, -14, float(top(x, -14))), (x, -14, -20.0)]
    ff = [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2) for k in range(nx - 1)]
    face = mesh_np('cutface', fv, ff)
    side_v = []
    for y in ys: side_v += [(20, y, float(top(20, y))), (20, y, -20.0)]
    side = mesh_np('cutside', side_v, [(2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1) for k in range(ny - 1)])
    cm_, nt = mat_new('crackface')
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.8); p.inputs['Base Color'].default_value = (0.05, 0.06, 0.075, 1)
    tc = nt.new('ShaderNodeTexCoord')
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=0.16); vo.feature = 'DISTANCE_TO_EDGE'
    nz = nt.new('ShaderNodeTexNoise', i_Scale=0.3, i_Detail=4); nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    mixv = nt.new('ShaderNodeMix', data_type='VECTOR', i_0=0.25); nt.l.new(tc.outputs['Object'], mixv.inputs[4]); nt.l.new(nz.outputs['Color'], mixv.inputs[5])
    nt.l.new(mixv.outputs[1], vo.inputs['Vector'])
    cr = nt.new('ShaderNodeMapRange', i_1=0.035, i_2=0.0); nt.l.new(vo.outputs['Distance'], cr.inputs[0])
    cv = nt.new('ShaderNodeValue', name='crack'); cv.outputs[0].default_value = 0.0
    mul = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(cr, mul, 0, 0); nt.ln(cv, mul, 0, 1)
    ccol = nt.new('ShaderNodeMix', data_type='RGBA'); ccv = nt.new('ShaderNodeValue', name='ccol'); nt.ln(ccv, ccol, 0, 0)
    ccol.inputs[6].default_value = (1.0, 0.12, 0.05, 1); ccol.inputs[7].default_value = (0.35, 0.6, 1.0, 1)
    em = nt.new('ShaderNodeEmission'); nt.l.new(ccol.outputs[2], em.inputs[0]); nt.ln(mul, em, 0, 1)
    # strata lines
    wv = nt.new('ShaderNodeTexWave', i_Scale=0.12, i_Distortion=2.0); wv.bands_direction = 'Z'; nt.l.new(tc.outputs['Object'], wv.inputs['Vector'])
    cr2 = nt.new('ShaderNodeValToRGB'); nt.l.new(wv.outputs['Fac'], cr2.inputs[0])
    cr2.color_ramp.elements[0].color = (0.035, 0.045, 0.06, 1); cr2.color_ramp.elements[1].color = (0.07, 0.085, 0.1, 1)
    nt.l.new(cr2.outputs[0], p.inputs['Base Color'])
    ad = nt.new('ShaderNodeAddShader'); nt.ln(p, ad, 0, 0); nt.ln(em, ad, 0, 1)
    tr = nt.new('ShaderNodeBsdfTransparent'); fv_ = nt.new('ShaderNodeValue', name='xray'); fv_.outputs[0].default_value = 1.0
    mx = nt.new('ShaderNodeMixShader'); nt.ln(fv_, mx, 0, 0); nt.ln(tr, mx, 0, 1); nt.ln(ad, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    cm_.blend_method = 'BLEND'
    set_mat(face, cm_); set_mat(side, cm_)
    # foundation + arch stub
    cm = concrete_mat('fnd', (0.5, 0.48, 0.45), haze=(0, 0, 0), hk=0.0)
    fnd = block('foundation', -9, -1, float(top(-5, 0)) - 3, float(top(-5, 0)) + 3, -6, 6, cm, 0.1)
    stub = Beams(); x0 = -5; z0 = float(top(-5, 0)) + 3
    for y in (-3.5, 3.5):
        stub.add((x0, y, z0), (x0 - 10, y, z0 + 14), 2.2, 2.4, up=(0, 1, 0))
    sm = steel_mat('stub', haze=(0, 0, 0), hk=0.0); stub.obj('stub', sm, 0.1)
    # bolts: grid on the slope, driven along -normal (into rock)
    bolt_m = emis('bolt', ORANGE, 7.0)
    bolts = []
    k = 0
    for gx in np.linspace(-15, 17, 7):
        for gy in np.linspace(-11, 11, 5):
            if -10 < gx < 0 and abs(gy) < 7: continue
            z = float(top(gx, gy))
            dzdx = 0.75
            n = Vector((-dzdx, 0, 1)).normalized()
            L = 12.0
            bv = Beams(); bv.add((0, 0, 0), tuple(-n * L), 0.28, 0.28, up=(0, 1, 0), tag=0)
            bv.add((0, 0, 0), tuple(n * 0.25), 1.0, 1.0, up=(0, 1, 0), tag=0)
            bo = bv.obj(f'bolt{k}', bolt_m); bo['p'] = (gx, gy, z); bo['n'] = tuple(n)
            bolts.append(bo); k += 1
    r = random.Random(2); order = list(range(len(bolts))); r.shuffle(order)
    l1 = bpy.data.lights.new('key', 'AREA'); l1.energy = 25000; l1.size = 20; l1.color = (0.9, 0.85, 0.8)
    lo = link(bpy.data.objects.new('key', l1)); look(lo, (-25, -30, 40), (0, 0, 0))
    grp = [rock_top, face, side, fnd]
    c = camera(30, (0.1, 1000))
    def upd(f):
        campath(c, f, [(1, (-30, -62, 34), (1, 0, 2), 30), (90, (-20, -66, 30), (1, 0, 2), 30), (189, (-6, -60, 26), (2, 0, 2), 31)], ease_all=None)
        q = (1 - eio((f - 80) / 15)) * eio(f / 6)
        if q > 0.01: c.location += shake(f, 0.9 * q, 5, 2.2)
        nt.n['crack'].outputs[0].default_value = (2.5 + 2.0 * math.sin(f * 0.6)) * eio((f - 8) / 20)
        nt.n['ccol'].outputs[0].default_value = eio((f - 150) / 30)
        nt.n['xray'].outputs[0].default_value = 1.0 - 0.55 * eio((f - 84) / 14)
        for j, idx in enumerate(order):
            b = bolts[idx]; t0 = 92 + j * 2.6
            kk = eio((f - t0) / 9)
            p = Vector(b['p']); n = Vector(b['n'])
            b.location = p + n * (12.5 * (1 - kk))
            b.hide_render = f < t0
        trk('slope', f, (8, -14, float(top(8, -14)))); trk('fnd', f, (-5, -6, float(top(-5, 0)) + 3)); trk('face', f, (0, -14, -6))
    UPD = upd


BUILD.update({'S05': sh_schem_arch, 'S06': sh_stone, 'S07': sh_box, 'S12': sh_rock})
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
