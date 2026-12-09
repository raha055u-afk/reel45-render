import bpy, sys, os, math, json, random
import numpy as np
from mathutils import Vector, Euler, Matrix, Quaternion

argv = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = argv[0], argv[1], float(argv[2]), int(argv[3])
FRAME = int(argv[4]) if len(argv) > 4 else None
A = os.environ.get('ASSETS', '/home/user/reel52/assets')
OUT = os.environ.get('OUT', f'/home/user/reel52/st')
LOW = bool(os.environ.get('LOWMEM'))
SHOTS = {'S01': (0, 72), 'S02': (72, 118), 'S03': (118, 150), 'S04': (150, 196), 'S05': (196, 318),
         'S06': (318, 420), 'S07': (420, 505), 'S08': (505, 568), 'S09': (568, 700), 'S10': (700, 795),
         'S11': (795, 843), 'S12': (843, 950), 'S13': (950, 1125)}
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
S.cycles.use_denoising = True
S.cycles.denoiser = 'OPENIMAGEDENOISE'
S.cycles.max_bounces = 6
S.cycles.diffuse_bounces = 3
S.cycles.glossy_bounces = 3
S.cycles.transmission_bounces = 6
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
def grid_mesh(name, Z, sx, sy, uv_rect=(0, 0, 1, 1)):
    ny, nx = Z.shape
    xs = np.linspace(-sx / 2, sx / 2, nx, dtype=np.float32); ys = np.linspace(sy / 2, -sy / 2, ny, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    co = np.stack([X, Y, Z.astype(np.float32)], -1).reshape(-1, 3)
    idx = np.arange(nx * ny, dtype=np.int32).reshape(ny, nx)
    q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(co)); me.vertices.foreach_set('co', co.ravel())
    nf = len(q)
    me.loops.add(nf * 4); me.loops.foreach_set('vertex_index', q.ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set('loop_start', np.arange(0, nf * 4, 4, dtype=np.int32))
    me.polygons.foreach_set('loop_total', np.full(nf, 4, dtype=np.int32))
    u0, v0, u1, v1 = uv_rect
    U = (u0 + (X + sx / 2) / sx * (u1 - u0)).ravel(); Vv = (v0 + (Y + sy / 2) / sy * (v1 - v0)).ravel()
    uv = np.stack([U, Vv], -1).astype(np.float32)
    me.uv_layers.new(name='UVMap')
    me.uv_layers[0].data.foreach_set('uv', uv[q.ravel()].ravel())
    me.update(calc_edges=True)
    me.polygons.foreach_set('use_smooth', np.ones(nf, dtype=bool))
    me.update()
    return link(bpy.data.objects.new(name, me))


TER = {}


def up_bilinear(a, ny, nx):
    yy = np.linspace(0, a.shape[0] - 1, ny); xx = np.linspace(0, a.shape[1] - 1, nx)
    y0 = np.floor(yy).astype(int); x0 = np.floor(xx).astype(int)
    y1 = np.minimum(y0 + 1, a.shape[0] - 1); x1 = np.minimum(x0 + 1, a.shape[1] - 1)
    fy = (yy - y0)[:, None].astype(np.float32); fx = (xx - x0)[None, :].astype(np.float32)
    return ((a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx) * (1 - fy) + (a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx) * fy).astype(np.float32)


def up_smooth(r, ny, nx, k):
    yy = np.arange(ny) / k; xx = np.arange(nx) / k
    y0 = yy.astype(int); x0 = xx.astype(int)
    fy = yy - y0; fx = xx - x0; fy = fy * fy * (3 - 2 * fy); fx = fx * fx * (3 - 2 * fx)
    fy = fy[:, None].astype(np.float32); fx = fx[None, :].astype(np.float32)
    return ((r[y0][:, x0] * (1 - fx) + r[y0][:, x0 + 1] * fx) * (1 - fy) + (r[y0 + 1][:, x0] * (1 - fx) + r[y0 + 1][:, x0 + 1] * fx) * fy).astype(np.float32)


def terrain(name, ez=1.0, grid=None, sub=None, center='peak'):
    meta = open(f'{A}/terrain/{name}_meta.txt').read().split()
    mpp = float(meta[0])
    g = np.load(f'{A}/terrain/{name}_g{grid or int(os.environ.get("TGRID", 512 if LOW else 1024))}.npy')
    full = np.load(f'{A}/terrain/{name}_g1024.npy')
    sp = mpp * 2 * (1024 / g.shape[1]) / 1000.0   # km per grid cell
    ny, nx = g.shape
    j, i = np.unravel_index(full.argmax(), full.shape)
    pj, pi = j * ny / full.shape[0], i * nx / full.shape[1]
    uv = (0, 0, 1, 1)
    if sub is None and os.environ.get('TSUB') and name == 'ev': sub = [float(v) for v in os.environ['TSUB'].split(',')]
    if sub:   # sub = (i0,i1,j0,j1) in fraction
        a0, a1, b0, b1 = [int(round(v)) for v in (sub[0] * nx, sub[1] * nx, sub[2] * ny, sub[3] * ny)]
        uv = (a0 / (nx - 1), 1 - b1 / (ny - 1), a1 / (nx - 1), 1 - b0 / (ny - 1))
        g = g[b0:b1 + 1, a0:a1 + 1]; pi -= a0; pj -= b0; ny, nx = g.shape
    ups = int(os.environ.get('UPS', 2 if name == 'ev' and not LOW else 1))
    if ups > 1:
        g = up_bilinear(g, ny * ups, nx * ups); sp /= ups; pi *= ups; pj *= ups; ny, nx = g.shape
    if name == 'ev':
        b = g.copy()
        for _ in range(3):
            b = (np.roll(b, 1, 0) + np.roll(b, -1, 0) + np.roll(b, 1, 1) + np.roll(b, -1, 1) + b * 2) / 6
            b = (np.roll(b, 2, 0) + np.roll(b, -2, 0) + np.roll(b, 2, 1) + np.roll(b, -2, 1) + b * 2) / 6
        g = g + float(os.environ.get('USH', 0.8)) * (g - b)
        rs = np.random.default_rng(11); det = np.zeros_like(g)
        gy, gx = np.gradient(g, sp * 1000); slope = np.clip(np.hypot(gx, gy), 0, 2.5)
        for k, amp in [(64, 10.0), (32, 6.0), (16, 3.0), (8, 1.5)]:
            r = rs.random((ny // k + 3, nx // k + 3)).astype(np.float32)
            zz = up_smooth(r, ny, nx, k)
            det += (1 - np.abs(2 * zz - 1)) * amp
        g = g + det * (0.25 + slope * 0.6)
    sx, sy = (nx - 1) * sp, (ny - 1) * sp
    Z = g / 1000.0 * ez
    ob = grid_mesh(name, Z, sx, sy, uv)
    px = -sx / 2 + pi * sp; py = sy / 2 - pj * sp
    ob.location = (-px, -py, 0)
    TER[name] = dict(sp=sp, sx=sx, sy=sy, peak=float(full.max()) / 1000 * ez, ob=ob, g=g, ez=ez, off=(-px, -py))
    return ob


def terrain_h(name, x, y):
    T = TER[name]; g = T['g']; ny, nx = g.shape
    lx, ly = x - T['off'][0], y - T['off'][1]
    i = (lx + T['sx'] / 2) / T['sp']; j = (T['sy'] / 2 - ly) / T['sp']
    i = min(max(i, 0), nx - 1.001); j = min(max(j, 0), ny - 1.001)
    i0, j0 = int(i), int(j); fi, fj = i - i0, j - j0
    h = (g[j0, i0] * (1 - fi) * (1 - fj) + g[j0, i0 + 1] * fi * (1 - fj) + g[j0 + 1, i0] * (1 - fi) * fj + g[j0 + 1, i0 + 1] * fi * fj)
    return h / 1000 * T['ez']


def terrain_mat(name, haze=(0.62, 0.72, 0.85), hk=0.02, hs=1.0, sat=1.12, bump=0.5, water=False, snowboost=1.0):
    m, nt = mat_new('T_' + name)
    uv = nt.new('ShaderNodeUVMap')
    it = nt.new('ShaderNodeTexImage'); it.image = img(f'{A}/terrain/{name}_img.jpg'); it.interpolation = 'Cubic'
    it.extension = 'EXTEND'
    nt.ln(uv, it)
    hsv = nt.new('ShaderNodeHueSaturation', i_Saturation=sat, i_Value=1.0); nt.l.new(it.outputs[0], hsv.inputs['Color'])
    gam = nt.new('ShaderNodeGamma', i_Gamma=1.08); nt.ln(hsv, gam)
    col = gam.outputs[0]
    # snow brightening
    bw = nt.new('ShaderNodeRGBToBW'); nt.l.new(it.outputs[0], bw.inputs[0])
    sm = nt.new('ShaderNodeMapRange', i_1=0.5, i_2=0.75); nt.ln(bw, sm)
    mixs = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(sm.outputs[0], mixs.inputs[0])
    nt.l.new(col, mixs.inputs[6]); mixs.inputs[7].default_value = (0.92 * snowboost, 0.95 * snowboost, 1.0 * snowboost, 1)
    sm2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.55 if snowboost > 0 else 0.0); nt.ln(sm, sm2); nt.l.new(sm2.outputs[0], mixs.inputs[0])
    col = mixs.outputs[2]
    p = nt.new('ShaderNodeBsdfPrincipled')
    rr = nt.new('ShaderNodeMapRange', i_3=0.92, i_4=0.42); nt.l.new(sm.outputs[0], rr.inputs[0]); nt.l.new(rr.outputs[0], p.inputs['Roughness'])
    hi = nt.new('ShaderNodeTexImage'); hi.image = img(f'{A}/terrain/{name}_h16.png', nc=True); hi.interpolation = 'Cubic'
    hi.extension = 'EXTEND'; nt.ln(uv, hi)
    bp = nt.new('ShaderNodeBump', i_Strength=bump, i_Distance=0.02)
    nt.l.new(hi.outputs[0], bp.inputs['Height'])
    nn = nt.new('ShaderNodeTexNoise', i_Scale=60.0, i_Detail=8.0)
    nt.ln(uv, nn)
    bp2 = nt.new('ShaderNodeBump', i_Strength=0.12, i_Distance=0.01); nt.l.new(nn.outputs[0], bp2.inputs['Height'])
    nt.l.new(bp2.outputs[0], bp.inputs['Normal'])
    nt.l.new(bp.outputs[0], p.inputs['Normal'])
    sxn = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(bp.outputs[0], sxn.inputs[0])
    stp = nt.new('ShaderNodeMapRange', i_1=0.62, i_2=0.42, i_3=0.0, i_4=0.85); nt.l.new(sxn.outputs[2], stp.inputs[0])
    rn = nt.new('ShaderNodeTexNoise', i_Scale=300.0, i_Detail=10.0); nt.ln(uv, rn)
    rc = nt.new('ShaderNodeValToRGB'); nt.ln(rn, rc)
    rc.color_ramp.elements[0].color = (0.05, 0.045, 0.04, 1); rc.color_ramp.elements[1].color = (0.28, 0.24, 0.2, 1)
    rk = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(stp, rk); nt.l.new(col, rk.inputs[6]); nt.l.new(rc.outputs[0], rk.inputs[7])
    col = rk.outputs[2]
    if water:
        geo = nt.new('ShaderNodeNewGeometry'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Position'], sep.inputs[0])
        wl = nt.new('ShaderNodeValue', name='WL'); wl.outputs[0].default_value = -10
        d = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.l.new(wl.outputs[0], d.inputs[0]); nt.l.new(sep.outputs[2], d.inputs[1])
        f = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=1.4, i_3=0.0, i_4=1.0); nt.ln(d, f)
        f0 = nt.new('ShaderNodeMath', operation='GREATER_THAN', i_1=0.0); nt.ln(d, f0)
        f2 = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.ln(f, f2); nt.l.new(f0.outputs[0], f2.inputs[1])
        f3 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.6); nt.ln(f0, f3)
        f4 = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(f3, f4); nt.l.new(f.outputs[0], f4.inputs[1])
        f5 = nt.new('ShaderNodeMath', operation='MINIMUM', i_1=1.0); nt.ln(f4, f5)
        # caustics
        vo = nt.new('ShaderNodeTexVoronoi', i_Scale=1.2); vo.voronoi_dimensions = '4D'; vo.feature = 'DISTANCE_TO_EDGE'
        vo.name = 'caus'
        nt.l.new(geo.outputs['Position'], vo.inputs['Vector'])
        cr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.08, i_3=1.0, i_4=0.0); nt.l.new(vo.outputs['Distance'], cr.inputs[0])
        nearsurf = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=1.0, i_3=1.0, i_4=0.0); nt.ln(d, nearsurf)
        cm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(cr, cm); nt.ln(nearsurf, cm, 0, 1)
        cm2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(cm, cm2); nt.ln(f0, cm2, 0, 1)
        uw = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(f5, uw); nt.l.new(col, uw.inputs[6])
        uw.inputs[7].default_value = (0.01, 0.07, 0.1, 1)
        ad = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='ADD'); nt.ln(cm2, ad)
        nt.l.new(uw.outputs[2], ad.inputs[6]); ad.inputs[7].default_value = (0.25, 0.55, 0.6, 1)
        col = ad.outputs[2]
    nt.l.new(col, p.inputs['Base Color'])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    add_haze(m, haze, hk, hs)
    return m


def cloud_layer(z, size, scale=3.0, dens=0.5, seed=0.0, name='cl', col=(1, 1, 1), loc=(0, 0)):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(loc[0], loc[1], z))
    ob = bpy.context.object; ob.name = name
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    n = nt.new('ShaderNodeTexNoise', i_Scale=scale, i_Detail=10.0, i_Roughness=0.7, i_Distortion=0.3, name='cn')
    n.noise_dimensions = '4D'; n.inputs['W'].default_value = seed
    vm = nt.new('ShaderNodeVectorMath', operation='SCALE', i_3=2.0 / size)
    nt.l.new(tc.outputs['Object'], vm.inputs[0])
    nt.l.new(vm.outputs[0], n.inputs['Vector'])
    cr = nt.new('ShaderNodeMapRange', i_1=0.56 - dens * 0.14, i_2=0.6 - dens * 0.1); nt.l.new(n.outputs[0], cr.inputs[0])
    gr = nt.new('ShaderNodeTexGradient'); gr.gradient_type = 'SPHERICAL'; nt.l.new(vm.outputs[0], gr.inputs[0])
    mm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(cr, mm); nt.l.new(gr.outputs[1], mm.inputs[1])
    pw = nt.new('ShaderNodeMath', operation='POWER', i_1=0.6); nt.ln(mm, pw)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=1.0)
    p.inputs['Base Color'].default_value = (*col, 1)
    p.inputs['Subsurface Weight'].default_value = 0.0
    tl = nt.new('ShaderNodeBsdfTranslucent'); tl.inputs[0].default_value = (*col, 1)
    ms = nt.new('ShaderNodeMixShader', i_0=0.35); nt.ln(p, ms, 0, 1); nt.ln(tl, ms, 0, 2)
    tr = nt.new('ShaderNodeBsdfTransparent')
    mx = nt.new('ShaderNodeMixShader'); nt.ln(pw, mx); nt.ln(tr, mx, 0, 1); nt.ln(ms, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    m.blend_method = 'HASHED'
    ob.data.materials.append(m)
    ob.visible_shadow = False
    return ob, n


def write(f):
    S.frame_set(f)
    S.render.filepath = f'{OUT}/{SID}_{f:04d}.jpg'
    bpy.ops.render.render(write_still=True)


# ======================================================================= SHOTS
UPD = None
TRACK = {}


def sh_everest(kind):
    """S01 hero, S02 flood, S10 uplift, S11 quake, S13 dusk CTA"""
    global UPD
    ez = 1.1
    tob = terrain('ev', ez=ez)
    water = kind == 'flood'
    if kind == 'dusk':
        mt = terrain_mat('ev', haze=(0.45, 0.42, 0.55), hk=0.012, hs=0.55, sat=1.0, water=False, snowboost=0.0)
    elif water:
        mt = terrain_mat('ev', haze=(0.62, 0.72, 0.88), hk=0.012, hs=0.9, sat=1.1, water=True, snowboost=0.0)
    else:
        mt = terrain_mat('ev', haze=(0.55, 0.5, 0.55), hk=0.02, hs=0.5, sat=1.1, water=water, snowboost=0.0)
    if not water and os.environ.get('EV2', '1') == '1':
        mt = ev2_mat(kind, ez)
        hz = dict(dusk=((0.45, 0.42, 0.55), 0.012, 0.55)).get(kind, ((0.55, 0.5, 0.55), 0.02, 0.5))
        add_haze(mt, *hz); ev2_setup(tob)
    tob.data.materials.append(mt)
    pk = TER['ev']['peak']
    if kind == 'dusk':
        world_hdri('qwantani_dusk_2_puresky', 0.2, rot=math.radians(200), stars=0.0)
        sn = sun(3.0, 280, 10.0, col=(1.0, 0.42, 0.3), angle=0.6)
    elif kind == 'flood':
        world_hdri('kloofendal_48d_partly_cloudy_puresky', 0.8, rot=math.radians(120))
        sn = sun(30, 140, 4.0, col=(1.0, 0.95, 0.88))
    else:
        world_hdri('qwantani_dusk_2_puresky', 0.25, rot=math.radians(200))
        sn = sun(10 if kind == 'hero' else 16, 150, 9.0 if kind == 'hero' else 6.0, col=(1.0, 0.66, 0.42) if kind == 'hero' else (1.0, 0.8, 0.62), angle=0.5)
    cls = []
    if kind in ('hero', 'dusk', 'uplift'):
        for k, (z, s, d) in enumerate([(6.1, 70, 0.75), (6.9, 70, 0.45)]):
            ob, n = cloud_layer(z, s, scale=2.2 + k, dens=d, seed=k * 3.0, name=f'cl{k}',
                                col=(1, 0.9, 0.85) if kind != 'dusk' else (0.8, 0.75, 0.9))
            cls.append(n)
    c = camera(30, (0.02, 400))
    extra = {}
    if water:
        bpy.ops.mesh.primitive_plane_add(size=600, location=(0, 0, 0))
        wp = bpy.context.object; wp.data.materials.append(water_mat())
        extra['wp'] = wp
    if kind == 'uplift':
        ringm = emission_mat('ring', (0.3, 0.9, 1.0), 12.0)
        rings = []
        for k in range(3):
            bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=0.012, major_segments=128, minor_segments=8)
            r = bpy.context.object; r.data.materials.append(ringm); rings.append(r)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.01, depth=6, location=(0, 0, pk + 3))
        beam = bpy.context.object; beam.data.materials.append(emission_mat('beam', (0.3, 0.9, 1.0), 8))
        extra['rings'] = rings; extra['beam'] = beam
        # tick marks
        tk = emission_mat('tick', (0.3, 0.9, 1.0), 6)
        for k in range(12):
            bpy.ops.mesh.primitive_cube_add(size=1, location=(0.0, 0, pk + 0.25 + k * 0.25))
            t = bpy.context.object; t.scale = (0.12 if k % 4 == 0 else 0.06, 0.006, 0.006); t.data.materials.append(tk)
    if kind == 'quake':
        rocks = []
        rm = rock_mat()
        rr = random.Random(3)
        for k in range(70):
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1)
            r = bpy.context.object
            for v in r.data.vertices: v.co *= 0.7 + 0.6 * rr.random()
            r.data.materials.append(rm)
            s = 0.02 + 0.06 * rr.random() ** 2
            r.scale = (s, s * (0.6 + 0.6 * rr.random()), s * (0.5 + 0.5 * rr.random()))
            rocks.append((r, rr.random(), rr.random(), rr.random() * 0.4, rr.random()))
        extra['rocks'] = rocks

    def upd(f):
        t = (f - 1) / max(1, NF - 1)
        for k, n in enumerate(cls): n.inputs['W'].default_value = k * 3.0 + t * 0.25
        if kind == 'hero':
            a = math.radians(lerp(200, 214, eio(t)))
            d = lerp(17.0, 13.0, eio(t)); h = lerp(8.6, 9.2, eio(t))
            look(c, (math.sin(a) * d, math.cos(a) * d, h), (0, 0, pk - lerp(1.3, 1.0, t)))
            c.data.lens = 42
        elif kind == 'flood':
            wl = lerp(3.0, 9.6, ease(t / 0.92))
            mt.node_tree.nodes['WL'].outputs[0].default_value = wl
            mt.node_tree.nodes['caus'].inputs['W'].default_value = t * 2.5
            extra['wp'].location.z = wl
            wpm = extra['wp'].data.materials[0].node_tree.nodes
            wpm['wn'].inputs['W'].default_value = t * 1.5
            a = math.radians(lerp(200, 212, t)); d = lerp(24, 19, t); h = lerp(15.5, 14.0, t)
            look(c, (math.sin(a) * d, math.cos(a) * d, h), (0, 0, lerp(5.5, 7.5, t)))
            c.data.lens = 26
        elif kind == 'uplift':
            a = math.radians(lerp(215, 195, eio(t))); d = lerp(11.0, 9.0, eio(t)); h = lerp(8.8, 9.5, eio(t))
            look(c, (math.sin(a) * d, math.cos(a) * d, h), (0, 0, pk + 0.25))
            for k, r in enumerate(extra['rings']):
                p = (t * 1.6 + k / 3) % 1.0
                r.location = (0, 0, pk - 0.5 + p * 2.2); s = 0.9 - p * 0.55; r.scale = (s, s, s)
                r.hide_render = False
            c.data.lens = 32
        elif kind == 'quake':
            base = V(-3.2, -5.6, 6.3); tgt = V(0.6, 0.2, 7.2)
            amp = 0.0 if f < 4 else 0.09 * math.exp(-max(0, f - 4) / 40.0) + 0.02
            sh = shake(f * 1.0, amp, 2, 2.4)
            look(c, base + sh, tgt + sh * 0.3, roll=sh.x * 25)
            c.data.lens = 28
            for (r, a1, a2, dl, sp) in extra['rocks']:
                tt = max(0, (f - 6) / 25.0 - dl)
                x0 = lerp(-0.8, 1.6, a1); y0 = lerp(-0.6, 0.8, a2)
                z0 = terrain_h('ev', x0, y0) + 0.05
                r.location = (x0 + tt * 0.3 * (a1 - 0.5), y0 - tt * 0.9, z0 - 4.9 * 0.2 * tt * tt * 3)
                r.rotation_euler = (tt * 6 * sp, tt * 4, tt * 5 * a1)
                r.hide_render = tt <= 0 or r.location.z < terrain_h('ev', r.location.x, r.location.y) - 0.3
        elif kind == 'dusk':
            a = math.radians(lerp(214, 200, eio(t))); d = lerp(9.5, 7.8, eio(t)); h = lerp(8.0, 8.6, eio(t))
            look(c, (math.sin(a) * d, math.cos(a) * d, h), (0, 0, pk - 0.4))
            c.data.lens = 29
            S.world.node_tree.nodes['Background'].inputs[1].default_value = lerp(0.2, 0.1, t)
            sn.data.energy = lerp(10.0, 5.0, t)
        if f == 1 or MODE == 'track':
            TRACK.setdefault('peak', {})[f] = proj(V(0, 0, pk))
    UPD = upd


def water_mat():
    m, nt = mat_new('water')
    tc = nt.new('ShaderNodeTexCoord')
    n = nt.new('ShaderNodeTexNoise', i_Scale=6.0, i_Detail=6.0, name='wn'); n.noise_dimensions = '4D'
    nt.l.new(tc.outputs['Object'], n.inputs['Vector'])
    bp = nt.new('ShaderNodeBump', i_Strength=0.25); nt.l.new(n.outputs[0], bp.inputs['Height'])
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.04)
    p.inputs['Base Color'].default_value = (0.004, 0.05, 0.1, 1)
    p.inputs['Specular IOR Level'].default_value = 0.5
    nt.l.new(bp.outputs[0], p.inputs['Normal'])
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.35); nt.l.new(bp.outputs[0], lw.inputs['Normal'])
    mr = nt.new('ShaderNodeMapRange', i_3=0.72, i_4=1.0); nt.l.new(lw.outputs['Facing'], mr.inputs[0])
    tr = nt.new('ShaderNodeBsdfTransparent', i_0=(0.25, 0.7, 0.75, 1))
    mx = nt.new('ShaderNodeMixShader'); nt.ln(mr, mx); nt.ln(tr, mx, 0, 1); nt.ln(p, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    add_haze(m, (0.62, 0.72, 0.88), 0.012, 0.9)
    return m


def rock_mat():
    m, nt = mat_new('rock')
    tc = nt.new('ShaderNodeTexCoord')
    it = nt.new('ShaderNodeTexImage'); it.image = img(f'{A}/tex/rock_surface/diff.jpg'); it.projection = 'BOX'; it.projection_blend = 0.3
    vm = nt.new('ShaderNodeMapping'); vm.inputs['Scale'].default_value = (8, 8, 8)
    nt.l.new(tc.outputs['Object'], vm.inputs[0]); nt.ln(vm, it)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.9); nt.ln(it, p, 0, 'Base Color')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    add_haze(m, (0.78, 0.8, 0.85), 0.016, 1.4)
    return m


def proj(p):
    from bpy_extras.object_utils import world_to_camera_view
    co = world_to_camera_view(S, S.camera, Vector(p))
    return [round(co.x * 1080, 1), round((1 - co.y) * 1920, 1), round(co.z, 3)]


# ---------------------------------------------------------------- S03 underwater ordovician
def sh_sea():
    global UPD
    bpy.ops.import_scene.gltf(filepath=f'{A}/models/ordo/scene.gltf')
    obs = [o for o in bpy.data.objects if o.type == 'MESH']
    imgm = None
    for m in bpy.data.materials:
        for nd in m.node_tree.nodes:
            if nd.type == 'TEX_IMAGE': imgm = nd.image
    W_, H_ = imgm.size; px = np.empty(W_ * H_ * 4, dtype=np.float32); imgm.pixels.foreach_get(px); px = px.reshape(H_, W_, 4)
    floor_z = []
    for o in obs:
        me = o.data; uvl = me.uv_layers.active.data
        nl = len(me.loops); uv = np.zeros(nl * 2, np.float32); uvl.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
        ls = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('loop_start', ls)
        cu = uv[ls]
        xi = np.clip((cu[:, 0] % 1) * W_, 0, W_ - 1).astype(int); yi = np.clip((cu[:, 1] % 1) * H_, 0, H_ - 1).astype(int)
        c = px[yi, xi]
        nrm = np.zeros(len(me.polygons) * 3, np.float32); me.polygons.foreach_get('normal', nrm); nrm = nrm.reshape(-1, 3)
        cen_ = np.zeros(len(me.polygons) * 3, np.float32); me.polygons.foreach_get('center', cen_); cen_ = cen_.reshape(-1, 3)
        Mw = np.array(o.matrix_world); wz = cen_ @ Mw[2, :3] + Mw[2, 3]
        wn = nrm @ Mw[:3, :3].T; wn /= (np.linalg.norm(wn, axis=1, keepdims=True) + 1e-9)
        zthr = np.percentile(wz, 35) + 2.5
        blue = ((c[:, 2] > c[:, 0] + 0.04) & (c[:, 2] > 0.3)) | ((np.abs(wn[:, 2]) < 0.5) & (wz > zthr) & (c[:, 2] > c[:, 0] - 0.03))
        import bmesh
        bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
        dele = [bm.faces[i] for i in np.nonzero(blue)[0]]
        bmesh.ops.delete(bm, geom=dele, context='FACES'); bm.to_mesh(me); bm.free()
    # world-space bbox
    pts = [o.matrix_world @ Vector(cn) for o in obs for cn in o.bound_box]
    mn = Vector([min(p[i] for p in pts) for i in range(3)]); mx = Vector([max(p[i] for p in pts) for i in range(3)])
    cen = (mn + mx) / 2
    # floor estimate: lowest 30% z median of vertices
    zl = []
    for o in obs:
        cc = np.zeros(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', cc); cc = cc.reshape(-1, 3)[::7]
        M = np.array(o.matrix_world); zl.append(cc @ M[2, :3] + M[2, 3])
    zs = np.concatenate(zl)
    fz = float(np.percentile(zs, 30))
    fog = (0.03, 0.2, 0.24)
    for m in bpy.data.materials:
        inject_caustic(m)
        add_haze(m, fog, 0.07, 1.0)
    # sand floor
    bpy.ops.mesh.primitive_plane_add(size=400, location=(cen.x, cen.y, fz - 0.4))
    fl = bpy.context.object
    m, nt = mat_new('sand')
    tc = nt.new('ShaderNodeTexCoord'); mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (0.08, 0.08, 0.08)
    nt.l.new(tc.outputs['Object'], mp.inputs[0])
    it = nt.new('ShaderNodeTexImage'); it.image = img(f'{A}/tex/sand_01/diff.jpg'); nt.ln(mp, it)
    hs = nt.new('ShaderNodeHueSaturation', i_Saturation=0.7, i_Value=0.85); nt.l.new(it.outputs[0], hs.inputs['Color'])
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.95); nt.ln(hs, p, 0, 'Base Color')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    inject_caustic(m); add_haze(m, fog, 0.07, 1.0)
    fl.data.materials.append(m)
    world_color(fog, 1.0)
    sn = sun(70, 160, 4.5, col=(0.7, 0.95, 1.0), angle=3)
    # marine snow
    pm = emission_mat('mote', (0.8, 0.95, 1.0), 2.0)
    rr = random.Random(5); motes = []
    for k in range(160):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.025 + 0.03 * rr.random(),
                                              location=(cen.x + rr.uniform(-14, 14), mn.y + rr.uniform(-25, 10), fz + rr.uniform(0, 10)))
        ob = bpy.context.object; ob.data.materials.append(pm); motes.append((ob, ob.location.copy(), rr.random()))
    c = camera(24, (0.05, 600))
    c.data.dof.use_dof = True; c.data.dof.aperture_fstop = 1.4
    lowy = mn.y
    TRACK['bbox'] = [list(mn), list(mx), fz]

    def upd(f):
        t = (f - 1) / max(1, NF - 1)
        for m in bpy.data.materials:
            if m.node_tree and 'caus' in m.node_tree.nodes: m.node_tree.nodes['caus'].inputs['W'].default_value = t * 1.2
        for ob, p0, r in motes: ob.location = p0 + V(0.3 * math.sin(t * 3 + r * 6), 0, t * 0.6 * r)
        loc = V(cen.x + lerp(-4, 0, t), lowy - lerp(4.5, 1.5, eio(t)), fz + lerp(2.2, 1.7, t))
        tgt = V(cen.x + lerp(-1.5, 0.5, t), cen.y - 1, fz + 1.0)
        look(c, loc, tgt)
        c.data.dof.focus_distance = (tgt - loc).length * 0.8
    UPD = upd


def inject_caustic(m):
    nt = NT(m)
    bs = [n for n in nt.n if n.type == 'BSDF_PRINCIPLED']
    if not bs: return
    p = bs[0]
    geo = nt.new('ShaderNodeNewGeometry')
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=0.9, i_Randomness=1.0, name='caus'); vo.voronoi_dimensions = '4D'; vo.feature = 'DISTANCE_TO_EDGE'
    nt.l.new(geo.outputs['Position'], vo.inputs['Vector'])
    ns_ = nt.new('ShaderNodeTexNoise', i_Scale=0.6, i_Detail=2.0); nt.l.new(geo.outputs['Position'], ns_.inputs['Vector'])
    vv = nt.new('ShaderNodeVectorMath', operation='MULTIPLY_ADD', i_1=(1.5, 1.5, 1.5)); nt.l.new(ns_.outputs['Color'], vv.inputs[0]); nt.l.new(geo.outputs['Position'], vv.inputs[2])
    nt.l.new(vv.outputs[0], vo.inputs['Vector'])
    cr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.12, i_3=1.5, i_4=0.88); nt.l.new(vo.outputs['Distance'], cr.inputs[0])
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Normal'], sep.inputs[0])
    upn = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=1.0, i_3=1.0, i_4=0.0)
    # factor: only up facing get caustics
    mixf = nt.new('ShaderNodeMix', data_type='FLOAT'); nt.l.new(sep.outputs[2], mixf.inputs[0])
    mixf.inputs[2].default_value = 1.0; nt.l.new(cr.outputs[0], mixf.inputs[3])
    bc = p.inputs['Base Color']
    if bc.links:
        src = bc.links[0].from_socket
        mm = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0)
        nt.l.new(src, mm.inputs[6]); nt.l.new(mixf.outputs[0], mm.inputs[7])
        nt.l.new(mm.outputs[2], bc)
    else:
        col = tuple(bc.default_value)
        mm = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0)
        mm.inputs[6].default_value = col; nt.l.new(mixf.outputs[0], mm.inputs[7]); nt.l.new(mm.outputs[2], bc)


# ---------------------------------------------------------------- S04 fossil macro
def sh_fossil():
    global UPD
    bpy.ops.import_scene.gltf(filepath=f'{A}/models/trilo/scene.gltf')
    obs = [o for o in bpy.data.objects if o.type == 'MESH']
    par = bpy.data.objects.new('TR', None); link(par)
    pts = [o.matrix_world @ Vector(cn) for o in obs for cn in o.bound_box]
    mn = Vector([min(p[i] for p in pts) for i in range(3)]); mx = Vector([max(p[i] for p in pts) for i in range(3)])
    cen = (mn + mx) / 2
    for o in obs:
        if o.parent is None: o.parent = par
    roots = [o for o in bpy.data.objects if o.parent is None and o != par]
    for r in roots: r.parent = par
    par.location = -cen
    par.location.z = -mn.z - (mx.z - mn.z) * 0.52
    par.rotation_euler = (0, 0, 0)
    # rock slab
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=500 if not LOW else 250, y_subdivisions=500 if not LOW else 250, size=26)
    rk = bpy.context.object
    tx = bpy.data.textures.new('rd', 'IMAGE'); tx.image = img(f'{A}/tex/rock_face_03/disp.png', nc=True)
    dm = rk.modifiers.new('d', 'DISPLACE'); dm.texture = tx; dm.texture_coords = 'UV'; dm.strength = 0.9; dm.mid_level = 0.5
    rk.data.polygons.foreach_set('use_smooth', [True] * len(rk.data.polygons))
    m, nt = mat_new('slab')
    uv = nt.new('ShaderNodeUVMap')
    it = nt.new('ShaderNodeTexImage'); it.image = img(f'{A}/tex/rock_face_03/diff.jpg'); nt.ln(uv, it)
    hs = nt.new('ShaderNodeHueSaturation', i_Saturation=0.35, i_Value=1.05); nt.l.new(it.outputs[0], hs.inputs['Color'])
    tint = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=0.6); nt.l.new(hs.outputs[0], tint.inputs[6])
    tint.inputs[7].default_value = (0.86, 0.82, 0.74, 1)
    ro = nt.new('ShaderNodeTexImage'); ro.image = img(f'{A}/tex/rock_face_03/rough.jpg', nc=True); nt.ln(uv, ro)
    no = nt.new('ShaderNodeTexImage'); no.image = img(f'{A}/tex/rock_face_03/nor.jpg', nc=True); nt.ln(uv, no)
    nm = nt.new('ShaderNodeNormalMap'); nt.ln(no, nm, 0, 'Color')
    p = nt.new('ShaderNodeBsdfPrincipled'); nt.l.new(tint.outputs[2], p.inputs['Base Color']); nt.ln(ro, p, 0, 'Roughness'); nt.ln(nm, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    rk.data.materials.append(m)
    # tint trilobite toward stone
    for mt in bpy.data.materials:
        if mt.name.startswith('PRI'):
            n2 = NT(mt); bs = [n for n in n2.n if n.type == 'BSDF_PRINCIPLED']
            if not bs: continue
            bs = bs[0]
            bc = bs.inputs['Base Color']
            if bc.links:
                src = bc.links[0].from_socket
                mm = n2.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=0.55)
                n2.l.new(src, mm.inputs[6]); mm.inputs[7].default_value = (0.95, 0.86, 0.72, 1); n2.l.new(mm.outputs[2], bc)
            bs.inputs['Roughness'].default_value = 0.7
    world_hdri('studio_small_09', 0.25, rot=1.0)
    key = bpy.data.lights.new('key', 'AREA'); key.energy = 9000; key.size = 6; key.color = (1.0, 0.82, 0.62)
    ko = link(bpy.data.objects.new('key', key)); ko.location = (-22, -8, 9); ko.rotation_euler = (V(0, 0, 0) - ko.location).to_track_quat('-Z', 'Y').to_euler()
    rim = bpy.data.lights.new('rim', 'AREA'); rim.energy = 4000; rim.size = 8; rim.color = (0.55, 0.7, 1.0)
    ro_ = link(bpy.data.objects.new('rim', rim)); ro_.location = (14, 18, 7); ro_.rotation_euler = (V(0, 0, 0) - ro_.location).to_track_quat('-Z', 'Y').to_euler()
    c = camera(60, (0.05, 500))
    c.data.dof.use_dof = True; c.data.dof.aperture_fstop = 0.9
    # snow flakes
    sm = principled_mat('snowf', (0.95, 0.97, 1.0), 0.4)
    rr = random.Random(2); flakes = []
    for k in range(0):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.03 + 0.05 * rr.random(),
                                              location=(rr.uniform(-6, 6), rr.uniform(-6, 6), rr.uniform(0.2, 8)))
        fo = bpy.context.object; fo.data.materials.append(sm); flakes.append((fo, fo.location.copy(), rr.random()))

    def upd(f):
        t = (f - 1) / max(1, NF - 1)
        a = math.radians(lerp(-140, -112, eio(t)))
        d = lerp(7.0, 5.4, eio(t)); h = lerp(5.6, 4.4, eio(t))
        loc = V(math.cos(a) * d, math.sin(a) * d, h)
        tgt = V(0, 0, 0.4)
        look(c, loc, tgt)
        c.data.dof.focus_distance = (tgt - loc).length
        for fo, p0, r in flakes:
            z = (p0.z - t * (2.0 + 2 * r)) % 8.0
            fo.location = (p0.x + 0.4 * math.sin(t * 4 + r * 9), p0.y, z + 0.1)
    UPD = upd


# ---------------------------------------------------------------- globe S05 S06
def dirll(lat, lon, r=1.0):
    la, lo = math.radians(lat), math.radians(lon)
    return Vector((math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la))) * r


def sphere(name, r, seg=256, ring=128):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=ring, radius=r)
    ob = bpy.context.object; ob.name = name
    me = ob.data
    nl = len(me.loops)
    vi = np.zeros(nl, np.int32); me.loops.foreach_get('vertex_index', vi)
    co = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3) / r
    lon = np.arctan2(co[:, 1], co[:, 0]); lat = np.arcsin(np.clip(co[:, 2], -1, 1))
    u = (lon + np.pi) / (2 * np.pi); v = (lat + np.pi / 2) / np.pi
    # fix seam per polygon
    uv = np.stack([u[vi], v[vi]], -1)
    ls = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('loop_start', ls)
    lt = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', lt)
    for s_, n_ in zip(ls, lt):
        us = uv[s_:s_ + n_, 0]
        if us.max() - us.min() > 0.5: uv[s_:s_ + n_, 0] = np.where(us < 0.5, us + 1, us)
    me.uv_layers[0].data.foreach_set('uv', uv.ravel())
    for p in me.polygons: p.use_smooth = True
    return ob


def earth_mat(tex, sun_dir):
    m, nt = mat_new('earth')
    uv = nt.new('ShaderNodeUVMap')
    it = nt.new('ShaderNodeTexImage'); it.image = img(f'{A}/earth/{tex}'); it.interpolation = 'Cubic'; nt.ln(uv, it)
    oc = nt.new('ShaderNodeTexImage'); oc.image = img(f'{A}/earth/earth_ocean.png', nc=True); nt.ln(uv, oc)
    hh = nt.new('ShaderNodeTexImage'); hh.image = img(f'{A}/earth/earth_h.png', nc=True); hh.interpolation = 'Cubic'; nt.ln(uv, hh)
    hs = nt.new('ShaderNodeHueSaturation', i_Saturation=1.1, i_Value=1.0); nt.l.new(it.outputs[0], hs.inputs['Color'])
    p = nt.new('ShaderNodeBsdfPrincipled'); nt.ln(hs, p, 0, 'Base Color')
    rr = nt.new('ShaderNodeMapRange', i_3=0.85, i_4=0.28); nt.ln(oc, rr); nt.ln(rr, p, 0, 'Roughness')
    bp = nt.new('ShaderNodeBump', i_Strength=0.6, i_Distance=0.004); nt.ln(hh, bp, 0, 'Height')
    nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def india_mat():
    m, nt = mat_new('india')
    uv = nt.new('ShaderNodeUVMap')
    it = nt.new('ShaderNodeTexImage'); it.image = img(f'{A}/earth/india_rgba.png'); it.interpolation = 'Cubic'; nt.ln(uv, it)
    hs = nt.new('ShaderNodeHueSaturation', i_Saturation=1.15, i_Value=1.05); nt.l.new(it.outputs[0], hs.inputs['Color'])
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.85); nt.ln(hs, p, 0, 'Base Color')
    hh = nt.new('ShaderNodeTexImage'); hh.image = img(f'{A}/earth/earth_h.png', nc=True); nt.ln(uv, hh)
    bp = nt.new('ShaderNodeBump', i_Strength=0.6, i_Distance=0.004); nt.ln(hh, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
    # glowing rim on plate edge
    edge = nt.new('ShaderNodeMapRange', i_1=0.02, i_2=0.5, i_3=1.0, i_4=0.0); nt.l.new(it.outputs['Alpha'], edge.inputs[0])
    eg = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(edge, eg)
    a2 = nt.new('ShaderNodeMath', operation='GREATER_THAN', i_1=0.02); nt.l.new(it.outputs['Alpha'], a2.inputs[0]); nt.ln(a2, eg, 0, 1)
    ev = nt.new('ShaderNodeValue', name='glow'); ev.outputs[0].default_value = 0.0
    eg2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(eg, eg2); nt.ln(ev, eg2, 0, 1)
    nt.ln(eg2, p, 0, 'Emission Strength'); p.inputs['Emission Color'].default_value = (1.0, 0.45, 0.1, 1)
    tr = nt.new('ShaderNodeBsdfTransparent')
    mx = nt.new('ShaderNodeMixShader'); nt.l.new(it.outputs['Alpha'], mx.inputs[0]); nt.ln(tr, mx, 0, 1); nt.ln(p, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    m.blend_method = 'HASHED'
    return m


def cloud_mat():
    m, nt = mat_new('clouds')
    tc = nt.new('ShaderNodeTexCoord')
    n = nt.new('ShaderNodeTexNoise', i_Scale=3.2, i_Detail=14.0, i_Roughness=0.62, name='cn'); n.noise_dimensions = '4D'
    nt.l.new(tc.outputs['Object'], n.inputs['Vector'])
    n2 = nt.new('ShaderNodeTexNoise', i_Scale=18.0, i_Detail=6.0); nt.l.new(tc.outputs['Object'], n2.inputs['Vector'])
    ad = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.25); nt.ln(n2, ad); nt.ln(n, ad, 0, 2)
    cr = nt.new('ShaderNodeMapRange', i_1=0.62, i_2=0.85); nt.ln(ad, cr)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=1.0); p.inputs['Base Color'].default_value = (1, 1, 1, 1)
    tr = nt.new('ShaderNodeBsdfTransparent')
    mx = nt.new('ShaderNodeMixShader'); nt.ln(cr, mx); nt.ln(tr, mx, 0, 1); nt.ln(p, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    m.blend_method = 'HASHED'
    return m


def atmo_mat(sun_dir, pwr=3.0, kk=3.0):
    m, nt = mat_new('atmo')
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.5)
    pw = nt.new('ShaderNodeMath', operation='POWER', i_1=pwr); nt.l.new(lw.outputs['Facing'], pw.inputs[0])
    geo = nt.new('ShaderNodeNewGeometry')
    dt = nt.new('ShaderNodeVectorMath', operation='DOT_PRODUCT'); nt.l.new(geo.outputs['Normal'], dt.inputs[0])
    dt.inputs[1].default_value = tuple(sun_dir)
    lit = nt.new('ShaderNodeMapRange', i_1=-0.25, i_2=0.6, i_3=0.03, i_4=1.0); nt.l.new(dt.outputs['Value'], lit.inputs[0])
    mm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(pw, mm); nt.ln(lit, mm, 0, 1)
    em = nt.new('ShaderNodeEmission', i_Color=(0.32, 0.6, 1.0, 1), i_Strength=3.0)
    mm2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=kk); nt.ln(mm, mm2); nt.ln(mm2, em, 0, 'Strength')
    tr = nt.new('ShaderNodeBsdfTransparent')
    ad = nt.new('ShaderNodeAddShader'); nt.ln(tr, ad, 0, 0); nt.ln(em, ad, 0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(ad, o)
    m.blend_method = 'BLEND'
    return m


IND_LON, IND_LAT = 79.12, 22.8


def india_rot(p):
    th = math.radians(44.0) * (1 - p)
    ps = math.radians(-24.0) * (1 - p)
    e = Vector((-math.sin(math.radians(IND_LON)), math.cos(math.radians(IND_LON)), 0))
    cvec = dirll(IND_LAT, IND_LON)
    return Quaternion(e, th) @ Quaternion(cvec, ps)


def sh_globe(kind):
    global UPD
    sun_dir = (dirll(14, 140)).normalized()
    seg = 384 if not LOW else 192
    ea = sphere('earth', 1.0, seg, seg // 2)
    ea.data.materials.append(earth_mat('earth_past.jpg', sun_dir))
    ind = sphere('india', 1.0018, seg, seg // 2)
    ind.data.materials.append(india_mat())
    ind.rotation_mode = 'QUATERNION'
    cl = sphere('clouds', 1.008, 192, 96); cm = cloud_mat(); cl.data.materials.append(cm)
    at = sphere('atmo', 1.028, 192, 96); at.data.materials.append(atmo_mat(sun_dir))
    world_hdri('qwantani_night_puresky', 0.0, stars=1.6)
    S.world.node_tree.nodes['Background'].inputs[1].default_value = 0.0
    sl = bpy.data.lights.new('Sun', 'SUN'); sl.energy = 4.5; sl.angle = math.radians(0.6)
    so = link(bpy.data.objects.new('Sun', sl)); so.rotation_euler = (-sun_dir).to_track_quat('-Z', 'Y').to_euler()
    c = camera(35, (0.01, 100))
    # trail
    pts = [india_rot(k / 60) @ dirll(IND_LAT, IND_LON) for k in range(61)]
    cu = bpy.data.curves.new('trail', 'CURVE'); cu.dimensions = '3D'; sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
    for k, pp in enumerate(pts): sp.points[k].co = (*(pp * 1.004), 1)
    cu.bevel_depth = 0.0022; cu.bevel_resolution = 2
    tr = link(bpy.data.objects.new('trail', cu)); tr.data.materials.append(emission_mat('trailm', (1.0, 0.55, 0.15), 3.0))
    extra = {}
    if kind == 'collide':
        P = dirll(28.5, 85.0, 1.003)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=P); fl = bpy.context.object
        flm = emission_mat('flash', (1.0, 0.75, 0.4), 0.0); fl.data.materials.append(flm)
        bpy.ops.mesh.primitive_torus_add(major_radius=1, minor_radius=0.012, major_segments=128, minor_segments=8, location=P)
        ri = bpy.context.object; ri.rotation_mode = 'QUATERNION'; ri.rotation_quaternion = P.normalized().to_track_quat('Z', 'Y')
        rim = emission_mat('ringm', (1.0, 0.6, 0.25), 0.0); ri.data.materials.append(rim)
        bl = [(67.6, 27.8), (69.4, 30), (70.6, 32.6), (72, 34), (74, 35), (76, 34.4), (78, 32.2), (80, 30.6), (82, 29.6), (84, 28.6),
              (86, 27.95), (88, 27.7), (90, 27.4), (92, 27.2), (94, 27.7), (96, 28.2)]
        cu2 = bpy.data.curves.new('front', 'CURVE'); cu2.dimensions = '3D'; s2 = cu2.splines.new('NURBS'); s2.points.add(len(bl) - 1)
        for k, (lo, la) in enumerate(bl): s2.points[k].co = (*dirll(la, lo, 1.0045), 1)
        s2.use_endpoint_u = True; s2.order_u = 3
        cu2.bevel_depth = 0.004
        fr = link(bpy.data.objects.new('front', cu2)); frm = emission_mat('frontm', (1.0, 0.35, 0.08), 0.0); fr.data.materials.append(frm)
        extra.update(fl=fl, flm=flm, ri=ri, rim=rim, frm=frm, P=P)
    IMP = 84

    def upd(f):
        t = (f - 1) / max(1, NF - 1)
        cm.node_tree.nodes['cn'].inputs['W'].default_value = t * 0.3 + (0 if kind == 'drift' else 0.3)
        if kind == 'drift':
            p = lerp(0.0, 0.72, ease(t * 1.05) * 0.4 + t * 0.6)
            lat_c = lerp(-12, 4, eio(t)); D = lerp(3.35, 2.9, eio(t))
            loc = dirll(lat_c - 6, IND_LON + lerp(-8, 2, t), D); tgt = dirll(lat_c + 2, IND_LON, 0.25)
            look(c, loc, tgt)
            ind.material_slots[0].material.node_tree.nodes['glow'].outputs[0].default_value = 2.0
        else:
            pe = clamp((f - 1) / (IMP - 1)); p = lerp(0.72, 1.0, 1 - (1 - pe) ** 1.6) if f < IMP else 1.0
            lat_c = lerp(10, 22, eio(t)); D = lerp(2.45, 1.9, eio(t))
            loc = dirll(lat_c - 9, 84 + lerp(-6, 0, t), D); tgt = dirll(lat_c + 4, 84, 0.45)
            if f >= IMP:
                k = f - IMP; sh = shake(f, 0.022 * math.exp(-k / 7.0), 4, 3.0); loc = loc + sh
                e = math.exp(-k / 5.0)
                extra['flm'].node_tree.nodes[0].inputs[1].default_value = 30 * e
                extra['fl'].scale = [0.008 + 0.03 * (1 - math.exp(-k / 2.5))] * 3
                extra['fl'].hide_render = k > 12
                rs = 0.01 + 0.16 * (1 - math.exp(-k / 6.0)); extra['ri'].scale = (rs, rs, 0.25)
                extra['rim'].node_tree.nodes[0].inputs[1].default_value = 25 * math.exp(-k / 8.0)
                extra['frm'].node_tree.nodes[0].inputs[1].default_value = 8 * (0.6 + 0.4 * math.exp(-k / 6.0))
            else:
                extra['fl'].hide_render = True; extra['ri'].hide_render = True if f < IMP else False
                extra['frm'].node_tree.nodes[0].inputs[1].default_value = 0.0
            if f >= IMP: extra['ri'].hide_render = False
            look(c, loc, tgt)
            ind.material_slots[0].material.node_tree.nodes['glow'].outputs[0].default_value = 2.0 + (8 if f >= IMP and f < IMP + 15 else 0)
        ind.rotation_quaternion = india_rot(p)
        # trail growth
        tr.data.bevel_factor_mapping_end = 'SPLINE'
        tr.data.bevel_factor_end = clamp(p)
        TRACK.setdefault('india', {})[f] = proj(india_rot(p) @ dirll(IND_LAT, IND_LON))
        if kind == 'collide': TRACK.setdefault('impact', {})[f] = proj(dirll(28.5, 85.0))
    UPD = upd


# ---------------------------------------------------------------- S07 strata fold block
def sh_strata():
    global UPD
    X0, Y0, T = 6.0, 2.0, 2.0
    nx, ny, nz = (300, 90, 48) if not LOW else (150, 45, 24)
    faces = []

    def mk(name, P):  # P: (a,b,3) grid of original coords
        a, b = P.shape[:2]
        idx = np.arange(a * b).reshape(a, b)
        q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        me = bpy.data.meshes.new(name); co = P.reshape(-1, 3).astype(np.float32)
        me.vertices.add(len(co)); me.vertices.foreach_set('co', co.ravel())
        nf = len(q); me.loops.add(nf * 4); me.loops.foreach_set('vertex_index', q.ravel().astype(np.int32))
        me.polygons.add(nf); me.polygons.foreach_set('loop_start', np.arange(0, nf * 4, 4, dtype=np.int32))
        me.polygons.foreach_set('loop_total', np.full(nf, 4, np.int32))
        me.update(calc_edges=True)
        at = me.attributes.new('z0', 'FLOAT', 'POINT'); at.data.foreach_set('value', co[:, 2])
        at2 = me.attributes.new('x0', 'FLOAT', 'POINT'); at2.data.foreach_set('value', co[:, 0])
        ob = link(bpy.data.objects.new(name, me)); faces.append((ob, co.copy()))
        me.polygons.foreach_set('use_smooth', np.ones(nf, bool))
        return ob
    xs = np.linspace(-X0, X0, nx); ys = np.linspace(-Y0, Y0, ny); zs = np.linspace(-T, 0, nz)
    Xg, Yg = np.meshgrid(xs, ys); top = np.stack([Xg, Yg, np.zeros_like(Xg)], -1)
    top = top[::-1]   # orientation so normal up
    tob = mk('top', top)
    Xf, Zf = np.meshgrid(xs, zs); front = np.stack([Xf, np.full_like(Xf, -Y0), Zf], -1)
    fob = mk('front', front)
    back = np.stack([Xf, np.full_like(Xf, Y0), Zf], -1)[:, ::-1]; bob = mk('back', back)
    Yl, Zl = np.meshgrid(ys, zs); left = np.stack([np.full_like(Yl, -X0), Yl, Zl], -1)[:, ::-1]; lob = mk('left', left)
    right = np.stack([np.full_like(Yl, X0), Yl, Zl], -1); rob = mk('right', right)
    # materials
    side = strata_side_mat(); topm = strata_top_mat()
    for o in (fob, bob, lob, rob): o.data.materials.append(side)
    tob.data.materials.append(topm)
    # water box
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.3)); wb = bpy.context.object
    wb.scale = (2 * X0 - 0.02, 2 * Y0 - 0.02, 0.6)
    wm, nt = mat_new('sea')
    gl = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.03); gl.inputs['Transmission Weight'].default_value = 1.0
    gl.inputs['IOR'].default_value = 1.33; gl.inputs['Base Color'].default_value = (0.6, 0.9, 1.0, 1)
    va = nt.new('ShaderNodeVolumeAbsorption', i_Density=1.6); va.inputs[0].default_value = (0.1, 0.55, 0.75, 1)
    vs = nt.new('ShaderNodeVolumeScatter', i_Density=0.25); vs.inputs[0].default_value = (0.2, 0.6, 0.8, 1)
    adv = nt.new('ShaderNodeAddShader'); nt.ln(va, adv, 0, 0); nt.ln(vs, adv, 0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(gl, o); nt.l.new(adv.outputs[0], o.inputs['Volume'])
    wb.data.materials.append(wm)
    world_hdri('studio_small_09', 0.35, rot=0.5, cam=(0.012, 0.014, 0.02))
    sn = sun(38, 215, 3.5, col=(1, 0.95, 0.88), angle=2)
    # backdrop gradient plane
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -3.5)); bd = bpy.context.object
    bd.data.materials.append(principled_mat('bd', (0.02, 0.025, 0.035), 0.8)); bd.hide_render = True
    c = camera(30, (0.05, 300))
    rng = np.random.default_rng(3)
    ph = rng.uniform(0, 6.28, 6)

    def noise2(x, y):
        return (np.sin(1.7 * x + 0.9 * y + ph[0]) * 0.5 + np.sin(3.1 * x - 2.2 * y + ph[1]) * 0.25 + np.sin(6.3 * x + 4.1 * y + ph[2]) * 0.13 +
                np.sin(11.7 * x - 7.9 * y + ph[3]) * 0.07 + np.sin(19.1 * x + 13.3 * y + ph[4]) * 0.04)

    def deform(co, s):
        x0, y0, z0 = co[:, 0], co[:, 1], co[:, 2]
        w = (z0 + T) / T
        U = (s ** 1.25) * 2.9 * np.exp(-(x0 / 2.4) ** 2) * (1 + 0.22 * noise2(0.5 * x0, 0.8 * y0))
        F = s * 0.42 * np.sin(2.4 * x0 + 0.5 * y0 + 0.3) * np.exp(-(x0 / 3.2) ** 2)
        R = (s ** 1.5) * 0.55 * np.abs(noise2(1.3 * x0, 1.3 * y0)) * np.exp(-(x0 / 2.2) ** 2) * w ** 4
        z = z0 + (U + F) * (0.3 + 0.7 * w) + R
        x = x0 * (1 - 0.36 * s)
        return np.stack([x, y0, z], -1)

    def upd(f):
        t = (f - 1) / max(1, NF - 1)
        s = ease((t - 0.08) / 0.78)
        for ob, co in faces:
            ob.data.vertices.foreach_set('co', deform(co, s).astype(np.float32).ravel()); ob.data.update()
        wb.scale.x = (2 * X0 - 0.02) * (1 - 0.36 * s)
        wb.scale.z = 0.6 * (1 - 0.6 * s) + 0.001
        wb.location.z = wb.scale.z / 2
        wb.hide_render = s > 0.97
        a = math.radians(lerp(-62, -40, eio(t)))
        d = lerp(17.0, 14.5, eio(t))
        look(c, (math.cos(a) * d * 0.9, math.sin(a) * d, lerp(7.8, 6.2, t)), (0, 0, lerp(0.2, 1.1, t)))
        c.data.lens = 30
        TRACK.setdefault('top', {})[f] = proj(V(0, -Y0, float(deform(np.array([[0.0, -Y0, 0.0]]), s)[0, 2])))
        TRACK.setdefault('left', {})[f] = proj(V(-X0 * (1 - 0.36 * s), -Y0, -0.5))
        TRACK.setdefault('right', {})[f] = proj(V(X0 * (1 - 0.36 * s), -Y0, -0.5))
    UPD = upd


def strata_side_mat():
    m, nt = mat_new('strata')
    at = nt.new('ShaderNodeAttribute', attribute_name='z0')
    ax = nt.new('ShaderNodeAttribute', attribute_name='x0')
    tc = nt.new('ShaderNodeTexCoord')
    n = nt.new('ShaderNodeTexNoise', i_Scale=2.5, i_Detail=6.0)
    nt.l.new(ax.outputs['Fac'], n.inputs['Vector'])
    wob = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.05); nt.l.new(n.outputs[0], wob.inputs[0]); nt.l.new(at.outputs['Fac'], wob.inputs[2])
    cr = nt.new('ShaderNodeValToRGB'); nt.ln(wob, cr)
    els = cr.color_ramp.elements
    cr.color_ramp.interpolation = 'CONSTANT'
    bands = [(-2.0, (0.13, 0.12, 0.13)), (-1.45, (0.32, 0.22, 0.18)), (-1.2, (0.55, 0.43, 0.3)), (-1.0, (0.28, 0.27, 0.28)),
             (-0.8, (0.62, 0.5, 0.36)), (-0.62, (0.42, 0.25, 0.18)), (-0.48, (0.36, 0.36, 0.38)), (-0.32, (0.86, 0.82, 0.7)), (-0.12, (0.93, 0.9, 0.8))]
    els[0].position = 0.0; els[0].color = (*bands[0][1], 1)
    els[1].position = (bands[1][0] + 2) / 2; els[1].color = (*bands[1][1], 1)
    for z, col in bands[2:]:
        e = els.new((z + 2) / 2); e.color = (*col, 1)
    mr = nt.new('ShaderNodeMapRange', i_1=-2.0, i_2=0.0); nt.ln(wob, mr); nt.ln(mr, cr)
    it = nt.new('ShaderNodeTexImage'); it.image = img(f'{A}/tex/rock_surface/diff.jpg'); it.projection = 'BOX'
    mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (0.6, 0.6, 0.6)
    nt.l.new(tc.outputs['Object'], mp.inputs[0]); nt.ln(mp, it)
    bw = nt.new('ShaderNodeRGBToBW'); nt.ln(it, bw)
    mo = nt.new('ShaderNodeMapRange', i_3=0.55, i_4=1.25); nt.ln(bw, mo)
    mm = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(cr.outputs[0], mm.inputs[6])
    cmb = nt.new('ShaderNodeCombineColor'); nt.ln(mo, cmb, 0, 0); nt.ln(mo, cmb, 0, 1); nt.ln(mo, cmb, 0, 2)
    nt.l.new(cmb.outputs[0], mm.inputs[7])
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.85); nt.l.new(mm.outputs[2], p.inputs['Base Color'])
    bp = nt.new('ShaderNodeBump', i_Strength=0.4); nt.ln(bw, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def strata_top_mat():
    m, nt = mat_new('stop')
    geo = nt.new('ShaderNodeNewGeometry'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Position'], sep.inputs[0])
    tc = nt.new('ShaderNodeTexCoord')
    n = nt.new('ShaderNodeTexNoise', i_Scale=4.0, i_Detail=8.0); nt.l.new(tc.outputs['Object'], n.inputs['Vector'])
    hz = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.5); nt.ln(n, hz); nt.l.new(sep.outputs[2], hz.inputs[2])
    # slope
    sn = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Normal'], sn.inputs[0])
    cr = nt.new('ShaderNodeValToRGB'); nt.ln(hz, cr)
    mr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=4.0); nt.ln(hz, mr); nt.ln(mr, cr)
    e = cr.color_ramp.elements
    e[0].position = 0.0; e[0].color = (0.8, 0.76, 0.64, 1)
    e[1].position = 0.17; e[1].color = (0.82, 0.78, 0.66, 1)
    for pos, col in [(0.23, (0.18, 0.26, 0.1)), (0.33, (0.22, 0.3, 0.12)), (0.42, (0.35, 0.3, 0.25)), (0.58, (0.42, 0.38, 0.34)), (0.66, (0.95, 0.97, 1.0)), (1.0, (1, 1, 1))]:
        x = e.new(pos); x.color = (*col, 1)
    it = nt.new('ShaderNodeTexImage'); it.image = img(f'{A}/tex/rock_surface/diff.jpg'); it.projection = 'BOX'
    mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (0.8, 0.8, 0.8)
    nt.l.new(tc.outputs['Object'], mp.inputs[0]); nt.ln(mp, it)
    bw = nt.new('ShaderNodeRGBToBW'); nt.ln(it, bw)
    mo = nt.new('ShaderNodeMapRange', i_3=0.6, i_4=1.2); nt.ln(bw, mo)
    cmb = nt.new('ShaderNodeCombineColor'); nt.ln(mo, cmb, 0, 0); nt.ln(mo, cmb, 0, 1); nt.ln(mo, cmb, 0, 2)
    mm = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(cr.outputs[0], mm.inputs[6]); nt.l.new(cmb.outputs[0], mm.inputs[7])
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.8); nt.l.new(mm.outputs[2], p.inputs['Base Color'])
    bp = nt.new('ShaderNodeBump', i_Strength=0.5); nt.ln(bw, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


# ---------------------------------------------------------------- S08/S09 Himalaya wide
def sh_hima(kind):
    global UPD
    ez = 3.0
    tob = terrain('hi', ez=ez)
    mt = terrain_mat('hi', haze=(0.62, 0.7, 0.82), hk=0.0016 if kind == 'fly' else 0.00035, hs=1.0, sat=1.2, bump=0.25)
    tob.data.materials.append(mt)
    pk = TER['hi']['peak']
    world_hdri('kloofendal_48d_partly_cloudy_puresky', 1.0, rot=math.radians(40))
    sun(20 if kind == 'fly' else 35, 245, 4.5, col=(1, 0.9, 0.78))
    cls = []
    c = camera(30, (0.1, 6000))
    extra = {}
    if kind in ('push', 'quake'):
        # front line from DEM
        g = TER['hi']['g']; sp = TER['hi']['sp']; ny, nx = g.shape; off = TER['hi']['off']
        pts = []
        for i in range(0, nx, 8):
            col = g[:, i]
            js = np.nonzero(col[::-1] > 1200)[0]
            if len(js) == 0: continue
            j = ny - 1 - js[0]
            pts.append((i, j))
        pj = np.array([p[1] for p in pts], float)
        if len(pj) > 9: pj = np.convolve(np.pad(pj, 4, mode='edge'), np.ones(9) / 9, mode='valid')
        cu = bpy.data.curves.new('mft', 'CURVE'); cu.dimensions = '3D'; s_ = cu.splines.new('POLY'); s_.points.add(len(pts) - 1)
        for k, ((i, _), j) in enumerate(zip(pts, pj)):
            x = -TER['hi']['sx'] / 2 + i * sp + off[0]; y = TER['hi']['sy'] / 2 - j * sp + off[1]
            s_.points[k].co = (x, y, terrain_h('hi', x, y) + 3.0, 1)
        cu.bevel_depth = 2.2
        fl = link(bpy.data.objects.new('mft', cu)); flm = emission_mat('mftm', (1.0, 0.3, 0.06), 10.0); fl.data.materials.append(flm)
        extra['flm'] = flm; extra['mft'] = fl
    if kind == 'quake':
        EP = V(-215, 27, terrain_h('hi', -215, 27) + 4)
        extra['EP'] = EP
        rgm = emission_mat('qring', (1.0, 0.25, 0.08), 0.0)
        rings = []
        for k in range(4):
            bpy.ops.mesh.primitive_torus_add(major_radius=1, minor_radius=0.005, major_segments=160, minor_segments=6, location=EP)
            r = bpy.context.object; r.data.materials.append(rgm); rings.append(r)
        extra['rings'] = rings; extra['rgm'] = rgm
        bpy.ops.mesh.primitive_uv_sphere_add(radius=6, location=EP); ep = bpy.context.object
        epm = emission_mat('epm', (1.0, 0.6, 0.3), 0.0); ep.data.materials.append(epm); extra['epm'] = epm
    if kind == 'push':
        am = arrow_mat()
        arrows = []
        for k, x in enumerate((-300, -20, 260)):
            a = arrow_obj(f'ar{k}', 220, 110, 14); a.data.materials.append(am); arrows.append((a, x, k))
        extra['arrows'] = arrows
        # asia arrows (blue, smaller, pointing south)
        bm_ = arrow_mat((0.2, 0.55, 1.0))
        asia = []
        for k, x in enumerate((-180, 160)):
            a = arrow_obj(f'as{k}', 130, 65, 9); a.data.materials.append(bm_); a.rotation_euler = (0, 0, math.pi); asia.append((a, x))
        extra['asia'] = asia
        # gps pins
        pm = emission_mat('pin', (1.0, 0.95, 0.4), 15.0)
        pins = []
        for (x, y) in [(-200, -120), (60, -90), (250, -160), (-60, -260)]:
            bpy.ops.mesh.primitive_cylinder_add(radius=2.0, depth=40, location=(x, y, terrain_h('hi', x, y) + 20))
            pc = bpy.context.object; pc.data.materials.append(principled_mat('pinpole', (0.9, 0.9, 0.9), 0.3))
            bpy.ops.mesh.primitive_uv_sphere_add(radius=6, location=(x, y, terrain_h('hi', x, y) + 44))
            ps_ = bpy.context.object; ps_.data.materials.append(pm); pins.append(ps_)
        extra['pins'] = pins

    def upd(f):
        t = (f - 1) / max(1, NF - 1)
        for k, n in enumerate(cls): n.inputs['W'].default_value = k * 2.0 + t * 0.15
        if kind == 'quake':
            EP = extra['EP']; Q0 = 8
            amp = 0.0 if f < Q0 else 6.0 * math.exp(-(f - Q0) / 14.0) + 0.8
            sh = shake(f, amp, 3, 2.2)
            base = V(-180, -330, 170) + V(0, 25 * t, -10 * t)
            look(c, base + sh, EP + V(30, 40, 0) + sh * 0.5, roll=sh.x * 0.25)
            c.data.lens = 30
            for k, r in enumerate(extra['rings']):
                p = (f - Q0) / 30.0 - k * 0.25
                r.hide_render = p <= 0
                rr = 10 + 330 * max(p, 0); r.scale = (rr, rr, rr * 0.3)
            extra['rgm'].node_tree.nodes[0].inputs[1].default_value = 14.0 if f >= Q0 else 0
            extra['epm'].node_tree.nodes[0].inputs[1].default_value = (25 * math.exp(-(f - Q0) / 10.0) + 4) if f >= Q0 else 2
            extra['flm'].node_tree.nodes[0].inputs[1].default_value = 4 + (10 * (0.5 + 0.5 * math.sin(f * 1.3)) if f >= Q0 else 0)
            TRACK.setdefault('ep', {})[f] = proj(EP)
        elif kind == 'fly':
            y = lerp(-210, -150, eio(t)); h = lerp(30, 36, eio(t))
            look(c, (lerp(-25, 5, t), y, h), (lerp(-10, 0, t), 25, lerp(12, 14, t)))
            c.data.lens = 28
        else:
            look(c, (lerp(-30, -10, eio(t)), lerp(-400, -370, eio(t)), lerp(720, 680, eio(t))), (0, lerp(-30, -20, t), 0))
            c.data.lens = 38
            for a, x, k in extra['arrows']:
                ph = (t * 1.8 + k * 0.33) % 1.0
                y = lerp(-330, -200, ease(ph)) ; a.location = (x, y, 30)
                s = 0.9 + 0.1 * math.sin(t * 20 + k)
                a.scale = (1, s, 1)
                a.hide_render = False
            for a, x in extra['asia']:
                a.location = (x, lerp(260, 200, eio(t)), 30)
            extra['flm'].node_tree.nodes[0].inputs[1].default_value = 8 + 6 * (0.5 + 0.5 * math.sin(t * 25))
            for k, p_ in enumerate(extra['pins']):
                p_.hide_render = ((f + k * 7) // 6) % 2 == 1 and t > 0.1
            TRACK.setdefault('front', {})[f] = proj(V(0, -60, 30))
        TRACK.setdefault('everest', {})[f] = proj(V(0, 0, pk))
    UPD = upd


def arrow_mat(col=(0.55, 0.02, 0.005)):
    m, nt = mat_new('arrow')
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.2)
    p.inputs['Base Color'].default_value = (*col, 1)
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.4)
    es = nt.new('ShaderNodeMapRange', i_3=0.3, i_4=2.5); nt.l.new(lw.outputs['Fresnel'], es.inputs[0]); nt.ln(es, p, 0, 'Emission Strength')
    p.inputs['Emission Color'].default_value = (*col, 1)
    p.inputs['Coat Weight'].default_value = 1.0
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def arrow_obj(name, L, W, H):
    # 2D arrow pointing +y, extruded
    sw = W * 0.45
    pts2 = [(-sw / 2, -L / 2), (sw / 2, -L / 2), (sw / 2, L * 0.1), (W / 2, L * 0.1), (0, L / 2), (-W / 2, L * 0.1), (-sw / 2, L * 0.1)]
    import bmesh
    bm = bmesh.new()
    vb = [bm.verts.new((x, y, 0)) for x, y in pts2]
    fc = bm.faces.new(vb)
    r = bmesh.ops.extrude_face_region(bm, geom=[fc])
    for v in [g for g in r['geom'] if isinstance(g, bmesh.types.BMVert)]: v.co.z += H
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = link(bpy.data.objects.new(name, me))
    bev = ob.modifiers.new('b', 'BEVEL'); bev.width = min(W, H) * 0.12; bev.segments = 3
    return ob


# ---------------------------------------------------------------- S12 cutaway plate tear
def grid_obj(name, P, mat):
    a_, b_ = P.shape[:2]
    idx = np.arange(a_ * b_).reshape(a_, b_)
    q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    me = bpy.data.meshes.new(name); co = P.reshape(-1, 3).astype(np.float32)
    me.vertices.add(len(co)); me.vertices.foreach_set('co', co.ravel())
    nf = len(q); me.loops.add(nf * 4); me.loops.foreach_set('vertex_index', q.ravel().astype(np.int32))
    me.polygons.add(nf); me.polygons.foreach_set('loop_start', np.arange(0, nf * 4, 4, dtype=np.int32))
    me.polygons.foreach_set('loop_total', np.full(nf, 4, np.int32)); me.update(calc_edges=True)
    ob = link(bpy.data.objects.new(name, me)); ob.data.materials.append(mat)
    return ob


def sh_cut():
    global UPD
    ez = 3.0
    tob = terrain('hi', ez=ez, grid=512 if LOW else 1024, sub=(0.43, 0.70, 0.06, 0.94))
    T = TER['hi']; off = T['off']; sx, sy = T['sx'], T['sy']
    xa, xb, ya, yb = -sx / 2 + off[0], sx / 2 + off[0], -sy / 2 + off[1], sy / 2 + off[1]
    mt = terrain_mat('hi', haze=(0.7, 0.78, 0.9), hk=0.0003, hs=1.0, sat=1.15, bump=0.2)
    tob.data.materials.append(mt)
    DEP = 260.0
    L = yb - ya
    def moho(y): return 40 + 35 * ease((y - (ya + 0.33 * L)) / (0.3 * L))
    g = T['g']; ny, nx = g.shape
    yy = np.linspace(yb, ya, ny); xx = np.linspace(xa, xb, nx)
    nz = 24
    cm = crust_mat(); mm = mantle_mat()
    # east crust wall
    prof = g[:, -1] / 1000 * ez
    P = np.zeros((nz, ny, 3), np.float32)
    for k in range(nz):
        w = k / (nz - 1); P[k, :, 0] = xb; P[k, :, 1] = yy; P[k, :, 2] = prof * (1 - w) - np.array([moho(y) for y in yy]) * w
    grid_obj('eastwall', P, cm)
    # south crust wall
    profS = g[-1, :] / 1000 * ez
    P = np.zeros((nz, nx, 3), np.float32)
    for k in range(nz):
        w = k / (nz - 1); P[k, :, 0] = xx; P[k, :, 1] = ya; P[k, :, 2] = profS * (1 - w) - moho(ya) * w
    grid_obj('southwall', P, cm)
    # crust underside
    ys2 = np.linspace(ya, yb, 120); xs2 = np.linspace(xa, xb, 30)
    X2, Y2 = np.meshgrid(xs2, ys2); Z2 = -np.array([moho(y) for y in ys2])[:, None] * np.ones_like(X2)
    grid_obj('moho', np.stack([X2, Y2, Z2], -1), cm)
    # mantle box: west wall, north wall, floor
    zs3 = np.linspace(-30, -DEP, 30)
    Yw, Zw = np.meshgrid(np.linspace(ya, yb, 60), zs3); grid_obj('westwall', np.stack([np.full_like(Yw, xa), Yw, Zw], -1), mm)
    Xn, Zn = np.meshgrid(np.linspace(xa, xb, 30), zs3); grid_obj('northwall', np.stack([Xn, np.full_like(Xn, yb), Zn], -1), mm)
    Xf, Yf = np.meshgrid(np.linspace(xa, xb, 30), np.linspace(ya, yb, 60)); grid_obj('floor', np.stack([Xf, Yf, np.full_like(Xf, -DEP)], -1), mm)
    y_hinge = ya + 0.36 * L
    def slab_top(y):
        if y <= y_hinge: return -(moho(y) + 3)
        d = moho(y_hinge) + 3 + (y - y_hinge) * 0.22 + (max(0.0, y - y_hinge - 180) ** 1.5) * 0.03
        return -min(d, 215)
    TH = 30.0
    yk = np.linspace(ya + 3, yb - 60, 160)
    def slab_mesh(name, x0, x1, y0=None, y1=None):
        import bmesh
        yk = np.linspace(y0 if y0 is not None else ya + 3, y1 if y1 is not None else yb - 60, 120)
        xs_ = np.linspace(x0, x1, 16)
        topv = np.array([[(x, y, slab_top(y)) for y in yk] for x in xs_], np.float32)
        botv = topv.copy(); botv[..., 2] -= TH
        bm = bmesh.new()
        def addgrid(Pg, rev):
            a_, b_ = Pg.shape[:2]; vs = [[bm.verts.new(tuple(Pg[i, j])) for j in range(b_)] for i in range(a_)]
            for i in range(a_ - 1):
                for j in range(b_ - 1):
                    f_ = [vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1]]
                    bm.faces.new(f_[::-1] if rev else f_)
            return vs
        vt = addgrid(topv, False); vb = addgrid(botv, True)
        a_, b_ = topv.shape[:2]
        for i in range(a_ - 1):
            for j in (0, b_ - 1):
                bm.faces.new([vt[i][j], vt[i + 1][j], vb[i + 1][j], vb[i][j]])
        for j in range(b_ - 1):
            for i in (0, a_ - 1):
                bm.faces.new([vt[i][j], vt[i][j + 1], vb[i][j + 1], vb[i][j]])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
        for p in me.polygons: p.use_smooth = True
        return link(bpy.data.objects.new(name, me))
    xm = (xa + xb) / 2
    sA = slab_mesh('slabA', xa + 2, xm - 2)
    piv = V(xm, y_hinge + 40, slab_top(y_hinge + 40))
    sB0 = slab_mesh('slabB0', xm + 2, xb + 30, ya + 3, piv.y)
    sB = slab_mesh('slabB', xm + 2, xb + 30, piv.y, yb - 60)
    smat = slab_mat(); sA.data.materials.append(smat); sB.data.materials.append(smat); sB0.data.materials.append(smat)
    bpy.ops.mesh.primitive_plane_add(size=1); mg = bpy.context.object
    mg.rotation_euler = (0, math.pi / 2, 0)
    mgm = emission_mat('magma', (1.0, 0.35, 0.06), 0.0); mg.data.materials.append(mgm)
    world_color((0.035, 0.04, 0.055), 1.0)
    sun(35, 130, 3.2, col=(1, 0.95, 0.88))
    c = camera(30, (0.5, 8000))
    piv = V(xm, y_hinge + 40, slab_top(y_hinge + 40))

    def upd(f):
        t = (f - 1) / max(1, NF - 1)
        o = ease((t - 0.42) / 0.45)
        R = Matrix.Rotation(math.radians(-16 * o), 4, 'X')
        sB.matrix_world = Matrix.Translation((14 * o, 0, -10 * o)) @ Matrix.Translation(piv) @ R @ Matrix.Translation(-piv)
        mg.location = (xm + 7 * o, piv.y + 230, slab_top(piv.y + 230) - TH / 2 - 30 * o)
        mg.scale = (TH + 110 * o, 430, 1)
        mgm.node_tree.nodes[0].inputs[1].default_value = 6 * o
        loc = lv((xb + 430, ya - 430, 340), (xb + 300, ya - 290, 210), eio(t))
        tgt = lv((xm, ya + 280, -60), (xm + 20, piv.y + 140, -95), eio(t))
        look(c, loc, tgt)
        c.data.lens = lerp(30, 36, eio(t))
        ys_ = ya + 0.22 * L
        TRACK.setdefault('slab', {})[f] = proj(V(xb + 15, ys_, slab_top(ys_) - TH / 2))
        TRACK.setdefault('tear', {})[f] = proj(V(xm + 10, piv.y + 220, slab_top(piv.y + 220) - TH))
        TRACK.setdefault('tibet', {})[f] = proj(V(xm, ya + 0.72 * L, 20))
        TRACK.setdefault('indsurf', {})[f] = proj(V(xm, ya + 0.1 * L, 5))
    UPD = upd


def crust_mat():
    m, nt = mat_new('crust')
    geo = nt.new('ShaderNodeNewGeometry'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Position'], sep.inputs[0])
    tc = nt.new('ShaderNodeTexCoord')
    n = nt.new('ShaderNodeTexNoise', i_Scale=0.02, i_Detail=6.0); nt.l.new(geo.outputs['Position'], n.inputs['Vector'])
    wz = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=12.0); nt.ln(n, wz); nt.l.new(sep.outputs[2], wz.inputs[2])
    cr = nt.new('ShaderNodeValToRGB'); mr = nt.new('ShaderNodeMapRange', i_1=-300, i_2=10); nt.ln(wz, mr); nt.ln(mr, cr)
    e = cr.color_ramp.elements
    e[0].position = 0.0; e[0].color = (1.0, 0.55, 0.12, 1)
    e[1].position = 1.0; e[1].color = (0.55, 0.45, 0.35, 1)
    for pos, col in [(0.35, (0.75, 0.18, 0.04)), (0.62, (0.35, 0.08, 0.03)), (0.70, (0.2, 0.17, 0.16)), (0.80, (0.36, 0.3, 0.26)), (0.9, (0.5, 0.42, 0.33))]:
        x = e.new(pos); x.color = (*col, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.85); nt.ln(cr, p, 0, 'Base Color')
    em = nt.new('ShaderNodeMapRange', i_1=-120, i_2=-300, i_3=0.0, i_4=1.5); nt.l.new(sep.outputs[2], em.inputs[0])
    nt.ln(em, p, 0, 'Emission Strength'); nt.ln(cr, p, 0, 'Emission Color')
    it = nt.new('ShaderNodeTexImage'); it.image = img(f'{A}/tex/rock_surface/diff.jpg'); it.projection = 'BOX'
    mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (0.01, 0.01, 0.01); nt.l.new(geo.outputs['Position'], mp.inputs[0]); nt.ln(mp, it)
    bw = nt.new('ShaderNodeRGBToBW'); nt.ln(it, bw)
    bp = nt.new('ShaderNodeBump', i_Strength=0.5); nt.ln(bw, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def mantle_mat():
    m, nt = mat_new('mantle')
    geo = nt.new('ShaderNodeNewGeometry')
    n = nt.new('ShaderNodeTexNoise', i_Scale=0.012, i_Detail=8.0); nt.l.new(geo.outputs['Position'], n.inputs['Vector'])
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Position'], sep.inputs[0])
    cr = nt.new('ShaderNodeValToRGB'); nt.ln(n, cr)
    e = cr.color_ramp.elements; e[0].position = 0.35; e[0].color = (0.35, 0.05, 0.01, 1); e[1].position = 0.7; e[1].color = (1.0, 0.5, 0.1, 1)
    dz = nt.new('ShaderNodeMapRange', i_1=-60, i_2=-300, i_3=0.25, i_4=1.6); nt.l.new(sep.outputs[2], dz.inputs[0])
    em = nt.new('ShaderNodeEmission'); nt.ln(cr, em); nt.ln(dz, em, 0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(em, o)
    return m


def slab_mat():
    m, nt = mat_new('slab')
    geo = nt.new('ShaderNodeNewGeometry')
    it = nt.new('ShaderNodeTexImage'); it.image = img(f'{A}/tex/rock_surface/diff.jpg'); it.projection = 'BOX'
    mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (0.015, 0.015, 0.015); nt.l.new(geo.outputs['Position'], mp.inputs[0]); nt.ln(mp, it)
    tint = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(it.outputs[0], tint.inputs[6])
    tint.inputs[7].default_value = (0.35, 0.45, 0.62, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.7); nt.l.new(tint.outputs[2], p.inputs['Base Color'])
    bw = nt.new('ShaderNodeRGBToBW'); nt.ln(it, bw)
    bp = nt.new('ShaderNodeBump', i_Strength=0.7); nt.ln(bw, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.15)
    em = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=1.2); nt.l.new(lw.outputs['Fresnel'], em.inputs[0])
    nt.ln(em, p, 0, 'Emission Strength'); p.inputs['Emission Color'].default_value = (0.2, 0.55, 1.0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'orb54.py')).read())
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ev54.py')).read())
# ======================================================================= build + render
BUILD = {'S01': lambda: sh_everest('hero'), 'S02': lambda: sh_everest('flood'), 'S03': sh_sea, 'S04': sh_fossil,
         'S05': lambda: sh_orb('drift'), 'S06': lambda: sh_orb('collide'), 'S07': lambda: sh_orb('rise'),
         'S08': lambda: sh_hima('fly'), 'S09': lambda: sh_hima('push'), 'S10': lambda: sh_everest('uplift'),
         'S11': lambda: sh_hima('quake'), 'S12': sh_cut, 'S13': lambda: sh_everest('dusk')}
BUILD[SID]()
S.frame_start, S.frame_end = 1, NF


def render_frame(f):
    S.frame_set(f); UPD(f)
    S.render.filepath = f'{OUT}/{SID}_{f:04d}.jpg'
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
