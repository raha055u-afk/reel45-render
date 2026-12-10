import bpy, sys, os, math, json, random
import numpy as np
from mathutils import Vector, Euler, Matrix, Quaternion

argv = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = argv[0], argv[1], float(argv[2]), int(argv[3])
FRAME = int(argv[4]) if len(argv) > 4 else None
A = os.environ.get('ASSETS', '/home/user/reel53/assets')
OUT = os.environ.get('OUT', '/home/user/reel53/st')
LOW = bool(os.environ.get('LOWMEM'))
SHOTS = {'S01': (0, 128), 'S02': (128, 208), 'S03': (208, 350), 'S04': (350, 508), 'S05': (508, 700),
         'S06': (700, 917), 'S07': (917, 1125)}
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
S.cycles.volume_bounces = 0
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


# ======================================================================= KLEIN GEOMETRY
KB = np.load(f'{A}/kb.npz')
KS, KC, KR, KP = KB['s'], KB['C'], KB['r'], KB['phi']
NU = len(KS)
NV = 96 if not LOW else 64
CEN = Vector((0.25, 0.0, 1.55))


def surf(C, r, phi, nv=NV, v0=0.0, v1=2 * math.pi, closed=True):
    v = np.linspace(v0, v1, nv, endpoint=not closed)
    E1 = np.stack([np.cos(phi), np.zeros_like(phi), np.sin(phi)], 1)
    E2 = np.array([0, 1, 0.0])
    return C[:, None] + r[:, None, None] * (np.cos(v)[None, :, None] * E1[:, None] + np.sin(v)[None, :, None] * E2), v


def tube_mesh(name, X, closed=True, smooth=True):
    nu, nv = X.shape[:2]
    me = bpy.data.meshes.new(name)
    faces = []
    jn = nv if closed else nv - 1
    for i in range(nu - 1):
        for j in range(jn):
            j2 = (j + 1) % nv
            faces.append((i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j2, i * nv + j2))
    me.from_pydata(X.reshape(-1, 3).tolist(), [], faces)
    uvl = me.uv_layers.new(name='UVMap')
    uu = np.repeat(np.linspace(0, 1, nu), nv); vv = np.tile(np.linspace(0, 1, nv, endpoint=closed is False), nu)
    loops = np.zeros(len(me.loops), np.int64); me.loops.foreach_get('vertex_index', loops)
    uvs = np.stack([uu[loops], vv[loops]], 1)
    # fix v wrap on the seam faces
    if closed:
        fi = np.repeat(np.arange(len(faces)), 4); jj = (fi % jn)
        wrapf = jj == nv - 1
        uvs[wrapf & (uvs[:, 1] < 0.5), 1] += 1.0
    uvl.data.foreach_set('uv', uvs.ravel())
    if smooth: me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    ob = link(bpy.data.objects.new(name, me))
    return ob


def set_verts(ob, X):
    ob.data.vertices.foreach_set('co', X.reshape(-1).astype(np.float32)); ob.data.update()


def kb_object(name='KB', nv=NV, half=None, sub=1):
    if half == 'back': X, _ = surf(KC, KR, KP, nv // 2 + 1, math.pi, 2 * math.pi, closed=False)
    else: X, _ = surf(KC, KR, KP, nv)
    X = X[::sub]
    ob = tube_mesh(name, X, closed=half is None)
    return ob


def wire_object(name='KBW', nu=40, nv=20, mat=None, thick=0.006):
    idx = np.linspace(0, NU - 1, nu).astype(int)
    X, _ = surf(KC[idx], KR[idx], KP[idx], nv)
    ob = tube_mesh(name, X)
    md = ob.modifiers.new('w', 'WIREFRAME'); md.thickness = thick; md.use_replace = True; md.use_even_offset = False
    if mat: ob.data.materials.append(mat)
    ob.visible_shadow = False
    return ob


# ======================================================================= MATERIALS
def glass_mat(name='glass', tint=(0.88, 0.96, 1.0), rim=(0.25, 0.9, 1.0), rim_s=0.6, film=380.0, flow=False, reveal=False):
    m, nt = mat_new(name)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.015, i_IOR=1.5)
    p.inputs['Base Color'].default_value = (0, 0, 0, 1)
    try:
        p.inputs['Thin Film Thickness'].default_value = film; p.inputs['Thin Film IOR'].default_value = 1.38
    except Exception: pass
    fr = nt.new('ShaderNodeFresnel', i_IOR=1.5)
    inv = nt.new('ShaderNodeMath', operation='SUBTRACT', i_0=1.0); nt.ln(fr, inv, 0, 1)
    tc = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(inv, tc, 0, 0)
    tc.inputs[6].default_value = (0, 0, 0, 1); tc.inputs[7].default_value = (*tint, 1)
    col = tc.outputs[2]
    uv = nt.new('ShaderNodeUVMap')
    sepuv = nt.new('ShaderNodeSeparateXYZ'); nt.ln(uv, sepuv)
    if flow:
        # liquid band travelling along s
        fv = nt.new('ShaderNodeValue', name='flow'); fv.outputs[0].default_value = 0.0
        sub_ = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.l.new(sepuv.outputs[0], sub_.inputs[0]); nt.ln(fv, sub_, 0, 1)
        fr_ = nt.new('ShaderNodeMath', operation='FRACT'); nt.ln(sub_, fr_)
        band = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.35, i_3=1.0, i_4=0.0); nt.ln(fr_, band)
        bp = nt.new('ShaderNodeMath', operation='POWER', i_1=1.5); nt.ln(band, bp)
        amt = nt.new('ShaderNodeValue', name='flowamt'); amt.outputs[0].default_value = 0.0
        bm = nt.new('ShaderNodeMath', operation='MULTIPLY', use_clamp=True); nt.ln(bp, bm); nt.ln(amt, bm, 0, 1)
        nz = nt.new('ShaderNodeTexNoise', i_Scale=14.0, i_Detail=4.0)
        nt.ln(uv, nz)
        bm2 = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_2=0.6); nt.ln(nz, bm2); bm2.inputs[1].default_value = 0.6
        bm3 = nt.new('ShaderNodeMath', operation='MULTIPLY', use_clamp=True); nt.ln(bm, bm3); nt.ln(bm2, bm3, 0, 1)
        lc = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(bm3, lc, 0, 0); nt.l.new(col, lc.inputs[6])
        lc.inputs[7].default_value = (0.25, 0.75, 1.0, 1); col = lc.outputs[2]
        FLOWBAND['n'] = bm3
    tr = nt.new('ShaderNodeBsdfTransparent'); nt.l.new(col, tr.inputs[0])
    ad = nt.new('ShaderNodeAddShader'); nt.ln(p, ad, 0, 0); nt.ln(tr, ad, 0, 1)
    sh = ad
    if flow:
        le = nt.new('ShaderNodeEmission', i_Strength=2.5); le.inputs[0].default_value = (0.1, 0.55, 1.0, 1)
        lm = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.6); nt.ln(FLOWBAND['n'], lm)
        mx = nt.new('ShaderNodeMixShader'); nt.ln(lm, mx); nt.ln(sh, mx, 0, 1); nt.ln(le, mx, 0, 2); sh = mx
    # rim glow
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.12)
    rv = nt.new('ShaderNodeValue', name='rim'); rv.outputs[0].default_value = rim_s
    rm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.l.new(lw.outputs['Facing'], rm.inputs[0]); nt.ln(rv, rm, 0, 1)
    pw = nt.new('ShaderNodeMath', operation='POWER', i_1=3.0); nt.l.new(lw.outputs['Facing'], pw.inputs[0])
    rm2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(pw, rm2); nt.ln(rv, rm2, 0, 1)
    em = nt.new('ShaderNodeEmission'); em.inputs[0].default_value = (*rim, 1); nt.ln(rm2, em, 0, 1)
    ad2 = nt.new('ShaderNodeAddShader'); nt.ln(sh, ad2, 0, 0); nt.ln(em, ad2, 0, 1); sh = ad2
    if reveal:
        geo = nt.new('ShaderNodeNewGeometry'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Position'], sp.inputs[0])
        rz = nt.new('ShaderNodeValue', name='revz'); rz.outputs[0].default_value = 10.0
        d = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.ln(rz, d, 0, 0); nt.l.new(sp.outputs[2], d.inputs[1])
        g = nt.new('ShaderNodeMapRange', i_1=-0.02, i_2=0.02); nt.ln(d, g)
        tr2 = nt.new('ShaderNodeBsdfTransparent')
        mx = nt.new('ShaderNodeMixShader'); nt.ln(g, mx); nt.ln(tr2, mx, 0, 1); nt.ln(sh, mx, 0, 2); sh = mx
        # scan line glow at the front
        ad_ = nt.new('ShaderNodeMath', operation='ABSOLUTE'); nt.ln(d, ad_)
        sl = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.06, i_3=1.0, i_4=0.0); nt.ln(ad_, sl)
        se = nt.new('ShaderNodeEmission', i_Strength=12.0); se.inputs[0].default_value = (0.3, 0.95, 1.0, 1); nt.ln(sl, se, 0, 1)
        ad3 = nt.new('ShaderNodeAddShader'); nt.ln(sh, ad3, 0, 0); nt.ln(se, ad3, 0, 1); sh = ad3
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(sh, o)
    m.blend_method = 'HASHED'
    return m


FLOWBAND = {}


def twotone_mat(name='tt', outc=(0.02, 0.55, 0.55), inc=(0.95, 0.28, 0.06), rough=0.32, alpha=1.0, grid=True):
    m, nt = mat_new(name)
    geo = nt.new('ShaderNodeNewGeometry')
    mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(geo.outputs['Backfacing'], mx.inputs[0])
    mx.inputs[6].default_value = (*inc, 1); mx.inputs[7].default_value = (*outc, 1)
    col = mx.outputs[2]
    if grid:
        uv = nt.new('ShaderNodeUVMap'); sp = nt.new('ShaderNodeSeparateXYZ'); nt.ln(uv, sp)
        def lines(sock, n):
            mm = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=n); nt.l.new(sock, mm.inputs[0])
            fr = nt.new('ShaderNodeMath', operation='PINGPONG', i_1=0.5); nt.ln(mm, fr)
            st = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.06, i_3=1.0, i_4=0.0); nt.ln(fr, st)
            return st
        a = lines(sp.outputs[0], 48); b = lines(sp.outputs[1], 24)
        mxl = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.ln(a, mxl); nt.ln(b, mxl, 0, 1)
        gm = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.35); nt.ln(mxl, gm)
        mg = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(gm, mg); nt.l.new(col, mg.inputs[6]); mg.inputs[7].default_value = (1, 1, 1, 1)
        col = mg.outputs[2]
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=rough); nt.l.new(col, p.inputs['Base Color'])
    p.inputs['Coat Weight'].default_value = 0.4
    sh = p
    if alpha < 1:
        tr = nt.new('ShaderNodeBsdfTransparent')
        av = nt.new('ShaderNodeValue', name='alpha'); av.outputs[0].default_value = alpha
        mm = nt.new('ShaderNodeMixShader'); nt.ln(av, mm); nt.ln(tr, mm, 0, 1); nt.ln(p, mm, 0, 2); sh = mm
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(sh, o)
    return m


def area(name, loc, tgt, power, col=(1, 1, 1), size=1.5):
    l = bpy.data.lights.new(name, 'AREA'); l.energy = power; l.color = col; l.size = size
    o = link(bpy.data.objects.new(name, l)); o.location = loc
    d = Vector(tgt) - Vector(loc); o.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    return o


def studio(strength=0.55, cam=(0.0035, 0.0045, 0.008), warm=1.0):
    world_hdri('studio_small_09_2k', strength, rot=math.radians(30), cam=cam)
    area('key', (4.5, 4.0, 4.5), CEN, 450 * warm, (1.0, 0.86, 0.72), 2.5)
    area('rimT', (-4.0, -3.5, 3.0), CEN, 600, (0.3, 0.85, 1.0), 2.0)
    area('rimO', (4.0, -4.0, 1.0), CEN, 400, (1.0, 0.45, 0.15), 2.0)


def bokeh(n=110, seed=3, rmin=10, rmax=20):
    if not os.environ.get('BOKEH3D'): return
    rr = random.Random(seed)
    mats = [emission_mat('bk0', (1.0, 0.6, 0.3), 6.0), emission_mat('bk1', (0.3, 0.8, 1.0), 6.0), emission_mat('bk2', (1, 1, 1), 3.0)]
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1)
    base = bpy.context.object; me = base.data; bpy.data.objects.remove(base)
    for k in range(n):
        while True:
            p = Vector((rr.uniform(-1, 1), rr.uniform(-1, 1), rr.uniform(-1, 1)))
            if 0.2 < p.length <= 1: break
        p = p.normalized() * rr.uniform(rmin, rmax) + CEN
        o = link(bpy.data.objects.new(f'bk{k}', me.copy())); o.location = p; s = rr.uniform(0.03, 0.1); o.scale = (s, s, s)
        o.data.materials.append(mats[k % 3]); o.visible_shadow = False


def camera_dof(c, dist, fstop=2.2):
    c.data.dof.use_dof = True; c.data.dof.focus_distance = dist; c.data.dof.aperture_fstop = fstop


def orbit(c, ang, dist, h, tgt=CEN, lens=50, fstop=2.4, roll=0.0):
    a = math.radians(ang)
    loc = Vector((tgt[0] + math.sin(a) * dist, tgt[1] + math.cos(a) * dist, tgt[2] + h))
    look(c, loc, tgt, roll); c.data.lens = lens
    camera_dof(c, (Vector(tgt) - loc).length, fstop)


def proj(p):
    from bpy_extras.object_utils import world_to_camera_view
    bpy.context.view_layer.update()
    co = world_to_camera_view(S, S.camera, Vector(p))
    return [round(co.x * 1080, 1), round((1 - co.y) * 1920, 1), round(co.z, 3)]


UPD = None
TRACK = {}


def trk(key, f, p):
    TRACK.setdefault(key, {})[f] = proj(p)


# ======================================================================= SHOTS
def sh_hook():
    """S01: wireframe scan -> glass reveal, slow orbit push-in"""
    global UPD
    studio(); bokeh()
    kb = kb_object(); gm = glass_mat('glass', reveal=True); kb.data.materials.append(gm)
    wm = emission_mat('wire', (0.25, 0.95, 1.0), 3.0)
    wire = wire_object(mat=wm)
    wn = wm.node_tree.nodes
    es = [n for n in wn if n.type == 'EMISSION'][0]
    c = camera(50)
    def upd(f):
        t = (f - 1) / (NF - 1)
        orbit(c, lerp(-28, 18, eio(t)), lerp(8.6, 6.9, eio(t)), lerp(0.2, 0.9, eio(t)), lens=50, fstop=1.8)
        gm.node_tree.nodes['revz'].outputs[0].default_value = lerp(-0.1, 3.3, ease((f - 8) / 42))
        es.inputs[1].default_value = lerp(3.5, 0.5, ease((f - 40) / 40))
        if f == 1 or MODE == 'track': trk('kb', f, CEN); trk('top', f, (0.45, 0, 3.1))
    UPD = upd


def sh_sides():
    """S02: cut-away two tone: outside teal, inside orange"""
    global UPD
    studio(0.5)
    bokeh()
    kb = kb_object('KBh', half='back'); kb.data.materials.append(twotone_mat('tt', grid=True))
    # thin rim on the cut edge
    c = camera(45)
    def upd(f):
        t = (f - 1) / (NF - 1)
        orbit(c, lerp(160, 25, eio(t)), lerp(7.6, 6.8, eio(t)), lerp(1.2, 0.7, eio(t)), lens=45, fstop=4.0)
        if f == 1 or MODE == 'track': trk('kb', f, CEN); trk('in', f, (-0.45, -0.3, 1.0)); trk('out', f, (0.85, -0.2, 2.2))
    UPD = upd


# ---------------------------------------------------------------- surface point helpers
def kpt(s, v):
    s = s % 1.0
    C = np.array([np.interp(s, KS, KC[:, i]) for i in range(3)]); r = np.interp(s, KS, KR); ph = np.interp(s, KS, KP)
    E1 = np.array([math.cos(ph), 0, math.sin(ph)]); E2 = np.array([0, 1.0, 0])
    return C + r * (math.cos(v) * E1 + math.sin(v) * E2)


def knorm(s, v, h=1e-3):
    a = kpt(s + h, v) - kpt(s - h, v); b = kpt(s, v + h) - kpt(s, v - h)
    n = np.cross(a, b); return n / (np.linalg.norm(n) + 1e-9)


def ant_path(p, v0=math.pi / 2, off=0.035):
    """p in [0,2]: loop 1 on side A (outside of bulb), loop 2 on side B"""
    s = p % 1.0; side = -1.0 if p < 1.0 else 1.0
    if s > 0.995: s = 0.995
    if s < 0.005 and p >= 1.0: s = 0.005
    P = kpt(s, v0); n = knorm(s, v0) * side
    return P + n * off, n


def load_ant(scale=0.0022):
    bpy.ops.import_scene.gltf(filepath=f'{A}/models/ant/scene.gltf')
    meshes = [o for o in bpy.context.selected_objects if o.type == 'MESH']
    root = link(bpy.data.objects.new('ANT', None))
    for o in meshes:
        mw = o.matrix_world.copy(); o.parent = None; o.data.transform(mw)
        # forward -X -> +Y local ; up Z ; feet at 0
        o.data.transform(Matrix.Translation((0, 0, 38.0)))
        o.data.transform(Matrix.Rotation(math.radians(-90), 4, 'Z'))
        o.data.transform(Matrix.Scale(scale, 4))
        o.matrix_world = Matrix.Identity(4); o.parent = root
    for o in list(bpy.data.objects):
        if o.type == 'EMPTY' and o is not root and not o.children: bpy.data.objects.remove(o)
    return root


def place(ob, P, fwd, up):
    up = Vector(up).normalized(); f = Vector(fwd); f = (f - up * f.dot(up)).normalized()
    side = f.cross(up)
    M = Matrix((side, f, up)).transposed().to_4x4(); M.translation = Vector(P)
    ob.matrix_world = M


def sh_ant():
    """S03: ant walks on the surface: outside -> through the wall -> inside -> back outside"""
    global UPD
    studio(); bokeh()
    kb = kb_object(); kb.data.materials.append(glass_mat('glass', rim_s=0.35))
    wm = emission_mat('wire', (0.25, 0.95, 1.0), 0.35); wire_object(mat=wm, thick=0.004)
    ant = load_ant()
    tm = emission_mat('trail', (1.0, 0.42, 0.06), 4.0)
    cu = bpy.data.curves.new('trail', 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = 0.006; cu.bevel_resolution = 3
    tob = link(bpy.data.objects.new('trail', cu)); cu.materials.append(tm); tob.visible_shadow = False
    P0, P1 = 0.06, 2.0
    def pp(f):   # path progress
        return lerp(P0, P1, eio((f - 4) / (NF - 14)) * 0.15 + 0.85 * clamp((f - 4) / (NF - 14)))
    pl = bpy.data.lights.new('antl', 'POINT'); pl.energy = 25; pl.color = (1.0, 0.85, 0.7); pl.shadow_soft_size = 0.2
    plo = link(bpy.data.objects.new('antl', pl))
    c = camera(42)
    def upd(f):
        t = (f - 1) / (NF - 1)
        p = pp(f)
        P, n = ant_path(p); P2, _ = ant_path(min(p + 0.004, 1.999) if p < 1 or True else p)
        fwd = P2 - P if np.linalg.norm(P2 - P) > 1e-6 else np.array([0, 0, 1.0])
        place(ant, P, fwd, n)
        # trail
        while cu.splines: cu.splines.remove(cu.splines[0])
        ps = np.arange(P0, p, 0.004)
        if len(ps) > 2:
            sp = cu.splines.new('POLY'); sp.points.add(len(ps) - 1)
            for k, q in enumerate(ps):
                Q, _ = ant_path(q, off=0.012); sp.points[k].co = (*Q, 1)
        plo.location = Vector(P) + Vector(n) * 0.35
        tg = Vector(CEN).lerp(Vector(P), 0.45)
        orbit(c, lerp(10, 40, eio(t)), lerp(6.0, 5.4, eio(t)), lerp(0.9, 0.4, eio(t)), tgt=tg, lens=42, fstop=4.0)
        trk('ant', f, P); trk('kb', f, CEN)
    UPD = upd


def ocean_mat():
    m, nt = mat_new('ocean')
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.03, i_IOR=1.33)
    p.inputs['Base Color'].default_value = (0.004, 0.03, 0.05, 1)
    p.inputs['Subsurface Weight'].default_value = 0.0
    # foam from ocean modifier vertex color
    at = nt.new('ShaderNodeAttribute'); at.attribute_name = 'foam'
    fm = nt.new('ShaderNodeMapRange', i_1=0.35, i_2=1.0); nt.l.new(at.outputs['Fac'], fm.inputs[0])
    mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(fm, mx); mx.inputs[6].default_value = (0.004, 0.03, 0.05, 1); mx.inputs[7].default_value = (0.8, 0.85, 0.9, 1)
    nt.ln(mx, p, 2, 'Base Color')
    rr = nt.new('ShaderNodeMapRange', i_3=0.03, i_4=0.6); nt.ln(fm, rr); nt.ln(rr, p, 0, 'Roughness')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def water_stream_mat():
    m, nt = mat_new('stream')
    tc = nt.new('ShaderNodeTexCoord')
    n = nt.new('ShaderNodeTexNoise', i_Scale=6.0, i_Detail=6.0, name='sn'); n.noise_dimensions = '4D'
    mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (3, 3, 0.6); nt.l.new(tc.outputs['Object'], mp.inputs[0]); nt.ln(mp, n)
    bp = nt.new('ShaderNodeBump', i_Strength=0.6); nt.ln(n, bp, 0, 'Height')
    g = nt.new('ShaderNodeBsdfGlass', i_Roughness=0.02, i_IOR=1.33); g.inputs[0].default_value = (0.75, 0.92, 1.0, 1)
    nt.ln(bp, g, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(g, o)
    return m


def sh_ocean():
    """S04: bottle over the ocean, water pouring onto it, liquid band racing around and never staying inside"""
    global UPD
    world_hdri('qwantani_dusk_2_puresky_2k', 0.9, rot=math.radians(200))
    area('key', (4.5, 4.0, 4.5), CEN, 300, (1.0, 0.8, 0.6), 2.5)
    area('rimT', (-4.0, -3.5, 3.0), CEN, 300, (0.4, 0.8, 1.0), 2.0)
    # ocean
    bpy.ops.mesh.primitive_plane_add(size=2)
    oc = bpy.context.object; oc.name = 'ocean'
    md = oc.modifiers.new('oc', 'OCEAN'); md.geometry_mode = 'GENERATE'; md.size = 1.0; md.spatial_size = 60
    md.resolution = 10 if LOW else 16; md.wave_scale = 0.9; md.choppiness = 1.3; md.wind_velocity = 14; md.use_foam = False
    md.foam_layer_name = 'foam'; md.foam_coverage = 0.25; md.repeat_x = 1; md.repeat_y = 1
    oc.location = (0, 0, -1.3)
    oc.data.materials.append(ocean_mat())
    kb = kb_object(); gm = glass_mat('glass', rim_s=0.3, flow=True); kb.data.materials.append(gm)
    root = link(bpy.data.objects.new('ROOT', None)); kb.parent = root
    # stream: tapered cylinder from the sky to the top of the handle
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.11, depth=6.0, location=(0.45, 0, 3.12 + 3.0))
    st = bpy.context.object; st.data.materials.append(water_stream_mat()); st.parent = root
    bpy.ops.object.shade_smooth()
    sn = st.data.materials[0].node_tree.nodes['sn']
    fl = gm.node_tree.nodes['flow']; fa = gm.node_tree.nodes['flowamt']
    c = camera(30)
    def upd(f):
        t = (f - 1) / (NF - 1)
        md.time = 2.0 + t * 4.0
        root.location = (0, 0, 0.05 * math.sin(t * 5.0))
        root.rotation_euler = (0, 0, math.radians(lerp(-15, 15, t)))
        sn.inputs['W'].default_value = t * 6
        st.scale = (1, 1, 1.0)
        fl.outputs[0].default_value = t * 2.6
        fa.outputs[0].default_value = ease((f - 15) / 25)
        a = lerp(-20, 15, eio(t))
        orbit(c, a, lerp(8.6, 6.8, eio(t)), lerp(-0.9, 0.1, eio(t)), tgt=CEN + Vector((0, 0, 0.35)), lens=32, fstop=5.6)
        trk('kb', f, CEN); trk('top', f, (0.45, 0, 3.1))
    UPD = upd


# ---------------------------------------------------------------- construction morph
CYL_C = np.stack([np.zeros(NU), np.zeros(NU), 0.15 + KS * 3.3], 1); CYL_R = np.full(NU, 0.30); CYL_P = np.zeros(NU)


def morph_w(f):
    s = KS
    f0 = np.where(s < 0.32, 48 + s * 40, np.where(s < 0.62, 58 + (s - 0.32) * 140, np.where(s < 0.84, 108 + (s - 0.62) * 130, 140 + (s - 0.84) * 110)))
    w = np.clip((f - f0) / 34.0, 0, 1)
    return w * w * (3 - 2 * w)


def sh_build():
    """S05: tube -> bend -> through its own wall -> join"""
    global UPD
    studio(0.5); bokeh()
    X, _ = surf(CYL_C, CYL_R, CYL_P)
    kb = tube_mesh('KBm', X); kb.data.materials.append(twotone_mat('tt', alpha=0.72))
    c = camera(40)
    def upd(f):
        t = (f - 1) / (NF - 1)
        w = morph_w(f)
        C = CYL_C * (1 - w[:, None]) + KC * w[:, None]; r = CYL_R * (1 - w) + KR * w; ph = CYL_P * (1 - w) + KP * w
        X, _ = surf(C, r, ph); set_verts(kb, X)
        sc = ease(f / 14.0) * 0.999 + 0.001; kb.scale = (sc, sc, sc)
        orbit(c, lerp(35, 70, eio(t)), lerp(8.2, 7.6, eio(t)), lerp(1.0, 0.5, eio(t)), tgt=Vector((0.25, 0, 1.7)), lens=40, fstop=4.0)
        trk('kb', f, CEN); trk('end', f, tuple(C[-1])); trk('cross', f, (0.77, 0, 1.21)); trk('mid', f, tuple(C[NU // 2]))
    UPD = upd


# ---------------------------------------------------------------- 4D
def intersection_curve():
    """curve where the handle tube passes through the bulb wall (bulb ~ surface of revolution about z)"""
    zs = KC[:int(NU * 0.30), 2]; Rs = KR[:int(NU * 0.30)]
    o = np.argsort(zs); zs, Rs = zs[o], Rs[o]
    pts = []
    for v in np.linspace(0, 2 * math.pi, 73):
        prev = None
        for s in np.linspace(0.64, 0.84, 400):
            P = kpt(s, v); val = math.hypot(P[0], P[1]) - np.interp(P[2], zs, Rs)
            if prev is not None and prev > 0 >= val: pts.append(P); break
            prev = val
    return np.array(pts)


def proj4(u, v, a, b, R=1.0, rr=0.42, d=3.2):
    x = (R + rr * np.cos(v)) * np.cos(u); y = (R + rr * np.cos(v)) * np.sin(u)
    z = rr * np.sin(v) * np.cos(u / 2); w = rr * np.sin(v) * np.sin(u / 2)
    x, w = x * math.cos(a) - w * math.sin(a), x * math.sin(a) + w * math.cos(a)
    y, z = y * math.cos(b) - z * math.sin(b), y * math.sin(b) + z * math.cos(b)
    k = d / (d - w)
    return np.stack([x * k, z * k, y * k], -1) * 1.45


def tesseract(a, b, d=3.0, sc=1.0):
    import itertools
    V4 = np.array(list(itertools.product((-1, 1), repeat=4)), float)
    x, y, z, w = V4.T
    x, w = x * math.cos(a) - w * math.sin(a), x * math.sin(a) + w * math.cos(a)
    y, z = y * math.cos(b) - z * math.sin(b), y * math.sin(b) + z * math.cos(b)
    k = d / (d - w * 0.5)
    P = np.stack([x * k, y * k, z * k], 1) * sc
    E = [(i, j) for i in range(16) for j in range(i + 1, 16) if bin(i ^ j).count('1') == 1]
    return P, E


def sh_4d():
    """S06: self-intersection ring in 3D, then jump to a 4D projection"""
    global UPD
    studio(0.5); bokeh()
    kb = kb_object(); gm = glass_mat('glass', rim_s=0.5); kb.data.materials.append(gm)
    X0 = np.array([v.co[:] for v in kb.data.vertices]).reshape(NU, NV, 3)
    uu = np.linspace(0, 2 * math.pi, NU)[:, None] * np.ones((1, NV)); vv = np.linspace(0, 2 * math.pi, NV, endpoint=False)[None, :] * np.ones((NU, 1))
    # red ring
    ip = intersection_curve()
    cu = bpy.data.curves.new('ring', 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = 0.018; cu.bevel_resolution = 3
    sp = cu.splines.new('POLY'); sp.points.add(len(ip) - 1)
    for k, q in enumerate(ip): sp.points[k].co = (*q, 1)
    sp.use_cyclic_u = True
    rm = emission_mat('ringm', (1.0, 0.08, 0.04), 0.0)
    ring = link(bpy.data.objects.new('ring', cu)); cu.materials.append(rm); ring.visible_shadow = False
    rme = [n for n in rm.node_tree.nodes if n.type == 'EMISSION'][0]
    rc = Vector(ip.mean(0))
    # tesseract
    tm = emission_mat('tess', (0.3, 0.9, 1.0), 0.0); tme = [n for n in tm.node_tree.nodes if n.type == 'EMISSION'][0]
    tme_cyl = []
    for k in range(32):
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.008, depth=1.0)
        o = bpy.context.object; o.data.materials.append(tm); o.visible_shadow = False; tme_cyl.append(o)
    TC = Vector(CEN)
    c = camera(45)
    FT = 128   # transition frame
    def upd(f):
        t = (f - 1) / (NF - 1)
        rme.inputs[1].default_value = 14.0 * ease((f - 70) / 12) * (1 - ease((f - FT + 6) / 8))
        if f < FT:
            set_verts(kb, X0) if f == 1 or MODE != 'still' else None
            u = ease((f - 30) / 70)
            tg = Vector(CEN).lerp(rc, u * 0.85)
            orbit(c, lerp(40, 62, eio(f / FT)), lerp(7.6, 3.4, u), lerp(0.6, 0.2, u), tgt=tg, lens=45, fstop=3.2)
            trk('ring', f, rc)
        else:
            k = ease((f - FT) / 22.0)
            ang = (f - FT) / 25.0
            Y = proj4(uu, vv, ang * 0.9 + 0.6, ang * 0.55 + 0.9) + np.array(CEN)
            set_verts(kb, X0 * (1 - k) + Y * k)
            tt = ease((f - FT - 10) / 25.0)
            orbit(c, lerp(62, 20, ease((f - FT) / 30.0)), lerp(3.4, 8.8, ease((f - FT) / 25.0)), lerp(0.2, 1.0, ease((f - FT) / 30)), tgt=CEN, lens=45, fstop=5.0)
        # tesseract
        ta = 0 if f < FT else (f - FT) / 25.0
        P, E = tesseract(ta * 1.1 + 0.4, ta * 0.5 + 0.3, sc=1.7)
        tme.inputs[1].default_value = 1.6 * ease((f - FT - 8) / 20)
        for o, (i, j) in zip(tme_cyl, E):
            a = Vector(P[i]) + TC; b = Vector(P[j]) + TC; d = b - a
            o.location = (a + b) / 2; o.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); o.scale = (1, 1, d.length)
            o.hide_render = f < FT + 6
        trk('kb', f, CEN)
    UPD = upd


def sh_cta():
    """S07: hero on a dark mirror floor, slow orbit"""
    global UPD
    studio(0.6, warm=1.2); bokeh(seed=9)
    bpy.data.objects['rimO'].visible_glossy = False
    bpy.data.objects['key'].visible_glossy = False
    kb = kb_object(); gm = glass_mat('glass', rim_s=0.5, flow=True); kb.data.materials.append(gm)
    wm = emission_mat('wire', (0.25, 0.95, 1.0), 0.25); wire_object(mat=wm, thick=0.004)
    bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, 0.0))
    fl = bpy.context.object
    m, nt = mat_new('floor')
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.12); p.inputs['Base Color'].default_value = (0.004, 0.004, 0.006, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o); fl.data.materials.append(m)
    flv = gm.node_tree.nodes['flow']; fa = gm.node_tree.nodes['flowamt']
    c = camera(50)
    def upd(f):
        t = (f - 1) / (NF - 1)
        fa.outputs[0].default_value = 0.6 * ease((f - 70) / 25)
        flv.outputs[0].default_value = t * 1.8
        orbit(c, lerp(-35, 35, t), lerp(7.6, 7.0, t), lerp(0.1, 0.5, t), lens=50, fstop=2.8)
        trk('kb', f, CEN); trk('top', f, (0.45, 0, 3.1))
    UPD = upd


BUILD = {'S01': sh_hook, 'S02': sh_sides, 'S03': globals().get('sh_ant'), 'S04': globals().get('sh_ocean'),
         'S05': globals().get('sh_build'), 'S06': globals().get('sh_4d'), 'S07': globals().get('sh_cta')}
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
    for fr in range(f0, f1 + 1):
        render_frame(fr)
elif MODE == 'track':
    for fr in range(1, NF + 1):
        S.frame_set(fr); UPD(fr)
    json.dump(TRACK, open(f'{OUT}/track_{SID}.json', 'w'))
print('PLDONE')
