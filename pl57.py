import bpy, sys, os, math, json, random
import numpy as np
from mathutils import Vector, Euler, Matrix, Quaternion

argv = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = argv[0], argv[1], float(argv[2]), int(argv[3])
FRAME = int(argv[4]) if len(argv) > 4 else None
A = os.environ.get('ASSETS', '/home/user/reel57/assets')
OUT = os.environ.get('OUT', f'/home/user/reel57/st')
LOW = bool(os.environ.get('LOWMEM'))
SHOTS = {'S01': (0, 80), 'S02': (80, 194), 'S03': (194, 231), 'S04': (231, 437), 'S05': (437, 680), 'S06': (680, 931),
         'S07': (931, 1023), 'S08': (1023, 1135), 'S09': (1135, 1210), 'S10': (1210, 1335), 'S11': (1335, 1466), 'S12': (1466, 1662)}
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


def backdrop(c, top=(0.36, 0.62, 0.96), bot=(0.86, 0.93, 1.0), glow=(1.0, 1.0, 1.0), strength=0.8, dist=40.0, gk=0.45):
    """camera-parented gradient card: bright clean studio sky"""
    bpy.ops.mesh.primitive_plane_add(size=2)
    pl = bpy.context.object; pl.name = 'backdrop'
    fov = 2 * math.atan(18 / c.data.lens)  # vertical-ish
    sz = dist * math.tan(fov / 2) * 2.4
    pl.scale = (sz * 0.6, sz, 1); pl.parent = c; pl.location = (0, 0, -dist); pl.rotation_euler = (0, 0, 0)
    m, nt = mat_new('backdrop')
    tc = nt.new('ShaderNodeTexCoord')
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Generated'], sep.inputs[0])
    mix = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(sep.outputs[1], mix.inputs[0])
    mix.inputs[6].default_value = (*bot, 1); mix.inputs[7].default_value = (*top, 1)
    # radial glow
    vm = nt.new('ShaderNodeVectorMath', operation='SUBTRACT', i_1=(0.5, 0.55, 0)); nt.l.new(tc.outputs['Generated'], vm.inputs[0])
    vm2 = nt.new('ShaderNodeVectorMath', operation='MULTIPLY', i_1=(1.0, 0.6, 0)); nt.ln(vm, vm2)
    ln = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.ln(vm2, ln)
    rg = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.45, i_3=1.0, i_4=0.0); nt.l.new(ln.outputs['Value'], rg.inputs[0])
    rk = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=gk); nt.ln(rg, rk)
    mx2 = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(rk, mx2); nt.l.new(mix.outputs[2], mx2.inputs[6]); mx2.inputs[7].default_value = (*glow, 1)
    em = nt.new('ShaderNodeEmission', i_Strength=strength, name='bd_em'); nt.l.new(mx2.outputs[2], em.inputs[0])
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(em, o)
    pl.data.materials.append(m)
    pl.visible_diffuse = False; pl.visible_glossy = False; pl.visible_shadow = False; pl.visible_transmission = False
    pl.visible_volume_scatter = False
    return pl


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

# ======================================================================= globe shots
NINO_BOX = (5, -5, -170, -120)


def box_pts(n0, n1, l0, l1, r=1.004, k=24):
    pts = []
    for i in range(k + 1): pts.append(tuple(dirll(n0, lerp(l0, l1, i / k), r)))
    for i in range(1, 5): pts.append(tuple(dirll(lerp(n0, n1, i / 4), l1, r)))
    for i in range(k + 1): pts.append(tuple(dirll(n1, lerp(l1, l0, i / k), r)))
    for i in range(1, 4): pts.append(tuple(dirll(lerp(n1, n0, i / 4), l0, r)))
    return pts


def sh_s01():
    global UPD
    R = build_globe((30, 60), 0.32)
    c = camera(35, (0.01, 100))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        lat = lerp(24, 44, t) + 26 * math.sin(math.pi * t)
        lon = lerp(80, 262, t)
        dist = lerp(3.05, 3.2, t)
        orbit(c, lat, lon, dist, tgt_off=(0, 0, 0))
        sun_to(R, (lat + 12, lon - 30))
        setv('snowthr', lerp(0.18, 0.92, ease((f - 8) / 62)))
        trk('india', f, dirll(23, 80)); trk('usa', f, dirll(40, -98)); trk('canada', f, dirll(57, -105))
    UPD = upd


def sh_s03():
    global UPD
    R = build_globe((20, 100), 0.3)
    c = camera(35, (0.01, 100))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        lat = lerp(28, 4, t); lon = lerp(82, 215, t); dist = lerp(3.1, 3.6, math.sin(math.pi * t) * 0.6 + t * 0.4)
        orbit(c, lat, lon, dist)
        sun_to(R, (lat + 15, lon - 25)); setv('snowthr', 0.92)
    UPD = upd


def sh_s04():
    global UPD
    R = build_globe((15, -170), 0.25)
    c = camera(35, (0.01, 100))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        orbit(c, lerp(8, 0, t), lerp(-150, -128, t), lerp(3.2, 1.95, t), tgt_off=(0, 0, 0))
        sun_to(R, (18, lerp(-170, -160, t)))
        setv('snowthr', 0.92)
        setv('cnino', 1.6 * eio((f - 20) / 50)); setv('nino', 1.0 * eio((f - 20) / 50) + 0.08 * math.sin(f * 0.15) * clamp((f - 110) / 20))
        trk('nino', f, dirll(-1, -125)); trk('peru', f, dirll(-8, -79)); trk('asia', f, dirll(5, 125))
    UPD = upd


def sh_s07():
    global UPD
    R = build_globe((10, -160), 0.22)
    c = camera(35, (0.01, 100))
    bm = glow_mat('boxm', (1.0, 0.86, 0.55), 3.0, 'boxA')
    curve_obj('box', box_pts(*NINO_BOX), 0.0018, bm, cyclic=True)
    io = india_outline(1.005, 0.0016, (1.0, 1.0, 1.0), 2.5, 'indshift', 'indsA', shift=(0, -225))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        orbit(c, lerp(14, 12, t), lerp(-150, -145, t), lerp(3.0, 2.8, t))
        sun_to(R, (15, -165)); setv('snowthr', 0.92); setv('nino', 1.0); setv('cnino', 1.6)
        setv('boxA', ease((f - 2) / 14))
        setv('indsA', ease((f - 30) / 14))
        trk('box_tl', f, dirll(5, -170)); trk('box_br', f, dirll(-5, -120)); trk('box_c', f, dirll(5, -145))
        trk('ind', f, dirll(22, -145))
    UPD = upd


def sh_s09():
    global UPD
    R = build_globe((20, -150), 0.25)
    c = camera(35, (0.01, 100))
    rc = bpy.data.materials['earth'].node_tree.nodes['ripc']
    v = dirll(0, -128); rc.inputs[0].default_value, rc.inputs[1].default_value, rc.inputs[2].default_value = v.x, v.y, v.z
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        orbit(c, lerp(4, 18, t), lerp(-150, -125, t), lerp(2.5, 3.4, t))
        sun_to(R, (25, lerp(-150, -125, t))); setv('snowthr', 0.92); setv('nino', 1.0); setv('cnino', 1.6); setv('gwk', ease((f - 4) / 45))
        trk('nino', f, dirll(-1, -125))
    UPD = upd


COLD = [  # lat/lon control points: siberia/central asia -> over himalaya -> north india plains
    [(58, 62), (50, 66), (40, 68), (33, 71), (28, 73)],
    [(60, 70), (52, 72), (43, 74), (35, 75), (30, 76)],
    [(61, 78), (53, 78), (44, 78), (36, 77.5), (30.5, 78)],
    [(60, 86), (52, 84), (44, 82), (36, 80), (29, 80)],
    [(58, 94), (51, 90), (43, 86), (35, 83), (28, 82.5)],
    [(56, 100), (49, 96), (41, 91), (33, 87), (27, 85)],
    [(55, 58), (47, 62), (38, 66), (31, 69), (26, 71)],
    [(62, 66), (54, 69), (46, 72), (38, 73), (32, 74)],
    [(62, 90), (54, 88), (46, 85), (38, 83), (31.5, 82)],
]


COLDPTS = []


def cold_lines():
    objs = []
    for i, cp in enumerate(COLD):
        # catmull-rom densify
        P = [dirll(a, b, 1.0) for a, b in cp]
        pts = []
        for k in range(len(P) - 1):
            p0 = P[max(k - 1, 0)]; p1 = P[k]; p2 = P[k + 1]; p3 = P[min(k + 2, len(P) - 1)]
            for s in range(12):
                u = s / 12
                q = 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)
                pts.append(q)
        pts.append(P[-1])
        n = len(pts)
        out = []
        for k, q in enumerate(pts):
            h = 1.005 + 0.005 * math.sin(math.pi * k / (n - 1))
            out.append(tuple(q.normalized() * h))
        COLDPTS.append(out[::3] + [out[-1]])
        m = flow_mat(f'cold{i}', (0.12, 0.5, 1.0), 2.6, f'cph{i}', f'cal{i}')
        ob_ = curve_obj(f'cold{i}', out, 0.0058, m); ob_.hide_render = True; objs.append(ob_)
    return objs


CITIES = {'DELHI': (28.61, 77.21), 'CHANDIGARH': (30.73, 76.78), 'JAIPUR': (26.91, 75.79), 'LUCKNOW': (26.85, 80.95),
          'PATNA': (25.59, 85.14), 'KOLKATA': (22.57, 88.36), 'BHOPAL': (23.26, 77.41), 'AHMEDABAD': (23.02, 72.57),
          'MUMBAI': (19.08, 72.88), 'HYDERABAD': (17.39, 78.49), 'BENGALURU': (12.97, 77.59), 'CHENNAI': (13.08, 80.27),
          'SRINAGAR': (34.08, 74.80), 'GUWAHATI': (26.14, 91.74), 'NAGPUR': (21.15, 79.09)}


def sh_india(kind):
    global UPD
    R = build_globe((40, 70), 0.18, india=True)
    c = camera(35, (0.005, 100))
    io = india_outline(1.0032, 0.0007, (1.0, 0.95, 0.85), 1.6)
    setv('indoutA', 0.55)
    lines = cold_lines() if kind in ('S10', 'S11') else []
    bpy.data.materials['atmo'].node_tree.nodes['atk'].inputs[1].default_value = 0.8
    cits = []
    if kind == 'S12':
        cm = glow_mat('citym', (1.0, 0.85, 0.6), 10.0, 'cityA')
        for nm, (la, lo) in CITIES.items():
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0042, location=dirll(la, lo, 1.003), segments=16, ring_count=8)
            o = bpy.context.object; o.name = 'c_' + nm; o.data.materials.append(cm); cits.append(o)
    def upd(f):
        T = (f - 1) / (NF - 1); t = eio(T)
        if kind == 'S10':
            orbit(c, lerp(21, 23, t), lerp(77, 79, t), lerp(1.85, 1.68, t), tgt_ll=(lerp(37, 34, t), 79), tgt_r=0.97)
            sun_to(R, (45, 60)); setv('snowthr', 0.92); setv('isnow', 0.6)
            for i in range(len(COLD)):
                setv(f'cph{i}', f * 0.022 + i * 0.13); setv(f'cal{i}', 0.0)
            setv('indcold', 0.22 * ease((f - 50) / 40))
        elif kind == 'S11':
            orbit(c, lerp(23, 21, t), lerp(79, 80, t), lerp(1.68, 1.62, t), tgt_ll=(lerp(34, 30, t), lerp(79, 80, t)), tgt_r=0.97)
            sun_to(R, (45, 60)); setv('snowthr', 0.92); setv('isnow', lerp(0.6, 0.72, t))
            fade = 1 - 0.85 * ease((f - 25) / 55)
            for i in range(len(COLD)):
                setv(f'cph{i}', (f + 125) * 0.022 * lerp(1, 0.35, ease((f - 25) / 55)) + i * 0.13)
                setv(f'cal{i}', 0.0)
            setv('indcold', 0.22 * (1 - ease((f - 25) / 40)))
            setv('indwarm', 0.55 * ease((f - 60) / 50))
        else:  # S12 india warm cities then pull back to globe (loop)
            pb = eio((f - 140) / (NF - 140))
            la = lerp(lerp(25, 23, t), 26, pb); lo = 80; dist = lerp(lerp(1.62, 1.5, min(1, T * 1.4)), 3.9, pb)
            orbit(c, la, lo, dist, tgt_ll=(22.5, 80) if pb < 1 else None, tgt_r=lerp(0.6, 0.0, pb))
            sun_to(R, (lerp(40, 54, pb), lerp(70, 50, pb))); setv('snowthr', lerp(0.92, 0.18, ease((f - 150) / 40))); setv('isnow', 0.72)
            setv('indwarm', 0.55 + 0.1 * math.sin(f * 0.2)); setv('cityA', ease((f - 4) / 18) * (0.85 + 0.15 * math.sin(f * 0.35)))
            setv('indoutA', 0.55 * (1 - pb)); setv('indA', 1 - ease((f - 140) / 30)); setv('cityA', ease((f - 4) / 18) * (0.85 + 0.15 * math.sin(f * 0.35)) * (1 - ease((f - 140) / 25)))
            for nm, (la_, lo_) in CITIES.items(): trk(nm, f, dirll(la_, lo_, 1.003))
        for i, pl in enumerate(COLDPTS):
            for k, q in enumerate(pl): trk(f'cl{i}_{k}', f, q)
        trk('delhi', f, dirll(28.61, 77.21)); trk('hima', f, dirll(32.5, 78)); trk('siberia', f, dirll(56, 80))
        trk('india_c', f, dirll(22, 79))
    UPD = upd

# ======================================================================= S02 himalaya snow -> dry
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


HM = {}
EZ = 1.25


def hima_terrain():
    meta = open(f'{A}/terrain/hima_meta.txt').read().split(); mpp = float(meta[0])
    full = np.load(f'{A}/terrain/hima_dem.npy')
    g = np.load(f'{A}/terrain/hima_g{512 if LOW else 1024}.npy')
    sp = mpp * full.shape[1] / g.shape[1] / 1000.0
    ny, nx = g.shape; sx, sy = (nx - 1) * sp, (ny - 1) * sp
    ob = grid_mesh('hima', g / 1000.0 * EZ, sx, sy)
    HM.update(g=g, sp=sp, sx=sx, sy=sy)
    return ob


def hima_h(x, y):
    g = HM['g']; ny, nx = g.shape
    i = (x + HM['sx'] / 2) / HM['sp']; j = (HM['sy'] / 2 - y) / HM['sp']
    i = min(max(i, 0), nx - 1.001); j = min(max(j, 0), ny - 1.001); i0, j0 = int(i), int(j); fi, fj = i - i0, j - j0
    h = g[j0, i0] * (1 - fi) * (1 - fj) + g[j0, i0 + 1] * fi * (1 - fj) + g[j0 + 1, i0] * (1 - fi) * fj + g[j0 + 1, i0 + 1] * fi * fj
    return h / 1000 * EZ


def hima_mat():
    m, nt = mat_new('hima')
    uv = nt.new('ShaderNodeUVMap')
    it = tex(nt, f'{A}/terrain/hima_img.jpg', uv); it.extension = 'EXTEND'
    hs = nt.new('ShaderNodeHueSaturation', i_Saturation=1.15, i_Value=1.18); nt.l.new(it.outputs[0], hs.inputs['Color'])
    gm = nt.new('ShaderNodeGamma', i_Gamma=0.9); nt.ln(hs, gm)
    col = gm.outputs[0]
    hi = tex(nt, f'{A}/terrain/hima_h16.png', uv, nc=True); hi.extension = 'EXTEND'
    bp = nt.new('ShaderNodeBump', i_Strength=0.35, i_Distance=0.02); nt.ln(hi, bp, 0, 'Height')
    nn = nt.new('ShaderNodeTexNoise', i_Scale=90.0, i_Detail=8.0); nt.ln(uv, nn)
    bp2 = nt.new('ShaderNodeBump', i_Strength=0.15, i_Distance=0.01); nt.ln(nn, bp2, 0, 'Height'); nt.ln(bp2, bp, 0, 'Normal')
    # snow: altitude threshold (km, exaggerated) + noise + slope
    geo = nt.new('ShaderNodeNewGeometry'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Position'], sep.inputs[0])
    sn = nt.new('ShaderNodeTexNoise', i_Scale=14.0, i_Detail=10.0, i_Roughness=0.65); nt.ln(uv, sn)
    snm = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.9, i_2=-0.45); nt.ln(sn, snm)
    zz = nt.new('ShaderNodeMath', operation='ADD'); nt.l.new(sep.outputs[2], zz.inputs[0]); nt.ln(snm, zz, 0, 1)
    sl = nt.new('ShaderNodeValue', name='snowline'); sl.outputs[0].default_value = 3.3 * EZ
    d = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.ln(zz, d); nt.ln(sl, d, 0, 1)
    sm = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.35, interpolation_type='SMOOTHSTEP'); nt.ln(d, sm)
    snz = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Normal'], snz.inputs[0])
    flat = nt.new('ShaderNodeMapRange', i_1=0.45, i_2=0.75); nt.l.new(snz.outputs[2], flat.inputs[0])
    sk = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(sm, sk); nt.ln(flat, sk, 0, 1)
    sa = nt.new('ShaderNodeValue', name='snowamt'); sa.outputs[0].default_value = 1.0
    sk2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(sk, sk2); nt.ln(sa, sk2, 0, 1)
    smx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(sk2, smx); nt.l.new(col, smx.inputs[6]); smx.inputs[7].default_value = (0.93, 0.96, 1.0, 1)
    # dry tint (brown, sunburnt) when dry
    dv = nt.new('ShaderNodeValue', name='dry'); dv.outputs[0].default_value = 0.0
    dmx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); nt.ln(dv, dmx); nt.l.new(smx.outputs[2], dmx.inputs[6])
    dmx.inputs[7].default_value = (1.05, 0.82, 0.58, 1)
    p = nt.new('ShaderNodeBsdfPrincipled'); nt.l.new(dmx.outputs[2], p.inputs['Base Color'])
    rr = nt.new('ShaderNodeMapRange', i_3=0.9, i_4=0.45); nt.ln(sk2, rr); nt.ln(rr, p, 0, 'Roughness')
    nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def sh_s02():
    global UPD
    ob = hima_terrain(); ob.data.materials.append(hima_mat())
    # aerial haze
    add_haze(bpy.data.materials['hima'], (0.45, 0.56, 0.78), 0.012, 0.9)
    S.view_settings.exposure = -1.6
    sun(24, 125, 5.0, (1.0, 0.94, 0.86), 1.2)
    w = bpy.data.worlds.new('W'); S.world = w; w.use_nodes = True
    nt = NT(w); bg = nt.n['Background']
    tcw = nt.new('ShaderNodeTexCoord'); sepw = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tcw.outputs['Generated'], sepw.inputs[0])
    gmr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.3); nt.l.new(sepw.outputs[2], gmr.inputs[0])
    gmx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(gmr, gmx); gmx.inputs[6].default_value = (0.3, 0.38, 0.55, 1); gmx.inputs[7].default_value = (0.01, 0.018, 0.05, 1)
    nt.ln(gmx, bg, 2, 0); bg.inputs[1].default_value = 1.6
    c = camera(26, (0.05, 400))
    # pick the highest region as the focal ridge
    g = HM['g']; j, i = np.unravel_index(np.argmax(g), g.shape)
    px = -HM['sx'] / 2 + i * HM['sp']; py = HM['sy'] / 2 - j * HM['sp']
    pz = hima_h(px, py)
    HM['peak'] = (px, py, pz)
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        a = math.radians(lerp(205, 228, t))
        R_ = lerp(26, 21, t)
        loc = Vector((px + R_ * math.cos(a), py + R_ * math.sin(a), 0))
        loc.z = max(hima_h(loc.x, loc.y) + 2.0, pz + lerp(10.0, 7.0, t))
        tgt = Vector((px + 2.0, py + 1.0, pz * 0.78))
        look(c, loc, tgt)
        u = ease((f - 30) / 60)
        setv('snowline', lerp(3.75, 5.7, u) * EZ)
        setv('dry', 0.85 * u)
        trk('peak', f, (px, py, pz))
    UPD = upd

# ======================================================================= S05/S06 pacific cross-section
XW = 4.5; YD = 1.6; ZD = 4.0


def box(name, x0, x1, y0, y1, z0, z1, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    ob = bpy.context.object; ob.name = name; ob.scale = (x1 - x0, y1 - y0, z1 - z0)
    bpy.ops.object.transform_apply(scale=True)
    ob.data.materials.append(mat)
    return ob


def ocean_mat():
    m, nt = mat_new('ocean')
    tc = nt.new('ShaderNodeTexCoord'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sep.inputs[0])
    thw = nt.new('ShaderNodeValue', name='thW'); thw.outputs[0].default_value = -1.9
    the = nt.new('ShaderNodeValue', name='thE'); the.outputs[0].default_value = -0.35
    u = nt.new('ShaderNodeMapRange', i_1=-XW, i_2=XW); nt.l.new(sep.outputs[0], u.inputs[0])
    mx = nt.new('ShaderNodeMix', data_type='FLOAT'); nt.ln(u, mx); nt.ln(thw, mx, 0, 2); nt.ln(the, mx, 0, 3)
    # wobble
    nz = nt.new('ShaderNodeTexNoise', i_Scale=1.6, i_Detail=3.0); nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    nzm = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.16, i_2=-0.08); nt.ln(nz, nzm)
    th = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(mx, th); nt.ln(nzm, th, 0, 1)
    d = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.l.new(sep.outputs[2], d.inputs[0]); nt.ln(th, d, 0, 1)
    wk = nt.new('ShaderNodeMapRange', i_1=-0.12, i_2=0.12, interpolation_type='SMOOTHSTEP'); nt.ln(d, wk)
    # deep gradient
    dg = nt.new('ShaderNodeMapRange', i_1=-ZD, i_2=0.0); nt.l.new(sep.outputs[2], dg.inputs[0])
    deep = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(dg, deep)
    deep.inputs[6].default_value = (0.008, 0.05, 0.22, 1); deep.inputs[7].default_value = (0.03, 0.25, 0.72, 1)
    gw = nt.new('ShaderNodeValue', name='gwx'); gw.outputs[0].default_value = 0.0
    warm = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(gw, warm)
    warm.inputs[6].default_value = (0.72, 0.3, 0.09, 1); warm.inputs[7].default_value = (0.7, 0.13, 0.04, 1)
    # bubbles/sparkle in warm layer
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=26.0); nt.l.new(tc.outputs['Object'], vo.inputs['Vector'])
    sp = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.05, i_3=0.5, i_4=0.0); nt.l.new(vo.outputs['Distance'], sp.inputs[0])
    col = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(wk, col); nt.ln(deep, col, 2, 6); nt.ln(warm, col, 2, 7)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.3); nt.ln(col, p, 2, 'Base Color')
    p.inputs['Coat Weight'].default_value = 0.3
    nt.ln(col, p, 2, 'Emission Color')
    es = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.03, i_2=0.02); nt.ln(wk, es)
    spw = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(sp, spw); nt.ln(wk, spw, 0, 1)
    es2 = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(es, es2); nt.ln(spw, es2, 0, 1)
    nt.ln(es2, p, 0, 'Emission Strength')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def surf_mat():
    m, nt = mat_new('surf')
    tc = nt.new('ShaderNodeTexCoord'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sep.inputs[0])
    wv = nt.new('ShaderNodeValue', name='warmE'); wv.outputs[0].default_value = -2.5
    d = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.ln(wv, d); nt.l.new(sep.outputs[0], d.inputs[1])
    wk = nt.new('ShaderNodeMapRange', i_1=-1.2, i_2=1.2, interpolation_type='SMOOTHSTEP'); nt.ln(d, wk)
    gw = nt.new('ShaderNodeValue', name='gws'); gw.outputs[0].default_value = 0.0
    wk2 = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.ln(wk, wk2); nt.ln(gw, wk2, 0, 1)
    col = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(wk2, col)
    col.inputs[6].default_value = (0.03, 0.22, 0.6, 1); col.inputs[7].default_value = (0.66, 0.27, 0.08, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.35); nt.ln(col, p, 2, 'Base Color')
    p.inputs['Coat Weight'].default_value = 0.2
    nt.ln(col, p, 2, 'Emission Color'); em = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.03, i_2=0.01); nt.ln(wk2, em); nt.ln(em, p, 0, 'Emission Strength')
    nz = nt.new('ShaderNodeTexNoise', i_Scale=7.0, i_Detail=6.0, name='wn'); nz.noise_dimensions = '4D'
    nt.l.new(tc.outputs['Object'], nz.inputs['Vector'])
    bp = nt.new('ShaderNodeBump', i_Strength=0.9, i_Distance=0.12); nt.ln(nz, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def soil_mat(top=(0.32, 0.62, 0.22)):
    m, nt = mat_new('soil')
    tc = nt.new('ShaderNodeTexCoord'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Object'], sep.inputs[0])
    w = nt.new('ShaderNodeTexWave', i_Scale=0.8, i_Distortion=0.6, i_Detail=1.0); w.wave_type = 'BANDS'; w.bands_direction = 'Z'
    nt.l.new(tc.outputs['Object'], w.inputs['Vector'])
    r = nt.new('ShaderNodeValToRGB'); nt.ln(w, r)
    r.color_ramp.elements[0].color = (0.16, 0.08, 0.035, 1); r.color_ramp.elements[1].color = (0.36, 0.2, 0.1, 1); r.color_ramp.interpolation = 'CONSTANT'; r.color_ramp.elements.new(0.5).color = (0.26, 0.14, 0.07, 1)
    tg = nt.new('ShaderNodeMapRange', i_1=0.12, i_2=0.2); nt.l.new(sep.outputs[2], tg.inputs[0])
    mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(tg, mx); nt.ln(r, mx, 0, 6); mx.inputs[7].default_value = (*top, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.85); nt.ln(mx, p, 2, 'Base Color')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def tree(x, y, z, s, mats):
    bpy.ops.mesh.primitive_cylinder_add(radius=0.03 * s, depth=0.25 * s, location=(x, y, z + 0.12 * s), vertices=8)
    bpy.context.object.data.materials.append(mats[0])
    for k, (rr, hh) in enumerate([(0.17, 0.32), (0.13, 0.28), (0.09, 0.24)]):
        bpy.ops.mesh.primitive_cone_add(radius1=rr * s, depth=hh * s, location=(x, y, z + (0.3 + 0.14 * k) * s), vertices=10)
        bpy.context.object.data.materials.append(mats[1])


def mountain(x, y, z, r, h, mats, seed=0):
    bpy.ops.mesh.primitive_cone_add(radius1=r, depth=h, location=(x, y, z + h / 2), vertices=7)
    ob = bpy.context.object; ob.rotation_euler = (0, 0, seed)
    ob.data.materials.append(mats)
    return ob


def snowcap_mat():
    m, nt = mat_new('mtn')
    geo = nt.new('ShaderNodeNewGeometry'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Position'], sep.inputs[0])
    sc = nt.new('ShaderNodeMapRange', i_1=1.55, i_2=1.65); nt.l.new(sep.outputs[2], sc.inputs[0])
    mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(sc, mx); mx.inputs[6].default_value = (0.5, 0.45, 0.42, 1); mx.inputs[7].default_value = (0.97, 0.98, 1.0, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.7); nt.ln(mx, p, 2, 'Base Color')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def cloud_blob(name, cx, cz, n=9, seed=1):
    mb = bpy.data.metaballs.new(name); mb.resolution = 0.06; mb.render_resolution = 0.04
    ob = link(bpy.data.objects.new(name, mb))
    rs = random.Random(seed)
    for k in range(n):
        e = mb.elements.new(); e.co = (rs.uniform(-0.9, 0.9), rs.uniform(-0.4, 0.4), rs.uniform(-0.05, 0.35)); e.radius = rs.uniform(0.35, 0.55)
    m = principled_mat('cloudw', (1, 1, 1), 1.0)
    m.node_tree.nodes['Principled BSDF'].inputs['Emission Color'].default_value = (1, 1, 1, 1)
    m.node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value = 0.25
    ob.data.materials.append(m)
    ob.location = (cx, 0, cz)
    return ob


def sh_xsec(kind):
    global UPD
    soft_world((0.35, 0.45, 0.7), 0.55)
    c = camera(22, (0.05, 200))
    sun(42, 215, 4.5, (1.0, 0.95, 0.88), 4.0)
    om = ocean_mat()
    box('ocean', -XW, XW, -YD, YD, -ZD, 0.0, om)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0.004)); sf = bpy.context.object; sf.name = 'surf'
    sf.scale = (2 * XW, 2 * YD, 1); bpy.ops.object.transform_apply(scale=True); sf.data.materials.append(surf_mat())
    sm = soil_mat()
    box('asia', -XW - 2.0, -XW, -YD, YD, -ZD, 0.22, sm)
    box('sam', XW, XW + 2.2, -YD, YD, -ZD, 0.3, sm)
    trunk = principled_mat('trunk', (0.3, 0.18, 0.1), 0.8); leaf = principled_mat('leaf', (0.05, 0.28, 0.1), 0.7)
    rs = random.Random(4)
    for k in range(14):
        tree(rs.uniform(-XW - 1.8, -XW - 0.25), rs.uniform(-YD + 0.25, YD - 0.2), 0.22, rs.uniform(1.6, 2.6), (trunk, leaf))
    mm = snowcap_mat()
    for k, (x, y, r, h) in enumerate([(XW + 1.2, 0.2, 0.75, 1.75), (XW + 1.6, -0.7, 0.55, 1.45), (XW + 0.8, 0.8, 0.5, 1.2), (XW + 1.7, 0.9, 0.6, 1.6)]):
        mountain(x, y, 0.3, r, h, mm, k * 0.7)
    floor = principled_mat('floor', (0.05, 0.07, 0.12), 0.6)
    bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, -ZD - 0.01)); fl = bpy.context.object; fl.data.materials.append(floor); fl.is_shadow_catcher = True
    # wind streaks
    wm = flow_mat('wind', (0.85, 0.95, 1.0), 7.0, 'wph', 'wal')
    rs = random.Random(9); winds = []
    for k in range(26):
        L = rs.uniform(1.4, 2.6); y = rs.uniform(-YD, YD); z = rs.uniform(0.35, 1.5)
        pts = [(L * (i / 10) - L / 2, 0, 0.04 * math.sin(i * 0.6 + k)) for i in range(11)]
        ob = curve_obj(f'w{k}', pts[::-1], 0.012, wm); ob.location = (rs.uniform(-XW, XW), y, z)
        winds.append([ob, rs.uniform(0.75, 1.25), L])
    # upwelling particles
    pm = glow_mat('upw', (0.9, 0.97, 1.0), 3.0, 'upA')
    ups = []
    for k in range(70):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.05, segments=8, ring_count=6, location=(0, 0, 0))
        o = bpy.context.object; o.data.materials.append(pm); ups.append([o, rs.uniform(1.8, XW - 0.2), rs.uniform(-YD + 0.05, -YD + 0.08) if k % 2 else rs.uniform(-YD, YD), rs.random()])
    cl = cloud_blob('cloud', -3.4, 2.3, 10, 3)
    cl2 = cloud_blob('cloud2', -1.8, 2.6, 8, 5); cl2.scale = (0.8, 0.8, 0.8)
    cm = bpy.data.materials['cloudw']
    def upd(f):
        T = (f - 1) / (NF - 1); t = eio(T)
        if kind == 'S05':
            loc = Vector((lerp(-5.6, -1.2, t), lerp(-6.4, -6.0, t), lerp(2.6, 2.2, t)))
            look(c, loc, Vector((lerp(-4.2, 1.2, t), 0, -0.9)))
            speed = 1.0; wal = ease(f / 12); up_a = ease((f - 150) / 25); thW, thE = -1.9, -0.3; warmE = -1.0
            cx = -3.4; gw = 0.0
        else:
            loc = Vector((lerp(-1.2, -0.6, t), lerp(-6.0, -8.6, t), lerp(2.2, 3.0, t)))
            look(c, loc, Vector((lerp(1.2, 0.6, t), 0, lerp(-0.9, -1.2, t))))
            k = ease((f - 5) / 70)
            speed = lerp(1.0, 0.15, k); wal = lerp(1.0, 0.25, k)
            up_a = 1 - ease((f - 5) / 40)
            s2 = eio((f - 25) / 110)
            thW = lerp(-1.9, -1.1, s2); thE = lerp(-0.3, -1.1, s2); warmE = lerp(-1.0, 4.0, s2)
            cx = lerp(-3.4, 0.8, s2)
            gw = eio((f - 150) / 50)
        setv('thW', thW); setv('thE', thE); setv('warmE', warmE); setv('gwx', gw); setv('gws', gw * 0.85)
        setv('wal', wal); setv('upA', up_a)
        for i, (ob, sp, L) in enumerate(winds):
            ob.location.x = XW - ((f * 0.075 * sp * speed + i * 0.83) % (2 * XW + 2)) + 1
            ob.data.materials[0].node_tree.nodes['wph'].outputs[0].default_value = f * 0.04
        for ob, x, y, ph in ups:
            u = (ph + f * 0.006) % 1.0
            ob.location = (x + 0.15 * math.sin(u * 6 + ph * 9), y, lerp(-ZD + 0.15, -0.15, u))
            ob.scale = (1, 1, 1)
        cl.location.x = cx; cl2.location.x = cx + 1.6
        bpy.data.materials['surf'].node_tree.nodes['wn'].inputs['W'].default_value = f * 0.02
        trk('asia', f, (-XW - 1.1, 0, 0.9)); trk('sam', f, (XW + 1.3, 0.2, 2.2)); trk('warm', f, (-3.0 if kind == 'S05' else 0.5, -YD, -0.8))
        trk('cold', f, (3.0, -YD, -2.6)); trk('wind', f, (0.5, 0, 1.2)); trk('cloud', f, (cx, 0, 2.9))
        trk('thw', f, (-XW + 0.4, -YD, thW)); trk('the', f, (XW - 0.4, -YD, thE))
    UPD = upd

# ======================================================================= S08 heater room (Sketchfab: dylanheyes room + MY_ARTS heater)
def import_gltf(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o not in before]


def thermometer(x, y, z, h=1.3):
    glass = bpy.data.materials.new('glass'); glass.use_nodes = True
    p = glass.node_tree.nodes['Principled BSDF']; p.inputs['Transmission Weight'].default_value = 1.0; p.inputs['Roughness'].default_value = 0.03
    p.inputs['IOR'].default_value = 1.45
    merc = principled_mat('merc', (1.0, 0.08, 0.04), 0.25, emit=(1.0, 0.1, 0.03), es=1.2)
    base = principled_mat('tbase', (0.95, 0.95, 0.97), 0.3)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.11, depth=h, location=(x, y, z + 0.25 + h / 2), vertices=32)
    g = bpy.context.object; g.data.materials.append(glass)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, location=(x, y, z + 0.22), segments=32, ring_count=16)
    bpy.context.object.data.materials.append(glass)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.16, location=(x, y, z + 0.22), segments=24, ring_count=12)
    bpy.context.object.data.materials.append(merc)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.06, depth=1.0, location=(x, y, z + 0.25), vertices=16)
    col = bpy.context.object; col.data.materials.append(merc)
    me = col.data
    for v in me.vertices: v.co.z += 0.5  # pivot at bottom
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y + 0.13, z + 0.25 + h / 2)); bk = bpy.context.object
    bk.scale = (0.34, 0.03, h + 0.4); bk.data.materials.append(base)
    # ticks
    tm = principled_mat('tick', (0.15, 0.2, 0.3), 0.5)
    for k in range(9):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x + 0.13, y + 0.11, z + 0.35 + k * (h - 0.2) / 8)); tk = bpy.context.object
        tk.scale = (0.06 if k % 2 else 0.1, 0.01, 0.012); tk.data.materials.append(tm)
    return col


def wood_mat():
    m, nt = mat_new('wood')
    tc = nt.new('ShaderNodeTexCoord')
    mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (5.0, 16.7, 1.0); nt.l.new(tc.outputs['Object'], mp.inputs[0])
    w = nt.new('ShaderNodeTexWave', i_Scale=0.6, i_Distortion=6.0, i_Detail=4.0); w.bands_direction = 'X'; nt.ln(mp, w)
    br = nt.new('ShaderNodeTexBrick', i_Scale=1.0, i_Mortar__Size=0.01); br.inputs['Color1'].default_value = (1, 1, 1, 1); br.inputs['Color2'].default_value = (0.75, 0.75, 0.75, 1)
    br.inputs['Mortar'].default_value = (0.2, 0.2, 0.2, 1); nt.l.new(tc.outputs['Object'], br.inputs['Vector'])
    r = nt.new('ShaderNodeValToRGB'); nt.ln(w, r)
    r.color_ramp.elements[0].color = (0.16, 0.075, 0.03, 1); r.color_ramp.elements[1].color = (0.36, 0.19, 0.08, 1)
    mx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.ln(r, mx, 0, 6); nt.ln(br, mx, 0, 7)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.35); nt.ln(mx, p, 2, 'Base Color')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def wall_mat():
    m, nt = mat_new('wall')
    tc = nt.new('ShaderNodeTexCoord'); nz = nt.new('ShaderNodeTexNoise', i_Scale=30.0, i_Detail=8.0); nt.l.new(tc.outputs['Object'], nz.inputs[0])
    mr = nt.new('ShaderNodeMapRange', i_3=0.85, i_4=1.0); nt.ln(nz, mr)
    mx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.ln(mr, mx, 0, 6); mx.inputs[7].default_value = (0.06, 0.1, 0.22, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.8); nt.ln(mx, p, 2, 'Base Color')
    bp = nt.new('ShaderNodeBump', i_Strength=0.08); nt.ln(nz, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def night_mat():
    m, nt = mat_new('nightsky')
    tc = nt.new('ShaderNodeTexCoord'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Generated'], sep.inputs[0])
    g = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(sep.outputs[2], g.inputs[0]); g.inputs[6].default_value = (0.05, 0.12, 0.32, 1); g.inputs[7].default_value = (0.008, 0.02, 0.07, 1)
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=60.0); nt.l.new(tc.outputs['Generated'], vo.inputs[0])
    st = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.06, i_3=6.0, i_4=0.0); nt.l.new(vo.outputs['Distance'], st.inputs[0])
    rn = nt.new('ShaderNodeMath', operation='GREATER_THAN', i_1=0.8); nt.l.new(vo.outputs['Color'], rn.inputs[0])
    sm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(st, sm); nt.ln(rn, sm, 0, 1)
    ad = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='ADD'); nt.ln(sm, ad); nt.ln(g, ad, 2, 6); ad.inputs[7].default_value = (1, 1, 1, 1)
    e = nt.new('ShaderNodeEmission', i_Strength=0.9); nt.ln(ad, e, 2, 0)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(e, o)
    return m


def rug_mat():
    m, nt = mat_new('rug')
    tc = nt.new('ShaderNodeTexCoord'); nz = nt.new('ShaderNodeTexNoise', i_Scale=180.0, i_Detail=4.0); nt.l.new(tc.outputs['Object'], nz.inputs[0])
    gr = nt.new('ShaderNodeTexGradient'); gr.gradient_type = 'SPHERICAL'
    mpp = nt.new('ShaderNodeMapping'); mpp.inputs['Scale'].default_value = (0.6, 0.6, 0.6); nt.l.new(tc.outputs['Object'], mpp.inputs[0]); nt.ln(mpp, gr)
    rings = nt.new('ShaderNodeMath', operation='PINGPONG', i_1=0.08); nt.ln(gr, rings)
    rk = nt.new('ShaderNodeMapRange', i_1=0.06, i_2=0.075); nt.ln(rings, rk)
    mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(rk, mx); mx.inputs[6].default_value = (0.45, 0.02, 0.02, 1); mx.inputs[7].default_value = (0.62, 0.05, 0.03, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=1.0); nt.ln(mx, p, 2, 'Base Color')
    p.inputs['Sheen Weight'].default_value = 0.8
    bp = nt.new('ShaderNodeBump', i_Strength=0.5); nt.ln(nz, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def cyl(r, d, loc, mat, rot=(0, 0, 0), v=48):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=d, location=loc, rotation=rot, vertices=v)
    o = bpy.context.object; o.data.materials.append(mat); bpy.ops.object.shade_smooth(); return o


def tor(R, r, loc, mat, rot=(math.pi / 2, 0, 0)):
    bpy.ops.mesh.primitive_torus_add(major_radius=R, minor_radius=r, location=loc, rotation=rot, major_segments=72, minor_segments=16)
    o = bpy.context.object; o.data.materials.append(mat); bpy.ops.object.shade_smooth(); return o


def fan_heater(x, y, sc=1.0):
    before = set(bpy.data.objects)
    chrome = principled_mat('chrome', (0.9, 0.9, 0.92), 0.12, metal=1.0)
    dark = principled_mat('hdark', (0.03, 0.03, 0.035), 0.4, metal=0.6)
    coil, nt = mat_new('coil')
    gr = nt.new('ShaderNodeTexGradient'); gr.gradient_type = 'SPHERICAL'; tc = nt.new('ShaderNodeTexCoord')
    mpp = nt.new('ShaderNodeMapping'); mpp.inputs['Scale'].default_value = (2.6, 2.6, 2.6); nt.l.new(tc.outputs['Object'], mpp.inputs[0]); nt.ln(mpp, gr)
    cv = nt.new('ShaderNodeValue', name='coilE'); cv.outputs[0].default_value = 0.0
    mm = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(gr, mm); nt.ln(cv, mm, 0, 1)
    e = nt.new('ShaderNodeEmission'); e.inputs[0].default_value = (1.0, 0.33, 0.06, 1); nt.ln(mm, e, 0, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.5); p.inputs['Base Color'].default_value = (0.15, 0.05, 0.03, 1)
    ad = nt.new('ShaderNodeAddShader'); nt.ln(p, ad, 0, 0); nt.ln(e, ad, 0, 1)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(ad, o)
    H = 1.55
    cyl(0.32, 0.04, (x, y, 0.02), chrome)
    cyl(0.025, H - 0.1, (x, y, (H - 0.1) / 2), chrome, v=16)
    cyl(0.05, 0.12, (x, y, H - 0.38), dark, v=24)
    hz = H
    tor(0.42, 0.035, (x, y, hz), chrome)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.42, location=(x, y + 0.02, hz), segments=48, ring_count=24); bk = bpy.context.object
    bk.scale = (1, 0.38, 1); bk.data.materials.append(dark); bpy.ops.object.shade_smooth()
    cyl(0.4, 0.02, (x, y - 0.02, hz), coil, rot=(math.pi / 2, 0, 0), v=64)
    for k in range(1, 8):
        tor(0.055 * k, 0.006, (x, y - 0.07, hz), chrome)
    for k in range(12):
        a = k * math.pi / 6
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x + 0.2 * math.cos(a), y - 0.07, hz + 0.2 * math.sin(a)), rotation=(0, -a, 0))
        sp = bpy.context.object; sp.scale = (0.4, 0.008, 0.008); sp.data.materials.append(chrome)
    cyl(0.06, 0.03, (x, y - 0.08, hz), chrome, rot=(math.pi / 2, 0, 0), v=24)
    for ob in set(bpy.data.objects) - before:
        ob.location = Vector((x, y, 0)) + (ob.location - Vector((x, y, 0))) * sc; ob.scale = ob.scale * sc
    return (x, y, hz * sc)


def sh_s08():
    global UPD
    w = bpy.data.worlds.new('W'); S.world = w; w.use_nodes = True
    bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.03, 0.05, 0.12, 1); bg.inputs[1].default_value = 0.6
    wm = wall_mat()
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 1.0, 0)); fl = bpy.context.object; fl.scale = (12, 12, 1); fl.data.materials.append(wood_mat())
    # back wall with window hole: build from 4 boxes
    def wbox(x0, x1, z0, z1, y=4.0, t=0.15):
        bpy.ops.mesh.primitive_cube_add(size=1, location=((x0 + x1) / 2, y + t / 2, (z0 + z1) / 2)); b = bpy.context.object
        b.scale = (x1 - x0, t, z1 - z0); b.data.materials.append(wm); return b
    WX0, WX1, WZ0, WZ1 = -2.3, -0.4, 1.1, 2.9
    wbox(-6, WX0, 0, 4.5); wbox(WX1, 6, 0, 4.5); wbox(WX0, WX1, 0, WZ0); wbox(WX0, WX1, WZ1, 4.5)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(-4.0, 0, 2.25)); lw_ = bpy.context.object; lw_.scale = (0.15, 12, 4.5); lw_.data.materials.append(wm)
    # window: sky plane behind, frame + mullions
    bpy.ops.mesh.primitive_plane_add(size=1, location=((WX0 + WX1) / 2, 4.6, (WZ0 + WZ1) / 2), rotation=(math.pi / 2, 0, 0)); sk = bpy.context.object
    sk.scale = (WX1 - WX0 + 1.2, WZ1 - WZ0 + 1.2, 1); sk.data.materials.append(night_mat())
    fm = principled_mat('wframe', (0.75, 0.78, 0.82), 0.4)
    for (cx, cz, sx, sz) in [((WX0 + WX1) / 2, WZ0, WX1 - WX0 + 0.1, 0.07), ((WX0 + WX1) / 2, WZ1, WX1 - WX0 + 0.1, 0.07), (WX0, (WZ0 + WZ1) / 2, 0.07, WZ1 - WZ0),
                             (WX1, (WZ0 + WZ1) / 2, 0.07, WZ1 - WZ0), ((WX0 + WX1) / 2, (WZ0 + WZ1) / 2, 0.04, WZ1 - WZ0), ((WX0 + WX1) / 2, (WZ0 + WZ1) / 2, WX1 - WX0, 0.04)]:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(cx, 4.0, cz)); b = bpy.context.object; b.scale = (sx, 0.18, sz); b.data.materials.append(fm)
    bpy.ops.mesh.primitive_cube_add(size=1, location=((WX0 + WX1) / 2, 3.88, WZ0 - 0.04)); b = bpy.context.object; b.scale = (WX1 - WX0 + 0.3, 0.28, 0.05); b.data.materials.append(fm)
    # skirting
    sm_ = principled_mat('skirt', (0.85, 0.85, 0.88), 0.5)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 3.97, 0.06)); b = bpy.context.object; b.scale = (12, 0.06, 0.12); b.data.materials.append(sm_)
    # rug
    bpy.ops.mesh.primitive_cylinder_add(radius=1.75, depth=0.025, location=(0.7, 1.4, 0.0125), vertices=96); rg = bpy.context.object; rg.data.materials.append(rug_mat())
    hx, hy, hz = fan_heater(1.1, 2.2, 1.3)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 4.5)); cl_ = bpy.context.object; cl_.scale = (12, 12, 1); cl_.data.materials.append(wm)
    therm = thermometer(-3.0, 3.75, 1.2, 1.1)
    # moonlight + fill + heater light
    bpy.ops.object.light_add(type='AREA', location=(-1.35, 4.5, 2.0)); moon = bpy.context.object; moon.data.energy = 120; moon.data.size = 1.8
    moon.rotation_euler = (math.radians(-80), 0, 0); moon.data.color = (0.55, 0.7, 1.0)
    bpy.ops.object.light_add(type='AREA', location=(0.5, -3.0, 4.2)); fill = bpy.context.object; fill.data.energy = 160; fill.data.size = 6
    fill.rotation_euler = (math.radians(40), 0, 0); fill.data.color = (0.5, 0.62, 1.0)
    bpy.ops.object.light_add(type='POINT', location=(hx, hy - 0.45, hz)); hl = bpy.context.object; hl.data.shadow_soft_size = 0.35
    hl.data.color = (1.0, 0.38, 0.1)
    bpy.ops.object.light_add(type='AREA', location=(0.8, 1.0, 4.3)); amb = bpy.context.object; amb.data.size = 8; amb.data.color = (1.0, 0.25, 0.12)
    # heat shimmer waves
    hm = bpy.data.materials.new('heatw'); hm.use_nodes = True; nt = NT(hm); nt.n.clear()
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.3)
    em = nt.new('ShaderNodeEmission', i_Strength=1.2); em.inputs[0].default_value = (1.0, 0.4, 0.1, 1)
    tr = nt.new('ShaderNodeBsdfTransparent'); mx = nt.new('ShaderNodeMixShader')
    av = nt.new('ShaderNodeValue', name='hwA'); mul = nt.new('ShaderNodeMath', operation='MULTIPLY')
    nt.l.new(lw.outputs['Facing'], mul.inputs[0]); nt.ln(av, mul, 0, 1)
    pw = nt.new('ShaderNodeMath', operation='POWER', i_1=3.0); nt.ln(mul, pw)
    nt.ln(pw, mx, 0, 0); nt.ln(tr, mx, 0, 1); nt.ln(em, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    waves = []
    for k in range(3):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=(hx, hy - 0.2, hz), segments=48, ring_count=24)
        s = bpy.context.object; s.visible_shadow = False
        m2 = hm.copy(); m2.name = f'heatw{k}'; m2.node_tree.nodes['hwA'].name = f'hwA{k}'
        s.data.materials.append(m2); waves.append(s)
    S.view_settings.exposure = 0.0
    c = camera(20, (0.05, 200))
    def upd(f):
        T = (f - 1) / (NF - 1); t = eio(T)
        loc = Vector((lerp(2.3, 1.7, t), lerp(-3.0, -2.2, t), lerp(2.1, 1.9, t)))
        look(c, loc, Vector((lerp(-0.5, -0.2, t), 3.0, lerp(1.5, 1.45, t))))
        on = ease((f - 12) / 18)
        setv('coilE', 18 * on)
        hl.data.energy = 5 + 450 * on
        warm = ease((f - 25) / 70)
        amb.data.energy = 220 * warm
        bg.inputs[0].default_value = (lerp(0.03, 0.12, warm), lerp(0.05, 0.04, warm), lerp(0.12, 0.04, warm), 1)
        fill.data.color = (lerp(0.5, 1.0, warm), lerp(0.62, 0.45, warm), lerp(1.0, 0.35, warm))
        therm.scale.z = lerp(0.12, 0.9, ease((f - 25) / 75))
        for k, s in enumerate(waves):
            u = ((f - 22) * 0.012 + k * 0.33)
            ph = u % 1.0 if u >= 0 else 0
            r = lerp(0.5, 6.0, ph)
            s.scale = (r, r * 0.8, r * 0.8)
            setv(f'hwA{k}', (math.sin(math.pi * ph) * 0.25 * on) if f >= 22 else 0.0)
        trk('heater', f, (hx, hy, hz + 0.45)); trk('therm', f, (-3.0, 3.75, 1.2 + 0.25 + 1.1))
        trk('therm_top', f, (-3.0, 3.75, 1.45 + 1.0 * therm.scale.z))
    UPD = upd

# ======================================================================= build + render
BUILD = {'S01': sh_s01, 'S02': sh_s02, 'S03': sh_s03, 'S04': sh_s04, 'S05': lambda: sh_xsec('S05'), 'S06': lambda: sh_xsec('S06'),
         'S07': sh_s07, 'S08': sh_s08, 'S09': sh_s09, 'S10': lambda: sh_india('S10'), 'S11': lambda: sh_india('S11'),
         'S12': lambda: sh_india('S12')}
BUILD[SID]()
S.frame_start, S.frame_end = 1, NF
EXT = 'jpg'
if SID in ('S01', 'S03', 'S04', 'S05', 'S06', 'S07', 'S09', 'S10', 'S11', 'S12'):
    S.render.film_transparent = True
    S.render.image_settings.file_format = 'WEBP'; S.render.image_settings.color_mode = 'RGBA'; S.render.image_settings.quality = 94
    EXT = 'webp'
    bd = bpy.data.objects.get('backdrop')
    if bd: bd.hide_render = True
if os.environ.get('NOEMS'):
    pass
for m in bpy.data.materials:
    try: m.cycles.emission_sampling = 'NONE' if (m.name.startswith(('cold', 'wind', 'upw', 'spark', 'heatw', 'boxm', 'indout', 'indshift', 'citym', 'backdrop', 'hima', 'nightsky', 'coil', 'heatw', 'ocean', 'surf', 'earth'))) else m.cycles.emission_sampling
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
