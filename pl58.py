import bpy, sys, os, math, json, random
import numpy as np
from mathutils import Vector, Euler, Matrix, Quaternion

argv = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = argv[0], argv[1], float(argv[2]), int(argv[3])
FRAME = int(argv[4]) if len(argv) > 4 else None
A = os.environ.get('ASSETS', '/home/user/reel58/assets')
OUT = os.environ.get('OUT', f'/home/user/reel58/st')
LOW = bool(os.environ.get('LOWMEM'))
SHOTS = {'S01': (0, 58), 'S02': (58, 125), 'S03': (125, 192), 'S04': (192, 400), 'S05': (400, 668), 'S06': (668, 915),
         'S07': (915, 1075), 'S08': (1075, 1222), 'S09': (1222, 1320), 'S10': (1320, 1388), 'S11': (1388, 1445), 'S12': (1445, 1615), 'S13': (1615, 1712)}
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



# ======================================================================= desert world (Thar / Pokhran at golden hour)
import mathutils
from mathutils import noise as mnoise

SKY = {}


def sky_world(elev=5.0, rot=245.0, strength=1.0, air=1.0, dust=0.9, ozone=3.0, name='W'):
    w = bpy.data.worlds.new(name); S.world = w; w.use_nodes = True
    nt = NT(w); bg = nt.n['Background']
    sk = nt.new('ShaderNodeTexSky'); sk.sky_type = 'NISHITA'
    sk.sun_elevation = math.radians(elev); sk.sun_rotation = math.radians(rot)
    sk.air_density = air; sk.dust_density = dust; sk.ozone_density = ozone; sk.altitude = 200
    sk.sun_disc = False
    tint = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); tint.name = 'skytint'
    tint.inputs[7].default_value = (1.0, 0.86, 0.72, 1)
    nt.l.new(sk.outputs[0], tint.inputs[6]); nt.l.new(tint.outputs[2], bg.inputs[0])
    bg.inputs[1].default_value = strength
    SKY.update(node=sk, bg=bg, tint=tint, elev=elev, rot=rot)
    w.cycles.sampling_method = 'MANUAL'; w.cycles.sample_map_resolution = 1024
    return w


def sun_dir_vec(elev, rot):
    e = math.radians(elev); r = math.radians(rot)
    return Vector((math.sin(r) * math.cos(e), -math.cos(r) * math.cos(e), math.sin(e)))  # toward the sun (approx Nishita convention)


def sun_lamp(elev, rot, strength=4.0, col=(1.0, 0.72, 0.45), angle=0.6):
    l = bpy.data.lights.new('Sun', 'SUN'); l.energy = strength; l.color = col; l.angle = math.radians(angle)
    o = link(bpy.data.objects.new('Sun', l))
    d = sun_dir_vec(elev, rot)
    o.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
    return o


def dune_h(x, y):
    p = Vector((x * 0.0035, y * 0.0035, 0.0))
    h = mnoise.fractal(p, 0.55, 2.0, 4, noise_basis='PERLIN_ORIGINAL') * 9.0 * (1.0 + clamp((math.hypot(x, y) - 300.0) / 900.0) * 1.6)
    q = Vector((x * 0.012 + 3.1, y * 0.012 - 1.7, 0.5))
    h += mnoise.noise(q, noise_basis='PERLIN_ORIGINAL') * 1.6
    # keep the action pad flat-ish
    r = math.hypot(x, y)
    k = clamp((r - 40.0) / 120.0)
    if -60.0 < y < 700.0:                                   # firing lane toward the target: keep line of sight clear
        k = min(k, clamp((abs(x) - 45.0) / 160.0) + clamp((y - 640.0) / 60.0))
    return h * (0.12 + 0.88 * k)


def terrain(R=2600.0, n=260, name='ground'):
    """grid with dense centre (power mapping) so foreground has detail and the horizon reaches far"""
    me = bpy.data.meshes.new(name)
    vs = []; fs = []
    def m(u): return math.copysign(abs(u) ** 2.2, u) * R
    for j in range(n + 1):
        v = j / n * 2 - 1
        for i in range(n + 1):
            u = i / n * 2 - 1
            x, y = m(u), m(v)
            vs.append((x, y, dune_h(x, y)))
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            fs.append((a, a + 1, a + n + 2, a + n + 1))
    me.from_pydata(vs, [], fs); me.update()
    for p in me.polygons: p.use_smooth = True
    ob = link(bpy.data.objects.new(name, me))
    ob.data.materials.append(sand_mat())
    return ob


def sand_mat():
    m, nt = mat_new('sand')
    tc = nt.new('ShaderNodeTexCoord')
    pos = tc.outputs['Object']
    n1 = nt.new('ShaderNodeTexNoise', i_Scale=0.02, i_Detail=6.0, i_Roughness=0.55); nt.l.new(pos, n1.inputs[0])
    n2 = nt.new('ShaderNodeTexNoise', i_Scale=0.6, i_Detail=8.0, i_Roughness=0.6); nt.l.new(pos, n2.inputs[0])
    r1 = nt.new('ShaderNodeValToRGB'); nt.ln(n1, r1)
    r1.color_ramp.elements[0].position = 0.35; r1.color_ramp.elements[0].color = (0.42, 0.27, 0.15, 1)
    r1.color_ramp.elements[1].position = 0.7; r1.color_ramp.elements[1].color = (0.62, 0.43, 0.26, 1)
    mx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=0.35); nt.ln(r1, mx, 0, 6)
    nt.ln(n2, mx, 1, 7)
    # ripples: distorted wave
    mp = nt.new('ShaderNodeMapping'); mp.inputs['Rotation'].default_value = (0, 0, 0.6); nt.l.new(pos, mp.inputs[0])
    wv = nt.new('ShaderNodeTexWave', i_Scale=1.6, i_Distortion=7.0, i_Detail=3.0, i_Detail__Scale=1.5); nt.ln(mp, wv)
    fine = nt.new('ShaderNodeTexNoise', i_Scale=40.0, i_Detail=4.0); nt.l.new(pos, fine.inputs[0])
    # fade ripple bump with distance (avoid aliasing far away)
    cd = nt.new('ShaderNodeCameraData')
    fd = nt.new('ShaderNodeMapRange', i_1=8.0, i_2=120.0, i_3=1.0, i_4=0.0); nt.l.new(cd.outputs['View Distance'], fd.inputs[0])
    hb = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(wv, hb, 1); nt.ln(fd, hb, 0, 1)
    b1 = nt.new('ShaderNodeBump', i_Strength=0.18, i_Distance=0.02); nt.ln(hb, b1, 0, 'Height')
    b2 = nt.new('ShaderNodeBump', i_Strength=0.25, i_Distance=0.005); nt.ln(fine, b2, 0, 'Height'); nt.ln(b1, b2, 0, 'Normal')
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.93); nt.ln(mx, p, 2, 'Base Color'); nt.ln(b2, p, 0, 'Normal')
    p.inputs['Specular IOR Level'].default_value = 0.15
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def bush_proto(seed, name):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1.0)
    ob = bpy.context.object; ob.name = name
    rs = random.Random(seed)
    off = Vector((rs.random() * 10, rs.random() * 10, rs.random() * 10))
    for v in ob.data.vertices:
        d = v.co.normalized()
        k = 1.0 + 0.4 * mnoise.noise(d * 2.2 + off) + 0.3 * mnoise.noise(d * 7.0 + off) + 0.22 * mnoise.noise(d * 16.0 + off)
        v.co = d * k
        v.co.z = v.co.z * 0.62 + 0.45
    for p in ob.data.polygons: p.use_smooth = True
    ob.data.materials.append(bush_mat())
    return ob


def bush_mat():
    m = bpy.data.materials.get('bush')
    if m: return m
    m, nt = mat_new('bush')
    tc = nt.new('ShaderNodeTexCoord')
    vo = nt.new('ShaderNodeTexNoise', i_Scale=28.0, i_Detail=6.0); nt.l.new(tc.outputs['Object'], vo.inputs[0])
    nz = nt.new('ShaderNodeTexNoise', i_Scale=3.0, i_Detail=6.0); nt.l.new(tc.outputs['Object'], nz.inputs[0])
    r = nt.new('ShaderNodeValToRGB'); nt.ln(nz, r)
    r.color_ramp.elements[0].color = (0.05, 0.055, 0.025, 1); r.color_ramp.elements[1].color = (0.19, 0.17, 0.08, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.85); nt.ln(r, p, 0, 'Base Color')
    p.inputs['Subsurface Weight'].default_value = 0.0
    bp = nt.new('ShaderNodeBump', i_Strength=0.7, i_Distance=0.05); nt.ln(vo, bp, 0, 'Height'); nt.ln(bp, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def scatter_bushes(n=900, rmin=8.0, rmax=900.0, seed=3, keep_out=()):
    protos = [bush_proto(s, f'bushP{s}') for s in range(4)]
    for pr in protos: pr.hide_render = True; pr.hide_viewport = True
    rs = random.Random(seed); out = []
    for k in range(n):
        r = rmin + (rmax - rmin) * rs.random() ** 1.8
        a = rs.uniform(0, math.tau)
        x, y = r * math.cos(a), r * math.sin(a)
        if any(math.hypot(x - cx, y - cy) < rr for cx, cy, rr in keep_out): continue
        pr = protos[k % 4]
        ob = bpy.data.objects.new(f'bush{k}', pr.data); link(ob)
        s = rs.uniform(0.35, 1.0) * (1.0 + 0.6 * rs.random() ** 3)
        ob.scale = (s * rs.uniform(0.8, 1.3), s * rs.uniform(0.8, 1.3), s * rs.uniform(0.6, 1.0))
        ob.location = (x, y, dune_h(x, y) - 0.15 * s); ob.rotation_euler = (0, 0, rs.uniform(0, 6.28))
        out.append(ob)
    return out


def haze_all(col=(0.95, 0.62, 0.38), k=0.0016, strength=1.0):
    for m in bpy.data.materials:
        if m.name.startswith(('sand', 'bush', 'olive', 'tankm', 'veh_', 'glass_', 'rock')):
            add_haze(m, col, k, strength, name='haze')


# ======================================================================= Bagheera vehicle + launcher
VEH = {}


def olive_mat(name='olive', base=(0.06, 0.075, 0.03), tex=None, rough_tex=None, nrm=None, uvname=None):
    m, nt = mat_new(name)
    tc = nt.new('ShaderNodeTexCoord')
    n1 = nt.new('ShaderNodeTexNoise', i_Scale=2.0, i_Detail=8.0, i_Roughness=0.6); nt.l.new(tc.outputs['Object'], n1.inputs[0])
    dust = nt.new('ShaderNodeMapRange', i_1=0.45, i_2=0.75, i_3=0.0, i_4=0.55); nt.ln(n1, dust)
    geo = nt.new('ShaderNodeNewGeometry'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Position'], sep.inputs[0])
    low = nt.new('ShaderNodeMapRange', i_1=1.2, i_2=0.2, i_3=0.0, i_4=0.75); nt.l.new(sep.outputs[2], low.inputs[0])
    dk = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.ln(dust, dk); nt.ln(low, dk, 0, 1)
    col = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(dk, col); col.inputs[6].default_value = (*base, 1); col.inputs[7].default_value = (0.36, 0.27, 0.17, 1)
    c = col.outputs[2]
    if tex:
        t = nt.new('ShaderNodeTexImage'); t.image = img(tex)
        lum = nt.new('ShaderNodeRGBToBW'); nt.ln(t, lum)
        gm = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.25, i_3=0.55, i_4=1.25); nt.ln(lum, gm)
        mm = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); nt.l.new(c, mm.inputs[6])
        cc = nt.new('ShaderNodeCombineColor'); nt.ln(gm, cc, 0, 0); nt.ln(gm, cc, 0, 1); nt.ln(gm, cc, 0, 2); nt.ln(cc, mm, 0, 7)
        c = mm.outputs[2]
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.62); nt.l.new(c, p.inputs['Base Color'])
    p.inputs['Specular IOR Level'].default_value = 0.4
    p.inputs['Coat Weight'].default_value = 0.08
    if nrm:
        tn = nt.new('ShaderNodeTexImage'); tn.image = img(nrm, nc=True)
        nm = nt.new('ShaderNodeNormalMap', i_Strength=1.0); nt.ln(tn, nm, 0, 'Color'); nt.ln(nm, p, 0, 'Normal')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def import_gltf(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o not in before]


def build_vehicle(loc=(0, 0, 0), rot=0.0, launcher=True):
    objs = import_gltf(f'{A}/sf/veh/scene.gltf')
    root = bpy.data.objects.new('VEH', None); link(root)
    for o in objs:
        if o.parent is None: o.parent = root
    T = f'{A}/sf/veh/textures'
    om = olive_mat('veh_olive', tex=f'{T}/exterior_baseColor.png', nrm=f'{T}/exterior_normal.png')
    for o in objs:
        if o.type != 'MESH': continue
        for i, ms in enumerate(o.data.materials):
            if ms and ms.name.startswith('exterior'): o.data.materials[i] = om
        if 'roof_lights' in o.name or 'antennas' in o.name: o.hide_render = True
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in objs if o.type == 'MESH' and not o.hide_render and 'rear_exterior' in o.name for c in o.bound_box]
    roof = max(p.z for p in pts) if pts else 2.7
    yb = min(p.y for p in pts) if pts else -3.0
    VEH.update(root=root, objs=objs, roof=roof, yrear=yb)
    if launcher: build_launcher(root, (0, yb + 1.25, roof))
    root.location = loc; root.rotation_euler = (0, 0, rot)
    return root


def build_launcher(parent, base):
    om = bpy.data.materials.get('launch_olive') or olive_mat('launch_olive', base=(0.12, 0.125, 0.065))
    dark = principled_mat('veh_dark', (0.02, 0.02, 0.02), 0.4, metal=0.5)
    glass = bpy.data.materials.new('glass_lens'); glass.use_nodes = True
    gp = glass.node_tree.nodes['Principled BSDF']; gp.inputs['Base Color'].default_value = (0.01, 0.02, 0.03, 1); gp.inputs['Roughness'].default_value = 0.02
    gp.inputs['Metallic'].default_value = 0.6; gp.inputs['Coat Weight'].default_value = 1.0
    bx, by, bz = base
    # base turntable on roof
    bpy.ops.mesh.primitive_cylinder_add(radius=0.42, depth=0.18, location=(bx, by, bz + 0.09), vertices=40)
    tb = bpy.context.object; tb.data.materials.append(om); tb.parent = parent
    # mast (telescopic): lower fixed + upper sliding
    bpy.ops.mesh.primitive_cylinder_add(radius=0.11, depth=1.0, location=(bx, by, bz + 0.6), vertices=24)
    m1 = bpy.context.object; m1.data.materials.append(om); m1.parent = parent
    head = bpy.data.objects.new('LHEAD', None); link(head); head.parent = parent
    head.location = (bx, by, bz + 1.15)
    def add(ob, mat):
        ob.data.materials.append(mat); ob.parent = head; return ob
    bpy.ops.mesh.primitive_cylinder_add(radius=0.075, depth=1.0, location=(0, 0, -0.5), vertices=20); add(bpy.context.object, om)
    # central sight box
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.32)); sb = add(bpy.context.object, om); sb.scale = (0.42, 0.62, 0.48)
    bv = sb.modifiers.new('bv', 'BEVEL'); bv.width = 0.03; bv.segments = 2
    for k, (dx, dz, r) in enumerate([(-0.09, 0.4, 0.075), (0.1, 0.4, 0.06), (0.0, 0.22, 0.05)]):
        bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=0.06, location=(dx, -0.32, dz), rotation=(math.pi / 2, 0, 0), vertices=32)
        add(bpy.context.object, glass)
    # side arms + 2x2 canisters (Kornet TPK 152 mm x 1.21 m)
    tubes = []
    for sx in (-1, 1):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(sx * 0.33, 0, 0.32)); ar = add(bpy.context.object, om); ar.scale = (0.24, 0.16, 0.16)
        for k, dz in enumerate((0.16, 0.5)):
            bpy.ops.mesh.primitive_cylinder_add(radius=0.088, depth=1.21, location=(sx * 0.52, 0.12, dz), rotation=(math.pi / 2, 0, 0), vertices=32)
            tu = add(bpy.context.object, om); tu.name = f'tube_{sx}_{k}'; tubes.append(tu)
            for yy in (-0.55, 0.55):
                bpy.ops.mesh.primitive_cylinder_add(radius=0.097, depth=0.07, location=(sx * 0.52, 0.12 + yy, dz), rotation=(math.pi / 2, 0, 0), vertices=32)
                add(bpy.context.object, dark if yy > 0 else om)
            bpy.ops.mesh.primitive_cube_add(size=1, location=(sx * 0.52 - sx * 0.07, 0.12, dz)); add(bpy.context.object, om).scale = (0.06, 0.2, 0.05)
    VEH.update(head=head, mast=m1, tubes=tubes, base=Vector(base))
    return head


def launcher_pose(h_up, yaw=0.0, pitch=0.0):
    """h_up 0..1 raises the mast; yaw/pitch in degrees"""
    hd = VEH['head']; b = VEH['base']
    hd.location = (b.x, b.y, b.z + 0.25 + 0.95 * h_up)
    hd.rotation_euler = (math.radians(pitch), 0, math.radians(yaw))


def tube_mouth(i):
    tu = VEH['tubes'][i]
    return tu.matrix_world @ Vector((0, 0, 0.62)) if False else tu.matrix_world.translation + (tu.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized() * 0.62


# ======================================================================= tank
def build_tank(loc=(0, 0, 0), rot=0.0, scale=1.0):
    objs = import_gltf(f'{A}/sf/tank/scene.gltf')
    root = bpy.data.objects.new('TANK', None); link(root)
    for o in objs:
        if o.parent is None: o.parent = root
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in objs if o.type == 'MESH' for c in o.bound_box]
    mn = Vector([min(p[i] for p in pts) for i in range(3)]); mx = Vector([max(p[i] for p in pts) for i in range(3)])
    # recolour: desert-khaki tint over the original texture
    for o in objs:
        if o.type != 'MESH': continue
        for ms in o.data.materials:
            if not ms or not ms.use_nodes: continue
            ms.name = 'tankm_' + ms.name
            pb = [n for n in ms.node_tree.nodes if n.type == 'BSDF_PRINCIPLED']
            if not pb: continue
            pb = pb[0]; nt = NT(ms)
            src = pb.inputs['Base Color'].links[0].from_socket if pb.inputs['Base Color'].links else None
            if src is not None:
                bw = nt.new('ShaderNodeRGBToBW'); nt.l.new(src, bw.inputs[0])
                mr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.5, i_3=0.45, i_4=1.3); nt.ln(bw, mr)
                mm = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0); mm.inputs[6].default_value = (0.36, 0.3, 0.19, 1)
                cc = nt.new('ShaderNodeCombineColor'); nt.ln(mr, cc, 0, 0); nt.ln(mr, cc, 0, 1); nt.ln(mr, cc, 0, 2); nt.ln(cc, mm, 0, 7)
                nt.l.new(mm.outputs[2], pb.inputs['Base Color'])
            pb.inputs['Roughness'].default_value = 0.7
            if pb.inputs['Metallic'].links: nt.l.remove(pb.inputs['Metallic'].links[0])
            pb.inputs['Metallic'].default_value = 0.15
    size = (mx - mn)
    k = scale * 9.6 / max(size.x, size.y)   # ~9.6 m long incl. gun
    root.scale = (k, k, k)
    root.location = Vector(loc) - Vector((0, 0, mn.z * k)); root.rotation_euler = (0, 0, rot)
    return root, objs

# ======================================================================= FX: missile, flame, smoke trail, laser, explosion, thermal
TRANSP = ('S09', 'S12')
NOEMIS = ('laser', 'flame', 'smoke', 'fire', 'glowm', 'beam', 'thermo', 'puff', 'dust', 'ring')


def missile_mat():
    m = bpy.data.materials.get('msl_body')
    if m: return m
    m, nt = mat_new('msl_body')
    tc = nt.new('ShaderNodeTexCoord'); nz = nt.new('ShaderNodeTexNoise', i_Scale=30.0, i_Detail=4.0); nt.l.new(tc.outputs['Object'], nz.inputs[0])
    r = nt.new('ShaderNodeValToRGB'); nt.ln(nz, r)
    r.color_ramp.elements[0].color = (0.07, 0.08, 0.045, 1); r.color_ramp.elements[1].color = (0.1, 0.11, 0.065, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.55, i_Metallic=0.0); nt.ln(r, p, 0, 'Base Color')
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(p, o)
    return m


def flame_mat():
    m = bpy.data.materials.get('flame')
    if m: return m
    m, nt = mat_new('flame')
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.6)
    tc = nt.new('ShaderNodeTexCoord'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Generated'], sep.inputs[0])
    nz = nt.new('ShaderNodeTexNoise', i_Scale=6.0, i_Detail=4.0); nz.noise_dimensions = '4D'; nz.name = 'flameN'; nt.l.new(tc.outputs['Object'], nz.inputs[0])
    fall = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=1.0); nt.l.new(sep.outputs[2], fall.inputs[0])
    k = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(fall, k); nt.ln(nz, k, 0, 1)
    k2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(k, k2); nt.l.new(lw.outputs['Facing'], k2.inputs[1])
    bb = nt.new('ShaderNodeBlackbody', i_Temperature=1900.0)
    tmp = nt.new('ShaderNodeMapRange', i_3=1300.0, i_4=3800.0); nt.ln(k2, tmp); nt.ln(tmp, bb)
    e = nt.new('ShaderNodeEmission'); nt.ln(bb, e)
    st = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=25.0); st.name = 'flameS'; nt.ln(k2, st); nt.ln(st, e, 0, 1)
    tr = nt.new('ShaderNodeBsdfTransparent'); ad = nt.new('ShaderNodeMixShader')
    cl = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=2.5); nt.ln(k2, cl)
    nt.ln(cl, ad, 0, 0); nt.ln(tr, ad, 0, 1); nt.ln(e, ad, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(ad, o)
    return m


def build_missile(name='MSL', scale=1.0):
    """Kornet-like 9M133: 152 mm body, ogive nose, 4 rear fins, 2 canards, 2 side nozzles mid-body"""
    root = bpy.data.objects.new(name, None); link(root)
    bm = missile_mat(); dark = bpy.data.materials.get('veh_dark') or principled_mat('veh_dark', (0.02, 0.02, 0.02), 0.4, metal=0.5)
    def add(o, mat):
        o.data.materials.append(mat); o.parent = root; return o
    L = 1.2; r = 0.076
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=L * 0.82, location=(0, 0, 0), rotation=(0, math.pi / 2, 0), vertices=24)
    add(bpy.context.object, bm); bpy.ops.object.shade_smooth()
    bpy.ops.mesh.primitive_cone_add(radius1=r, radius2=0.012, depth=0.22, location=(L * 0.41 + 0.11, 0, 0), rotation=(0, math.pi / 2, 0), vertices=24)
    add(bpy.context.object, bm); bpy.ops.object.shade_smooth()
    for k in range(4):
        a = k * math.pi / 2 + math.pi / 4
        bpy.ops.mesh.primitive_cube_add(size=1, location=(-L * 0.36, math.cos(a) * (r + 0.11), math.sin(a) * (r + 0.11)), rotation=(a, 0, 0))
        f = add(bpy.context.object, bm); f.scale = (0.16, 0.22, 0.008)
    for s in (-1, 1):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(L * 0.3, 0, s * (r + 0.05)), rotation=(math.pi / 2, 0, 0))
        f = add(bpy.context.object, bm); f.scale = (0.07, 0.1, 0.006)
        # side nozzles (angled back)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.03, depth=0.08, location=(L * 0.05, s * (r + 0.02), 0), rotation=(0, math.pi / 2 - 0.0, s * 0.5 + math.pi / 2), vertices=12)
        add(bpy.context.object, dark)
    # rear: laser receiver window
    bpy.ops.mesh.primitive_cylinder_add(radius=0.035, depth=0.02, location=(-L * 0.41, 0, 0), rotation=(0, math.pi / 2, 0), vertices=16)
    add(bpy.context.object, bpy.data.materials.get('glass_lens') or dark)
    # flames (two side jets angled backwards)
    fm = flame_mat(); flames = []
    for s in (-1, 1):
        bpy.ops.mesh.primitive_cone_add(radius1=0.0, radius2=0.055, depth=1.0, location=(0, 0, 0), vertices=16)
        fl = bpy.context.object; fl.data.materials.append(fm); fl.parent = root
        for v in fl.data.vertices: v.co.z -= 0.5   # wide end at z=0 (nozzle), tip at z=-1
        fl.location = (L * 0.05, s * (r + 0.03), 0)
        fl.rotation_euler = Vector((-1, s * 0.3, 0)).normalized().to_track_quat('-Z', 'Y').to_euler()
        fl.visible_shadow = False
        flames.append(fl)
    bpy.ops.object.light_add(type='POINT', location=(-1.1, 0, 0)); pl = bpy.context.object; pl.parent = root
    pl.data.color = (1.0, 0.55, 0.2); pl.data.energy = 0.0; pl.data.shadow_soft_size = 0.2
    root.scale = (scale, scale, scale)
    root['flames'] = [f.name for f in flames]; root['light'] = pl.name
    return root


def missile_set(root, pos, direction, burn=1.0, flen=1.4, f=0):
    root.location = Vector(pos)
    root.rotation_euler = Vector(direction).normalized().to_track_quat('X', 'Z').to_euler()
    for nm in root['flames']:
        fl = bpy.data.objects[nm]; s = max(0.001, burn) * (0.85 + 0.15 * math.sin(f * 2.7 + len(nm)))
        fl.scale = (s, s, flen * s)
        fl.hide_render = burn <= 0.01
    bpy.data.objects[root['light']].data.energy = 120 * burn


# ---------------------------------------------------------------- volumetric puffs (smoke/dust/fire) driven by object colour
def puff_mat(name='puff_smoke', col=(0.62, 0.58, 0.52), dens=3.0, fire=False):
    m = bpy.data.materials.get(name)
    if m: return m
    m, nt = mat_new(name)
    oi = nt.new('ShaderNodeObjectInfo')
    sep = nt.new('ShaderNodeSeparateColor'); nt.l.new(oi.outputs['Color'], sep.inputs[0])   # R=density mult, G=fire heat, B=seed
    tc = nt.new('ShaderNodeTexCoord')
    ad = nt.new('ShaderNodeVectorMath', operation='ADD'); nt.l.new(tc.outputs['Object'], ad.inputs[0])
    cs = nt.new('ShaderNodeCombineXYZ'); nt.ln(sep, cs, 2, 0); nt.ln(sep, cs, 2, 1); nt.ln(ad, ad)  if False else None
    nt.l.new(cs.outputs[0], ad.inputs[1])
    nz = nt.new('ShaderNodeTexNoise', i_Scale=3.2, i_Detail=8.0, i_Roughness=0.62, i_Distortion=0.4); nt.ln(ad, nz)
    # spherical falloff
    ln_ = nt.new('ShaderNodeVectorMath', operation='LENGTH'); nt.l.new(tc.outputs['Object'], ln_.inputs[0])
    fo = nt.new('ShaderNodeMapRange', i_1=1.0, i_2=0.35, i_3=0.0, i_4=1.0); nt.ln(ln_, fo, 1)
    d0 = nt.new('ShaderNodeMath', operation='SUBTRACT', i_1=0.42); nt.ln(nz, d0)
    d1 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=3.4); nt.ln(d0, d1)
    d2 = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(d1, d2); nt.ln(fo, d2, 0, 1)
    d3 = nt.new('ShaderNodeMath', operation='SUBTRACT', i_1=0.55); nt.ln(d2, d3)
    d4 = nt.new('ShaderNodeMath', operation='MAXIMUM', i_1=0.0); nt.ln(d3, d4)
    d5 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(d4, d5); nt.ln(sep, d5, 0, 1)
    d6 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=dens); nt.ln(d5, d6)
    pv = nt.new('ShaderNodeVolumePrincipled'); pv.inputs['Color'].default_value = (*col, 1)
    pv.inputs['Anisotropy'].default_value = 0.45
    nt.ln(d6, pv, 0, 'Density')
    if fire:
        hn = nt.new('ShaderNodeMath', operation='POWER', i_1=2.5); nt.ln(d4, hn)
        heat = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(hn, heat); nt.ln(sep, heat, 1, 1)
        h2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=9.0); nt.ln(heat, h2)
        nt.ln(h2, pv, 0, 'Blackbody Intensity')
        tmp = nt.new('ShaderNodeMapRange', i_3=900.0, i_4=2600.0); nt.ln(heat, tmp); nt.ln(tmp, pv, 0, 'Temperature')
    o = nt.new('ShaderNodeOutputMaterial'); nt.l.new(pv.outputs[0], o.inputs['Volume'])
    m.cycles.volume_step_rate = 2.0 if not fire else 1.5
    return m


PUFF_ME = {}


def puff(name, mat):
    if 'me' not in PUFF_ME:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.0); t = bpy.context.object
        PUFF_ME['me'] = t.data; bpy.data.objects.remove(t)
    me = PUFF_ME['me'].copy(); me.materials.append(mat)
    ob = bpy.data.objects.new(name, me); link(ob); ob.visible_shadow = True
    ob.hide_render = True
    return ob


class Trail:
    """smoke trail: puffs emitted along a path; each puff grows and thins with age"""
    def __init__(self, name, n=70, col=(0.9, 0.88, 0.84), dens=2.4, r0=0.25, r1=2.2, life=60.0, rise=0.02, seed=1):
        self.m = puff_mat(f'puff_{name}', col, dens)
        self.p = [puff(f'{name}{k}', self.m) for k in range(n)]
        self.r0, self.r1, self.life, self.rise = r0, r1, life, rise
        self.rs = random.Random(seed); self.seed = [self.rs.random() * 50 for _ in range(n)]
        self.drift = [Vector((self.rs.uniform(-1, 1), self.rs.uniform(-1, 1), self.rs.uniform(0, 1))) for _ in range(n)]

    def update(self, f, path_fn, t_start, t_end, f_now=None):
        """path_fn(frame)->pos (emit time); puffs evenly spaced in emission frame between t_start and min(t_end,f)"""
        n = len(self.p); fe = min(f, t_end)
        if fe <= t_start:
            for o in self.p: o.hide_render = True
            return
        for k, o in enumerate(self.p):
            te = t_start + (t_end - t_start) * k / (n - 1)
            if te > fe: o.hide_render = True; continue
            age = f - te
            u = clamp(age / self.life)
            r = lerp(self.r0, self.r1, 1 - (1 - u) ** 2.2)
            o.hide_render = False
            o.location = Vector(path_fn(te)) + self.drift[k] * (age * self.rise) + Vector((0, 0, age * self.rise * 0.8))
            o.scale = (r, r, r)
            o.color = (max(0.0, (1 - u) ** 1.3) * (0.35 + 0.65 * clamp(age / 3.0)), 0.0, self.seed[k] / 50.0, 1)


class Boom:
    """explosion: fireball + dark smoke + flash light + debris"""
    def __init__(self, name, pos, size=1.0, n_fire=7, n_smoke=9, seed=4, debris=24):
        self.pos = Vector(pos); self.size = size
        fm = puff_mat('puff_fire', (0.12, 0.1, 0.09), 3.0, fire=True)
        sm = puff_mat('puff_dark', (0.24, 0.21, 0.18), 1.6)
        rs = random.Random(seed)
        self.fire = [(puff(f'{name}F{k}', fm), Vector((rs.uniform(-1, 1), rs.uniform(-1, 1), rs.uniform(0.0, 0.8))), rs.random()) for k in range(n_fire)]
        self.smoke = [(puff(f'{name}S{k}', sm), Vector((rs.uniform(-1, 1), rs.uniform(-1, 1), rs.uniform(0.2, 1.4))), rs.random()) for k in range(n_smoke)]
        bpy.ops.object.light_add(type='POINT', location=self.pos + Vector((0, 0, 1.5 * size))); self.light = bpy.context.object
        self.light.data.color = (1.0, 0.55, 0.22); self.light.data.energy = 0; self.light.data.shadow_soft_size = 1.5 * size
        dm = principled_mat('debrism', (0.05, 0.045, 0.04), 0.7)
        self.deb = []
        for k in range(debris):
            bpy.ops.mesh.primitive_cube_add(size=1); d = bpy.context.object; d.data.materials.append(dm)
            s = rs.uniform(0.05, 0.22) * size; d.scale = (s, s * rs.uniform(0.4, 1), s * rs.uniform(0.3, 1)); d.hide_render = True
            v = Vector((rs.uniform(-1, 1), rs.uniform(-1, 1), rs.uniform(0.6, 1.6))).normalized() * rs.uniform(6, 16) * size
            self.deb.append((d, v, Vector((rs.random(), rs.random(), rs.random())) * 9))

    def update(self, f, f0, fps=25.0):
        age = f - f0
        if age < 0:
            for o, _, _ in self.fire + self.smoke: o.hide_render = True
            for d, _, _ in self.deb: d.hide_render = True
            self.light.data.energy = 0; return
        s = self.size; t = age / fps
        for o, d, ph in self.fire:
            u = clamp(age / (22 + 10 * ph))
            r = s * (0.6 + 2.6 * (1 - (1 - u) ** 3)) * (0.8 + 0.4 * ph)
            o.hide_render = u >= 1
            o.location = self.pos + d * s * 1.6 * (1 - (1 - u) ** 2) + Vector((0, 0, 1.0 * s + 2.0 * s * u))
            o.scale = (r, r, r * 0.9)
            o.color = ((1 - u) ** 0.8, max(0.0, 1 - u * 1.3) ** 1.5, ph, 1)
        for o, d, ph in self.smoke:
            u = clamp((age - 4) / 110.0)
            r = s * (0.8 + 4.2 * (1 - (1 - u) ** 2.2))
            o.hide_render = age < 4
            o.location = self.pos + d * s * 2.2 * (1 - (1 - u) ** 2) + Vector((0, 0, 1.5 * s + 7.0 * s * u))
            o.scale = (r, r, r * 0.85)
            o.color = (clamp((age - 4) / 8.0) * (1 - u) ** 1.2, 0, ph, 1)
        self.light.data.energy = 1.2e5 * s * s * math.exp(-age / 4.0)
        for d, v, rv in self.deb:
            d.hide_render = age > 60
            d.location = self.pos + Vector((0, 0, 0.8 * s)) + v * t + Vector((0, 0, -4.9 * t * t))
            d.rotation_euler = rv * t


def laser_mat():
    m, nt = mat_new('laser')
    e = nt.new('ShaderNodeEmission', i_Strength=8.0); e.inputs[0].default_value = (1.0, 0.08, 0.04, 1)
    tc = nt.new('ShaderNodeTexCoord'); sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(tc.outputs['Generated'], sep.inputs[0])
    # moving coded pulses along beam
    ph = nt.new('ShaderNodeValue', name='lasPh')
    ad = nt.new('ShaderNodeMath', operation='SUBTRACT'); nt.ln(sep, ad, 2, 0); nt.ln(ph, ad, 0, 1)
    wv = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=60.0); nt.ln(ad, wv)
    sn = nt.new('ShaderNodeMath', operation='SINE'); nt.ln(wv, sn)
    pu = nt.new('ShaderNodeMapRange', i_1=-1.0, i_2=1.0, i_3=0.55, i_4=1.0); nt.ln(sn, pu)
    av = nt.new('ShaderNodeValue', name='lasA')
    a = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(pu, a); nt.ln(av, a, 0, 1)
    tr = nt.new('ShaderNodeBsdfTransparent'); mx = nt.new('ShaderNodeMixShader')
    nt.ln(a, mx, 0, 0); nt.ln(tr, mx, 0, 1); nt.ln(e, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    return m


def laser_beam(p0, p1, r=0.03):
    p0, p1 = Vector(p0), Vector(p1); d = p1 - p0
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=1.0, location=(0, 0, 0.5), vertices=12)
    b = bpy.context.object
    for v in b.data.vertices: v.co.z += 0.5
    b.location = p0; b.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); b.scale = (1, 1, d.length)
    b.data.materials.append(laser_mat()); b.visible_shadow = False
    return b


# ---------------------------------------------------------------- thermal look (white-hot)
def thermal_mode(hot_roots=(), warm=0.06):
    """replace every material with grey emission 'heat' shaders; objects under hot_roots glow white"""
    def heat_mat(name, base, var=0.15, scale=4.0):
        m, nt = mat_new(name)
        tc = nt.new('ShaderNodeTexCoord'); nz = nt.new('ShaderNodeTexNoise', i_Scale=scale, i_Detail=5.0); nt.l.new(tc.outputs['Object'], nz.inputs[0])
        mr = nt.new('ShaderNodeMapRange', i_3=base * (1 - var), i_4=base * (1 + var)); nt.ln(nz, mr)
        e = nt.new('ShaderNodeEmission'); e.inputs[0].default_value = (1, 1, 1, 1); nt.ln(mr, e, 0, 1)
        o = nt.new('ShaderNodeOutputMaterial'); nt.ln(e, o)
        return m
    sand = heat_mat('thermo_sand', warm, 0.35, 0.05); bush = heat_mat('thermo_bush', warm * 0.55, 0.3)
    hot = heat_mat('thermo_hot', 0.75, 0.35, 1.5); hot2 = heat_mat('thermo_hot2', 1.6, 0.2, 2.0)
    hotset = set()
    for r in hot_roots:
        stack = [r]
        while stack:
            o = stack.pop(); hotset.add(o.name); stack.extend(o.children)
    for o in bpy.data.objects:
        if o.type != 'MESH': continue
        if o.name in hotset:
            nm = o.name.lower()
            mat = hot2 if any(k in nm for k in ('engine', 'exhaust', 'track', 'wheel', 'road')) else hot
        elif o.name.startswith('ground'): mat = sand
        elif o.name.startswith('bush'): mat = bush
        else: continue
        for i in range(len(o.data.materials)): o.data.materials[i] = mat
        if not o.data.materials: o.data.materials.append(mat)
    w = bpy.data.worlds.new('WT'); S.world = w; w.use_nodes = True
    bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = warm * 0.12
    for l in [o for o in bpy.data.objects if o.type == 'LIGHT']: l.hide_render = True
    S.view_settings.view_transform = 'Standard'; S.view_settings.look = 'None'

# ======================================================================= shots
TY = 520.0           # tank distance along +Y
TROT = math.radians(float(os.environ.get('TROT', '90')))


LOOK = dict(elev=6.5, rot=110.0, sky=0.5, sunk=5.0, air=1.0, dust=1.8, ozone=1.0)
for _kv in os.environ.get('LOOK', '').split(','):
    if '=' in _kv: LOOK[_kv.split('=')[0]] = float(_kv.split('=')[1])


def desert(elev=None, rot=None, sky=None, sunk=None, bushes=900, tank=True, veh=True, tank_y=TY, launcher=True, R=2600.0, haze_k=0.0016):
    L_ = dict(LOOK)
    for k_, v_ in (('elev', elev), ('rot', rot), ('sky', sky), ('sunk', sunk)):
        if v_ is not None: L_[k_] = v_
    sky_world(L_['elev'], L_['rot'], L_['sky'], L_['air'], L_['dust'], L_['ozone'])
    sun_lamp(L_['elev'], L_['rot'], L_['sunk'])
    terrain(R=R)
    ko = [(0, 0, 9)]
    if tank: ko.append((0, tank_y, 9))
    scatter_bushes(bushes, 5.0, 900.0, keep_out=tuple(ko))
    out = {}
    if veh: out['veh'] = build_vehicle((0, 0, dune_h(0, 0)), math.pi, launcher)
    if tank:
        out['tank'], out['tank_objs'] = build_tank((0, tank_y, dune_h(0, tank_y)), TROT)
    haze_all(k=haze_k)
    return out


def sight_pos():
    return VEH['head'].matrix_world @ Vector((0, -0.4, 0.4))


def tank_c(tank_y=TY):
    return Vector((0, tank_y, dune_h(0, tank_y) + 1.7))


def mpath(u, p0, p1, rise=1.5):
    p = Vector(p0).lerp(Vector(p1), u)
    p.z += rise * math.sin(math.pi * min(1.0, u * 1.2)) * (1 - u) + 0.0
    return p


# ---------------------------------------------------------------- S01 hook: lone tank at dusk
def sh_s01():
    global UPD
    W_ = desert(veh=False, bushes=1100)
    c = camera(40, (0.1, 8000))
    T = tank_c()
    def upd(f):
        t = (f - 1) / (NF - 1)
        loc = Vector((lerp(-15, -12, t), TY - lerp(22, 17, t), dune_h(-13, TY - 20) + lerp(0.7, 1.0, t)))
        look(c, loc, T + Vector((0, 0, -0.4)))
        trk('tank', f, tuple(T + Vector((0, 0, 1.6))))
    UPD = upd


# ---------------------------------------------------------------- S02 TV sight (telephoto) on the tank
def sh_s02():
    global UPD
    W_ = desert(bushes=1100, haze_k=0.0005)
    launcher_pose(1.0)
    c = camera(1200, (1.0, 8000))
    T = tank_c()
    def upd(f):
        t = (f - 1) / (NF - 1)
        launcher_pose(1.0)
        bpy.context.view_layer.update()
        sp = sight_pos() + Vector((0, 0.3, 0))
        j = Vector((math.sin(f * 0.37) * 0.04, 0, math.sin(f * 0.29) * 0.03)) * (1 - ease(t * 2.2))
        look(c, sp, T + Vector((lerp(4.0, 0.0, eio(t * 1.6)), 0, lerp(1.0, 0.0, eio(t * 1.6)))) + j)
        c.data.lens = lerp(900, 1500, eio(t))
        trk('tank', f, tuple(T))
    UPD = upd


# ---------------------------------------------------------------- S03 launch close-up, then hit (time jump)
def sh_s03():
    global UPD
    W_ = desert(bushes=900)
    launcher_pose(1.0)
    bpy.context.view_layer.update()
    M0 = tube_mouth(3); T = tank_c()
    msl = build_missile('M1')
    tr = Trail('tr1', 80, r0=0.25, r1=2.4, life=70.0, rise=0.015, dens=1.1)
    blast = Trail('ej', 12, col=(0.8, 0.76, 0.7), dens=1.2, r0=0.35, r1=2.2, life=40.0, rise=0.03, seed=5)
    boom = Boom('B1', T + Vector((0, 0, -1.2)), 2.2)
    c = camera(30, (0.1, 8000))
    F0 = 8; FC = 34; F1 = 46                             # launch, cut, impact
    DIR = (T - M0).normalized()
    def pos(fr):
        if fr < FC:                                        # real time near the launcher (12 m/frame, eased from 0)
            d = 0.3 * max(0.0, fr - F0) ** 2 + 0.6 * max(0.0, fr - F0)
            p = M0 + DIR * d
        else:                                              # last 160 m before impact (after time jump)
            u = clamp(1 - (F1 - fr) * 12.0 / (T - M0).length)
            p = M0.lerp(T, u)
        return p
    def upd(f):
        t = (f - 1) / (NF - 1)
        if f < FC:
            k = (f - 1) / (FC - 1)
            hm = VEH['head'].matrix_world.translation
            cam = hm + Vector((lerp(3.6, 4.0, k), lerp(4.4, 5.0, k), lerp(-0.6, -0.4, k)))
            w_ = ease((f - F0 - 2) / 14) * 0.5
            tg = (hm + Vector((0.2, 0.3, 0.1))).lerp(pos(f), w_) if f >= F0 else hm + Vector((0.2, 0.3, 0.1))
            look(c, cam + shake(f, 0.05 * math.exp(-max(0, f - F0) / 6.0) if f >= F0 else 0, 3), tg)
            c.data.lens = 30
        else:
            k = (f - FC) / (NF - FC)
            cam = T + Vector((lerp(-34, -31, k), lerp(-46, -43, k), 1.2))
            look(c, cam + (shake(f, 0.25 * math.exp(-(f - F1) / 7.0), 5) if f >= F1 else Vector()), T + Vector((lerp(-4, -1, k), -8, -0.5)))
            c.data.lens = 35
        live = F0 <= f < F1
        for ch in msl.children: ch.hide_render = not live
        if live:
            p = pos(f); d = pos(f + 0.5) - p
            missile_set(msl, p, d if d.length > 1e-4 else DIR, burn=1.0 if f > F0 + 1 else 0.5, f=f)
        else:
            bpy.data.objects[msl['light']].data.energy = 0
        if f < FC: tr.update(f, pos, F0 + 1, FC - 1)
        else: tr.update(f, lambda fr: M0.lerp(T, clamp(1 - (F1 - fr) * 12.0 / (T - M0).length)), F1 - 30, F1)
        blast.update(f, lambda fr: M0 - DIR * 0.4 + Vector((0, 0, 0)) + DIR * (fr - F0) * 0.25, F0, F0 + 3)
        boom.update(f, F1)
        trk('msl', f, tuple(msl.location)); trk('tank', f, tuple(T)); trk('launch', f, tuple(M0))
    UPD = upd


# ---------------------------------------------------------------- S04 reveal: Bagheera hero + mast rising
def sh_s04():
    global UPD
    W_ = desert(tank=False, bushes=1000)
    c = camera(30, (0.1, 8000))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        a = math.radians(lerp(35, 82, t)); R_ = lerp(12.5, 9.0, t)
        loc = Vector((R_ * math.cos(a), R_ * math.sin(a), VEH['base'].z - 2.4 + lerp(1.0, 1.7, t)))
        look(c, loc, Vector((0, -0.4, VEH['base'].z - 2.4 + lerp(2.1, 2.9, t))))
        up = ease((f - 30) / 80)
        launcher_pose(up, lerp(0, 8, ease((f - 110) / 60)), 0)
        bpy.context.view_layer.update()
        trk('veh', f, (0, 0, VEH['base'].z - 0.8)); trk('head', f, tuple(VEH['head'].matrix_world @ Vector((0, 0, 0.75))))
        trk('tubes', f, tuple(VEH['tubes'][2].matrix_world.translation))
    UPD = upd


# ---------------------------------------------------------------- S06 laser beam riding
def sh_s06():
    global UPD
    W_ = desert(bushes=1000)
    launcher_pose(1.0)
    bpy.context.view_layer.update()
    M0 = tube_mouth(1); T = tank_c(); SP = sight_pos()
    beam = laser_beam(SP, T + Vector((0, 0, -0.3)), 0.025)
    msl = build_missile('M1')
    tr = Trail('tr1', 300, r0=0.5, r1=2.8, life=90.0, rise=0.012, dens=0.8)
    c = camera(30, (0.1, 8000))
    F0 = 1
    def pos(fr):
        u = clamp(0.06 + (fr - F0) / (NF - 1) * 0.86)
        p = SP.lerp(T, u); p.z += 0.9 * (1 - u) + 0.35
        return p
    def upd(f):
        t = (f - 1) / (NF - 1)
        p = pos(f); d = pos(f + 1) - p
        missile_set(msl, p, d, 1.0, f=f)
        k = eio(clamp((f - 120) / 110))
        off = Vector((lerp(0.9, 6.5, k), lerp(-3.2, -11, k), lerp(0.45, 2.2, k)))
        tgt = p.lerp(SP.lerp(T, 0.55), k * 0.55)
        look(c, p + off, tgt)
        c.data.lens = lerp(32, 30, k)
        setv('lasA', 0.85); setv('lasPh', f * 0.02)
        tr.update(f, pos, -20, NF)
        trk('msl', f, tuple(p)); trk('veh', f, tuple(SP)); trk('tank', f, tuple(T)); trk('beam', f, tuple(SP.lerp(T, 0.3)))
        trk('tail', f, tuple(p - d.normalized() * 0.6))
    UPD = upd


# ---------------------------------------------------------------- S07/S08 active protection system vs tandem salvo
def sh_s07(kind='S07'):
    global UPD
    TYL = 120.0
    W_ = desert(tank_y=TYL, bushes=900)
    launcher_pose(1.0)
    bpy.context.view_layer.update()
    SP = sight_pos(); T = tank_c(TYL)
    BL = (T - SP).length
    beam = laser_beam(SP, T + Vector((0, 0, -0.3)), 0.022)
    V = 3.0                                             # m / frame (slow motion)
    D_INT = 15.0                                        # intercept distance before tank
    if kind == 'S07':
        FI = 124; FH = None                             # boom on 'hawa mein hi rok deta hai'
    else:
        FI = 72; FH = 118                               # 'pehli' / 'doosri seedha andar'
    GAP = 22.0
    def on_beam(s_before):                              # point s metres before the tank on the beam
        u = 1 - s_before / BL
        p = SP.lerp(T + Vector((0, 0, -0.3)), u); p.z += 0.25
        return p, u
    def m1p(fr): return on_beam(D_INT + (FI - fr) * V)[0]
    def m2p(fr):
        if fr <= FI: return on_beam(D_INT + GAP + (FI - fr) * V)[0]
        u = clamp((fr - FI) / (FH - FI))
        return on_beam((D_INT + GAP) * (1 - u ** 1.3))[0]
    IP = m1p(FI)
    APS = T + Vector((-1.4, -1.2, 0.9))
    FL = FI - 10
    def ip(fr):
        u = clamp((fr - FL) / (FI - FL)); p = APS.lerp(IP, u); p.z += 1.0 * math.sin(math.pi * u); return p
    m1 = build_missile('M1'); t1 = Trail('tr1', 90, r0=0.45, r1=2.0, life=60.0, rise=0.012, dens=0.9)
    itc = build_missile('I1', 0.5); ti = Trail('tri', 14, r0=0.08, r1=0.7, life=30.0, rise=0.01, seed=9)
    ib = Boom('IB', IP + Vector((0, 0, -0.8)), 0.7, 5, 6, debris=14)
    if FH:
        m2 = build_missile('M2'); t2 = Trail('tr2', 90, r0=0.45, r1=2.0, life=60.0, rise=0.012, seed=7, dens=0.9)
        hb = Boom('HB', T + Vector((0, 0, -1.4)), 2.4)
    c = camera(22, (0.1, 8000))
    def show(m, on):
        for ch in m.children: ch.hide_render = not on
        if not on: bpy.data.objects[m['light']].data.energy = 0
    def fly(m, tr, fn, fend, f):
        p = fn(f); u = 1 - (T - p).length / BL
        on = f < fend and on_beam(0)[1] >= 0 and (SP - p).length > 1.0 and (p - SP).dot(T - SP) > 0
        show(m, on)
        if on: missile_set(m, p, fn(f + 1) - p, 1.0, f=f)
        f_emit0 = max(-200, f - 70)
        # emission start: frame where missile left the launcher
        fl0 = FI - (BL - (D_INT + GAP if fn is m2p else D_INT)) / V
        tr.update(f, fn, fl0, fend)
        return p
    def upd(f):
        t = (f - 1) / (NF - 1)
        p1 = fly(m1, t1, m1p, FI, f)
        if FH: p2 = fly(m2, t2, m2p, FH, f)
        on = FL <= f < FI; show(itc, on)
        if on: missile_set(itc, ip(f), ip(f + 0.5) - ip(f), 1.0, flen=0.9, f=f)
        ti.update(f, ip, FL, FI)
        ib.update(f, FI)
        if FH: hb.update(f, FH)
        mid = T.lerp(IP, 0.5)
        if kind == 'S07':
            loc = T + Vector((lerp(7.5, 6.5, t), lerp(13, 11, t), lerp(1.0, 0.8, t)))
            tg = IP + Vector((0, -22, -0.8))
            c.data.lens = 24
        else:
            mid = T.lerp(IP, 0.6)
            loc = mid + Vector((lerp(36, 32, t), lerp(-3, 0, t), lerp(0.8, 1.2, t)))
            tg = mid + Vector((0, 1, 0.6))
            c.data.lens = 25
        sh_ = shake(f, 0.10 * math.exp(-(f - FI) / 6.0), 2) if f >= FI else Vector()
        if FH and f >= FH: sh_ = sh_ + shake(f, 0.35 * math.exp(-(f - FH) / 8.0), 4)
        look(c, loc + sh_, tg)
        setv('lasA', 0.7); setv('lasPh', f * 0.02)
        trk('tank', f, tuple(T + Vector((0, 0, 1.0)))); trk('aps', f, tuple(APS)); trk('ip', f, tuple(IP))
        trk('m1', f, tuple(p1)); trk('beam', f, tuple(SP.lerp(T, 0.6)))
        if FH: trk('m2', f, tuple(p2))
    UPD = upd


def sh_s08():
    sh_s07('S08')


# ---------------------------------------------------------------- S05 range rings 4 km vs 8 km (aerial, compressed scale)
def ring_pts(R, n=400, h=3.0):
    return [(R * math.cos(math.tau * k / n), R * math.sin(math.tau * k / n), dune_h(R * math.cos(math.tau * k / n), R * math.sin(math.tau * k / n)) + h) for k in range(n)]


def disc_fill(name, R, mat, n=64, m=10, h=1.5):
    vs = [(0, 0, dune_h(0, 0) + h)]; fs = []
    for j in range(1, m + 1):
        r = R * j / m
        for i in range(n):
            a = math.tau * i / n; x, y = r * math.cos(a), r * math.sin(a); vs.append((x, y, dune_h(x, y) + h))
    for i in range(n): fs.append((0, 1 + i, 1 + (i + 1) % n))
    for j in range(1, m):
        for i in range(n):
            a = 1 + (j - 1) * n + i; b = 1 + (j - 1) * n + (i + 1) % n
            fs.append((a, b, b + n, a + n))
    me = bpy.data.meshes.new(name); me.from_pydata(vs, [], fs)
    ob = link(bpy.data.objects.new(name, me)); ob.data.materials.append(mat); ob.visible_shadow = False
    return ob


def sh_s05():
    global UPD
    W_ = desert(tank=False, bushes=2200, haze_k=0.0004)
    launcher_pose(1.0)
    R4, R8 = 250.0, 500.0                                # 4 km / 8 km (1:16 compressed)
    ga = glow_mat('ring_a', (1.0, 0.35, 0.08), 3.5, 'rA'); gb = glow_mat('ring_b', (0.15, 1.0, 0.35), 3.5, 'rB')
    fa = glow_mat('ring_fa', (1.0, 0.42, 0.12), 0.9, 'fA'); fb = glow_mat('ring_fb', (0.25, 1.0, 0.45), 0.9, 'fB')
    curve_obj('ring_4', ring_pts(R4, h=1.5), 1.4, ga, cyclic=True)
    curve_obj('ring_8', ring_pts(R8, h=1.5), 2.0, gb, cyclic=True)
    disc_fill('ring_d4', R4, fa, h=0.6); disc_fill('ring_d8', R8, fb, h=0.4)
    for o in bpy.data.objects:
        if o.name.startswith('ring_'): o.visible_shadow = False
    pv = glow_mat('ring_pv', (0.2, 1.0, 0.4), 6.0); pe = glow_mat('ring_pe', (1.0, 0.12, 0.08), 6.0)
    def pillar(x, y, mat, h=260.0, r=9.0):
        bpy.ops.mesh.primitive_cone_add(radius1=r, radius2=r * 0.25, depth=h, location=(x, y, dune_h(x, y) + h / 2), vertices=16)
        o = bpy.context.object; o.name = 'ring_pil'; o.data.materials.append(mat); o.visible_shadow = False; return o
    pillar(0, 0, pv, 70, 2.6)
    # enemy tanks just outside 4 km ring, inside 8 km ring
    tks = []
    for k, (a, r) in enumerate(((80, 340), (92, 375), (103, 355))):
        x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
        tr_, _ = build_tank((x, y, dune_h(x, y)), math.radians(a + 90 + 180), 1.0)
        tks.append(Vector((x, y, dune_h(x, y) + 2))); pillar(x, y, pe, 50, 2.0)
    c = camera(28, (1.0, 20000))
    F4 = 122; F8 = 174
    def upd(f):
        t = (f - 1) / (NF - 1)
        k = eio(clamp((f - 1) / 90))
        alt = lerp(22, 1050, k); back = lerp(30, 420, k)
        loc = Vector((math.sin(t * 0.4) * 60 * k, -back, alt))
        look(c, loc, Vector((0, lerp(0, 110, k), lerp(VEH['base'].z, 0, k))))
        a4 = ease((f - F4 + 6) / 14); a8 = ease((f - F8 + 6) / 14)
        setv('rA', a4); setv('fA', 0.18 * a4); setv('rB', a8); setv('fB', 0.14 * a8)
        trk('veh', f, (0, 0, VEH['base'].z)); trk('r4', f, (0, R4, dune_h(0, R4) + 1.5)); trk('r8', f, (0, R8, dune_h(0, R8) + 1.5))
        trk('r4e', f, (R4 * 0.707, -R4 * 0.707, 1.5)); trk('r8e', f, (R8 * 0.707, -R8 * 0.707, 1.5))
        for i, p in enumerate(tks): trk(f'tk{i}', f, tuple(p))
    UPD = upd


# ---------------------------------------------------------------- S09 x-ray loadout 4 + 8
def xray_mat():
    m, nt = mat_new('xray')
    lw = nt.new('ShaderNodeLayerWeight', i_Blend=0.25)
    e = nt.new('ShaderNodeEmission', i_Strength=1.6); e.inputs[0].default_value = (0.45, 0.75, 1.0, 1)
    tr = nt.new('ShaderNodeBsdfTransparent'); mx = nt.new('ShaderNodeMixShader')
    f2 = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.75, i_2=0.06); nt.l.new(lw.outputs['Facing'], f2.inputs[0])
    av = nt.new('ShaderNodeValue', name='xrA'); a = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(f2, a); nt.ln(av, a, 0, 1)
    nt.ln(a, mx, 0, 0); nt.ln(tr, mx, 0, 1); nt.ln(e, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    return m


def sh_s09():
    global UPD
    sky_world(30, 115, 0.5)
    sun_lamp(35, 135, 3.0, (1, 0.95, 0.9))
    build_vehicle((0, 0, 0), 0.0, True)
    launcher_pose(1.0)
    xm = xray_mat()
    for o in VEH['objs']:
        if o.type == 'MESH':
            for i in range(len(o.data.materials)): o.data.materials[i] = xm
            if 'wheel' in o.name or 'axle' in o.name or 'shock' in o.name or 'underside' in o.name: pass
    # reload canisters inside rear cabin: 2 rows x 4
    gm = principled_mat('glowm_can', (0.15, 0.17, 0.08), 0.5, emit=(0.4, 1.0, 0.3), es=0.0)
    cans = []
    yb = VEH['yrear']
    for row in range(2):
        for k in range(4):
            bpy.ops.mesh.primitive_cylinder_add(radius=0.088, depth=1.21, location=(-0.45 + k * 0.3, yb + 1.25, 1.35 + row * 0.24), rotation=(math.pi / 2, 0, 0), vertices=24)
            cn = bpy.context.object; cn.data.materials.append(gm); cans.append(cn)
    tm = principled_mat('glowm_tube', (0.15, 0.17, 0.08), 0.5, emit=(1.0, 0.7, 0.2), es=0.0)
    for tu in VEH['tubes']: tu.data.materials[0] = tm
    c = camera(30, (0.1, 500))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        a = math.radians(lerp(205, 240, t)); R_ = lerp(11.0, 9.5, t)
        look(c, Vector((R_ * math.cos(a), R_ * math.sin(a), lerp(4.2, 3.6, t))), Vector((0, -0.6, 1.9)))
        setv('xrA', ease(f / 8))
        e1 = ease((f - 6) / 12); e2 = ease((f - 40) / 14)
        tm.node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value = 4.0 * e1
        gm.node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value = 3.5 * e2
        bpy.context.view_layer.update()
        trk('tubes', f, tuple(VEH['head'].matrix_world @ Vector((0.52, 0.1, 0.6))))
        trk('cans', f, (0.45, yb + 1.25, 1.75))
    UPD = upd


# ---------------------------------------------------------------- S10 night thermal (white-hot) on a moving tank
def sh_s10():
    global UPD
    TYL = 300.0
    W_ = desert(tank_y=TYL, bushes=1100, haze_k=0.0005)
    launcher_pose(1.0)
    thermal_mode((W_['tank'],), 0.07)
    T0 = tank_c(TYL)
    c = camera(700, (1.0, 8000))
    tk = W_['tank']; base_loc = tk.location.copy()
    def upd(f):
        t = (f - 1) / (NF - 1)
        tk.location = base_loc + Vector((lerp(-8, 6, t), 0, 0))
        bpy.context.view_layer.update()
        T = tank_c(TYL) + Vector((lerp(-8, 6, t), 0, 0))
        look(c, sight_pos() + Vector((0, 0.3, 0)), T + Vector((0, 0, -0.2)))
        trk('tank', f, tuple(T))
    UPD = upd


# ---------------------------------------------------------------- S11 shoot & scoot (drive off, mast down, dust)
def sh_s11():
    global UPD
    W_ = desert(tank=False, bushes=1000)
    root = W_['veh']
    dust = Trail('dust', 60, col=(0.62, 0.48, 0.34), dens=1.6, r0=0.6, r1=3.2, life=55.0, rise=0.03, seed=3)
    c = camera(28, (0.1, 8000))
    z0 = root.location.z
    def vpos(fr):
        u = max(0.0, fr - 6) / 25.0
        d = 0.5 * 4.0 * min(u, 2.2) ** 2 + max(0.0, u - 2.2) * 4.0 * 2.2
        a = math.radians(-18 * clamp(u / 2.0))
        return Vector((d * math.sin(-a) * 0.6, d, z0)), a
    def upd(f):
        p, a = vpos(f)
        root.location = p; root.rotation_euler = (0, 0, math.pi + a)
        launcher_pose(1 - ease((f - 2) / 30))
        bpy.context.view_layer.update()
        rear = lambda fr: vpos(fr)[0] + Vector((0, -3.0, 0.6))
        dust.update(f, rear, 6, NF)
        look(c, Vector((7.5, -6.0, z0 + 1.0)), p + Vector((0, 1.5, 1.4)))
        trk('veh', f, tuple(p + Vector((0, 0, 3.2))))
    UPD = upd


# ---------------------------------------------------------------- S12 Kornet missile cutaway (transparent bg)
def sh_s12():
    global UPD
    sky_world(35, 135, 0.6)
    sun_lamp(40, 150, 3.5, (1, 0.96, 0.9))
    bpy.ops.object.light_add(type='AREA', location=(0, -3, 2)); fl = bpy.context.object; fl.data.energy = 120; fl.data.size = 3
    fl.rotation_euler = (math.radians(60), 0, 0)
    root = bpy.data.objects.new('CUT', None); link(root)
    L = 1.2; r = 0.076
    shell = missile_mat()
    def part(o, mat):
        o.data.materials.append(mat); o.parent = root; return o
    # outer shell as half cylinder (open towards camera -Y)
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=L * 0.82, location=(0, 0, 0), rotation=(0, math.pi / 2, 0), vertices=48)
    sh = part(bpy.context.object, shell)
    sd = sh.modifiers.new('sd', 'SOLIDIFY'); sd.thickness = 0.006
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, -0.2, 0)); cutter = bpy.context.object; cutter.scale = (0.4, 0.4, 3); cutter.hide_render = True
    bo = sh.modifiers.new('bo', 'BOOLEAN'); bo.object = cutter; bo.operation = 'DIFFERENCE'
    bpy.ops.mesh.primitive_cone_add(radius1=r, radius2=0.012, depth=0.22, location=(L * 0.41 + 0.11, 0, 0), rotation=(0, math.pi / 2, 0), vertices=48)
    nose = part(bpy.context.object, shell); bo2 = nose.modifiers.new('bo', 'BOOLEAN'); bo2.object = cutter; bo2.operation = 'DIFFERENCE'
    cu = principled_mat('copper', (0.9, 0.45, 0.25), 0.25, metal=1.0)
    ex = principled_mat('expl', (0.85, 0.75, 0.3), 0.6)
    mot = principled_mat('motor', (0.08, 0.08, 0.09), 0.5, metal=0.4)
    pcb = principled_mat('pcb', (0.05, 0.3, 0.12), 0.4)
    # precursor charge (front)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.035, depth=0.09, location=(L * 0.43, 0, 0), rotation=(0, math.pi / 2, 0), vertices=24); part(bpy.context.object, ex)
    bpy.ops.mesh.primitive_cone_add(radius1=0.034, radius2=0.0, depth=0.05, location=(L * 0.49, 0, 0), rotation=(0, -math.pi / 2, 0), vertices=24); part(bpy.context.object, cu)
    # main charge
    bpy.ops.mesh.primitive_cylinder_add(radius=r - 0.008, depth=0.24, location=(L * 0.2, 0, 0), rotation=(0, math.pi / 2, 0), vertices=32); part(bpy.context.object, ex)
    bpy.ops.mesh.primitive_cone_add(radius1=r - 0.01, radius2=0.0, depth=0.16, location=(L * 0.3, 0, 0), rotation=(0, -math.pi / 2, 0), vertices=32); part(bpy.context.object, cu)
    # motor
    bpy.ops.mesh.primitive_cylinder_add(radius=r - 0.012, depth=0.36, location=(-L * 0.08, 0, 0), rotation=(0, math.pi / 2, 0), vertices=32); part(bpy.context.object, mot)
    # guidance + laser receiver (tail)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(-L * 0.32, 0, 0)); g = part(bpy.context.object, pcb); g.scale = (0.12, 0.09, 0.1)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.035, depth=0.03, location=(-L * 0.41, 0, 0), rotation=(0, math.pi / 2, 0), vertices=24)
    part(bpy.context.object, principled_mat('glass_rx', (0.1, 0.4, 0.9), 0.05, emit=(0.2, 0.6, 1.0), es=2.0))
    for k in range(4):
        a = k * math.pi / 2 + math.pi / 4
        bpy.ops.mesh.primitive_cube_add(size=1, location=(-L * 0.36, math.cos(a) * (r + 0.11), math.sin(a) * (r + 0.11)), rotation=(a, 0, 0))
        f_ = part(bpy.context.object, shell); f_.scale = (0.14, 0.13, 0.008)
    root.scale = (1.0, 1.0, 1.0)
    c = camera(55, (0.01, 100))
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        root.rotation_euler = Euler((0, -math.pi / 2, 0)); root.rotation_euler.rotate(Euler((0, 0, math.radians(lerp(-35, 35, t)))))
        look(c, Vector((lerp(0.35, 0.2, t), lerp(-2.6, -2.3, t), lerp(0.25, 0.1, t))), Vector((0, 0, lerp(0.06, 0.02, t))))
        bpy.context.view_layer.update()
        for nm, p in (('prec', (L * 0.46, 0, 0)), ('main', (L * 0.27, 0, 0)), ('motor', (-L * 0.08, 0, 0)), ('rx', (-L * 0.41, 0, 0)), ('nose', (L * 0.52, 0, 0))):
            trk(nm, f, tuple(root.matrix_world @ Vector(p)))
    UPD = upd


# ---------------------------------------------------------------- S13 CTA hero silhouette
def sh_s13():
    global UPD
    W_ = desert(1.6, 70.0, 0.75, 6.0, tank=False, bushes=900)
    SKY['node'].sun_disc = True; SKY['node'].sun_intensity = 0.08; SKY['node'].sun_size = math.radians(2.2)
    launcher_pose(1.0, -12, 4)
    c = camera(45, (0.1, 8000))
    sd = sun_dir_vec(1.6, 70.0)
    def upd(f):
        t = eio((f - 1) / (NF - 1))
        tgt = Vector((0, 0, VEH['base'].z - 0.6))
        back = Vector((-sd.x, -sd.y, 0)).normalized()
        side = Vector((-back.y, back.x, 0))
        loc = tgt + back * lerp(17, 14, t) + side * lerp(-3.0, -1.5, t) + Vector((0, 0, lerp(-1.2, -1.0, t)))
        look(c, loc, tgt + Vector((0, 0, lerp(0.6, 0.9, t))))
        trk('veh', f, tuple(tgt + Vector((0, 0, 1.5))))
    UPD = upd

# ======================================================================= build + render
BUILD = {k: globals()['sh_' + k.lower()] for k in SHOTS if ('sh_' + k.lower()) in globals()}
BUILD[SID]()
S.frame_start, S.frame_end = 1, NF
EXT = 'jpg'
if SID in TRANSP:
    S.render.film_transparent = True
    S.render.image_settings.file_format = 'WEBP'; S.render.image_settings.color_mode = 'RGBA'; S.render.image_settings.quality = 94
    EXT = 'webp'
if os.environ.get('NOEMS'):
    pass
for m in bpy.data.materials:
    try: m.cycles.emission_sampling = 'NONE' if ((m.name.startswith(NOEMIS) or m.name.startswith(('sand', 'bush', 'olive', 'tankm', 'veh_', 'launch_', 'glass_')))) else m.cycles.emission_sampling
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
