"""reel51 polymer notes - Blender 4.2 Cycles shots.
usage: blender -b -P pl52.py -- SID still|anim|track RES SPP [frame]
env: ASSETS OUT FR0 FR1 LOWMEM"""
import bpy, sys, os, math, json, random
import numpy as np
from mathutils import Vector, Matrix, Euler
from bpy_extras.object_utils import world_to_camera_view

A = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = A[0], A[1], float(A[2]), int(A[3])
STILL_F = int(A[4]) if len(A) > 4 else 1
HERE = os.path.dirname(os.path.abspath(__file__))
AS = os.environ.get('ASSETS', os.path.join(HERE, 'assets'))
GEN = AS + '/gen'
OUT = os.environ.get('OUT', os.path.join(HERE, 'frames', SID))
LOW = bool(os.environ.get('LOWMEM'))
FPS = 25
SHOTS = {'S01': (0, 130), 'S02': (130, 270), 'S03': (270, 372), 'S04': (372, 436), 'S05': (436, 520),
         'S06': (520, 614), 'S07': (614, 700), 'S08': (700, 766), 'S09': (766, 828), 'S10': (828, 895),
         'S11': (895, 936), 'S12': (936, 1112), 'S13': (1112, 1186), 'S14': (1186, 1330), 'S15': (1330, 1440),
         'S16': (1440, 1600)}
G0, G1 = SHOTS[SID]
N = G1 - G0
random.seed(51); np.random.seed(51)
TRACK = {}


def smooth(u):
    u = np.clip(u, 0.0, 1.0); return u * u * (3 - 2 * u)


def ss(a, b, x): return float(smooth((x - a) / (b - a)))


def nrm(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True); return v / np.maximum(n, 1e-9)


# ------------------------------------------------------------------ scene basics
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'
    sc.cycles.feature_set = 'EXPERIMENTAL'
    sc.cycles.samples = SPP; sc.cycles.use_denoising = True; sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.03
    sc.cycles.max_bounces = 8; sc.cycles.diffuse_bounces = 2; sc.cycles.glossy_bounces = 2
    sc.cycles.transmission_bounces = 8; sc.cycles.transparent_max_bounces = 8; sc.cycles.volume_bounces = 0
    sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False
    sc.cycles.sample_clamp_indirect = 4.0
    sc.cycles.dicing_rate = 1.5; sc.cycles.offscreen_dicing_scale = 6
    sc.render.resolution_x = 1080; sc.render.resolution_y = 1920
    sc.render.resolution_percentage = int(RES * 100)
    sc.render.fps = FPS; sc.frame_start = 1; sc.frame_end = N
    sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = 0.5
    sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'
    sc.render.image_settings.file_format = 'JPEG'; sc.render.image_settings.quality = 93
    w = bpy.data.worlds.new('W'); sc.world = w; w.use_nodes = True
    if LOW:
        sc.render.use_simplify = True; sc.cycles.texture_limit_render = '1024'; sc.cycles.dicing_rate = 3.0
    return sc


def link(ob):
    bpy.context.scene.collection.objects.link(ob); return ob


class NB:
    def __init__(self, name):
        self.m = bpy.data.materials.new(name); self.m.use_nodes = True
        self.nt = self.m.node_tree; self.nt.nodes.clear()
        self.out = self.n('ShaderNodeOutputMaterial')

    def n(self, t, **kw):
        nd = self.nt.nodes.new(t)
        for k, v in kw.items():
            if k.startswith('i_'): nd.inputs[k[2:].replace('_', ' ')].default_value = v
            else: setattr(nd, k, v)
        return nd

    def l(self, a, b): self.nt.links.new(a, b)

    def math(self, op, a, b=None, clamp=False):
        nd = self.n('ShaderNodeMath', operation=op, use_clamp=clamp)
        for i, x in enumerate((a, b)):
            if x is None: continue
            if isinstance(x, (int, float)): nd.inputs[i].default_value = x
            else: self.l(x, nd.inputs[i])
        return nd.outputs[0]

    def mix(self, fac, a, b):
        nd = self.n('ShaderNodeMix', data_type='RGBA', blend_type='MIX')
        for sock, x in ((nd.inputs[0], fac), (nd.inputs[6], a), (nd.inputs[7], b)):
            if isinstance(x, (int, float)): sock.default_value = x
            elif isinstance(x, tuple): sock.default_value = (*x, 1) if len(x) == 3 else x
            else: self.l(x, sock)
        return nd.outputs[2]


def set_disp_method(m, meth='BOTH'):
    for tgt in (m, getattr(m, 'cycles', None)):
        try: tgt.displacement_method = meth; return
        except Exception: pass


def mat_simple(name, col, rough=0.5, metal=0.0, emis=None, es=0.0, coat=0.0):
    b = NB(name); p = b.n('ShaderNodeBsdfPrincipled')
    p.inputs['Base Color'].default_value = (*col, 1); p.inputs['Roughness'].default_value = rough
    p.inputs['Metallic'].default_value = metal; p.inputs['Coat Weight'].default_value = coat
    if emis:
        p.inputs['Emission Color'].default_value = (*emis, 1); p.inputs['Emission Strength'].default_value = es
    b.l(p.outputs[0], b.out.inputs[0]); return b.m


def img(path, non_color=False):
    im = bpy.data.images.load(path, check_existing=True)
    if non_color: im.colorspace_settings.name = 'Non-Color'
    return im


def mat_pbr_tex(name, folder, scale=1.0, disp=0.0, mid=0.5, coord='OBJECT', tint=None, rough_mul=1.0):
    b = NB(name); p = b.n('ShaderNodeBsdfPrincipled')
    tc = b.n('ShaderNodeTexCoord'); mp = b.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (scale, scale, scale)
    b.l(tc.outputs['Object' if coord == 'OBJECT' else 'UV'], mp.inputs[0])
    d = b.n('ShaderNodeTexImage', image=img(f'{folder}/diff.jpg')); b.l(mp.outputs[0], d.inputs[0])
    col = d.outputs[0]
    if tint: col = b.mix(1.0, col, tint) if False else col
    b.l(col, p.inputs['Base Color'])
    if os.path.exists(f'{folder}/rough.jpg'):
        r = b.n('ShaderNodeTexImage', image=img(f'{folder}/rough.jpg', True)); b.l(mp.outputs[0], r.inputs[0])
        b.l(b.math('MULTIPLY', r.outputs[0], rough_mul, True), p.inputs['Roughness'])
    if os.path.exists(f'{folder}/nor.jpg'):
        nn = b.n('ShaderNodeTexImage', image=img(f'{folder}/nor.jpg', True)); b.l(mp.outputs[0], nn.inputs[0])
        nm = b.n('ShaderNodeNormalMap'); b.l(nn.outputs[0], nm.inputs['Color']); b.l(nm.outputs[0], p.inputs['Normal'])
    if disp and os.path.exists(f'{folder}/disp.png'):
        dd = b.n('ShaderNodeTexImage', image=img(f'{folder}/disp.png', True)); b.l(mp.outputs[0], dd.inputs[0])
        dn = b.n('ShaderNodeDisplacement'); dn.inputs['Midlevel'].default_value = mid; dn.inputs['Scale'].default_value = disp
        b.l(dd.outputs[0], dn.inputs['Height']); b.l(dn.outputs[0], b.out.inputs['Displacement'])
        set_disp_method(b.m)
    b.l(p.outputs[0], b.out.inputs[0]); return b.m


_GL = {}
def import_piece(model, piece, loc=(0, 0, 0), rot=(0, 0, 0), scale=1.0):
    """import one named object of a Poly Haven pack, reset its pack offset"""
    if model not in _GL:
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=f'{AS}/models/{model}/scene.gltf')
        new = [o for o in bpy.data.objects if o not in before]
        for o in new:
            for c in o.users_collection: c.objects.unlink(o)
        _GL[model] = {o.name: o for o in new}
    src = _GL[model][piece]
    o = src.copy(); o.parent = None
    link(o)
    o.location = loc; o.rotation_euler = rot; o.scale = (scale,) * 3
    return o


def world_hdri(path, strength=1.0, rot=0.0, bg_strength=None):
    w = bpy.context.scene.world; nt = w.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld')
    tc = nt.nodes.new('ShaderNodeTexCoord'); mp = nt.nodes.new('ShaderNodeMapping'); mp.inputs['Rotation'].default_value = (0, 0, rot)
    env = nt.nodes.new('ShaderNodeTexEnvironment'); env.image = img(path)
    nt.links.new(tc.outputs['Generated'], mp.inputs[0]); nt.links.new(mp.outputs[0], env.inputs[0])
    bg = nt.nodes.new('ShaderNodeBackground'); bg.inputs[1].default_value = strength
    nt.links.new(env.outputs[0], bg.inputs[0])
    if bg_strength is None:
        nt.links.new(bg.outputs[0], out.inputs[0])
    else:
        bg2 = nt.nodes.new('ShaderNodeBackground'); bg2.inputs[1].default_value = bg_strength
        nt.links.new(env.outputs[0], bg2.inputs[0])
        lp = nt.nodes.new('ShaderNodeLightPath'); mx = nt.nodes.new('ShaderNodeMixShader')
        nt.links.new(lp.outputs['Is Camera Ray'], mx.inputs[0]); nt.links.new(bg.outputs[0], mx.inputs[1]); nt.links.new(bg2.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs[0])


def sun(rot, strength=3.0, angle=1.5, col=(1.0, 0.95, 0.85)):
    ld = bpy.data.lights.new('Sun', 'SUN'); ld.energy = strength; ld.angle = math.radians(angle); ld.color = col
    o = link(bpy.data.objects.new('Sun', ld)); o.rotation_euler = [math.radians(a) for a in rot]; return o


def area(loc, rot, size, energy, col=(1, 1, 1), shape='RECTANGLE', sy=None):
    ld = bpy.data.lights.new('Area', 'AREA'); ld.energy = energy; ld.color = col; ld.shape = shape
    ld.size = size; ld.size_y = sy or size
    o = link(bpy.data.objects.new('Area', ld)); o.location = loc; o.rotation_euler = [math.radians(a) for a in rot]; return o


# ------------------------------------------------------------------ camera
class Cam:
    def __init__(self, lens=60, fstop=2.8):
        cd = bpy.data.cameras.new('Cam'); cd.lens = lens; cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = 36.0
        cd.clip_start = 0.002; cd.clip_end = 500
        cd.dof.use_dof = fstop is not None
        if fstop: cd.dof.aperture_fstop = fstop
        self.ob = link(bpy.data.objects.new('Cam', cd)); bpy.context.scene.camera = self.ob
        self.cd = cd

    def set(self, loc, tgt, roll=0.0, lens=None, focus=None):
        loc = Vector(loc); tgt = Vector(tgt)
        d = (tgt - loc).normalized()
        q = d.to_track_quat('-Z', 'Y')
        self.ob.matrix_world = Matrix.Translation(loc) @ (q.to_matrix().to_4x4() @ Matrix.Rotation(roll, 4, 'Z'))
        if lens: self.cd.lens = lens
        self.cd.dof.focus_distance = focus if focus else (tgt - loc).length



# ================================================================== reel51 additions
def T_(f): return (f - 1) / FPS
UPD = []
NOTE_DIM = {'20': (0.129, 0.063), '10': (0.123, 0.063)}


def attr(b, name):
    a = b.n('ShaderNodeAttribute', attribute_type='OBJECT', attribute_name=f'["{name}"]'); return a.outputs['Fac']


_NM = {}
def note_mat(den, polymer=True):
    key = f'{"poly" if polymer else "paper"}{den}'
    if key in _NM: return _NM[key]
    b = NB('N_' + key)
    tc = b.n('ShaderNodeTexCoord')
    ct = b.n('ShaderNodeTexImage', image=img(f'{GEN}/note_{key}.png')); b.l(tc.outputs['UV'], ct.inputs[0])
    mk = b.n('ShaderNodeTexImage', image=img(f'{GEN}/mask_{key}.png', True)); b.l(tc.outputs['UV'], mk.inputs[0])
    sep = b.n('ShaderNodeSeparateColor'); b.l(mk.outputs[0], sep.inputs[0])
    crease, cu, heat = attr(b, 'crease'), attr(b, 'cu'), attr(b, 'heat')
    sx = b.n('ShaderNodeSeparateXYZ'); b.l(tc.outputs['UV'], sx.inputs[0])
    d = b.math('SUBTRACT', sx.outputs[0], cu); d = b.math('DIVIDE', d, 0.004); d = b.math('MULTIPLY', d, d)
    d = b.math('MULTIPLY', d, -1.0); e = b.math('EXPONENT', d); ridge = b.math('MULTIPLY', e, crease)
    nz = b.n('ShaderNodeTexNoise', i_Scale=900.0 if not polymer else 260.0, i_Detail=6.0); b.l(tc.outputs['Object'], nz.inputs['Vector'])
    nz2 = b.n('ShaderNodeTexNoise', i_Scale=60.0, i_Detail=4.0); b.l(tc.outputs['Object'], nz2.inputs['Vector'])
    h = b.math('ADD', ridge, b.math('MULTIPLY', sep.outputs[2], 0.35))
    h = b.math('ADD', h, b.math('MULTIPLY', nz.outputs['Fac'], 0.12 if not polymer else 0.03))
    h = b.math('ADD', h, b.math('MULTIPLY', b.math('MULTIPLY', nz2.outputs['Fac'], 0.35 if not polymer else 0.05), b.math('ADD', heat, 0.3 if not polymer else 0.0)))
    bump = b.n('ShaderNodeBump', i_Strength=1.0, i_Distance=0.0004); b.l(h, bump.inputs['Height'])
    pr = b.n('ShaderNodeBsdfPrincipled')
    burnt = b.n('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY')
    b.l(heat, burnt.inputs[0]); b.l(ct.outputs[0], burnt.inputs[6]); burnt.inputs[7].default_value = (0.62, 0.55, 0.45, 1)
    b.l(burnt.outputs[2], pr.inputs['Base Color']); b.l(bump.outputs[0], pr.inputs['Normal'])
    if polymer:
        pr.inputs['Roughness'].default_value = 0.36; pr.inputs['Coat Weight'].default_value = 0.15
        pr.inputs['Coat Roughness'].default_value = 0.12
    else:
        pr.inputs['Roughness'].default_value = 0.82; pr.inputs['Sheen Weight'].default_value = 0.3
        b.l(pr.outputs[0], b.out.inputs[0]); b.m.cycles.displacement_method = 'BUMP'
        _NM[key] = b.m; return b.m
    # foil hologram
    fo = b.n('ShaderNodeBsdfPrincipled', i_Metallic=1.0, i_Roughness=0.16)
    fo.inputs['Base Color'].default_value = (0.92, 0.92, 0.95, 1)
    wv = b.n('ShaderNodeTexWave', wave_type='RINGS', i_Scale=14.0, i_Distortion=3.0, i_Detail=3.0); b.l(tc.outputs['Object'], wv.inputs['Vector'])
    try:
        b.l(b.math('ADD', b.math('MULTIPLY', wv.outputs['Fac'], 520.0), 280.0), fo.inputs['Thin Film Thickness'])
        fo.inputs['Thin Film IOR'].default_value = 1.6
    except Exception:
        pass
    wv2 = b.n('ShaderNodeTexWave', wave_type='BANDS', i_Scale=500.0); b.l(tc.outputs['Object'], wv2.inputs['Vector'])
    fb = b.n('ShaderNodeBump', i_Strength=0.35, i_Distance=0.0002); b.l(wv2.outputs['Fac'], fb.inputs['Height']); b.l(bump.outputs[0], fb.inputs['Normal'])
    b.l(fb.outputs[0], fo.inputs['Normal'])
    # clear window: transparent + glossy, frosts with heat
    tr = b.n('ShaderNodeBsdfTransparent'); tr.inputs[0].default_value = (0.96, 0.975, 0.975, 1)
    gl = b.n('ShaderNodeBsdfGlossy', i_Roughness=0.03); b.l(bump.outputs[0], gl.inputs['Normal'])
    lw = b.n('ShaderNodeLayerWeight', i_Blend=0.12)
    m0 = b.n('ShaderNodeMixShader'); b.l(lw.outputs['Fresnel'], m0.inputs[0]); b.l(tr.outputs[0], m0.inputs[1]); b.l(gl.outputs[0], m0.inputs[2])
    fr = b.n('ShaderNodeBsdfDiffuse'); fr.inputs[0].default_value = (0.85, 0.85, 0.82, 1)
    mf = b.n('ShaderNodeMixShader'); b.l(b.math('MULTIPLY', heat, 0.75), mf.inputs[0]); b.l(m0.outputs[0], mf.inputs[1]); b.l(fr.outputs[0], mf.inputs[2])
    m1 = b.n('ShaderNodeMixShader'); b.l(sep.outputs[1], m1.inputs[0]); b.l(pr.outputs[0], m1.inputs[1]); b.l(fo.outputs[0], m1.inputs[2])
    m2 = b.n('ShaderNodeMixShader'); b.l(sep.outputs[0], m2.inputs[0]); b.l(m1.outputs[0], m2.inputs[1]); b.l(mf.outputs[0], m2.inputs[2])
    b.l(m2.outputs[0], b.out.inputs[0])
    b.m.cycles.displacement_method = 'BUMP'
    _NM[key] = b.m; return b.m


_GRID = {}
def grid(W, H, nx, ny, xt=None):
    xs = np.linspace(-W / 2, W / 2, nx + 1); ys = np.linspace(-H / 2, H / 2, ny + 1)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    U = np.stack([(X.ravel() + W / 2) / W, (Y.ravel() + H / 2) / H], 1)
    nv = len(P); faces = []
    rng = np.random.RandomState(7)
    jag = np.cumsum(rng.uniform(-1, 1, ny + 1)) * 0.0006
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i; f = (a, a + 1, a + 2 + nx, a + 1 + nx)
            if xt is not None and (xs[i] + xs[i + 1]) / 2 > xt + jag[j]: f = tuple(v + nv for v in f)
            faces.append(f)
    if xt is not None:
        P = np.concatenate([P, P]); U = np.concatenate([U, U])
    return P, U, faces


class Note:
    def __init__(self, den='20', polymer=True, nx=120, ny=60, name='Note', xt=None, mesh=None, thick=None):
        self.W, self.H = NOTE_DIM[den]; self.den = den; self.xt = xt
        if mesh is None:
            P, U, faces = grid(self.W, self.H, nx, ny, xt)
            me = bpy.data.meshes.new(name); me.from_pydata(P.tolist(), [], faces); me.update()
            uvl = me.uv_layers.new(name='UV')
            li = np.zeros(len(me.loops), np.int64); me.loops.foreach_get('vertex_index', li)
            uvl.data.foreach_set('uv', U[li].ravel())
            me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
            me.materials.append(note_mat(den, polymer))
            self.P0 = P.copy(); self.nv1 = len(P) // (2 if xt is not None else 1)
        else:
            me = mesh; self.P0 = None
        self.me = me
        self.ob = link(bpy.data.objects.new(name, me))
        self.ob['crease'] = 0.0; self.ob['cu'] = 0.5; self.ob['heat'] = 0.0
        sm = self.ob.modifiers.new('S', 'SOLIDIFY'); sm.thickness = thick or (0.00012 if polymer else 0.0001); sm.offset = 0.0
        sm.use_even_offset = True

    def set(self, P):
        self.me.vertices.foreach_set('co', np.asarray(P, np.float32).ravel()); self.me.update()

    def place(self, loc, rot=(0, 0, 0)):
        self.ob.location = loc; self.ob.rotation_euler = rot


def fold(P, xc, ang, r=0.0007, sign=1.0):
    """bend the part x>xc up and over about a line parallel to Y (bend radius r)"""
    P = P.copy(); s = P[:, 0] - xc; m = s > 0
    if abs(ang) < 1e-5: return P
    L = r * ang
    sa = s[m]; inarc = sa < L
    phi = np.where(inarc, sa / r, ang)
    x = np.where(inarc, xc + r * np.sin(phi), xc + r * math.sin(ang) + (sa - L) * math.cos(ang))
    z = np.where(inarc, r * (1 - np.cos(phi)), r * (1 - math.cos(ang)) + (sa - L) * math.sin(ang))
    P[m, 0] = x; P[m, 2] = P[m, 2] + sign * z
    return P


def ridge(P, xc, amt, w=0.0009, h=0.00035):
    P = P.copy(); P[:, 2] += amt * h * np.exp(-((P[:, 0] - xc) / w) ** 2); return P


def heat_warp(P, h, W, H, seed=3):
    rng = np.random.RandomState(seed); P = P.copy()
    x, y = P[:, 0], P[:, 1]
    sx = 1 - 0.32 * h; sy = 1 - 0.24 * h
    z = np.zeros_like(x)
    for k in range(6):
        fx, fy, ph = rng.uniform(40, 160), rng.uniform(40, 160), rng.uniform(0, 6.28)
        z += np.sin(fx * x + ph) * np.sin(fy * y + ph * 1.3) * rng.uniform(0.6, 1.0)
    curl = (np.abs(x) / (W / 2)) ** 2 * 0.016 + (np.abs(y) / (H / 2)) ** 2 * 0.006
    P[:, 0] = x * sx * (1 - 0.06 * h * np.abs(y) / H); P[:, 1] = y * sy
    P[:, 2] += h * (0.0022 * z + curl * (0.6 + 0.4 * h)) + h ** 2 * 0.004 * np.sin(x * 60 + y * 30)
    return P


def flutter(P, t, amp=0.0025, k=55.0, w=3.0, ph=0.0):
    P = P.copy(); P[:, 2] += amp * np.sin(k * P[:, 0] - w * t + ph) * (0.6 + 0.4 * np.cos(k * 0.7 * P[:, 1] + ph))
    return P


def flat_note_mesh(den, polymer=True):
    n = Note(den, polymer, nx=24, ny=12, name=f'flat{den}{polymer}')
    me = n.me; bpy.data.objects.remove(n.ob); return me


def import_whole(model, loc=(0, 0, 0), rot=(0, 0, 0), scale=1.0, hide=()):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f'{AS}/models/{model}/scene.gltf')
    new = [o for o in bpy.data.objects if o not in before]
    root = link(bpy.data.objects.new(model + '_root', None))
    for o in new:
        if o.parent is None: o.parent = root
        if any(h in o.name for h in hide): o.hide_render = True
    root.location = loc; root.rotation_euler = rot; root.scale = (scale,) * 3
    return root, new


def box(name, size, loc, mat, bevel=0.0, seg=3, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    o = bpy.context.active_object; o.name = name; o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        m = o.modifiers.new('B', 'BEVEL'); m.width = bevel; m.segments = seg; m.limit_method = 'ANGLE'
    o.data.materials.append(mat)
    for p in o.data.polygons: p.use_smooth = True
    try: o.data.shade_smooth()
    except Exception: pass
    return o


def cyl(name, r, h, loc, mat, rot=(0, 0, 0), v=32):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=h, location=loc, rotation=rot, vertices=v)
    o = bpy.context.active_object; o.name = name; o.data.materials.append(mat)
    for p in o.data.polygons: p.use_smooth = True
    return o


def mat_emis_img(name, path, strength=1.5, gloss=True):
    b = NB(name); t = b.n('ShaderNodeTexImage', image=img(path))
    em = b.n('ShaderNodeEmission', i_Strength=strength); b.l(t.outputs[0], em.inputs[0])
    if gloss:
        g = b.n('ShaderNodeBsdfGlossy', i_Roughness=0.05); g.inputs[0].default_value = (0.04, 0.04, 0.04, 1)
        lw = b.n('ShaderNodeLayerWeight', i_Blend=0.08)
        ad = b.n('ShaderNodeAddShader'); mx = b.n('ShaderNodeMixShader')
        b.l(lw.outputs['Fresnel'], mx.inputs[0]); b.l(em.outputs[0], mx.inputs[1]); b.l(g.outputs[0], mx.inputs[2])
        b.l(mx.outputs[0], b.out.inputs[0])
    else:
        b.l(em.outputs[0], b.out.inputs[0])
    b.m['tex'] = t.name
    return b.m, t


# ------------------------------------------------------------------ environments
def bokeh_props(dist=0.85, side=1):
    try:
        root, _ = import_whole('potted_plant_02', (0.30 * side, dist + 0.25, 0.0), (0, 0, 0.6), 1.0)
    except Exception as e: print('prop fail', e)
    try:
        pl = bpy.data.lights.new('LampBulb', 'POINT'); pl.energy = 6; pl.color = (1.0, 0.75, 0.45); pl.shadow_soft_size = 0.02
        o = link(bpy.data.objects.new('LampBulb', pl)); o.location = (-0.32 * side, dist + 0.10, 0.55)
    except Exception as e: print('prop fail', e)
    try:
        import_whole('binder_notebook', (0.16 * side, dist - 0.05, 0.0), (0, 0, 0.3), 1.0)
    except Exception as e: print('prop fail', e)


def table(hdri='brown_photostudio_02', strength=0.45, rot=0.0, tex='wood_table_001', scale=1.4, props=True, bg=None):
    world_hdri(f'{AS}/hdri/{hdri}.hdr', strength, rot, bg)
    bpy.ops.mesh.primitive_plane_add(size=2.4); pl = bpy.context.active_object; pl.name = 'Table'
    pl.data.materials.append(mat_pbr_tex('Tab', f'{AS}/tex/{tex}', scale=scale, coord='OBJECT', rough_mul=1.15))
    if props: bokeh_props()
    return pl


def studio_dark():
    world_hdri(f'{AS}/hdri/studio_small_09.hdr', 0.25, 0.0, 0.0)
    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0, 0.9, 0), rotation=(math.radians(90), 0, 0))
    bd = bpy.context.active_object
    b = NB('Backdrop'); tc = b.n('ShaderNodeTexCoord'); gr = b.n('ShaderNodeTexGradient', gradient_type='SPHERICAL')
    mp = b.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1.2, 1.2, 1.2)
    b.l(tc.outputs['Object'], mp.inputs[0]); b.l(mp.outputs[0], gr.inputs[0])
    em = b.n('ShaderNodeEmission'); cr = b.n('ShaderNodeValToRGB'); b.l(gr.outputs[1], cr.inputs[0])
    cr.color_ramp.elements[0].color = (0.004, 0.006, 0.01, 1); cr.color_ramp.elements[1].color = (0.05, 0.09, 0.13, 1)
    b.l(cr.outputs[0], em.inputs[0]); em.inputs[1].default_value = 1.0; b.l(em.outputs[0], b.out.inputs[0]); bd.data.materials.append(b.m)
    w = bpy.context.scene.world
    area((0.25, -0.15, 0.25), (60, 0, 55), 0.25, 18, (1.0, 0.78, 0.55))
    area((-0.25, 0.10, 0.10), (80, 0, -110), 0.3, 22, (0.35, 0.75, 1.0))
    area((0.0, 0.25, -0.1), (-110, 0, 0), 0.3, 10, (1.0, 0.55, 0.3))


def key_lights(e=1.0, warm=True):
    e *= 0.6
    area((0.28, -0.25, 0.42), (40, 0, 48), 0.45, 26 * e, (1.0, 0.9, 0.78) if warm else (1, 1, 1))
    area((-0.35, 0.25, 0.25), (70, 0, -130), 0.4, 14 * e, (0.75, 0.85, 1.0))


# ------------------------------------------------------------------ shots
def shot_S01():
    """hook: polymer 20 folds hard then opens -> permanent crease (raking light)"""
    table(rot=1.2); key_lights(0.8)
    area((0.22, 0.02, 0.03), (90, 0, 90), 0.08, 6, (1.0, 0.92, 0.8))     # low raking light
    n = Note('20'); n.place((0, 0, 0.0002), (0, 0, math.radians(90) + 0.12)); n.ob['cu'] = 0.5
    cam = Cam(45, 14.0)
    def upd(t):
        a = 2.92 * ss(0.3, 1.05, t) * (1 - ss(1.45, 2.3, t)) + 0.22 * ss(1.45, 2.3, t)
        P = fold(n.P0, 0.0, a)
        cr = ss(1.0, 1.15, t)
        P = ridge(P, 0.0, cr); n.set(P); n.ob['crease'] = cr
        u = ss(0.0, 5.2, t)
        loc = Vector((0.035 - 0.015 * u, -0.17 + 0.04 * u, 0.10 - 0.03 * u)); tgt = Vector((0.0, 0.004, 0.008))
        cam.set(loc, tgt)
        TRACK['crease'] = n.ob.matrix_world @ Vector((0, 0.0, 0.001))
    UPD.append(upd)


def shot_S02():
    """dark studio: polymer 20 and 10 floating, slow turn"""
    studio_dark()
    n20 = Note('20', name='N20'); n10 = Note('10', name='N10')
    cam = Cam(50, 5.6)
    def upd(t):
        n20.set(flutter(n20.P0, t, 0.002, 50, 2.2)); n10.set(flutter(n10.P0, t, 0.002, 50, 2.0, 1.4))
        e20 = ss(0.0, 1.2, t); e10 = ss(1.6, 2.8, t)
        n20.place((0.12 * (1 - e20) + 0.004, 0.0, 0.048 + 0.003 * math.sin(t * 1.3)),
                  (math.radians(90) + 0.12 * math.sin(t * 0.8), 0.08 * math.sin(t * 0.6), math.radians(-18) + 0.30 * (1 - e20) + 0.06 * t))
        n10.place((-0.12 * (1 - e10) - 0.004, 0.02, -0.048 + 0.003 * math.sin(t * 1.1 + 1)),
                  (math.radians(90) - 0.1 * math.sin(t * 0.7), -0.06 * math.sin(t * 0.5), math.radians(16) - 0.30 * (1 - e10) - 0.05 * t))
        cam.set((0.02 * math.sin(t * 0.25), -0.275 + 0.012 * t, 0.010), (0, 0, 0.0))
        TRACK['n20'] = n20.ob.location.copy(); TRACK['n10'] = n10.ob.location.copy()
    UPD.append(upd)


def shot_S03():
    """200 crore: notes rain onto a growing pile"""
    table(rot=0.4, props=False); key_lights(0.9)
    me20 = flat_note_mesh('20'); me10 = flat_note_mesh('10')
    rng = np.random.RandomState(3)
    items = []
    NB_ = 110
    for i in range(NB_):
        me = me20 if i % 2 == 0 else me10
        n = Note('20' if i % 2 == 0 else '10', mesh=me, name=f'r{i}')
        tl = 0.0 if i < 22 else rng.uniform(0.0, 3.6)
        r = 0.10 * math.sqrt(rng.uniform(0, 1)); a = rng.uniform(0, 6.28)
        fin = Vector((r * math.cos(a), r * math.sin(a), 0.0))
        items.append(dict(n=n, tl=tl, fin=fin, yaw=rng.uniform(0, 6.28), st=Vector((rng.uniform(-0.25, 0.25), rng.uniform(-0.2, 0.25), rng.uniform(0.35, 0.6))),
                          r0=(rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2)), sp=rng.uniform(2, 5), ph=rng.uniform(0, 6)))
    order = sorted(range(NB_), key=lambda k: items[k]['tl'])
    for z, k in enumerate(order): items[k]['fin'].z = 0.0003 + 0.00035 * z + 0.0012 * max(0, 1 - items[k]['fin'].length / 0.1) * z / NB_ * 6
    cam = Cam(38, 5.0)
    def upd(t):
        for it in items:
            u = (t - (it['tl'] - 1.0)) / 1.0
            if u >= 1 or it['tl'] == 0:
                it['n'].place(it['fin'], (0, 0, it['yaw']))
            elif u <= 0:
                it['n'].place(it['st'] + Vector((0, 0, 2.0)), (0, 0, 0))
            else:
                e = u * u
                p = it['st'].lerp(it['fin'], e) + Vector((0.02 * math.sin(it['sp'] * u * 3 + it['ph']), 0, 0)) * (1 - u)
                it['n'].place(p, (it['r0'][0] * (1 - e) + 0.4 * math.sin(it['sp'] * u * 4) * (1 - u), it['r0'][1] * (1 - e), it['yaw'] - (1 - e) * 1.5))
        u = ss(0, 4.1, t)
        cam.set((0.10 - 0.06 * u, -0.40 + 0.08 * u, 0.42 - 0.12 * u), (0, 0.0, 0.0))
    UPD.append(upd)


def shot_S04():
    """macro through the transparent window"""
    table(rot=2.4); key_lights(0.7)
    area((0.05, 0.30, 0.10), (-80, 0, 180), 0.25, 14, (1.0, 0.85, 0.65))
    n = Note('20'); cam = Cam(70, 3.2)
    wx = (0.79 - 0.5) * 0.129; wz = 0.055
    def upd(t):
        n.set(flutter(n.P0, t, 0.0012, 40, 1.5))
        n.place((0, 0, wz), (math.radians(88), 0, math.radians(-8) + 0.10 * t))
        w = n.ob.matrix_world @ Vector((wx, 0.002, 0))
        u = ss(0, 2.6, t)
        cam.set(w + Vector((0.045 - 0.05 * u, -0.13 + 0.02 * u, 0.012 - 0.01 * u)), w, focus=None)
        TRACK['window'] = w
    UPD.append(upd)


def water_mat():
    b = NB('Water'); p = b.n('ShaderNodeBsdfPrincipled', i_Roughness=0.0, i_IOR=1.33)
    p.inputs['Transmission Weight'].default_value = 1.0; p.inputs['Base Color'].default_value = (1, 1, 1, 1)
    b.l(p.outputs[0], b.out.inputs[0]); return b.m


def shot_S05():
    """water drops bead on polymer"""
    table(hdri='artist_workshop', strength=0.4, rot=0.9); key_lights(1.0)
    n = Note('20'); n.place((0, 0, 0.0002), (0, 0, -0.25))
    wm = water_mat(); rng = np.random.RandomState(5)
    drops = []
    for i in range(16):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=32, ring_count=16)
        d = bpy.context.active_object; d.data.materials.append(wm)
        for p in d.data.polygons: p.use_smooth = True
        r = rng.uniform(0.0016, 0.0032)
        lx, ly = rng.uniform(-0.055, 0.055), rng.uniform(-0.026, 0.026)
        pos = n.ob.matrix_world @ Vector((lx, ly, 0))
        drops.append(dict(o=d, r=r, p=pos, tl=0.25 + i * 0.16 + rng.uniform(0, 0.08)))
    cam = Cam(55, 11.0)
    def upd(t):
        for d in drops:
            dt = t - d['tl']; r = d['r']
            if dt < -0.35:
                d['o'].location = d['p'] + Vector((0, 0, 3)); d['o'].scale = (r,) * 3
            elif dt < 0:
                d['o'].location = d['p'] + Vector((0, 0, r + 4.9 * dt * dt * 2.5)); d['o'].scale = (r * 0.9, r * 0.9, r * 1.25)
            else:
                k = math.exp(-dt * 7) * math.cos(dt * 40)
                sz = 0.42 + 0.12 * k; sx = 1.35 - 0.15 * k
                d['o'].scale = (r * sx, r * sx, r * sz); d['o'].location = d['p'] + Vector((0, 0, r * sz * 0.92 + 0.00008))
        u = ss(0, 3.4, t)
        cam.set((0.06 - 0.02 * u, -0.10 + 0.025 * u, 0.11 - 0.025 * u), (0.008, 0.0, 0.002))
    UPD.append(upd)


def shot_S06():
    """magnifier over hologram + security thread (hard to fake)"""
    table(rot=3.0); key_lights(0.9)
    n = Note('20'); n.place((0, 0, 0.0002), (0, 0, 0.0))
    s = 0.6
    root, objs = import_whole('magnifying_glass_01', (0, 0, 0.03), (math.radians(90), 0, 0), s)
    sp = bpy.data.lights.new('Spot', 'SPOT'); sp.energy = 6; sp.spot_size = 0.6; sp.shadow_soft_size = 0.03; sp.color = (1, 0.93, 0.85)
    so = link(bpy.data.objects.new('Spot', sp)); so.location = (0.12, -0.05, 0.28); so.rotation_euler = (math.radians(25), math.radians(20), 0)
    cam = Cam(50, 8.0)
    def upd(t):
        u = ss(0.2, 2.4, t)
        lx = 0.012 + 0.026 * u; ly = -0.004 + 0.004 * math.sin(t * 1.5)
        root.location = (lx, ly + 0.206 * s, 0.040 + 0.004 * math.sin(t * 2.0)); root.rotation_euler = (math.radians(90), 0, 0.15 * math.sin(t * 0.7))
        v = ss(0, 3.7, t)
        cam.set((0.04 + 0.01 * v, -0.10 + 0.01 * v, 0.20 - 0.02 * v), (0.028, -0.002, 0.0))
        TRACK['lens'] = Vector((lx, ly, 0.03))
    UPD.append(upd)


def shot_S07():
    """top-down: three notes fanned -> 3 precautions"""
    table(rot=1.8, props=False); key_lights(1.0)
    ns = [Note('10', name='a'), Note('20', name='b'), Note('20', name='c')]
    cfg = [((-0.035, 0.045, 0.0003), 0.35), ((0.0, 0.0, 0.0008), -0.08), ((0.03, -0.05, 0.0013), -0.45)]
    for k, n in enumerate(ns): n.set(flutter(n.P0, k, 0.0006, 30, 0))
    cam = Cam(45, 6.0)
    def upd(t):
        for k, (n, (p, yaw)) in enumerate(zip(ns, cfg)):
            e = ss(0.1 + 0.25 * k, 0.9 + 0.25 * k, t)
            n.place((p[0] * e + (1 - e) * 0.0, p[1] * e, p[2]), (0, 0, yaw * e))
        u = ss(0, 3.4, t)
        cam.set((0.0, -0.03 - 0.02 * u, 0.30 - 0.07 * u), (0, 0, 0), roll=0.25 * u)
    UPD.append(upd)


def shot_S08():
    """hard fold -> permanent crease (side, grazing light)"""
    table(hdri='artist_workshop', strength=0.35, rot=4.0); key_lights(0.7)
    area((-0.02, 0.22, 0.03), (-82, 0, 0), 0.08, 3, (1, 0.95, 0.88))
    n = Note('10'); n.place((0, 0, 0.0002), (0, 0, math.radians(90))); n.ob['cu'] = 0.5
    cam = Cam(50, 16.0)
    def upd(t):
        a = 2.95 * ss(0.15, 0.6, t) * (1 - ss(1.05, 1.7, t)) + 0.3 * ss(1.05, 1.7, t)
        P = fold(n.P0, 0.0, a); cr = ss(0.55, 0.65, t); P = ridge(P, 0.0, cr * 1.2)
        n.set(P); n.ob['crease'] = cr * 1.2
        u = ss(0, 2.6, t)
        cam.set((0.12 - 0.03 * u, -0.07 + 0.01 * u, 0.085 - 0.015 * u), (0.0, 0.01, 0.004))
    UPD.append(upd)


def shot_S09():
    """small nick -> tears easily"""
    table(rot=5.0); key_lights(0.9)
    xt = 0.012
    n = Note('20', xt=xt, nx=120, ny=60); n.place((0, 0, 0.065), (math.radians(90), 0, 0))
    P0 = n.P0; nv = n.nv1; H = n.H
    cam = Cam(60, 4.0)
    def upd(t):
        ytip = H / 2 - 0.003 * ss(0.15, 0.5, t) - (H - 0.012) * ss(0.85, 1.9, t) ** 1.3
        P = flutter(P0, t, 0.0007, 40, 2)
        y = P[:, 1]; w = np.clip((y - ytip) / max(H / 2 - ytip, 1e-4), 0, 1) * (y > ytip)
        gap = 0.0008 + 0.010 * ss(0.85, 2.2, t)
        isB = np.arange(len(P)) >= nv
        sgn = np.where(isB, 1.0, -1.0)
        ang = 0.55 * ss(0.8, 2.3, t) * w
        dx = P[:, 0] - xt
        P2 = P.copy()
        P2[:, 0] = xt + dx * np.cos(ang) + sgn * gap * w
        P2[:, 2] = P[:, 2] + sgn * np.abs(dx) * np.sin(ang) * 0.9 + sgn * 0.0004 * w
        n.set(P2)
        u = ss(0, 2.5, t)
        cam.set((0.02 - 0.01 * u, -0.20 + 0.04 * u, 0.075 + 0.005 * u), (0.008, 0, 0.068))
        TRACK['tip'] = n.ob.matrix_world @ Vector((xt, ytip, 0))
    UPD.append(upd)


def shot_S10():
    """iron next to note -> shrinks & curls (~120C)"""
    table(rot=0.3); key_lights(0.9)
    bpy.ops.mesh.primitive_plane_add(size=0.6, location=(0.05, 0.05, 0.001)); cl = bpy.context.active_object
    cl.data.materials.append(mat_pbr_tex('Cloth', f'{AS}/tex/denim_fabric_03', scale=4.0))
    n = Note('20'); n.place((-0.06, 0, 0.0016), (0, 0, 0.1))
    s = 0.62
    root, _ = import_whole('iron', (0.17, 0.02, 0.0015), (0, 0, math.radians(180)), s)
    glow = area((0.08, 0.0, 0.004), (0, 0, 0), 0.05, 0.0, (1.0, 0.45, 0.15))
    cam = Cam(45, 4.0)
    def upd(t):
        e = ss(0.0, 0.8, t)
        root.location = (0.20 - 0.065 * e, 0.02, 0.0015 + 0.004 * (1 - e))
        h = ss(0.6, 2.6, t) ** 1.2
        P = heat_warp(n.P0, h, n.W, n.H); n.set(P); n.ob['heat'] = 0.55 * h
        glow.data.energy = 0.6 * e
        u = ss(0, 2.7, t)
        cam.set((0.0 + 0.01 * u, -0.30 + 0.05 * u, 0.22 - 0.05 * u), (-0.01, 0.0, 0.01))
        TRACK['note'] = n.ob.location.copy()
    UPD.append(upd)


def shot_S11():
    """room heater glowing, note curled on floor in front"""
    table(hdri='hotel_room', strength=0.35, tex='laminate_floor_02', scale=1.0, props=False)
    s = 0.14
    root, _ = import_whole('heater', (0, 0.12, 0), (0, 0, 0), s)
    em = mat_simple('Coil', (0.1, 0.02, 0.0), 0.5, emis=(1.0, 0.32, 0.05), es=18.0)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0.25, 0.19), rotation=(math.radians(90), 0, 0))
    gp = bpy.context.active_object; gp.scale = (0.17, 0.15, 1); gp.data.materials.append(em)
    ar = area((0, 0.05, 0.16), (90, 0, 0), 0.22, 30, (1.0, 0.42, 0.12)); ar.rotation_euler = (math.radians(90), 0, 0)
    n = Note('20'); n.place((0.01, -0.10, 0.0002), (0, 0, 0.5))
    key_lights(0.25, warm=False)
    cam = Cam(30, 8.0)
    def upd(t):
        h = 0.55 + 0.4 * ss(0, 1.6, t)
        n.set(heat_warp(n.P0, h, n.W, n.H, seed=9)); n.ob['heat'] = 0.6 * h
        u = ss(0, 1.65, t)
        cam.set((0.06 - 0.02 * u, -0.30 + 0.03 * u, 0.10 - 0.01 * u), (0.0, -0.02, 0.06))
    UPD.append(upd)


def phone(loc, yaw, screen_imgs):
    s = 0.1625
    root, objs = import_whole('iphone', loc, (math.radians(90), 0, yaw + math.pi), s, hide=('Logo',))
    m, tex = mat_emis_img('Screen', screen_imgs[0], 1.4, gloss=False)
    nt = m.node_tree; tc = nt.nodes.new('ShaderNodeTexCoord'); mp = nt.nodes.new('ShaderNodeMapping')
    mp.inputs['Location'].default_value = (0, 1, 0); mp.inputs['Scale'].default_value = (1, -1, 1)
    nt.links.new(tc.outputs['UV'], mp.inputs[0]); nt.links.new(mp.outputs[0], tex.inputs[0])
    for o in objs:
        if 'Wallpaper' in o.name:
            o.data.materials.clear(); o.data.materials.append(m)
    ims = [img(p) for p in screen_imgs]
    return root, tex, ims


def shot_S12():
    """scam call: phone ringing on table"""
    table(rot=2.2); key_lights(0.8)
    n1 = Note('20', name='a'); n1.place((-0.07, 0.03, 0.0003), (0, 0, 0.5))
    n2 = Note('10', name='b'); n2.place((-0.05, -0.02, 0.0007), (0, 0, -0.3))
    root, tex, ims = phone((0.02, 0.0, 0.0), 0.12, [f'{GEN}/call_{i}.png' for i in range(4)])
    red = area((0.02, 0.0, 0.02), (0, 0, 0), 0.08, 0.0, (0.6, 0.4, 1.0))
    cam = Cam(45, 4.0)
    base = Vector((0.02, 0.0, 0.0))
    def upd(t):
        tex.image = ims[int(t * 4) % 4]
        ring = (t % 1.4) < 0.9
        jit = Vector((0.0006 * math.sin(t * 190), 0.0006 * math.cos(t * 230), 0)) if ring else Vector()
        root.location = base + jit; root.rotation_euler = (math.radians(90), 0, math.pi + 0.12 + (0.01 * math.sin(t * 170) if ring else 0))
        red.data.energy = 0.0
        u = ss(0, 7.0, t)
        cam.set((0.05 - 0.03 * u, -0.22 + 0.10 * u, 0.24 - 0.11 * u), (0.015, 0.0, 0.0))
        TRACK['phone'] = base.copy()
    UPD.append(upd)


def shot_S13():
    """old paper notes stay valid, alongside polymer"""
    table(rot=3.6); key_lights(0.9)
    mep20 = flat_note_mesh('20', False); mep10 = flat_note_mesh('10', False)
    rng = np.random.RandomState(13)
    for i in range(16):
        n = Note('20' if i % 3 else '10', False, mesh=mep20 if i % 3 else mep10, name=f'p{i}')
        n.place((-0.035 + rng.uniform(-0.003, 0.003), 0.01 + rng.uniform(-0.003, 0.003), 0.0002 + i * 0.00032), (0, 0, 0.15 + rng.uniform(-0.05, 0.05)))
    top = Note('10', False, name='ptop'); top.set(flutter(top.P0, 0, 0.0015, 40, 0)); top.place((-0.03, 0.04, 0.0058), (0, 0, 0.55))
    pn = Note('20', name='poly')
    cam = Cam(50, 5.0)
    def upd(t):
        e = ss(0.1, 1.0, t)
        pn.place((0.075 + 0.1 * (1 - e), -0.03, 0.0002), (0, 0, -0.25 - 0.4 * (1 - e)))
        u = ss(0, 3.0, t)
        cam.set((0.10 - 0.06 * u, -0.25 + 0.03 * u, 0.20 - 0.03 * u), (0.02, 0.0, 0.0))
        TRACK['paper'] = Vector((-0.035, 0.01, 0.006)); TRACK['poly'] = pn.ob.location.copy()
    UPD.append(upd)


# ---- counting machine
class Machine:
    def __init__(self):
        body = mat_simple('MBody', (0.012, 0.013, 0.015), 0.42, coat=0.15)
        grey = mat_simple('MGrey', (0.42, 0.43, 0.45), 0.35)
        metal = mat_simple('MMet', (0.8, 0.8, 0.82), 0.22, metal=1.0)
        blk = mat_simple('MBlk', (0.006, 0.006, 0.007), 0.55)
        box('Body', (0.30, 0.24, 0.16), (0, 0, 0.08), body, 0.014, 5)
        box('Strip', (0.302, 0.01, 0.006), (0, -0.116, 0.12), metal, 0.002)
        # display panel (slanted, front-top)
        ang = math.radians(28)
        self.pc = Vector((0, -0.095, 0.168))
        box('Panel', (0.27, 0.075, 0.024), self.pc, body, 0.008, 4, rot=(ang, 0, 0))
        self.lcd_m, self.lcd_t = mat_emis_img('LCD', f'{GEN}/lcd_c000.png', 2.2)
        bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0)); lc = bpy.context.active_object
        lc.scale = (0.11, 0.0358, 1); bpy.ops.object.transform_apply(scale=True)
        lc.data.materials.append(self.lcd_m)
        M = Matrix.Translation(self.pc) @ Euler((ang, 0, 0)).to_matrix().to_4x4()
        lc.matrix_world = M @ Matrix.Translation((-0.06, 0.0, 0.0125))
        self.lcd_ob = lc
        cols = [(0.6, 0.6, 0.62), (0.6, 0.6, 0.62), (0.1, 0.55, 0.2), (0.7, 0.08, 0.06), (0.1, 0.3, 0.7), (0.6, 0.6, 0.62)]
        for k, c in enumerate(cols):
            o = cyl(f'btn{k}', 0.0065, 0.004, (0, 0, 0), mat_simple(f'b{k}', c, 0.35))
            o.matrix_world = M @ Matrix.Translation((0.035 + (k % 3) * 0.024, -0.012 + (k // 3) * 0.024, 0.013))
        self.led = cyl('led', 0.0025, 0.003, (0, 0, 0), mat_simple('LED', (0.1, 0.0, 0.0), 0.3, emis=(1, 0.05, 0.02), es=0.0))
        self.led.matrix_world = M @ Matrix.Translation((0.115, 0.022, 0.013))
        # hopper (back-top, slanted)
        ha = math.radians(32)
        self.hc = Vector((0, 0.055, 0.19))
        box('Hopper', (0.20, 0.13, 0.004), self.hc, grey, 0.0015, 2, rot=(ha, 0, 0))
        for sx in (-1, 1):
            box(f'Guide{sx}', (0.004, 0.12, 0.035), self.hc + Vector((sx * 0.072, 0, 0.012)), grey, 0.0015, 2, rot=(ha, 0, 0))
        box('Slot', (0.17, 0.012, 0.012), (0, -0.002, 0.163), blk, 0.002)
        for k in range(4):
            cyl(f'roll{k}', 0.006, 0.03, (-0.06 + k * 0.04, -0.002, 0.168), blk, rot=(0, math.radians(90), 0))
        # front output stacker
        box('Pocket', (0.20, 0.006, 0.055), (0, -0.121, 0.055), blk, 0.003)
        box('Tray', (0.20, 0.07, 0.004), (0, -0.152, 0.024), grey, 0.002, 2, rot=(math.radians(-6), 0, 0))
        for sx in (-1, 1):
            box(f'TW{sx}', (0.004, 0.07, 0.03), (sx * 0.102, -0.152, 0.036), grey, 0.0015, 2)
        box('Foot', (0.31, 0.25, 0.008), (0, 0, 0.004), blk, 0.003)
        self.HA = ha
        self.lcd_imgs = {}

    def lcd(self, name):
        if name not in self.lcd_imgs: self.lcd_imgs[name] = img(f'{GEN}/{name}.png')
        self.lcd_t.image = self.lcd_imgs[name]


def shot_S14():
    """counting machine: notes feed, then two stick together -> JAM"""
    table(hdri='artist_workshop', strength=0.55, tex='marble_01', scale=2.0, props=True)
    key_lights(0.9)
    m = Machine()
    me20 = flat_note_mesh('20')
    # hopper stack
    ha = m.HA; dirh = Vector((0, -math.cos(ha), -math.sin(ha))); nh = Vector((0, -math.sin(ha), math.cos(ha)))
    stack = []
    for i in range(14):
        n = Note('20', mesh=me20, name=f'h{i}'); stack.append(n)
    outs = []
    for i in range(30):
        n = Note('20', mesh=me20, name=f'o{i}'); outs.append(n)
    jam = [Note('20', name='j1'), Note('20', name='j2')]
    T0, T1, TJ = 0.6, 3.3, 3.45
    NOUT = len(outs)
    cam = Cam(45, 8.0)
    def out_count(t): return int(np.clip((t - T0) / (T1 - T0), 0, 1) * NOUT)
    def upd(t):
        c = out_count(t)
        hn = max(0, len(stack) - int(c * len(stack) / NOUT * 0.9))
        for i, n in enumerate(stack):
            if i < hn:
                p = m.hc + nh * (0.003 + 0.00045 * i) + dirh * 0.01
                n.place(p, (ha, 0, 0))
            else:
                n.place((0, 0, -5))
        for i, n in enumerate(outs):
            ti = T0 + (i + 0.5) * (T1 - T0) / NOUT
            dt = t - ti
            land = Vector((0, -0.150, 0.0275 + 0.00035 * i))
            if dt < -0.12: n.place((0, 0, -5))
            elif dt < 0:
                u = (dt + 0.12) / 0.12
                p = Vector((0, -0.11, 0.06)).lerp(land, u) + Vector((0, -0.02 * math.sin(u * math.pi), 0.012 * math.sin(u * math.pi)))
                n.place(p, (math.radians(-6) * u + math.radians(25) * (1 - u), 0, 0))
            else: n.place(land, (math.radians(-6), 0, 0.02 * math.sin(i)))
        # jam pair, half out of slot, crumpled
        if t >= TJ - 0.15:
            k = ss(TJ - 0.15, TJ, t)
            for j, n in enumerate(jam):
                P = heat_warp(n.P0, 0.25 + 0.1 * j, n.W, n.H, seed=20 + j)
                P = fold(P, 0.03, 0.5 + 0.2 * j)
                n.set(P)
                n.place((0.004 * j, -0.12 - 0.035 * k, 0.07 + 0.002 * j), (math.radians(70), 0.08 * j, 0.06 - 0.1 * j))
        else:
            for n in jam: n.place((0, 0, -5))
        if t < TJ: m.lcd(f'lcd_c{c:03d}'); m.led.active_material.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value = 0
        else:
            on = int((t - TJ) * 3.5) % 2 == 0
            m.lcd('lcd_err' if on else f'lcd_c{NOUT:03d}')
            m.led.active_material.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value = 25 if on else 2
        u = ss(0, 5.8, t)
        cam.set((0.30 - 0.12 * u, -0.55 + 0.20 * u, 0.32 - 0.10 * u), (0.0, -0.06, 0.09 - 0.01 * u))
        TRACK['lcd'] = m.lcd_ob.location.copy(); TRACK['jam'] = Vector((0, -0.14, 0.07))
    UPD.append(upd)


def shot_S15():
    """display: software update -> READY, pull back"""
    table(hdri='artist_workshop', strength=0.55, tex='marble_01', scale=2.0, props=True)
    key_lights(0.9)
    m = Machine()
    me20 = flat_note_mesh('20')
    for i in range(10):
        n = Note('20', mesh=me20, name=f'o{i}'); n.place((0, -0.150, 0.0275 + 0.00035 * i), (math.radians(-6), 0, 0.02 * math.sin(i)))
    cam = Cam(50, 4.0)
    def upd(t):
        k = int(np.clip((t - 0.15) / 1.9, 0, 1) * 20)
        m.lcd('lcd_ok' if t > 2.15 else f'lcd_u{k:02d}')
        lcdw = m.lcd_ob.matrix_world.translation
        u = ss(1.9, 4.3, t)
        close = lcdw + Vector((0.03, -0.17, 0.10))
        wide = Vector((-0.28, -0.52, 0.30))
        loc = close.lerp(wide, u)
        tgt = lcdw.lerp(Vector((0, -0.04, 0.09)), u)
        cam.set(loc, tgt, lens=50 - 8 * u)
        TRACK['lcd'] = lcdw.copy()
    UPD.append(upd)


def shot_S16():
    """CTA: family group chat on phone, forwarded video"""
    table(rot=1.0); key_lights(0.85)
    n1 = Note('20', name='a'); n1.place((0.085, 0.04, 0.0003), (0, 0, -0.6))
    n2 = Note('10', name='b'); n2.place((-0.09, -0.03, 0.0003), (0, 0, 0.4))
    root, tex, ims = phone((0.0, 0.0, 0.0), -0.05, [f'{GEN}/chat_{i}.png' for i in range(1, 5)])
    cam = Cam(42, 5.0)
    def upd(t):
        st = 0 if t < 0.7 else 1 if t < 2.4 else 2 if t < 3.6 else 3
        tex.image = ims[st]
        u = ss(0, 6.4, t)
        cam.set((0.02 - 0.005 * u, -0.19 + 0.075 * u, 0.29 - 0.085 * u), (0.0, 0.005, 0.0), roll=0.0)
        TRACK['phone'] = Vector((0, 0, 0))
    UPD.append(upd)


# ------------------------------------------------------------------ main
sc = reset()
globals()['shot_' + SID]()


def apply(f, sub=0.0):
    t = T_(f + sub)
    for u in UPD: u(t)


def handler(scene, depsgraph=None):
    apply(scene.frame_current, scene.frame_subframe)


bpy.app.handlers.frame_change_pre.append(handler)
os.makedirs(OUT, exist_ok=True)


def project_tracks(f):
    cam = sc.camera
    d = {}
    for k, v in TRACK.items():
        co = world_to_camera_view(sc, cam, v)
        d[k] = [round(co.x * 1080, 1), round((1 - co.y) * 1920, 1), round(co.z, 3)]
    return d


if MODE == "still":
    sc.frame_set(STILL_F)
    sc.render.filepath = os.path.join(OUT, f'still_{SID}_{STILL_F:04d}.jpg')
    bpy.ops.render.render(write_still=True)
elif MODE == 'track':
    tr = {}
    for f in range(1, N + 1):
        sc.frame_set(f); tr[f] = project_tracks(f)
    json.dump(tr, open(os.path.join(OUT, f'track_{SID}.json'), 'w'))
else:
    f0 = int(os.environ.get('FR0', 1)); f1 = int(os.environ.get('FR1', N))
    tr = {}
    for f in range(f0, min(f1, N) + 1):
        sc.frame_set(f)
        tr[f] = project_tracks(f)
        sc.render.filepath = os.path.join(OUT, f'{SID}_{f:04d}.jpg')
        bpy.ops.render.render(write_still=True)
    json.dump(tr, open(os.path.join(OUT, f'track_{SID}_{f0}.json'), 'w'))
print('PLDONE', SID)
