"""reel50 v2 dwarf reed snake - Blender 4.2 Cycles shots.
usage: blender -b -P pl50.py -- SID still|anim RES SPP [frame]
env: ASSETS OUT FR0 FR1 LOWMEM"""
import bpy, sys, os, math, json, random
import numpy as np
from mathutils import Vector, Matrix
from bpy_extras.object_utils import world_to_camera_view

A = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = A[0], A[1], float(A[2]), int(A[3])
STILL_F = int(A[4]) if len(A) > 4 else 1
HERE = os.path.dirname(os.path.abspath(__file__))
AS = os.environ.get('ASSETS', os.path.join(HERE, 'assets'))
OUT = os.environ.get('OUT', os.path.join(HERE, 'frames', SID))
LOW = bool(os.environ.get('LOWMEM'))
FPS = 25
SHOTS = {'S01': (0, 70), 'S02': (70, 184), 'S03': (184, 330), 'S04': (330, 410), 'S05': (410, 468),
         'S06': (468, 640), 'S07': (640, 768), 'S08': (768, 950), 'S09': (950, 1120), 'S10': (1120, 1240),
         'S11': (1240, 1315), 'S12A': (1315, 1440), 'S12B': (1315, 1440), 'S13': (1440, 1617)}
G0, G1 = SHOTS[SID]
N = G1 - G0
random.seed(50); np.random.seed(50)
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
    sc.cycles.max_bounces = 4; sc.cycles.diffuse_bounces = 2; sc.cycles.glossy_bounces = 2
    sc.cycles.transmission_bounces = 2; sc.cycles.transparent_max_bounces = 8; sc.cycles.volume_bounces = 0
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


# ------------------------------------------------------------------ snake geometry
L = 0.165; RB = 0.0031
NR = 300; NS = 24
SG = np.linspace(0.0, 1.0, NR)
_sx = [0, .004, .012, .024, .036, .05, .068, .18, .86, .94, .985, 1.0]
_rx = [.25, .58, .76, .82, .80, .72, .74, 1.0, 1.0, .55, .22, .05]
_rz = [.20, .42, .55, .61, .62, .64, .70, .92, .92, .52, .22, .05]
RX = np.interp(SG, _sx, _rx) * RB
RZ = np.interp(SG, _sx, _rz) * RB
PHI = 2 * math.pi * (0.5 + np.arange(NS + 1) / NS)          # seam at belly
SINP = np.sin(PHI); COSP = np.cos(PHI)
COSPF = np.where(COSP < 0, COSP * 0.78, COSP)               # flatter belly
SNAKES = []


def snake_material(name='Snake', cal=False):
    b = NB(name); p = b.n('ShaderNodeBsdfPrincipled')
    uvm = b.n('ShaderNodeUVMap', uv_map='UVMap'); sp = b.n('ShaderNodeSeparateXYZ'); b.l(uvm.outputs[0], sp.inputs[0])
    s = sp.outputs[0]; v = b.math('FRACT', sp.outputs[1])
    NA = 150.0; NV = 15.0
    a = b.math('MULTIPLY', s, NA)
    fl = b.math('FLOOR', a)
    bb = b.math('ADD', b.math('MULTIPLY', v, NV), b.math('MULTIPLY', fl, 0.5))
    fa = b.math('FRACT', a); fb = b.math('FRACT', bb)
    dx = b.math('ABSOLUTE', b.math('SUBTRACT', fa, 0.5)); dy = b.math('ABSOLUTE', b.math('SUBTRACT', fb, 0.5))
    dmd = b.math('ADD', b.math('MULTIPLY', dx, 1.1), dy)          # diamond metric 0..~1
    edge = b.math('SMOOTHSTEP', 0.0, 0.0) if False else None
    sm = b.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); sm.inputs[1].default_value = 0.42; sm.inputs[2].default_value = 0.54
    b.l(dmd, sm.inputs[0]); edge = sm.outputs[0]
    height = b.math('ADD', b.math('MULTIPLY', b.math('SUBTRACT', 1.0, dmd), 0.8), b.math('MULTIPLY', fa, 0.35))
    # ventral region
    vd = b.math('ABSOLUTE', b.math('SUBTRACT', v, 0.5))
    vm = b.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); vm.inputs[1].default_value = 0.16; vm.inputs[2].default_value = 0.11
    b.l(vd, vm.inputs[0]); ventral = vm.outputs[0]
    va = b.math('FRACT', b.math('MULTIPLY', s, NA * 0.5))
    vedge = b.math('SMOOTHSTEP', 0.78, 0.98) if False else None
    vr = b.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); vr.inputs[1].default_value = 0.8; vr.inputs[2].default_value = 0.98
    b.l(va, vr.inputs[0]); vedge = vr.outputs[0]
    # noise variation
    tc = b.n('ShaderNodeTexCoord'); nz = b.n('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 900.0
    nz.inputs['Detail'].default_value = 3.0; b.l(tc.outputs['Object'], nz.inputs['Vector'])
    dors = b.mix(nz.outputs[0], (0.032, 0.016, 0.012), (0.058, 0.028, 0.020)) if not cal else b.mix(nz.outputs[0], (0.008, 0.009, 0.012), (0.016, 0.017, 0.021))
    col = b.mix(b.math('MULTIPLY', edge, 0.7), dors, (0.13, 0.08, 0.05))                  # bronze reticulation on scale edges
    # lateral lighter band low on flanks
    lat = b.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); lat.inputs[1].default_value = 0.30; lat.inputs[2].default_value = 0.20
    b.l(vd, lat.inputs[0])
    col = b.mix(b.math('MULTIPLY', lat.outputs[0], 0.35), col, (0.09, 0.06, 0.05))
    vcol = b.mix(vedge, (0.30, 0.25, 0.20), (0.12, 0.10, 0.08))
    col = b.mix(ventral, col, vcol)
    # yellow collar (P. saravacense)
    c1 = b.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); c1.inputs[1].default_value = 0.052; c1.inputs[2].default_value = 0.058
    c2 = b.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); c2.inputs[1].default_value = 0.074; c2.inputs[2].default_value = 0.068
    b.l(s, c1.inputs[0]); b.l(s, c2.inputs[0])
    collar = b.math('MULTIPLY', b.math('MULTIPLY', c1.outputs[0], c2.outputs[0]), b.math('SUBTRACT', 1.0, ventral))
    if cal: collar = b.math('MULTIPLY', collar, 0.0)
    col = b.mix(collar, col, b.mix(edge, (0.55, 0.38, 0.04), (0.30, 0.19, 0.03)))
    # reddish snout + head
    hd = b.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); hd.inputs[1].default_value = 0.034; hd.inputs[2].default_value = 0.018
    b.l(s, hd.inputs[0])
    col = b.mix(b.math('MULTIPLY', hd.outputs[0], 0.85), col, (0.17, 0.055, 0.035))
    hb = b.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); hb.inputs[1].default_value = 0.048; hb.inputs[2].default_value = 0.036
    b.l(s, hb.inputs[0])
    # head plates: bigger smoother scales -> reduce edges on head
    edge_h = b.math('MULTIPLY', edge, b.math('SUBTRACT', 1.0, b.math('MULTIPLY', hb.outputs[0], 0.8)))
    # mouth line (lateral, low) on head
    ml = b.math('ABSOLUTE', b.math('SUBTRACT', vd, 0.33))
    mlm = b.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); mlm.inputs[1].default_value = 0.025; mlm.inputs[2].default_value = 0.008
    b.l(ml, mlm.inputs[0])
    mouth = b.math('MULTIPLY', mlm.outputs[0], b.n('ShaderNodeMath', operation='LESS_THAN').outputs[0] if False else hd.outputs[0])
    col = b.mix(mouth, col, (0.02, 0.012, 0.01))
    b.l(col, p.inputs['Base Color'])
    p.inputs['Roughness'].default_value = 0.24
    p.inputs['Coat Weight'].default_value = 0.35; p.inputs['Coat Roughness'].default_value = 0.14
    try:
        p.inputs['Thin Film Thickness'].default_value = 250.0 if not cal else 420.0; p.inputs['Thin Film IOR'].default_value = 1.45
    except Exception: pass
    p.inputs['Specular IOR Level'].default_value = 0.45
    bump = b.n('ShaderNodeBump'); bump.inputs['Strength'].default_value = 0.8; bump.inputs['Distance'].default_value = 0.0004
    hgt = b.math('ADD', b.math('MULTIPLY', height, b.math('SUBTRACT', 1.0, ventral)), b.math('MULTIPLY', b.math('MULTIPLY', vedge, -0.6), ventral))
    b.l(hgt, bump.inputs['Height']); b.l(bump.outputs[0], p.inputs['Normal'])
    cb = b.n('ShaderNodeBump'); cb.inputs['Strength'].default_value = 0.25; cb.inputs['Distance'].default_value = 0.0001
    b.l(hgt, cb.inputs['Height']); b.l(cb.outputs[0], p.inputs['Coat Normal'])
    b.l(p.outputs[0], b.out.inputs[0])
    return b.m


class Snake:
    def __init__(self, name='Snake', mat=None):
        nv = NR * (NS + 1) + 2
        me = bpy.data.meshes.new(name)
        verts = [(0, 0, 0)] * nv
        faces = []
        W = NS + 1
        for i in range(NR - 1):
            for j in range(NS):
                a = i * W + j; faces.append((a, a + 1, a + 1 + W, a + W))
        hv = NR * W; tv = hv + 1
        for j in range(NS): faces.append((hv, j + 1, j))
        base = (NR - 1) * W
        for j in range(NS): faces.append((tv, base + j, base + j + 1))
        me.from_pydata(verts, [], faces)
        uv = me.uv_layers.new(name='UVMap')
        uvs = []
        for i in range(NR - 1):
            for j in range(NS):
                for (ii, jj) in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)):
                    uvs.append((SG[ii], 0.5 + jj / NS))
        for j in range(NS):
            uvs += [(0.0, 0.5 + j / NS), (SG[0], 0.5 + (j + 1) / NS), (SG[0], 0.5 + j / NS)]
        for j in range(NS):
            uvs += [(1.0, 0.5 + j / NS), (SG[-1], 0.5 + j / NS), (SG[-1], 0.5 + (j + 1) / NS)]
        uv.data.foreach_set('uv', np.array(uvs, dtype=np.float32).ravel())
        for p in me.polygons: p.use_smooth = True
        self.ob = link(bpy.data.objects.new(name, me))
        me.materials.append(mat or snake_material())
        em = mat_simple('Eye', (0.004, 0.003, 0.003), rough=0.05, coat=1.0)
        self.eyes = []
        for k in range(2):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=RB * 0.2, segments=16, ring_count=8)
            e = bpy.context.object; e.data.materials.append(em); bpy.ops.object.shade_smooth()
            self.eyes.append(e)
        self.P = None
        SNAKES.append(self)

    def update(self, P, D):
        T = np.gradient(P, axis=0); T = nrm(T)
        Dv = nrm(D - (D * T).sum(1, keepdims=True) * T)
        B = np.cross(T, Dv)
        V = (P[:, None, :] + RX[:, None, None] * SINP[None, :, None] * B[:, None, :]
             + RZ[:, None, None] * COSPF[None, :, None] * Dv[:, None, :])
        hv = P[0] - T[0] * RB * 0.08
        tv = P[-1] + T[-1] * RB * 0.03
        allv = np.concatenate([V.reshape(-1, 3), hv[None], tv[None]]).astype(np.float32)
        me = self.ob.data
        me.vertices.foreach_set('co', allv.ravel()); me.update()
        ie = int(0.021 * (NR - 1))
        for k, sgn in enumerate((1, -1)):
            self.eyes[k].location = Vector(P[ie] + B[ie] * sgn * RX[ie] * 0.80 + Dv[ie] * RZ[ie] * 0.42 - T[ie] * 0.0)
        self.P = P; self.T = T; self.D = Dv; self.B = B


def resample(pts, dors):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] < L:
        ext = pts[-1] + (pts[-1] - pts[-2]) / max(seg[-1], 1e-9) * (L - cum[-1] + 1e-4)
        pts = np.vstack([pts, ext]); dors = np.vstack([dors, dors[-1]])
        cum = np.append(cum, L + 1e-4)
    tgt = SG * L
    P = np.stack([np.interp(tgt, cum, pts[:, k]) for k in range(3)], 1)
    D = np.stack([np.interp(tgt, cum, dors[:, k]) for k in range(3)], 1)
    return P, nrm(D)


def hermite(p0, m0, p1, m1, n):
    u = np.linspace(0, 1, n)[:, None]
    h00 = 2 * u**3 - 3 * u**2 + 1; h10 = u**3 - 2 * u**2 + u; h01 = -2 * u**3 + 3 * u**2; h11 = u**3 - u**2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1, u[:, 0]


def rotz(P, ang, about):
    c, s = math.cos(ang), math.sin(ang)
    Q = P - about; return np.stack([c * Q[:, 0] - s * Q[:, 1], s * Q[:, 0] + c * Q[:, 1], Q[:, 2]], 1) + about


def rotz_v(D, ang):
    c, s = math.cos(ang), math.sin(ang)
    return np.stack([c * D[:, 0] - s * D[:, 1], s * D[:, 0] + c * D[:, 1], D[:, 2]], 1)


# ---- poses (built along +X travel, then rotated by heading yaw about origin point) ----
RL = 0.022            # loop radius
Z0 = 0.0               # ground height (set per scene)


def pose_roll(x, theta, hop=0.0, head_up=1.0, open_=0.0):
    """x = hub x position; theta = wheel rotation (rad, increases forward)"""
    R = RL
    hub = np.array([x, 0.0, Z0 + R + RB * 0.95 + hop])
    bob = 0.18 * R * math.sin(theta)
    tip = hub + np.array([1.55 * R + 0.06 * L + bob, -0.0105, (0.62 * head_up - 0.1) * R - 0.6 * hop + 0.0])
    tip[2] = max(tip[2], Z0 + RB * 0.7)
    Lh = 0.062 * L
    pitch = -0.12
    hd = np.array([-math.cos(pitch), 0, -math.sin(pitch)])
    head = tip[None] + np.linspace(0, Lh, 12)[:, None] * hd[None]
    Hb = head[-1]
    aJ = 1.15 - theta
    J = hub + R * np.array([math.cos(aJ), 0, math.sin(aJ)])
    tJ = np.array([-math.sin(aJ), 0, math.cos(aJ)])
    c = np.linalg.norm(J - Hb) * 1.25 + 0.006
    neck, u = hermite(Hb, hd * c, J, tJ * c, 40)
    rel = np.linspace(0, 2 * math.pi * 1.5, 220)
    a = aJ + rel
    rr = R * (1 + 0.45 * smooth((rel - 2 * math.pi * 0.92) / (2 * math.pi * 0.45)) + open_ * rel / (2 * math.pi))
    yoff = 2.3 * RB * rel / (2 * math.pi)
    loop = np.stack([hub[0] + rr * np.cos(a), yoff, hub[2] + rr * np.sin(a)], 1)
    pts = np.vstack([head, neck[1:], loop[1:]])
    Dz = np.array([0, 0, 1.0]); Dy = np.array([0, -1.0, 0])
    dh = np.tile(Dz, (len(head), 1))
    w = smooth(u[1:] * 1.3)[:, None]
    dn = nrm((1 - w) * Dz + w * Dy)
    dl = np.tile(Dy, (len(loop) - 1, 1))
    P, D = resample(pts, np.vstack([dh, dn, dl]))
    P[:, 2] = np.maximum(P[:, 2], Z0 + RX * 0.9)
    return P, D


def pose_slither(xh, A=0.011, lam=0.075, lift=0.004, phase=0.0, yc=0.0):
    """serpentine path-following; xh = head tip x"""
    xs = np.linspace(xh, xh - L * 1.6, 600)
    ys = yc + A * np.sin(2 * math.pi * (xs + phase) / lam)
    # damp amplitude at head so head travels smoother
    k = smooth((xh - xs) / 0.03)
    ys = yc + (ys - yc) * (0.35 + 0.65 * k)
    d = xh - xs
    zs = Z0 + RZ[0] * 0 + RB * 0.88 + lift * np.exp(-(d / 0.018) ** 2)
    pts = np.stack([xs, ys, zs], 1)
    P, D = resample(pts, np.tile([0, 0, 1.0], (len(pts), 1)))
    return P, D


def pose_coil(cx, cy, rot=0.0, r0=0.024, r1=0.006, head_lift=0.0045):
    al = np.linspace(0, 3.2 * math.pi, 700)
    r = r0 + (r1 - r0) * (al / al[-1])
    xs = cx + r * np.cos(al + rot); ys = cy + r * np.sin(al + rot)
    pts = np.stack([xs, ys, np.zeros_like(xs)], 1)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
    # head starts outside, slightly off the spiral, lifted over loop
    pts[:, 2] = Z0 + RB * 0.88 + head_lift * np.exp(-(cum / 0.03) ** 2)
    # extend head outward tangentially a bit
    P, D = resample(pts, np.tile([0, 0, 1.0], (len(pts), 1)))
    return P, D


def pose_rest_c(xh, curve=1.0):
    """gentle S/C on ground, head at xh pointing +X"""
    u = np.linspace(0, L * 1.3, 500)
    ang = curve * (0.9 * np.sin(u / L * 2 * math.pi * 0.9))
    hx = np.cumsum(np.concatenate([[0], -np.cos(ang[:-1]) * np.diff(u)]))
    hy = np.cumsum(np.concatenate([[0], -np.sin(ang[:-1]) * np.diff(u)]))
    pts = np.stack([xh + hx, hy, Z0 + RB * 0.88 + 0.004 * np.exp(-(u / 0.018) ** 2)], 1)
    return resample(pts, np.tile([0, 0, 1.0], (len(pts), 1)))


def blend(p1, p2, w):
    w = float(w)
    if w <= 0: return p1
    if w >= 1: return p2
    P = p1[0] * (1 - w) + p2[0] * w; D = nrm(p1[1] * (1 - w) + p2[1] * w)
    return P, D


def place(pose, yaw=0.0, off=(0, 0, 0)):
    P, D = pose
    P = rotz(P, yaw, np.zeros(3)) + np.array(off); D = rotz_v(D, yaw)
    return P, D


# roll kinematics helper: integrate speed profile -> (x, theta)
class RollTrack:
    def __init__(self, speed_fn, x0=0.0, th0=0.0, dt=1 / 250):
        self.f = speed_fn; self.x0 = x0; self.th0 = th0; self.dt = dt
        self.cache_t = [0.0]; self.cache_x = [x0]

    def x(self, t):
        while self.cache_t[-1] < t:
            tt = self.cache_t[-1]; self.cache_x.append(self.cache_x[-1] + self.f(tt + self.dt / 2) * self.dt); self.cache_t.append(tt + self.dt)
        return float(np.interp(t, self.cache_t, self.cache_x))

    def theta(self, t): return self.th0 + (self.x(t) - self.x0) / RL


def hop_of(theta, h=0.006):
    ph = (theta / (2 * math.pi) + 0.15) % 1.0
    return h * (math.sin(math.pi * ph / 0.32) ** 2 if ph < 0.32 else 0.0)


# ------------------------------------------------------------------ scanned forest floor
from mathutils.bvhtree import BVHTree
SCAN = {'objs': [], 'cache': {}, 'res': 0.002}
C0 = Vector((0.4, 0.35, -0.025))          # scan point (0.4,0.35) -> world origin after 180deg turn


def _gz_raw(x, y):
    best = None
    o = Vector((x, y, 1.0)); d = Vector((0, 0, -1.0))
    for bvh, M, Mi in SCAN['objs']:
        lo = Mi @ o; ld = (Mi.to_3x3() @ d).normalized()
        hit = bvh.ray_cast(lo, ld, 5.0)
        if hit[0] is not None:
            z = (M @ hit[0]).z
            if best is None or z > best: best = z
    return best if best is not None else -0.02


def _cell(i, j):
    c = SCAN['cache']; k = (i, j)
    if k not in c: c[k] = _gz_raw(i * SCAN['res'], j * SCAN['res'])
    return c[k]


def gz(x, y):
    if not SCAN['objs']: return 0.0
    r = SCAN['res']; fx = x / r; fy = y / r; i = math.floor(fx); j = math.floor(fy); u = fx - i; v = fy - j
    return ((1 - u) * (1 - v) * _cell(i, j) + u * (1 - v) * _cell(i + 1, j)
            + (1 - u) * v * _cell(i, j + 1) + u * v * _cell(i + 1, j + 1))


def gzmax(x, y, r=0.002):
    return max(gz(x, y), gz(x + r, y), gz(x - r, y), gz(x, y + r), gz(x, y - r))


def gauss1d(h, sig):
    if sig <= 0: return h
    k = np.exp(-0.5 * (np.arange(-3 * sig, 3 * sig + 1) / sig) ** 2); k /= k.sum()
    hp = np.pad(h, (len(k) // 2, len(k) // 2), mode='edge')
    return np.convolve(hp, k, mode='valid')


def ground_pts(P):
    return np.array([gzmax(p[0], p[1]) for p in P])


def drape(P, sig=16, conform=0.55):
    """pose built on z=0 baseline -> sits on the scanned litter"""
    h = ground_pts(P); hs = gauss1d(h, sig)
    P = P.copy(); P[:, 2] += hs + conform * np.maximum(0, h - hs) - 0.0006
    return P


def roll_ground(x, y0=0.0):
    """support height of the wheel loop around hub x"""
    if not SCAN['objs']: return 0.0
    return max(gz(x + dx, y0 + dy) for dx in (-0.012, -0.006, 0.0, 0.006, 0.012) for dy in (0.0, 0.004, 0.009)) - 0.0008


def lift_clamp(P, hub_h):
    """after shifting a roll pose by hub_h keep every point above local litter"""
    if not SCAN['objs']: return P
    near = P[:, 2] < hub_h + 0.02
    if not near.any(): return P
    P = P.copy(); idx = np.where(near)[0]
    h = np.array([gz(P[i, 0], P[i, 1]) for i in idx])
    P[idx, 2] = np.maximum(P[idx, 2], h + RX[idx] * 0.85)
    return P


def tweak_scan_mat(m):
    if not m or not m.use_nodes: return
    for nd in m.node_tree.nodes:
        if nd.type == 'BSDF_PRINCIPLED':
            nd.inputs['Roughness'].default_value = 0.62
            nd.inputs['Specular IOR Level'].default_value = 0.42
            # micro bump from the albedo for crisper leaf veins
            tex = [l.from_node for l in nd.inputs['Base Color'].links]
            if tex and tex[0].type == 'TEX_IMAGE':
                nt = m.node_tree
                bw = nt.nodes.new('ShaderNodeRGBToBW'); nt.links.new(tex[0].outputs[0], bw.inputs[0])
                bp = nt.nodes.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.35; bp.inputs['Distance'].default_value = 0.0008
                nt.links.new(bw.outputs[0], bp.inputs['Height'])
                if not nd.inputs['Normal'].links: nt.links.new(bp.outputs[0], nd.inputs['Normal'])
                hs = nt.nodes.new('ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value = 1.08; hs.inputs['Value'].default_value = 0.92
                nt.links.new(tex[0].outputs[0], hs.inputs['Color']); nt.links.new(hs.outputs[0], nd.inputs['Base Color'])


def scan_forest(fill=True):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f'{AS}/models/stump/scene.gltf')
    new = [o for o in bpy.data.objects if o not in before]
    col = bpy.data.collections.new('Scan')
    root = bpy.data.objects.new('ScanRoot', None)
    for o in new:
        for c in list(o.users_collection): c.objects.unlink(o)
        col.objects.link(o)
        if o.parent is None: o.parent = root
    col.objects.link(root)
    root.location = C0; root.rotation_euler = (0, 0, math.pi)
    bpy.context.scene.collection.children.link(col)
    bpy.context.view_layer.update()
    meshes = [o for o in new if o.type == 'MESH']
    mats = set()
    for o in meshes:
        for s in o.material_slots:
            if s.material and s.material.name not in mats: mats.add(s.material.name); tweak_scan_mat(s.material)
    dg = bpy.context.evaluated_depsgraph_get()
    for o in meshes:
        SCAN['objs'].append((BVHTree.FromObject(o, dg), o.matrix_world.copy(), o.matrix_world.inverted()))
    if fill:
        offs = [(1.85, 0), (-1.85, 0), (0, 1.3), (0, -1.3), (1.85, 1.3), (-1.85, 1.3), (1.85, -1.3), (-1.85, -1.3),
                (0, 2.6), (1.85, 2.6), (-1.85, 2.6), (3.7, 0.65), (-3.7, 0.65), (3.7, 1.95), (-3.7, 1.95),
                (0.9, 0.65 + 2.6), (-0.9, 3.9), (0.95, -0.65), (-0.95, -0.65), (0.95, 1.95), (-0.95, 1.95)]
        for k, (dx, dy) in enumerate(offs):
            e = bpy.data.objects.new(f'Fill{k}', None); e.instance_type = 'COLLECTION'; e.instance_collection = col
            a = math.pi if k % 2 else 0.0
            if k == 17: a = 0.0
            if k == 18: a = math.pi          # keep fill-copy roots out of the action corridor
            M = (Matrix.Translation(Vector((C0.x * 0 + 0.4 + dx, 0.35 + dy, -0.007 * (1 + k % 3))))
                 @ Matrix.Rotation(a, 4, 'Z') @ Matrix.Translation(Vector((-0.4, -0.35, 0))))
            e.matrix_world = M; link(e)
    return col


def base_plane(z=-0.03):
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, z)); g = bpy.context.object
    m = mat_pbr_tex('Base', f'{AS}/tex/forest_leaves_02', scale=1 / 1.4)
    g.data.materials.append(m); return g


def bird_shadow(target, sun_ob, t0, t1, h=0.55, span=0.42):
    """dark bird silhouette (camera-invisible) sweeping between sun and target"""
    pts = [(0, 0.10), (0.06, 0.03), (0.5, 0.12), (0.22, -0.03), (0.06, -0.06), (0.03, -0.2), (-0.03, -0.2),
           (-0.06, -0.06), (-0.22, -0.03), (-0.5, 0.12), (-0.06, 0.03)]
    vs = [(0, 0, 0)] + [(x * span, y * span, 0) for x, y in pts]
    fs = [(0, i + 1, (i + 1) % len(pts) + 1) for i in range(len(pts))]
    me = bpy.data.meshes.new('Bird'); me.from_pydata(vs, [], fs)
    o = link(bpy.data.objects.new('Bird', me)); o.data.materials.append(mat_simple('BirdM', (0.02, 0.02, 0.02), 0.9))
    o.visible_camera = False; o.visible_glossy = False
    Ld = sun_ob.matrix_world.to_3x3() @ Vector((0, 0, -1)); Ld.normalize()
    base = Vector(target) - Ld * (h / -Ld.z)
    def upd(t):
        u = (t - t0) / (t1 - t0)
        p = base + Vector((-0.9 + 1.8 * u, 0.25 - 0.5 * u, 0))
        o.location = p; o.rotation_euler = (0, 0, math.atan2(-0.5, 1.8) - math.pi / 2)
        o.hide_render = not (0 <= u <= 1)
    UPD.append(upd)


def forest2(sun_rot=(48, 0, 130), sun_e=3.4, cover=0.5, hdri_rot=0.0, props=True, fill=True):
    scan_forest(fill)
    base_plane()
    world_hdri(f'{AS}/hdri/rainforest_trail.hdr', 0.6, hdri_rot, bg_strength=0.55)
    s = sun(sun_rot, sun_e, 1.0, col=(1.0, 0.93, 0.80))
    canopy(cover=cover)
    if props:
        for pr in (props if isinstance(props, list) else BG_PROPS): import_piece(*pr)
    return s


BG_PROPS = [
    ('fern_02', 'fern_02_b', (-0.45, 0.85, -0.02), (0, 0, 0.4), 0.8),
    ('fern_02', 'fern_02_c', (0.55, 1.05, -0.02), (0, 0, 2.0), 0.9),
    ('fern_02', 'fern_02_a', (0.05, 1.45, -0.02), (0, 0, 1.0), 1.0),
    ('fern_02', 'fern_02_d', (-1.1, 0.6, -0.02), (0, 0, 2.6), 0.9),
    ('fern_02', 'fern_02_b', (1.25, 0.7, -0.02), (0, 0, 4.0), 0.9),
    ('dry_branches_medium_01', 'dry_branches_medium_01_b', (0.25, 0.55, 0.01), (0, 0, 1.4), 0.6),
    ('rock_moss_set_01', 'rock_moss_set_01_rock02', (0.9, 1.6, -0.03), (0, 0, 1.0), 0.12),
]


def canopy(z=1.6, scale=3.0, cover=0.55):
    bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0, z)); o = bpy.context.object
    b = NB('Canopy')
    tc = b.n('ShaderNodeTexCoord'); nz = b.n('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = scale
    nz.inputs['Detail'].default_value = 6.0; nz.inputs['Roughness'].default_value = 0.62
    b.l(tc.outputs['Object'], nz.inputs['Vector'])
    mr = b.n('ShaderNodeMapRange'); mr.inputs[1].default_value = cover - 0.04; mr.inputs[2].default_value = cover + 0.04
    b.l(nz.outputs[0], mr.inputs[0])
    tr = b.n('ShaderNodeBsdfTransparent'); df = b.n('ShaderNodeBsdfDiffuse'); df.inputs[0].default_value = (0.02, 0.05, 0.01, 1)
    mx = b.n('ShaderNodeMixShader'); b.l(mr.outputs[0], mx.inputs[0]); b.l(df.outputs[0], mx.inputs[1]); b.l(tr.outputs[0], mx.inputs[2])
    b.l(mx.outputs[0], b.out.inputs[0])
    o.data.materials.append(b.m)
    o.visible_camera = False; o.visible_glossy = False; o.visible_diffuse = False
    return o


def ruler_tex(path):
    if os.path.exists(path): return path
    from PIL import Image, ImageDraw, ImageFont
    W, H = 3600, 300
    im = Image.new('RGB', (W, H), (232, 222, 196)); dr = ImageDraw.Draw(im)
    try: fnt = ImageFont.truetype(f'{AS}/fonts/Poppins-Bold.ttf', 54)
    except Exception: fnt = ImageFont.load_default()
    px_mm = W / 300.0
    for mm in range(0, 301):
        x = int(mm * px_mm) + 2
        h = 120 if mm % 10 == 0 else (80 if mm % 5 == 0 else 45)
        dr.line([(x, 0), (x, h)], fill=(25, 25, 25), width=5 if mm % 10 == 0 else 3)
        if mm % 10 == 0 and 0 < mm < 300:
            dr.text((x, 175), str(mm // 10), fill=(25, 25, 25), font=fnt, anchor='mm')
    dr.text((W - 160, 250), 'cm', fill=(25, 25, 25), font=fnt, anchor='mm')
    im.save(path); return path


def hsm(x, y0=0.0):
    return sum(roll_ground(x + d, y0) for d in (-0.02, -0.01, 0.0, 0.01, 0.02)) / 5.0


# ------------------------------------------------------------------ flying pose
def pose_fly(t, amp_y=0.017, amp_z=0.007, lam=0.105, kt=6.5, pitch=0.10):
    """head at origin heading +X, body trails with travelling S-waves (flying-snake style)"""
    s = np.linspace(0, L * 1.35, 520)
    env = smooth(s / 0.04)
    ph = 2 * math.pi * s / lam - kt * t
    x = -s * math.cos(pitch); z = -s * math.sin(pitch)
    y = amp_y * env * np.sin(ph)
    z = z + amp_z * env * np.sin(2 * ph + 0.8) + 0.004 * env
    pts = np.stack([x, y, z], 1)
    return resample(pts, np.tile([0, 0, 1.0], (len(pts), 1)))


def at(pose, off, yaw=0.0):
    return place(pose, yaw, off)


def roll_world(x, th, y0=0.0, hop=0.0, head_up=1.0, open_=0.0, ground=True):
    global Z0
    Z0 = 0.0
    P, D = pose_roll(x, th, hop=hop, head_up=head_up, open_=open_)
    h = roll_ground(x, y0) if ground else 0.0
    P = P.copy(); P[:, 1] += y0; P[:, 2] += h
    P = lift_clamp(P, h + hop)
    return P, D, h


# ------------------------------------------------------------------ shots
UPD = []


def T_(f): return (f - 1) / FPS


def shot_S01():
    """HOOK: snake sails through the air in slow motion, backlit"""
    forest2(sun_rot=(62, 0, 196), sun_e=3.8, cover=0.45)
    sn = Snake(); cam = Cam(58, 4.5)
    def upd(t):
        xh = -0.13 + 0.085 * t
        zg = gz(xh - 0.05, 0.0)
        zc = zg + 0.050 + 0.018 * math.sin(math.pi * t / 2.8)
        P, D = pose_fly(t, amp_y=0.019, amp_z=0.008)
        P = P + np.array([xh, 0.0, zc]); sn.update(P, D)
        c = Vector((xh - 0.055, 0.0, zc - 0.004))
        loc = Vector((xh + 0.07 - 0.01 * t, -0.185, zc - 0.012))
        cam.set(loc, c, focus=(Vector(P[30]) - loc).length)
        TRACK['head'] = Vector(P[0]); TRACK['mid'] = Vector(P[150])
    UPD.append(upd)


def shot_S02():
    """side tracking: wheel roll, then big airborne hops"""
    forest2(sun_rot=(52, 0, 160))
    sn = Snake(); cam = Cam(70, 6.0)
    rt = RollTrack(lambda t: 0.15 + 0.03 * ss(2.3, 2.6, t), x0=-0.30)
    def hp_of(t, th):
        h = hop_of(th, 0.004) * (1 - ss(2.2, 2.45, t))
        for a, b in ((2.45, 3.35), (3.5, 4.4)):
            if a <= t <= b: h += 0.03 * math.sin(math.pi * (t - a) / (b - a))
        return h
    def upd(t):
        x = rt.x(t); th = rt.theta(t); hp = hp_of(t, th)
        op = 0.3 * sum(math.sin(math.pi * (t - a) / (b - a)) for a, b in ((2.45, 3.35), (3.5, 4.4)) if a <= t <= b)
        P, D, h = roll_world(x, th, hop=hp, open_=op); sn.update(P, D)
        cx = x + 0.012
        zc = hsm(x) + 0.026 + 0.45 * hp
        cam.set((cx - 0.01, -0.185, zc + 0.012), (cx + 0.004, 0, zc), focus=0.186)
        TRACK['hub'] = Vector((x, 0, h + 0.025 + hp)); TRACK['head'] = Vector(P[0])
    UPD.append(upd)


def shot_S03():
    """macro head close-up on the litter, slow slither, orbiting camera"""
    forest2(sun_rot=(42, 0, 100))
    sn = Snake(); cam = Cam(85, 7.0)
    def upd(t):
        global Z0
        Z0 = 0.0
        xh = -0.03 + 0.012 * t
        P, D = pose_slither(xh, A=0.012, lam=0.08, lift=0.006)
        P = drape(P); sn.update(P, D)
        head = Vector(P[4])
        ang = math.radians(-62 + 10 * t)
        d = 0.125 - 0.004 * t
        loc = head + Vector((math.cos(ang) * d, math.sin(ang) * d, 0.03 - 0.0015 * t))
        cam.set(loc, head + Vector((-0.014, 0, -0.001)), focus=(head - loc).length)
        TRACK['head'] = head; TRACK['collar'] = Vector(P[int(0.063 * NR)])
    UPD.append(upd)


def ruler_obj(x0, y, length=0.30):
    bpy.ops.mesh.primitive_cube_add(size=1); ru = bpy.context.object
    ru.scale = (length, 0.03, 0.002)
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.uv.cube_project(cube_size=1.0); bpy.ops.object.mode_set(mode='OBJECT')
    rb = NB('Ruler'); rp = rb.n('ShaderNodeBsdfPrincipled'); rp.inputs['Roughness'].default_value = 0.4
    rp.inputs['Coat Weight'].default_value = 0.3
    tco = rb.n('ShaderNodeTexCoord')
    it = rb.n('ShaderNodeTexImage', image=img(ruler_tex(f'{AS}/ruler.png'))); rb.l(tco.outputs['Generated'], it.inputs[0])
    rb.l(it.outputs[0], rp.inputs['Base Color']); rb.l(rp.outputs[0], rb.out.inputs[0])
    ru.data.materials.append(rb.m)
    zt = max(gz(x0 + length * k / 30, y + dy) for k in range(31) for dy in (-0.012, 0, 0.012))
    ru.location = (x0 + length / 2, y, zt + 0.001)
    return ru, zt + 0.002


def shot_S04():
    """snake stretched beside a ruler on the litter (length)"""
    forest2(sun_rot=(58, 0, 120), cover=0.42)
    X0 = -0.135
    ru, zr = ruler_obj(X0, 0.034)
    sn = Snake(); cam = Cam(50, 5.6)
    def upd(t):
        global Z0
        Z0 = 0.0
        xh = 0.032 + 0.004 * t
        P, D = pose_slither(xh, A=0.006, lam=0.09, lift=0.004)
        P = drape(P); sn.update(P, D)
        cx = -0.05 + 0.012 * t
        loc = Vector((cx - 0.01, -0.15, 0.175 - 0.006 * t))
        tgt = Vector((cx, 0.012, 0.02))
        cam.set(loc, tgt, focus=(tgt - loc).length)
        TRACK['head'] = Vector(P[0]); TRACK['tail'] = Vector(P[-1])
        TRACK['r0'] = Vector((X0, 0.034, zr)); TRACK['r16'] = Vector((X0 + 0.165, 0.034, zr))
    UPD.append(upd)


def pocket_scale(zb):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, zb + 0.009)); body = bpy.context.object
    body.scale = (0.085, 0.085, 0.018)
    bv = body.modifiers.new('b', 'BEVEL'); bv.width = 0.006; bv.segments = 6; bv.limit_method = 'NONE'
    body.data.materials.append(mat_simple('ScaleBody', (0.015, 0.015, 0.017), rough=0.3, coat=0.6))
    bpy.ops.mesh.primitive_cylinder_add(radius=0.034, depth=0.003, location=(0, 0.005, zb + 0.0195), vertices=96); plat = bpy.context.object
    bpy.ops.object.shade_smooth()
    pm = NB('Steel'); pp = pm.n('ShaderNodeBsdfPrincipled'); pp.inputs['Base Color'].default_value = (0.75, 0.75, 0.76, 1)
    pp.inputs['Metallic'].default_value = 1.0; pp.inputs['Roughness'].default_value = 0.22
    pm.l(pp.outputs[0], pm.out.inputs[0]); plat.data.materials.append(pm.m)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, -0.0395, zb + 0.0115)); lcd = bpy.context.object
    lcd.scale = (0.05, 0.006, 0.012)
    lcd.data.materials.append(mat_simple('LCD', (0.25, 0.32, 0.26), rough=0.15, emis=(0.35, 0.55, 0.38), es=0.6))
    bpy.ops.object.text_add(location=(0.022, -0.0428, zb + 0.0075)); tx = bpy.context.object
    tx.rotation_euler = (math.radians(90), 0, 0)
    try: tx.data.font = bpy.data.fonts.load(f'{AS}/fonts/Poppins-Bold.ttf')
    except Exception: pass
    tx.data.size = 0.0105; tx.data.align_x = 'RIGHT'; tx.data.extrude = 0.0002
    tx.data.materials.append(mat_simple('Digits', (0.01, 0.012, 0.01), rough=0.4))
    bpy.ops.object.text_add(location=(0.0235, -0.0428, zb + 0.0075)); tg = bpy.context.object
    tg.rotation_euler = (math.radians(90), 0, 0); tg.data.size = 0.006; tg.data.body = 'g'
    tg.data.materials.append(mat_simple('Digits2', (0.01, 0.012, 0.01), rough=0.4))
    return tx


def shot_S05():
    """coiled on a pocket scale -> 4.0 g"""
    forest2(sun_rot=(55, 0, 120), cover=0.45)
    zb = max(gz(dx, dy) for dx in (-0.04, 0, 0.04) for dy in (-0.04, 0, 0.04)) - 0.002
    tx = pocket_scale(zb)
    sn = Snake(); cam = Cam(50, 4.5)
    def upd(t):
        global Z0
        Z0 = zb + 0.021
        P, D = place(pose_coil(0, 0, rot=0.6 + 0.12 * t), 0.0, (0, 0.005, 0))
        Z0 = 0.0
        sn.update(P, D)
        g = 4.0 * ss(0.25, 1.25, t) + 0.12 * math.sin(t * 31) * (1 - ss(1.1, 1.35, t)) * ss(0.25, 0.4, t)
        g = round(max(0.0, g), 1) if t < 1.35 else 4.0
        tx.data.body = f'{g:.1f}'
        ang = math.radians(-112 + 5 * t)
        d = 0.185 - 0.012 * t
        tgt = Vector((0.0, -0.004, zb + 0.022))
        loc = tgt + Vector((math.cos(ang) * d, math.sin(ang) * d, 0.085 - 0.006 * t))
        cam.set(loc, tgt, focus=(Vector((0, 0.005, zb + 0.025)) - loc).length)
        TRACK['lcd'] = Vector((0.0, -0.045, zb + 0.012)); TRACK['coil'] = Vector((0, 0.005, zb + 0.03))
    UPD.append(upd)


def shot_S06():
    """danger (bird shadow) -> loop forms -> head up -> starts rolling"""
    s = forest2(sun_rot=(46, 0, 140))
    bird_shadow((0.02, 0.0, 0.0), s, 0.05, 1.25)
    sn = Snake(); cam = Cam(50, 4.0)
    T_ROLL = 5.6
    rt = RollTrack(lambda t: 0.0 if t < T_ROLL else 0.10 * ss(T_ROLL, T_ROLL + 0.9, t), x0=0.0)
    def upd(t):
        global Z0
        Z0 = 0.0
        x = rt.x(t); th = rt.theta(t)
        rest = pose_rest_c(0.02, 0.9)
        rest = (rest[0] + np.array([0.035, 0, 0]), rest[1])
        flinch = 0.004 * math.sin(math.pi * ss(0.55, 1.0, t)) * (1 - ss(1.0, 1.3, t))
        rest = (rest[0] + np.array([0, 0, 0]) + np.outer(np.exp(-(SG / 0.15) ** 2), [0, 0, flinch]), rest[1])
        w = ss(1.3, 3.6, t)
        Pr, Dr, h = roll_world(x, th, head_up=0.25 + 0.75 * ss(3.7, 5.0, t), hop=hop_of(th, 0.004) * ss(T_ROLL + 0.4, T_ROLL + 1.0, t))
        Pd = drape(rest[0])
        P, D = blend((Pd, rest[1]), (Pr, Dr), w)
        sn.update(P, D)
        ang = math.radians(-122 + 6 * t)
        d = 0.225 - 0.013 * t
        c = Vector((0.012 - 0.03 * (1 - ss(1.3, 3.6, t)) + 0.5 * x, 0, h + 0.022))
        loc = c + Vector((math.cos(ang) * d, math.sin(ang) * d, 0.085 - 0.006 * t))
        cam.set(loc, c, focus=(c - loc).length)
        TRACK['hub'] = Vector(P[200]); TRACK['head'] = Vector(P[0]); TRACK['tail'] = Vector(P[-1])
    UPD.append(upd)


def shot_S07():
    """side slow-mo: roll, tail push, then launches and FLIES through the air"""
    forest2(sun_rot=(52, 0, 175), cover=0.48)
    sn = Snake(); cam = Cam(70, 4.0)
    rt = RollTrack(lambda t: 0.075 + 0.035 * ss(3.0, 3.6, t), x0=-0.16)
    A0, A1 = 3.05, 5.35
    def upd(t):
        x = rt.x(t); th = rt.theta(t)
        hp = 0.052 * math.sin(math.pi * min(1, max(0, (t - A0) / (A1 - A0)))) ** 1.2 + hop_of(th, 0.003) * (1 - ss(2.8, 3.05, t))
        P, D, h = roll_world(x, th, hop=hp, open_=0.25 * ss(1.2, 2.6, t) * (1 - ss(3.0, 3.4, t)))
        wf = ss(3.3, 3.75, t)
        if wf > 0:
            Pf, Df = pose_fly(t - 3.3, amp_y=0.016, amp_z=0.007)
            Pf = Pf + P[0] + np.array([0.004, 0, 0.004 * wf])
            P, D = blend((P, D), (Pf, Df), wf)
        sn.update(P, D)
        cx = (x + 0.016) * (1 - wf) + (P[150][0] + 0.012) * wf
        zc = hsm(x) + 0.025 + 0.75 * hp
        dd = 0.20 + 0.07 * wf
        cam.set((cx, -dd, zc + 0.016), (cx + 0.012 * (1 - wf), 0, zc), focus=dd + 0.001)
        TRACK['hub'] = Vector((x, 0, h + 0.025 + hp)); TRACK['head'] = Vector(P[0]); TRACK['tail'] = Vector(P[-1])
    UPD.append(upd)


def shot_S08():
    """head-lock camera: head steady, body whirls"""
    forest2(sun_rot=(45, 0, 120))
    sn = Snake(); cam = Cam(70, 5.6)
    rt = RollTrack(lambda t: 0.20, x0=-0.42)
    def upd(t):
        x = rt.x(t); th = rt.theta(t)
        P, D, h = roll_world(x, th, hop=hop_of(th, 0.004)); sn.update(P, D)
        head = Vector(P[6])
        hh = Vector((head.x, head.y, hsm(x) + (head.z - h)))
        ang = math.radians(-62 + 4 * t)
        d = 0.098
        loc = hh + Vector((math.cos(ang) * d, math.sin(ang) * d, 0.02))
        cam.set(loc, hh + Vector((-0.006, 0.0, -0.009)), focus=(head - loc).length)
        TRACK['head'] = head; TRACK['hub'] = Vector((x, 0, h + 0.025))
    UPD.append(upd)


def sandpaper_mat():
    b = NB('Sandpaper'); p = b.n('ShaderNodeBsdfPrincipled')
    tc = b.n('ShaderNodeTexCoord')
    vo = b.n('ShaderNodeTexVoronoi'); vo.inputs['Scale'].default_value = 1800; b.l(tc.outputs['Object'], vo.inputs['Vector'])
    nz = b.n('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 60; nz.inputs['Detail'].default_value = 3
    b.l(tc.outputs['Object'], nz.inputs['Vector'])
    col = b.mix(vo.outputs['Distance'], (0.075, 0.065, 0.055), (0.022, 0.02, 0.018))
    col = b.mix(b.math('MULTIPLY', nz.outputs[0], 0.35), col, (0.045, 0.04, 0.035))
    b.l(col, p.inputs['Base Color']); p.inputs['Roughness'].default_value = 0.88
    bp = b.n('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.7; bp.inputs['Distance'].default_value = 0.00025
    b.l(vo.outputs['Distance'], bp.inputs['Height']); b.l(bp.outputs[0], p.inputs['Normal'])
    b.l(p.outputs[0], b.out.inputs[0]); return b.m


def lab(track_len=2.2):
    """lab bench + sandpaper track + acrylic walls"""
    world_hdri(f'{AS}/hdri/studio_small_09.hdr', 0.45, 0.5, bg_strength=0.10)
    bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0, -0.0045)); tb = bpy.context.object
    tb.data.materials.append(mat_pbr_tex('Bench', f'{AS}/tex/wood_table_001', scale=1 / 0.9, rough_mul=0.9))
    bpy.ops.mesh.primitive_cube_add(size=1, location=(track_len / 2 - 0.3, 0, -0.002)); tr = bpy.context.object
    tr.scale = (track_len, 0.20, 0.004); tr.data.materials.append(sandpaper_mat())
    gl = NB('Acrylic'); gp = gl.n('ShaderNodeBsdfPrincipled'); gp.inputs['Transmission Weight'].default_value = 1.0
    gp.inputs['Roughness'].default_value = 0.02; gp.inputs['IOR'].default_value = 1.49; gl.l(gp.outputs[0], gl.out.inputs[0])
    for y in (-0.103, 0.103):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(track_len / 2 - 0.3, y, 0.04)); w = bpy.context.object
        w.scale = (track_len, 0.004, 0.085); w.data.materials.append(gl.m)
    for xx in (-0.2, 0.5, 1.2):
        area((xx, 0.05, 0.9), (0, 0, 0), 0.6, 9, (1, 0.96, 0.9), sy=0.25)
    area((0.5, 0.9, 0.5), (-60, 0, 0), 2.0, 10, (0.6, 0.75, 1.0))


def hs_camera(loc, look):
    root = link(bpy.data.objects.new('HSCam', None)); root.location = loc
    blk = mat_simple('CamBody', (0.02, 0.02, 0.022), 0.35, coat=0.4); red = mat_simple('Red', (0.6, 0.02, 0.02), 0.3)
    glass = mat_simple('Lens', (0.01, 0.01, 0.015), 0.02, coat=1.0)
    def add(ob, m):
        ob.data.materials.append(m); ob.parent = root; return ob
    bpy.ops.mesh.primitive_cube_add(size=1); b = add(bpy.context.object, blk); b.scale = (0.09, 0.09, 0.10)
    bv = b.modifiers.new('b', 'BEVEL'); bv.width = 0.006; bv.segments = 4
    bpy.ops.mesh.primitive_cylinder_add(radius=0.03, depth=0.07, location=(0, 0, -0.08)); add(bpy.context.object, blk)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.026, depth=0.004, location=(0, 0, -0.116)); add(bpy.context.object, glass)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0.035, 0.046, 0.03)); r = add(bpy.context.object, red); r.scale = (0.012, 0.004, 0.012)
    d = (Vector(look) - Vector(loc)).normalized()
    root.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    return root


def tripod(top):
    m = mat_simple('Tripod', (0.05, 0.05, 0.055), 0.4, metal=0.8)
    for k in range(3):
        a = k * 2 * math.pi / 3
        sp = 0.35 * top[2] + 0.03
        foot = Vector((top[0] + math.cos(a) * sp, top[1] + math.sin(a) * sp, -0.004))
        mid = (Vector(top) + foot) / 2; ln = (Vector(top) - foot).length
        bpy.ops.mesh.primitive_cylinder_add(radius=0.008, depth=ln, location=mid); o = bpy.context.object
        o.rotation_euler = (Vector(top) - foot).to_track_quat('Z', 'Y').to_euler(); o.data.materials.append(m)


def shot_S09():
    """race: slithering lane vs rolling lane (4x); camera tracks the roller"""
    lab()
    s1 = Snake('Slither'); s2 = Snake('Roller'); cam = Cam(62, 6.0)
    V = 0.20
    rt = RollTrack(lambda t: V * ss(0.5, 1.0, t), x0=-0.10)
    st = RollTrack(lambda t: V / 4 * ss(0.5, 1.0, t), x0=0.0)
    def upd(t):
        global Z0
        Z0 = 0.0
        xh = st.x(t)
        P1 = pose_slither(xh, A=0.012, lam=0.07, lift=0.003, phase=0.0, yc=0.045); s1.update(*P1)
        x = rt.x(t); th = rt.theta(t)
        P2, D2, h = roll_world(x, th, y0=-0.04, hop=hop_of(th, 0.004), ground=False); s2.update(P2, D2)
        cx = x + 0.02
        cam.set((cx - 0.04, -0.215, 0.115), (cx + 0.01, 0.0, 0.0), focus=0.24)
        TRACK['roll'] = Vector(P2[0]); TRACK['slither'] = Vector(P1[0][0])
    UPD.append(upd)


def shot_S10():
    """roll down the track; body-length markers"""
    lab()
    sn = Snake(); cam = Cam(50, 5.6)
    rt = RollTrack(lambda t: 0.40, x0=-0.25)
    mk = mat_simple('Marker', (0.95, 0.75, 0.05), 0.4, emis=(1, 0.75, 0.1), es=1.5)
    for k in range(1, 14):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(-0.25 + k * L, 0.06, 0.0005)); o = bpy.context.object
        o.scale = (0.003, 0.03, 0.001); o.data.materials.append(mk)
    def upd(t):
        x = rt.x(t); th = rt.theta(t)
        P, D, h = roll_world(x, th, hop=hop_of(th, 0.005), ground=False); sn.update(P, D)
        cx = x + 0.03
        cam.set((cx - 0.05, -0.26, 0.15), (cx + 0.03, 0.02, 0.0), focus=0.29)
        TRACK['head'] = Vector(P[0])
        for k in range(1, 14): TRACK[f'm{k}'] = Vector((-0.25 + k * L, 0.06, 0.0))
    UPD.append(upd)


def shot_S11():
    """lab with two high-speed cameras, reveal down to the snake"""
    lab()
    sn = Snake(); cam = Cam(46, 5.0)
    hs_camera((0.35, 0.0, 0.75), (0.35, 0.0, 0.0)); tripod((0.35, 0.0, 0.70))
    hs_camera((0.35, -0.55, 0.12), (0.35, 0.0, 0.03)); tripod((0.35, -0.55, 0.07))
    rt = RollTrack(lambda t: 0.12, x0=0.0)
    def upd(t):
        x = rt.x(t); th = rt.theta(t)
        P, D, h = roll_world(x, th, hop=hop_of(th, 0.004), ground=False); sn.update(P, D)
        k = ss(0.4, 2.4, t)
        loc = Vector((0.64 - 0.06 * k, -0.30 + 0.04 * k, 0.11 - 0.035 * k))
        a0 = Vector((0.35, -0.55, 0.12)); a1 = Vector((x + 0.02, 0, 0.02))
        tgt = a0 + (a1 - a0) * k
        cam.set(loc, tgt, focus=(a0 - loc).length * (1 - k) + (a1 - loc).length * k)
        TRACK['head'] = Vector(P[0]); TRACK['cam1'] = Vector((0.35, 0, 0.75)); TRACK['cam2'] = Vector((0.35, -0.55, 0.12))
    UPD.append(upd)


def shot_S12A():
    """split top: Pseudorabdion rolls (half-height render)"""
    bpy.context.scene.render.resolution_y = 960
    lab()
    sn = Snake(); cam = Cam(60, 5.0)
    rt = RollTrack(lambda t: 0.10, x0=-0.10)
    def upd(t):
        x = rt.x(t); th = rt.theta(t)
        P, D, h = roll_world(x, th, hop=hop_of(th, 0.004), ground=False); sn.update(P, D)
        cx = x + 0.012
        cam.set((cx - 0.012, -0.17, 0.05), (cx, 0, 0.022), focus=0.172)
        TRACK['head'] = Vector(P[0])
    UPD.append(upd)


def shot_S12B():
    """split bottom: Calamaria just slithers"""
    bpy.context.scene.render.resolution_y = 960
    lab()
    sn = Snake('Calamaria', mat=snake_material('Cal', cal=True)); cam = Cam(60, 5.0)
    def upd(t):
        global Z0
        Z0 = 0.0
        xh = 0.02 + 0.03 * t
        P, D = pose_slither(xh, A=0.013, lam=0.075, lift=0.004, phase=0.0); sn.update(P, D)
        cx = xh - 0.06
        cam.set((cx + 0.01, -0.20, 0.065), (cx, 0, 0.004), focus=0.205)
        TRACK['head'] = Vector(P[0])
    UPD.append(upd)


def shot_S13():
    """roll ends -> slithers under a bark piece and hides"""
    forest2(sun_rot=(50, 0, 140))
    BX = 0.20
    zb = max(gz(BX + dx, dy) for dx in (-0.12, -0.06, 0, 0.06, 0.12) for dy in (-0.03, 0, 0.03))
    bark = import_piece('bark_debris_01', 'bark_debris_01_c', (BX, 0.004, zb + 0.004), (0, 0, math.pi / 2 + 0.06), 0.55)
    sn = Snake(); cam = Cam(50, 5.0)
    TS = 1.35
    rt = RollTrack(lambda t: 0.15 * (1 - ss(TS - 0.4, TS + 0.1, t)), x0=-0.28)
    def upd(t):
        global Z0
        Z0 = 0.0
        x = rt.x(t); th = rt.theta(t)
        Pr, Dr, h = roll_world(x, th, hop=hop_of(th, 0.004) * (1 - ss(TS - 0.5, TS, t)), head_up=1 - 0.6 * ss(TS - 0.3, TS + 0.4, t))
        xh0 = rt.x(TS) + 1.55 * RL + 0.06 * L
        xh = xh0 + 0.075 * max(0.0, t - TS - 0.15) * ss(TS, TS + 0.7, t + 0.3)
        Ps, Ds = pose_slither(xh, A=0.011, lam=0.08, lift=0.004)
        Ps = drape(Ps)
        w = ss(TS, TS + 0.7, t)
        P, D = blend((Pr, Dr), (Ps, Ds), w)
        sn.update(P, D)
        hx = (1 - w) * (x + 0.04) + w * xh
        tgt = Vector((min(max(hx, -0.10), 0.20) - 0.035, 0.0, 0.028))
        loc = tgt + Vector((-0.055, -0.155, 0.06))
        cam.set(loc, tgt, focus=(Vector((min(xh, BX), 0, 0.03)) - loc).length)
        TRACK['head'] = Vector(P[0]); TRACK['bark'] = Vector((BX, 0, zb + 0.03))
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
        d[k] = [round(co.x * 1080, 1), round((1 - co.y) * sc.render.resolution_y, 1), round(co.z, 3)]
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
