"""reel50 dwarf reed snake - Blender 4.2 Cycles shots.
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
SHOTS = {'S01': (0, 80), 'S02': (80, 182), 'S03': (182, 315), 'S04': (315, 432), 'S05': (432, 590),
         'S06': (590, 755), 'S07': (755, 932), 'S08': (932, 1100), 'S09': (1100, 1225), 'S10': (1225, 1440)}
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


def snake_material(name='Snake'):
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
    dors = b.mix(nz.outputs[0], (0.032, 0.016, 0.012), (0.058, 0.028, 0.020))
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
        p.inputs['Thin Film Thickness'].default_value = 250.0; p.inputs['Thin Film IOR'].default_value = 1.45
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


# ------------------------------------------------------------------ environments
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


def forest_ground(size=3.0, tex_size=1.4, disp=0.006):
    global Z0
    bpy.ops.mesh.primitive_plane_add(size=size); g = bpy.context.object
    b = NB('Ground'); p = b.n('ShaderNodeBsdfPrincipled')
    tc = b.n('ShaderNodeTexCoord'); mp = b.n('ShaderNodeMapping'); s = 1.0 / tex_size
    mp.inputs['Scale'].default_value = (s, s, s); b.l(tc.outputs['Object'], mp.inputs[0])
    mp2 = b.n('ShaderNodeMapping'); mp2.inputs['Scale'].default_value = (s * 0.8, s * 0.8, s); mp2.inputs['Rotation'].default_value = (0, 0, 0.7)
    b.l(tc.outputs['Object'], mp2.inputs[0])
    T1 = f'{AS}/tex/leaves_forest_ground'; T2 = f'{AS}/tex/forest_leaves_02'
    def tx(folder, m, fn, nc=False):
        n = b.n('ShaderNodeTexImage', image=img(f'{folder}/{fn}', nc)); b.l(m.outputs[0], n.inputs[0]); return n.outputs[0]
    nz = b.n('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 1.6; nz.inputs['Detail'].default_value = 4
    b.l(tc.outputs['Object'], nz.inputs['Vector'])
    mk = b.n('ShaderNodeMapRange'); mk.inputs[1].default_value = 0.45; mk.inputs[2].default_value = 0.6; b.l(nz.outputs[0], mk.inputs[0])
    m = mk.outputs[0]
    col = b.mix(m, tx(T1, mp, 'diff.jpg'), tx(T2, mp2, 'diff.jpg'))
    # slight damp/darken + saturation toward tropical
    hsv = b.n('ShaderNodeHueSaturation'); hsv.inputs['Saturation'].default_value = 1.05; hsv.inputs['Value'].default_value = 0.85
    b.l(col, hsv.inputs['Color']); b.l(hsv.outputs[0], p.inputs['Base Color'])
    r = b.mix(m, tx(T1, mp, 'rough.jpg', True), tx(T2, mp2, 'rough.jpg', True)); b.l(r, p.inputs['Roughness'])
    nmix = b.mix(m, tx(T1, mp, 'nor.jpg', True), tx(T2, mp2, 'nor.jpg', True))
    nm = b.n('ShaderNodeNormalMap'); b.l(nmix, nm.inputs['Color']); b.l(nm.outputs[0], p.inputs['Normal'])
    dmix = b.mix(m, tx(T1, mp, 'disp.png', True), tx(T2, mp2, 'disp.png', True))
    dn = b.n('ShaderNodeDisplacement'); dn.inputs['Midlevel'].default_value = 0.5; dn.inputs['Scale'].default_value = disp
    b.l(dmix, dn.inputs['Height']); b.l(dn.outputs[0], b.out.inputs['Displacement'])
    set_disp_method(b.m)
    p.inputs['Specular IOR Level'].default_value = 0.4
    b.l(p.outputs[0], b.out.inputs[0])
    g.data.materials.append(b.m)
    md = g.modifiers.new('sub', 'SUBSURF'); md.subdivision_type = 'SIMPLE'; md.levels = 1; md.render_levels = 1
    try: g.cycles.use_adaptive_subdivision = True
    except Exception: pass
    Z0 = 0.0
    return g


def forest(props=True, hdri_rot=0.0, sun_rot=(48, 0, 130), sun_e=3.2, cover=0.52):
    forest_ground()
    world_hdri(f'{AS}/hdri/rainforest_trail.hdr', 0.55, hdri_rot, bg_strength=0.9)
    sun(sun_rot, sun_e, 1.2)
    canopy(cover=cover)
    if props:
        P = props if isinstance(props, list) else DEFAULT_PROPS
        for pr in P: import_piece(*pr)


DEFAULT_PROPS = [
    ('fern_02', 'fern_02_b', (-0.35, 0.75, 0), (0, 0, 0.4), 0.8),
    ('fern_02', 'fern_02_c', (0.40, 0.95, 0), (0, 0, 2.0), 0.9),
    ('fern_02', 'fern_02_a', (0.05, 1.3, 0), (0, 0, 1.0), 1.0),
    ('rock_moss_set_01', 'rock_moss_set_01_rock02', (0.55, 0.55, -0.02), (0, 0, 1.0), 0.15),
    ('root_cluster_01', 'root_cluster_01', (-0.45, 0.45, -0.01), (0, 0, 2.6), 0.15),
    ('bark_debris_01', 'bark_debris_01_c', (0.10, 0.16, 0.0), (0, 0, 1.3), 0.6),
    ('bark_debris_01', 'bark_debris_01_b', (-0.18, 0.12, 0.0), (0, 0, 0.4), 0.6),
]


# ------------------------------------------------------------------ shots
UPD = []          # per-frame callbacks f(t_local_seconds)


def T_(f): return (f - 1) / FPS


def shot_S01():
    """hook: snake rolls toward low camera (3/4 view), passes close"""
    forest(props=[DEFAULT_PROPS[0], DEFAULT_PROPS[1], DEFAULT_PROPS[2], ('fern_02', 'fern_02_d', (-0.9, 0.35, 0), (0, 0, 1.0), 0.8),
                  ('bark_debris_01', 'bark_debris_01_b', (-0.35, 0.2, 0.0), (0, 0, 0.4), 0.6)], sun_rot=(50, 0, 200))
    sn = Snake(); cam = Cam(85, 5.0)
    rt = RollTrack(lambda t: 0.22, x0=-0.27)
    def upd(t):
        x = rt.x(t); th = rt.theta(t)
        P = pose_roll(x, th, hop=hop_of(th, 0.006)); sn.update(*P)
        hub = Vector((x, 0, 0.026))
        loc = Vector((0.50, -0.17, 0.055))
        tgt = hub + Vector((0.03, 0, 0.002))
        cam.set(loc, tgt, focus=(hub - loc).length)
        TRACK['hub'] = hub; TRACK['head'] = Vector(P[0][0])
    UPD.append(upd)


def shot_S02():
    """side slow-mo track of the wheel"""
    forest(sun_rot=(50, 0, 160))
    sn = Snake(); cam = Cam(85, 7.0)
    rt = RollTrack(lambda t: 0.16, x0=-0.25)
    def upd(t):
        x = rt.x(t); th = rt.theta(t)
        P = pose_roll(x, th, hop=hop_of(th, 0.005)); sn.update(*P)
        hub = Vector((x, 0.0, 0.025))
        cx = x - 0.02 + 0.03 * t / 4
        cam.set((cx, -0.20, 0.052), (cx + 0.03, 0, 0.022), focus=0.205)
        TRACK['hub'] = hub; TRACK['head'] = Vector(P[0][0])
    UPD.append(upd)


def shot_S03():
    """macro head close-up, slow slither, orbiting camera"""
    forest(sun_rot=(42, 0, 100))
    sn = Snake(); cam = Cam(85, 9.0)
    def upd(t):
        xh = -0.02 + 0.012 * t
        P = pose_slither(xh, A=0.012, lam=0.08, lift=0.005); sn.update(*P)
        head = Vector(P[0][4])
        ang = math.radians(-60 + 9 * t)
        d = 0.14 - 0.006 * t
        loc = head + Vector((math.cos(ang) * d, math.sin(ang) * d, 0.035 - 0.002 * t))
        cam.set(loc, head + Vector((-0.012, 0, 0.0)), focus=(head - loc).length)
        TRACK['head'] = head
    UPD.append(upd)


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


def shot_S04():
    """snake coiled on a digital pocket scale + ruler"""
    global Z0
    forest(props=True, sun_rot=(55, 0, 120), cover=0.45)
    # scale body
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.009)); body = bpy.context.object
    body.scale = (0.085, 0.085, 0.018)
    bv = body.modifiers.new('b', 'BEVEL'); bv.width = 0.006; bv.segments = 6; bv.limit_method = 'NONE'
    body.data.materials.append(mat_simple('ScaleBody', (0.015, 0.015, 0.017), rough=0.3, coat=0.6))
    bpy.ops.mesh.primitive_cylinder_add(radius=0.034, depth=0.003, location=(0, 0.005, 0.0195), vertices=96); plat = bpy.context.object
    bpy.ops.object.shade_smooth()
    pm = NB('Steel'); pp = pm.n('ShaderNodeBsdfPrincipled'); pp.inputs['Base Color'].default_value = (0.75, 0.75, 0.76, 1)
    pp.inputs['Metallic'].default_value = 1.0; pp.inputs['Roughness'].default_value = 0.22
    try: pp.inputs['Anisotropic'].default_value = 0.7
    except Exception: pass
    pm.l(pp.outputs[0], pm.out.inputs[0]); plat.data.materials.append(pm.m)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, -0.0395, 0.0115)); lcd = bpy.context.object
    lcd.scale = (0.05, 0.006, 0.012); lcd.rotation_euler = (math.radians(0), 0, 0)
    lcd.data.materials.append(mat_simple('LCD', (0.25, 0.32, 0.26), rough=0.15, emis=(0.35, 0.55, 0.38), es=0.6))
    bpy.ops.object.text_add(location=(0.022, -0.0428, 0.0075)); tx = bpy.context.object
    tx.rotation_euler = (math.radians(90), 0, 0)
    try: tx.data.font = bpy.data.fonts.load(f'{AS}/fonts/IBMPlexMono-Bold.ttf')
    except Exception: pass
    tx.data.size = 0.0105; tx.data.align_x = 'RIGHT'; tx.data.extrude = 0.0002
    tx.data.materials.append(mat_simple('Digits', (0.01, 0.012, 0.01), rough=0.4))
    bpy.ops.object.text_add(location=(0.0235, -0.0428, 0.0075)); tg = bpy.context.object
    tg.rotation_euler = (math.radians(90), 0, 0); tg.data.size = 0.006; tg.data.body = 'g'
    tg.data.materials.append(mat_simple('Digits2', (0.01, 0.012, 0.01), rough=0.4))
    # ruler
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0.0, 0.085, 0.0015)); ru = bpy.context.object
    ru.scale = (0.30, 0.03, 0.002)
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.uv.cube_project(cube_size=1.0); bpy.ops.object.mode_set(mode='OBJECT')
    rb = NB('Ruler'); rp = rb.n('ShaderNodeBsdfPrincipled'); rp.inputs['Roughness'].default_value = 0.45
    tco = rb.n('ShaderNodeTexCoord'); mpr = rb.n('ShaderNodeMapping')
    mpr.inputs['Location'].default_value = (0.5, 0.5, 0); mpr.inputs['Scale'].default_value = (1.0, 1.0, 1)
    rb.l(tco.outputs['Generated'], mpr.inputs[0])
    it = rb.n('ShaderNodeTexImage', image=img(ruler_tex(f'{AS}/ruler.png'))); rb.l(tco.outputs['Generated'], it.inputs[0])
    rb.l(it.outputs[0], rp.inputs['Base Color']); rb.l(rp.outputs[0], rb.out.inputs[0])
    ru.data.materials.append(rb.m); ru.rotation_euler = (0, 0, math.radians(-3))
    sn = Snake(); cam = Cam(55, 4.0)
    def upd(t):
        global Z0
        Z0 = 0.021
        w = ss(0.4, 2.2, t)
        coil = place(pose_coil(0, 0, rot=0.6 + 0.08 * t), 0.0, (0, 0.005, 0))
        Z0 = 0.0
        rest = place(pose_rest_c(0.02, 0.6), math.radians(160), (0.07, -0.02, 0.0))
        if t < 2.2:
            # arc up onto platform: lift mid blend
            P, D = blend(rest, coil, w)
            P = P.copy(); P[:, 2] += 0.018 * math.sin(math.pi * w) * np.sin(np.pi * SG) * 0.6
        else:
            P, D = coil
        sn.update(P, D)
        g = 4.0 * ss(2.3, 3.6, t) + 0.15 * math.sin(t * 30) * (1 - ss(3.4, 3.7, t)) * ss(2.3, 2.6, t)
        g = round(max(0.0, g), 1) if t < 3.7 else 4.0
        tx.data.body = f'{g:.1f}'
        ang = math.radians(-118 + 6 * t)
        d = 0.36 - 0.03 * t
        loc = Vector((math.cos(ang) * d, math.sin(ang) * d, 0.17 - 0.012 * t))
        tgt = Vector((0.0, 0.01, 0.018))
        cam.set(loc, tgt, focus=(tgt - loc).length)
        TRACK['lcd'] = Vector((0.0, -0.045, 0.012)); TRACK['ruler0'] = Vector((-0.15, 0.085, 0.003))
        TRACK['coil'] = Vector((0, 0.005, 0.03))
    UPD.append(upd)


def shot_S05():
    """danger -> loop forms -> head up -> starts rolling (slow motion 3/4 view)"""
    forest(sun_rot=(46, 0, 140))
    sn = Snake(); cam = Cam(55, 3.2)
    T_ROLL = 5.55
    rt = RollTrack(lambda t: 0.0 if t < T_ROLL else 0.11 * ss(T_ROLL, T_ROLL + 1.0, t), x0=0.0)
    def upd(t):
        x = rt.x(t); th = rt.theta(t)
        rest = pose_rest_c(0.02 + 0.06 * 0, 0.9)
        rest = (rest[0] + np.array([0.035, 0, 0]), rest[1])
        w = ss(1.7, 3.9, t)
        roll = pose_roll(x, th, head_up=0.25 + 0.75 * ss(4.3, 5.3, t), hop=hop_of(th, 0.004) * ss(T_ROLL + 0.5, T_ROLL + 1.2, t))
        P, D = blend(rest, roll, w)
        if 0 < w < 1:
            P = P.copy(); P[:, 2] = np.maximum(P[:, 2], Z0 + RX * 0.9)
        sn.update(P, D)
        hub = Vector((x, 0, 0.025))
        ang = math.radians(-125 + 7 * t)
        d = 0.23 - 0.008 * t
        c = Vector((0.01 + 0.5 * x, 0, 0.022))
        loc = c + Vector((math.cos(ang) * d, math.sin(ang) * d, 0.10 - 0.007 * t))
        cam.set(loc, c, focus=(c - loc).length)
        TRACK['hub'] = Vector(P[200]); TRACK['head'] = Vector(P[0]); TRACK['tail'] = Vector(P[-1])
    UPD.append(upd)


def shot_S06():
    """side view slow-mo: roll, tail push, airborne, next roll"""
    forest(sun_rot=(52, 0, 175), cover=0.5)
    sn = Snake(); cam = Cam(60, 3.2)
    rt = RollTrack(lambda t: 0.075, x0=-0.12)
    def upd(t):
        x = rt.x(t); th = rt.theta(t)
        hp = 0.017 * math.sin(math.pi * min(1, max(0, (t - 3.45) / 1.25))) ** 1.5 + hop_of(th, 0.003)
        P = pose_roll(x, th, hop=hp, open_=0.25 * ss(1.8, 3.2, t) * (1 - ss(4.2, 4.9, t))); sn.update(*P)
        cx = x * 0.85 + 0.01
        cam.set((cx, -0.25, 0.06), (cx + 0.02, 0, 0.026), focus=0.255)
        TRACK['hub'] = Vector((x, 0, 0.025)); TRACK['head'] = Vector(P[0][0]); TRACK['tail'] = Vector(P[0][-1])
    UPD.append(upd)


def shot_S07():
    """head-lock camera: head steady, body whirls"""
    forest(sun_rot=(45, 0, 120))
    sn = Snake(); cam = Cam(70, 5.6)
    rt = RollTrack(lambda t: 0.22, x0=-0.6)
    def upd(t):
        x = rt.x(t); th = rt.theta(t)
        P = pose_roll(x, th, hop=hop_of(th, 0.004)); sn.update(*P)
        head = Vector(P[0][6])
        ang = math.radians(-62 + 4 * t)
        d = 0.12
        loc = head + Vector((math.cos(ang) * d, math.sin(ang) * d, 0.022))
        cam.set(loc, head + Vector((-0.004, 0.0, -0.009)), focus=(head - loc).length)
        TRACK['head'] = head; TRACK['hub'] = Vector((x, 0, 0.025))
    UPD.append(upd)


def sandpaper_mat():
    b = NB('Sandpaper'); p = b.n('ShaderNodeBsdfPrincipled')
    tc = b.n('ShaderNodeTexCoord'); nz = b.n('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 3000; nz.inputs['Detail'].default_value = 2
    b.l(tc.outputs['Generated'], nz.inputs['Vector'])
    vo = b.n('ShaderNodeTexVoronoi'); vo.inputs['Scale'].default_value = 1500; b.l(tc.outputs['Generated'], vo.inputs['Vector'])
    col = b.mix(vo.outputs['Distance'], (0.10, 0.085, 0.07), (0.035, 0.03, 0.025))
    b.l(col, p.inputs['Base Color']); p.inputs['Roughness'].default_value = 0.85
    bp = b.n('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.6; bp.inputs['Distance'].default_value = 0.0002
    b.l(vo.outputs['Distance'], bp.inputs['Height']); b.l(bp.outputs[0], p.inputs['Normal'])
    b.l(p.outputs[0], b.out.inputs[0]); return b.m


def lab(track_len=2.2):
    """dark lab bench + sandpaper track + acrylic walls"""
    world_hdri(f'{AS}/hdri/studio_small_09.hdr', 0.35, 0.5, bg_strength=0.06)
    bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0, -0.0045)); tb = bpy.context.object
    bm = NB('Bench'); bp = bm.n('ShaderNodeBsdfPrincipled'); bp.inputs['Base Color'].default_value = (0.018, 0.018, 0.02, 1)
    bp.inputs['Roughness'].default_value = 0.28; tc = bm.n('ShaderNodeTexCoord'); nz = bm.n('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = 40; bm.l(tc.outputs['Object'], nz.inputs['Vector'])
    rr = bm.n('ShaderNodeMapRange'); rr.inputs[3].default_value = 0.45; rr.inputs[4].default_value = 0.65; bm.l(nz.outputs[0], rr.inputs[0])
    bm.l(rr.outputs[0], bp.inputs['Roughness']); bm.l(bp.outputs[0], bm.out.inputs[0]); tb.data.materials.append(bm.m)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(track_len / 2 - 0.3, 0, -0.002)); tr = bpy.context.object
    tr.scale = (track_len, 0.20, 0.004); tr.data.materials.append(sandpaper_mat())
    gl = NB('Acrylic'); gp = gl.n('ShaderNodeBsdfPrincipled'); gp.inputs['Transmission Weight'].default_value = 1.0
    gp.inputs['Roughness'].default_value = 0.02; gp.inputs['IOR'].default_value = 1.49; gl.l(gp.outputs[0], gl.out.inputs[0])
    for y in (-0.103, 0.103):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(track_len / 2 - 0.3, y, 0.04)); w = bpy.context.object
        w.scale = (track_len, 0.004, 0.085); w.data.materials.append(gl.m)
    for xx in (-0.2, 0.5, 1.2):
        area((xx, 0.05, 0.9), (0, 0, 0), 0.6, 14, (1, 0.96, 0.9), sy=0.25)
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


def shot_S08():
    """two lanes: slithering vs rolling (4x)"""
    lab()
    s1 = Snake('Slither'); s2 = Snake('Roller'); cam = Cam(26, 6.0)
    V = 0.20
    rt = RollTrack(lambda t: V * ss(0.4, 0.9, t), x0=-0.08)
    st = RollTrack(lambda t: V / 4 * ss(0.4, 0.9, t), x0=0.09)
    def upd(t):
        xh = st.x(t)
        P1 = pose_slither(xh, A=0.012, lam=0.07, lift=0.003, phase=0.0, yc=0.05)
        s1.update(*P1)
        x = rt.x(t); th = rt.theta(t)
        P2 = pose_roll(x, th, hop=hop_of(th, 0.004)); P2 = (P2[0] + np.array([0, -0.045, 0]), P2[1]); s2.update(*P2)
        cx = max(0.12, 0.5 * (x + xh) if x - xh < 0.45 else x - 0.2)
        cam.set((cx - 0.04, -0.23, 0.14), (cx + 0.02, 0.0, 0.0), focus=0.27)
        TRACK['roll'] = Vector(P2[0][0]); TRACK['slither'] = Vector(P1[0][0])
    UPD.append(upd)


def shot_S09():
    """roll down the track; body-length markers"""
    lab()
    sn = Snake(); cam = Cam(30, 5.6)
    rt = RollTrack(lambda t: 0.42, x0=-0.25)
    mk = mat_simple('Marker', (0.95, 0.75, 0.05), 0.4, emis=(1, 0.75, 0.1), es=1.5)
    for k in range(1, 14):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(-0.25 + k * L, 0.098, 0.0005)); o = bpy.context.object
        o.scale = (0.003, 0.012, 0.001); o.data.materials.append(mk)
    def upd(t):
        x = rt.x(t); th = rt.theta(t)
        P = pose_roll(x, th, hop=hop_of(th, 0.005)); sn.update(*P)
        cx = x + 0.05
        cam.set((cx - 0.06, -0.33, 0.17), (cx + 0.05, 0.02, 0.0), focus=0.36)
        TRACK['head'] = Vector(P[0][0])
        for k in range(1, 14): TRACK[f'm{k}'] = Vector((-0.25 + k * L, 0.098, 0.0))
    UPD.append(upd)


def shot_S10():
    """lab with two high-speed cameras, wide reveal"""
    lab()
    sn = Snake(); cam = Cam(30, 5.0)
    c1 = hs_camera((0.35, 0.0, 0.75), (0.35, 0.0, 0.0)); tripod((0.35, 0.0, 0.70))
    c2 = hs_camera((0.35, -0.55, 0.12), (0.35, 0.0, 0.03)); tripod((0.35, -0.55, 0.07))
    rt = RollTrack(lambda t: 0.14, x0=-0.10)
    def upd(t):
        x = rt.x(t); th = rt.theta(t)
        P = pose_roll(x, th, hop=hop_of(th, 0.004)); sn.update(*P)
        k = ss(0, 8.6, t)
        loc = Vector((-0.30 + 0.30 * k, -0.80 + 0.30 * k, 0.42 - 0.20 * k))
        tgt = Vector((0.22 + 0.25 * k, 0, 0.08 - 0.05 * k))
        cam.set(loc, tgt, focus=(Vector((x, 0, 0)) - loc).length)
        TRACK['head'] = Vector(P[0][0]); TRACK['cam1'] = Vector((0.35, 0, 0.75)); TRACK['cam2'] = Vector((0.35, -0.55, 0.12))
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
    cam = sc.camera; rx = sc.render.resolution_x; ry = sc.render.resolution_y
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
