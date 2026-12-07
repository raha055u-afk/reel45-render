"""reel45 planets: Blender 4.2 Cycles.
usage: blender -b -P pl.py -- SID still|anim RES SPP [frame]
env: TEXQ=lo|hi  OUT=dir  FR0 FR1 (anim range, local frames 1..N)"""
import bpy, sys, os, math, random
from mathutils import Vector, Euler

A = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = A[0], A[1], float(A[2]), int(A[3])
STILL_F = int(A[4]) if len(A) > 4 else None
TEXQ = os.environ.get('TEXQ', 'lo')
HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, 'tex', TEXQ)
OUT = os.environ.get('OUT', os.path.join(HERE, 'frames', SID))
FPS = 30
BOUNDS = [0, 90, 210, 389, 533, 648, 737, 785, 836, 915, 1135, 1239, 1350]
SIDS = ['S01', 'S02', 'S03', 'S04', 'S05', 'S06', 'S07', 'S08', 'S09', 'S10', 'S11', 'S12']
N = BOUNDS[SIDS.index(SID) + 1] - BOUNDS[SIDS.index(SID)]

# ------------------------------------------------------------------ basics
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = SPP
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.max_bounces = 3; sc.cycles.diffuse_bounces = 1; sc.cycles.glossy_bounces = 1
    sc.cycles.transparent_max_bounces = 8; sc.cycles.volume_bounces = 0
    sc.render.resolution_x = 1080; sc.render.resolution_y = 1920
    sc.render.resolution_percentage = int(RES * 100)
    sc.render.fps = FPS
    sc.frame_start = 1; sc.frame_end = N
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Punchy'
    sc.render.image_settings.file_format = 'JPEG'; sc.render.image_settings.quality = 94
    w = bpy.data.worlds.new('W'); sc.world = w; w.use_nodes = True
    return sc


def img(name, non_color=False):
    p = os.path.join(TEX, name)
    im = bpy.data.images.load(p, check_existing=True)
    if non_color: im.colorspace_settings.name = 'Non-Color'
    return im


def world_stars(strength=0.22, rot=0.0):
    w = bpy.context.scene.world; nt = w.node_tree; nt.nodes.clear()
    o = nt.nodes.new('ShaderNodeOutputWorld')
    bg = nt.nodes.new('ShaderNodeBackground'); bg.inputs[1].default_value = strength
    et = nt.nodes.new('ShaderNodeTexEnvironment'); et.image = img('stars.jpg')
    tc = nt.nodes.new('ShaderNodeTexCoord'); mp = nt.nodes.new('ShaderNodeMapping')
    mp.inputs['Rotation'].default_value = (0, 0, rot)
    nt.links.new(tc.outputs['Generated'], mp.inputs[0]); nt.links.new(mp.outputs[0], et.inputs[0])
    # contrast: darken the faint haze, keep stars
    gm = nt.nodes.new('ShaderNodeGamma'); gm.inputs[1].default_value = 1.6
    nt.links.new(et.outputs[0], gm.inputs[0]); nt.links.new(gm.outputs[0], bg.inputs[0])
    # world must not light the planets: light path trick
    lp = nt.nodes.new('ShaderNodeLightPath'); mx = nt.nodes.new('ShaderNodeMixShader')
    bk = nt.nodes.new('ShaderNodeBackground'); bk.inputs[1].default_value = 0.0
    nt.links.new(lp.outputs['Is Camera Ray'], mx.inputs[0])
    nt.links.new(bk.outputs[0], mx.inputs[1]); nt.links.new(bg.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], o.inputs[0])


def sun_lamp(direction, strength=4.5, angle=0.53):
    """direction: vector FROM scene TO sun"""
    d = Vector(direction).normalized()
    l = bpy.data.lights.new('Sun', 'SUN'); l.energy = strength; l.angle = math.radians(angle)
    ob = bpy.data.objects.new('Sun', l); bpy.context.scene.collection.objects.link(ob)
    ob.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
    return ob


def key_sun(ob, f, direction):
    d = Vector(direction).normalized()
    ob.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); ob.keyframe_insert('rotation_euler', frame=f)


def sphere(name, r, loc=(0, 0, 0), seg=192, rings=96):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=rings, radius=r, location=loc)
    ob = bpy.context.active_object; ob.name = name
    bpy.ops.object.shade_smooth()
    return ob


def empty(name, loc=(0, 0, 0)):
    e = bpy.data.objects.new(name, None); e.location = loc; bpy.context.scene.collection.objects.link(e); return e


def camera(loc, target, lens=35, ortho=None, shift=0.0):
    cd = bpy.data.cameras.new('Cam'); cd.lens = lens; cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = 36.0
    cd.clip_start = 0.005; cd.clip_end = 5000; cd.shift_y = shift
    if ortho: cd.type = 'ORTHO'; cd.ortho_scale = ortho
    cam = bpy.data.objects.new('Cam', cd); bpy.context.scene.collection.objects.link(cam)
    cam.location = loc; bpy.context.scene.camera = cam
    tg = empty('Tgt', target)
    c = cam.constraints.new('TRACK_TO'); c.target = tg; c.track_axis = 'TRACK_NEGATIVE_Z'; c.up_axis = 'UP_Y'
    return cam, tg


def key(ob, path, f, val, interp='BEZIER'):
    setattr(ob, path, val); ob.keyframe_insert(path, frame=f)


def ease_all(kind='BEZIER', linear=False):
    for ob in bpy.data.objects:
        ad = ob.animation_data
        if not ad or not ad.action: continue
        for fc in ad.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR' if linear or fc.data_path == 'rotation_euler' and ob.name.startswith('Spin') else 'BEZIER'
                kp.easing = 'AUTO'


def spin(ob, deg_total, axis=2):
    """constant rotation over the shot about local axis"""
    r0 = list(ob.rotation_euler)
    ob.rotation_euler = r0; ob.keyframe_insert('rotation_euler', frame=1)
    r1 = list(r0); r1[axis] += math.radians(deg_total)
    ob.rotation_euler = r1; ob.keyframe_insert('rotation_euler', frame=N)
    for fc in ob.animation_data.action.fcurves:
        for kp in fc.keyframe_points: kp.interpolation = 'LINEAR'


# ------------------------------------------------------------------ materials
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

    def sphtex(self, name, non_color=False, coord=None):
        tc = self.n('ShaderNodeTexCoord')
        t = self.n('ShaderNodeTexImage', projection='SPHERE', interpolation='Cubic')
        t.image = img(name, non_color); t.extension = 'REPEAT'
        self.l(coord if coord is not None else tc.outputs['Object'], t.inputs[0])
        return t

    def sun_dot(self, sundir_node):
        """dot(world normal, sundir) -> float"""
        g = self.n('ShaderNodeNewGeometry')
        dp = self.n('ShaderNodeVectorMath', operation='DOT_PRODUCT')
        self.l(g.outputs['Normal'], dp.inputs[0]); self.l(sundir_node.outputs[0], dp.inputs[1])
        return dp.outputs['Value']


SUNDIR_NODES = []   # combine-xyz nodes to keyframe when sun moves


def sundir_node(nb, d):
    c = nb.n('ShaderNodeCombineXYZ')
    d = Vector(d).normalized()
    c.inputs[0].default_value, c.inputs[1].default_value, c.inputs[2].default_value = d
    SUNDIR_NODES.append(c); return c


def key_sundir(f, d):
    d = Vector(d).normalized()
    for c in SUNDIR_NODES:
        for i in range(3):
            c.inputs[i].default_value = d[i]; c.inputs[i].keyframe_insert('default_value', frame=f)


def mat_planet(name, tex, sundir, rough=0.95, spec=0.15, normal=None, nstr=0.6, tint=None, bright=1.0, earth=False):
    nb = NB('M_' + name)
    bs = nb.n('ShaderNodeBsdfPrincipled', i_Roughness=rough)
    bs.inputs['Specular IOR Level'].default_value = spec
    t = nb.sphtex(tex)
    col = t.outputs[0]
    if bright != 1.0 or tint:
        mx = nb.n('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); mx.inputs[0].default_value = 1.0
        nb.l(col, mx.inputs[6]); mx.inputs[7].default_value = tuple(c * bright for c in (tint or (1, 1, 1))) + (1,)
        col = mx.outputs[2]
    nb.l(col, bs.inputs['Base Color'])
    if normal:
        nt_ = nb.sphtex(normal, True)
        nm = nb.n('ShaderNodeNormalMap', i_Strength=nstr)
        nb.l(nt_.outputs[0], nm.inputs['Color']); nb.l(nm.outputs[0], bs.inputs['Normal'])
    if earth:
        # ocean = blue dominant -> glossy
        sp = nb.n('ShaderNodeSeparateColor'); nb.l(t.outputs[0], sp.inputs[0])
        oc = nb.math('SUBTRACT', sp.outputs[2], sp.outputs[0])
        oc = nb.math('MULTIPLY', oc, 6.0, clamp=True)
        rr = nb.n('ShaderNodeMapRange', i_To_Min=0.92, i_To_Max=0.38); nb.l(oc, rr.inputs[0])
        nb.l(rr.outputs[0], bs.inputs['Roughness'])
        sp2 = nb.n('ShaderNodeMapRange', i_To_Min=0.1, i_To_Max=0.6); nb.l(oc, sp2.inputs[0])
        nb.l(sp2.outputs[0], bs.inputs['Specular IOR Level'])
        # city lights on night side
        sd = sundir_node(nb, sundir)
        dd = nb.sun_dot(sd)
        night = nb.n('ShaderNodeMapRange', i_From_Min=0.05, i_From_Max=-0.15); nb.l(dd, night.inputs[0])
        nl = nb.sphtex('earth_night.jpg')
        em = nb.n('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); em.inputs[0].default_value = 1
        nb.l(nl.outputs[0], em.inputs[6]); em.inputs[7].default_value = (1.0, 0.72, 0.42, 1)
        nb.l(em.outputs[2], bs.inputs['Emission Color'])
        es = nb.math('MULTIPLY', night.outputs[0], 2.2); nb.l(es, bs.inputs['Emission Strength'])
    nb.l(bs.outputs[0], nb.out.inputs[0])
    return nb.m


def mat_atmo(name, color, sundir, power=3.0, strength=2.0, wrap=0.25, R=1.03):
    """additive limb glow shell (front faces only), peaks at planet limb, fades to shell edge, lit side only"""
    nb = NB('A_' + name)
    fl = 1 - math.sqrt(1 - 1 / (R * R))
    lw = nb.n('ShaderNodeLayerWeight', i_Blend=0.5)
    g = nb.n('ShaderNodeNewGeometry')
    rise = nb.n('ShaderNodeMapRange', i_From_Min=0.35, i_From_Max=fl, interpolation_type='SMOOTHSTEP'); nb.l(lw.outputs['Facing'], rise.inputs[0])
    fall = nb.n('ShaderNodeMapRange', i_From_Min=1.0, i_From_Max=fl, interpolation_type='SMOOTHSTEP'); nb.l(lw.outputs['Facing'], fall.inputs[0])
    r2 = nb.math('POWER', rise.outputs[0], power)
    fac = nb.math('MULTIPLY', r2, fall.outputs[0])
    fac = nb.math('MULTIPLY', fac, nb.math('SUBTRACT', 1.0, g.outputs['Backfacing']))
    sd = sundir_node(nb, sundir)
    dd = nb.sun_dot(sd)
    lit = nb.n('ShaderNodeMapRange', i_From_Min=-wrap, i_From_Max=0.5, interpolation_type='SMOOTHSTEP'); nb.l(dd, lit.inputs[0])
    k = nb.math('MULTIPLY', fac, lit.outputs[0])
    k = nb.math('MULTIPLY', k, strength)
    em = nb.n('ShaderNodeEmission'); em.inputs[0].default_value = tuple(color) + (1,)
    nb.l(k, em.inputs[1])
    tr = nb.n('ShaderNodeBsdfTransparent')
    ad = nb.n('ShaderNodeAddShader'); nb.l(tr.outputs[0], ad.inputs[0]); nb.l(em.outputs[0], ad.inputs[1])
    nb.l(ad.outputs[0], nb.out.inputs[0])
    nb.m.blend_method = 'BLEND'
    return nb.m


def mat_clouds(name, tex, alpha_mul=1.0, col=(1, 1, 1)):
    nb = NB('C_' + name)
    t = nb.sphtex(tex, True)
    bs = nb.n('ShaderNodeBsdfPrincipled', i_Roughness=1.0)
    bs.inputs['Base Color'].default_value = tuple(col) + (1,)
    bs.inputs['Specular IOR Level'].default_value = 0.0
    a = nb.math('POWER', t.outputs[0], 1.7)
    a = nb.math('MULTIPLY', a, alpha_mul, clamp=True)
    nb.l(a, bs.inputs['Alpha'])
    nb.l(bs.outputs[0], nb.out.inputs[0]); return nb.m


def mat_sun(strength=6.0):
    nb = NB('SunSurf')
    t = nb.sphtex('sun.jpg')
    # animated granulation boil
    tc = nb.n('ShaderNodeTexCoord')
    lw = nb.n('ShaderNodeLayerWeight', i_Blend=0.35)
    limb = nb.n('ShaderNodeMapRange', i_To_Min=1.0, i_To_Max=0.35); nb.l(lw.outputs['Facing'], limb.inputs[0])
    mx = nb.n('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); mx.inputs[0].default_value = 1
    nb.l(t.outputs[0], mx.inputs[6]); mx.inputs[7].default_value = (1.0, 0.62, 0.22, 1)
    em = nb.n('ShaderNodeEmission'); nb.l(mx.outputs[2], em.inputs[0])
    k = nb.math('MULTIPLY', limb.outputs[0], strength); nb.l(k, em.inputs[1])
    nb.l(em.outputs[0], nb.out.inputs[0]); return nb.m


def mat_corona(strength=1.2, color=(1.0, 0.42, 0.08)):
    nb = NB('Corona')
    lw = nb.n('ShaderNodeLayerWeight', i_Blend=0.5)
    inv = nb.math('SUBTRACT', 1.0, lw.outputs['Facing'])
    k = nb.math('POWER', inv, 2.5)
    k = nb.math('MULTIPLY', k, strength)
    em = nb.n('ShaderNodeEmission'); em.inputs[0].default_value = tuple(color) + (1,); nb.l(k, em.inputs[1])
    tr = nb.n('ShaderNodeBsdfTransparent'); ad = nb.n('ShaderNodeAddShader')
    nb.l(tr.outputs[0], ad.inputs[0]); nb.l(em.outputs[0], ad.inputs[1]); nb.l(ad.outputs[0], nb.out.inputs[0])
    return nb.m


def mat_ring(rin, rout, alpha_mul=1.0, bright=1.9, tint=(1, 1, 1)):
    nb = NB('Ring')
    tc = nb.n('ShaderNodeTexCoord')
    ln = nb.n('ShaderNodeVectorMath', operation='LENGTH'); nb.l(tc.outputs['Object'], ln.inputs[0])
    u = nb.n('ShaderNodeMapRange', i_From_Min=rin, i_From_Max=rout); nb.l(ln.outputs['Value'], u.inputs[0])
    cx = nb.n('ShaderNodeCombineXYZ'); nb.l(u.outputs[0], cx.inputs[0]); cx.inputs[1].default_value = 0.5
    t = nb.n('ShaderNodeTexImage', interpolation='Cubic'); t.image = img('saturn_ring.png'); t.extension = 'EXTEND'
    nb.l(cx.outputs[0], t.inputs[0])
    bs = nb.n('ShaderNodeBsdfPrincipled', i_Roughness=0.9)
    bs.inputs['Specular IOR Level'].default_value = 0.05
    mx = nb.n('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); mx.inputs[0].default_value = 1
    nb.l(t.outputs[0], mx.inputs[6]); mx.inputs[7].default_value = tuple(c * bright for c in tint) + (1,)
    nb.l(mx.outputs[2], bs.inputs['Base Color'])
    bs.inputs['Subsurface Weight'].default_value = 0.0
    a = nb.math('MULTIPLY', t.outputs['Alpha'], alpha_mul, clamp=True); nb.l(a, bs.inputs['Alpha'])
    # translucency for back-lit rings
    tl = nb.n('ShaderNodeBsdfTranslucent'); nb.l(mx.outputs[2], tl.inputs[0])
    ms = nb.n('ShaderNodeMixShader'); ms.inputs[0].default_value = 0.25
    nb.l(bs.outputs[0], ms.inputs[1]); nb.l(tl.outputs[0], ms.inputs[2])
    tr = nb.n('ShaderNodeBsdfTransparent'); m2 = nb.n('ShaderNodeMixShader')
    nb.l(a, m2.inputs[0]); nb.l(tr.outputs[0], m2.inputs[1]); nb.l(ms.outputs[0], m2.inputs[2])
    nb.l(m2.outputs[0], nb.out.inputs[0]); nb.m.blend_method = 'BLEND'
    return nb.m


def ring_mesh(name, rin, rout, seg=256):
    import bmesh
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    vi = [bm.verts.new((rin * math.cos(2 * math.pi * i / seg), rin * math.sin(2 * math.pi * i / seg), 0)) for i in range(seg)]
    vo = [bm.verts.new((rout * math.cos(2 * math.pi * i / seg), rout * math.sin(2 * math.pi * i / seg), 0)) for i in range(seg)]
    for i in range(seg):
        j = (i + 1) % seg; bm.faces.new((vi[i], vi[j], vo[j], vo[i]))
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    return ob


# ------------------------------------------------------------------ planet factory
SPEC = {
    'mercury': dict(tex='mercury.jpg', normal='mercury_n.png', nstr=1.0, atmo=None, bright=1.0),
    'venus':   dict(tex='venus_clouds.jpg', atmo=((1.0, 0.80, 0.45), 1.5, 2.5), R=1.05, bright=1.0),
    'earth':   dict(tex='earth.png', earth=True, atmo=((0.30, 0.58, 1.0), 1.8, 2.6), R=1.03, clouds='earth_clouds.png'),
    'mars':    dict(tex='mars.jpg', atmo=((1.0, 0.62, 0.42), 2.0, 0.35), R=1.012),
    'jupiter': dict(tex='jupiter.jpg', atmo=((0.95, 0.85, 0.72), 2.0, 0.9), R=1.02),
    'saturn':  dict(tex='saturn.jpg', atmo=((1.0, 0.9, 0.7), 2.0, 0.8), R=1.02, ring=(1.11, 2.33)),
    'uranus':  dict(tex='uranus.jpg', atmo=((0.65, 0.95, 1.0), 1.6, 1.8), R=1.03, tilt=97.8, uring=True),
    'neptune': dict(tex='neptune.jpg', atmo=((0.35, 0.55, 1.0), 1.8, 1.2), R=1.025),
}


def planet(name, loc=(0, 0, 0), r=1.0, sundir=(-1, 0, 0), spin_deg=20.0, rot0=0.0, tilt=None, atmo_k=1.0):
    sp = SPEC[name]
    root = empty('Root_' + name, loc)
    t = sp.get('tilt', 0) if tilt is None else tilt
    root.rotation_euler = (math.radians(t), 0, 0)
    root.scale = (r, r, r)
    body = sphere('Spin_' + name, 1.0)
    body.parent = root
    body.rotation_euler = (0, 0, math.radians(rot0))
    body.data.materials.append(mat_planet(name, sp['tex'], sundir, normal=sp.get('normal'), nstr=sp.get('nstr', 0.6),
                                          bright=sp.get('bright', 1.0), earth=sp.get('earth', False)))
    if spin_deg: spin(body, spin_deg)
    if sp.get('clouds'):
        cl = sphere('Clouds_' + name, 1.007); cl.parent = root
        cl.data.materials.append(mat_clouds(name, sp['clouds'], 0.9))
        cl.rotation_euler = (0, 0, math.radians(rot0))
        if spin_deg: spin(cl, spin_deg * 1.25)
        cl.visible_shadow = True
    if sp.get('atmo'):
        c, pw, st = sp['atmo']
        R = sp.get('R', 1.03)
        at = sphere('Atmo_' + name, R, seg=128, rings=64); at.parent = root
        at.data.materials.append(mat_atmo(name, c, sundir, pw, st * atmo_k, R=R))
        at.visible_shadow = False
    if sp.get('ring'):
        rin, rout = sp['ring']
        rg = ring_mesh('Ring_' + name, rin, rout); rg.parent = root
        rg.data.materials.append(mat_ring(rin, rout))
    if sp.get('uring'):
        rg = ring_mesh('Ring_' + name, 1.9, 2.05); rg.parent = root
        rg.data.materials.append(mat_ring(1.6, 2.6, alpha_mul=0.35, bright=0.5, tint=(0.8, 0.85, 0.9)))
    return root, body


def the_sun(loc, r, strength=28.0, corona=True):
    s = sphere('SunBody', r, loc, 128, 64)
    s.data.materials.append(mat_sun(strength)); s.visible_shadow = False
    if corona:
        c = sphere('Corona', r * 1.35, loc, 96, 48); c.data.materials.append(mat_corona()); c.visible_shadow = False
    return s


def compositor(glare=True, streaks=False, thresh=1.0, mix=0.0, size=8):
    sc = bpy.context.scene; sc.use_nodes = True; nt = sc.node_tree; nt.nodes.clear()
    rl = nt.nodes.new('CompositorNodeRLayers'); co = nt.nodes.new('CompositorNodeComposite')
    last = rl.outputs[0]
    if glare:
        g = nt.nodes.new('CompositorNodeGlare'); g.glare_type = 'FOG_GLOW'; g.quality = 'HIGH'; g.threshold = thresh; g.mix = mix; g.size = size
        nt.links.new(last, g.inputs[0]); last = g.outputs[0]
    if streaks:
        g2 = nt.nodes.new('CompositorNodeGlare'); g2.glare_type = 'STREAKS'; g2.quality = 'HIGH'; g2.threshold = thresh * 2.5
        g2.streaks = 6; g2.angle_offset = math.radians(15); g2.fade = 0.88; g2.mix = 0.0
        nt.links.new(last, g2.inputs[0]); last = g2.outputs[0]
    ld = nt.nodes.new('CompositorNodeLensdist'); ld.inputs['Dispersion'].default_value = 0.012
    nt.links.new(last, ld.inputs[0]); last = ld.outputs[0]
    nt.links.new(last, co.inputs[0])


def cam_path(cam, tg, keys):
    """keys: list of (frame, cam_loc, tgt_loc)"""
    for f, cl, tl in keys:
        key(cam, 'location', f, Vector(cl)); key(tg, 'location', f, Vector(tl))


def norm(v): return Vector(v).normalized()


# ------------------------------------------------------------------ shots
def S01():
    world_stars(0.25)
    sun = the_sun((0, 0, 0), 1.0, 2.6)
    spin(sun, 4)
    cam, tg = camera((0, -2.6, 1.3), (0, 0, 0.9), 35)
    cam_path(cam, tg, [(1, (0.15, -2.7, 1.38), (0, 0, 0.95)), (N, (-0.05, -2.35, 1.25), (0, 0, 0.98))])
    # Mercury transit, dark silhouette between camera and sun
    root, body = planet('mercury', (0, -1.6, 1.0), 0.05, sundir=(0, 1, 0), spin_deg=5)
    key(root, 'location', 1, Vector((-0.45, -1.35, 1.12))); key(root, 'location', N, Vector((0.30, -1.35, 1.06)))
    for fc in root.animation_data.action.fcurves:
        for kp in fc.keyframe_points: kp.interpolation = 'LINEAR'
    sun_lamp((0, 1, 0.05), 3.0)
    compositor(True, False, 0.9, 0.0, 9)
    bpy.context.scene.view_settings.view_transform = 'Standard'; bpy.context.scene.view_settings.look = 'None'
    bpy.context.scene.view_settings.exposure = -1.2


LINE = [('mercury', 4.2, 0.30, -0.55), ('venus', 7.5, 0.55, 0.85), ('earth', 11.5, 0.58, -1.0), ('mars', 15, 0.40, 1.0),
        ('jupiter', 23, 2.0, -2.6), ('saturn', 32, 1.6, 2.9), ('uranus', 41, 1.0, -1.8), ('neptune', 49, 0.95, 1.8)]


def S02():
    world_stars(0.25)
    sd = norm((-1.0, -0.35, 0.25))
    for i, (nm, y, r, x) in enumerate(LINE):
        planet(nm, (x, y, 0.15 * math.sin(i * 1.7)), r, sundir=sd, spin_deg=25, rot0=40 * i)
    sun_lamp(sd, 5.0)
    s = the_sun((-28, -10, 7), 4.0, 8.0)
    cam, tg = camera((0.0, -1.5, 0.3), (0, 40, 0), 24, shift=0.0)
    cam_path(cam, tg, [(1, (0.05, -1.6, 0.32), (0.0, 30, 0.0)), (int(N * 0.5), (0.0, 8.6, 0.12), (-0.3, 38, 0.0)),
                       (N, (-0.1, 18.4, 0.30), (-1.0, 45, -0.3))])
    for ob in (cam, tg):
        for fc in ob.animation_data.action.fcurves:
            for kp in fc.keyframe_points: kp.interpolation = 'BEZIER'; kp.handle_left_type = kp.handle_right_type = 'AUTO_CLAMPED'
    sc = bpy.context.scene; sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = 0.5
    compositor(True, True, 1.2)


def hero(name, sd, cam_keys, lens=35, spin_deg=18, rot0=0, exposure=0.0, sun_vis=None, tilt=None, atmo_k=1.0, stars=0.22, fill=1.0, shift=0.14):
    world_stars(stars)
    root, body = planet(name, (0, 0, 0), 1.0, sundir=sd, spin_deg=spin_deg, rot0=rot0, tilt=tilt, atmo_k=atmo_k)
    lamp = sun_lamp(sd, 4.2)
    if sun_vis:
        dist, rad, st = sun_vis
        the_sun(tuple(Vector(sd) * dist), rad, st, corona=False)
    if fill:
        d = (Vector(cam_keys[0][1]) - Vector(cam_keys[0][2])).length
        ang = 2 * math.asin(1 / d) / fill
        lens = 18 / math.tan(ang / 2)
    cam, tg = camera(cam_keys[0][1], cam_keys[0][2], lens, shift=shift)
    cam_path(cam, tg, cam_keys)
    bpy.context.scene.view_settings.exposure = exposure
    compositor(True, bool(sun_vis), 1.0)
    return root, body, lamp, cam


def S03():   # Mercury half day / half night
    sd = norm((-1.0, -0.45, 0.12))
    hero('mercury', sd, [(1, (0.0, -4.5, 0.35), (0.12, 0, 0.05)), (N, (0.35, -3.8, 0.2), (0.12, 0, 0.0))], spin_deg=14, rot0=120)


def S04():   # Venus
    sd = norm((-1.0, -0.45, 0.35))
    hero('venus', sd, [(1, (0, -4.9, 0.2), (0, 0, 0)), (N, (-0.25, -3.9, 0.1), (0, 0, 0))], spin_deg=10, rot0=0, exposure=-0.3)


def S05():   # Venus limb: thick CO2 blanket glowing along the horizon
    world_stars(0.2)
    sd = norm((-0.3, 0.55, 0.78))
    SPEC['venus']['R'] = 1.09; SPEC['venus']['atmo'] = ((1.0, 0.62, 0.28), 1.2, 6.0)
    root, body = planet('venus', (0, 0, 0), 1.0, sundir=sd, spin_deg=5, wrap=0.6) if False else planet('venus', (0, 0, 0), 1.0, sundir=sd, spin_deg=5)
    sun_lamp(sd, 4.0)
    cam, tg = camera((0, -2.2, 0.55), (0, 0, 1.02), 32, shift=0.0)
    cam_path(cam, tg, [(1, (0.15, -2.35, 0.50), (0, 0, 1.05)), (N, (-0.1, -1.85, 0.62), (0, 0, 1.06))])
    bpy.context.scene.view_settings.exposure = -0.2
    compositor(True, False, 1.0)


def S06():   # Earth: day side + night city lights
    sd = norm((-1.0, -0.55, 0.30))
    root, body, lamp, cam = hero('earth', sd, [(1, (0, -4.6, 0.25), (0, 0, 0.0)), (N, (0.25, -4.0, 0.2), (0, 0, 0.0))],
                                 spin_deg=6, rot0=float(os.environ.get('ROT0', 140)), exposure=0.1)
    root.rotation_euler = (math.radians(23.4), 0, 0)


def S07():   # Mars
    sd = norm((-1.0, -0.6, 0.3))
    hero('mars', sd, [(1, (0, -4.6, 0.3), (0, 0, 0.05)), (N, (0.2, -3.9, 0.2), (0, 0, 0.05))], spin_deg=10, rot0=290)


def S08():   # Jupiter
    sd = norm((-1.0, -0.7, 0.25))
    hero('jupiter', sd, [(1, (0, -4.7, 0.1), (0, 0, -0.05)), (N, (-0.15, -3.9, 0.05), (0, 0, -0.05))], spin_deg=16, rot0=60)


def S09():   # Saturn with rings
    sd = norm((-1.0, -0.5, 0.55))
    root, body, lamp, cam = hero('saturn', sd, [(1, (1.6, -6.4, 1.0), (0, 0, 0)), (N, (-1.2, -5.6, 0.75), (0, 0, 0))],
                                 lens=30, spin_deg=10, tilt=-26.7, fill=0.44)
    root.rotation_euler = (math.radians(24), math.radians(-12), 0)


def S10():   # Uranus, tilted, coldest record
    sd = norm((-1.0, -0.55, 0.2))
    hero('uranus', sd, [(1, (0, -5.6, 0.6), (0, 0, 0)), (N, (1.2, -4.2, 0.35), (0, 0, 0))], spin_deg=40, stars=0.3, fill=0.7)


def S11():   # Neptune
    sd = norm((-1.0, -0.2, 0.25))
    hero('neptune', sd, [(1, (0.3, -4.7, 0.25), (0, 0, 0)), (N, (-0.1, -3.9, 0.1), (0, 0, 0))], spin_deg=18,
         sun_vis=(900, 1.2, 400.0), exposure=0.45)


ORDER12 = [('venus', 300, 470, 98), ('mercury', 780, 640, 78), ('earth', 300, 815, 98), ('mars', 780, 990, 80),
           ('jupiter', 300, 1170, 130), ('saturn', 780, 1345, 82), ('uranus', 300, 1520, 92), ('neptune', 780, 1700, 92)]


def S12():   # lineup chart, ortho camera: 1 unit = 100 px
    world_stars(0.22)
    sd = norm((-1.0, -0.6, 0.35))
    for i, (nm, px, py, rp) in enumerate(ORDER12):
        x = (px - 540) / 100; z = (960 - py) / 100
        root, body = planet(nm, (x, 0, z), rp / 100, sundir=sd, spin_deg=20, rot0=30 * i)
        if nm == 'saturn': root.rotation_euler = (math.radians(70), math.radians(18), 0)
    sun_lamp(sd, 4.5)
    cam, tg = camera((0, -50, 0), (0, 0, 0), ortho=10.8)
    compositor(True, False, 1.0)


# ------------------------------------------------------------------ main
sc = reset()
SUNDIR_NODES.clear()
globals()[SID]()
os.makedirs(OUT, exist_ok=True)
if MODE == 'still':
    f = STILL_F or N // 2
    sc.frame_set(f); sc.render.filepath = os.path.join(OUT, f'still_{f:04d}.jpg')
    bpy.ops.render.render(write_still=True)
else:
    fr0 = int(os.environ.get('FR0', 1)); fr1 = int(os.environ.get('FR1', N))
    for f in range(fr0, fr1 + 1):
        p = os.path.join(OUT, f'f_{f:04d}.jpg')
        if os.path.exists(p) and os.path.getsize(p) > 5000: continue
        sc.frame_set(f); sc.render.filepath = p
        bpy.ops.render.render(write_still=True)
print('DONE', SID)
