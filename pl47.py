"""reel47 Barabar Caves - Blender 4.2 Cycles shots.
usage: blender -b -P pl47.py -- SID still|anim|track RES SPP [frame]
env: ASSETS=dir (models/<name>/scene.gltf, ph/*)  OUT=dir  FR0 FR1 (local frames 1..N)"""
import bpy, bmesh, sys, os, math, random, json
from mathutils import Vector, Matrix, Euler, Quaternion

A = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = A[0], A[1], float(A[2]), int(A[3])
STILL_F = int(A[4]) if len(A) > 4 else None
HERE = os.path.dirname(os.path.abspath(__file__))
AS = os.environ.get('ASSETS', os.path.join(HERE, 'assets'))
MD = os.path.join(AS, 'models')
PH = os.path.join(AS, 'ph')
OUT = os.environ.get('OUT', os.path.join(HERE, 'frames', SID))
FPS = 25
SHOTS = {'S01': (0, 64), 'S02': (64, 162), 'S03': (162, 282), 'S04': (282, 345), 'S05': (345, 432),
         'S06': (432, 518), 'S07': (518, 640), 'S08': (640, 694), 'S09': (694, 752), 'S10': (752, 800),
         'S11': (800, 870), 'S12': (870, 1025), 'S14': (1025, 1155), 'S15': (1155, 1222), 'S16': (1222, 1275),
         'S17': (1275, 1475)}
G0, G1 = SHOTS[SID]
N = G1 - G0
def L(g): return g - G0 + 1          # global frame -> local frame
TRACK = {}                            # name -> object/empty for 2D tracking
random.seed(47)


# ------------------------------------------------------------------ basics
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'
    sc.cycles.samples = SPP; sc.cycles.use_denoising = True; sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.03
    sc.cycles.max_bounces = 4; sc.cycles.diffuse_bounces = 2; sc.cycles.glossy_bounces = 2
    sc.cycles.transmission_bounces = 4; sc.cycles.transparent_max_bounces = 10; sc.cycles.volume_bounces = 0
    sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False
    sc.cycles.sample_clamp_indirect = 5.0
    sc.render.resolution_x = 1080; sc.render.resolution_y = 1920
    sc.render.resolution_percentage = int(RES * 100)
    sc.render.fps = FPS; sc.frame_start = 1; sc.frame_end = N
    sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = 0.5
    sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'
    sc.render.image_settings.file_format = 'JPEG'; sc.render.image_settings.quality = 93
    sc.render.film_transparent = False
    w = bpy.data.worlds.new('W'); sc.world = w; w.use_nodes = True
    if os.environ.get('LOWMEM'):
        sc.render.use_simplify = True; sc.cycles.texture_limit_render = '256'
    return sc


def link(ob, coll=None):
    (coll or bpy.context.scene.collection).objects.link(ob); return ob


def empty(name, loc=(0, 0, 0), parent=None):
    e = link(bpy.data.objects.new(name, None)); e.location = loc
    if parent: e.parent = parent
    return e


def camera(loc, target, lens=35, parent=None, fstop=None, focus=None):
    cd = bpy.data.cameras.new('Cam'); cd.lens = lens; cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = 36.0
    cd.clip_start = 0.02; cd.clip_end = 8000
    cam = link(bpy.data.objects.new('Cam', cd)); cam.location = loc; bpy.context.scene.camera = cam
    tg = empty('Tgt', target)
    if parent: cam.parent = parent; tg.parent = parent
    c = cam.constraints.new('TRACK_TO'); c.target = tg; c.track_axis = 'TRACK_NEGATIVE_Z'; c.up_axis = 'UP_Y'
    if fstop:
        cd.dof.use_dof = True; cd.dof.aperture_fstop = fstop
        if focus is None: cd.dof.focus_object = tg
        elif isinstance(focus, (int, float)): cd.dof.focus_distance = focus
        else: cd.dof.focus_object = focus
    return cam, tg


def key(ob, path, f, val):
    setattr(ob, path, val); ob.keyframe_insert(path, frame=f)


def keyp(ob, prop, f, val):
    ob[prop] = val; ob.keyframe_insert(f'["{prop}"]', frame=f)


def interp_all(kind='LINEAR', only=None):
    for ob in list(bpy.data.objects) + [l for l in bpy.data.lights] + [c for c in bpy.data.curves] + [m for m in bpy.data.materials]:
        ad = getattr(ob, 'animation_data', None)
        if not ad or not ad.action: continue
        if only and ob.name not in only: continue
        for fc in ad.action.fcurves:
            for kp in fc.keyframe_points: kp.interpolation = kind


def ease(ob, kind='BEZIER'):
    ad = ob.animation_data
    if ad and ad.action:
        for fc in ad.action.fcurves:
            for kp in fc.keyframe_points: kp.interpolation = kind; kp.easing = 'AUTO'


def smooth(u): u = max(0.0, min(1.0, u)); return u * u * (3 - 2 * u)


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


def mat_pbr(name, col, rough=0.5, metal=0.0, coat=0.0, emis=None, es=0.0, alpha=1.0, trans=0.0, ior=1.45):
    b = NB(name); p = b.n('ShaderNodeBsdfPrincipled')
    p.inputs['Base Color'].default_value = (*col, 1); p.inputs['Roughness'].default_value = rough
    p.inputs['Metallic'].default_value = metal; p.inputs['Coat Weight'].default_value = coat
    p.inputs['Coat Roughness'].default_value = 0.05; p.inputs['Alpha'].default_value = alpha
    p.inputs['Transmission Weight'].default_value = trans; p.inputs['IOR'].default_value = ior
    if emis: p.inputs['Emission Color'].default_value = (*emis, 1); p.inputs['Emission Strength'].default_value = es
    b.l(p.outputs[0], b.out.inputs[0]); b.p = p
    return b.m


def mat_emit(name, col, s=5.0):
    b = NB(name); e = b.n('ShaderNodeEmission', i_Strength=s); e.inputs['Color'].default_value = (*col, 1)
    b.l(e.outputs[0], b.out.inputs[0]); return b.m


def tex_pbr(name, base, scale=1.0, tint=(1, 1, 1), rough_mul=1.0, bump=0.3, coords='OBJECT'):
    """polyhaven texture set (diff/nor_gl/rough) with world/object box coords"""
    b = NB(name); p = b.n('ShaderNodeBsdfPrincipled')
    tc = b.n('ShaderNodeTexCoord'); mp = b.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (scale, scale, scale)
    b.l(tc.outputs['Object'] if coords == 'OBJECT' else tc.outputs['Generated'], mp.inputs[0])
    def T(suf, nc=False):
        t = b.n('ShaderNodeTexImage'); t.image = bpy.data.images.load(os.path.join(PH, f'{base}_{suf}_2k.jpg'), check_existing=True)
        if nc: t.image.colorspace_settings.name = 'Non-Color'
        t.projection = 'BOX'; t.projection_blend = 0.3; b.l(mp.outputs[0], t.inputs[0]); return t
    d = T('diff'); r = T('rough', True); nn = T('nor_gl', True)
    mix = b.n('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); mix.inputs['Factor'].default_value = 1.0
    b.l(d.outputs[0], mix.inputs[6]); mix.inputs[7].default_value = (*tint, 1)
    b.l(mix.outputs[2], p.inputs['Base Color'])
    mr = b.n('ShaderNodeMath', operation='MULTIPLY', i_Value=1.0); mr.inputs[1].default_value = rough_mul
    b.l(r.outputs[0], mr.inputs[0]); b.l(mr.outputs[0], p.inputs['Roughness'])
    nm = b.n('ShaderNodeNormalMap', i_Strength=bump); b.l(nn.outputs[0], nm.inputs['Color']); b.l(nm.outputs[0], p.inputs['Normal'])
    b.l(p.outputs[0], b.out.inputs[0]); return b.m


def assign(ob, m):
    ob.data.materials.clear(); ob.data.materials.append(m); return ob


# ------------------------------------------------------------------ geometry helpers
def box(name, size, loc=(0, 0, 0), m=None, parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0)); ob = bpy.context.active_object; ob.name = name
    ob.data.transform(Matrix.Diagonal((*size, 1.0))); ob.location = loc
    if m: assign(ob, m)
    if parent: ob.parent = parent
    return ob


def cyl(name, r, depth, loc=(0, 0, 0), rot=(0, 0, 0), m=None, verts=32):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=depth, location=loc, rotation=rot)
    ob = bpy.context.active_object; ob.name = name; bpy.ops.object.shade_smooth()
    if m: assign(ob, m)
    return ob


def plane(name, sx, sy, loc=(0, 0, 0), m=None):
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0)); ob = bpy.context.active_object; ob.name = name
    ob.data.transform(Matrix.Diagonal((sx, sy, 1.0, 1.0))); ob.location = loc
    if m: assign(ob, m)
    return ob


def curve_line(name, pts, r, m, res=2):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = r; cu.bevel_resolution = res
    sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
    for p, c in zip(sp.points, pts): p.co = (*c, 1)
    ob = link(bpy.data.objects.new(name, cu)); cu.materials.append(m); return ob


def import_gltf(name):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MD, name, 'scene.gltf'))
    bpy.context.view_layer.update()
    return [o for o in bpy.data.objects if o not in before]


def import_flat(name):
    """import, bake world transforms into mesh data, drop empties/Icospheres; returns meshes at world origin frame"""
    objs = import_gltf(name)
    names = [o.name for o in objs]
    out = []
    for n in names:
        o = bpy.data.objects[n]
        if o.type == 'MESH' and o.data.materials and not n.startswith('Icosphere'):
            mw = o.matrix_world.copy(); o.data = o.data.copy(); o.data.transform(mw)
            out.append(n)
    for n in names:
        o = bpy.data.objects[n]
        if o.animation_data: o.animation_data_clear()
    for n in names:
        if n not in out: bpy.data.objects.remove(bpy.data.objects[n])
    res = []
    for n in out:
        o = bpy.data.objects[n]; o.parent = None; o.matrix_world = Matrix.Identity(4); res.append(o)
    return res


def joined(name, scale=1.0, drop=()):
    ms = [o for o in import_flat(name) if not any(d in o.name for d in drop)]
    bpy.ops.object.select_all(action='DESELECT')
    for o in ms: o.select_set(True)
    bpy.context.view_layer.objects.active = ms[0]
    if len(ms) > 1: bpy.ops.object.join()
    ob = bpy.context.active_object; ob.name = name
    if scale != 1.0:
        ob.data.transform(Matrix.Scale(scale, 4))
    return ob


def instance(src, name, loc, rot=(0, 0, 0), sc=1.0, parent=None):
    o = link(bpy.data.objects.new(name, src.data)); o.location = loc; o.rotation_euler = rot
    o.scale = (sc,) * 3 if isinstance(sc, (int, float)) else sc
    if parent: o.parent = parent
    return o


# ------------------------------------------------------------------ worlds
HDRI_SUN_AZ = -36.9


def world_hdri(name='farm_sunset', strength=0.7, sun_az=0.0, sat=0.85):
    w = bpy.context.scene.world; nt = w.node_tree; nt.nodes.clear()
    o = nt.nodes.new('ShaderNodeOutputWorld'); bg = nt.nodes.new('ShaderNodeBackground'); bg.inputs[1].default_value = strength
    tc = nt.nodes.new('ShaderNodeTexCoord'); mp = nt.nodes.new('ShaderNodeMapping')
    mp.inputs['Rotation'].default_value = (0, 0, math.radians(HDRI_SUN_AZ - sun_az))
    et = nt.nodes.new('ShaderNodeTexEnvironment'); et.image = bpy.data.images.load(os.path.join(PH, name + '.hdr'), check_existing=True)
    hs = nt.nodes.new('ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value = sat
    nt.links.new(tc.outputs['Generated'], mp.inputs[0]); nt.links.new(mp.outputs[0], et.inputs[0])
    nt.links.new(et.outputs[0], hs.inputs['Color']); nt.links.new(hs.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], o.inputs[0])


def world_color(col, s=1.0):
    w = bpy.context.scene.world; nt = w.node_tree; nt.nodes.clear()
    o = nt.nodes.new('ShaderNodeOutputWorld'); bg = nt.nodes.new('ShaderNodeBackground')
    bg.inputs[0].default_value = (*col, 1); bg.inputs[1].default_value = s; nt.links.new(bg.outputs[0], o.inputs[0])


def sun(az, el, strength=4.0, col=(1.0, 0.78, 0.55), angle=1.5):
    d = Vector((math.cos(math.radians(el)) * math.cos(math.radians(az)), math.cos(math.radians(el)) * math.sin(math.radians(az)), math.sin(math.radians(el))))
    l = bpy.data.lights.new('Sun', 'SUN'); l.energy = strength; l.color = col; l.angle = math.radians(angle)
    ob = link(bpy.data.objects.new('Sun', l)); ob.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); return ob


def area(name, loc, target, size, energy, col=(1, 1, 1), shape='RECTANGLE', sy=None):
    l = bpy.data.lights.new(name, 'AREA'); l.energy = energy; l.color = col; l.shape = shape; l.size = size
    if sy: l.size_y = sy
    ob = link(bpy.data.objects.new(name, l)); ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    ob.visible_camera = False; ob.visible_transmission = False
    return ob


def point(name, loc, energy, col=(1, 1, 1), r=0.1, parent=None):
    l = bpy.data.lights.new(name, 'POINT'); l.energy = energy; l.color = col; l.shadow_soft_size = r
    ob = link(bpy.data.objects.new(name, l)); ob.location = loc
    if parent: ob.parent = parent
    return ob


def compositor(mist=0.0, haze=(0.86, 0.80, 0.70), glare=0.0, glare_thr=1.0, glare_size=8, mist_start=40, mist_depth=1600):
    sc = bpy.context.scene; sc.use_nodes = True; nt = sc.node_tree; nt.nodes.clear()
    rl = nt.nodes.new('CompositorNodeRLayers'); cp = nt.nodes.new('CompositorNodeComposite')
    cur = rl.outputs['Image']
    if mist > 0:
        bpy.context.view_layer.use_pass_mist = True
        ms = sc.world.mist_settings; ms.start = mist_start; ms.depth = mist_depth; ms.falloff = 'QUADRATIC'
        mm = nt.nodes.new('CompositorNodeMath'); mm.operation = 'MULTIPLY'; mm.inputs[1].default_value = mist
        nt.links.new(rl.outputs['Mist'], mm.inputs[0])
        mx = nt.nodes.new('CompositorNodeMixRGB'); mx.inputs[2].default_value = (*haze, 1)
        nt.links.new(mm.outputs[0], mx.inputs[0]); nt.links.new(cur, mx.inputs[1]); cur = mx.outputs[0]
    if glare > 0:
        g = nt.nodes.new('CompositorNodeGlare'); g.glare_type = 'FOG_GLOW'; g.quality = 'MEDIUM'; g.threshold = glare_thr
        g.size = glare_size; g.mix = -1 + glare
        nt.links.new(cur, g.inputs[0]); cur = g.outputs[0]
    nt.links.new(cur, cp.inputs[0])


def sparks(name, loc, f0, f1, count=500, vel=(0, 0, 4), rand=5.0, col=(1.0, 0.6, 0.2), life=6, size=0.025, parent=None, gravity=1.0):
    """particle sparks: emitter plane + tiny emissive elongated instances"""
    src = cyl(name + '_src', size * 0.35, size * 5, (0, 0, -300), (0, math.pi / 2, 0), mat_emit(name + 'm', col, 35), 6)
    em = plane(name + '_em', 0.15, 0.15, loc)
    if parent: em.parent = parent
    ps = em.modifiers.new(name, 'PARTICLE_SYSTEM').particle_system; st = ps.settings
    st.count = count; st.frame_start = f0; st.frame_end = f1; st.lifetime = life; st.lifetime_random = 0.6
    st.emit_from = 'FACE'; st.normal_factor = 0.0; st.object_align_factor = vel; st.factor_random = rand
    st.render_type = 'OBJECT'; st.instance_object = src; st.particle_size = 1.0; st.size_random = 0.6
    st.use_rotations = True; st.rotation_mode = 'VEL'; st.effector_weights.gravity = gravity
    em.show_instancer_for_render = False
    return em



# ================================================================== reel47 common
import numpy as np


def relight_mats(obs, rough=0.85):
    """Sketchfab 'shadeless' scans import as Emission(+transparent) -> rebuild as Principled so they take scene light"""
    done = set()
    for o in obs:
        if o.type != 'MESH': continue
        for m in o.data.materials:
            if m is None or m.name in done or not m.use_nodes: continue
            done.add(m.name); nt = m.node_tree
            if any(n.type == 'BSDF_PRINCIPLED' for n in nt.nodes): continue
            em = [n for n in nt.nodes if n.type == 'EMISSION']; tx = [n for n in nt.nodes if n.type == 'TEX_IMAGE']
            out = [n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL']
            if not (em and tx and out): continue
            p = nt.nodes.new('ShaderNodeBsdfPrincipled'); p.inputs['Roughness'].default_value = rough
            p.inputs['Specular IOR Level'].default_value = 0.25
            nt.links.new(tx[0].outputs['Color'], p.inputs['Base Color'])
            nt.links.new(p.outputs[0], out[0].inputs['Surface'])
            print('RELIT', m.name)



def desat(ob, sat=0.3, val=0.9):
    """push a scan's baked colour toward neutral weathered granite (kills moss/lichen green-yellow)"""
    for m in ob.data.materials:
        if m is None or not m.use_nodes or m.get('desat'): continue
        nt = m.node_tree; p = [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED']
        if not p or not p[0].inputs['Base Color'].links: continue
        src = p[0].inputs['Base Color'].links[0].from_socket
        hs = nt.nodes.new('ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value = sat; hs.inputs['Value'].default_value = val
        nt.links.new(src, hs.inputs['Color']); nt.links.new(hs.outputs[0], p[0].inputs['Base Color']); m['desat'] = 1


def cam_move(keys, lens=35, fstop=None, focus=None):
    """ONE eased camera move: keys=[(local_f, cam_loc, tgt_loc), ...]"""
    cam, tg = camera(keys[0][1], keys[0][2], lens, fstop=fstop, focus=focus)
    for f, cl, tl in keys:
        key(cam, 'location', f, Vector(cl)); key(tg, 'location', f, Vector(tl))
    ease(cam); ease(tg)
    return cam, tg


def fit(ob, size, axis='max', ground=True):
    """scale joined object so its max (or given axis) dimension == size, put bottom-centre at origin"""
    bpy.context.view_layer.update()
    vs = np.array([v.co[:] for v in ob.data.vertices])
    mn, mx = vs.min(0), vs.max(0); d = mx - mn
    s = size / (d.max() if axis == 'max' else d['xyz'.index(axis)])
    c = (mn + mx) / 2
    off = Vector((-c[0], -c[1], -(mn[2] if ground else c[2])))
    ob.data.transform(Matrix.Translation(off)); ob.data.transform(Matrix.Scale(s, 4))
    return ob


def grab(name, size, axis='max', drop=(), ground=True, keep=None):
    obs = import_flat(name); relight_mats(obs)
    if keep:
        names = [o.name for o in obs]; obs = []
        for n_ in names:
            o = bpy.data.objects[n_]
            if any(k in n_ for k in keep): obs.append(o)
            else: bpy.data.objects.remove(o)
    obs = [o for o in obs if not any(d in o.name for d in drop)]
    bpy.ops.object.select_all(action='DESELECT')
    for o in obs: o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]
    if len(obs) > 1: bpy.ops.object.join()
    ob = bpy.context.active_object; ob.name = name
    return fit(ob, size, axis, ground)


def granite(name, rough=0.04, scale=1.0, tone=1.0, wet=False):
    """mottled grey-brown Barabar granite; mirror polish when rough is low. returns material; node refs in RN dict"""
    b = NB(name); p = b.n('ShaderNodeBsdfPrincipled')
    tc = b.n('ShaderNodeTexCoord'); mp = b.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (scale,) * 3
    b.l(tc.outputs['Object'], mp.inputs[0])
    n1 = b.n('ShaderNodeTexNoise', i_Scale=0.7, i_Detail=12.0, i_Roughness=0.66); b.l(mp.outputs[0], n1.inputs[0])
    r1 = b.n('ShaderNodeValToRGB'); b.l(n1.outputs['Fac'], r1.inputs[0])
    e = r1.color_ramp.elements
    e[0].position = 0.34; e[0].color = (0.06 * tone, 0.052 * tone, 0.047 * tone, 1)
    e[1].position = 0.70; e[1].color = (0.24 * tone, 0.205 * tone, 0.175 * tone, 1)
    m3 = e.new(0.52); m3.color = (0.13 * tone, 0.11 * tone, 0.095 * tone, 1)
    # crystal speckles (biotite dark / feldspar light)
    v1 = b.n('ShaderNodeTexVoronoi', i_Scale=230.0); b.l(mp.outputs[0], v1.inputs[0])
    v2 = b.n('ShaderNodeTexVoronoi', i_Scale=170.0); b.l(mp.outputs[0], v2.inputs[0])
    sR = b.n('ShaderNodeSeparateColor'); b.l(v1.outputs['Color'], sR.inputs[0])
    sR2 = b.n('ShaderNodeSeparateColor'); b.l(v2.outputs['Color'], sR2.inputs[0])
    dk = b.n('ShaderNodeMath', operation='GREATER_THAN'); dk.inputs[1].default_value = 0.93; b.l(sR.outputs[0], dk.inputs[0])
    lt = b.n('ShaderNodeMath', operation='GREATER_THAN'); lt.inputs[1].default_value = 0.975; b.l(sR2.outputs[1], lt.inputs[0])
    mx1 = b.n('ShaderNodeMix', data_type='RGBA'); b.l(dk.outputs[0], mx1.inputs[0]); b.l(r1.outputs[0], mx1.inputs[6])
    mx1.inputs[7].default_value = (0.05, 0.045, 0.042, 1)
    mx2 = b.n('ShaderNodeMix', data_type='RGBA'); b.l(lt.outputs[0], mx2.inputs[0]); b.l(mx1.outputs[2], mx2.inputs[6])
    mx2.inputs[7].default_value = (0.15 * tone, 0.135 * tone, 0.12 * tone, 1)
    col = mx2.outputs[2]
    # wetness / slurry overlay hook
    b.l(col, p.inputs['Base Color'])
    rv = b.n('ShaderNodeValue'); rv.outputs[0].default_value = rough; rv.label = 'ROUGH'
    # micro variation of roughness
    n2 = b.n('ShaderNodeTexNoise', i_Scale=14.0, i_Detail=4.0); b.l(mp.outputs[0], n2.inputs[0])
    mr = b.n('ShaderNodeMath', operation='MULTIPLY_ADD'); b.l(n2.outputs['Fac'], mr.inputs[0])
    mr.inputs[1].default_value = 0.35; b.l(rv.outputs[0], mr.inputs[2])
    mr2 = b.n('ShaderNodeMath', operation='MULTIPLY'); b.l(mr.outputs[0], mr2.inputs[0]); b.l(rv.outputs[0], mr2.inputs[1])
    mr3 = b.n('ShaderNodeMath', operation='ADD'); b.l(mr2.outputs[0], mr3.inputs[0]); b.l(rv.outputs[0], mr3.inputs[1])
    mr4 = b.n('ShaderNodeMath', operation='MULTIPLY'); mr4.inputs[1].default_value = 0.5; b.l(mr3.outputs[0], mr4.inputs[0])
    b.l(mr4.outputs[0], p.inputs['Roughness'])
    p.inputs['Specular IOR Level'].default_value = 0.5
    # very subtle large-scale waviness (hand polished, not machine flat)
    n3 = b.n('ShaderNodeTexNoise', i_Scale=0.9, i_Detail=2.0); b.l(mp.outputs[0], n3.inputs[0])
    bm = b.n('ShaderNodeBump', i_Strength=0.025, i_Distance=0.02); b.l(n3.outputs['Fac'], bm.inputs['Height'])
    b.l(bm.outputs[0], p.inputs['Normal'])
    b.l(p.outputs[0], b.out.inputs[0])
    b.m['nodes'] = 1
    b.p = p; b.rv = rv; b.col = col; b.mp = mp; b.bm = bm
    return b


def rock_mat(name, base='rock_face', scale=0.35, tint=(0.62, 0.56, 0.5), bump=0.9, rough_mul=1.0, sat=1.0):
    m = tex_pbr(name, base, scale, tint, rough_mul, bump)
    if sat != 1.0:
        nt = m.node_tree; p = [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'][0]
        src = p.inputs['Base Color'].links[0].from_socket
        hs = nt.nodes.new('ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value = sat
        nt.links.new(src, hs.inputs['Color']); nt.links.new(hs.outputs[0], p.inputs['Base Color'])
    return m


def set_rough(b, f, v):
    b.rv.outputs[0].default_value = v; b.rv.outputs[0].keyframe_insert('default_value', frame=f)


# ---------------------------------------------------------------- flame + torch
def flame(name, loc, h=0.22, power=60, parent=None, seed=0):
    rnd = random.Random(seed)
    root = empty(name, loc, parent)
    fm = NB(name + 'M'); lw = fm.n('ShaderNodeLayerWeight', i_Blend=0.35)
    gc = fm.n('ShaderNodeTexCoord'); sep = fm.n('ShaderNodeSeparateXYZ'); fm.l(gc.outputs['Generated'], sep.inputs[0])
    rp = fm.n('ShaderNodeValToRGB'); fm.l(sep.outputs['Z'], rp.inputs[0])
    rp.color_ramp.elements[0].color = (1.0, 0.85, 0.45, 1); rp.color_ramp.elements[1].color = (1.0, 0.25, 0.03, 1)
    rp.color_ramp.elements[1].position = 0.85
    em = fm.n('ShaderNodeEmission', i_Strength=28.0); fm.l(rp.outputs[0], em.inputs[0])
    tr = fm.n('ShaderNodeBsdfTransparent'); mx = fm.n('ShaderNodeMixShader')
    inv = fm.n('ShaderNodeMath', operation='POWER'); inv.inputs[1].default_value = 1.6; fm.l(lw.outputs['Facing'], inv.inputs[0])
    fm.l(inv.outputs[0], mx.inputs[0]); fm.l(em.outputs[0], mx.inputs[1]); fm.l(tr.outputs[0], mx.inputs[2])
    fm.l(mx.outputs[0], fm.out.inputs[0])
    fm.m.blend_method = 'BLEND' if hasattr(fm.m, 'blend_method') else None
    for k, (s, zo) in enumerate([(1.0, 0.0), (0.7, 0.02), (0.45, 0.05)]):
        bm_ = bmesh.new(); bmesh.ops.create_uvsphere(bm_, u_segments=24, v_segments=16, radius=1.0)
        me_ = bpy.data.meshes.new(f'{name}_f{k}'); bm_.to_mesh(me_); bm_.free()
        f = link(bpy.data.objects.new(f'{name}_f{k}', me_))
        for p_ in me_.polygons: p_.use_smooth = True
        for v in f.data.vertices:
            z = v.co.z
            t = (z + 1) / 2
            r = (1 - t) ** 0.9 * (0.35 + 0.65 * math.sin(math.pi * min(1, t * 1.6 + 0.15)))
            v.co.x *= r * 0.33 * h * s; v.co.y *= r * 0.33 * h * s; v.co.z = t * h * s * 1.25
        assign(f, fm.m); f.parent = root; f.location = (0, 0, zo * h)
        f.visible_shadow = False
        # flicker: random sway & scale
        for fr in range(1, N + 2, 3):
            f.rotation_euler = (rnd.uniform(-0.12, 0.12), rnd.uniform(-0.12, 0.12), rnd.uniform(0, 6.28))
            f.keyframe_insert('rotation_euler', frame=fr)
            sc_ = rnd.uniform(0.85, 1.12); f.scale = (1, 1, sc_); f.keyframe_insert('scale', frame=fr)
    lt = point(name + 'L', (0, 0, h * 0.5), power, (1.0, 0.58, 0.25), r=0.06, parent=root)
    for fr in range(1, N + 2, 2):
        lt.data.energy = power * rnd.uniform(0.78, 1.15); lt.data.keyframe_insert('energy', frame=fr)
    return root


_TORCH = {}


def torch_src():
    if 'm' in _TORCH: return _TORCH['m']
    ob = grab('littorch_47', 1.0)
    vs = np.array([v.co[:] for v in ob.data.vertices]); c = vs.mean(0)
    u, s_, vt = np.linalg.svd(vs - c, full_matrices=False); ax = vt[0]
    proj = (vs - c) @ ax
    rad = np.linalg.norm((vs - c) - np.outer(proj, ax), axis=1)
    hi = rad[proj > proj.max() * 0.6].mean(); lo = rad[proj < proj.min() * 0.6].mean()
    if lo > hi: ax = -ax
    q = Vector(ax).rotation_difference(Vector((0, 0, 1)))
    ob.data.transform(Matrix.Translation(-Vector(c))); ob.data.transform(q.to_matrix().to_4x4())
    fit(ob, 0.9, 'z')
    ob.hide_render = True; ob.location = (0, 0, -500)
    _TORCH['m'] = ob
    return ob


_POT = {}


def pot_src():
    if 'm' in _POT: return _POT['m']
    ob = grab('pots_47', 0.42, 'z', keep=['Pot_Handles'])
    ob.hide_render = True; ob.location = (0, 0, -500); _POT['m'] = ob
    return ob


def torch_stand(name, loc, power=80, lean=0.0, seed=1):
    """clay pot full of sand with a burning torch stuck in it"""
    root = empty(name, loc)
    instance(pot_src(), name + 'pot', (0, 0, 0), parent=root)
    t = instance(torch_src(), name + 'tor', (0, 0, 0.2), (lean, 0, 0), parent=root)
    flame(name + 'fl', (0, -math.sin(lean) * 0.9, 0.2 + 0.9 * math.cos(lean) - 0.04), 0.3, power, root, seed)
    return root


# ---------------------------------------------------------------- the cave
HALL_L, HALL_W, WALL_H, APEX = 9.98, 5.94, 2.0, 3.6
FACE_Y = -4.6
GROUND_Z = -0.35


def vault_profile(w=HALL_W, wall=WALL_H, apex=APEX, n=24):
    a = w / 2; b = apex - wall
    pts = [(-a, 0.0), (-a, wall)]
    for i in range(1, n):
        t = math.pi - math.pi * i / n
        pts.append((a * math.cos(t), wall + b * math.sin(t)))
    pts += [(a, wall), (a, 0.0)]
    return pts


def prism(name, prof, x0, x1, m):
    """extrude a YZ profile along X (closed)"""
    bm = bmesh.new()
    v0 = [bm.verts.new((x0, y, z)) for y, z in prof]; v1 = [bm.verts.new((x1, y, z)) for y, z in prof]
    n = len(prof)
    for i in range(n):
        j = (i + 1) % n; bm.faces.new((v0[i], v0[j], v1[j], v1[i]))
    bm.faces.new(v0[::-1]); bm.faces.new(v1)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = link(bpy.data.objects.new(name, me)); me.materials.append(m); return ob


def trap_tunnel(name, xc, y0, y1, wb, wt, h, m, z0=0.0):
    prof = [(xc - wb / 2, z0), (xc + wb / 2, z0), (xc + wt / 2, z0 + h), (xc - wt / 2, z0 + h)]
    bm = bmesh.new()
    a = [bm.verts.new((x, y0, z)) for x, z in prof]; b = [bm.verts.new((x, y1, z)) for x, z in prof]
    for i in range(4):
        j = (i + 1) % 4; bm.faces.new((a[i], a[j], b[j], b[i]))
    bm.faces.new(a[::-1]); bm.faces.new(b)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = link(bpy.data.objects.new(name, me)); me.materials.append(m); return ob


def hemi(name, c, r, m, seg=48):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=seg // 2, radius=r)
    for v in [v for v in bm.verts if v.co.z < -1e-4]: v.co.z = 0.0
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = link(bpy.data.objects.new(name, me)); ob.location = c; me.materials.append(m)
    bpy.context.view_layer.objects.active = ob
    return ob


def boolean(ob, cutter, op='DIFFERENCE'):
    md = ob.modifiers.new('b_' + cutter.name, 'BOOLEAN'); md.operation = op; md.object = cutter; md.solver = 'EXACT'
    md.material_mode = 'TRANSFER'
    cutter.hide_render = True; cutter.hide_viewport = True
    return md


CAVE = {}


def build_cave(section_y=None, polish=0.035, ground=True, chamber_lamp=True, rock_detail=2):
    """Sudama-type cave cut into a granite whaleback: dressed flat facade, trapezoid door, barrel-vault hall,
    narrow passage, hemispherical chamber. section_y: cut away everything in front of this y (cutaway view)"""
    pg = granite('polished', polish); CAVE['pg'] = pg
    rk = rock_mat('rock', 'rock_face', 0.14, (0.56, 0.55, 0.53), 1.0, sat=0.22)
    dr = rock_mat('dressed', 'rock_face', 0.7, (0.62, 0.58, 0.54), 0.3, 0.8, sat=0.45)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=1, location=(0, 0, 0))
    rock = bpy.context.active_object; rock.name = 'ROCK'
    rock.data.transform(Matrix.Diagonal((34, 24, 15, 1)))
    rock.location = (2.0, 16.8, -4.0); assign(rock, rk)
    bpy.ops.object.shade_smooth()
    if rock_detail:
        ss = rock.modifiers.new('ss', 'SUBSURF'); ss.levels = ss.render_levels = rock_detail
    tx = bpy.data.textures.new('rockN', 'CLOUDS'); tx.noise_scale = 7.0; tx.noise_depth = 4
    dp = rock.modifiers.new('dp', 'DISPLACE'); dp.texture = tx; dp.strength = 2.4; dp.mid_level = 0.5
    tx2 = bpy.data.textures.new('rockN2', 'VORONOI'); tx2.noise_scale = 3.0
    dp2 = rock.modifiers.new('dp2', 'DISPLACE'); dp2.texture = tx2; dp2.strength = -1.3; dp2.mid_level = 0.0
    fac = box('facadeCut', (6.4, 10, 5.6), (0, FACE_Y - 5, GROUND_Z + 2.8 - 0.05), dr)
    boolean(rock, fac)
    hall = prism('hallCut', vault_profile(), -HALL_L / 2, HALL_L / 2, pg.m); boolean(rock, hall)
    door = trap_tunnel('doorCut', 0.0, FACE_Y - 0.4, -HALL_W / 2 + 0.2, 1.08, 0.86, 1.95, pg.m); boolean(rock, door)
    # passage + hemispherical chamber at +x end
    pas = prism('pasCut', [(-0.42, 0.0), (-0.42, 1.55), (-0.3, 1.78), (0.3, 1.78), (0.42, 1.55), (0.42, 0.0)],
                HALL_L / 2 - 0.2, HALL_L / 2 + 1.25, pg.m); boolean(rock, pas)
    ch = hemi('chamberCut', (HALL_L / 2 + 1.1 + 2.9, 0, 0), 2.9, pg.m); boolean(rock, ch)
    if section_y is not None:
        sec = box('secCut', (40, 20, 30), (0, section_y - 10, 0), dr); boolean(rock, sec)
        CAVE['sec'] = sec
    if ground:
        g = plane('GROUND', 900, 900, (0, 0, GROUND_Z), ground_mat())
        # stone step at the door
        stp = box('step', (2.2, 1.1, 0.36), (0, FACE_Y - 0.5, GROUND_Z + 0.17), dr)
        bv = stp.modifiers.new('bv', 'BEVEL'); bv.width = 0.05; bv.segments = 3
    if chamber_lamp:
        point('chLamp', (HALL_L / 2 + 3.6, 0.8, 0.6), 18, (1.0, 0.55, 0.22), 0.1)
    CAVE.update(rock=rock, rk=rk, dr=dr)
    return rock


def ground_mat():
    """two Poly Haven ground sets blended by large noise + macro colour variation (kills visible tiling from the air)"""
    b = NB('groundMix'); p = b.n('ShaderNodeBsdfPrincipled'); p.inputs['Specular IOR Level'].default_value = 0.3
    tc = b.n('ShaderNodeTexCoord')
    def tset(base, sc):
        mp = b.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (sc, sc, sc); b.l(tc.outputs['Object'], mp.inputs[0])
        out = []
        for suf, nc in (('diff', False), ('rough', True), ('nor_gl', True)):
            t = b.n('ShaderNodeTexImage'); t.image = bpy.data.images.load(os.path.join(PH, f'{base}_{suf}_2k.jpg'), check_existing=True)
            if nc: t.image.colorspace_settings.name = 'Non-Color'
            b.l(mp.outputs[0], t.inputs[0]); out.append(t)
        return out
    A = tset('dry_ground_rocks', 0.11); B = tset('rocky_trail', 0.07)
    nz = b.n('ShaderNodeTexNoise', i_Scale=0.035, i_Detail=4.0); b.l(tc.outputs['Object'], nz.inputs[0])
    cr = b.n('ShaderNodeValToRGB'); b.l(nz.outputs['Fac'], cr.inputs[0]); cr.color_ramp.elements[0].position = 0.42; cr.color_ramp.elements[1].position = 0.6
    mc = b.n('ShaderNodeMix', data_type='RGBA'); b.l(cr.outputs[0], mc.inputs[0]); b.l(A[0].outputs[0], mc.inputs[6]); b.l(B[0].outputs[0], mc.inputs[7])
    nz2 = b.n('ShaderNodeTexNoise', i_Scale=0.012, i_Detail=3.0); b.l(tc.outputs['Object'], nz2.inputs[0])
    cr2 = b.n('ShaderNodeValToRGB'); b.l(nz2.outputs['Fac'], cr2.inputs[0])
    cr2.color_ramp.elements[0].color = (0.55, 0.47, 0.38, 1); cr2.color_ramp.elements[1].color = (0.92, 0.82, 0.68, 1)
    mm = b.n('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); mm.inputs[0].default_value = 1.0
    b.l(mc.outputs[2], mm.inputs[6]); b.l(cr2.outputs[0], mm.inputs[7]); b.l(mm.outputs[2], p.inputs['Base Color'])
    mr = b.n('ShaderNodeMix'); b.l(cr.outputs[0], mr.inputs[0]); b.l(A[1].outputs[0], mr.inputs[2]); b.l(B[1].outputs[0], mr.inputs[3])
    b.l(mr.outputs[0], p.inputs['Roughness'])
    mn = b.n('ShaderNodeMix', data_type='RGBA'); b.l(cr.outputs[0], mn.inputs[0]); b.l(A[2].outputs[0], mn.inputs[6]); b.l(B[2].outputs[0], mn.inputs[7])
    nm = b.n('ShaderNodeNormalMap', i_Strength=0.8); b.l(mn.outputs[2], nm.inputs['Color']); b.l(nm.outputs[0], p.inputs['Normal'])
    b.l(p.outputs[0], b.out.inputs[0])
    return b.m


def ray_z(x, y, top=80.0):
    dg = bpy.context.evaluated_depsgraph_get()
    hit, loc, nor, idx, ob, mw = bpy.context.scene.ray_cast(dg, Vector((x, y, top)), Vector((0, 0, -1)))
    return (loc, ob) if hit else (None, None)


def dress_landscape(seed=5, trees=70, shrubs=60, big=46, small=40):
    """Sketchfab acacias (babool-like) + shrubs on the plain; Cloughmore granite scan instanced as huge boulders
    piled on the whaleback (breaks the dome silhouette -> Barabar-style boulder hill) and scattered at its foot"""
    rnd = random.Random(seed)
    t1 = grab('acacia_47', 6.9, 'z'); t2 = grab('acacia2_47', 7.5, 'z')
    bl = grab('clough_47', 1.0, ground=False); desat(bl, 0.18, 0.85)
    for o in (t1, t2, bl): o.hide_render = True; o.location = (0, 0, -900)
    bpy.context.view_layer.update()
    def on_hill(x, y, m=1.0): return ((x - 2) / (36 * m)) ** 2 + ((y - 16.8) / (26 * m)) ** 2 < 1
    def clear_front(x, y): return -12 < x < 12 and y < -3
    n = k = 0
    while n < trees and k < 3000:
        k += 1
        r = rnd.uniform(14, 120) if rnd.random() < 0.55 else rnd.uniform(40, 220)
        ang = rnd.uniform(0, 2 * math.pi); x = 2 + math.cos(ang) * r * 1.2; y = 5 + math.sin(ang) * r
        if clear_front(x, y) or on_hill(x, y, 1.05): continue
        src = t1 if rnd.random() < 0.6 else t2
        instance(src, f'tree{n}', (x, y, GROUND_Z - 0.1), (0, 0, rnd.uniform(0, 6.28)), rnd.uniform(0.7, 1.3)); n += 1
    n = k = 0
    while n < shrubs and k < 3000:
        k += 1
        x = rnd.uniform(-60, 70); y = rnd.uniform(-45, 60)
        if clear_front(x, y) and abs(x) < 6 or on_hill(x, y, 0.92): continue
        src = t1 if rnd.random() < 0.5 else t2
        instance(src, f'shrub{n}', (x, y, GROUND_Z - 0.6), (rnd.uniform(-0.2, 0.2), 0, rnd.uniform(0, 6.28)), rnd.uniform(0.22, 0.42)); n += 1
    n = k = 0
    while n < big and k < 2000:
        k += 1
        x = rnd.uniform(-34, 38); y = rnd.uniform(-6, 42)
        if -9 < x < 9 and y < 4: continue                  # keep the dressed facade + door free
        loc, ob = ray_z(x, y)
        if loc is None or ob is None or ob.name != 'ROCK': continue
        sc = rnd.uniform(5.0, 14.0) * (1.0 if loc.z > 3 else 0.6)
        instance(bl, f'bld{n}', (loc.x, loc.y, loc.z - 0.04 * sc), (rnd.uniform(-0.5, 0.5), rnd.uniform(-0.5, 0.5), rnd.uniform(0, 6.28)), sc)
        n += 1
    n = k = 0
    while n < small and k < 2000:
        k += 1
        ang = rnd.uniform(0, 2 * math.pi); m = rnd.uniform(0.95, 1.4)
        x = 2 + math.cos(ang) * 36 * m; y = 16.8 + math.sin(ang) * 26 * m
        if -10 < x < 10 and y < 0: continue
        loc, ob = ray_z(x, y)
        if loc is None: continue
        sc = rnd.uniform(0.8, 3.5)
        instance(bl, f'bls{n}', (loc.x, loc.y, loc.z - 0.15 * sc), (rnd.uniform(-0.5, 0.5), rnd.uniform(-0.5, 0.5), rnd.uniform(0, 6.28)), sc)
        n += 1


def haytor_bg(loc=(60, 345, 50), rot=0.4, scale=1.0, dry=True):
    """Sketchfab granite-tor hill scan as Barabar hill backdrop; grass graded to dry Bihar scrub"""
    obs = import_flat('haytor_47'); relight_mats(obs, 0.95)
    root = empty('HAYTOR', loc); root.rotation_euler = (0, 0, rot); root.scale = (scale,) * 3
    for o in obs:
        o.parent = root
        for m in o.data.materials:
            if m is None or not m.use_nodes: continue
            nt = m.node_tree
            img = [n for n in nt.nodes if n.type == 'TEX_IMAGE']
            bsdf = [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED']
            if img and bsdf and dry and not m.get('dried'):
                hs = nt.nodes.new('ShaderNodeHueSaturation'); hs.inputs['Hue'].default_value = 0.5
                hs.inputs['Saturation'].default_value = 0.25; hs.inputs['Value'].default_value = 0.95
                bc = nt.nodes.new('ShaderNodeBrightContrast'); bc.inputs['Contrast'].default_value = 0.1
                nt.links.new(img[0].outputs[0], hs.inputs['Color']); nt.links.new(hs.outputs[0], bc.inputs[0])
                tint = nt.nodes.new('ShaderNodeMix'); tint.data_type = 'RGBA'; tint.blend_type = 'MULTIPLY'; tint.inputs[0].default_value = 1.0
                tint.inputs[7].default_value = (1.0, 0.8, 0.6, 1); nt.links.new(bc.outputs[0], tint.inputs[6])
                nt.links.new(tint.outputs[2], bsdf[0].inputs['Base Color'])
                bsdf[0].inputs['Roughness'].default_value = 0.95; bsdf[0].inputs['Specular IOR Level'].default_value = 0.2
                m['dried'] = 1
    return root


def scatter_boulders(n=10, seed=3, xr=(-40, 40), yr=(-30, -8), smin=0.04, smax=0.12):
    src = grab('clough_47', 1.0, ground=False)
    # keep native scan material, scaled per instance (scan is ~17 m)
    src.hide_render = True; src.location = (0, 0, -500)
    rnd = random.Random(seed); out = []
    for i in range(n):
        x = rnd.uniform(*xr); y = rnd.uniform(*yr)
        if abs(x) < 4.5 and y > -12: continue
        s = rnd.uniform(smin, smax) * 17
        o = instance(src, f'bld{i}', (x, y, GROUND_Z - 0.25 * s * 0.2), (0, 0, rnd.uniform(0, 6.28)), s)
        out.append(o)
    return out


def ext_world(sun_az=235, sun_el=12, sun_s=4.5, hdri_s=0.65, mist=0.35, col=(1.0, 0.76, 0.52)):
    world_hdri('farm_sunset', hdri_s, sun_az, 0.8)
    sun(sun_az, sun_el, sun_s, col, 1.2)
    compositor(mist=mist, haze=(0.88, 0.78, 0.66), glare=0.35, glare_thr=1.6, mist_start=25, mist_depth=520)


def interior_torches(power=110, which=(0, 1, 2)):
    spots = [(-2.6, 2.35, 0), (2.4, 2.35, 0), (-3.9, -2.3, 0)]
    out = []
    for k in which:
        out.append(torch_stand(f'T{k}', spots[k], power, seed=k + 3))
    return out


def door_bounce(e=180):
    """sunlight bouncing through the door into the hall"""
    area('doorFill', (0, -3.4, 1.0), (0, 2.9, 1.6), 1.0, e, (1.0, 0.82, 0.62), sy=1.9)


# ================================================================== SHOTS
def shot_S01():          # hook: aerial push toward the cave in the granite hill
    build_cave(); ext_world(225, 11)
    haytor_bg(); dress_landscape()
    interior_torches(90, (0,))
    cam_move([(1, (-26, -62, 26), (0, -4.6, 2.0)), (N, (-9, -27, 7.5), (0, -4.6, 1.4))], lens=30)
    TRACK['door'] = empty('trDoor', (0, FACE_Y, 1.0))


def shot_S02():          # torch flame sliding across the mirror-polished wall (grazing view)
    build_cave(ground=False); world_color((0.02, 0.018, 0.016), 1.0)
    interior_torches(120, (1, 2))
    torch_stand('T9', (0.6, 2.2, 0), 130, seed=9)
    door_bounce(120)
    cam_move([(1, (-4.6, 2.05, 1.55), (1.6, 2.97, 1.45)), (N, (-2.4, 1.85, 1.65), (3.6, 2.97, 1.35))], lens=32, fstop=2.8, focus=1.8)
    compositor(glare=0.55, glare_thr=1.2, glare_size=8)


def shot_S03():          # establishing: the cave facade in the hill, golden hour
    build_cave(); ext_world(240, 9, 4.8)
    haytor_bg(); dress_landscape()
    interior_torches(100, (0, 1))
    cam_move([(1, (11, -25, 2.0), (0, -4.6, 1.8)), (N, (6.5, -20.5, 1.6), (0, -4.6, 1.7))], lens=28)
    TRACK['door'] = empty('trDoor', (0, FACE_Y, 2.4))


def shot_S04():          # push through the polished doorway
    build_cave(); ext_world(200, 14, 4.5)
    haytor_bg(); dress_landscape()
    interior_torches(110)
    door_bounce(140)
    cam_move([(1, (0.2, -10.5, 1.35), (0, 3, 1.15)), (N, (0.0, -3.1, 1.25), (0, 3, 1.25))], lens=26)


def shot_S05():          # Samrat Ashoka -> Ajivika: golden chakra in the dark hall
    build_cave(ground=False, polish=0.05); world_color((0.015, 0.013, 0.012), 1.0)
    interior_torches(90, (0, 1))
    ch = grab('chakra_47', 1.3, 'x', ground=False)
    gm = mat_pbr('gold', (1.0, 0.72, 0.32), 0.22, 1.0, coat=0.3)
    assign(ch, gm); ch.location = (0, 0.4, 1.7)
    for f, a in ((1, 0.0), (N, math.radians(60))):
        ch.rotation_euler = (0, a, 0); ch.keyframe_insert('rotation_euler', frame=f)
    ease(ch)
    area('chKey', (-1.6, -2.0, 3.2), (0, 0.4, 1.7), 1.2, 160, (1.0, 0.8, 0.55))
    area('chRim', (1.8, 2.5, 2.6), (0, 0.4, 1.7), 0.8, 120, (1.0, 0.6, 0.3))
    door_bounce(60)
    cam_move([(1, (0.5, -2.2, 1.45), (0, 0.4, 1.65)), (N, (0.25, -1.6, 1.55), (0, 0.4, 1.7))], lens=40, fstop=2.2, focus=ch)
    compositor(glare=0.6, glare_thr=1.0, glare_size=9)


def shot_S06():          # granite vs diamond blade
    world_hdri('farm_sunset', 0.55, 200, 0.8); sun(200, 24, 3.2, (1.0, 0.86, 0.72))
    rm6 = rock_mat('raw6', 'rock_face', 1.1, (0.62, 0.58, 0.55), 1.0, sat=0.35)
    blk = box('block', (1.6, 1.0, 0.7), (0, 0.1, -0.35), rm6)
    bv = blk.modifiers.new('bv', 'BEVEL'); bv.width = 0.03; bv.segments = 4
    ss = blk.modifiers.new('ss', 'SUBSURF'); ss.subdivision_type = 'SIMPLE'; ss.levels = ss.render_levels = 5
    tx = bpy.data.textures.new('blkN', 'CLOUDS'); tx.noise_scale = 0.15
    dp = blk.modifiers.new('dp', 'DISPLACE'); dp.texture = tx; dp.strength = 0.012
    # kerf (cut groove) along the block top
    kerf = box('kerf', (0.012, 0.75, 0.10), (0, -0.05, 0.0), mat_pbr('kerfm', (0.05, 0.05, 0.05), 0.9)); boolean(blk, kerf)
    gm = plane('gnd', 40, 40, (0, 0, -0.7), ground_mat())
    bg = grab('clough_47', 6.0, ground=True); bg.location = (2.5, 9.0, -0.9)
    bl = empty('BLADE', (0, 0, 0.22))
    steel = mat_pbr('steel', (0.2, 0.21, 0.23), 0.42, 1.0)
    core = cyl('core', 0.29, 0.005, (0, 0, 0), (0, math.pi / 2, 0), steel, 96); core.parent = bl
    segm = mat_pbr('seg', (0.09, 0.09, 0.095), 0.75, 0.3)
    for k in range(24):
        a = 2 * math.pi * k / 24
        s_ = box(f'sg{k}', (0.009, 0.06, 0.02), (0, math.cos(a) * 0.3, math.sin(a) * 0.3), segm)
        s_.rotation_euler = (a + math.pi / 2, 0, 0); s_.parent = bl
    lab = cyl('label', 0.13, 0.0062, (0, 0, 0), (0, math.pi / 2, 0), mat_pbr('lab', (0.75, 0.55, 0.08), 0.5, 0.2), 64); lab.parent = bl
    hub = cyl('hub', 0.05, 0.03, (0, 0, 0), (0, math.pi / 2, 0), steel, 32); hub.parent = bl
    for f, a in ((1, 0.0), (N, -math.pi * 2 * 6)):
        bl.rotation_euler = (a, 0, 0); bl.keyframe_insert('rotation_euler', frame=f)
    interp_all('LINEAR', only=['BLADE'])
    key(bl, 'location', 1, Vector((0, 0.25, 0.30))); key(bl, 'location', 14, Vector((0, 0.15, 0.24))); key(bl, 'location', N, Vector((0, -0.2, 0.24)))
    sparks('spk', (0, -0.28, 0.0), 14, N, 600, (0, -4.5, 1.6), 1.6, (1.0, 0.55, 0.18), 5, 0.0035, gravity=1.0)
    sparks('dust', (0, -0.28, 0.01), 14, N, 120, (0, -1.6, 0.9), 0.9, (0.6, 0.57, 0.53), 12, 0.0035, gravity=0.1)
    bpy.data.materials['dustm'].node_tree.nodes['Emission'].inputs['Strength'].default_value = 0.12
    point('spkL', (0, -0.35, 0.05), 4, (1.0, 0.6, 0.25), 0.05)
    cam_move([(1, (0.95, -1.25, 0.42), (0, -0.05, 0.08)), (N, (0.78, -1.05, 0.34), (0, -0.1, 0.06))], lens=40, fstop=4.0, focus=1.35)
    compositor(glare=0.35, glare_thr=1.5, glare_size=7)


def shot_S07():          # plan cutaway: 10 m hall + passage + round chamber, roof sliced off
    build_cave(polish=0.04, ground=True); ext_world(230, 30, 3.0, 0.5, 0.0, (1.0, 0.8, 0.6))
    rock = CAVE['rock']
    secm = rock_mat('secm', 'rock_face', 0.12, (0.5, 0.47, 0.44), 0.6, sat=0.4)
    cut = box('topCut', (60, 60, 40), (0, 0, 1.75 + 20), secm); boolean(rock, cut)
    bpy.data.objects['step'].hide_render = True
    interior_torches(150, (0, 1, 2))
    tk = area('topKey', (2, -2, 12), (2, 0, 0), 10, 1500, (1.0, 0.95, 0.88)); tk.visible_glossy = False
    bpy.context.scene.world.node_tree.nodes['Background'].inputs[1].default_value = 0.3
    for nm, p in dict(A=(-HALL_L / 2, -HALL_W / 2 - 0.25, 1.76), B=(HALL_L / 2, -HALL_W / 2 - 0.25, 1.76),
                      C=(-HALL_L / 2 - 0.25, -HALL_W / 2, 1.76), D=(-HALL_L / 2 - 0.25, HALL_W / 2, 1.76),
                      K=(HALL_L / 2 + 4.0, 0, 0.0), Dr=(0, FACE_Y, 1.0)).items():
        TRACK[nm] = empty('tr' + nm, p)
    cam_move([(1, (-7.2, -1.6, 17.5), (2.4, 0, 0.0)), (N, (-6.0, -0.8, 15.5), (2.6, 0, 0.0))], lens=36)


def shot_S08():          # echo rings travelling along the vault
    build_cave(ground=False); world_color((0.012, 0.012, 0.014), 1.0)
    interior_torches(80, (0, 1))
    prof = vault_profile(HALL_W - 0.12, WALL_H - 0.02, APEX - 0.08, 32)
    for k in range(4):
        pts = [(0.0, y, z) for y, z in prof]
        m = mat_emit(f'ring{k}', (0.55, 0.85, 1.0), 0.0)
        r = curve_line(f'ring{k}', pts, 0.012, m)
        f0 = 1 + k * 12; f1 = f0 + 30
        key(r, 'location', f0, Vector((3.8, 0, 0))); key(r, 'location', f1, Vector((-4.6, 0, 0)))
        es = m.node_tree.nodes['Emission'].inputs['Strength']
        for f, v in ((f0 - 1, 0.0), (f0, 14.0 * (0.8 ** k)), (f1, 1.5), (f1 + 1, 0.0)):
            es.default_value = v; es.keyframe_insert('default_value', frame=f)
    point('srcGlow', (3.8, 0, 1.4), 15, (0.6, 0.85, 1.0), 0.3)
    cam_move([(1, (-4.7, -0.5, 1.35), (4.0, 0.2, 1.7)), (N, (-4.5, 0.4, 1.4), (4.0, -0.2, 1.75))], lens=22)
    compositor(glare=0.7, glare_thr=0.8, glare_size=8)


def shot_S09():          # looking out of the dark doorway -> "lost technology?"
    build_cave(); ext_world(190, 16, 5.5, 0.9)
    haytor_bg(); dress_landscape()
    interior_torches(110, (0, 1, 2)); door_bounce(150)
    area('hallFill', (0, 2.4, 2.6), (0, -2, 0.8), 3.0, 45, (1.0, 0.75, 0.5))
    cam_move([(1, (0.4, 2.5, 1.25), (0, -6, 1.05)), (N, (0.15, 1.2, 1.2), (0, -6, 1.05))], lens=24)


def shot_S10():          # patience: hourglass on the polished floor
    build_cave(ground=False); world_color((0.015, 0.013, 0.012), 1.0)
    interior_torches(110, (0, 1))
    hg = grab('hourglass_47', 0.34, 'z'); hg.location = (-1.2, 1.0, 0.0)
    torch_stand('Th', (-0.55, 1.75, 0), 110, seed=14)
    area('hgKey', (-2.2, 0.2, 1.2), (-1.2, 1.0, 0.2), 0.8, 40, (1.0, 0.75, 0.5))
    cam_move([(1, (-1.9, -0.25, 0.32), (-1.2, 1.0, 0.18)), (N, (-1.65, 0.2, 0.27), (-1.2, 1.0, 0.18))], lens=45, fstop=2.0, focus=hg)
    compositor(glare=0.5, glare_thr=1.2)


def chisel_hammer_rig():
    ch = grab('chisel_47', 0.36, 'z'); ml = grab('mallet_47', 0.36, 'z')
    return ch, ml


def shot_S11():          # iron chisel + hammer roughing out the granite
    world_color((0.03, 0.028, 0.026), 1.0)
    rm = rock_mat('raw', 'rock_face', 0.45, (0.5, 0.48, 0.46), 1.0, sat=0.35)
    wall = plane('face', 6, 6, (0, 0, 0), rm); wall.rotation_euler = (math.pi / 2, 0, 0)
    ss = wall.modifiers.new('ss', 'SUBSURF'); ss.subdivision_type = 'SIMPLE'; ss.levels = ss.render_levels = 6
    tx = bpy.data.textures.new('fx', 'CLOUDS'); tx.noise_scale = 0.12
    dp = wall.modifiers.new('dp', 'DISPLACE'); dp.texture = tx; dp.strength = 0.05; dp.direction = 'NORMAL'
    ch, ml = chisel_hammer_rig()
    assign(ml, mat_pbr('oldwood', (0.075, 0.042, 0.022), 0.6)); desat(ch, 0.6, 0.45)
    tip = Vector((0, -0.01, 1.0))
    d = Vector((0.25, -0.85, 0.45)).normalized()            # chisel axis: tip in the rock, butt toward camera/up
    q = Vector((0, 0, 1)).rotation_difference(d)
    piv = empty('chP', tip); piv.rotation_mode = 'QUATERNION'; piv.rotation_quaternion = q
    ch.parent = piv; ch.location = (0, 0, 0)
    butt = tip + d * 0.36
    # mallet: head axis = model X, handle = model Z (head at top ~0.36)
    vs = np.array([v.co[:] for v in ml.data.vertices]); top = vs[vs[:, 2] > vs[:, 2].max() - 0.06]
    hz = float(top[:, 2].mean()); hx = float(top[:, 0].mean()); hl = float(top[:, 0].max() - top[:, 0].min()) / 2
    ml.data.transform(Matrix.Translation((-hx, 0, 0)))
    up = Vector((1.0, 0.15, -0.25)); hdir = (up - up.dot(d) * d).normalized()   # handle direction
    side = hdir.cross(d).normalized()
    R = Matrix((d, side, hdir)).transposed()                   # model x->d, y->side, z->hdir
    hit_center = butt + d * hl
    P = hit_center - hdir * hz
    mp = empty('mlP', P); mp.rotation_mode = 'QUATERNION'
    ml.parent = mp; ml.location = (0, 0, 0)
    base_q = R.to_quaternion()
    strikes = [12, 32, 52]
    def swing(f, ang):
        mp.rotation_quaternion = Quaternion(side, ang) @ base_q; mp.keyframe_insert('rotation_quaternion', frame=max(1, f))
    swing(1, 0.9)
    for i, s_ in enumerate(strikes):
        swing(s_ - 9, 0.95); swing(s_, 0.0); swing(s_ + 4, 0.25)
        off0 = d * (-0.004 * i); off1 = d * (-0.004 * (i + 1))
        key(piv, 'location', s_, tip + off0); key(piv, 'location', s_ + 1, tip + off1)
        sparks(f'chip{i}', (tip.x, tip.y - 0.03, tip.z), s_, s_ + 2, 70, (0.3, -2.4, 1.2), 1.6, (0.38, 0.35, 0.32), 18, 0.02, gravity=1.0)
        sparks(f'spk{i}', (tip.x, tip.y - 0.03, tip.z), s_, s_ + 1, 40, (0.3, -3, 1.5), 2.5, (1.0, 0.6, 0.2), 4, 0.006, gravity=1.0)
        bpy.data.materials[f'chip{i}m'].node_tree.nodes['Emission'].inputs['Strength'].default_value = 0.6
    ease(mp)
    area('key', (-1.6, -1.6, 2.4), (0, 0, 1.0), 1.5, 170, (1.0, 0.78, 0.55))
    area('rim', (1.5, -0.5, 1.8), (0, 0, 1.0), 1.0, 90, (0.7, 0.8, 1.0))
    cam_move([(1, (-0.42, -0.95, 1.32), (0.08, -0.14, 1.07)), (N, (-0.34, -0.85, 1.28), (0.08, -0.14, 1.07))], lens=34, fstop=4.0, focus=0.9)
    compositor(glare=0.4, glare_thr=1.4)


def shot_S12():          # grinding with water + sand: coarse -> fine -> powder -> burnish = mirror
    world_color((0.02, 0.018, 0.016), 1.0)
    g = granite('slab', 0.8, 1.6)
    slab = box('slab', (2.4, 1.6, 0.4), (0, 0, -0.2), g.m)
    # wet slurry overlay inside the granite shader
    nt = g.m.node_tree
    vor = g.n('ShaderNodeTexVoronoi', i_Scale=40.0); g.l(g.mp.outputs[0], vor.inputs[0])
    vs = vor.inputs['Scale']
    for f, v in ((1, 40.0), (60, 40.0), (75, 160.0), (88, 160.0), (100, 700.0)):
        vs.default_value = v; vs.keyframe_insert('default_value', frame=f)
    cr = g.n('ShaderNodeValToRGB'); g.l(vor.outputs['Distance'], cr.inputs[0])
    cr.color_ramp.elements[0].position = 0.0; cr.color_ramp.elements[0].color = (1, 1, 1, 1)
    cr.color_ramp.elements[1].position = 0.32; cr.color_ramp.elements[1].color = (0, 0, 0, 1)
    sl = g.n('ShaderNodeValue'); sl.label = 'SLURRY'
    for f, v in ((1, 0.95), (100, 0.75), (106, 0.0), (N, 0.0)):
        sl.outputs[0].default_value = v; sl.outputs[0].keyframe_insert('default_value', frame=f)
    mm = g.n('ShaderNodeMath', operation='MULTIPLY'); g.l(cr.outputs[0], mm.inputs[0]); g.l(sl.outputs[0], mm.inputs[1])
    mud = g.n('ShaderNodeMath', operation='MULTIPLY'); mud.inputs[1].default_value = 1.0; g.l(sl.outputs[0], mud.inputs[0])
    mudc = g.n('ShaderNodeMix', data_type='RGBA'); g.l(mud.outputs[0], mudc.inputs[0]); g.l(g.col, mudc.inputs[6])
    mudc.inputs[7].default_value = (0.25, 0.19, 0.12, 1)
    sandc = g.n('ShaderNodeMix', data_type='RGBA'); g.l(mm.outputs[0], sandc.inputs[0]); g.l(mudc.outputs[2], sandc.inputs[6])
    sandc.inputs[7].default_value = (0.72, 0.62, 0.46, 1)
    g.l(sandc.outputs[2], g.p.inputs['Base Color'])
    # water film coat over the whole wet area while grinding
    cw = g.p.inputs['Coat Weight']
    for f, v in ((1, 0.25), (100, 0.25), (106, 0.0), (N, 0.0)):
        cw.default_value = v; cw.keyframe_insert('default_value', frame=f)
    g.p.inputs['Coat Roughness'].default_value = 0.3
    for f, v in ((1, 0.8), (60, 0.62), (80, 0.45), (104, 0.3), (112, 0.3), (140, 0.035), (N, 0.03)):
        set_rough(g, f, v)
    # abrader block (sandstone) then burnishing pebble
    ab = box('abrader', (0.26, 0.15, 0.09), (0, 0, 0.045), rock_mat('sst', 'rocky_trail', 2.5, (0.75, 0.62, 0.48), 0.6))
    bv = ab.modifiers.new('bv', 'BEVEL'); bv.width = 0.02; bv.segments = 3
    pb = grab('pebble_47', 0.13, keep=['Object_8']); pb.location = (0, 0, 0)
    pbm = mat_pbr('agate', (0.32, 0.22, 0.17), 0.15, 0.0, coat=0.8); assign(pb, pbm)
    for f in range(1, N + 1):
        ph = math.sin(f * 2 * math.pi / 18)
        if f <= 104:
            ab.location = (0.28 * ph, 0.05 * math.cos(f * 2 * math.pi / 36), 0.045); ab.keyframe_insert('location', frame=f)
            pb.location = (0, 0, -3); pb.keyframe_insert('location', frame=f)
        else:
            ab.location = (0, 0.0, -3); ab.keyframe_insert('location', frame=f)
            pb.location = (0.32 * math.sin(f * 2 * math.pi / 14), 0.06 * math.cos(f * 2 * math.pi / 28), 0.012 if f < 140 else 0.4)
            pb.keyframe_insert('location', frame=f)
    pot = instance(pot_src(), 'waterpot', (-0.75, 0.55, 0.0)); pot.scale = (1.2,) * 3
    sp = grab('sandpile_47', 0.5); sp.location = (0.85, 0.6, 0.0)
    torch_stand('Tg', (0.35, 1.15, 0.0), 140, seed=12)
    sk = area('sk', (-1.4, -1.2, 1.6), (0, 0.2, 0), 1.6, 45, (1.0, 0.85, 0.7)); sk.visible_glossy = False
    wall = plane('bgwall', 6, 3, (0, 2.2, 1.2), granite('bgw', 0.1, 0.6).m); wall.rotation_euler = (math.pi / 2, 0, 0)
    cam_move([(1, (0.15, -1.05, 0.32), (0.05, 0.6, 0.02)), (N, (-0.05, -0.85, 0.26), (0.0, 0.6, 0.02))], lens=35, fstop=4.5, focus=0.95)
    compositor(glare=0.5, glare_thr=1.2)


def shot_S14():          # proof: Brahmi inscription cut OVER the polish
    world_color((0.015, 0.014, 0.013), 1.0)
    g = granite('insc', 0.04, 1.0, 0.9)
    TX = os.path.join(AS, 'tex47')
    def img(nm):
        t = g.n('ShaderNodeTexImage'); t.image = bpy.data.images.load(os.path.join(TX, nm)); t.image.colorspace_settings.name = 'Non-Color'
        t.extension = 'CLIP'; return t
    uv = g.n('ShaderNodeTexCoord')
    mk = img('brahmi_mask.png'); bp = img('brahmi_bump.png'); cp = img('brahmi_chip.png')
    mpi = g.n('ShaderNodeMapping'); mpi.inputs['Scale'].default_value = (5.0, 7.2727, 1.0); mpi.inputs['Location'].default_value = (-2.0, -3.1364, 0)
    g.l(uv.outputs['UV'], mpi.inputs[0])
    for t in (mk, bp, cp): g.l(mpi.outputs[0], t.inputs[0])
    gc = g.n('ShaderNodeMix', data_type='RGBA'); g.l(cp.outputs[0], gc.inputs[0]); g.l(g.col, gc.inputs[6])
    gc.inputs[7].default_value = (0.12, 0.11, 0.1, 1)
    gk = g.n('ShaderNodeMix', data_type='RGBA'); g.l(mk.outputs[0], gk.inputs[0]); g.l(gc.outputs[2], gk.inputs[6])
    gk.inputs[7].default_value = (0.035, 0.032, 0.03, 1)
    g.l(gk.outputs[2], g.p.inputs['Base Color'])
    rr = g.n('ShaderNodeMath', operation='MAXIMUM'); g.l(cp.outputs[0], rr.inputs[0]); rr.inputs[1].default_value = 0.0
    rmul = g.n('ShaderNodeMath', operation='MULTIPLY'); g.l(cp.outputs[0], rmul.inputs[0]); rmul.inputs[1].default_value = 0.75
    rmax = g.n('ShaderNodeMath', operation='MAXIMUM'); g.l(rmul.outputs[0], rmax.inputs[0])
    g.l([l for l in g.p.inputs['Roughness'].links][0].from_socket, rmax.inputs[1])
    g.l(rmax.outputs[0], g.p.inputs['Roughness'])
    inv = g.n('ShaderNodeMath', operation='SUBTRACT'); inv.inputs[0].default_value = 1.0; g.l(bp.outputs[0], inv.inputs[1])
    bm2 = g.n('ShaderNodeBump', i_Strength=0.9, i_Distance=0.004); g.l(inv.outputs[0], bm2.inputs['Height'])
    g.l(g.bm.outputs[0], bm2.inputs['Normal']); g.l(bm2.outputs[0], g.p.inputs['Normal'])
    pl = plane('insc', 6, 4, (0, 0, 1.4), g.m); pl.rotation_euler = (math.pi / 2, 0, 0)
    # raking light sweeping across + torch reflection
    rk = area('rake', (-1.6, -0.25, 1.45), (0.4, 0, 1.4), 0.25, 50, (1.0, 0.84, 0.68))
    key(rk, 'location', 1, Vector((-1.7, -0.22, 1.5))); key(rk, 'location', N, Vector((-1.4, -0.35, 1.3)))
    torch_stand('Ti', (0.6, -0.75, 0.3), 60, seed=21)
    cam_move([(1, (-0.48, -1.12, 1.43), (-0.29, 0, 1.40)), (N, (-0.18, -0.78, 1.41), (-0.27, 0, 1.40))], lens=38, fstop=5.6, focus=0.95)
    TRACK['ins'] = empty('trIns', (0, 0, 1.4))
    compositor(glare=0.4, glare_thr=1.3)


def chaitya_arch(cz=2.05, r=1.18, n=60, lift=0.24):
    """ogee / horseshoe chaitya arch outline (copy of a timber-and-thatch hut end), points in XZ"""
    pts = []
    for i in range(n + 1):
        t = math.radians(-12) + (math.pi + math.radians(24)) * i / n
        x = -r * math.cos(t); z = cz + r * math.sin(t)
        s = max(0.0, math.sin(t)); z += lift * s ** 40
        x *= 1.0 - 0.1 * s ** 40
        pts.append((x, z))
    return pts


def shot_S15():          # Lomas Rishi facade: chaitya arch + elephant frieze
    ext_world(250, 14, 4.2, 0.6, 0.15)
    dr = rock_mat('dressed', 'rock_face', 0.9, (0.62, 0.58, 0.54), 0.25, 0.8, sat=0.45)
    rk = rock_mat('rock', 'rock_face', 0.25, (0.6, 0.56, 0.52), 1.0, sat=0.45)
    plane('gnd', 300, 300, (0, 0, -0.3), rock_mat('ground', 'dry_ground_rocks', 0.12, (0.75, 0.66, 0.55), 0.6))
    face = box('face', (9, 1.0, 6), (0, 0.5, 2.6), dr)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1, location=(0, 6.2, 0.5))
    hill = bpy.context.active_object; hill.scale = (12, 6.5, 6.5); assign(hill, rk)
    tx = bpy.data.textures.new('hN', 'CLOUDS'); tx.noise_scale = 2.5
    ss = hill.modifiers.new('ss', 'SUBSURF'); ss.levels = ss.render_levels = 2
    dp = hill.modifiers.new('dp', 'DISPLACE'); dp.texture = tx; dp.strength = 1.2
    door = trap_tunnel('door', 0, -0.2, 2.0, 1.2, 0.98, 2.05, dr); boolean(face, door)
    dark = plane('inside', 2, 3, (0, 1.6, 1.0), mat_pbr('dk', (0.01, 0.01, 0.01), 0.9)); dark.rotation_euler = (math.pi / 2, 0, 0)
    point('inLamp', (0, 1.2, 1.0), 6, (1.0, 0.6, 0.3), 0.1)
    # arch bands (relief, projecting out of the face toward -y)
    arch = chaitya_arch()
    def band(name, pts, w, d, y0, m):
        prof = bpy.data.curves.new(name + 'p', 'CURVE'); sp = prof.splines.new('POLY'); sp.points.add(3)
        for p_, c in zip(sp.points, [(-w / 2, 0), (w / 2, 0), (w / 2, d), (-w / 2, d)]): p_.co = (*c, 0, 1)
        sp.use_cyclic_u = True
        po = link(bpy.data.objects.new(name + 'p', prof)); po.hide_render = True
        cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'; cu.bevel_mode = 'OBJECT'; cu.bevel_object = po
        s2 = cu.splines.new('POLY'); s2.points.add(len(pts) - 1)
        for p_, (x, z) in zip(s2.points, pts): p_.co = (x, y0, z, 1)
        ob = link(bpy.data.objects.new(name, cu)); cu.materials.append(m); return ob
    def scaled(pts, k, cz=2.05):
        return [(x * k, cz + (z - cz) * k) for x, z in pts]
    band('a_outer', scaled(arch, 1.32), 0.14, 0.11, -0.02, dr)
    band('a_lat', scaled(arch, 1.18), 0.1, 0.07, -0.02, dr)
    band('a_eleph', scaled(arch, 1.02), 0.2, 0.05, -0.02, dr)
    band('a_inner', scaled(arch, 0.86), 0.09, 0.09, -0.02, dr)
    # jambs below the arch (sloping)
    for sx in (-1, 1):
        j = box(f'jamb{sx}', (0.14, 0.12, 2.2), (sx * 0.98, -0.06, 1.0), dr); j.rotation_euler = (0, sx * math.radians(-2.5), 0)
    # lattice band: small rafter ends
    lat = scaled(arch, 1.18)
    for i in range(2, len(lat) - 2, 2):
        x, z = lat[i]
        bx = box(f'raf{i}', (0.035, 0.08, 0.06), (x, -0.08, z), dr)
        bx.rotation_euler = (0, -math.atan2(z - 2.05, x), 0)
    # elephant frieze: flattened Sketchfab elephant relief walking toward a stupa at the crown
    el = grab('elephant_47', 0.34, 'z'); el.data.transform(Matrix.Scale(0.25, 4, Vector((1, 0, 0))))
    el.data.transform(Matrix.Rotation(math.pi / 2, 4, 'Z'))
    assign(el, dr); el.hide_render = True; el.location = (0, 0, -50)
    eb = scaled(arch, 1.02)
    for k, i in enumerate([9, 16, 23, 37, 44, 51]):
        x, z = eb[i]; x2, z2 = eb[i + 1]
        ang = math.atan2(z2 - z, x2 - x)
        o = instance(el, f'el{k}', (x, -0.09, z - 0.14), (0, -ang, 0))
        if i > 30: o.scale = (-1, 1, 1); o.rotation_euler = (0, -(ang + math.pi), 0)
    for sx in (0,):
        x, z = eb[30]
        st = hemi('stupa', (x, -0.08, z - 0.1), 0.11, dr); st.scale = (1, 0.5, 1)
    TRACK['arch'] = empty('trA', (0, -0.1, 3.4))
    cam_move([(1, (1.8, -6.0, 0.9), (0, 0, 2.2)), (N, (0.9, -4.6, 1.0), (0, 0, 2.25))], lens=30)


def shot_S16():          # legacy: Ellora (Sketchfab photogrammetry)
    world_hdri('farm_sunset', 0.5, 210, 0.8); sun(210, 35, 1.6, (1.0, 0.88, 0.74))
    el = grab('ellora_47', 260.0, ground=True)
    for m in el.data.materials:
        nt = m.node_tree; p = [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'][0]; src = p.inputs['Base Color'].links[0].from_socket
        hs = nt.nodes.new('ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value = 0.7; hs.inputs['Value'].default_value = 0.8
        nt.links.new(src, hs.inputs['Color']); nt.links.new(hs.outputs[0], p.inputs['Base Color'])
    for m in bpy.data.materials:
        if m.use_nodes:
            for n in m.node_tree.nodes:
                if n.type == 'BSDF_PRINCIPLED': n.inputs['Specular IOR Level'].default_value = 0.15; n.inputs['Roughness'].default_value = 0.9
    TRACK['ell'] = empty('trE', (0, 0, 10))
    cam_move([(1, (-62, -88, 112), (5, 5, 0)), (N, (-50, -78, 100), (5, 5, 0))], lens=30)
    compositor(mist=0.2, haze=(0.85, 0.82, 0.78), mist_start=60, mist_depth=600)


def shot_S17():          # CTA: dusk, torch-lit doorway, slow pull back
    build_cave(); ext_world(250, 2.5, 2.2, 0.35, 0.4, (1.0, 0.55, 0.3))
    haytor_bg(); dress_landscape()
    interior_torches(170)
    torch_stand('Tdoor', (1.3, FACE_Y - 0.9, GROUND_Z + 0.35), 140, seed=31)
    cam_move([(1, (2.2, -11.5, 1.4), (0, -4.6, 1.5)), (N, (5.5, -21, 2.4), (0, -4.6, 2.2))], lens=30)


# ================================================================== main
sc = reset()
globals()['shot_' + SID]()
sc.frame_end = N
if os.environ.get("DBG"): exec(open(os.environ["DBG"]).read())
os.makedirs(OUT, exist_ok=True)
if MODE == 'track':
    from bpy_extras.object_utils import world_to_camera_view
    data = {}
    for f in range(1, N + 1):
        sc.frame_set(f); cam = sc.camera
        data[G0 + f - 1] = {k: [round(c, 4) for c in world_to_camera_view(sc, cam, o.matrix_world.translation)] for k, o in TRACK.items()}
    json.dump(data, open(os.path.join(OUT, f'trk_{SID}.json'), 'w'))
    print('TRACKED', len(data))
elif MODE == 'still':
    f = STILL_F or 1
    sc.frame_set(f)
    sc.render.filepath = os.path.join(OUT, f'still_{SID}_{f:04d}.jpg')
    bpy.ops.render.render(write_still=True)
else:
    f0 = int(os.environ.get('FR0', 1)); f1 = int(os.environ.get('FR1', N))
    sc.frame_start = f0; sc.frame_end = min(f1, N)
    sc.render.filepath = os.path.join(OUT, 'f_####')
    sc.render.use_overwrite = False
    bpy.ops.render.render(animation=True)
print('DONE', SID)
