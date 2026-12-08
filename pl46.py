"""reel46 Vande Bharat explainer - Blender 4.2 Cycles shots.
usage: blender -b -P pl46.py -- SID still|anim|track RES SPP [frame]
env: ASSETS=dir (models/<name>/scene.gltf, ph/*)  OUT=dir  FR0 FR1 (local frames 1..N)"""
import bpy, bmesh, sys, os, math, random, json
from mathutils import Vector, Matrix, Euler

A = sys.argv[sys.argv.index('--') + 1:]
SID, MODE, RES, SPP = A[0], A[1], float(A[2]), int(A[3])
STILL_F = int(A[4]) if len(A) > 4 else None
HERE = os.path.dirname(os.path.abspath(__file__))
AS = os.environ.get('ASSETS', os.path.join(HERE, 'assets'))
MD = os.path.join(AS, 'models')
PH = os.path.join(AS, 'ph')
OUT = os.environ.get('OUT', os.path.join(HERE, 'frames', SID))
FPS = 25
SHOTS = {'S01': (0, 60), 'S02': (60, 100), 'S03': (100, 196), 'S04': (196, 352), 'S05': (352, 525),
         'S06': (525, 680), 'S07': (680, 757), 'S08': (757, 904), 'S09': (904, 990), 'S10': (990, 1090),
         'S11': (1090, 1190), 'S12': (1190, 1318), 'S13': (1318, 1374), 'S14': (1374, 1492), 'S15': (1492, 1669),
         'S16': (1669, 1705), 'S17': (1705, 1785), 'S18': (1785, 1827), 'S19': (1827, 2001), 'S20': (2040, 2192)}
G0, G1 = SHOTS[SID]
N = G1 - G0
def L(g): return g - G0 + 1          # global frame -> local frame
TRACK = {}                            # name -> object/empty for 2D tracking
XRAY_OPAC = float(os.environ.get('XOPAC', 0.55))
random.seed(46)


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
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc); ob = bpy.context.active_object; ob.name = name
    ob.scale = size; bpy.ops.object.transform_apply(scale=True)
    if m: assign(ob, m)
    if parent: ob.parent = parent
    return ob


def cyl(name, r, depth, loc=(0, 0, 0), rot=(0, 0, 0), m=None, verts=32):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=depth, location=loc, rotation=rot)
    ob = bpy.context.active_object; ob.name = name; bpy.ops.object.shade_smooth()
    if m: assign(ob, m)
    return ob


def plane(name, sx, sy, loc=(0, 0, 0), m=None):
    bpy.ops.mesh.primitive_plane_add(size=1, location=loc); ob = bpy.context.active_object; ob.name = name
    ob.scale = (sx, sy, 1); bpy.ops.object.transform_apply(scale=True)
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


# ------------------------------------------------------------------ the Vande Bharat rake (vb_a sliced)
S = 1.77
CUTS = [17.15, 30.2, 43.15, 56.2]
CAR0 = 19.65 * S                 # front car length (nose->cut)
CARM = 13.0 * S                  # middle car length
NCARS = 16
TL = 2 * CAR0 + 14 * CARM        # rake length ~392 m
ZOFF = 1.22 * S                  # wheel bottom -> rail top


def car_span(k):
    if k == 0: return 0.0, CAR0
    if k == NCARS - 1: return TL - CAR0, TL
    s = CAR0 + (k - 1) * CARM; return s, s + CARM


def bogie_x(k):
    s, e = car_span(k)
    if k == 0: return [14.2, 31.0]
    if k == NCARS - 1: return [TL - 31.0, TL - 14.2]
    return [s + 3.9, s + 19.1]


VB_MAT = {}


def vb_materials(mode):
    """mode real / xray. returns dict orig_material_name -> material"""
    xr = mode == 'xray'
    white = mat_pbr('vb_white', (0.86, 0.87, 0.89), rough=0.22, coat=0.7) if not xr else None
    out = {}
    for m in list(bpy.data.materials):
        if not m.name.startswith('Material') or m.name.startswith('Material_x'): continue
        nt = m.node_tree; p = nt.nodes.get('Principled BSDF')
        if p is None: continue
        texd = any(n.type == 'TEX_IMAGE' for n in nt.nodes)
        if not xr:
            if m.name == 'Material_9': out[m.name] = white; continue
            if m.name == 'Material':
                p.inputs['Base Color'].default_value = (0.01, 0.09, 0.42, 1); p.inputs['Roughness'].default_value = 0.25
                p.inputs['Coat Weight'].default_value = 0.6
            elif m.name in ('Material_4', 'Material_1'):
                p.inputs['Base Color'].default_value = (0.012, 0.014, 0.018, 1); p.inputs['Roughness'].default_value = 0.06
                p.inputs['Coat Weight'].default_value = 1.0; p.inputs['Specular IOR Level'].default_value = 0.8
            elif m.name == 'Material_6':
                p.inputs['Base Color'].default_value = (0.07, 0.07, 0.075, 1); p.inputs['Roughness'].default_value = 0.6
            elif texd:
                p.inputs['Roughness'].default_value = 0.25; p.inputs['Coat Weight'].default_value = 0.6
            else:
                c = p.inputs['Base Color'].default_value
                p.inputs['Base Color'].default_value = (max(c[0], 0.03), max(c[1], 0.03), max(c[2], 0.032), 1)
                p.inputs['Roughness'].default_value = 0.45; p.inputs['Metallic'].default_value = 0.5
            out[m.name] = m
    return out


def xray_mats():
    """ghost shell / glowing windows / bogie with object prop 'pw' (0..1 amber) and 'rg' (0..1 green)"""
    b0 = NB('x_shell'); p0 = b0.n('ShaderNodeBsdfPrincipled')
    p0.inputs['Base Color'].default_value = (0.02, 0.026, 0.04, 1); p0.inputs['Roughness'].default_value = 0.12; p0.inputs['Coat Weight'].default_value = 1.0
    tp0 = b0.n('ShaderNodeBsdfTransparent'); lw = b0.n('ShaderNodeLayerWeight'); lw.inputs[0].default_value = 0.45
    mr0 = b0.n('ShaderNodeMapRange'); mr0.inputs['To Min'].default_value = XRAY_OPAC; mr0.inputs['To Max'].default_value = 1.0
    b0.l(lw.outputs['Facing'], mr0.inputs[0])
    mx0 = b0.n('ShaderNodeMixShader'); b0.l(mr0.outputs[0], mx0.inputs[0]); b0.l(tp0.outputs[0], mx0.inputs[1]); b0.l(p0.outputs[0], mx0.inputs[2])
    b0.l(mx0.outputs[0], b0.out.inputs[0]); shell = b0.m
    win = mat_emit('x_win', (0.75, 0.85, 1.0), 0.4)
    # bogie / underfloor: base dark metal + emission amber*pw + green*rg
    b = NB('x_bogie'); p = b.n('ShaderNodeBsdfPrincipled')
    p.inputs['Base Color'].default_value = (0.03, 0.03, 0.035, 1); p.inputs['Roughness'].default_value = 0.35; p.inputs['Metallic'].default_value = 0.6
    a1 = b.n('ShaderNodeAttribute', attribute_type='OBJECT', attribute_name='pw')
    a2 = b.n('ShaderNodeAttribute', attribute_type='OBJECT', attribute_name='rg')
    mx = b.n('ShaderNodeMix', data_type='RGBA'); mx.inputs[6].default_value = (1.0, 0.55, 0.12, 1); mx.inputs[7].default_value = (0.2, 1.0, 0.45, 1)
    b.l(a2.outputs['Fac'], mx.inputs['Factor'])
    su = b.n('ShaderNodeMath', operation='ADD'); b.l(a1.outputs['Fac'], su.inputs[0]); b.l(a2.outputs['Fac'], su.inputs[1])
    ms = b.n('ShaderNodeMath', operation='MULTIPLY'); ms.inputs[1].default_value = 9.0; b.l(su.outputs[0], ms.inputs[0])
    b.l(mx.outputs[2], p.inputs['Emission Color']); b.l(ms.outputs[0], p.inputs['Emission Strength'])
    b.l(p.outputs[0], b.out.inputs[0])
    rim = mat_emit('x_rim', (0.9, 0.95, 1.0), 0.9)
    return {'Material_9': shell, 'Material': rim, 'Material_1': shell, 'Material_4': win, 'Material_14': b.m,
            'Material_15': b.m, 'Material_6': shell, 'Material_7': shell, 'Material_5': shell, 'Material_8': shell,
            'Material_10': shell, 'Material_11': shell, 'Material_12': shell, 'Material_13': shell,
            'Material_2': shell, 'Material_3': win}


def slice_mesh(me_src, x0, x1, name):
    me = me_src.copy(); me.name = name
    bm = bmesh.new(); bm.from_mesh(me)
    for x in (x0, x1):
        if x is None: continue
        g = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(bm, geom=g, plane_co=(x, 0, 0), plane_no=(1, 0, 0))
    kill = [f for f in bm.faces if not ((x0 is None or f.calc_center_median().x >= x0 - 1e-4) and (x1 is None or f.calc_center_median().x <= x1 + 1e-4))]
    bmesh.ops.delete(bm, geom=kill, context='FACES')
    bmesh.ops.translate(bm, verts=bm.verts, vec=(-(x0 if x0 is not None else -2.5), 0, 0))   # piece starts at x=0 (front car: nose)
    bm.to_mesh(me); bm.free()
    return me


def build_rake(mode='real', ncars=NCARS, bevel=True, nose_split=False):
    """returns TRAIN empty (origin = nose tip at rail level, train points -X, moves -X). cars as children."""
    global NCARS
    objs = import_gltf('vb_a')
    ms = [o for o in objs if o.type == 'MESH']
    for o in ms:
        mw = o.matrix_world.copy(); o.parent = None; o.matrix_world = mw
    for o in objs:
        if o.type != 'MESH': bpy.data.objects.remove(o)
    bpy.ops.object.select_all(action='DESELECT')
    for o in ms: o.select_set(True)
    bpy.context.view_layer.objects.active = ms[0]; bpy.ops.object.join()
    base = bpy.context.active_object
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    mats = vb_materials(mode) if mode == 'real' else xray_mats()
    for i, m in enumerate(base.data.materials):
        if m and m.name in mats: base.data.materials[i] = mats[m.name]
        elif mode == 'xray': base.data.materials[i] = mats['Material_9']
    me = base.data
    pieces = [slice_mesh(me, None, CUTS[0], 'car_front'), slice_mesh(me, CUTS[0], CUTS[1], 'car_m1'),
              slice_mesh(me, CUTS[1], CUTS[2], 'car_m2'), slice_mesh(me, CUTS[2], CUTS[3], 'car_m3')]
    bpy.data.objects.remove(base)
    for pm in pieces:
        bm = bmesh.new(); bm.from_mesh(pm)
        bmesh.ops.scale(bm, vec=(S, S, S), verts=bm.verts)
        bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, ZOFF))
        bm.to_mesh(pm); bm.free()
        pm.shade_smooth()
        try: pm.set_sharp_from_angle(angle=math.radians(35))
        except Exception: pass
    tr = empty('TRAIN')
    NCARS = ncars
    cars = []
    for k in range(ncars):
        if k == 0: me_k, loc, rz = pieces[0], (0, 0, 0), 0
        elif k == ncars - 1: me_k, loc, rz = pieces[0], (car_span(k)[1], 0, 0), math.pi
        else: me_k, loc, rz = pieces[1 + (k - 1) % 3], (car_span(k)[0], 0, 0), 0
        o = link(bpy.data.objects.new(f'car{k:02d}', me_k)); o.location = loc; o.rotation_euler = (0, 0, rz); o.parent = tr
        o['pw'] = 0.0; o['rg'] = 0.0
        if bevel and k in (0, ncars - 1):
            bv = o.modifiers.new('bev', 'BEVEL'); bv.width = 0.02; bv.segments = 2; bv.limit_method = 'ANGLE'; bv.harden_normals = False
        cars.append(o)
    tr['cars'] = [c.name for c in cars]
    return tr, cars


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


# ------------------------------------------------------------------ REAL world (golden-hour farmland + double line + OHE)
def field_material():
    b = NB('fields'); p = b.n('ShaderNodeBsdfPrincipled'); p.inputs['Roughness'].default_value = 0.92
    tc = b.n('ShaderNodeTexCoord'); sep = tc.outputs['Object']
    rot = b.n('ShaderNodeVectorRotate', rotation_type='Z_AXIS'); rot.inputs['Angle'].default_value = math.radians(9)
    b.l(sep, rot.inputs['Vector'])
    wn0 = b.n('ShaderNodeTexNoise'); wn0.inputs['Scale'].default_value = 0.012; b.l(sep, wn0.inputs['Vector'])
    wsub = b.n('ShaderNodeVectorMath', operation='SUBTRACT'); wsub.inputs[1].default_value = (0.5, 0.5, 0.5); b.l(wn0.outputs['Color'], wsub.inputs[0])
    wsc = b.n('ShaderNodeVectorMath', operation='SCALE'); wsc.inputs['Scale'].default_value = 6.0; b.l(wsub.outputs[0], wsc.inputs[0])
    wad = b.n('ShaderNodeVectorMath', operation='ADD'); b.l(rot.outputs[0], wad.inputs[0]); b.l(wsc.outputs[0], wad.inputs[1])
    dv = b.n('ShaderNodeVectorMath', operation='DIVIDE'); dv.inputs[1].default_value = (46.0, 24.0, 1.0)
    b.l(wad.outputs[0], dv.inputs[0])
    fl = b.n('ShaderNodeVectorMath', operation='FLOOR'); b.l(dv.outputs[0], fl.inputs[0])
    wn = b.n('ShaderNodeTexWhiteNoise', noise_dimensions='3D'); b.l(fl.outputs[0], wn.inputs['Vector'])
    cr = b.n('ShaderNodeValToRGB'); r = cr.color_ramp; r.interpolation = 'CONSTANT'
    cols = [(0.0, (0.10, 0.24, 0.03)), (0.20, (0.50, 0.40, 0.04)), (0.34, (0.18, 0.33, 0.04)), (0.50, (0.24, 0.15, 0.08)),
            (0.62, (0.62, 0.48, 0.06)), (0.76, (0.13, 0.28, 0.03)), (0.88, (0.34, 0.25, 0.12))]
    r.elements[0].position = 0; r.elements[0].color = (*cols[0][1], 1)
    r.elements[1].position = cols[1][0]; r.elements[1].color = (*cols[1][1], 1)
    for pos, c in cols[2:]:
        e = r.elements.new(pos); e.color = (*c, 1)
    b.l(wn.outputs['Value'], cr.inputs[0])
    # bund lines between fields
    fr = b.n('ShaderNodeVectorMath', operation='FRACTION'); b.l(dv.outputs[0], fr.inputs[0])
    sx = b.n('ShaderNodeSeparateXYZ'); b.l(fr.outputs[0], sx.inputs[0])
    def edge(o):
        m1 = b.n('ShaderNodeMath', operation='PINGPONG'); m1.inputs[1].default_value = 0.5; b.l(o, m1.inputs[0])
        m2 = b.n('ShaderNodeMath', operation='LESS_THAN'); m2.inputs[1].default_value = 0.008; b.l(m1.outputs[0], m2.inputs[0]); return m2.outputs[0]
    mxx = b.n('ShaderNodeMath', operation='MAXIMUM'); b.l(edge(sx.outputs[0]), mxx.inputs[0]); b.l(edge(sx.outputs[1]), mxx.inputs[1])
    # detail texture
    tm = b.n('ShaderNodeMapping'); tm.inputs['Scale'].default_value = (0.12, 0.12, 0.12); b.l(sep, tm.inputs[0])
    gt = b.n('ShaderNodeTexImage'); gt.image = bpy.data.images.load(os.path.join(PH, 'sparse_grass_diff_2k.jpg'), check_existing=True); b.l(tm.outputs[0], gt.inputs[0])
    ov = b.n('ShaderNodeMix', data_type='RGBA', blend_type='OVERLAY'); ov.inputs['Factor'].default_value = 0.65
    b.l(cr.outputs[0], ov.inputs[6]); b.l(gt.outputs[0], ov.inputs[7])
    # crop rows
    wv = b.n('ShaderNodeTexWave', wave_type='BANDS', bands_direction='Y'); wv.inputs['Scale'].default_value = 0.9
    wv.inputs['Distortion'].default_value = 0.5; b.l(sep, wv.inputs['Vector'])
    wr = b.n('ShaderNodeMapRange'); wr.inputs['To Min'].default_value = 0.82; wr.inputs['To Max'].default_value = 1.0; b.l(wv.outputs['Fac'], wr.inputs[0])
    mr = b.n('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); mr.inputs['Factor'].default_value = 1.0
    b.l(ov.outputs[2], mr.inputs[6]); b.l(wr.outputs[0], mr.inputs[7])
    # large noise variation
    nz = b.n('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 0.004; b.l(sep, nz.inputs['Vector'])
    nr = b.n('ShaderNodeMapRange'); nr.inputs['To Min'].default_value = 0.75; nr.inputs['To Max'].default_value = 1.15; b.l(nz.outputs['Fac'], nr.inputs[0])
    m3 = b.n('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); m3.inputs['Factor'].default_value = 1.0
    b.l(mr.outputs[2], m3.inputs[6]); b.l(nr.outputs[0], m3.inputs[7])
    # bunds = dry earth
    m4 = b.n('ShaderNodeMix', data_type='RGBA'); m4.inputs[7].default_value = (0.22, 0.17, 0.10, 1)
    b.l(mxx.outputs[0], m4.inputs['Factor']); b.l(m3.outputs[2], m4.inputs[6])
    # near track: dusty strip  |y| < 16
    ay = b.n('ShaderNodeSeparateXYZ'); b.l(sep, ay.inputs[0])
    ab = b.n('ShaderNodeMath', operation='ABSOLUTE'); sub = b.n('ShaderNodeMath', operation='SUBTRACT'); sub.inputs[1].default_value = 2.6
    b.l(ay.outputs[1], sub.inputs[0]); b.l(sub.outputs[0], ab.inputs[0])
    st = b.n('ShaderNodeMapRange'); st.inputs['From Min'].default_value = 14; st.inputs['From Max'].default_value = 24
    st.inputs['To Min'].default_value = 1; st.inputs['To Max'].default_value = 0; b.l(ab.outputs[0], st.inputs[0])
    dm = b.n('ShaderNodeTexImage'); dm.image = bpy.data.images.load(os.path.join(PH, 'dry_mud_field_001_diff_2k.jpg'), check_existing=True)
    dmm = b.n('ShaderNodeMapping'); dmm.inputs['Scale'].default_value = (0.15, 0.15, 0.15); b.l(sep, dmm.inputs[0]); b.l(dmm.outputs[0], dm.inputs[0])
    m5 = b.n('ShaderNodeMix', data_type='RGBA'); b.l(st.outputs[0], m5.inputs['Factor']); b.l(m4.outputs[2], m5.inputs[6]); b.l(dm.outputs[0], m5.inputs[7])
    b.l(m5.outputs[2], p.inputs['Base Color'])
    bm_ = b.n('ShaderNodeBump', i_Strength=0.25); b.l(wv.outputs['Fac'], bm_.inputs['Height']); b.l(bm_.outputs[0], p.inputs['Normal'])
    b.l(p.outputs[0], b.out.inputs[0]); return b.m


def env_real(x0=-1500, x1=1500, trees=220, second_track=True, masts=True, tree_ymax=900, road=True):
    """track 1 at y=0, track 2 at y=5.3. rail top z=0, ground z=-1.3"""
    GZ = -1.3
    g = plane('ground', 9000, 9000, (0, 0, GZ), field_material())
    # embankment
    me = bpy.data.meshes.new('emb'); bm = bmesh.new()
    prof = [(-10.5, GZ - 0.05), (-4.2, -0.32), (9.5, -0.32), (15.8, GZ - 0.05)]
    vs = [[bm.verts.new((x, y, z)) for (y, z) in prof] for x in (x0, x1)]
    for i in range(3): bm.faces.new((vs[0][i], vs[1][i], vs[1][i + 1], vs[0][i + 1]))
    bm.to_mesh(me); bm.free()
    emb = link(bpy.data.objects.new('emb', me)); assign(emb, tex_pbr('ballast', 'gravel_stones', scale=0.45, tint=(0.95, 0.88, 0.80), bump=0.6))
    conc = mat_pbr('concrete', (0.42, 0.40, 0.37), rough=0.8)
    steel = mat_pbr('rail', (0.55, 0.52, 0.5), rough=0.28, metal=1.0)
    rust = tex_pbr('railrust', 'rusty_metal_02', scale=2.0, tint=(0.55, 0.45, 0.38))
    tracks = [0.0, 5.3] if second_track else [0.0]
    n_sl = int((x1 - x0) / 0.62)
    for ty in tracks:
        sl = box(f'sleeper{ty}', (0.26, 2.75, 0.2), (x0, ty, -0.27), conc)
        ar = sl.modifiers.new('arr', 'ARRAY'); ar.count = n_sl; ar.use_relative_offset = False; ar.use_constant_offset = True
        ar.constant_offset_displace = (0.62, 0, 0)
        for s in (-1, 1):
            rw = box(f'railweb{ty}{s}', (x1 - x0, 0.075, 0.13), ((x0 + x1) / 2, ty + s * 0.838, -0.09), rust)
            rh = box(f'railhead{ty}{s}', (x1 - x0, 0.07, 0.035), ((x0 + x1) / 2, ty + s * 0.838, -0.018), steel)
    if road:
        rd = plane('road', x1 - x0, 5.0, ((x0 + x1) / 2, -14.0, GZ + 0.03), tex_pbr('dirtroad', 'dry_mud_field_001', scale=0.2, tint=(0.95, 0.85, 0.72)))
    # OHE: masts every 60 m on both sides + cantilevers + wires
    if masts:
        galv = mat_pbr('galv', (0.5, 0.5, 0.48), rough=0.45, metal=0.8)
        wire = mat_pbr('wire', (0.15, 0.12, 0.1), rough=0.4, metal=1.0)
        insul = mat_pbr('insul', (0.55, 0.35, 0.2), rough=0.3)
        mast = box('mast_src', (0.28, 0.28, 8.6), (0, 0, GZ + 4.3), galv)
        arm = box('arm_src', (0.1, 4.2, 0.1), (0, 2.0, 6.3), galv)
        arm2 = box('arm2_src', (0.08, 4.0, 0.08), (0, 1.9, 5.85), galv)
        bpy.ops.object.select_all(action='DESELECT'); mast.select_set(True); arm.select_set(True); arm2.select_set(True)
        bpy.context.view_layer.objects.active = mast; bpy.ops.object.join(); mast = bpy.context.active_object
        mast.location = (x0, -3.6, 0)
        ar = mast.modifiers.new('arr', 'ARRAY'); ar.count = int((x1 - x0) / 60); ar.use_relative_offset = False; ar.use_constant_offset = True; ar.constant_offset_displace = (60, 0, 0)
        if second_track:
            m2 = link(bpy.data.objects.new('mast2', mast.data)); m2.location = (x0 + 30, 8.9, 0); m2.rotation_euler = (0, 0, math.pi)
            a2 = m2.modifiers.new('arr', 'ARRAY'); a2.count = ar.count; a2.use_relative_offset = False; a2.use_constant_offset = True; a2.constant_offset_displace = (-60, 0, 0)
        for ty in tracks:
            cyl(f'contact{ty}', 0.011, x1 - x0, ((x0 + x1) / 2, ty, 5.55), (0, math.pi / 2, 0), wire, 8)
            cyl(f'messenger{ty}', 0.013, x1 - x0, ((x0 + x1) / 2, ty, 6.75), (0, math.pi / 2, 0), wire, 8)
    # trees (Sketchfab acacia)
    if trees:
        src = joined('acacia', scale=1.0)
        src.location = (0, 0, -500)
        ys = []
        for i in range(trees):
            for _ in range(20):
                x = random.uniform(x0, x1); y = random.choice([-1, 1]) * (24 + (tree_ymax - 24) * random.random() ** 2.2)
                if abs(y - 2.6) > 22: break
            instance(src, f'tree{i}', (x, y, GZ), (0, 0, random.uniform(0, 6.28)), random.uniform(0.7, 1.35))
    return g


def train_motion(tr, x_start, speed, f0=1, f1=None, accel=0.0):
    """train nose moves toward -X: x(f) = x_start - v t - a t^2/2 (keys every 4 frames)"""
    f1 = f1 or N
    for f in list(range(f0, f1 + 1, 4)) + [f1]:
        t = (f - f0) / FPS
        tr.location = (x_start - speed * t - 0.5 * accel * t * t, 0, 0); tr.keyframe_insert('location', frame=f)
    for fc in tr.animation_data.action.fcurves:
        for kp in fc.keyframe_points: kp.interpolation = 'LINEAR'


def headlights(car, strength=200, parent=None):
    for s in (-1, 1):
        l = bpy.data.lights.new('hl', 'SPOT'); l.energy = strength; l.spot_size = math.radians(40); l.color = (1, 0.95, 0.85)
        ob = link(bpy.data.objects.new('hl', l)); ob.parent = car; ob.location = (0.6, s * 0.95, 1.9); ob.rotation_euler = (0, -math.pi / 2 - 0.05, 0)
        m = mat_emit('hlm', (1, 0.95, 0.85), 40)
        o = cyl('hlb', 0.12, 0.05, (0.35, s * 0.98, 1.85), (0, math.pi / 2, 0), m, 12); o.parent = car


def real_setup(sun_az=200, sun_el=10, mist=0.55, hdri_strength=0.7, sun_strength=4.2):
    world_hdri('farm_sunset', hdri_strength, sun_az)
    sun(sun_az, sun_el, sun_strength)
    compositor(mist=mist, haze=(0.93, 0.80, 0.62), mist_start=30, mist_depth=1400, glare=0.15, glare_thr=2.0)


# ------------------------------------------------------------------ X-RAY studio
XFLOOR_R = 0.32


def xray_setup(floor_col=(0.045, 0.065, 0.10), glare=0.55, cx=0.0, size=2400):
    world_color((0.008, 0.012, 0.02), 1.0)
    b = NB('xfloor'); p = b.n('ShaderNodeBsdfPrincipled')
    p.inputs['Base Color'].default_value = (*floor_col, 1); p.inputs['Roughness'].default_value = XFLOOR_R; p.inputs['Specular IOR Level'].default_value = 0.6
    # radial falloff to dark
    tc = b.n('ShaderNodeTexCoord'); g = b.n('ShaderNodeTexGradient', gradient_type='SPHERICAL')
    mp = b.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1 / 500, 1 / 220, 1); mp.inputs['Location'].default_value = (0, 0, 0)
    b.l(tc.outputs['Object'], mp.inputs[0]); b.l(mp.outputs[0], g.inputs[0])
    mx = b.n('ShaderNodeMix', data_type='RGBA'); mx.inputs[6].default_value = (0.008, 0.012, 0.02, 1); mx.inputs[7].default_value = (*floor_col, 1)
    b.l(g.outputs['Fac'], mx.inputs['Factor']); b.l(mx.outputs[2], p.inputs['Base Color'])
    b.l(p.outputs[0], b.out.inputs[0])
    fl = plane('xfloor', size, size, (cx, 0, 0), b.m)
    sun(-60, 55, 0.5, (0.55, 0.65, 0.95), 8)
    compositor(glare=glare, glare_thr=0.9, glare_size=8)
    return fl


def chevrons(name, x0, count, spacing, y, col, s=6.0, z=0.01, scale=1.0, direction=-1):
    """emissive '>' chevrons on floor pointing toward `direction` along X"""
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    w, th, h = 0.9 * scale, 0.32 * scale, 1.0 * scale
    d = direction
    pts = [(0, 0), (-w * d, h), (-w * d - th * d, h), (-th * d, 0), (-w * d - th * d, -h), (-w * d, -h)]
    vs = [bm.verts.new((px, py, 0)) for px, py in pts]
    bm.faces.new(vs); bm.to_mesh(me); bm.free()
    ob = link(bpy.data.objects.new(name, me)); ob.location = (x0, y, z); assign(ob, mat_emit(name + 'm', col, s))
    ar = ob.modifiers.new('arr', 'ARRAY'); ar.count = count; ar.use_relative_offset = False; ar.use_constant_offset = True
    ar.constant_offset_displace = (spacing, 0, 0)
    return ob


def flow(ob, spacing, f0, f1, direction=-1, cycles=None):
    """slide chevrons along X so they appear to stream in `direction`"""
    x = ob.location.x
    n = (f1 - f0) / 25.0 * 1.6
    ob.location.x = x; ob.keyframe_insert('location', index=0, frame=f0)
    ob.location.x = x + direction * spacing * n * 2; ob.keyframe_insert('location', index=0, frame=f1)
    for fc in ob.animation_data.action.fcurves:
        for kp in fc.keyframe_points: kp.interpolation = 'LINEAR'
    ob.location.x = x


def xray_overhead(cx, length, z=26, energy=9000, col=(0.85, 0.9, 1.0)):
    return area('ovh', (cx, 0, z), (cx, 0, 0), length, energy, col, 'RECTANGLE', sy=3.0)


def motor_lights(cars, ks, energy=900, col=(1.0, 0.55, 0.15), parent=None):
    """pool of light under bogies for powered cars; returns list (k, light)"""
    out = []
    for k in ks:
        for bx in bogie_x(k):
            l = bpy.data.lights.new(f'ml{k}', 'POINT'); l.energy = 0.0; l.color = col; l.shadow_soft_size = 0.6
            ob = link(bpy.data.objects.new(f'ml{k}_{bx:.0f}', l)); ob.location = (bx, 0, 0.55); ob.parent = parent
            out.append((k, l))
    return out


MOTOR_EM = 22.0
POOL_E = 900


def motors(cars, ks, parent, col=(1.0, 0.55, 0.15), size=1.0):
    """glowing traction motor capsules (2 per bogie) under powered cars; emission via obj prop 'pw'/'rg'"""
    b = NB('motor'); e = b.n('ShaderNodeEmission')
    a1 = b.n('ShaderNodeAttribute', attribute_type='OBJECT', attribute_name='pw')
    a2 = b.n('ShaderNodeAttribute', attribute_type='OBJECT', attribute_name='rg')
    mx = b.n('ShaderNodeMix', data_type='RGBA'); mx.inputs[6].default_value = (*col, 1); mx.inputs[7].default_value = (0.2, 1.0, 0.45, 1)
    b.l(a2.outputs['Fac'], mx.inputs['Factor'])
    su = b.n('ShaderNodeMath', operation='ADD'); b.l(a1.outputs['Fac'], su.inputs[0]); b.l(a2.outputs['Fac'], su.inputs[1])
    ms = b.n('ShaderNodeMath', operation='MULTIPLY'); ms.inputs[1].default_value = MOTOR_EM; b.l(su.outputs[0], ms.inputs[0])
    b.l(mx.outputs[2], e.inputs['Color']); b.l(ms.outputs[0], e.inputs['Strength']); b.l(e.outputs[0], b.out.inputs[0])
    out = {}
    for k in ks:
        lst = []
        for bx in bogie_x(k):
            for dx in (-0.75, 0.75):
                o = cyl(f'mot{k}_{bx:.0f}_{dx}', 0.26 * size, 1.1 * size, (bx + dx, 0, 0.55), (math.pi / 2, 0, 0), b.m, 16)
                o.parent = parent; o['pw'] = 0.0; o['rg'] = 0.0; lst.append(o)
        out[k] = lst
    return out


# ------------------------------------------------------------------ props
def pantograph(parent, x, zroof, zwire, m=None):
    """single-arm (Faiveley-style) pantograph built from tubes; returns head object"""
    m = m or mat_pbr('panto', (0.6, 0.6, 0.62), rough=0.35, metal=0.9)
    ins = mat_pbr('pins', (0.55, 0.28, 0.12), rough=0.25)
    h = zwire - zroof
    pts = []
    base = box('pbase', (1.6, 1.4, 0.12), (x, 0, zroof + 0.35), m, parent)
    for s in (-0.55, 0.55):
        cyl('pins', 0.09, 0.3, (x - 0.6, s, zroof + 0.15), (0, 0, 0), ins, 12).parent = parent
        cyl('pins', 0.09, 0.3, (x + 0.6, s, zroof + 0.15), (0, 0, 0), ins, 12).parent = parent
    knee = Vector((x + 1.55, 0, zroof + 0.45 + h * 0.48))
    a = Vector((x - 0.4, 0, zroof + 0.45)); top = Vector((x + 0.1, 0, zwire - 0.08))
    for s in (-0.35, 0.35):
        o = curve_line('plow', [a + Vector((0, s, 0)), knee + Vector((0, s * 0.3, 0))], 0.045, m); o.parent = parent
    o = curve_line('pup', [knee, top], 0.035, m); o.parent = parent
    o = curve_line('pup2', [knee + Vector((0.0, 0.0, -0.1)), top + Vector((0, 0, -0.05))], 0.02, m); o.parent = parent
    head = box('phead', (0.12, 1.9, 0.06), (top.x, 0, zwire - 0.03), mat_pbr('carbon', (0.05, 0.05, 0.05), rough=0.5), parent)
    for s in (-1, 1):
        o = curve_line('horn', [Vector((top.x, s * 0.95, zwire - 0.03)), Vector((top.x, s * 1.12, zwire - 0.18))], 0.025, m); o.parent = parent
    return head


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


# ================================================================== SHOTS
def shot_S01():
    """low tracking shot beside the wheels, 180 km/h, strong motion blur"""
    real_setup(sun_az=150, sun_el=11, mist=0.5)
    env_real(-700, 900, trees=160)
    tr, cars = build_rake()
    v = 50.0
    train_motion(tr, 300, v)
    for c in cars[4:]: c.hide_render = True                 # only first cars visible
    # camera rides slightly faster than train: slides from car 2 toward the nose
    rig = empty('rig')
    for f in (1, N):
        t = (f - 1) / FPS; rig.location = (300 + 62 - (v + 9.0) * t, 0, 0); rig.keyframe_insert('location', frame=f)
    cam, tg = camera((0, -2.9, 0.75), (-9, -1.0, 0.9), 20, rig, fstop=4.0, focus=6.0)
    interp_all('LINEAR')
    TRACK['nose'] = empty('nose_pt', (0, 0, 2.0), tr)


def shot_S02():
    """drone side wide: full 16-car rake crossing the farmland"""
    real_setup(sun_az=160, sun_el=12, mist=0.6)
    env_real(-1300, 1300, trees=260)
    tr, cars = build_rake()
    train_motion(tr, 330, 50.0)
    rig = empty('rig')
    for f in (1, N):
        t = (f - 1) / FPS; rig.location = (330 - 47 * t, 0, 0); rig.keyframe_insert('location', frame=f)
    cam, tg = camera((-70, -48, 46), (120, 0, 0), 38, rig)
    key(cam, 'location', 1, Vector((-70, -48, 46))); key(cam, 'location', N, Vector((-60, -60, 58))); ease(cam)
    interp_all('LINEAR')


def shot_S03():
    """interior: glass of water on the window table, farmland racing outside"""
    real_setup(sun_az=100, sun_el=12, mist=0.45, hdri_strength=0.8)
    env_real(-800, 1600, trees=200)
    rig = empty('rig')
    for f in (1, N):
        t = (f - 1) / FPS; rig.location = (900 - 50 * t, 0, 0); rig.keyframe_insert('location', frame=f)
    # cabin (local coords, window wall at y=-1.45)
    wallm = mat_pbr('wall', (0.80, 0.80, 0.78), rough=0.5)
    trim = mat_pbr('trim', (0.25, 0.26, 0.28), rough=0.4, metal=0.4)
    zc = 1.2
    def P(o): o.parent = rig; return o
    P(box('wall_low', (4.0, 0.12, 0.8), (0, -1.45, zc + 0.4), wallm))
    P(box('wall_top', (4.0, 0.12, 0.95), (0, -1.45, zc + 2.4), wallm))
    P(box('wall_l', (0.8, 0.12, 1.15), (-1.25, -1.45, zc + 1.37), wallm))
    P(box('wall_r', (0.8, 0.12, 1.15), (1.25, -1.45, zc + 1.37), wallm))
    P(box('frame', (1.75, 0.2, 0.05), (0, -1.43, zc + 0.8), trim))
    P(box('floor', (4, 3, 0.1), (0, 0, zc - 0.05), mat_pbr('fl', (0.2, 0.2, 0.22), 0.6)))
    P(box('ceil', (4, 3, 0.1), (0, 0, zc + 2.85), wallm))
    P(box('wall_back', (4, 0.1, 3), (0, 1.5, zc + 1.4), wallm))
    glassw = mat_pbr('winglass', (1, 1, 1), rough=0.0, trans=1.0, ior=1.05)
    P(box('window', (1.7, 0.02, 1.15), (0, -1.47, zc + 1.37), glassw))
    seat = mat_pbr('seat', (0.08, 0.13, 0.32), rough=0.7)
    P(box('seat1', (0.6, 0.55, 1.15), (-1.3, -0.95, zc + 0.6), seat))
    P(box('seat2', (0.6, 0.55, 1.15), (1.3, -0.95, zc + 0.6), seat))
    tab = P(box('table', (1.1, 0.55, 0.04), (0, -1.12, zc + 0.78), mat_pbr('table', (0.33, 0.24, 0.17), rough=0.35, coat=0.4)))
    # glass of water
    tz = zc + 0.80
    gl = P(cyl('glass', 0.038, 0.12, (0.08, -1.1, tz + 0.06), m=mat_pbr('glassm', (1, 1, 1), rough=0.02, trans=1.0, ior=1.5), verts=48))
    sol = gl.modifiers.new('sol', 'SOLIDIFY'); sol.thickness = 0.003
    wa = P(cyl('water', 0.0345, 0.085, (0.08, -1.1, tz + 0.045), m=mat_pbr('waterm', (0.9, 0.97, 1.0), rough=0.0, trans=1.0, ior=1.33), verts=48))
    # sun patch through window
    area('sunfill', (0, -6, zc + 3.5), (0, -1.1, tz), 2.0, 300, (1, 0.8, 0.6)).parent = rig
    area('room', (0, 1.0, zc + 2.7), (0, -1, tz), 2.5, 120, (1, 0.95, 0.9)).parent = rig
    cam, tg = camera((0.25, -0.55, tz + 0.1), (0.07, -1.1, tz + 0.07), 50, rig, fstop=2.0)
    # slow push toward the glass
    key(cam, 'location', 1, Vector((0.27, -0.45, tz + 0.11))); key(cam, 'location', N, Vector((0.19, -0.72, tz + 0.09)))
    ease(cam)
    for c in ['rig']: interp_all('LINEAR', only=[c])
    TRACK['glass'] = gl
    sc_ = bpy.context.scene; sc_.cycles.max_bounces = 12; sc_.cycles.transmission_bounces = 12; sc_.cycles.glossy_bounces = 4


def shot_S04():
    """telephoto head-on through heat haze; no engine in front"""
    real_setup(sun_az=150, sun_el=13, mist=0.22)
    env_real(-300, 2400, trees=200, tree_ymax=600)
    tr, cars = build_rake()
    for c in cars[6:]: c.hide_render = True
    headlights(cars[0], 400)
    train_motion(tr, 330, 42.0)
    cam, tg = camera((-60, 0.3, 2.2), (300, 0, 3.6), 400, fstop=None)
    bpy.context.scene.camera.data.clip_end = 6000
    TRACK['nose'] = empty('nose_pt', (0, 0, 2.6), tr)


def map_material_fix():
    """recolour the physical map to ochre land + deep blue sea (reference look)"""
    for m in bpy.data.materials:
        if not m.use_nodes: continue
        nt = m.node_tree; p = nt.nodes.get('Principled BSDF'); t = next((n for n in nt.nodes if n.type == 'TEX_IMAGE'), None)
        if not p or not t: continue
        t.interpolation = 'Cubic'
        sep = nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(t.outputs[0], sep.inputs[0])
        d = nt.nodes.new('ShaderNodeMath'); d.operation = 'SUBTRACT'; nt.links.new(sep.outputs[2], d.inputs[0]); nt.links.new(sep.outputs[0], d.inputs[1])
        sea = nt.nodes.new('ShaderNodeMapRange'); sea.inputs['From Min'].default_value = 0.05; sea.inputs['From Max'].default_value = 0.2
        nt.links.new(d.outputs[0], sea.inputs[0])
        bw = nt.nodes.new('ShaderNodeRGBToBW'); nt.links.new(t.outputs[0], bw.inputs[0])
        cr = nt.nodes.new('ShaderNodeValToRGB'); r = cr.color_ramp
        r.elements[0].position = 0.15; r.elements[0].color = (0.22, 0.14, 0.07, 1)
        r.elements[1].position = 0.85; r.elements[1].color = (0.92, 0.80, 0.58, 1)
        e = r.elements.new(0.5); e.color = (0.62, 0.45, 0.24, 1)
        nt.links.new(bw.outputs[0], cr.inputs[0])
        mx = nt.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.inputs[7].default_value = (0.012, 0.05, 0.13, 1)
        nt.links.new(sea.outputs[0], mx.inputs['Factor']); nt.links.new(cr.outputs[0], mx.inputs[6])
        nt.links.new(mx.outputs[2], p.inputs['Base Color'])
        p.inputs['Roughness'].default_value = 0.7


MAPPTS = {}


def build_map():
    objs = import_gltf('indiamap')
    map_material_fix()
    mp = empty('MAP')
    for o in objs:
        if o.type == 'MESH' and (o.name.startswith('arrow') or o.name.startswith('polySurface')): o.hide_render = True
        if o.parent is None: o.parent = mp
    return mp, objs


def lonlat(lon, lat):
    """map model coords (calibrated; see MAPCAL) -> world xy"""
    c = MAPCAL
    return (c['x0'] + (lon - c['lon0']) * c['sx'], c['y0'] + (lat - c['lat0']) * c['sy'])


MAPCAL = json.load(open(os.path.join(HERE, 'mapcal.json'))) if os.path.exists(os.path.join(HERE, 'mapcal.json')) else {'x0': 0, 'y0': 0, 'lon0': 78, 'lat0': 22, 'sx': 0.3, 'sy': 0.3, 'z': 1.2}


def map_world(sun_az=210):
    world_color((0.012, 0.05, 0.13), 1.0)
    sun(sun_az, 28, 3.2, (1.0, 0.9, 0.78), 2.0)
    compositor(glare=0.35, glare_thr=1.2, mist=0.0)


def ground_z(x, y, default=None):
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    hit, loc, nrm, idx, ob, mtx = bpy.context.scene.ray_cast(dg, Vector((x, y, 50)), Vector((0, 0, -1)))
    return loc.z if hit else (default if default is not None else MAPCAL['z'])


def map_pin(name, lon, lat, col=(1.0, 0.8, 0.1), s=12, r=0.07):
    x, y = lonlat(lon, lat); z = ground_z(x, y)
    m = mat_emit(name + 'm', col, s)
    d = cyl(name, r, 0.04, (x, y, z + 0.03), m=m, verts=24)
    ring = cyl(name + 'r', r * 2.2, 0.01, (x, y, z + 0.02), m=mat_emit(name + 'rm', col, 4), verts=32)
    rs = ring.modifiers.new('s', 'SOLIDIFY'); rs.thickness = 0.01
    pl = point(name + 'l', (x, y, z + 0.3), 3.0, col, 0.05)
    e = empty(name + '_pt', (x, y, z + 0.05)); TRACK[name] = e
    return d, ring


def shot_S05():
    """India relief map: push in to Kota -> Nagda, route line draws"""
    map_world()
    mp, objs = build_map()
    kx, ky = lonlat(75.83, 25.18); nx, ny = lonlat(75.42, 23.45); z = MAPCAL['z']
    map_pin('kota', 75.83, 25.18); map_pin('nagda', 75.42, 23.45)
    # route roughly via Ramganj Mandi / Bhawani Mandi / Shamgarh
    via = [(75.83, 25.18), (75.95, 24.85), (75.93, 24.47), (75.83, 24.25), (75.62, 23.95), (75.42, 23.45)]
    pts = []
    for a_, b_ in via:
        x_, y_ = lonlat(a_, b_); pts.append((x_, y_, ground_z(x_, y_) + 0.03))
    z = ground_z(*lonlat(75.6, 24.3))
    rt = curve_line('route', pts, 0.022, mat_emit('routem', (0.25, 0.65, 1.0), 14))
    rt.data.bevel_factor_end = 0.0; rt.data.keyframe_insert('bevel_factor_end', frame=L(399))
    rt.data.bevel_factor_end = 1.0; rt.data.keyframe_insert('bevel_factor_end', frame=L(450))
    cx, cy = (kx + nx) / 2, (ky + ny) / 2
    cam, tg = camera((cx - 0.8, cy - 9.0, z + 11.0), (cx, cy + 0.6, z), 35)
    key(cam, 'location', 1, Vector((cx - 0.8, cy - 9.0, z + 11.0))); key(cam, 'location', L(420), Vector((cx - 0.3, cy - 4.0, z + 4.3)))
    key(cam, 'location', N, Vector((cx - 0.15, cy - 3.5, z + 3.7)))
    key(tg, 'location', 1, Vector((cx, cy + 1.2, z))); key(tg, 'location', N, Vector((cx, cy + 0.05, z)))
    ease(cam); ease(tg)


def normal_train(x_start, speed, ncoach=10):
    """WAP-7 loco + ICF coaches (Sketchfab), moving -X; returns root empty"""
    root = empty('NT')
    loco = joined('wap7')
    loco.rotation_euler = (0, 0, math.pi / 2); bpy.ops.object.select_all(action='DESELECT'); loco.select_set(True)
    bpy.context.view_layer.objects.active = loco; bpy.ops.object.transform_apply(rotation=True)
    # loco length 20.3 along X now; front at x=-10.2
    loco.location = (10.2, 0, 0); loco.parent = root
    co = joined('icoach', scale=1.65)
    co.rotation_euler = (0, 0, math.pi / 2); bpy.ops.object.select_all(action='DESELECT'); co.select_set(True)
    bpy.context.view_layer.objects.active = co; bpy.ops.object.transform_apply(rotation=True)
    co.location = (0, 0, 0.07)
    clen = 13.1 * 1.65
    x = 20.6 + clen / 2
    co.location = (x, 0, 0.07); co.parent = root
    for i in range(1, ncoach):
        instance(co, f'coach{i}', (x + i * (clen + 0.5), 0, 0.07), parent=root)
    train_motion(root, x_start, speed)
    return root, loco


def shot_S06():
    """normal train: one heavy loco pulls everything (drone oblique tracking)"""
    real_setup(sun_az=200, sun_el=12, mist=0.55)
    env_real(-1000, 1000, trees=220)
    root, loco = normal_train(250, 30.0, 10)
    rig = empty('rig')
    for f in (1, N):
        t = (f - 1) / FPS; rig.location = (250 - 30 * t, 0, 0); rig.keyframe_insert('location', frame=f)
    cam, tg = camera((-55, -60, 34), (25, 0, 0), 32, rig)
    key(cam, 'location', 1, Vector((-55, -62, 34))); key(cam, 'location', N, Vector((-35, -40, 20)))
    ease(cam); interp_all('LINEAR', only=['rig', 'NT'])
    TRACK['loco'] = empty('loco_pt', (8, 0, 4.6), root)


def shot_S07():
    """wheel slip close-up: loco wheels on rail, sparks"""
    real_setup(sun_az=230, sun_el=9, mist=0.35)
    env_real(-200, 200, trees=40, masts=False)
    root, loco = normal_train(-6.0, 0.25, 2)
    cam, tg = camera((-8.5, -2.4, 0.35), (-3.2, -0.85, 0.45), 30, fstop=2.4)
    key(cam, 'location', 1, Vector((-8.8, -2.5, 0.33))); key(cam, 'location', N, Vector((-8.0, -2.2, 0.4))); ease(cam)
    for wx in (-4.2, -2.3):
        sparks(f'sp{wx}', (wx, -0.84, 0.02), L(690), N, count=900, vel=(3, -1.5, 3.5), rand=2.5, life=7, gravity=1.0)
        fl = point('glowc', (wx, -0.95, 0.12), 0, (1, 0.55, 0.2), 0.05)
        for f in range(1, N + 1, 2):
            fl.data.energy = 0 if f < L(690) else random.uniform(60, 180); fl.data.keyframe_insert('energy', frame=f)


def xray_rake(cam_cx=200):
    xray_setup()
    tr, cars = build_rake('xray', bevel=False)
    ks = [k for k in range(NCARS) if k % 2 == 1]          # every second coach powered (8 of 16)
    mt = motors(cars, ks, tr)
    pools = motor_lights(cars, ks, parent=tr)
    xray_overhead(TL / 2, TL + 60, 22, 70000)
    area('rimL', (TL / 2, -40, 14), (TL / 2, 0, 1), 60, 6000, (0.6, 0.75, 1.0), 'RECTANGLE', sy=4)
    return tr, cars, ks, mt, pools


def set_pw(cars, mt, pools, k, f, v, prop='pw'):
    keyp(cars[k], prop, f, v)
    for o in mt.get(k, []): keyp(o, prop, f, v)
    for kk, l in pools:
        if kk == k:
            l.energy = POOL_E * v; l.keyframe_insert('energy', frame=f)
            if prop == 'rg': l.color = (0.2, 1.0, 0.45); l.keyframe_insert('color', frame=f)


def shot_S08():
    """x-ray: loco ghost in front dissolves into 8 glowing packs that slide under the coaches"""
    tr, cars, ks, mt, pools = xray_rake()
    loco = joined('wap7'); loco.rotation_euler = (0, 0, math.pi / 2)
    bpy.ops.object.select_all(action='DESELECT'); loco.select_set(True); bpy.context.view_layer.objects.active = loco
    bpy.ops.object.transform_apply(rotation=True); loco.location = (-11.0, 0, 0)
    b = NB('lghost'); e = b.n('ShaderNodeEmission'); e.inputs['Color'].default_value = (1.0, 0.55, 0.15, 1)
    tp = b.n('ShaderNodeBsdfTransparent'); mx = b.n('ShaderNodeMixShader'); fr = b.n('ShaderNodeLayerWeight'); fr.inputs[0].default_value = 0.55
    vv = b.n('ShaderNodeValue'); vv.outputs[0].default_value = 1.0
    ms = b.n('ShaderNodeMath', operation='MULTIPLY'); b.l(fr.outputs['Facing'], ms.inputs[0]); b.l(vv.outputs[0], ms.inputs[1])
    e.inputs['Strength'].default_value = 2.2
    b.l(ms.outputs[0], mx.inputs[0]); b.l(tp.outputs[0], mx.inputs[1]); b.l(e.outputs[0], mx.inputs[2]); b.l(mx.outputs[0], b.out.inputs[0])
    assign(loco, b.m)
    vv.outputs[0].default_value = 1.0; vv.outputs[0].keyframe_insert('default_value', frame=L(831))
    vv.outputs[0].default_value = 0.0; vv.outputs[0].keyframe_insert('default_value', frame=L(850))
    # 8 packs: start inside loco, then fly to the powered coaches
    pm = mat_emit('pack', (1.0, 0.6, 0.18), 16)
    packs = []
    for i, k in enumerate(ks):
        p = box(f'pack{k}', (2.2, 1.6, 0.9), (-11 + (i - 3.5) * 1.8, 0, 2.2), pm)
        p.scale = (0.01, 0.01, 0.01); p.keyframe_insert('scale', frame=L(835))
        p.scale = (1, 1, 1); p.keyframe_insert('scale', frame=L(845))
        p.keyframe_insert('location', frame=L(848))
        target = Vector((sum(bogie_x(k)) / 2, 0, 0.7))
        p.location = target; p.keyframe_insert('location', frame=L(866 + i * 3))
        p.scale = (1, 1, 1); p.keyframe_insert('scale', frame=L(866 + i * 3))
        p.scale = (0.01, 0.01, 0.01); p.keyframe_insert('scale', frame=L(872 + i * 3))
        ease(p); packs.append(p)
        set_pw(cars, mt, pools, k, L(860 + i * 3), 0.0); set_pw(cars, mt, pools, k, L(872 + i * 3), 1.0)
    cam, tg = camera((-36, -27, 12), (20, 0, 1), 30)
    key(cam, 'location', 1, Vector((-36, -27, 12))); key(cam, 'location', L(845), Vector((-27, -25, 10)))
    key(cam, 'location', N, Vector((60, -110, 52)))
    key(tg, 'location', 1, Vector((-8, 0, 1))); key(tg, 'location', L(845), Vector((-6, 0, 1))); key(tg, 'location', N, Vector((150, 0, 0)))
    ease(cam); ease(tg)


def shot_S09():
    """x-ray: 8 of 16 coaches light up amber one by one"""
    global MOTOR_EM, POOL_E, XFLOOR_R
    MOTOR_EM, POOL_E, XFLOOR_R = 70.0, 3000, 0.55
    tr, cars, ks, mt, pools = xray_rake()
    for i, k in enumerate(ks):
        set_pw(cars, mt, pools, k, 1, 0.0); set_pw(cars, mt, pools, k, L(931) + i * 4, 0.0); set_pw(cars, mt, pools, k, L(931) + i * 4 + 5, 1.0)
    cam, tg = camera((-24, -26, 18), (45, 0, 0), 32)
    key(cam, 'location', 1, Vector((-24, -26, 18))); key(cam, 'location', N, Vector((-14, -30, 22)))
    key(tg, 'location', 1, Vector((45, 0, 0))); key(tg, 'location', N, Vector((70, 0, 0)))
    ease(cam); ease(tg)


def shot_S10():
    """x-ray close: a motor coach's two bogies, 4 glowing motors -> pull back -> chevrons stream forward"""
    global MOTOR_EM, POOL_E, XFLOOR_R
    MOTOR_EM, POOL_E, XFLOOR_R = 50.0, 2200, 0.5
    tr, cars, ks, mt, pools = xray_rake()
    for k in ks: set_pw(cars, mt, pools, k, 1, 1.0)
    k = 3; b0, b1 = bogie_x(k); cx = (b0 + b1) / 2
    ch = chevrons('chev', -60, 60, 9.0, -4.8, (1.0, 0.6, 0.18), 9.0, scale=2.0)
    ch2 = chevrons('chev2', -60, 60, 9.0, 4.8, (1.0, 0.6, 0.18), 9.0, scale=2.0)
    for c in (ch, ch2):
        c.scale = (1, 0.001, 1); c.keyframe_insert('scale', frame=L(1040)); c.scale = (1, 1, 1); c.keyframe_insert('scale', frame=L(1050))
        flow(c, 9.0, 1, N, -1)
    cam, tg = camera((cx - 6, -9, 1.2), (cx, 0, 0.6), 24)
    key(cam, 'location', 1, Vector((cx - 7, -8.5, 1.0))); key(cam, 'location', L(1010), Vector((cx - 2, -9.5, 1.3)))
    key(cam, 'location', L(1030), Vector((cx - 16, -22, 7))); key(cam, 'location', N, Vector((cx - 34, -42, 15)))
    key(tg, 'location', 1, Vector((cx - 2, 0, 0.6))); key(tg, 'location', L(1010), Vector((cx + 2, 0, 0.6)))
    key(tg, 'location', L(1030), Vector((cx + 14, 0, 0.5))); key(tg, 'location', N, Vector((cx + 40, 0, 0)))
    ease(cam); ease(tg)
    for i, x in enumerate(bogie_x(k)):
        TRACK[f'bog{i}'] = empty(f'bog{i}', (x, 0, 0.6))


def shot_S11():
    """pantograph on the roof touching the 25 kV contact wire, sparks"""
    real_setup(sun_az=200, sun_el=10, mist=0.5)
    env_real(-1200, 900, trees=200)
    tr, cars = build_rake()
    for c in cars[5:]: c.hide_render = True
    zroof = ZOFF + 0.79 * S
    head = pantograph(tr, car_span(2)[0] + 8.0, zroof - 0.05, 5.55)
    train_motion(tr, 500, 46.0)
    cam, tg = camera((car_span(2)[0] + 14.0, -3.4, zroof + 0.8), (car_span(2)[0] + 8.0, 0, 4.7), 26, tr, fstop=5.6)
    key(cam, 'location', 1, Vector((car_span(2)[0] + 14.5, -3.6, zroof + 0.6)))
    key(cam, 'location', N, Vector((car_span(2)[0] + 12.0, -3.0, zroof + 1.0))); ease(cam)
    sparks('psp', (car_span(2)[0] + 8.1, 0, 5.5), L(1150), L(1185), count=400, vel=(6, 0, 1), rand=3, col=(0.7, 0.85, 1.0), life=4, size=0.012, parent=tr, gravity=0.6)
    arc = point('arc', (car_span(2)[0] + 8.1, 0, 5.45), 0, (0.6, 0.8, 1.0), 0.02, tr)
    for f in range(1, N + 1, 2):
        arc.data.energy = (random.uniform(80, 400) if L(1150) <= f <= L(1185) else 0); arc.data.keyframe_insert('energy', frame=f)
    TRACK['wire'] = empty('wire_pt', (car_span(2)[0] + 8.1, 0, 5.55), tr)


def shot_S12():
    """x-ray power flow: pantograph -> transformer -> converter -> inverter -> motors (single motor coach)"""
    global XRAY_OPAC
    XRAY_OPAC = 0.08
    xray_setup()
    tr, cars = build_rake('xray', ncars=4, bevel=False)
    k = 1; s, e = car_span(k); zroof = ZOFF + 0.79 * S
    for c in cars: c['pw'] = 0.0
    mt = motors(cars, [k], tr)
    pm = mat_pbr('pg', (0.3, 0.32, 0.36), rough=0.3, metal=0.8)
    head = pantograph(tr, s + 4.0, zroof - 0.05, 5.55, pm)
    wire = cyl('ohe', 0.02, 400, (100, 0, 5.55), (0, math.pi / 2, 0), mat_emit('ohem', (0.5, 0.7, 1.0), 1.2), 8)
    xray_overhead(60, 160, 28, 9000)
    # equipment boxes underslung
    eqm = {}
    names = [('transformer', s + 8.0, 3.0), ('converter', s + 12.2, 2.2), ('inverter', s + 15.6, 2.2)]
    for nm, x, w in names:
        b = NB('eq_' + nm); p = b.n('ShaderNodeBsdfPrincipled'); p.inputs['Base Color'].default_value = (0.08, 0.08, 0.09, 1)
        p.inputs['Emission Color'].default_value = (1.0, 0.62, 0.2, 1); p.inputs['Roughness'].default_value = 0.4
        o = box(nm, (w, 1.9, 0.75), (x, 0, 0.95), b.m, tr)
        p.inputs['Emission Strength'].default_value = 0.0
        eqm[nm] = (o, p); TRACK[nm] = o
    # power path
    path = [(s + 4.1, 0, 5.5), (s + 4.1, 0, zroof + 0.4), (s + 4.1, 0.0, zroof - 0.3), (s + 6.0, 0.0, 1.9), (s + 8.0, 0, 1.35),
            (s + 12.2, 0, 1.35), (s + 15.6, 0, 1.35), (s + 17.5, 0, 0.9), (bogie_x(k)[1], 0, 0.6)]
    fl = curve_line('flow', path, 0.05, mat_emit('flowm', (1.0, 0.7, 0.25), 18)); fl.parent = tr
    fl2 = curve_line('flowb', [(bogie_x(k)[1], 0, 0.6), (bogie_x(k)[0], 0, 0.6)], 0.05, mat_emit('flowm2', (1.0, 0.7, 0.25), 18)); fl2.parent = tr
    cu = fl.data
    marks = [(1152, 0.0), (1191, 0.36), (1241, 0.55), (1255, 0.72), (1270, 1.0)]
    for g, v in marks: cu.bevel_factor_end = v; cu.keyframe_insert('bevel_factor_end', frame=L(g))
    fl2.data.bevel_factor_end = 0; fl2.data.keyframe_insert('bevel_factor_end', frame=L(1270))
    fl2.data.bevel_factor_end = 1; fl2.data.keyframe_insert('bevel_factor_end', frame=L(1285))
    for (nm, g) in (('transformer', 1191), ('converter', 1241), ('inverter', 1255)):
        o, p = eqm[nm]
        p.inputs['Emission Strength'].default_value = 0.0; p.inputs['Emission Strength'].keyframe_insert('default_value', frame=L(g) - 2)
        p.inputs['Emission Strength'].default_value = 6.0; p.inputs['Emission Strength'].keyframe_insert('default_value', frame=L(g) + 4)
    for o in mt[k]: keyp(o, 'pw', L(1272), 0.0); keyp(o, 'pw', L(1286), 1.0)
    keyp(cars[k], 'pw', L(1272), 0.0); keyp(cars[k], 'pw', L(1286), 1.0)
    cam, tg = camera((s - 2, -9, 6.5), (s + 4.5, 0, 4.0), 24)
    key(cam, 'location', 1, Vector((s - 3, -8, 7.0))); key(tg, 'location', 1, Vector((s + 4.5, 0, 4.2)))
    key(cam, 'location', L(1191), Vector((s + 2, -9, 3.5))); key(tg, 'location', L(1191), Vector((s + 7.5, 0, 1.8)))
    key(cam, 'location', L(1262), Vector((s + 8, -9.5, 2.6))); key(tg, 'location', L(1262), Vector((s + 13, 0, 1.2)))
    key(cam, 'location', N, Vector((s + 13, -9.5, 2.2))); key(tg, 'location', N, Vector((s + 15.5, 0, 0.8)))
    ease(cam); ease(tg)


def shot_S13():
    """studio analogy: fan regulator knob turns, ceiling fan speeds up"""
    world_color((0.02, 0.025, 0.035), 1)
    b = NB('studio'); p = b.n('ShaderNodeBsdfPrincipled'); p.inputs['Base Color'].default_value = (0.06, 0.07, 0.09, 1); p.inputs['Roughness'].default_value = 0.5
    b.l(p.outputs[0], b.out.inputs[0])
    bg = plane('bg', 60, 60, (0, 0, 0), b.m); bg.rotation_euler = (math.pi / 2, 0, 0); bg.location = (0, 6, 0)
    flr = plane('flr', 60, 60, (0, 0, -3), b.m)
    # regulator (procedural) on the left
    regm = mat_pbr('reg', (0.86, 0.84, 0.80), rough=0.35, coat=0.3)
    plate = box('plate', (1.5, 0.18, 1.5), (-1.25, 0, 0), regm)
    bev = plate.modifiers.new('b', 'BEVEL'); bev.width = 0.12; bev.segments = 4
    knob_root = empty('knobr', (-1.25, -0.12, 0))
    knob = cyl('knob', 0.36, 0.22, (0, -0.1, 0), (math.pi / 2, 0, 0), mat_pbr('knobm', (0.1, 0.1, 0.11), rough=0.3), 48); knob.parent = knob_root
    ind = box('ind', (0.05, 0.05, 0.26), (0, -0.22, 0.17), mat_emit('indm', (1, 0.75, 0.2), 6)); ind.parent = knob_root
    for i in range(5):
        a = math.radians(-120 + i * 60)
        d = box(f'dot{i}', (0.05, 0.02, 0.05), (-1.25 + 0.55 * math.sin(a), -0.1, 0.55 * math.cos(a)), mat_emit(f'dm{i}', (1, 0.8, 0.3), 2 + i))
    key(knob_root, 'rotation_euler', 1, Euler((0, math.radians(-120), 0)))
    key(knob_root, 'rotation_euler', L(1334), Euler((0, math.radians(-120), 0)))
    key(knob_root, 'rotation_euler', L(1362), Euler((0, math.radians(120), 0)))
    ease(knob_root)
    # fan (Sketchfab ceiling ventilator) on the right
    fan = import_flat('fan')
    bl = next(o for o in fan if 'Cube.006' in o.name)
    vs = [v.co for v in bl.data.vertices]
    mn = Vector([min(v[i] for v in vs) for i in range(3)]); mx = Vector([max(v[i] for v in vs) for i in range(3)])
    ctr = (mn + mx) / 2; dims = mx - mn; ax = min(range(3), key=lambda i: dims[i])
    T = Matrix.Translation(-ctr)
    R = {0: Matrix.Rotation(-math.pi / 2, 4, 'Y'), 1: Matrix.Rotation(math.pi / 2, 4, 'X'), 2: Matrix.Identity(4)}[ax]
    sc_f = 2.5 / max(dims)
    for o in fan: o.data.transform(Matrix.Scale(sc_f, 4) @ R @ T)
    # make sure the rod points up (+Z)
    rod = next((o for o in fan if o.name.startswith('Cylinder__0')), None)
    if rod and sum(v.co.z for v in rod.data.vertices) < 0:
        for o in fan: o.data.transform(Matrix.Rotation(math.pi, 4, 'X'))
    fm = mat_pbr('fanm', (0.82, 0.80, 0.76), rough=0.3, metal=0.2, coat=0.4)
    fm2 = mat_pbr('fanm2', (0.55, 0.52, 0.48), rough=0.35, metal=0.6)
    for o in fan:
        for i in range(len(o.data.materials)): o.data.materials[i] = fm if 'Cube.006' in o.name else fm2
        o.hide_render = False; o.visible_camera = True
    root = empty('fanroot', (1.3, 0.8, 0.55)); root.rotation_euler = (math.radians(24), 0, math.radians(-8))
    spin = empty('spin', (0, 0, 0)); spin.parent = root
    for o in fan:
        o.parent = spin if ('Cube.006' in o.name or 'Cube.003' in o.name) else root
    # rotation: slow -> fast after regulator turns
    ang = 0.0; spd = 1.5
    for f in range(1, N + 1):
        if f >= L(1340): spd = min(spd + 0.9, 26.0)
        ang += spd
        spin.rotation_euler = (0, 0, math.radians(ang)); spin.keyframe_insert('rotation_euler', frame=f)
    area('key', (-3, -6, 5), (0, 0, 0), 5, 900, (1, 0.95, 0.9))
    area('rim', (4, 3, 4), (1, 0, 0), 3, 500, (0.7, 0.8, 1.0))
    cam, tg = camera((0.1, -6.6, 0.4), (0.1, 0, 0.2), 40)
    key(cam, 'location', 1, Vector((0.1, -6.8, 0.4))); key(cam, 'location', N, Vector((0.1, -6.1, 0.35))); ease(cam)
    compositor(glare=0.3, glare_thr=1.0)


def shot_S14():
    """acceleration: low side tracking shot, train picks up speed"""
    real_setup(sun_az=215, sun_el=10, mist=0.5)
    env_real(-1200, 800, trees=220)
    tr, cars = build_rake()
    for c in cars[6:]: c.hide_render = True
    # accelerating 6 -> 36 m/s
    xs = 120.0; v0 = 6.0; acc = 7.0
    train_motion(tr, xs, v0, accel=acc)
    rig = empty('rig')
    for f in range(1, N + 1, 4):
        t = (f - 1) / FPS; rig.location = (xs - (v0 * t + 0.5 * acc * t * t) * 0.93 + 8, 0, 0); rig.keyframe_insert('location', frame=f)
    cam, tg = camera((-7, -9.5, 2.4), (9, 0, 2.0), 24, rig)
    interp_all('LINEAR', only=['rig', 'TRAIN'])


def shot_S15():
    """x-ray regen: motors turn green, chevrons reverse, energy flows back up to the wire"""
    tr, cars, ks, mt, pools = xray_rake()
    k = 3; s, e = car_span(k); zroof = ZOFF + 0.79 * S
    for kk in ks:
        set_pw(cars, mt, pools, kk, 1, 1.0); set_pw(cars, mt, pools, kk, L(1503), 1.0); set_pw(cars, mt, pools, kk, L(1513), 0.0)
        set_pw(cars, mt, pools, kk, 1, 0.0, 'rg'); set_pw(cars, mt, pools, kk, L(1503), 0.0, 'rg'); set_pw(cars, mt, pools, kk, L(1513), 1.0, 'rg')
    ch = chevrons('chevA', -80, 60, 9.0, -4.8, (1.0, 0.6, 0.18), 9.0, scale=2.0)
    flow(ch, 9.0, 1, N, -1)
    ch.scale = (1, 1, 1); ch.keyframe_insert('scale', frame=L(1503)); ch.scale = (1, 0.001, 1); ch.keyframe_insert('scale', frame=L(1510))
    chg = chevrons('chevG', -80, 60, 9.0, -4.8, (0.2, 1.0, 0.45), 9.0, scale=2.0, direction=1)
    flow(chg, 9.0, 1, N, 1)
    chg.scale = (1, 0.001, 1); chg.keyframe_insert('scale', frame=L(1508)); chg.scale = (1, 1, 1); chg.keyframe_insert('scale', frame=L(1516))
    for c in (ch, chg):
        for fc in c.animation_data.action.fcurves:
            if fc.data_path == 'scale':
                for kp in fc.keyframe_points: kp.interpolation = 'LINEAR'
    wire = cyl('ohe', 0.03, TL + 200, (TL / 2, 0, 5.55), (0, math.pi / 2, 0), mat_emit('ohem', (0.5, 0.7, 1.0), 0.8), 8)
    gm = mat_emit('upm', (0.25, 1.0, 0.5), 20)
    ups = []
    for kk in ks:
        bx = sum(bogie_x(kk)) / 2
        u = curve_line(f'up{kk}', [(bx, 0, 0.6), (bx, 0, zroof + 0.2), (bx + 2, 0, 5.55)], 0.06, gm)
        u.data.bevel_factor_end = 0; u.data.keyframe_insert('bevel_factor_end', frame=L(1574))
        u.data.bevel_factor_end = 1; u.data.keyframe_insert('bevel_factor_end', frame=L(1596))
    gw = curve_line('gwire', [(TL + 100, 0, 5.6), (-150, 0, 5.6)], 0.05, mat_emit('gwm', (0.25, 1.0, 0.5), 14))
    gw.data.bevel_factor_end = 0; gw.data.keyframe_insert('bevel_factor_end', frame=L(1596))
    gw.data.bevel_factor_end = 1; gw.data.keyframe_insert('bevel_factor_end', frame=L(1625))
    cam, tg = camera((s - 10, -28, 6), (s + 10, 0, 1.5), 26)
    key(cam, 'location', 1, Vector((s - 10, -28, 6))); key(tg, 'location', 1, Vector((s + 10, 0, 1.5)))
    key(cam, 'location', L(1560), Vector((s - 30, -48, 10))); key(tg, 'location', L(1560), Vector((s + 20, 0, 2.5)))
    key(cam, 'location', N, Vector((s - 90, -150, 50))); key(tg, 'location', N, Vector((s + 60, 0, 3)))
    ease(cam); ease(tg)


def shot_S16():
    """'aur ye nose?' - slow arc on the nose, golden backlight"""
    real_setup(sun_az=150, sun_el=9, mist=0.45)
    env_real(-500, 500, trees=150)
    tr, cars = build_rake()
    for c in cars[3:]: c.hide_render = True
    headlights(cars[0], 300)
    tr.location = (0, 0, 0)
    cam, tg = camera((-14, -9, 1.4), (2.0, 0, 2.0), 40, fstop=2.8)
    key(cam, 'location', 1, Vector((-15, -10, 1.2))); key(cam, 'location', N, Vector((-12.5, -5.5, 1.7))); ease(cam)
    TRACK['nose'] = empty('nose_pt', (0.3, 0, 2.2), tr)


def shot_S17():
    """data world: Gujarat - Ahmedabad pin + buffalo model standing on the map"""
    map_world(200)
    mp, objs = build_map()
    ax, ay = lonlat(72.58, 23.0); z = ground_z(ax, ay)
    map_pin('ahmedabad', 72.58, 23.0, (1.0, 0.25, 0.2), 12)
    bf = joined('buffalo')
    sc_b = 0.22
    bf.scale = (sc_b,) * 3; bf.location = (ax + 0.55, ay + 0.15, z); bf.rotation_euler = (0, 0, math.radians(-130))
    key(bf, 'scale', L(1785) - 60, Vector((0.001,) * 3)); key(bf, 'scale', L(1790) - 60, Vector((sc_b,) * 3))
    cam, tg = camera((ax - 2.5, ay - 6.5, z + 7.5), (ax, ay, z), 35)
    key(cam, 'location', 1, Vector((ax - 3.0, ay - 8.0, z + 9.0))); key(cam, 'location', N, Vector((ax - 0.4, ay - 2.2, z + 1.8)))
    key(tg, 'location', 1, Vector((ax, ay + 0.6, z))); key(tg, 'location', N, Vector((ax + 0.25, ay + 0.1, z + 0.1)))
    ease(cam); ease(tg)


def shot_S18():
    """buffaloes on the track, train approaching (cut before impact)"""
    real_setup(sun_az=250, sun_el=8, mist=0.55)
    env_real(-400, 1500, trees=120)
    tr, cars = build_rake()
    for c in cars[5:]: c.hide_render = True
    headlights(cars[0], 600)
    bf = joined('buffalo')
    bf.rotation_euler = (0, 0, math.pi / 2 + 0.2)
    b2 = instance(bf, 'bf2', (3.0, -1.6, 0), (0, 0, math.pi / 2 - 0.5), 0.95)
    b3 = instance(bf, 'bf3', (-2.5, 2.2, -0.2), (0, 0, -0.3), 1.05)
    bf.location = (0.5, 0.4, -0.05)
    train_motion(tr, 160, 34.0)
    cam, tg = camera((-14, -4.0, 0.7), (20, 0, 1.4), 70, fstop=4.0, focus=14.0)
    key(cam, 'location', 1, Vector((-14, -4.0, 0.7))); key(cam, 'location', N, Vector((-11, -3.6, 0.8))); ease(cam)


def shot_S19():
    """x-ray nose: sacrificial FRP cover pops off, then snaps back"""
    xray_setup()
    tr, cars = build_rake('xray', ncars=3, bevel=False)
    car = cars[0]
    # split nose cover from front car mesh: faces with x < 3.6 m
    me = car.data.copy(); car.data = me
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(3.4, 0, 0), plane_no=(1, 0, 0))
    nose_f = [f for f in bm.faces if f.calc_center_median().x < 3.4 and f.calc_center_median().z > ZOFF - 0.5]
    me2 = bpy.data.meshes.new('cover'); bm2 = bmesh.new()
    vm = {}
    for f in nose_f:
        vs = []
        for v in f.verts:
            if v.index not in vm: vm[v.index] = bm2.verts.new(v.co)
            vs.append(vm[v.index])
        try: bm2.faces.new(vs)
        except Exception: pass
    bm2.to_mesh(me2); bm2.free()
    bmesh.ops.delete(bm, geom=nose_f, context='FACES'); bm.to_mesh(me); bm.free()
    b = NB('coverm'); p = b.n('ShaderNodeBsdfPrincipled'); p.inputs['Base Color'].default_value = (0.9, 0.92, 0.95, 1)
    p.inputs['Roughness'].default_value = 0.25; p.inputs['Coat Weight'].default_value = 1.0
    fr = b.n('ShaderNodeLayerWeight'); fr.inputs[0].default_value = 0.3
    p.inputs['Emission Color'].default_value = (1.0, 0.55, 0.15, 1)
    ms = b.n('ShaderNodeMath', operation='MULTIPLY'); vv = b.n('ShaderNodeValue'); vv.outputs[0].default_value = 0.0
    b.l(fr.outputs['Fresnel'], ms.inputs[0]); b.l(vv.outputs[0], ms.inputs[1]); b.l(ms.outputs[0], p.inputs['Emission Strength'])
    b.l(p.outputs[0], b.out.inputs[0])
    cover = link(bpy.data.objects.new('cover', me2)); cover.parent = tr; cover.data.materials.clear(); cover.data.materials.append(b.m)
    sol = cover.modifiers.new('s', 'SOLIDIFY'); sol.thickness = 0.04
    # inner crash structure (glowing white frame lines)
    lm = mat_emit('frame', (0.85, 0.92, 1.0), 6)
    for z in (ZOFF + 0.4, ZOFF + 1.2, ZOFF + 2.0):
        o = curve_line('fr', [(3.4, -1.25, z), (1.3, -1.1, z), (0.6, 0, z), (1.3, 1.1, z), (3.4, 1.25, z)], 0.035, lm); o.parent = tr
    for y in (-1.0, 0, 1.0):
        o = curve_line('frv', [(1.0 + abs(y) * 0.4, y, ZOFF + 0.3), (1.2 + abs(y) * 0.5, y, ZOFF + 2.3)], 0.03, lm); o.parent = tr
    cpl = box('coupler', (1.2, 0.3, 0.3), (0.6, 0, ZOFF + 0.75), mat_emit('cplm', (1.0, 0.6, 0.2), 4)); cpl.parent = tr
    # animation: crack/pop off (1838), hold, snap back (1925)
    cover.keyframe_insert('location', frame=L(1836)); cover.keyframe_insert('rotation_euler', frame=L(1836))
    cover.location = (-3.2, 0, 1.6); cover.rotation_euler = (0, math.radians(-22), 0)
    cover.keyframe_insert('location', frame=L(1850)); cover.keyframe_insert('rotation_euler', frame=L(1850))
    cover.location = (-3.6, 0, 1.8); cover.keyframe_insert('location', frame=L(1920)); cover.keyframe_insert('rotation_euler', frame=L(1920))
    cover.location = (0, 0, 0); cover.rotation_euler = (0, 0, 0)
    cover.keyframe_insert('location', frame=L(1940)); cover.keyframe_insert('rotation_euler', frame=L(1940))
    ease(cover)
    for g, v in ((1925, 0.0), (1935, 9.0), (1985, 9.0), (2000, 3.0)):
        vv.outputs[0].default_value = v; vv.outputs[0].keyframe_insert('default_value', frame=L(g))
    area('key', (-12, -10, 9), (1, 0, 2), 6, 3000, (0.85, 0.9, 1.0))
    area('rim', (8, 10, 6), (1, 0, 2), 6, 1500, (0.6, 0.75, 1.0))
    cam, tg = camera((-12, -9, 3.5), (1.5, 0, 2.0), 32)
    key(cam, 'location', 1, Vector((-13, -10, 3.8))); key(cam, 'location', L(1900), Vector((-10, -7.5, 3.2)))
    key(cam, 'location', N, Vector((-12, -4.5, 2.8)))
    key(tg, 'location', 1, Vector((1.5, 0, 2.0))); key(tg, 'location', N, Vector((0.5, 0, 2.1)))
    ease(cam); ease(tg)
    TRACK['cover'] = cover


def shot_S20():
    """finale: golden drone side angle, train sweeps past across the fields, camera rises to aerial"""
    real_setup(sun_az=170, sun_el=7, mist=0.4, sun_strength=4.0)
    env_real(-1600, 1200, trees=280)
    tr, cars = build_rake()
    headlights(cars[0], 300)
    train_motion(tr, 60, 42.0)
    cam, tg = camera((-24, -30, 8), (5, 0, 1), 30)
    key(cam, 'location', 1, Vector((-24, -30, 8))); key(cam, 'location', L(2110), Vector((-48, -38, 13)))
    key(cam, 'location', N, Vector((-110, -70, 38)))
    key(tg, 'location', 1, Vector((5, 0, 1))); key(tg, 'location', L(2110), Vector((-50, 0, 1))); key(tg, 'location', N, Vector((-170, 0, 0)))
    ease(cam); ease(tg)


exec(open(os.path.join(HERE, 'rig46.py')).read())


# ================================================================== main
sc = reset()
globals()['shot_' + SID]()
for _o in list(bpy.data.objects):
    if _o.name[:2] in ('bf', 'ws', 'eq') and _o.parent and _o.parent.name == 'TRAIN':
        _k = int(_o.name[2:].split('_')[0]); _c = bpy.data.objects.get(f'car{_k:02d}')
        if _c and _c.hide_render: _o.hide_render = True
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
    sc.render.filepath = os.path.join(OUT, f'still_{f:04d}.jpg')
    bpy.ops.render.render(write_still=True)
else:
    f0 = int(os.environ.get('FR0', 1)); f1 = int(os.environ.get('FR1', N))
    sc.frame_start = f0; sc.frame_end = min(f1, N)
    sc.render.filepath = os.path.join(OUT, 'f_####')
    sc.render.use_overwrite = False
    bpy.ops.render.render(animation=True)
print('DONE', SID)
