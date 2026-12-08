# ================================================================== v2 RIG (exec'd inside pl46.py, overrides v1)
# Real Sketchfab track (trk_parts: rail profile + fastenings, sleepers -> PSC concrete) laid in ballast,
# Sketchfab passenger bogie (pbogie) with separated wheelsets that ROTATE from distance travelled (driver),
# wheel tread sits exactly on rail head (rail top z = 0).
SX, S = 1.85, 2.1                 # vb_a scale: length / width-height
CAR0 = 19.65 * SX
CARM = 13.0 * SX
TL = 2 * CAR0 + 14 * CARM
BODY_Z = 0.98                     # skirt bottom above rail top
ZOFF = BODY_Z + 0.77 * S
WR = 0.466                        # wheel tread radius (pbogie, metres)
AXH = 1.331                       # half wheelbase
RAIL_Y = 0.796                    # rail centre (trk_parts)
TRK_Z = -0.186                    # shift so rail top = 0
BALLAST_Z = -0.25                 # ballast crib level (sleepers -0.368..-0.192 embedded)
_SRC = {}


def bogie_x(k):
    s, e = car_span(k)
    if k == 0: return [9.0, CAR0 - 4.0]
    if k == NCARS - 1: return [TL - CAR0 + 4.0, TL - 9.0]
    return [s + 4.0, e - 4.0]


def loose_parts(bm):
    bm.verts.ensure_lookup_table(); seen = set(); out = []
    for v in bm.verts:
        if v.index in seen: continue
        st = [v]; comp = []; seen.add(v.index)
        while st:
            a = st.pop(); comp.append(a)
            for e in a.link_edges:
                b = e.other_vert(a)
                if b.index not in seen: seen.add(b.index); st.append(b)
        out.append(comp)
    return out


def track_src():
    if 'trk' in _SRC: return _SRC['trk']
    o = joined('trk_parts')
    me = o.data; me.transform(Matrix.Translation((0, 0, TRK_Z)))
    conc = tex_pbr('psc', 'concrete_floor_worn_001', scale=1.6, tint=(0.72, 0.74, 0.78), bump=0.5)
    me.materials.append(conc); ci = len(me.materials) - 1
    rail = me.materials[0]
    p = rail.node_tree.nodes.get('Principled BSDF')
    if p: p.inputs['Specular IOR Level'].default_value = 0.6
    bm = bmesh.new(); bm.from_mesh(me)
    for part in loose_parts(bm):
        zs = [v.co.z for v in part]; ys = [v.co.y for v in part]
        if max(zs) < -0.18 and max(ys) - min(ys) > 2.0:
            for f in {f for v in part for f in v.link_faces}: f.material_index = ci
    # polished running band on rail head (thin strip on top face)
    bm.to_mesh(me); bm.free()
    head = mat_pbr('railhead', (0.62, 0.60, 0.58), rough=0.18, metal=1.0)
    for s in (-1, 1):
        hb = box(f'headsrc{s}', (4.0, 0.045, 0.004), (0, s * RAIL_Y, 0.0005), head)
        bpy.ops.object.select_all(action='DESELECT'); hb.select_set(True); o.select_set(True)
        bpy.context.view_layer.objects.active = o; bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.location = (0, 0, -2000); o.hide_render = True; o.hide_viewport = True
    _SRC['trk'] = o; return o


def track(x0, x1, ty):
    src = track_src(); n = int((x1 - x0) / 4.0) + 1
    o = link(bpy.data.objects.new(f'trk{ty}', src.data)); o.location = (x0 + 2.0, ty, 0)
    ar = o.modifiers.new('arr', 'ARRAY'); ar.count = n; ar.use_relative_offset = False
    ar.use_constant_offset = True; ar.constant_offset_displace = (4.0, 0, 0)
    return o


def ohe_mast_src():
    """H-beam mast + cantilever tube + stay + insulators + registration arm (Indian 25 kV style)"""
    if 'mast' in _SRC: return _SRC['mast']
    galv = mat_pbr('galv', (0.30, 0.31, 0.31), rough=0.55, metal=0.8)
    ins = mat_pbr('insul', (0.42, 0.20, 0.08), rough=0.18, coat=0.6)
    GZ = -1.3; H = 9.8; parts = []
    parts.append(box('mf1', (0.02, 0.26, H), (0.13, 0, GZ + H / 2), galv))
    parts.append(box('mf2', (0.02, 0.26, H), (-0.13, 0, GZ + H / 2), galv))
    parts.append(box('mw', (0.26, 0.015, H), (0, 0, GZ + H / 2), galv))
    parts.append(box('fnd', (0.7, 0.7, 0.5), (0, 0, GZ + 0.05), mat_pbr('fndc', (0.5, 0.48, 0.45), rough=0.9)))
    # bracket tube (horizontal) and stay tube (diagonal) towards track (+y)
    parts.append(cyl('brk', 0.04, 4.1, (0, 2.05, 6.55), (math.pi / 2, 0, 0), galv, 12))
    st = curve_line('stay', [(0, 0.15, 7.9), (0, 3.4, 6.6)], 0.035, galv); parts.append(st)
    for z in (6.55, 7.9):
        for i in range(4):
            parts.append(cyl('ins', 0.09, 0.035, (0, 0.25 + i * 0.07, z), (math.pi / 2, 0, 0), ins, 16))
    parts.append(curve_line('reg', [(0, 3.2, 6.55), (0, 3.6, 5.62)], 0.022, galv))
    parts.append(curve_line('reg2', [(0, 3.6, 5.62), (0, 3.95, 5.56)], 0.015, galv))
    for p in parts:
        if p.type == 'CURVE':
            bpy.ops.object.select_all(action='DESELECT'); p.select_set(True); bpy.context.view_layer.objects.active = p
            bpy.ops.object.convert(target='MESH')
    parts = [bpy.data.objects[p.name] for p in parts]
    bpy.ops.object.select_all(action='DESELECT')
    for p in parts: p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]; bpy.ops.object.join()
    m = bpy.context.view_layer.objects.active; m.name = 'mast_src'
    m.location = (0, 0, -2000); m.hide_render = True; m.hide_viewport = True
    _SRC['mast'] = m; return m


def env_real(x0=-1500, x1=1500, trees=220, second_track=True, masts=True, tree_ymax=900, road=True):
    """track 1 at y=0, track 2 at y=5.3. rail top z=0, ground z=-1.3. Sketchfab track in ballast."""
    GZ = -1.3
    if os.environ.get('SMALL'):
        x0, x1, trees = max(x0, -150), min(x1, 200), min(trees, 25)
    g = plane('ground', 9000, 9000, (0, 0, GZ), field_material())
    B = BALLAST_Z
    if second_track: ya, yb = -2.1, 7.4
    else: ya, yb = -2.1, 2.1
    def strip(name, prof, mat):
        me = bpy.data.meshes.new(name); bm = bmesh.new()
        vs = [[bm.verts.new((x, y, z)) for (y, z) in prof] for x in (x0, x1)]
        for i in range(len(prof) - 1): bm.faces.new((vs[0][i], vs[1][i], vs[1][i + 1], vs[0][i + 1]))
        bm.to_mesh(me); bm.free(); o = link(bpy.data.objects.new(name, me)); assign(o, mat); return o
    strip('emb', [(ya - 1.6, B - 0.09), (ya, B), (yb, B), (yb + 1.6, B - 0.09)], ballast_mat())
    earth = tex_pbr('embearth', 'dry_mud_field_001', scale=0.35, tint=(1.05, 0.88, 0.68), bump=0.6)
    strip('embL', [(ya - 8.4, GZ - 0.05), (ya - 1.55, B - 0.1)], earth)
    strip('embR', [(yb + 1.55, B - 0.1), (yb + 8.4, GZ - 0.05)], earth)
    tracks = [0.0, 5.3] if second_track else [0.0]
    for ty in tracks: track(x0, x1, ty)
    if road:
        plane('road', x1 - x0, 5.0, ((x0 + x1) / 2, -14.0, GZ + 0.03), tex_pbr('dirtroad', 'dry_mud_field_001', scale=0.2, tint=(0.95, 0.85, 0.72)))
    if masts:
        src = ohe_mast_src(); wire = mat_pbr('wire', (0.32, 0.22, 0.14), rough=0.35, metal=1.0)
        n = int((x1 - x0) / 55)
        for i in range(n):
            x = x0 + i * 55
            o = link(bpy.data.objects.new(f'mast{i}', src.data)); o.location = (x, -3.95, 0)
            if second_track:
                o2 = link(bpy.data.objects.new(f'mastb{i}', src.data)); o2.location = (x + 27, 5.3 + 3.95, 0); o2.rotation_euler = (0, 0, math.pi)
        for ty in tracks:
            cyl(f'contact{ty}', 0.0075, x1 - x0, ((x0 + x1) / 2, ty, 5.55), (0, math.pi / 2, 0), wire, 8)
            cyl(f'messenger{ty}', 0.0095, x1 - x0, ((x0 + x1) / 2, ty, 6.55), (0, math.pi / 2, 0), wire, 8)
            d = cyl(f'dropper{ty}', 0.004, 1.0, (x0, ty, 6.05), (0, 0, 0), wire, 6)
            ar = d.modifiers.new('arr', 'ARRAY'); ar.count = int((x1 - x0) / 6.8); ar.use_relative_offset = False
            ar.use_constant_offset = True; ar.constant_offset_displace = (6.8, 0, 0)
    if trees:
        src = joined('acacia', scale=1.0); src.location = (0, 0, -500)
        for i in range(trees):
            for _ in range(20):
                x = random.uniform(x0, x1); y = random.choice([-1, 1]) * (24 + (tree_ymax - 24) * random.random() ** 2.2)
                if abs(y - 2.6) > 22: break
            instance(src, f'tree{i}', (x, y, GZ), (0, 0, random.uniform(0, 6.28)), random.uniform(0.7, 1.35))
    return g


def wheel_mat():
    """machined steel with rust/grime patches in OBJECT space -> rotation is visible"""
    b = NB('wheelsteel'); p = b.n('ShaderNodeBsdfPrincipled')
    tc = b.n('ShaderNodeTexCoord'); nz = b.n('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 6.0; nz.inputs['Detail'].default_value = 6.0
    b.l(tc.outputs['Object'], nz.inputs['Vector'])
    cr = b.n('ShaderNodeValToRGB'); cr.color_ramp.elements[0].position = 0.45; cr.color_ramp.elements[1].position = 0.62
    cr.color_ramp.elements[0].color = (0.55, 0.53, 0.50, 1); cr.color_ramp.elements[1].color = (0.16, 0.09, 0.05, 1)
    b.l(nz.outputs['Fac'], cr.inputs[0]); b.l(cr.outputs[0], p.inputs['Base Color'])
    rr = b.n('ShaderNodeMapRange'); rr.inputs['To Min'].default_value = 0.25; rr.inputs['To Max'].default_value = 0.75
    b.l(nz.outputs['Fac'], rr.inputs[0]); b.l(rr.outputs[0], p.inputs['Roughness'])
    mm = b.n('ShaderNodeMapRange'); mm.inputs['To Min'].default_value = 1.0; mm.inputs['To Max'].default_value = 0.3
    b.l(nz.outputs['Fac'], mm.inputs[0]); b.l(mm.outputs[0], p.inputs['Metallic'])
    b.l(p.outputs[0], b.out.inputs[0]); return b.m


def bogie_src():
    """pbogie -> (frame object, wheelset object). frame: origin bogie centre at rail top. wheelset: origin = axle centre."""
    if 'bog' in _SRC: return _SRC['bog']
    ms = import_flat('pbogie')
    bpy.ops.object.select_all(action='DESELECT')
    for o in ms: o.select_set(True)
    bpy.context.view_layer.objects.active = ms[0]; bpy.ops.object.join()
    fr = bpy.context.view_layer.objects.active; fr.name = 'bogie_frame'
    me = fr.data
    me.transform(Matrix.Rotation(math.pi / 2, 4, 'Z'))
    me.transform(Matrix.Translation((0, 0, WR + 1.458)))       # tread bottom -> z 0
    bm = bmesh.new(); bm.from_mesh(me)
    rot_parts = []
    for part in loose_parts(bm):
        xs = [v.co.x for v in part]; ys = [v.co.y for v in part]; zs = [v.co.z for v in part]
        cx = (min(xs) + max(xs)) / 2; cz = (min(zs) + max(zs)) / 2
        ex = max(xs) - min(xs); ez = max(zs) - min(zs)
        if abs(abs(cx) - AXH) < 0.015 and abs(cz - WR) < 0.015 and abs(ex - ez) < 0.03 and max(abs(y) for y in ys) <= 0.86:
            rot_parts.append((cx, part))
    # wheelset mesh from the +x axle
    wbm = bmesh.new(); vmap = {}
    for cx, part in rot_parts:
        if cx < 0: continue
        for v in part: vmap[v] = wbm.verts.new(v.co - Vector((AXH, 0, WR)))
        for f in {f for v in part for f in v.link_faces}:
            try:
                nf = wbm.faces.new([vmap[v] for v in f.verts]); nf.material_index = f.material_index; nf.smooth = f.smooth
            except Exception: pass
    wme = bpy.data.meshes.new('wheelset'); wbm.to_mesh(wme); wbm.free()
    for m in me.materials: wme.materials.append(m)
    kill = [v for cx, part in rot_parts for v in part]
    bmesh.ops.delete(bm, geom=kill, context='VERTS')
    bm.to_mesh(me); bm.free()
    ws = link(bpy.data.objects.new('wheelset_src', wme))
    # materials: dark painted frame, bright machined wheels
    for m in me.materials:
        p = m.node_tree.nodes.get('Principled BSDF') if m.use_nodes else None
        if not p: continue
        c = p.inputs['Base Color'].default_value
        lum = 0.3 * c[0] + 0.6 * c[1] + 0.1 * c[2]
        p.inputs['Base Color'].default_value = (c[0] * 0.55 + 0.01, c[1] * 0.55 + 0.01, c[2] * 0.55 + 0.012, 1)
        p.inputs['Roughness'].default_value = 0.45
    wsteel = wheel_mat()
    for i in range(len(wme.materials)):
        if wme.materials[i].name.startswith(('krawedz', 'szary')) and not wme.materials[i].name.startswith('szary_matowy'):
            wme.materials[i] = wsteel
    for o in (fr, ws):
        o.location = (0, 0, -2000); o.hide_render = True; o.hide_viewport = True
    print('BOGIE rot parts', len(rot_parts), 'wheelset verts', len(wme.vertices))
    _SRC['bog'] = (fr, ws); return fr, ws


def wheel_driver(ob, tr):
    fc = ob.driver_add('rotation_euler', 1); d = fc.driver; d.type = 'SCRIPTED'
    v = d.variables.new(); v.name = 'x'; v.type = 'TRANSFORMS'
    v.targets[0].id = tr; v.targets[0].transform_type = 'LOC_X'; v.targets[0].transform_space = 'WORLD_SPACE'
    d.expression = f'x/{WR}'


def prop_driver(ob, prop, src):
    ob[prop] = 0.0
    fc = ob.driver_add(f'["{prop}"]'); d = fc.driver; d.type = 'AVERAGE'
    v = d.variables.new(); v.type = 'SINGLE_PROP'; v.targets[0].id = src; v.targets[0].data_path = f'["{prop}"]'


def add_bogies(tr, cars, mode='real', xmat=None):
    fr, ws = bogie_src()
    if mode == 'xray' and xmat is not None:
        frm = fr.data.copy(); wsm = ws.data.copy()
        for me_ in (frm, wsm):
            for i in range(len(me_.materials)): me_.materials[i] = xmat
    else:
        frm, wsm = fr.data, ws.data
    und = mat_pbr('underslung', (0.035, 0.037, 0.04), rough=0.55, metal=0.3)
    out = []
    for k, c in enumerate(cars):
        bxs = bogie_x(k)
        for bx in bxs:
            f = link(bpy.data.objects.new(f'bf{k}_{bx:.0f}', frm)); f.parent = tr; f.location = (bx, 0, 0)
            grp = [f]
            for dx in (-AXH, AXH):
                w = link(bpy.data.objects.new(f'ws{k}_{bx:.0f}_{dx:+.0f}', wsm)); w.parent = tr; w.location = (bx + dx, 0, WR)
                wheel_driver(w, tr); grp.append(w)
            if mode == 'xray':
                for o in grp: prop_driver(o, 'pw', c); prop_driver(o, 'rg', c)
            out += grp
        # underslung equipment between bogies
        a, b = bxs[0] + AXH + 1.1, bxs[1] - AXH - 1.1
        if b > a and mode == 'real':
            L_ = b - a; n = max(1, int(L_ / 4.5))
            for i in range(n):
                seg = L_ / n
                bx_ = box(f'eq{k}_{i}', (seg - 0.35, 2.45, 0.5 + 0.08 * (i % 2)), (a + seg * (i + 0.5), 0, BODY_Z - 0.2), und); bx_.parent = tr
    return out


def build_rake(mode='real', ncars=NCARS, bevel=True, nose_split=False):
    """TRAIN empty (origin = nose tip at rail level, train points -X, moves -X). Sketchfab bogies with rotating wheels."""
    global NCARS
    objs = import_gltf('vb_a')
    ms = [o for o in objs if o.type == 'MESH']
    for o in ms:
        mw = o.matrix_world.copy(); o.parent = None; o.matrix_world = mw
    for o in objs:
        if o.type != 'MESH': bpy.data.objects.remove(o)
    ms = [o for o in ms if not (o.data.materials and o.data.materials[0] and o.data.materials[0].name == 'Material_14')]
    for o in list(bpy.data.objects):
        if o.type == 'MESH' and o.data.materials and o.data.materials[0] and o.data.materials[0].name == 'Material_14' and o not in ms:
            bpy.data.objects.remove(o)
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
        bmesh.ops.scale(bm, vec=(SX, S, S), verts=bm.verts)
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
    xm = mats.get('Material_14') if mode == 'xray' else None
    add_bogies(tr, cars, mode, xm)
    return tr, cars


def auto_wheels(ob, root, min_d=0.5, max_cz=1.6, tol=0.02, ymax=None):
    """split rotationally-symmetric loose parts (wheels/axles/discs, axis = Y) out of a mesh lying along X;
    each axle becomes its own object (origin = axle centre) rotating from root's travel. returns list"""
    me = ob.data; bm = bmesh.new(); bm.from_mesh(me)
    mw = ob.matrix_world.copy()
    groups = {}
    for part in loose_parts(bm):
        xs = [v.co.x for v in part]; ys = [v.co.y for v in part]; zs = [v.co.z for v in part]
        cx = (min(xs) + max(xs)) / 2; cz = (min(zs) + max(zs)) / 2; ex = max(xs) - min(xs); ez = max(zs) - min(zs)
        if cz > max_cz or ex < 0.04 or abs(ex - ez) > max(tol, 0.03 * ex): continue
        if ymax and max(abs(y) for y in ys) > ymax: continue
        key_ = (round(cx / 0.04), round(cz / 0.04))
        groups.setdefault(key_, []).append((part, ex, cx, cz))
    # merge neighbouring keys
    axles = []
    for k_, lst in groups.items():
        for a in axles:
            if abs(a['k'][0] - k_[0]) <= 1 and abs(a['k'][1] - k_[1]) <= 1: a['p'] += lst; break
        else: axles.append({'k': k_, 'p': list(lst)})
    axles = [a for a in axles if max(e for _, e, _, _ in a['p']) >= min_d]
    out = []; kill = []
    for i, a in enumerate(axles):
        big = max(a['p'], key=lambda t: t[1]); cx, cz = big[2], big[3]; r = big[1] / 2
        wbm = bmesh.new(); vmap = {}
        for part, _, _, _ in a['p']:
            for v in part: vmap[v] = wbm.verts.new(v.co - Vector((cx, 0, cz)))
            for f in {f for v in part for f in v.link_faces}:
                try:
                    nf = wbm.faces.new([vmap[v] for v in f.verts]); nf.material_index = f.material_index; nf.smooth = f.smooth
                except Exception: pass
            kill += part
        wme = bpy.data.meshes.new(f'{ob.name}_ax{i}'); wbm.to_mesh(wme); wbm.free()
        for m in me.materials: wme.materials.append(m)
        w = link(bpy.data.objects.new(f'{ob.name}_ax{i}', wme)); w.parent = ob
        w.location = (cx, 0, cz)
        fc = w.driver_add('rotation_euler', 1); d = fc.driver; d.type = 'SCRIPTED'
        v = d.variables.new(); v.name = 'x'; v.type = 'TRANSFORMS'
        v.targets[0].id = root; v.targets[0].transform_type = 'LOC_X'; v.targets[0].transform_space = 'WORLD_SPACE'
        d.expression = f'x/{r:.4f}'
        out.append((w, cx, cz, r))
    bmesh.ops.delete(bm, geom=list(set(kill)), context='VERTS'); bm.to_mesh(me); bm.free()
    print('AUTOWHEELS', ob.name, [(round(c, 2), round(z, 3), round(r, 3)) for _, c, z, r in out])
    return out


def wheel_floor(ws):
    """lowest wheel tread (z of centre - radius) of a list from auto_wheels"""
    return min(cz - r for _, _, cz, r in ws) if ws else 0.0


def normal_train(x_start, speed, ncoach=10):
    """WAP-7 loco + ICF coaches (Sketchfab), moving -X, rotating wheels on the rail head; returns root, loco"""
    root = empty('NT')
    loco = joined('wap7')
    loco.data.transform(Matrix.Rotation(math.pi / 2, 4, 'Z'))
    ws = auto_wheels(loco, root, min_d=0.7)
    dz = -wheel_floor(ws) if ws else 0.0
    loco.data.transform(Matrix.Translation((0, 0, dz)))
    for w, *_ in ws: w.location.z += dz
    bb = [v.co.x for v in loco.data.vertices]; front = min(bb)
    loco.location = (-front, 0, 0); loco.parent = root
    llen = max(bb) - front
    co = joined('icoach', scale=1.65)
    co.data.transform(Matrix.Rotation(math.pi / 2, 4, 'Z'))
    xs = [v.co.x for v in co.data.vertices]; clen = max(xs) - min(xs)
    co.data.transform(Matrix.Translation((-(max(xs) + min(xs)) / 2, 0, 0)))
    cws = auto_wheels(co, root, min_d=0.6)
    cdz = -wheel_floor(cws) if cws else 0.07
    co.data.transform(Matrix.Translation((0, 0, cdz)))
    for w, *_ in cws: w.location.z += cdz
    x = llen + 0.6 + clen / 2
    co.location = (x, 0, 0); co.parent = root
    for i in range(1, ncoach):
        c2 = instance(co, f'coach{i}', (x + i * (clen + 0.5), 0, 0), parent=root)
        for w, cx, cz, r in cws:
            w2 = link(bpy.data.objects.new(w.name + f'_{i}', w.data)); w2.parent = c2; w2.location = w.location.copy()
            fc = w2.driver_add('rotation_euler', 1); d = fc.driver; d.type = 'SCRIPTED'
            v = d.variables.new(); v.name = 'x'; v.type = 'TRANSFORMS'
            v.targets[0].id = root; v.targets[0].transform_type = 'LOC_X'; v.targets[0].transform_space = 'WORLD_SPACE'
            d.expression = f'x/{r:.4f}'
    train_motion(root, x_start, speed)
    print('NT loco len', round(llen, 2), 'coach len', round(clen, 2), 'loco dz', round(dz, 3), 'coach dz', round(cdz, 3))
    return root, loco


def real_setup(sun_az=200, sun_el=10, mist=0.55, hdri_strength=0.7, sun_strength=4.2):
    """golden hour like the reference: warm low sun, saturated sky, light warm haze"""
    world_hdri('farm_sunset', hdri_strength * 1.15, sun_az, sat=1.15)
    sun(sun_az, sun_el, sun_strength * 1.55, (1.0, 0.64, 0.36), 1.2)
    compositor(mist=mist * 0.5, haze=(0.97, 0.85, 0.70), mist_start=60, mist_depth=1500, glare=0.25, glare_thr=1.6)
    bpy.context.scene.view_settings.look = 'AgX - High Contrast'
    warm_grade()


def warm_grade(gain=(1.10, 0.99, 0.86), gamma=(1.02, 1.0, 0.95), lift=(1.01, 1.0, 0.98)):
    nt = bpy.context.scene.node_tree; cp = [n for n in nt.nodes if n.type == 'COMPOSITE'][0]
    src = cp.inputs[0].links[0].from_socket
    cb = nt.nodes.new('CompositorNodeColorBalance'); cb.correction_method = 'LIFT_GAMMA_GAIN'
    cb.gain = gain; cb.gamma = gamma; cb.lift = lift
    nt.links.new(src, cb.inputs[1]); nt.links.new(cb.outputs[0], cp.inputs[0])


def ballast_mat():
    b = NB('ballast2'); p = b.n('ShaderNodeBsdfPrincipled')
    tc = b.n('ShaderNodeTexCoord'); mp = b.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (0.26, 0.26, 0.26)
    b.l(tc.outputs['Object'], mp.inputs[0])
    def T(suf, nc=False):
        t = b.n('ShaderNodeTexImage'); t.image = bpy.data.images.load(os.path.join(PH, f'gravel_floor_02_{suf}_2k.jpg'), check_existing=True)
        if nc: t.image.colorspace_settings.name = 'Non-Color'
        t.projection = 'BOX'; t.projection_blend = 0.3; b.l(mp.outputs[0], t.inputs[0]); return t
    d = T('diff'); r = T('rough', True); nn = T('nor_gl', True)
    bc = b.n('ShaderNodeBrightContrast'); bc.inputs['Bright'].default_value = -0.02; bc.inputs['Contrast'].default_value = 0.55
    b.l(d.outputs[0], bc.inputs['Color'])
    hs = b.n('ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value = 0.35; b.l(bc.outputs[0], hs.inputs['Color'])
    nz = b.n('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 0.35; b.l(tc.outputs['Object'], nz.inputs['Vector'])
    mx = b.n('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); b.l(nz.outputs['Fac'], mx.inputs['Factor'])
    b.l(hs.outputs[0], mx.inputs[6]); mx.inputs[7].default_value = (0.80, 0.70, 0.58, 1)
    tint = b.n('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); tint.inputs['Factor'].default_value = 1.0
    b.l(mx.outputs[2], tint.inputs[6]); tint.inputs[7].default_value = (0.70, 0.67, 0.63, 1)
    b.l(tint.outputs[2], p.inputs['Base Color']); b.l(r.outputs[0], p.inputs['Roughness'])
    nm = b.n('ShaderNodeNormalMap', i_Strength=2.2); b.l(nn.outputs[0], nm.inputs['Color']); b.l(nm.outputs[0], p.inputs['Normal'])
    b.l(p.outputs[0], b.out.inputs[0]); return b.m


def shot_S07():
    """wheel slip close-up: loco wheels spin faster than the loco moves, sparks at the wheel-rail contact"""
    real_setup(sun_az=230, sun_el=9, mist=0.35)
    env_real(-200, 200, trees=40, masts=False)
    root, loco = normal_train(-6.0, 0.25, 2)
    axles = sorted([o for o in loco.children if '_ax' in o.name], key=lambda o: o.location.x)
    slip_f = L(690)
    for o in axles:
        d = o.animation_data.drivers[0].driver
        r = float(d.expression.split('/')[1])
        # wheel spin: rolling + extra slip spin that ramps in after slip_f
        d.expression = f'x/{r:.4f} - max(0, frame-{slip_f})*0.55'
    ax0 = -6.0 + loco.location.x + axles[0].location.x
    cam, tg = camera((ax0 - 3.0, -4.6, 0.30), (ax0 + 1.0, -RAIL_Y, 0.42), 45, fstop=3.5)
    key(cam, 'location', 1, Vector((ax0 - 3.3, -4.8, 0.28))); key(cam, 'location', N, Vector((ax0 - 2.6, -4.4, 0.34))); ease(cam)
    for o in axles[:2]:
        wx = -6.0 + loco.location.x + o.location.x - 0.25 * (slip_f / FPS)
        sparks(f'sp{o.name}', (wx, -RAIL_Y - 0.03, 0.01), slip_f, N, count=900, vel=(3, -1.5, 3.5), rand=2.5, life=7, gravity=1.0)
        fl = point('glowc', (wx, -RAIL_Y - 0.12, 0.1), 0, (1, 0.55, 0.2), 0.05)
        for f in range(1, N + 1, 2):
            fl.data.energy = 0 if f < slip_f else random.uniform(60, 180); fl.data.keyframe_insert('energy', frame=f)
    print('S07 axles', [round(-6.0 + loco.location.x + o.location.x, 2) for o in axles])


def panto_src():
    """single-arm pantograph cut out of the Sketchfab DMRC metro model"""
    if 'panto' in _SRC: return _SRC['panto']
    objs = import_gltf('dmrc')
    keep = []
    for o in objs:
        if o.type != 'MESH': continue
        bb = [o.matrix_world @ Vector(v) for v in o.bound_box]
        x0 = min(v.x for v in bb); x1 = max(v.x for v in bb); z0 = min(v.z for v in bb)
        m = o.data.materials[0].name if o.data.materials else ''
        if x0 > -7.6 and x1 < -4.2 and z0 > 3.88 and 'OHE' not in m and 'Cab' not in m and 'Livery' not in m:
            keep.append(o)
    names = [o.name for o in keep]
    for o in keep:
        mw = o.matrix_world.copy(); o.data = o.data.copy(); o.data.transform(mw)
    for o in objs:
        if o.name not in names: bpy.data.objects.remove(o)
    keep = [bpy.data.objects[n] for n in names]
    for o in keep: o.parent = None; o.matrix_world = Matrix.Identity(4)
    bpy.ops.object.select_all(action='DESELECT')
    for o in keep: o.select_set(True)
    bpy.context.view_layer.objects.active = keep[0]; bpy.ops.object.join()
    p = bpy.context.view_layer.objects.active; p.name = 'panto_src'
    vs = [v.co for v in p.data.vertices]
    mn = Vector([min(v[i] for v in vs) for i in range(3)]); mx = Vector([max(v[i] for v in vs) for i in range(3)])
    p.data.transform(Matrix.Translation((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z)))
    p['h'] = mx.z - mn.z
    p.location = (0, 0, -2000); p.hide_render = True; p.hide_viewport = True
    print('PANTO parts', len(names), 'size', [round(x, 2) for x in (mx - mn)])
    _SRC['panto'] = p; return p


def pantograph(parent, x, zroof, zwire, m=None):
    src = panto_src()
    o = link(bpy.data.objects.new('panto', src.data.copy() if m else src.data))
    if m:
        for i in range(len(o.data.materials)): o.data.materials[i] = m
    o.parent = parent; o.location = (x, 0, zroof)
    sz = (zwire - zroof) / src['h']
    o.scale = (1.15, 1.15, sz)
    return o


_v1_S13 = shot_S13


def shot_S13():
    """studio analogy: Sketchfab wall regulator (knob turns) + Sketchfab ceiling fan speeds up"""
    _v1_S13()
    for n in ('plate', 'knob'):
        o = bpy.data.objects.get(n)
        if o: bpy.data.objects.remove(o)
    kr = bpy.data.objects['knobr']
    ms = import_flat('dimmer')
    bpy.ops.object.select_all(action='DESELECT')
    for o in ms: o.select_set(True)
    bpy.context.view_layer.objects.active = ms[0]
    if len(ms) > 1: bpy.ops.object.join()
    d = bpy.context.view_layer.objects.active
    sc_ = 1.6 / 8.5
    d.data.transform(Matrix.Scale(sc_, 4))
    bm = bmesh.new(); bm.from_mesh(d.data)
    vs_all = [v.co.y for v in bm.verts]; yfront = min(vs_all)
    knob_v = []
    for part in loose_parts(bm):
        xs = [v.co.x for v in part]; zs = [v.co.z for v in part]; ys = [v.co.y for v in part]
        if abs((min(xs) + max(xs)) / 2) < 0.1 and abs((min(zs) + max(zs)) / 2) < 0.1 and max(xs) - min(xs) < 1.0 and min(ys) < yfront * 0.5:
            knob_v += part
    kbm = bmesh.new(); vmap = {}
    for v in knob_v: vmap[v] = kbm.verts.new(v.co)
    for f in {f for v in knob_v for f in v.link_faces}:
        try: kbm.faces.new([vmap[v] for v in f.verts])
        except Exception: pass
    kme = bpy.data.meshes.new('regknob'); kbm.to_mesh(kme); kbm.free()
    bmesh.ops.delete(bm, geom=knob_v, context='VERTS'); bm.to_mesh(d.data); bm.free()
    plastic = mat_pbr('regplastic', (0.88, 0.86, 0.82), rough=0.32, coat=0.4)
    kplast = mat_pbr('regknobm', (0.80, 0.78, 0.74), rough=0.28, coat=0.5)
    d.data.materials.clear(); d.data.materials.append(plastic)
    kme.materials.append(kplast)
    d.location = (-1.25, 0.09, 0); d.rotation_euler = (0, 0, 0)
    k = link(bpy.data.objects.new('regknob', kme)); k.parent = kr; k.location = (0, 0.21, 0)
    ind = bpy.data.objects.get('ind')
    if ind: ind.location = (0, yfront + 0.20, 0.12); ind.scale = (0.6, 0.6, 0.6)
    print('DIMMER knob verts', len(kme.vertices), 'yfront', round(yfront, 3))


_v1_S03 = shot_S03


def shot_S03():
    """interior: Sketchfab drinking glass of water on the window table, farmland racing outside"""
    _v1_S03()
    old = bpy.data.objects['glass']; rig = old.parent; loc = old.location.copy()
    bpy.data.objects.remove(old)
    ms = import_flat('tglass')
    bpy.ops.object.select_all(action='DESELECT')
    for o in ms: o.select_set(True)
    bpy.context.view_layer.objects.active = ms[0]
    if len(ms) > 1: bpy.ops.object.join()
    g = bpy.context.view_layer.objects.active; g.name = 'glass'
    vs = [v.co for v in g.data.vertices]; zmin = min(v.z for v in vs); h = max(v.z for v in vs) - zmin
    g.data.transform(Matrix.Translation((0, 0, -zmin)))
    g.data.transform(Matrix.Scale(0.13 / h, 4))
    gm = mat_pbr('glassm2', (1, 1, 1), rough=0.01, trans=1.0, ior=1.5)
    g.data.materials.clear(); g.data.materials.append(gm)
    g.parent = rig; g.location = (loc.x, loc.y, loc.z - 0.06)
    for p_ in g.data.polygons: p_.use_smooth = True
    w = bpy.data.objects['water']
    w.scale = (0.85, 0.85, 1.0)
    TRACK['glass'] = g
    tz = 1.2 + 0.80
    # wider + further so the window frame / cabin wall reads (we are INSIDE the train), one slow push
    recam([(1, (0.46, -0.28, tz + 0.15), (0.05, -1.12, tz + 0.08)), (N, (0.33, -0.52, tz + 0.12), (0.06, -1.12, tz + 0.07))], lens=35)


def grass_patch(name, cx, cy, sx, sy, count=40000, h=0.55, col=(0.78, 0.58, 0.28), gz=-1.29):
    """hair-particle dry grass / crop for foreground (rendered as Cycles curves)"""
    gm = NB(name + 'm'); p = gm.n('ShaderNodeBsdfPrincipled')
    hi = gm.n('ShaderNodeHairInfo'); cr = gm.n('ShaderNodeValToRGB')
    cr.color_ramp.elements[0].color = (col[0] * 0.35, col[1] * 0.32, col[2] * 0.2, 1); cr.color_ramp.elements[1].color = (*col, 1)
    gm.l(hi.outputs['Intercept'], cr.inputs[0]); gm.l(cr.outputs[0], p.inputs['Base Color'])
    p.inputs['Roughness'].default_value = 0.55; p.inputs['Subsurface Weight'].default_value = 0.0
    gm.l(p.outputs[0], gm.out.inputs[0])
    pl = plane(name, sx, sy, (cx, cy, gz), field_material())
    pl.data.materials.append(gm.m)
    ps = pl.modifiers.new('ps', 'PARTICLE_SYSTEM'); st = ps.particle_system.settings
    st.type = 'HAIR'; st.count = count; st.hair_length = h; st.use_advanced_hair = True
    st.material_slot = gm.m.name
    st.normal_factor = 1.0; st.factor_random = 0.12; st.brownian_factor = 0.0
    st.hair_length = h
    st.child_type = 'INTERPOLATED'; st.rendered_child_count = 5; st.child_percent = 1
    st.child_radius = 0.06; st.clump_factor = 0.4; st.roughness_endpoint = 0.12; st.roughness_2 = 0.05
    st.root_radius = 1.0; st.tip_radius = 0.0; st.radius_scale = 0.004; st.display_step = 3; st.render_step = 3
    st.length_random = 0.45
    return pl


def shot_S01():
    """ref shot 1: low in the golden field, backlit Vande Bharat sweeps past at 180 km/h, camera pans with the nose"""
    real_setup(sun_az=95, sun_el=7, mist=0.55, sun_strength=4.4)
    env_real(-900, 900, trees=170)
    tr, cars = build_rake()
    v = 50.0; x0 = 62.0
    train_motion(tr, x0, v)
    grass_patch('fgrass', 34, -12.5, 84, 18, count=110000, h=0.55)
    cam, tg = camera((0, -21.0, -0.55), (x0 + 6, 0, 1.6), 26, fstop=2.8, focus=21.0)
    for f in range(1, N + 1, 3):
        t = (f - 1) / FPS; nx = x0 - v * t
        tg.location = (nx + 7.0 + 4.0 * t, 0, 1.7); tg.keyframe_insert('location', frame=f)
    interp_all('LINEAR')
    headlights(cars[0], 300)
    TRACK['nose'] = empty('nose_pt', (0, 0, 2.6), tr)


def buffalo_hide(ob):
    """matte dark-grey water-buffalo hide (Sketchfab model shipped metallic bronze)"""
    b = NB('bhide'); p = b.n('ShaderNodeBsdfPrincipled')
    nz = b.n('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 9.0; nz.inputs['Detail'].default_value = 8
    cr = b.n('ShaderNodeValToRGB'); cr.color_ramp.elements[0].color = (0.012, 0.011, 0.011, 1); cr.color_ramp.elements[1].color = (0.040, 0.035, 0.032, 1)
    b.l(nz.outputs['Fac'], cr.inputs[0]); b.l(cr.outputs[0], p.inputs['Base Color'])
    p.inputs['Metallic'].default_value = 0.0; p.inputs['Roughness'].default_value = 0.88
    for k in ('Specular IOR Level', 'Specular'):
        if k in p.inputs: p.inputs[k].default_value = 0.25; break
    for k in ('Sheen Weight', 'Sheen'):
        if k in p.inputs: p.inputs[k].default_value = 0.15; break
    bm = b.n('ShaderNodeBump', i_Strength=0.25); b.l(nz.outputs['Fac'], bm.inputs['Height']); b.l(bm.outputs[0], p.inputs['Normal'])
    b.l(p.outputs[0], b.out.inputs[0])
    ob.data.materials.clear(); ob.data.materials.append(b.m)


_shot_S18_v1 = shot_S18
def shot_S18():
    _shot_S18_v1()
    for o in bpy.data.objects:
        if o.type == 'MESH' and (o.name.startswith('buffalo') or o.name in ('bf2', 'bf3')):
            buffalo_hide(o)


_xray_mats_v1 = xray_mats
def xray_mats():
    """v2: ref x-ray = glossy black-glass body + thin white fresnel rim (the v2 vb_a body uses slot 'Material',
    which v1 mapped to the solid emissive rim -> body glowed white)."""
    d = _xray_mats_v1()
    b0 = NB('x_shell2'); p0 = b0.n('ShaderNodeBsdfPrincipled')
    p0.inputs['Base Color'].default_value = (0.012, 0.016, 0.026, 1); p0.inputs['Roughness'].default_value = 0.08
    p0.inputs['Coat Weight'].default_value = 1.0; p0.inputs['Specular IOR Level'].default_value = 0.8
    lw = b0.n('ShaderNodeLayerWeight'); lw.inputs[0].default_value = 0.08
    rp = b0.n('ShaderNodeMath', operation='POWER'); rp.inputs[1].default_value = 3.0; b0.l(lw.outputs['Facing'], rp.inputs[0])
    em = b0.n('ShaderNodeEmission'); em.inputs['Color'].default_value = (0.75, 0.86, 1.0, 1)
    rs = b0.n('ShaderNodeMath', operation='MULTIPLY'); rs.inputs[1].default_value = 3.5; b0.l(rp.outputs[0], rs.inputs[0]); b0.l(rs.outputs[0], em.inputs['Strength'])
    ad = b0.n('ShaderNodeAddShader'); b0.l(p0.outputs[0], ad.inputs[0]); b0.l(em.outputs[0], ad.inputs[1])
    tp0 = b0.n('ShaderNodeBsdfTransparent'); lw2 = b0.n('ShaderNodeLayerWeight'); lw2.inputs[0].default_value = 0.45
    mr0 = b0.n('ShaderNodeMapRange'); mr0.inputs['To Min'].default_value = XRAY_OPAC; mr0.inputs['To Max'].default_value = 1.0
    b0.l(lw2.outputs['Facing'], mr0.inputs[0])
    mx0 = b0.n('ShaderNodeMixShader'); b0.l(mr0.outputs[0], mx0.inputs[0]); b0.l(tp0.outputs[0], mx0.inputs[1]); b0.l(ad.outputs[0], mx0.inputs[2])
    b0.l(mx0.outputs[0], b0.out.inputs[0])
    for k_ in list(d):
        if d[k_].name in ('x_shell', 'x_rim'): d[k_] = b0.m
    d['Material_3'] = b0.m; d['Material_1'] = b0.m; d['Material_4'] = b0.m
    return d


def recam(keys, lens=None):
    """replace the shot camera animation: keys = [(local_frame, cam_loc, tgt_loc), ...]; motion-skills: ONE move, ease-in-out"""
    cam = bpy.context.scene.camera; tg = bpy.data.objects['Tgt']
    for o in (cam, tg):
        o.animation_data_clear()
    for f, cl, tl in keys:
        key(cam, 'location', f, Vector(cl)); key(tg, 'location', f, Vector(tl))
    ease(cam); ease(tg)
    if lens: cam.data.lens = lens


def xray_rim(cx, length, y=-14, z=9, e=2600):
    """long soft strip that draws the white top-edge rim seen in the ref x-ray shots"""
    area('rimTop', (cx, y, z), (cx, 0, 3.2), length, e, (0.75, 0.85, 1.0), 'RECTANGLE', sy=1.2)


_S09_v1, _S10_v1, _S15_v1, _S08_v1 = shot_S09, shot_S10, shot_S15, shot_S08
def shot_S09():
    _S09_v1()
    # vertical-friendly: camera ahead of the nose, high, looking back down the rake -> train recedes up the frame
    recam([(1, (-16, -12, 13), (60, 2, 0)), (N, (-11, -10.5, 11), (66, 2, 0))], lens=24)
    xray_rim(100, 260)


def shot_S10():
    _S10_v1()
    k = 3; b0, b1 = bogie_x(k); cx = (b0 + b1) / 2
    recam([(1, (cx - 6.5, -7.5, 1.1), (cx - 1, 0, 0.7)), (L(1012), (cx - 4, -8.2, 1.4), (cx + 1.5, 0, 0.7)),
           (N, (cx - 15, -17, 5.5), (cx + 22, 0, 0.6))], lens=24)
    xray_rim(cx, 120, z=7)


def shot_S15():
    _S15_v1()
    k = 3; s, e = car_span(k)
    recam([(1, (s - 6, -15, 3.2), (s + 12, 0, 1.4)), (N, (s + 4, -17, 4.2), (s + 22, 0, 1.6))], lens=26)
    xray_rim(s, 140, z=8)


def shot_S08():
    _S08_v1()
    recam([(1, (-30, -20, 9), (-6, 0, 1.2)), (L(845), (-25, -18, 8), (-2, 0, 1.2)), (N, (-24, -26, 14), (60, 2, 0))], lens=26)
    xray_rim(40, 200)


_S11_v1 = shot_S11
def shot_S11():
    _S11_v1()
    zroof = ZOFF + 0.79 * S; x = car_span(2)[0] + 8.0
    p = bpy.data.objects.get('panto')
    if p:
        p.scale = (1.5, 1.0, p.scale[2])
        p.data = p.data.copy(); dm = mat_pbr('panto_dark', (0.05, 0.055, 0.06), rough=0.32, metal=0.9)
        for i in range(len(p.data.materials)):
            mn = p.data.materials[i].name.lower() if p.data.materials[i] else ''
            if not any(t in mn for t in ('insul', 'orange', 'red', 'ceram')): p.data.materials[i] = dm
        bpy.context.view_layer.update()
        bb = [p.matrix_world @ Vector(c) for c in p.bound_box]
        print('PANTO_BB', [round(min(v[i] for v in bb), 2) for i in range(3)], [round(max(v[i] for v in bb), 2) for i in range(3)], 'zroof', round(zroof, 2), 'x', round(x, 2))
    # hero framing: low on the roof, close, pantograph head + live wire against the sky
    recam([(1, (x + 5.0, -3.4, zroof + 2.4), (x - 0.6, 0, zroof + 0.55)), (N, (x + 3.9, -3.0, zroof + 2.0), (x - 0.6, 0, zroof + 0.6))], lens=22)


_S19_v1 = shot_S19
def shot_S19():
    _S19_v1()
    tr = bpy.data.objects['TRAIN']
    for o in list(bpy.data.objects):
        if o.name.startswith('fr') and o.type == 'CURVE': bpy.data.objects.remove(o)
    # crash-structure lines inside the v2 (longer, SX-scaled) nose, within the body height
    lm = mat_emit('frame2', (0.85, 0.92, 1.0), 5)
    for z in (1.6, 2.45, 3.3):
        o = curve_line('fr2', [(3.6, -1.3, z), (1.6, -1.1, z), (0.8, 0, z), (1.6, 1.1, z), (3.6, 1.3, z)], 0.032, lm); o.parent = tr
    for y in (-0.9, 0, 0.9):
        o = curve_line('frv2', [(1.0 + abs(y) * 0.5, y, 1.3), (1.4 + abs(y) * 0.6, y, 3.5)], 0.028, lm); o.parent = tr
    # colour = meaning: the sacrificial cover reads as the impact part -> red
    cv = bpy.data.objects['cover']; m = cv.data.materials[0]
    p = [n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'][0]
    p.inputs['Base Color'].default_value = (0.42, 0.05, 0.04, 1); p.inputs['Emission Color'].default_value = (1.0, 0.16, 0.08, 1)
    p.inputs['Roughness'].default_value = 0.25
    recam([(1, (-10.5, -8.5, 3.4), (-0.8, 0, 2.3)), (N, (-8.0, -6.2, 3.0), (-0.6, 0, 2.3))], lens=28)
