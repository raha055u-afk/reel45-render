# ======================================================================= v2 ORBITAL COLLISION (S05 S06 S07)
# exec'd inside pl53.py namespace. Earth radius RE units (1 unit = 63.71 km), heights exaggerated EXG x
RE = 100.0
EXG = float(os.environ.get('EXG', '5.0'))
HU = EXG * RE / 6371000.0          # units per metre
OD = f'{A}/orb'
LOS = os.environ.get('LOS', '_lq' if LOW else '')


def orb_meta(R):
    v = [float(x) for x in open(f'{OD}/{R}_meta.txt').read().split()]
    return dict(lat0=v[0], lat1=v[1], lon0=v[2], lon1=v[3])


MA, MB = orb_meta('A'), orb_meta('B')


def sph_patch(name, lat0, lat1, lon0, lon1, dd, r):
    nlat = int(round((lat1 - lat0) / dd)) + 1; nlon = int(round((lon1 - lon0) / dd)) + 1
    la = np.radians(np.linspace(lat1, lat0, nlat)); lo = np.radians(np.linspace(lon0, lon1, nlon))
    LA, LO = np.meshgrid(la, lo, indexing='ij')
    P = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1) * r
    idx = np.arange(nlat * nlon).reshape(nlat, nlon)
    q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4).astype(np.int32)
    me = bpy.data.meshes.new(name); co = P.reshape(-1, 3).astype(np.float32)
    me.vertices.add(len(co)); me.vertices.foreach_set('co', co.ravel())
    nf = len(q); me.loops.add(nf * 4); me.loops.foreach_set('vertex_index', q.ravel())
    me.polygons.add(nf); me.polygons.foreach_set('loop_start', np.arange(0, nf * 4, 4, dtype=np.int32))
    me.polygons.foreach_set('loop_total', np.full(nf, 4, np.int32))
    U = (np.degrees(LO) - MA['lon0']) / (MA['lon1'] - MA['lon0']); Vv = (np.degrees(LA) - MA['lat0']) / (MA['lat1'] - MA['lat0'])
    uv = np.stack([U.ravel(), Vv.ravel()], -1).astype(np.float32)
    me.uv_layers.new(name='UVMap'); me.uv_layers[0].data.foreach_set('uv', uv[q.ravel()].ravel())
    me.update(calc_edges=True); me.polygons.foreach_set('use_smooth', np.ones(nf, bool)); me.update()
    return link(bpy.data.objects.new(name, me))


def adaptive(ob):
    if os.environ.get('NOAD') or (os.environ.get('ADONLY') and ob.name != os.environ.get('ADONLY')): return
    md = ob.modifiers.new('sub', 'SUBSURF'); md.subdivision_type = 'SIMPLE'; md.levels = 0; md.render_levels = 1
    try: ob.cycles.use_adaptive_subdivision = True
    except Exception: pass


OIMG = {}


def oimg(fn, nc=False):
    if fn not in OIMG:
        im = bpy.data.images.load(f'{OD}/{fn}', check_existing=True)
        if nc: im.colorspace_settings.name = 'Non-Color'
        if 'mask' in fn: im.alpha_mode = 'CHANNEL_PACKED'
        OIMG[fn] = im
    return OIMG[fn]


def orb_mat(kind, U):
    """kind asia|india ; U = shared Value node holder dict for uplift"""
    m, nt = mat_new('orb_' + kind)
    uv = nt.new('ShaderNodeUVMap')
    # region B uv from A uv
    sx = (MA['lon1'] - MA['lon0']) / (MB['lon1'] - MB['lon0']); ox = (MA['lon0'] - MB['lon0']) / (MB['lon1'] - MB['lon0'])
    sy = (MA['lat1'] - MA['lat0']) / (MB['lat1'] - MB['lat0']); oy = (MA['lat0'] - MB['lat0']) / (MB['lat1'] - MB['lat0'])
    mpB = nt.new('ShaderNodeMapping'); mpB.vector_type = 'POINT'
    mpB.inputs['Scale'].default_value = (sx, sy, 1); mpB.inputs['Location'].default_value = (ox, oy, 0)
    nt.ln(uv, mpB)
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.ln(mpB, sep)
    wv = []
    for ax in (0, 1):
        a1 = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.03); nt.l.new(sep.outputs[ax], a1.inputs[0])
        a2 = nt.new('ShaderNodeMapRange', i_1=1.0, i_2=0.97); nt.l.new(sep.outputs[ax], a2.inputs[0])
        mn = nt.new('ShaderNodeMath', operation='MINIMUM'); nt.ln(a1, mn); nt.ln(a2, mn, 0, 1); wv.append(mn)
    wB = nt.new('ShaderNodeMath', operation='MULTIPLY', use_clamp=True); nt.ln(wv[0], wB); nt.ln(wv[1], wB, 0, 1)

    def tex(fn, vec, nc=False, interp='Linear'):
        t = nt.new('ShaderNodeTexImage'); t.image = oimg(fn, nc); t.interpolation = interp; t.extension = 'EXTEND'
        nt.l.new(vec.outputs[0], t.inputs[0]); return t
    tA = {k: tex(f'A_{k}{LOS}.{e}', uv, nc) for k, e, nc in (('img', 'jpg', False), ('low', 'jpg', False), ('mask', 'png', True), ('h16', 'png', True))}
    tB = {k: tex(f'B_{k}{LOS}.{e}', mpB, nc) for k, e, nc in (('img', 'jpg', False), ('low', 'jpg', False), ('mask', 'png', True), ('h16', 'png', True))}
    uval = U['u']

    def mixc(a, b, fac):
        mx = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(fac, mx.inputs[0]); nt.l.new(a, mx.inputs[6]); nt.l.new(b, mx.inputs[7]); return mx.outputs[2]

    def mixf(a, b, fac):
        mx = nt.new('ShaderNodeMix', data_type='FLOAT'); nt.l.new(fac, mx.inputs[0]); nt.l.new(a, mx.inputs[2]); nt.l.new(b, mx.inputs[3]); return mx.outputs[0]
    colA = mixc(tA['low'].outputs[0], tA['img'].outputs[0], uval.outputs[0])
    colB = mixc(tB['low'].outputs[0], tB['img'].outputs[0], uval.outputs[0])
    col = mixc(colA, colB, wB.outputs[0])
    msk = mixc(tA['mask'].outputs[0], tB['mask'].outputs[0], wB.outputs[0])
    ms = nt.new('ShaderNodeSeparateColor'); nt.l.new(msk, ms.inputs[0])
    hraw = mixf(tA['h16'].outputs[0], tB['h16'].outputs[0], wB.outputs[0])
    hm_ = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=32767.5, i_2=-10000.0); nt.l.new(hraw, hm_.inputs[0])
    ind, him, wat = ms.outputs[0], ms.outputs[1], ms.outputs[2]
    if kind == 'asia':
        # uplift scaling of himalaya/tibet: h * (1 - (1-u)*0.93*him)
        omu = nt.new('ShaderNodeMath', operation='SUBTRACT', i_0=1.0); nt.ln(uval, omu, 0, 1)
        k1 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=0.93); nt.ln(omu, k1)
        k2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(k1, k2); nt.l.new(him, k2.inputs[1])
        k3 = nt.new('ShaderNodeMath', operation='SUBTRACT', i_0=1.0); nt.ln(k2, k3, 0, 1)
        he = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(hm_, he); nt.ln(k3, he, 0, 1)
        # india removed -> ocean
        ni = nt.new('ShaderNodeMath', operation='SUBTRACT', i_0=1.0); nt.l.new(ind, ni.inputs[1])
        land = nt.new('ShaderNodeMath', operation='MAXIMUM', i_1=0.0); nt.ln(he, land)
        land2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(land, land2); nt.ln(ni, land2, 0, 1)
        wt = nt.new('ShaderNodeMath', operation='MAXIMUM'); nt.l.new(wat, wt.inputs[0]); nt.l.new(ind, wt.inputs[1])
        # deep tethys colour with large noise
        tc = nt.new('ShaderNodeTexCoord')
        dn = nt.new('ShaderNodeTexNoise', i_Scale=0.06, i_Detail=6.0); nt.l.new(tc.outputs['Object'], dn.inputs['Vector'])
        dr = nt.new('ShaderNodeMapRange', i_3=0.75, i_4=1.25); nt.l.new(dn.outputs[0], dr.inputs[0])
        dc = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=1.0)
        dc.inputs[6].default_value = (0.0075, 0.02, 0.075, 1); nt.l.new(dr.outputs[0], dc.inputs[7])
        col = mixc(col, dc.outputs[2], ind)
        hdisp = land2; water = wt.outputs[0]
    else:
        land = nt.new('ShaderNodeMath', operation='MAXIMUM', i_1=0.0); nt.ln(hm_, land)
        hdisp = land; water = wat
    # displacement
    dsp = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=HU); nt.ln(hdisp, dsp)
    dn_ = nt.new('ShaderNodeDisplacement', i_Midlevel=0.0, i_Scale=1.0); nt.ln(dsp, dn_, 0, 'Height')
    # land bsdf
    hs = nt.new('ShaderNodeHueSaturation', i_Saturation=1.22, i_Value=1.1); nt.l.new(col, hs.inputs['Color'])
    pl = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.92); nt.ln(hs, pl, 0, 'Base Color')
    pl.inputs['Specular IOR Level'].default_value = 0.25
    # water bsdf: boosted colour, glossy with small waves
    hw = nt.new('ShaderNodeHueSaturation', i_Saturation=1.35, i_Value=1.9); nt.l.new(col, hw.inputs['Color'])
    pw = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.16); nt.ln(hw, pw, 0, 'Base Color')
    pw.inputs['IOR'].default_value = 1.33
    tc2 = nt.new('ShaderNodeTexCoord')
    wn = nt.new('ShaderNodeTexNoise', i_Scale=9.0, i_Detail=8.0, i_Roughness=0.55); nt.l.new(tc2.outputs['Object'], wn.inputs['Vector'])
    bw = nt.new('ShaderNodeBump', i_Strength=0.08, i_Distance=0.02); nt.ln(wn, bw, 0, 'Height'); nt.ln(bw, pw, 0, 'Normal')
    mx = nt.new('ShaderNodeMixShader'); nt.l.new(water, mx.inputs[0]); nt.ln(pl, mx, 0, 1); nt.ln(pw, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial')
    if kind == 'india':
        tr = nt.new('ShaderNodeBsdfTransparent')
        mi = nt.new('ShaderNodeMixShader'); nt.l.new(ind, mi.inputs[0]); nt.ln(tr, mi, 0, 1); nt.ln(mx, mi, 0, 2)
        nt.ln(mi, o)
        m.blend_method = 'HASHED'
    else:
        nt.ln(mx, o)
    nt.l.new(dn_.outputs[0], o.inputs['Displacement'])
    try: m.displacement_method = 'DISPLACEMENT'
    except Exception: m.cycles.displacement_method = 'DISPLACEMENT'
    return m


def orb_cloud_mat(U):
    m, nt = mat_new('orb_clouds')
    uv = nt.new('ShaderNodeUVMap')
    mk = nt.new('ShaderNodeTexImage'); mk.image = oimg(f'A_mask{LOS}.png', True); nt.ln(uv, mk)
    mk.image.alpha_mode = 'CHANNEL_PACKED'
    sc = nt.new('ShaderNodeSeparateColor'); nt.ln(mk, sc)
    hh = nt.new('ShaderNodeTexImage'); hh.image = oimg(f'A_h16{LOS}.png', True); nt.ln(uv, hh)
    hm_ = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=32767.5, i_2=-10000.0); nt.ln(hh, hm_)
    hi = nt.new('ShaderNodeMapRange', i_1=1500.0, i_2=3500.0, i_3=1.0, i_4=0.0); nt.ln(hm_, hi)
    tc = nt.new('ShaderNodeTexCoord')
    big = nt.new('ShaderNodeTexNoise', i_Scale=0.05, i_Detail=4.0, i_Roughness=0.55); nt.l.new(tc.outputs['Object'], big.inputs['Vector'])
    n = nt.new('ShaderNodeTexNoise', i_Scale=float(os.environ.get('CSC', '0.4')), i_Detail=15.0, i_Roughness=0.7, i_Distortion=0.25)
    nt.l.new(tc.outputs['Object'], n.inputs['Vector'])
    v = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.35); nt.ln(big, v); nt.ln(n, v, 0, 2)
    d = nt.new('ShaderNodeMapRange', i_1=float(os.environ.get('CT0', '0.72')), i_2=float(os.environ.get('CT1', '0.90'))); nt.ln(v, d)
    ob = nt.new('ShaderNodeMapRange', i_3=0.15, i_4=1.0); nt.l.new(sc.outputs[2], ob.inputs[0])
    d2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(d, d2); nt.ln(ob, d2, 0, 1)
    d3 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(d2, d3); nt.ln(hi, d3, 0, 1)
    d4 = nt.new('ShaderNodeMath', operation='MULTIPLY', use_clamp=True); nt.ln(d3, d4); nt.ln(U['cl'], d4, 0, 1)
    # collision dust along the front
    dn = nt.new('ShaderNodeTexNoise', i_Scale=2.2, i_Detail=10.0, i_Roughness=0.62); nt.l.new(tc.outputs['Object'], dn.inputs['Vector'])
    dr = nt.new('ShaderNodeMapRange', i_1=0.38, i_2=0.68); nt.ln(dn, dr)
    du = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(dr, du); nt.l.new(mk.outputs['Alpha'], du.inputs[1])
    du2 = nt.new('ShaderNodeMath', operation='MULTIPLY', use_clamp=True); nt.ln(du, du2); nt.ln(U['dust'], du2, 0, 1)
    tot = nt.new('ShaderNodeMath', operation='ADD', use_clamp=True); nt.ln(d4, tot); nt.ln(du2, tot, 0, 1)
    den = nt.new('ShaderNodeMath', operation='ADD', i_1=1e-4); nt.ln(tot, den)
    fr = nt.new('ShaderNodeMath', operation='DIVIDE', use_clamp=True); nt.ln(du2, fr); nt.ln(den, fr, 0, 1)
    cm = nt.new('ShaderNodeMix', data_type='RGBA'); nt.l.new(fr.outputs[0], cm.inputs[0])
    cm.inputs[6].default_value = (0.95, 0.96, 0.98, 1); cm.inputs[7].default_value = (0.62, 0.50, 0.36, 1)
    p = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=1.0); nt.l.new(cm.outputs[2], p.inputs['Base Color'])
    p.inputs['Specular IOR Level'].default_value = 0.0
    tl = nt.new('ShaderNodeBsdfTranslucent'); nt.l.new(cm.outputs[2], tl.inputs[0])
    m1 = nt.new('ShaderNodeMixShader', i_0=0.25); nt.ln(p, m1, 0, 1); nt.ln(tl, m1, 0, 2)
    tr = nt.new('ShaderNodeBsdfTransparent')
    m2 = nt.new('ShaderNodeMixShader'); nt.ln(tot, m2); nt.ln(tr, m2, 0, 1); nt.ln(m1, m2, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(m2, o)
    m.blend_method = 'HASHED'
    return m


def look_up(c, loc, tgt, up, roll=0.0):
    loc = Vector(loc); f = (Vector(tgt) - loc).normalized(); up = Vector(up).normalized()
    r = f.cross(up).normalized(); u = r.cross(f)
    M = Matrix((r, u, -f)).transposed()
    q = M.to_quaternion()
    if roll: q = q @ Quaternion((0, 0, 1), math.radians(roll))
    c.location = loc; c.rotation_mode = 'XYZ'; c.rotation_euler = q.to_euler()


def ll_of(v):
    v = Vector(v).normalized(); return math.degrees(math.asin(max(-1, min(1, v.z)))), math.degrees(math.atan2(v.y, v.x))


IC_LAT, IC_LON = 22.0, 79.0


def orb_rot(p):
    th = math.radians(30.0) * (1 - p)
    ps = math.radians(-16.0) * (1 - p)
    e = Vector((-math.sin(math.radians(IC_LON)), math.cos(math.radians(IC_LON)), 0))
    return Quaternion(e, th) @ Quaternion(dirll(IC_LAT, IC_LON), ps)


def orb_world():
    w = bpy.data.worlds.new('W'); S.world = w; w.use_nodes = True
    nt = NT(w)
    for nd in list(nt.n): nt.n.remove(nd)
    tc = nt.new('ShaderNodeTexCoord')
    vo = nt.new('ShaderNodeTexVoronoi', i_Scale=520.0); nt.l.new(tc.outputs['Generated'], vo.inputs['Vector'])
    mr = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=0.06, i_3=1.0, i_4=0.0); nt.l.new(vo.outputs['Distance'], mr.inputs[0])
    pw = nt.new('ShaderNodeMath', operation='POWER', i_1=14.0); nt.ln(mr, pw)
    rn = nt.new('ShaderNodeMath', operation='GREATER_THAN', i_1=0.82); nt.l.new(vo.outputs['Color'], rn.inputs[0])
    st = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=1.0); nt.ln(pw, st); nt.ln(rn, st, 0, 1)
    st2 = nt.new('ShaderNodeMath', operation='MULTIPLY', i_1=1.2); nt.ln(st, st2)
    bs = nt.new('ShaderNodeBackground', i_Color=(1, 0.97, 0.92, 1)); nt.ln(st2, bs, 0, 1)
    amb = nt.new('ShaderNodeBackground', i_Color=(0.30, 0.45, 0.75, 1), i_Strength=0.18)
    lp = nt.new('ShaderNodeLightPath')
    mx = nt.new('ShaderNodeMixShader'); nt.l.new(lp.outputs['Is Camera Ray'], mx.inputs[0]); nt.ln(amb, mx, 0, 1); nt.ln(bs, mx, 0, 2)
    o = nt.new('ShaderNodeOutputWorld'); nt.ln(mx, o)


def sh_orb(kind):
    global UPD
    S.cycles.feature_set = 'EXPERIMENTAL'
    S.cycles.dicing_rate = float(os.environ.get('DICE', '3.0' if LOW else '1.0'))
    S.cycles.offscreen_dicing_scale = float(os.environ.get('OFFD', '6.0'))
    S.cycles.max_subdivisions = int(os.environ.get('MAXSUB', '4' if LOW else '6'))
    S.cycles.transparent_max_bounces = 12
    up0 = dirll(IC_LAT, IC_LON)
    east = Vector((-math.sin(math.radians(IC_LON)), math.cos(math.radians(IC_LON)), 0)); north = up0.cross(east)
    az, el = math.radians(285), math.radians(28)
    sun_dir = (up0 * math.sin(el) + (east * math.sin(az) + north * math.cos(az)) * math.cos(el)).normalized()
    UVAL = {}
    asia_m = _orb_mat_u('asia', UVAL)
    india_m = _orb_mat_u('india', UVAL)
    cloud_m = _orb_cloud_u(UVAL)
    # geometry
    asia = sph_patch('asia', MA['lat0'], MA['lat1'], MA['lon0'], MA['lon1'], 0.5 if LOW else 0.25, RE)
    asia.data.materials.append(asia_m); adaptive(asia)
    india = sph_patch('india', 3.0, 37.5, 60.5, 99.5, 0.4 if LOW else 0.2, RE + 0.004)
    india.data.materials.append(india_m); adaptive(india); india.rotation_mode = 'QUATERNION'
    clouds = sph_patch('clouds', MA['lat0'], MA['lat1'], MA['lon0'], MA['lon1'], 0.5 if LOW else 0.25, RE + 0.22)
    clouds.data.materials.append(cloud_m); clouds.visible_shadow = True
    ea = sphere('earth', RE - 0.03, 256, 128); ea.data.materials.append(earth_mat('earth_day.jpg', sun_dir))
    at = sphere('atmo', RE * 1.014, 256, 128); at.data.materials.append(atmo_mat(sun_dir, float(os.environ.get('ATP', '6.0')), float(os.environ.get('ATK', '4.0')))); at.visible_shadow = False
    for m_ in (asia_m, india_m, cloud_m, ea.data.materials[0]):
        add_haze(m_, (0.40, 0.60, 1.0), float(os.environ.get('HK', '0.003')), float(os.environ.get('HS', '0.14')))
    orb_world()
    sl = bpy.data.lights.new('Sun', 'SUN'); sl.energy = float(os.environ.get('SUNE', '5.0')); sl.angle = math.radians(0.6)
    sl.color = (1.0, 0.96, 0.9)
    so = link(bpy.data.objects.new('Sun', sl)); so.rotation_euler = (-sun_dir).to_track_quat('-Z', 'Y').to_euler()
    c = camera(float(os.environ.get('LENS', '34')), (0.05, 2000))
    IMP = 84

    def setu(u, cl, dust=0.0):
        for n in UVAL['u']: n.outputs[0].default_value = u
        for n in UVAL['cl']: n.outputs[0].default_value = cl
        for n in UVAL['dust']: n.outputs[0].default_value = dust

    def cam_ll(lat, lon, alt, tlat, tlon, roll=0.0, sh=None):
        loc = dirll(lat, lon, RE + alt); tgt = dirll(tlat, tlon, RE)
        if sh is not None: loc = loc + sh
        look_up(c, loc, tgt, dirll(lat, lon), roll)

    def upd(f):
        t = (f - 1) / max(1, NF - 1)
        if kind == 'drift':
            p = lerp(0.0, 0.62, t)
            q = orb_rot(p); cl_, co_ = ll_of(q @ dirll(IC_LAT, IC_LON))
            cam_ll(cl_ - lerp(8.0, 7.5, eio(t)), co_ + lerp(-2.5, 0.5, t), lerp(58.0, 44.0, eio(t)), cl_ + 4.5, co_ + 0.5)
            c.data.lens = 26
            setu(0.0, 1.0)
        elif kind == 'collide':
            p = min(1.0, lerp(0.62, 1.0, (f - 1) / (IMP - 1)))
            q = orb_rot(p); cl_, co_ = ll_of(q @ dirll(IC_LAT, IC_LON))
            sh = None
            if f >= IMP:
                k = f - IMP; sh = shake(f, 0.30 * math.exp(-k / 6.0), 4, 3.0)
            tl = lerp(cl_ + 1.5, 27.0, eio(t))
            tl = lerp(cl_ + 4.5, 27.0, eio(t))
            cam_ll(tl - lerp(12.0, 7.0, eio(t)), lerp(co_ + 0.5, 83.5, eio(t)), lerp(44.0, 13.0, eio(t)), tl, lerp(co_ + 0.5, 84.0, eio(t)), sh=sh)
            c.data.lens = lerp(26, 32, eio(t))
            u = 0.0 if f < IMP else 0.28 * ease((f - IMP) / 18.0)
            dust = 0.0 if f < IMP else 1.1 * ease((f - IMP) / 5.0)
            setu(u, 0.8, dust)
        else:  # rise
            p = 1.0; q = orb_rot(1.0)
            u = lerp(0.28, 1.0, eio((f - 1) / 72.0))
            cam_ll(lerp(20.5, 22.8, eio(t)), lerp(83.5, 85.5, eio(t)), lerp(7.0, 4.6, eio(t)), lerp(26.2, 26.9, t), lerp(84.5, 86.3, t))
            c.data.lens = 32
            setu(u, 0.3, 1.1 * (1 - ease(t / 0.55)))
        india.rotation_quaternion = q
        TRACK.setdefault('india', {})[f] = proj(q @ dirll(IC_LAT, IC_LON, RE + 0.5))
        TRACK.setdefault('impact', {})[f] = proj(dirll(28.0, 84.5, RE + 0.3))
        TRACK.setdefault('everest', {})[f] = proj(dirll(27.99, 86.93, RE + 8848 * HU * (u if kind != 'drift' else 0)))
        TRACK.setdefault('asia', {})[f] = proj(dirll(34.0, 84.0, RE + 0.3))
    UPD = upd


def _vals(nt, UVAL):
    u = nt.new('ShaderNodeValue'); u.outputs[0].default_value = 0.0
    cl = nt.new('ShaderNodeValue'); cl.outputs[0].default_value = 1.0
    du = nt.new('ShaderNodeValue'); du.outputs[0].default_value = 0.0
    UVAL.setdefault('u', []).append(u); UVAL.setdefault('cl', []).append(cl); UVAL.setdefault('dust', []).append(du)
    return {'u': u, 'cl': cl, 'dust': du}


_orig_mat_new = mat_new


def _orb_mat_u(kind, UVAL):
    # wrap orb_mat so its value nodes live inside its own tree
    holder = {}
    def mn(name):
        m, nt = _orig_mat_new(name); holder.update(_vals(nt, UVAL)); return m, nt
    g = globals(); g['mat_new'] = mn
    try:
        class Lazy(dict):
            def __getitem__(s, k): return holder[k]
        m = orb_mat(kind, Lazy())
    finally:
        g['mat_new'] = _orig_mat_new
    return m


def _orb_cloud_u(UVAL):
    holder = {}
    def mn(name):
        m, nt = _orig_mat_new(name); holder.update(_vals(nt, UVAL)); return m, nt
    g = globals(); g['mat_new'] = mn
    try:
        class Lazy(dict):
            def __getitem__(s, k): return holder[k]
        m = orb_cloud_mat(Lazy())
    finally:
        g['mat_new'] = _orig_mat_new
    return m
