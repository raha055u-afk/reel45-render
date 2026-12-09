# ======================================================================= v2 EVEREST material (procedural rock/snow + micro displacement)
def ev2_mat(kind, ez):
    m, nt = mat_new('EV2_' + kind)
    uv = nt.new('ShaderNodeUVMap')
    geo = nt.new('ShaderNodeNewGeometry'); tc = nt.new('ShaderNodeTexCoord')
    pos = tc.outputs['Object']
    sep = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(pos, sep.inputs[0])
    alt = nt.new('ShaderNodeMath', operation='DIVIDE', i_1=ez); nt.l.new(sep.outputs[2], alt.inputs[0])      # km a.s.l.
    nz = nt.new('ShaderNodeSeparateXYZ'); nt.l.new(geo.outputs['Normal'], nz.inputs[0])
    slope = nt.new('ShaderNodeMath', operation='SUBTRACT', i_0=1.0); nt.l.new(nz.outputs[2], slope.inputs[1])
    # ---- micro displacement (km): ridged multifractal, stronger on steep faces
    rg = nt.new('ShaderNodeTexNoise', i_Scale=2.2, i_Detail=9.0, i_Roughness=0.55, i_Lacunarity=2.2)
    try: rg.noise_type = 'RIDGED_MULTIFRACTAL'
    except Exception: pass
    nt.l.new(pos, rg.inputs['Vector'])
    rgn = nt.new('ShaderNodeMapRange', i_1=0.0, i_2=1.6, i_3=0.0, i_4=1.0); nt.ln(rg, rgn)
    fn = nt.new('ShaderNodeTexNoise', i_Scale=14.0, i_Detail=8.0, i_Roughness=0.6); nt.l.new(pos, fn.inputs['Vector'])
    sw = nt.new('ShaderNodeMapRange', i_1=0.05, i_2=0.45, i_3=0.25, i_4=1.0); nt.ln(slope, sw)
    d1 = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=float(os.environ.get('RGA', '0.07'))); nt.ln(rgn, d1); d1.inputs[2].default_value = 0.0
    d2 = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.012); nt.ln(fn, d2); nt.ln(d1, d2, 0, 2)
    d3 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(d2, d3); nt.ln(sw, d3, 0, 1)
    dsp = nt.new('ShaderNodeDisplacement', i_Midlevel=0.03, i_Scale=1.0); nt.ln(d3, dsp, 0, 'Height')
    # ---- rock (box-projected photo texture at two scales)
    def boxtex(path, sc, nc=False):
        mp = nt.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (sc, sc, sc); nt.l.new(pos, mp.inputs[0])
        t = nt.new('ShaderNodeTexImage'); t.image = img(path, nc); t.projection = 'BOX'; t.projection_blend = 0.35; nt.ln(mp, t)
        return t
    r1 = boxtex(f'{A}/tex/rock_face_03/diff.jpg', 9.0); r2 = boxtex(f'{A}/tex/rock_face_03/diff.jpg', 2.1)
    rmx = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=0.6); nt.ln(r1, rmx, 0, 6); nt.ln(r2, rmx, 0, 7)
    # strata bands (incl. the Yellow Band)
    wv = nt.new('ShaderNodeTexWave', i_Scale=1.3, i_Distortion=6.0, i_Detail=4.0); wv.wave_type = 'BANDS'; wv.bands_direction = 'Z'
    nt.l.new(pos, wv.inputs['Vector'])
    bandc = nt.new('ShaderNodeValToRGB'); nt.ln(wv, bandc)
    bandc.color_ramp.elements[0].color = (0.30, 0.29, 0.28, 1); bandc.color_ramp.elements[1].color = (0.46, 0.40, 0.31, 1)
    rk = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=0.85); nt.ln(rmx, rk, 2, 6); nt.ln(bandc, rk, 0, 7)
    rkv = nt.new('ShaderNodeHueSaturation', i_Saturation=0.35, i_Value=0.9); nt.ln(rk, rkv, 2, 'Color')
    # ---- satellite imagery for valleys / glaciers (below snowline it gives real moraines)
    it = nt.new('ShaderNodeTexImage'); it.image = img(f'{A}/terrain/ev_img.jpg'); it.interpolation = 'Cubic'; it.extension = 'EXTEND'; nt.ln(uv, it)
    lum = nt.new('ShaderNodeRGBToBW'); nt.ln(it, lum)
    lowc = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=0.5); nt.ln(it, lowc, 0, 6); nt.ln(rkv, lowc, 0, 7)
    altlow = nt.new('ShaderNodeMapRange', i_1=5.6, i_2=4.6); nt.ln(alt, altlow)
    rockc = nt.new('ShaderNodeMix', data_type='RGBA'); nt.ln(altlow, rockc); nt.ln(rkv, rockc, 0, 6); nt.ln(lowc, rockc, 2, 7)
    # ---- snow mask: slope + altitude + imagery hint + noise breakup
    bn = nt.new('ShaderNodeTexNoise', i_Scale=6.0, i_Detail=10.0, i_Roughness=0.65); nt.l.new(pos, bn.inputs['Vector'])
    bno = nt.new('ShaderNodeMath', operation='MULTIPLY_ADD', i_1=0.28, i_2=-0.14); nt.ln(bn, bno)
    sl2 = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(slope, sl2); nt.ln(bno, sl2, 0, 1)
    sl2b = nt.new('ShaderNodeMath', operation='ADD'); nt.ln(sl2, sl2b); nt.ln(d3, sl2b, 0, 1)
    sm1 = nt.new('ShaderNodeMapRange', i_1=float(os.environ.get('SN0', '0.30')), i_2=float(os.environ.get('SN1', '0.20'))); nt.ln(sl2b, sm1)
    sa = nt.new('ShaderNodeMapRange', i_1=4.9, i_2=5.6); nt.ln(alt, sa)
    sm2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(sm1, sm2); nt.ln(sa, sm2, 0, 1)
    ih = nt.new('ShaderNodeMapRange', i_1=0.55, i_2=0.78); nt.ln(lum, ih)
    ihs = nt.new('ShaderNodeMapRange', i_1=0.65, i_2=0.45); nt.ln(slope, ihs)
    ih2 = nt.new('ShaderNodeMath', operation='MULTIPLY'); nt.ln(ih, ih2); nt.ln(ihs, ih2, 0, 1)
    snow = nt.new('ShaderNodeMath', operation='MAXIMUM', use_clamp=True); nt.ln(sm2, snow); nt.ln(ih2, snow, 0, 1)
    # snow shader
    sn_t = boxtex(f'{A}/tex/snow_02/diff.jpg', 6.0)
    snc = nt.new('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', i_0=0.25); snc.inputs[6].default_value = (0.86, 0.9, 0.97, 1); nt.ln(sn_t, snc, 0, 7)
    ps = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.42); nt.ln(snc, ps, 2, 'Base Color')
    ps.inputs['Coat Weight'].default_value = 0.08
    sbn = nt.new('ShaderNodeTexNoise', i_Scale=40.0, i_Detail=10.0, i_Roughness=0.6); nt.l.new(pos, sbn.inputs['Vector'])
    sbp = nt.new('ShaderNodeBump', i_Strength=0.25, i_Distance=0.003); nt.ln(sbn, sbp, 0, 'Height')
    sbp2 = nt.new('ShaderNodeBump', i_Strength=0.6, i_Distance=0.02); nt.ln(d3, sbp2, 0, 'Height'); nt.ln(sbp, sbp2, 0, 'Normal'); nt.ln(sbp2, ps, 0, 'Normal')
    pr = nt.new('ShaderNodeBsdfPrincipled', i_Roughness=0.88); nt.ln(rockc, pr, 2, 'Base Color')
    rb = boxtex(f'{A}/tex/rock_face_03/disp.png', 9.0, True)
    bp = nt.new('ShaderNodeBump', i_Strength=0.35, i_Distance=0.004); nt.ln(rb, bp, 0, 'Height')
    bpr = nt.new('ShaderNodeBump', i_Strength=0.8, i_Distance=0.02); nt.ln(d3, bpr, 0, 'Height'); nt.ln(bp, bpr, 0, 'Normal'); nt.ln(bpr, pr, 0, 'Normal')
    mx = nt.new('ShaderNodeMixShader'); nt.ln(snow, mx); nt.ln(pr, mx, 0, 1); nt.ln(ps, mx, 0, 2)
    o = nt.new('ShaderNodeOutputMaterial'); nt.ln(mx, o)
    nt.l.new(dsp.outputs[0], o.inputs['Displacement'])
    try: m.displacement_method = 'BOTH'
    except Exception: m.cycles.displacement_method = 'BOTH'
    return m


def ev2_setup(tob):
    S.cycles.feature_set = 'EXPERIMENTAL'
    S.cycles.dicing_rate = float(os.environ.get('DICE', '3.0' if LOW else '1.0'))
    S.cycles.offscreen_dicing_scale = 8.0
    S.cycles.max_subdivisions = int(os.environ.get('MAXSUB', '3' if LOW else '6'))
    if not os.environ.get('EVAD'): return
    md = tob.modifiers.new('sub', 'SUBSURF'); md.subdivision_type = 'SIMPLE'; md.levels = 0; md.render_levels = 1
    try: tob.cycles.use_adaptive_subdivision = True
    except Exception: pass
