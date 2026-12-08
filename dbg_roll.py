# slow roll-by for verifying wheel rotation on rails: static cam, train creeps at 3 m/s
tr = bpy.data.objects.get('TRAIN') or bpy.data.objects.get('NT')
tr.animation_data_clear()
for f in (1, 50):
    tr.location = (2.0 - 3.0 * (f - 1) / 25, 0, 0); tr.keyframe_insert('location', frame=f)
for fc in tr.animation_data.action.fcurves:
    for kp in fc.keyframe_points: kp.interpolation = 'LINEAR'
sc.render.use_motion_blur = False
cam = sc.camera; cam.animation_data_clear(); cam.parent = None
for c in list(cam.constraints): cam.constraints.remove(c)
bx = bogie_x(1)[0] if tr.name == 'TRAIN' else 6.0
loc, tgt = Vector((bx - 2.0, -3.4, 0.55)), Vector((bx, 0, 0.45))
cam.location = loc; cam.rotation_euler = (tgt - loc).to_track_quat('-Z', 'Y').to_euler(); cam.data.lens = 22
cam.data.dof.use_dof = False
sc.frame_end = 50
