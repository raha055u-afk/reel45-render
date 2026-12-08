tr = bpy.data.objects['TRAIN']; tr.animation_data_clear(); tr.location = (0, 0, 0)
sc.render.use_motion_blur = False
cam = sc.camera; cam.animation_data_clear(); cam.parent = None
for c in list(cam.constraints): cam.constraints.remove(c)
bx = bogie_x(1)[0]
import os
V = os.environ.get('VIEW', 'a')
if V == 'a': loc, tgt, lens = Vector((bx - 2.6, -2.6, 0.45)), Vector((bx + 0.3, 0, 0.35)), 24
elif V == 'b': loc, tgt, lens = Vector((bx - AXH - 0.9, -1.25, 0.12)), Vector((bx - AXH, -RAIL_Y, 0.05)), 35
else: loc, tgt, lens = Vector((-14, -4.5, 1.2)), Vector((8, 0, 1.6)), 24
cam.location = loc; cam.rotation_euler = (tgt - loc).to_track_quat('-Z', 'Y').to_euler(); cam.data.lens = lens
cam.data.dof.use_dof = False
