import bpy as b
from mathutils import Vector,Quaternion
sc=b.context.scene
cam=sc.camera
cam.location=(3.5,-7,1.09)
cam.rotation_euler=((Vector((0,-.35,1.018))-cam.location).to_track_quat('-Z','Y')@Quaternion((0,0,1),-.337)).to_euler()
cam.data.type='PERSP'
cam.data.lens=121
sc.render.resolution_x=600
sc.render.resolution_y=706
sc.cycles.samples=10
sc.render.filepath='//v4-portrait.png'
b.ops.render.render(write_still=True)
