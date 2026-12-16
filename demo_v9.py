import bpy as b,os,math
from mathutils import Vector
sc=b.context.scene;cam=sc.camera
rig=b.data.objects['Qinghe | Eye controls']
o=b.data.objects['Qinghe HM08'];shapes=o.data.shape_keys
key=shapes.key_blocks['Smile']
assert not shapes.animation_data.action and not rig.animation_data
sc.render.fps=30;sc.frame_start=1;sc.frame_end=150
cam.location=(0,-8,1.105);cam.rotation_euler=(Vector((0,-.55,.95))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=135
def frame(prop,points):
 for t,value in points:
  rig[prop]=float(value);rig.keyframe_insert(data_path='["'+prop+'"]',frame=t)
frame('Blink',[(1,0),(13,0),(15,.57),(16,1),(17,1),(19,.46),(23,0),(72,0),(74,.68),(75,1),(76,1),(78,.43),(82,0),(128,0),(130,1),(131,1),(134,.29),(138,0),(150,0)])
frame('Look X',[(1,0),(20,0),(24,-.326),(36,-.317),(41,.303),(54,.291),(59,.014),(70,.01),(80,-.036),(89,-.03),(93,0),(150,0)])
frame('Look Z',[(1,0),(20,0),(25,.039),(37,.041),(41,.013),(53,.018),(59,.161),(70,.15),(78,-.158),(89,-.149),(93,0),(150,0)])
frame('Squint',[(1,0),(95,0),(110,.52),(120,.49),(134,0),(150,0)])
for t,v in [(1,0),(89,0),(109,1),(119,.956),(139,0),(150,0)]:
 key.value=v;key.keyframe_insert(data_path='value',frame=t)
for i,n in [(1,'放松'),(13,'眨眼'),(24,'向左看'),(41,'向右看'),(59,'抬眼'),(80,'垂眼'),(110,'微笑眯眼'),(130,'闭眼'),(139,'放松')]:sc.timeline_markers.new(n,frame=i)
# Verify evaluated drivers on the original file after loading.
for t in [1,15,16,24,41,59,80,110,130,150]:
 sc.frame_set(t)
 assert abs(shapes.key_blocks['Blink'].value-rig['Blink'])<.0001
 assert abs(shapes.key_blocks['Squint'].value-rig['Squint']*(1-rig['Blink']))<.0001
 assert abs(b.data.objects['Gaze'].rotation_euler.z-rig['Look X']-.034)<.0001
 assert abs(b.data.objects['Gaze.001'].rotation_euler.x+rig['Look Z'])<.0001
 for ob in b.data.collections['Brows and lashes'].objects:
  if ob.type=='CURVE':
   assert abs(ob.data.shape_keys.key_blocks['Blink'].value-rig['Blink'])<.0001
 print(t,round(rig['Blink'],3),round(rig['Look X'],3),round(rig['Look Z'],3),round(rig['Squint'],2))
sc.frame_set(1)
sc.render.filepath='//V9-demo/frame_'
b.context.preferences.filepaths.save_version=0
b.ops.wm.save_as_mainfile(filepath=os.path.join(os.path.dirname(__file__),'Qinghe-v9-demo.blend'))

