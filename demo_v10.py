import bpy as b,os,math
from mathutils import Vector
sc=b.context.scene;cam=sc.camera
rig=b.data.objects['Qinghe | Eye controls']
o=b.data.objects['Qinghe HM08'];shapes=o.data.shape_keys
tongue=b.data.objects['Tongue'].data.shape_keys
jaw=b.data.objects['Lower jaw | pivot']
assert b.data.materials['Tongue'].node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value==1
assert not shapes.animation_data.action and not rig.animation_data
assert len([ob for ob in sc.objects if ' tooth ' in ob.name])==28
assert all(k.value==0 for k in list(shapes.key_blocks)[8:])
sc.render.fps=30;sc.frame_start=1;sc.frame_end=300
sc.render.filepath='//V10-demo/frame_'
cam.location=(0,-8,1.105);cam.rotation_euler=(Vector((0,-.55,.877))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=128
controls=['Smile']+[k.name for k in list(shapes.key_blocks)[8:]]
def pose(t,tag,smile=0,squint=0,look=(0,0),tip=(0,0),**d):
 if tag:sc.timeline_markers.new(tag,frame=t)
 d['Smile']=smile
 assert not set(d)-set(controls)
 for name in controls:
  k=shapes.key_blocks[name];k.value=d.get(name,0.);k.keyframe_insert('value',frame=t)
 for param,val in zip(['Squint','Look X','Look Z'],(squint,*look)):
  rig[param]=float(val);rig.keyframe_insert('["'+param+'"]',frame=t)
 for k,v in zip(list(tongue.key_blocks)[1:],tip):
  k.value=v;k.keyframe_insert('value',frame=t)
pose(1,'放松')
pose(12,'',look=(-.042,.012))
pose(32,'浅笑',0,.15,**{'Corner up.L':.73,'Corner up.R':.65,'Cheek lift.L':.55,'Cheek lift.R':.46})
pose(48,'露齿微笑',1,.09,look=(.02,.016))
pose(66,'开怀笑',1,.49,look=(.041,.039),tip=(.14,.03),**{'Jaw open':.31,'Upper lift.L':.13,'Upper lift.R':.11})
pose(79,'',.79,.27,look=(.03,.025),**{'Jaw open':.025})
pose(100,'锁定落点',0,.23,look=(-.199,.084),**{'Press':.35,'Chin raise':.17})
pose(116,'专注',0,.287,look=(-.19,.091),**{'Press':.43,'Chin raise':.22})
pose(130,'发力',0,.54,look=(-.133,.101),**{'Press':.61,'Roll lower':.10,'Stretch.L':.27,'Stretch.R':.26,'Cheek lift.L':.31,'Cheek lift.R':.27})
pose(139,'',0,.43,look=(-.08,.059),**{'Press':.65,'Stretch.L':.35,'Stretch.R':.31})
for i,v in enumerate([1,.84,.62]):
 pose(154+32*i,'喘息 '+str(i+1),0,.1,look=(.014,-.106+.033*i),tip=(.11*v,.06*v),**{'Jaw open':.43*v,'Funnel':.26*v,'Upper lift.L':.16*v,'Upper lift.R':.16*v})
 pose(170+32*i,'呼气',0,.17,look=(.028,-.067+.037*i),**{'Pucker':.26*v,'Funnel':.2,'Jaw open':.11*v})
pose(252,'恢复平静',look=(.149,.043))
pose(272,'会心一笑',.32,.11,look=(.08,.016),**{'Corner up.L':.47,'Corner up.R':.21,'Cheek lift.L':.25,'Dimple.L':.21})
pose(295,'放松')
pose(300,'')
for t in [9,88,144,194,241,287]:
 for off,v in [(-3,0),(-1,.54),(0,1),(1,.98),(4,.17),(6,0)]:
  rig['Blink']=float(v);rig.keyframe_insert('["Blink"]',frame=t+off)
for t in range(1,301):
 sc.frame_set(t)
 val=lambda n:shapes.key_blocks[n].value
 assert abs(val('Blink')-rig['Blink'])<.001
 assert abs(jaw.rotation_euler.x-(.219*val('Jaw open')+.011*val('Smile')))<.001
 assert abs(val('Squint')-rig['Squint']*(1-rig['Blink']))<.001
 assert all(math.isfinite(v.value) for v in shapes.key_blocks)
print('300 frames passed, keys:',len(controls))
sc.frame_set(1)
sc.sync_mode='FRAME_DROP'
b.context.preferences.filepaths.save_version=0
b.ops.wm.save_as_mainfile(filepath=os.path.join(os.path.dirname(__file__),'Qinghe-v10-demo.blend'))

