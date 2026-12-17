import bpy as b, sys
from pathlib import Path
from mathutils import Vector,Quaternion
from math import sin,cos
root=Path(__file__).parent
sc=b.context.scene
K=b.data.objects['Qinghe HM08'].data.shape_keys.key_blocks
rig=b.data.objects['Qinghe | Eye controls']
sc.camera=cam=b.data.objects['Camera']
draft='--draft' in sys.argv
pref=b.context.preferences.addons['cycles'].preferences
pref.compute_device_type='OPTIX'
pref.refresh_devices()
for d in pref.devices:d.use=d.type=='OPTIX'
if any(d.use for d in pref.devices):sc.cycles.device='GPU'

sc.render.use_persistent_data=True

sc.render.resolution_x=640;sc.render.resolution_y=800
sc.render.resolution_percentage=65 if draft else 100
sc.cycles.samples=7 if draft else 22
tag='soft'
world=sc.world.node_tree
bg=world.nodes['Background']
mix=world.nodes.new('ShaderNodeMixRGB')
world.links.new(world.nodes.new('ShaderNodeLightPath').outputs[0],mix.inputs[0])
world.links.new(mix.outputs[0],bg.inputs[0])
def lighting(ambient,background,*settings):
 mix.inputs[1].default_value=(*ambient,1);mix.inputs[2].default_value=(*background,1)
 for name,(pos,color,power,size) in zip(['Area','Area.001','Area.002'],settings):
  o=b.data.objects[name];o.location=pos
  o.rotation_euler=(Vector((0,-.4,1))-o.location).to_track_quat('-Z','Y').to_euler()
  o.data.color=color;o.data.energy=power;o.data.size=size
def view(label,yaw,roll,tilt,lens,sx,sy,look,pitch,smile,squint,corner):
 center=Vector((0,-.625,.954))
 cam.location=center+9.5*Vector((sin(yaw)*cos(tilt),-cos(yaw)*cos(tilt),sin(tilt)))
 cam.rotation_euler=((center-cam.location).to_track_quat('-Z','Y')@Quaternion((0,0,1),roll)).to_euler()
 cam.data.lens=lens;cam.data.shift_x=sx;cam.data.shift_y=sy
 K['Reference smile'].value=smile
 for side in ['L','R']:K['Corner up.'+side].value=corner
 rig['Look X']=float(look);rig['Look Z']=float(pitch);rig['Squint']=float(squint);rig.update_tag()
 sc.render.filepath=str(root/(tag+'-'+label+'.png'))
 b.ops.render.render(write_still=True)
if True:
 lighting((.055,.069,.086),(.36,.30,.25),
  ((5.3,-3.7,2.1),(1.,.94,.80),372,6.4),((-3,-3.5,1.75),(.58,.78,1),94,5.5),((2.8,3.9,3.7),(1,.68,.45),1240,1.9))
 view('01',.442,-.184,-.032,121,.009,.073,.38,.02,.42,0,0)
 lighting((.18,.22,.30),(.16,.34,.51),
  ((4,-4.5,4.5),(1.,.88,.78),1080,3.1),((-2,-4,1.1),(.72,.78,1),152,5.6),((3.4,2,3.6),(1,.92,.88),220,2.3))
 view('02',.722,.425,.014,125,-.077,-.041,.49,.036,.00,.045,.53)
 lighting((.077,.081,.12),(.42,.36,.29),
  ((.65,-3.8,.83),(.62,.73,1),318,4.3),((-3.5,-1.9,2),(.45,.58,1),105,4.2),((.2,1,4),(1,.86,.66),155,3.5))
 view('03',.01,.016,.02,117,-.008,.029,.51,.074,.0,.0,0)



