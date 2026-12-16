import bpy as b,numpy as np,os,sys,time,math
from mathutils import Vector
from pathlib import Path
root=Path(__file__).resolve().parent
sc=b.context.scene;cam=sc.camera
head=b.data.objects['Qinghe HM08'];keys=head.data.shape_keys
rig=b.data.objects['Qinghe | Eye controls']
me=head.data

from bpy_extras.mesh_utils import mesh_linked_uv_islands
from mathutils.bvhtree import BVHTree
import struct,zlib
out=root/'Skin-V11';out.mkdir(exist_ok=True)
N=4096;pad=16;tile=192
# Remap only UVs. The original HM08 map remains unchanged.
uvname='Qinghe_Head_4K'
def read(src,attr,width,dtype=np.float32):
 a=np.empty((len(src),width),dtype=dtype);src.foreach_get(attr,a.ravel());return a
def unwrap():
 uv=read(me.uv_layers['HM08'].data,'uv',2);dest=uv.copy()
 boxes=[(.01,.193,.99,.99),(.32,.012,.54,.177),(.012,.012,.15,.177),(.164,.012,.302,.177),(.556,.012,.988,.177)]
 islands=sorted(mesh_linked_uv_islands(me),key=len,reverse=True)
 assert len(islands)==5
 for k,(island,(l,d,r,t)) in enumerate(zip(islands,boxes)):
  idx=np.concatenate([list(me.polygons[i].loop_indices) for i in island]);p=uv[idx]
  w=(p-p.min(0))/np.ptp(p,axis=0)
  if k==0:
   # In HM08 v runs left to right across the face, u from scalp to chin.
   delta=p[:,1]-.483168
   w[:,0]=.5+np.sign(delta)*np.interp(abs(delta),[0,.141,.186,.25,.335],[0,.333,.411,.463,.5])
   w[:,1]=1-(p[:,0]-p[:,0].min())/np.ptp(p[:,0])
  dest[idx]=np.array([l,d])+w*np.array([r-l,t-d])
 if not me.uv_layers.get(uvname):me.uv_layers.new(name=uvname)
 me.uv_layers[uvname].data.foreach_set('uv',dest.ravel())
 me.uv_layers.active=me.uv_layers[uvname];me.uv_layers.active.active_render=True
unwrap()

preview='--draft' in sys.argv
demo='--demo' in sys.argv
sc.render.use_persistent_data=True
skin=me.materials[0]
skin.name='Qinghe | V11 skin'
nt=skin.node_tree;nt.nodes.clear();links=nt.links
def node(kind,x,y,name):
 n=nt.nodes.new('ShaderNode'+kind);n.location=(x,y);n.name=n.label=name;return n
def connect(a,i,b,j):links.new(a.outputs[i],b.inputs[j])
uv=node('UVMap',-1300,75,'Face UV');uv.uv_map=uvname
def tex(name,y):
 im=b.data.images.load(str(out/(name+'.png')),check_existing=True)
 im.colorspace_settings.name='sRGB' if name=='BaseColor' else 'Non-Color'
 assert list(im.size)==[4096,4096]
 if not preview:im.pack()
 n=node('TexImage',-1010,y,name);n.image=im;n.width=225
 connect(uv,0,n,0);return n
albedo=tex('BaseColor',930);ao=tex('AO',600);rough=tex('Roughness',279);sss=tex('Subsurface',-40);nm=tex('Normal',-360);micro=tex('MicroNormal',-695)
diff=node('MixRGB',-526,813,'Soft occlusion');diff.blend_type='MULTIPLY';diff.inputs[0].default_value=.24
connect(albedo,0,diff,1);connect(ao,0,diff,2)
norm=node('MixRGB',-550,-471,'Layer microdetail');norm.blend_type='OVERLAY';norm.inputs[0].default_value=.76
connect(nm,0,norm,1);connect(micro,0,norm,2)
tangent=node('NormalMap',-243,-476,'Tangent normals');tangent.uv_map=uvname;tangent.inputs[0].default_value=1.06
connect(norm,0,tangent,'Color')
weight=node('Math',-484,-38,'Skin diffusion');weight.operation='MULTIPLY';weight.inputs[1].default_value=.35
connect(sss,0,weight,0)
bs=node('BsdfPrincipled',121,720,'Skin surface');bs.width=278
connect(diff,0,bs,'Base Color');connect(rough,0,bs,'Roughness');connect(weight,0,bs,'Subsurface Weight');connect(tangent,0,bs,'Normal')
bs.inputs['Subsurface Scale'].default_value=.023
bs.inputs['Subsurface Radius'].default_value=(1.,.45,.24)
bs.inputs['Specular IOR Level'].default_value=.37
bs.inputs['Coat Weight'].default_value=.026
bs.inputs['Coat Roughness'].default_value=.38
dest=node('OutputMaterial',560,720,'Skin output');connect(bs,0,dest,'Surface')
nt.nodes.active=albedo
b.context.preferences.filepaths.save_version=0
if demo:
 sc.render.filepath='//V11-demo/frame_'
 b.ops.wm.save_as_mainfile(filepath=str(root/'Qinghe-v11-demo.blend'))
 sys.exit(0)
sc.render.resolution_percentage=78 if preview else 100
sc.cycles.samples=5 if preview else 12
def render(name):
 sc.render.filepath=str(root/(('draft11-' if preview else 'v11-')+name+'.png'))
 b.ops.render.render(write_still=True)
if not preview:
 sc.render.filepath=str(root/'v11-portrait.png')
 b.ops.wm.save_as_mainfile(filepath=str(root/'Qinghe-v11.blend'))
render('portrait')
rig['Look X']=0.;rig['Look Z']=0.;rig.update_tag()
keys.key_blocks['Smile'].value=0
cam.location=(0,-8,1.105);cam.rotation_euler=(Vector((0,-.55,.86))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=128
render('relaxed')
if not preview:
 cam.data.lens=221
 cam.rotation_euler=(Vector((.162,-.6,.775))-cam.location).to_track_quat('-Z','Y').to_euler()
 sc.cycles.samples=16
 render('detail')
 cam.location=(3.5,-7,1.09)
 from mathutils import Quaternion
 cam.rotation_euler=((Vector((0,-.35,1.018))-cam.location).to_track_quat('-Z','Y')@Quaternion((0,0,1),-.337)).to_euler()
 cam.data.lens=121;sc.cycles.samples=12
 rig['Look X']=.342;rig['Look Z']=.018;rig.update_tag();keys.key_blocks['Smile'].value=1
 for name,color,energy in [('Area',(1,.57,.356),443),('Area.001',(1,.56,.41),55),('Area.002',(1,.453,.203),520)]:
  data=b.data.objects[name].data;data.color=color;data.energy=energy
 b.data.objects['Area'].location=(-4.2,-2.3,3.14)
 b.data.objects['Area'].rotation_euler=(Vector((0,0,1))-b.data.objects['Area'].location).to_track_quat('-Z','Y').to_euler()
 sc.world.color=(.125,.067,.045)
 render('warm')

