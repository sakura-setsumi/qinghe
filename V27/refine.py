import bpy as b, numpy as np, sys
from pathlib import Path
from mathutils import Vector,Quaternion
from mathutils.bvhtree import BVHTree
from numpy import sin,cos,pi
root=Path(__file__).resolve().parent
sc=b.context.scene;cam=sc.camera
head=b.data.objects['Qinghe HM08'];K=head.data.shape_keys.key_blocks
ref=K['Reference smile'];rig=b.data.objects['Qinghe | Eye controls']
def xyz(k):
 p=np.empty((len(k.data),3),'f');k.data.foreach_get('co',p.ravel());return p.astype(float)
def G(t,w):return np.exp(-(t/w)**2)
def smooth(t):
 t=np.clip(t,0,1);return t*t*(3-2*t)
demo='--demo' in sys.argv;draft='--draft' in sys.argv
B=xyz(K[0]);x,y,z=B.T;a=abs(x);s=np.sign(x)
def write(key,p):
 assert np.isfinite(p).all()
 key.data.foreach_set('co',np.ascontiguousarray(p,'f').ravel())


def rest():
 p=B.copy()
 for k in list(K)[1:]:
  if k.name.startswith(('V14','V19','V20','V21','V22','V23','V24','V25','V26','Cheek contour','Jaw and chin','Ear |')) and k.value==1 and 'Lid line' not in k.name and 'Aperture' not in k.name and 'Outer lid arc' not in k.name and 'Smile contour' not in k.name:p+=xyz(k)-B
 return p
P=rest();u=abs(P[:,0]);h=P[:,2];d=-P[:,1]

ring=[2321,2318,2357,2315,2312,2309,2256,2255,2261,2264,2267,2270,2273,2276,2279,2282,3691,2285,2288,2291,2296,2299,2302,2305,3693,2308,2327,2324]
from collections import defaultdict
edges=defaultdict(set)
for e in head.data.edges:
 i,j=e.vertices;edges[i].add(j);edges[j].add(i)
def rows(first,count):
 prev=ring;cur=[first]
 for j in ring[1:]:cur.append(next(iter((edges[j]&edges[cur[-1]])-set(prev))))
 for _ in range(count):
  yield cur
  if _==count-1:return
  prev,cur=cur,[next(iter(edges[j]-set(cur)-{i})) for i,j in zip(prev,cur)]
def mirrored(row):
 return np.array([np.argmin(np.sum((B-B[i]*[-1,1,1])**2,axis=1)) for i in row])


def add_shape(obj,delta,label):
 keys=obj.data.shape_keys.key_blocks
 k=obj.shape_key_add(name='V27 | '+label,from_mix=False)
 write(k,xyz(keys[0])+delta);k.value=1
 if label=='Lid line':
  dr=k.driver_add('value').driver
  v=dr.variables.new();v.name='blink';v.type='SINGLE_PROP'
  tg=v.targets[0];tg.id_type='KEY';tg.id=head.data.shape_keys;tg.data_path=K['Blink'].path_from_id('value')
  dr.expression='1-blink'


def bind(obj,label,expr):
 k=obj.data.shape_keys.key_blocks['V27 | '+label]
 dr=k.driver_add('value').driver
 for n,key in [('bl','Blink'),('sm','Reference smile'),('cl','Corner up.L'),('cr','Corner up.R')]:
  v=dr.variables.new();v.name=n;v.type='SINGLE_PROP'
  tg=v.targets[0];tg.id_type='KEY';tg.id=head.data.shape_keys;tg.data_path=K[key].path_from_id('value')
 dr.expression=expr
def make(o,D,label,expr):
 add_shape(o,D,label);bind(o,label,expr)
def lid(p,top):
 X,Y,Z=p.T;t=(abs(X)-.145)/.301
 D=np.zeros_like(p)
 D[:,2]=G(t-.57,.34)*smooth(t/.23)*smooth((1-t)/.21)*np.where(X>0,.020 if not top else .002,.013 if not top else .014)
 D[:,1]=-.15*D[:,2]
 return D
def eyelid(o,D):make(o,D,'Lid sweep','(1-bl)*max(0,1-2.38*sm)')
D=np.zeros_like(B)
for row,i in [(ring,0),*zip(rows(3635,6),range(1,7)),*zip(rows(4379,4),range(-1,-5,-1))]:
 for route in (np.array(row),mirrored(row)):
  for top,idx in ((True,route[:14]),(False,route[14:])):
   weight=[1,.96,.81,.57,.34,.16,.049][i] if i>=0 else [1,1,.86,.45,.06][-i]
   D[idx]=lid(B[idx],top)*weight
eyelid(head,D)
for o in b.data.collections['Brows and lashes'].objects:
 if o.type=='CURVE' and o.name.startswith(('Upper','Lower','Waterline')):
  p=xyz(o.data.shape_keys.key_blocks[0])
  eyelid(o,np.zeros_like(p)+lid(p[:1] if len(p)==9 else p,o.name.startswith('Upper')))
f=smooth((d-.43)/.17)*smooth((.37-u)/.136)*smooth((h-.04)/.117)*smooth((.48-h)/.105)
D=np.zeros_like(B)
D[:,2]=-f*(.011+.012*G(h-.348,.044)+.006*G(h-.215,.048)+.006*G(u,.042)*G(h-.35,.04))*G(u,.208)
D[:,1]=f*.005*G(h-.33,.066)
make(head,D,'Rest lip arc','max(0,1-2.38*sm)*(1-min(1,cl+cr))')
D=np.zeros_like(B)
w=f*G(u-.215,.115)*G(h-.317,.121)
D[:,0]=s*.046*w;D[:,1]=.031*w;D[:,2]=.006*w-.009*f*G(h-.225,.06)*G(u,.155)
make(head,D,'Smile reach','min(1,cl+cr)')
D=np.zeros_like(B)
D[:,2]=-.009*G(h-.521,.048)*G(u-.073,.057)*smooth((d-.54)/.105)
add_shape(head,D,'Nostril arch')
D=np.zeros_like(B)
w=smooth((u-.30)/.18)*G(h-.395,.245)*smooth((.76-h)/.19)*smooth((d-.08)/.22)
D[:,0]=s*.009*w
add_shape(head,D,'Cheek softness')
b.context.view_layer.update()
sc.render.filepath='//V27-demo/frame_' if demo else '//V27-main/frame_'
b.ops.wm.save_as_mainfile(filepath=str(root/('Qinghe-v27-demo.blend' if demo else 'Qinghe-v27.blend')),compress=True)

