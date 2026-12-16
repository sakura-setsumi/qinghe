import random
import bpy as b, numpy as np, os,sys
from mathutils import Vector
root=os.path.dirname(os.path.abspath(__file__))
sc=b.context.scene
cam=sc.camera
o=b.data.objects['Qinghe HM08']
key=o.data.shape_keys.key_blocks['Smile']
targets=[p for p in sc.objects if p.name.startswith('Gaze')]
base=o.data.shape_keys.key_blocks['Basis']
P=np.array([p.co[:] for p in base.data])
from math import sin,cos,pi
sc=b.context.scene
root=os.path.dirname(os.path.abspath(__file__))
def src(file):return os.path.join(root,'mh',file)
groups={};vs=[];uv=[]
for row in open(src('base.obj')):
 a=row.split()
 if not a:continue
 if a[0]=='v':vs.append(list(map(float,a[1:])))
 elif a[0]=='vt':uv.append(list(map(float,a[1:3])))
 elif a[0]=='g':g=groups.setdefault(a[1],[])
 elif a[0]=='f':g.append([tuple(int(j)-1 for j in s.split('/')[:2]) for s in a[1:]])
V=np.array(vs)
for name,weight in [('asian',.87),('caucasian',.13)]:
 a=np.loadtxt(src(name+'-female-young.target'));V[a[:,0].astype(int)]+=weight*a[:,1:]
F=np.array(groups['body'])[:,:,0]
I=np.unique(F)
random.seed(47)
def mat(name,c,r=.5):
 m=b.data.materials.new(name);m.use_nodes=True
 p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*c,1);p.inputs['Roughness'].default_value=r
 return m
def mesh(n,v,f,m):
 d=b.data.meshes.new(n);d.from_pydata(v,[],f);d.update();o=b.data.objects.new(n,d);sc.collection.objects.link(o);d.materials.append(m)
 for p in d.polygons:p.use_smooth=True
 return o
def grid(n,a,m,loop=False):
 h,w,_=a.shape
 return mesh(n,a.reshape(-1,3).tolist(),[(i*w+j,i*w+(j+1)%w,(i+1)*w+(j+1)%w,(i+1)*w+j) for i in range(h-1) for j in range(w if loop else w-1)],m)
def ball(n,pos,size,m):
 b.ops.mesh.primitive_uv_sphere_add(segments=40,ring_count=24,location=pos);o=b.context.object;o.name=n;o.scale=size;o.data.materials.append(m)
 for p in o.data.polygons:p.use_smooth=True
 return o
def line(n,pts,r,m):
 d=b.data.curves.new(n,'CURVE');d.dimensions='3D';d.bevel_depth=1;d.bevel_resolution=2;d.resolution_u=4
 s=d.splines.new('POLY');s.points.add(len(pts)-1)
 for p,v,w in zip(s.points,pts,np.broadcast_to(r,len(pts))):p.co=(*v,1);p.radius=float(w)
 o=b.data.objects.new(n,d);sc.collection.objects.link(o);d.materials.append(m);return o
def spline(data,t):
 a=np.array(data);u=t*(len(a)-1);i=np.minimum(u.astype(int),len(a)-2);v=(u-i)[...,None];a=np.vstack([a[0],a,a[-1]]);p,q,r,s=[a[i+j] for j in range(4)]
 return q+.5*v*(r-p+v*(2*p-5*q+4*r-s+v*(3*(q-r)+s-p)))

def G(x,r):return np.exp(-(x/r)**2)
def smooth(x):
 x=np.clip(x,0,1);return x*x*(3-2*x)

ids=np.unique(F[(V[F,1]>4.93-.539).all(axis=1)])
assert len(ids)==len(P)
S=np.array([p.co[:] for p in key.data])
X,H,D=V[ids].T
A=np.abs(X)
def pairs(order):
 left=np.array([np.argmin(np.linalg.norm(V[ids]-V[n]*[-1,1,1],axis=1)) for n in order])
 return [left,np.searchsorted(ids,order)]

rig=b.data.objects['Qinghe | Eye controls']
keys=o.data.shape_keys
x,y,z=P.T
a=abs(x);f=smooth((D-1.03)/.155)
def point(i):return np.searchsorted(ids,i)

from collections import defaultdict
edges=defaultdict(set)
for face in o.data.polygons:
 for i,j in face.edge_keys:edges[i].add(j);edges[j].add(i)
def both(row):return np.unique(pairs(row))
upperRow=both([537,7282,7283,7276,7277,11961,7278,7270,7269,7273,10398,7271])
lowerRow=both([540,7279,7280,7281,7275,7274,10377,7272])
rim=set(upperRow)|set(lowerRow)
stack=[point(554)];pocket=set()
while stack:
 i=stack.pop()
 if i in pocket or i in rim:continue
 pocket.add(i)
 stack.extend(edges[i]-pocket)
print('Mouth interior',len(pocket))

assert len(pocket)==380 and all(len(edges[i]&rim)==2 for i in rim)
inside=np.zeros(len(P));inside[list(pocket)]=1
def surf(m):return m.node_tree.nodes.get('Principled BSDF')
def shade(name,rgb,r,sss=.06):
 m=mat(name,rgb,r);m.diffuse_color=(*rgb,1)
 surf(m).inputs['Subsurface Weight'].default_value=sss;surf(m).inputs['Subsurface Scale'].default_value=.014
 return m
def assign(block,coords):block.data.foreach_set('co',np.ascontiguousarray(coords,'f').ravel())
def xyz(u=0,v=0,w=0):return np.column_stack(np.broadcast_arrays(u,v,w,x)[:3])
def shape(name,offset):
 k=o.shape_key_add(name=name,from_mix=False);assign(k,B+offset);k.value=0
 return k
# Inner mucosa, vermilion, relaxed lip seal and philtral ridges.
skin=o.data.materials[0]
cavity=shade('Oral mucosa',(.104,.010,.017),.51)
o.data.materials.append(cavity)
for poly in o.data.polygons:
 if any(i in pocket for i in poly.vertices):poly.material_index=len(o.data.materials)-1
d=H-np.interp(A,[0,.055,.099,.125,.15,.184,.205],[5.2949,5.2978,5.29964,5.2978,5.2964,5.297,5.297])
U=(d>0).astype(float);U[upperRow]=1;U[lowerRow]=0
L=1-U
side=np.sign(x)
front=f*(1-inside)
corner=front*G(a-.217,.060)*G(z-.365,.064)
lips=front*G(a,.204)*G(d,.094)
cup=front*G(z-.422,.04)*G(a,.145)
chin=front*G(z-.162,.124)*G(a,.206)
cheek=front*G(a-.361,.15)*G(z-.695,.159)
C=P.copy()
C[:,1]+=front*(.009*G(a,.12)*G(z-.419,.046)-.008*G(a-.05,.023)*G(z-.448,.052)+.0025*G(a,.025)*G(z-.452,.055))
C[:,1]+=-.008*lips*G(d+.038,.034)+.005*corner-.004*front*G(a-.27,.046)*G(z-.391,.076)
C[:,2]+=cup*(.004*G(a-.057,.024)-.004*G(a,.026))-.006*G(a,.14)*G(d+.066,.028)*front+.004*corner
# Shape the seam with a shallow cupid's bow and a compact, rounded commissure.
for i in list(rim):
 target=.354+.011*(a[i]/.21)**2+.004*G(a[i]-.068,.043)
 C[i,2]=.45*C[i,2]+.55*(target+(.0006 if U[i] else -.0006))
C[:,2]-=.0035*G(d,.016)*G(a,.033)*front
B=C
for k in keys.key_blocks:
 old=np.array([q.co[:] for q in k.data])
 assign(k,old+B-P)
# Preserve V9 eye motion. Replace mouth pull with a cheek-supported asymmetric smile.
asym=1+.065*np.tanh(x/.092)
pull=front*G(a-.213,.107)*G(z-.367,.101)
pad=front*G(a-.312,.14)*G(z-.522,.158)
fold=front*G(a-(.245-.58*(z-.385)),.039)*G(z-.43,.112)
spread=smooth((.229-a)/.184)*front*G(d,.118)
lift=front*G(a-.216,.11)*G(z-.39,.167)
delta=S-P
support=xyz(side*(.013*pull+.007*pad),.017*pull-.013*pad+.003*fold,.028*pull+.019*pad+.006*lift)
support*=asym[:,None]
soft=front*G(a-.368,.178)*G(z-.666,.166)
newSmile=support+xyz(side*.006*soft,-.018*soft,.03*soft)
newSmile+=xyz(.004*side*lips,.009*lips,.016*spread*U-.020*spread*L+.006*lips*G(d-.044,.038))
newSmile+=xyz(0,.003*chin,-.004*chin)
blend=smooth((z-.57)/.227)
newSmile=(1-blend[:,None])*newSmile+blend[:,None]*delta
newSmile+=xyz(0,-.003*cheek,.006*cheek)
newSmile[list(pocket)]=delta[list(pocket)]
assign(key,B+newSmile)
# Additional controls are relative to the same Basis. Prevent a step at the corners.
left=smooth(.5+x/.115)
upper=U*G(d,.104)*front*G(a,.191)
lower=L*G(d,.109)*front*G(a,.199)
lipBand=front*G(d,.108)*G(a,.205)
for tag,m in [('L',left),('R',1-left)]:
 shape('Corner up.'+tag,(support+xyz(.009*side*cheek,-.012*cheek,.021*cheek))*m[:,None])
 shape('Corner down.'+tag,xyz(.007*side*pull,-.004*pull,-.041*pull-.012*pad)*m[:,None])
 shape('Stretch.'+tag,xyz(.033*side*pull,.016*pull,.003*pull)*m[:,None])
 shape('Dimple.'+tag,xyz(.009*side*corner,.018*corner-.006*pad,.009*corner)*m[:,None])
 shape('Cheek lift.'+tag,xyz(.009*side*cheek,-.017*cheek,.03*cheek+.012*pad)*m[:,None])
 shape('Cheek puff.'+tag,xyz(.042*side*pad,-.05*pad,.005*pad)*m[:,None])
 shape('Upper lift.'+tag,xyz(0,-.004*upper,.037*upper+.008*cup)*m[:,None])
 shape('Lower drop.'+tag,xyz(0,.012*lower,-.044*lower-.008*chin)*m[:,None])
shape('Pucker',xyz(-side*.036*pull,-.038*lipBand,.007*lipBand*(L-U)))
shape('Funnel',xyz(-side*.047*pull,-.029*lips,.018*upper-.021*lower))
shape('Press',xyz(0,.014*lipBand,-.28*(z-.355)*lipBand))
shape('Roll upper',xyz(0,.03*upper,-.013*upper))
shape('Roll lower',xyz(0,.029*lower,.017*lower))
shape('Chin raise',xyz(0,-.014*chin,.024*chin+.014*lower))
shape('Mouth left',xyz(.032*lipBand,0,0))
shape('Mouth right',xyz(-.032*lipBand,0,0))
# Jaw swivels at the mandibular hinge. The lower row and floor of the mouth follow it.
hinge=np.array([0.,.011,.629])
jaw=smooth((.437-z)/.246)*smooth((-.062-y)/.383)
jaw=np.maximum(jaw,L*smooth((.231-a)/.115)*G(d,.135)*front)
jaw=(1-inside)*jaw+inside*smooth((.41-z)/.108)
jaw*=1-U*G(d,.102)*front
jaw[lowerRow]=smooth((.228-a[lowerRow])/.138)
jaw[upperRow]=0
angle=.219
R=np.array([[1,0,0],[0,cos(angle),-sin(angle)],[0,sin(angle),cos(angle)]])
opening=((B-hinge)@R.T+hinge-B)*jaw[:,None]
opening+=xyz(-side*.009*pull,0,-.036*pull-.010*corner)
shape('Jaw open',opening)
shape('Jaw side',xyz(.034*jaw,0,0)).slider_min=-1
shape('Jaw forward',xyz(0,-.023*jaw,0))


# Lip colour gradient and vertical microgrooves confined to the lip mask.
def attr(name):return np.array([v.color[:] for v in o.data.color_attributes[name].data])
def put(name,v):o.data.color_attributes[name].data.foreach_set('color',np.ascontiguousarray(v,'f').ravel())
tone=attr('Tone');mask=attr('Detail')
width=np.sqrt(np.maximum(0,1-(a/.218)**2))*np.where(U,.076+.014*G(a-.066,.039),.076)
lipmask=front*smooth((width-abs(d)+.018)/.036)*smooth((.229-a)/.033)
def paint(w,c):
 u=np.clip(w,0,1)[:,None];tone[:,:3]=tone[:,:3]*(1-u)+u*np.array(c)
paint(.62*lipmask,[.519,.091,.081])
paint(.58*lipmask*G(d-.025,.04),[.348,.047,.044])
paint(.32*lipmask*G(d+.048,.028),[.71,.149,.127])
paint(.81*lipmask*G(d,.012),[.148,.015,.018])
paint(.22*corner,[.53,.168,.153])
mask[:,2]=lipmask
mask[:,0]=np.maximum(mask[:,0],lipmask*(.442+.175*L*G(d+.036,.021)))
put('Tone',tone);put('Detail',mask)
nt=skin.node_tree;link=nt.links.new;bs=surf(skin)
def node(kind,x,y):
 n=nt.nodes.new('ShaderNode'+kind);n.location=(x,y);return n
stretch=node('VectorMath',-1300,-1090);stretch.operation='MULTIPLY';stretch.inputs[1].default_value=(1,.15,.19)
link(nt.nodes.get('Texture Coordinate').outputs['Generated'],stretch.inputs[0])
noise=node('TexNoise',-1050,-1100);noise.inputs['Scale'].default_value=158;noise.inputs['Detail'].default_value=2.3;noise.inputs['Distortion'].default_value=.31
link(stretch.outputs[0],noise.inputs[0])
amt=node('Math',-580,-998);amt.operation='MULTIPLY';amt.inputs[1].default_value=.31
link(nt.nodes.get('Separate Color').outputs[2],amt.inputs[0])
bump=node('Bump',60,-986);bump.inputs['Distance'].default_value=.0034
link(amt.outputs[0],bump.inputs['Strength']);link(noise.outputs[0],bump.inputs['Height']);link(nt.nodes['Bump'].outputs[0],bump.inputs['Normal']);link(bump.outputs[0],bs.inputs['Normal'])
# Separate dental arches: seven crowns per quadrant, no third molars.
for ob in list(sc.objects):
 if ob.name.startswith('Enamel '):b.data.objects.remove(ob,do_unlink=True)
mouthCol=b.data.collections.new('V10 | Mouth');sc.collection.children.link(mouthCol)
def putOral(ob,parent=None):
 mouthCol.objects.link(ob);sc.collection.objects.unlink(ob)
 if parent:ob.parent=parent;ob.location-=Vector(hinge)
 return ob
mandible=b.data.objects.new('Lower jaw | pivot',None);mouthCol.objects.link(mandible)
mandible.empty_display_size=.025;mandible.location=hinge
def driven(channel,formula,props):
 dr=channel.driver;dr.type='SCRIPTED';dr.expression=formula
 for var,name in props.items():
  v=dr.variables.new();v.name=var;v.type='SINGLE_PROP';t=v.targets[0];t.id_type='KEY';t.id=keys;t.data_path='key_blocks["'+name+'"].value'
driven(mandible.driver_add('rotation_euler',0),'.219*j+.011*s',{'j':'Jaw open','s':'Smile'})
driven(mandible.driver_add('location',0),'.034*x',{'x':'Jaw side'})
driven(mandible.driver_add('location',1),'.011-.023*y',{'y':'Jaw forward'})
enamel=shade('Ivory | translucent enamel',(.616,.525,.43),.322,.122)
gingiva=shade('Gums',(.324,.057,.054),.427)
tongueMat=shade('Tongue',(.387,.074,.084),.485,.107)
# Low ambient fill for the mouth interior in the studio lighting rig.
for m,rgb in [(cavity,(.010,.0014,.0017)),(tongueMat,(.055,.009,.011)),(gingiva,(.029,.004,.005))]:
 surf(m).inputs['Emission Color'].default_value=(*rgb,1)
 surf(m).inputs['Emission Strength'].default_value=1.
def power(x,k):return np.sign(x)*abs(x)**k
def arch(t,lower):
 return (.314-.023*lower)*np.sin(t),(-.656+.036*lower)+.529*(1-np.cos(t))
for bottom in [0,1]:
 parent=mandible if bottom else None
 sign=1-2*bottom
 angles=[0,.253,.475,.672,.855,1.04,1.258,1.485] if not bottom else [0,.203,.413,.625,.823,1.03,1.252,1.476]
 for s in (-1,1):
  for j in range(7):
   t,v=np.meshgrid(np.linspace(0,2*pi,32,endpoint=False),np.linspace(-pi/2,pi/2,19))
   mid=(angles[j]+angles[j+1])*.5
   radius=(angles[j+1]-angles[j])*.5
   phi=s*mid+radius*power(np.cos(t),.53)*power(np.cos(v),.51)*1.001
   X,Y=arch(phi,bottom)
   depth=(.026+.005*j)*power(np.sin(t),.52)*power(np.cos(v),.57)
   X-=depth*np.sin(phi);Y+=depth*np.cos(phi)
   edgeZ=([.354,.362,.374,.381,.381,.38,.376] if not bottom else [.337,.337,.341,.345,.347,.351,.35])[j]
   size=[.048,.043,.046,.04,.038,.037,.036][j]-.005*bottom
   Z=edgeZ+sign*(size+size*power(np.sin(v),.52)+.0028*s*np.cos(t)+.0013*cos(4*j+s))
   putOral(grid(('Lower' if bottom else 'Upper')+' tooth %s %d'%('L' if s>0 else 'R',j+1),np.stack([X,Y,Z],-1),enamel,True),parent)
  t,phi=np.meshgrid(np.linspace(0,2*pi,36,endpoint=False),np.linspace(0,s*1.48,154))
  X,Y=arch(phi,bottom)
  X+=np.sin(phi)*.039*np.cos(t);Y-=np.cos(phi)*.039*np.cos(t)
  Z=(.476 if not bottom else .233)+.049*np.sin(t)+.005*np.cos(phi*29)
  putOral(grid('Gingiva',np.stack([X,Y,Z],-1)[::-s],gingiva,True),parent)
# Tongue at rest, a lifted tip and independent tip travel.
t,v=np.meshgrid(np.linspace(0,2*pi,54,endpoint=False),np.linspace(-pi/2,pi/2,35))
X=.207*np.cos(t)*power(np.cos(v),.66)*(1+.14*np.sin(v));Y=-.335+.237*np.sin(v)
Z=.275+.071*np.sin(t)*np.cos(v)-.008*G(X,.023)*smooth(np.sin(t))
tongue=putOral(grid('Tongue',np.stack([X,Y,Z],-1)[::-1],tongueMat,True),mandible)
tongue.shape_key_add(name='Basis')
for name,offset in [('Tip up',[0,-.004,.064]),('Tip forward',[0,-.046,.008])]:
 k=tongue.shape_key_add(name=name,from_mix=False);k.value=0
 for p in k.data:p.co+=Vector(offset)*float(smooth((-.30-p.co.y)/.24))
print('Face controls:',len(keys.key_blocks),'oral objects',len(mouthCol.objects))

b.context.preferences.filepaths.save_version=0
preview='--draft' in sys.argv
sc.render.resolution_percentage=64 if preview else 100
sc.cycles.samples=4 if preview else 8
def render(name):
 sc.render.filepath=os.path.join(root,('draft10-' if preview else 'v10-')+name+'.png')
 b.ops.render.render(write_still=True)
b.ops.object.select_all(action='DESELECT');o.select_set(True);b.context.view_layer.objects.active=o;o.active_shape_key_index=1
for k in list(keys.key_blocks)[8:]:k.value=0
key.value=1
b.context.view_layer.update()
if not preview:
 sc.render.filepath=os.path.join(root,'v10-portrait.png')
 b.ops.wm.save_as_mainfile(filepath=os.path.join(root,'Qinghe-v10.blend'))
render('portrait')
rig['Look X']=0.;rig['Look Z']=0.;rig.update_tag()
cam.location=(0,-8,1.105);cam.rotation_euler=(Vector((0,-.55,.86))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=128
def pose(name,smile=0,squint=0,**values):
 for k in list(keys.key_blocks)[8:]:k.value=values.get(k.name,0)
 key.value=smile;rig['Squint']=float(squint);rig.update_tag()
 render(name)
pose('relaxed')
pose('laugh',1,.49,**{'Jaw open':.31,'Upper lift.L':.13,'Upper lift.R':.11})
pose('breath',0,.1,**{'Jaw open':.43,'Funnel':.26,'Upper lift.L':.16,'Upper lift.R':.16})
pose('soft',0,.15,**{'Corner up.L':.73,'Corner up.R':.65,'Cheek lift.L':.55,'Cheek lift.R':.46})

if not preview:
 cam.location=(-5.9,-5,1.24);cam.rotation_euler=(Vector((0,-.17,.91))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=100
 pose('side',1,.21)

