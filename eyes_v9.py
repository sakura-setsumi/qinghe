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
upper=pairs([6847,6886,6844,6841,6838,6785,6784,6790,6793,6796,6799,6802,6805])
lower=pairs([6853,6856,6837,6834,6831,6828,6825,6820,6817,6814,6811,6808])
def resample(P,u):
 p=spline(P,np.linspace(0,1,161))
 length=np.cumsum(np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1)])
 return np.stack([np.interp(u,length/length[-1],q) for q in p.T],1)


# Walk the concentric HM08 lid rings. No changes to contour, mouth or hair.
from mathutils.bvhtree import BVHTree
from collections import defaultdict
neighbors=defaultdict(set)
for face in F:
 for i,j in zip(face,np.roll(face,-1)):
  neighbors[i].add(j);neighbors[j].add(i)
ring=[6850,6847,6886,6844,6841,6838,6785,6784,6790,6793,6796,6799,6802,6805,6808,6811,11693,6814,6817,6820,6825,6828,6831,6834,11695,6837,6856,6853]
def walk(index,first,steps):
 a=ring
 b=[first]
 for v in a[1:]:
  b.append(next(iter((neighbors[v]&neighbors[b[-1]])-set(a))))
 result=[a,b]
 for j in range(steps):
  c=[]
  for u,v in zip(a,b):
   choices=neighbors[v]-set(b)-{u}
   if len(choices)!=1:return result
   c.append(next(iter(choices)))
  result.append(c);a,b=b,c
 return result
outer=walk(0,11487,6);inner=walk(0,13365,5)


# Central controls. Smile stays on the original face shape key.
rig=b.data.objects.new('Qinghe | Eye controls',None)
sc.collection.objects.link(rig);rig.empty_display_type='CIRCLE';rig.empty_display_size=.14
rig.location=(0,-1.05,1.52);rig.hide_render=True
for name,val,lo,hi in [('Blink',0.,0.,1.),('Squint',0.,0.,1.),('Look X',.342,-.52,.52),('Look Z',.018,-.255,.255)]:
 rig[name]=val;rig.id_properties_ui(name).update(min=lo,max=hi,default=0.)
def drive(f,expr):
 d=f.driver;d.type='SCRIPTED';d.expression=expr
 for var,prop in [('blink','Blink'),('squint','Squint'),('side','Look X'),('pitch','Look Z'),('grin','Smile')]:
  if var not in expr:continue
  v=d.variables.new();v.name=var;v.type='SINGLE_PROP';target=v.targets[0]
  if var=='grin':
   target.id_type='KEY';target.id=o.data.shape_keys;target.data_path='key_blocks["Smile"].value'
  else:target.id=rig;target.data_path='["'+prop+'"]'
def prop(name,val):
 rig[name]=float(val);rig.update_tag()
for ob in list(sc.objects):
 if ob.type=='CURVE' or ob.parent in targets:b.data.objects.remove(ob,do_unlink=True)
for p in targets:
 p.rotation_mode='ZXY'
 drive(p.driver_add('rotation_euler',2),'side'+('-0.034' if p.location.x>0 else '+0.034'))
 drive(p.driver_add('rotation_euler',0),'-pitch')
def add_attr(me,name,C):
 v=me.color_attributes.get(name) or me.color_attributes.new(name=name,type='FLOAT_COLOR',domain='POINT')
 v.data.foreach_set('color',np.column_stack([C,np.ones(len(C))]).astype('f').ravel())
def surf(m):return m.node_tree.nodes.get('Principled BSDF')
def tinted(name,c,rough):
 m=mat(name,c,rough);nt=m.node_tree;col=nt.nodes.new('ShaderNodeVertexColor');col.layer_name='Color'
 nt.links.new(col.outputs[0],surf(m).inputs[0]);return m
# Canthus and lower lid support; lower lid rises with cheek on smile.
x,y,z=P.T;a=abs(x)
zone=smooth((D-1.03)/.16)*G(a-.295,.148)
support=zone*G(z-.868,.048)
detail=np.zeros_like(P)
detail[:,1]=-.006*support+.003*zone*G(z-.825,.036)
detail[:,2]=zone*(.001*G(z-.895,.025)+.006*G(z-1,.042))
neutral=P+detail
smile=S+detail
smile[:,2]+=.004*zone*G(z-.885,.055)+.003*zone*G(z-.764,.074)
smile[:,1]-=.005*zone*G(z-.799,.074)
for k in o.data.shape_keys.key_blocks:
 co=smile if k==key else np.array([p.co[:] for p in k.data])+detail
 k.data.foreach_set('co',np.ascontiguousarray(co,'f').ravel())
C=np.array([p.color[:3] for p in o.data.color_attributes['Tone'].data])
def paint(w,c):
 u=w[:,None];C[:]=C*(1-u)+u*np.array(c)
paint(.45*zone*G(z-.902,.014),(.308,.092,.065))
paint(.56*zone*G(z-.995,.014),(.126,.033,.021))
paint(.29*zone*G(z-.851,.021),(.81,.417,.315))
paint(.26*zone*G(z-.821,.024),(.489,.215,.155))
paint(.28*zone*G(z-1.036,.011),(.379,.131,.09))
add_attr(o.data,'Tone',C)
# Curved closure across the cornea. Inner and outer rings move with a soft falloff.
blink=np.zeros_like(P);tight=np.zeros_like(P);look=np.zeros_like(P);fix=np.zeros_like(P)
for route,weights in [(outer,[1,.957,.818,.61,.35,.14,.035]),(inner[1:],[1,.98,.72,.27,.064])]:
 for row,w in zip(route,weights):
  for q in pairs(row):
   margin=pairs(ring)[0 if neutral[q[6],0]<0 else 1]
   t=np.clip((abs(neutral[margin,0])-.148)/.29,0,1)
   top=np.arange(28)<=13;f=np.sin(np.pi*t)**.63
   seam=.922+.03*t-.017*f
   dz=seam-neutral[margin,2]+np.where(top,-.0045,.0045)*f
   blink[q,2]=w*dz
   current=neutral[q]
   Z=current[:,2]+w*dz
   surface=-.486-np.sqrt(np.maximum(.0001,.166**2-(abs(current[:,0])-.2928)**2-(Z-.951)**2))
   blink[q,1]=np.minimum(0,surface-current[:,1])*w**.65
   blink[q,1]-=.005*f*w
   fix[q]=w*((smile-neutral)[margin]*-1+np.array([0.,0.,.004]))
   tight[q,2]=w*f*np.where(top,-.024,.019)
   tight[q,1]=w*f*-.005
   look[q,2]=w*f*np.where(top,.080,.036)
expr={'Blink':'blink','Blink smile':'blink*grin','Squint':'squint*(1-blink)','Lid follow':'pitch*(1-blink)'}
moves={'Blink':blink,'Blink smile':fix,'Squint':tight,'Lid follow':look}
for name,delta in moves.items():
 k=o.shape_key_add(name=name,from_mix=False);k.slider_min=-1 if name=='Lid follow' else 0
 k.data.foreach_set('co',np.ascontiguousarray(neutral+delta,'f').ravel())
 drive(k.driver_add('value'),expr[name])
# Closed lids must continue to cover the globe when looking sideways.
b.context.view_layer.update()


# Physical corneal dome and a separate iris behind it.
eyeCol=b.data.collections['Eyes']
hairCol=b.data.collections['Brows and lashes']
def put(ob,collection=eyeCol):
 collection.objects.link(ob);sc.collection.objects.unlink(ob);return ob
white=tinted('Warm sclera',(.46,.37,.353),.23)
surf(white).inputs['Coat Weight'].default_value=.32
iris=tinted('Iris | dark tea',(.05,.018,.006),.54)
surf(iris).inputs['Specular IOR Level'].default_value=.085
glass=mat('Cornea | tear film',(.99,.99,.99),.027)
nt=glass.node_tree;g=surf(glass)
g.inputs['Transmission Weight'].default_value=1;g.inputs['IOR'].default_value=1.376
flat=nt.nodes.new('ShaderNodeBsdfTransparent')
mix=nt.nodes.new('ShaderNodeMixShader');mix.inputs[0].default_value=.80
nt.links.new(flat.outputs[0],mix.inputs[1]);nt.links.new(g.outputs[0],mix.inputs[2]);nt.links.new(mix.outputs[0],nt.nodes.get('Material Output').inputs[0])
sc.cycles.transparent_max_bounces=12
rng=np.random.default_rng(97)
for pivot in targets:
 def ocular(name,pts,material,colors=None):
  ob=put(grid(name,pts,material,True));ob.parent=pivot
  if colors is not None:add_attr(ob.data,'Color',colors.reshape(-1,3))
  return ob
 angle,r=np.meshgrid(np.linspace(0,2*pi,256,endpoint=False),np.linspace(.0738,.00001,49))
 pattern=sum(rng.uniform(.024,.088)*np.sin(angle*j+rng.uniform(0,6.28)+rng.uniform(-47,47)*r) for j in range(19,122,5))
 ribs=np.clip(.95+pattern+.12*np.sin(r*562+pattern*6),.3,1.5)
 glow=(1-.48*np.sin(angle))*smooth((.073-r)/.014)*smooth((r-.032)/.009)
 C=np.array([.008,.003,.002])+(glow*ribs)[...,None]*np.array([.058,.019,.006])
 C+=G(r-.043-.0018*pattern,.003)[...,None]*np.array([.022,.009,.0015])
 C[r<.033]=(.003,.0014,.0011)
 Z=.129+.005*(r/.074)**2+.00045*pattern
 ocular('Iris',np.stack([r*np.cos(angle),-Z,r*np.sin(angle)],-1),iris,C)
 # Radial veins fade before the limbus.
 ang,polar=np.meshgrid(np.linspace(0,2*pi,320,endpoint=False),np.linspace(pi-.0001,.495,98))
 R=.151*np.sin(polar)
 C=np.ones((*R.shape,3))*np.array([.475,.397,.363])
 C*=(1-.31*G(polar-.497,.062)-.23*smooth((polar-.78)/.69))[...,None]
 C[:,:,1:]-=.087*smooth((polar-.58)/.74)[...,None]
 for _ in range(18):
  phi=rng.uniform(0,2*pi)+.04*np.sin(polar*13+_)+.017*np.sin(38*polar+_)
  vein=G(np.sin(ang-phi),.009)*smooth((polar-.59)/.56)
  C[:,:,1:]-=vein[...,None]*.081
 ocular('Sclera',np.stack([R*np.cos(ang),-.151*np.cos(polar),R*np.sin(ang)],-1),white,C)
 ang,r=np.meshgrid(np.linspace(0,2*pi,128,endpoint=False),np.linspace(.075,.00001,36))
 Z=np.sqrt(.15165**2-r*r)+.0067*(1-(r/.075)**2)**1.4
 dome=ocular('Cornea',np.stack([r*np.cos(ang),-Z,r*np.sin(ang)],-1),glass);dome.visible_shadow=False

# Reflect two soft sources in the tear film using the world-space reflection
# vector, so changing camera and eye angles moves the highlights.
geo=nt.nodes.new('ShaderNodeNewGeometry')
def vec(op,left,right):
 n=nt.nodes.new('ShaderNodeVectorMath');n.operation=op;nt.links.new(left,n.inputs[0])
 if isinstance(right,tuple):n.inputs[1].default_value=right
 else:nt.links.new(right,n.inputs[1])
 return n.outputs['Value' if op=='DOT_PRODUCT' else 'Vector']
def mathop(op,left,right):
 n=nt.nodes.new('ShaderNodeMath');n.operation=op;nt.links.new(left,n.inputs[0])
 if isinstance(right,(int,float)):n.inputs[1].default_value=right
 else:nt.links.new(right,n.inputs[1])
 return n.outputs[0]
incoming=vec('MULTIPLY',geo.outputs['Incoming'],(-1,-1,-1))
ray=vec('REFLECT',incoming,geo.outputs['Normal'])
def box(direction,scale,energy):
 dot=vec('DOT_PRODUCT',ray,tuple(Vector(direction).normalized()))
 return mathop('MULTIPLY',mathop('POWER',mathop('MAXIMUM',dot,0),scale),energy)
power=mathop('ADD',box((-.226,-1,.249),351,2.75),box((.433,-1,.207),740,1.01))
g.inputs['Emission Color'].default_value=(1,.935,.799,1)
nt.links.new(power,g.inputs['Emission Strength'])


# Sample the same control rings for all lash poses.
lash=mat('Lash | soft black',(.021,.007,.005),.6)
vellus=mat('Lash | fine',(.069,.021,.015),.57)
wet=mat('Tear meniscus',(.458,.183,.145),.158)
surf(wet).inputs['Coat Weight'].default_value=.55
tear=mat('Caruncle',(.552,.174,.131),.32)
def animate(ob,poses):
 ob.shape_key_add(name='Basis')
 for name,delta in poses.items():
  k=ob.shape_key_add(name=name,from_mix=False);k.slider_min=-1 if name=='Lid follow' else 0
  for pt,shift in zip(k.data,delta):pt.co=Vector(pt.co)+Vector(shift)
  drive(k.driver_add('value'),'grin' if name=='Smile' else expr[name])
states={'Smile':smile-neutral,**moves}
for i,s in enumerate([-1,1]):
 u=np.linspace(0,1,92)
 for n,indices in enumerate([upper[i],lower[i]]):
  p=resample(neutral[indices],u)
  follow={name:resample((neutral+offset)[indices],u)-p for name,offset in states.items()}
  p[:,1]-=.004
  if not n:p[:,2]+=.002
  band=put(line('Upper margin' if not n else 'Waterline',p,(.0092*(.36+u) if not n else .0011)*np.sin(pi*u)**.72,wet if n else lash),hairCol)
  animate(band,follow)
  for t in np.linspace(.13 if n==0 else .215,.988,58 if n==0 else 23):
   j=int(np.clip(t*91+rng.uniform(-.86,.86),1,90));w=np.linspace(0,1,9)
   length=rng.uniform(.65,1.12)*(.55+.65*t)
   d=np.stack([s*w*(.035*t-.014+rng.uniform(-.006,.006)),-.033*w+.007*w*w,.006*w+.029*w*w],1)*length
   if n:d*=np.array([.57,.45,-.395])
   ob=put(line('Lower lash' if n else 'Upper lash',p[j]+d,(.00077 if n else .00139)*(1-w**1.33),vellus if n else lash),hairCol)
   delta={name:np.tile(shift[j],(9,1)) for name,shift in follow.items()}
   if not n:
    delta['Blink'][:,2]-=d[:,2]+.017*w
    delta['Blink'][:,1]-=.008*w
   animate(ob,delta)
  if n:
   q=p[1].copy();q[0]+=.005*s;q[1]+=.008;q[2]+=.007
   c=put(ball('Tear duct',q,(.012,.009,.005),tear))
   drive(c.driver_add('scale',2),'.005*(1-blink)')
# Groom fine brow hairs in small overlapping fans sampled directly on the skin.
b.context.view_layer.update()
tree=BVHTree.FromObject(o,b.context.evaluated_depsgraph_get())
def project(x,z):
 hit=tree.ray_cast((x,-1.9,z),(0,1,0))[0]
 return hit.y
for s in (-1,1):
 for j,(m,count) in enumerate([((.047,.019,.012),106),((.094,.039,.023),113),((.165,.071,.037),41)]):
  strands=[];radii=[]
  for i in range(count):
   t=rng.uniform(.012,.939);v=np.linspace(0,1,10)
   w=rng.uniform(-1.,.91);k=rng.uniform(.71,1.21)
   g=t+v*k*(.071+.059*smooth(t/.35))*(1-.54*smooth((t-.68)/.28))
   x=s*(.126+.378*g+.006*np.sin(8*g))
   arch=1.101+.042*np.sin(pi*g*.973)-.020*g+.002*s
   thickness=.024*(1-g**1.68)*(.48+.52*smooth(t/.19))
   z=arch+thickness*(w+(v-.52)*(.83-1.25*t))+.004*np.sin(pi*v)+rng.uniform(-.003,.003)
   y=np.array([project(a,h) for a,h in zip(x,z)])+.001-.005*np.sin(v*2.35)-rng.uniform(0,.0015)
   strands.append(np.stack([x,y,z],-1))
   radii.append(rng.uniform(.00078,.00161)*np.sin(.09+v*3.05)**.56*(.56+.44*smooth(t/.16)))
  d=b.data.hair_curves.new('Feather brow');ob=b.data.objects.new('Brow strands',d);hairCol.objects.link(ob)
  d.add_curves([10]*count)
  d.attributes['position'].data.foreach_set('vector',np.asarray(strands,'f').ravel())
  d.attributes.new('radius','FLOAT','POINT').data.foreach_set('value',np.asarray(radii,'f').ravel())
  d.materials.append(mat('Chestnut brow',m,.64));d.surface=o;d.update_tag()

b.context.preferences.filepaths.save_version=0
preview='--draft' in sys.argv
if preview:
 sc.render.resolution_percentage=78;sc.cycles.samples=5
else:
 sc.cycles.samples=10
 sc.render.resolution_percentage=100
 sc.render.filepath=os.path.join(root,'v9-portrait.png')
 b.ops.object.select_all(action='DESELECT');rig.select_set(True);b.context.view_layer.objects.active=rig
 b.ops.wm.save_as_mainfile(filepath=os.path.join(root,'Qinghe-v9.blend'))
def render(name):
 sc.render.filepath=os.path.join(root,('draft9-' if preview else 'v9-')+name+'.png')
 b.ops.render.render(write_still=True)
render('portrait')
prop('Look X',0);prop('Look Z',0)
key.value=0
cam.location=(0,-8,1.105);cam.rotation_euler=(Vector((0,0,.701))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=76
render('front')
if preview:sys.exit(0)
sc.cycles.samples=6
cam.data.lens=145;cam.rotation_euler=(Vector((0,-.55,.974))-cam.location).to_track_quat('-Z','Y').to_euler()
prop('Blink',1);render('blink')
prop('Blink',.5);key.value=1;render('half')
prop('Blink',0);prop('Look X',-.36);prop('Look Z',.105);render('look')
prop('Look X',.31);prop('Look Z',-.11);prop('Squint',.55);render('squint')
prop('Look X',0);prop('Look Z',0);prop('Squint',0);key.value=0
cam.location=(-5.9,-5,1.24);cam.rotation_euler=(Vector((0,-.17,.91))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=91
render('side')

