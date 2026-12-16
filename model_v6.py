import bpy as b, numpy as np, os, random
from mathutils import Vector,Quaternion
from mathutils.bvhtree import BVHTree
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
skin=mat('Peach',(.78,.412,.307)); lid=mat('Warm',(.53,.218,.153)); lip=mat('Rose',(.62,.151,.132),.4);dark=mat('Shadow',(.136,.025,.023));ink=mat('Lash',(.018,.006,.006));brow=mat('Brow',(.086,.037,.024));white=mat('Ivory',(.94,.86,.81));iris=mat('Umber',(.085,.027,.009),.29);light=mat('Reflection',(2,2,2));jade=mat('Jade',(.042,.225,.193));gold=mat('Rice',(.85,.41,.08));cloth=mat('Cloud',(.83,.75,.59))
hair=[mat('Silk'+str(i),(.011*k,.005*k,.004*k),.63+i*.017) for i,k in enumerate([.65,1,1.6,2.2,3.6])]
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
 o=b.data.objects.new(n,d);sc.collection.objects.link(o);d.materials.append(m)
def spline(data,t):
 a=np.array(data);u=t*(len(a)-1);i=np.minimum(u.astype(int),len(a)-2);v=(u-i)[...,None];a=np.vstack([a[0],a,a[-1]]);p,q,r,s=[a[i+j] for j in range(4)]
 return q+.5*v*(r-p+v*(2*p-5*q+4*r-s+v*(3*(q-r)+s-p)))

def G(x,r):return np.exp(-(x/r)**2)
def smooth(x):
 x=np.clip(x,0,1);return x*x*(3-2*x)
old=b.data.objects['Qinghe']
dg=b.context.evaluated_depsgraph_get()
tree=BVHTree.FromObject(old,dg)
fibers=[o for o in sc.objects if o.type=='CURVES']
for o in list(sc.objects):
 if o!=old and o.type not in ('LIGHT','CAMERA','CURVES') and not o.name.startswith(('Jacket','Mandarin','Clasp')):b.data.objects.remove(o,do_unlink=True)
V0=V.copy()
x,h,d=V.T.copy();a=abs(x);z=h-4.93
# HM08 quad cage with the original UV seam layout
keep=(z[F]>-.539).all(axis=1)
ids,remap=np.unique(F[keep],return_inverse=True)
faceUV=np.array(uv)[np.array(groups['body'])[keep,:,1]]
front=smooth((d-.81)/.34)
ey=G(a-.276,.192)*G(z-.986,.149)*front
mouth=G(a,.231)*G(z-.37,.15)*front
X=x*(1.055+.008*G(z-.74,.184)-.091*G(z-.27,.214))
X+=np.sign(x)*front*(-.019*G(a-.113,.079)*G(z-.602,.097)+.023*G(a-.177,.101)*G(z-.369,.13))
X+=np.sign(x)*.215*(a-.277)*G(a-.277,.184)*G(h-5.923,.114)*front
Y=.617-d-.019*G(a-.37,.205)*G(z-.75,.151)*front+.022*G(a,.162)*G(z-.65,.11)*front
Z=z-.041*G(z-.981,.335)-.022*G(z-.659,.19)
Z+=ey*(.31*(h-5.915)-.106*(a-.28))
Z-=.014*G(z-.459,.122)*front
Z+=front*(.007*G(z-.35,.071)*G(a-.17,.06)-.016*G(a,.073)*G(z-.642,.085))
Y+=front*(.012*G(a-.195,.041)*G(z-.39,.03)-.012*G(a-.284,.2)*G(z-.869,.07))
neck=smooth((.11-z)/.32)
X*=1-.21*neck
Y-=neck*.09
band=smooth((-z-.008)/.226)
rho=np.maximum(1e-5,np.hypot(X,Y-.115))
X=X*(1-band)+band*.333*X/rho
Y=Y*(1-band)+band*(.115+.337*(Y-.115)/rho)
W=np.column_stack([X,Y,Z])
# Match the upper skull to the V4 growth surface, retaining the facial topology.
for i in ids:
 x,y,z=W[i];t=smooth((z-1.16)/.43)
 if t>0:
  v=Vector(W[i]);origin=Vector((0,.126,1.275));hit=tree.ray_cast(origin,(v-origin).normalized())[0]
  if hit:W[i]=v.lerp(hit,t)
def trans(v):return np.array([v[0]*1.055,.617-v[2],v[1]-4.93-.041-.022*G(v[1]-5.589,.19)])
centers={}
for s in [-1,1]:
 c=trans([s*.2775,5.9232,1.103]);centers[s]=c
# Soft tissue and painted colour on control vertices
C=np.full((len(V),3),[.775,.407,.299])
def tone(f,color):
 u=np.clip(f,0,1)[:,None]*front[:,None];C[:]=C*(1-u)+u*np.array(color)
tone(.39*G(a-.293,.166)*G(h-6.106,.03),[.168,.067,.047])
tone(.51*G(a-.371,.217)*G(h-5.711,.135)+.28*G(a,.126)*G(h-5.576,.084),[.846,.209,.17])
tone(.64*G(a-.277,.17)*G(h-5.865,.029),[.532,.153,.11])
tone(.77*G(a-.284,.174)*G(h-5.971,.073)+.24*G(a-.279,.142)*G(h-5.87,.051),[.259,.075,.059])
tone(.39*G(a-.089,.043)*G(h-5.516,.019),[.17,.027,.013])
edge=5.297+.004*G(a-.1,.062)
delta=h-edge
half=np.maximum(.001,1-(a/.201)**2)**.53
width=np.where(delta>0,.082+.012*G(a-.056,.038),.077)*half
tone(smooth((width-abs(delta)+.013)/.023)*smooth((.209-a)/.035),[.489,.062,.048])
tone(G(delta,.018)*smooth((.211-a)/.039),[.099,.008,.007])
tone(.16*G(a-.323,.241)*G(h-5.69,.31),[.846,.252,.204])
C*=1-.61*smooth((Z-1.61)/.14)[:,None]
skin=mat('Qinghe • complexion',(.76,.39,.28),.48)
o=mesh('Qinghe HM08',W[ids].tolist(),remap.reshape(-1,4).tolist(),skin)
me=o.data
uvmap=me.uv_layers.new(name='HM08')
uvmap.data.foreach_set('uv',np.ascontiguousarray(faceUV,dtype='f').ravel())
v=me.color_attributes.new(name='Tone',type='FLOAT_COLOR',domain='POINT')
v.data.foreach_set('color',np.column_stack([C[ids],np.ones(len(ids))]).astype('f').ravel())
nt=skin.node_tree;bs=nt.nodes.get('Principled BSDF')
col=nt.nodes.new('ShaderNodeVertexColor');col.layer_name='Tone';nt.links.new(col.outputs[0],bs.inputs[0])
noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=220
bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.13;bump.inputs['Distance'].default_value=.003
nt.links.new(noise.outputs[0],bump.inputs['Height']);nt.links.new(bump.outputs[0],bs.inputs['Normal'])
bs.inputs['Subsurface Weight'].default_value=.075;bs.inputs['Subsurface Scale'].default_value=.026

# Separate, adjustable portrait expression.
o.shape_key_add(name='Basis')
key=o.shape_key_add(name='Smile')
x=V[:,0];S=W.copy()
S[:,2]+=front*(.039*G(a-.207,.103)*G(h-5.293,.107)+.022*G(a-.35,.19)*G(h-5.73,.14)+np.where(h>np.interp(a,[0,.055,.099,.125,.15,.184],[5.2949,5.2978,5.29964,5.2978,5.2964,5.297]),.014,-.029)*G(a,.187)*G(delta,.132)*G(h-5.29,.2))
S[:,0]+=np.sign(x)*.012*mouth
S[:,1]+=front*(.026*G(a-.22,.103)*G(h-5.31,.115)-.019*G(a-.38,.176)*G(h-5.735,.138))
key.data.foreach_set('co',np.ascontiguousarray(S[ids],dtype='f').ravel());key.value=1
sub=o.modifiers.new('Surface','SUBSURF');sub.levels=2;sub.render_levels=2
b.context.view_layer.update()
new=BVHTree.FromObject(o,b.context.evaluated_depsgraph_get())
for f in fibers:
 data=f.data
 P=np.empty(len(data.points)*3,'f');data.attributes['position'].data.foreach_get('vector',P);P=P.reshape(len(data.curves),-1,3)
 for strand in P:
  q=Vector(strand[0]);hit,n,_,_=new.find_nearest(q)
  u=np.clip(np.arange(len(strand))/14,0,1)
  strand+=(np.array(hit-n*.002)-strand[0])*(1-smooth(u))[:,None]
 data.attributes['position'].data.foreach_set('vector',P.ravel());data.surface=o;data.update_tag()
b.data.objects.remove(old,do_unlink=True)
for label,mask in [('Lips',mouth),('Eyelids',ey),('Scalp',smooth((Z-1.25)/.39)),('Cheeks',front*G(a-.37,.197)*G(h-5.695,.128))]:
 group=o.vertex_groups.new(name=label)
 for j,k in enumerate(ids):
  if mask[k]>.012:group.add([j],float(mask[k]),'REPLACE')
print('HEAD',len(ids),len(me.polygons),len(fibers))

u=np.linspace(0,1,72)
def frontPoint(x,z):
 p=new.ray_cast(Vector((x,-2,z)),Vector((0,1,0)))[0]
 return p.y if p else -.5
lash=mat('Lash silk',(.014,.004,.003),.5)
enamel=mat('Porcelain',(.62,.51,.392))
X,U=np.meshgrid(np.linspace(-.172,.172,121),np.linspace(0,1,16))
Z=.355+.61*X**2+.005*np.cos(X*39)**18+U*.066
Y=-.685+2.32*X**2+.006*np.cos(X*39)**14+.007*(1-U)**6
grid('Incisors',np.stack([X,Y,Z],-1),enamel)
targets=[]
for s in (-1,1):
 c=centers[s]
 pivot=b.data.objects.new('Gaze',None);sc.collection.objects.link(pivot);pivot.location=c;pivot.empty_display_size=.04
 targets.append(pivot)
 previous=set(sc.objects)
 r=.151
 sclera=mat('Sclera',(.39,.322,.293),.29)
 ball('Eye',c,(r,r,r),sclera)
 gaze=Vector(( .30-.03*s,-1,-.039)).normalized()
 axis=gaze.to_track_quat('Z','Y').to_matrix()
 def disc(name,r0,r1,depth,m):
  t,a=np.meshgrid(np.linspace(0,pi*2,84,endpoint=False),np.linspace(r0,r1,10))
  p=np.stack([a*np.cos(t),a*np.sin(t),np.sqrt((r+depth)**2-a*a)],-1)
  grid(name,c+p[::-1]@np.array(axis).T,m,True)
 disc('Limbus',.060,.069,.001,ink)
 iris.node_tree.nodes.get('Principled BSDF').inputs[0].default_value=(.054,.013,.005,1)
 disc('Iris',.032,.061,.0014,iris)
 disc('Pupil',.00001,.032,.0019,lash)
 for off,rr in [((-.018,.024,.151),.006),((.021,-.013,.152),.0025)]:
  ball('Glint',c+np.array(axis@Vector(off)),(rr,rr,rr),light)
 for item in set(sc.objects)-previous:
  item.parent=pivot
  item.location-=Vector(c)
 # Eyeliner along the outer upper lid loop.
 order=[6847,6886,6844,6841,6838,6785,6784,6790,6793,6796,6799,6802,6805]
 P=spline(S[order],u);P[:,0]*=s;P[:,1]-=.005;P[:,2]+=.003
 line('Upper lashes',P,.0098*np.sin(pi*u)**.63*(.42+u),lash)
 for j in range(14,71):
  t=np.linspace(0,1,9);arr=P[j]+np.stack([s*t*.025*u[j],-.035*t,.013*t+.020*t*t],1)
  line('Eyelash',arr,.00133*(1-t)*random.uniform(.75,1.34),lash)
 x1=s*(.127+.383*u);z1=1.101+.042*np.sin(pi*u*.98)-.019*u
 y1=np.array([frontPoint(x,z) for x,z in zip(x1,z1)])
 for i in range(310):
  t=random.uniform(0,.909);v=np.linspace(0,1,8);T=t+random.uniform(.056,.11)*v
  xx=np.interp(T,u,x1);zz=np.interp(T,u,z1)+(random.uniform(-.02,.02)+.013*(v-.5))*(1-T**2)
  yy=np.array([frontPoint(x,z)-.002 for x,z in zip(xx,zz)])
  line('Brows',np.stack([xx,yy,zz],1),.00156*(1-T**3)*np.sin(pi*v)**.4,brow)
cam=sc.camera
cam.location=(3.5,-7,1.09)
cam.rotation_euler=((Vector((0,-.35,1.018))-cam.location).to_track_quat('-Z','Y')@Quaternion((0,0,1),-.337)).to_euler()
cam.data.type='PERSP'
cam.data.lens=121
sc.render.resolution_x=810
sc.render.resolution_y=954
sc.cycles.samples=8
sc.render.filepath=os.path.join(root,'v6-portrait.png')
b.context.preferences.filepaths.save_version=0
for name,cond in [('V4 Hair',lambda ob:ob.type=='CURVES'),('Brows and lashes',lambda ob:ob.type=='CURVE'),('Eyes',lambda ob:ob.parent in targets or ob in targets),('Studio',lambda ob:ob.type in ['CAMERA','LIGHT'])]:
 collection=b.data.collections.new(name);sc.collection.children.link(collection)
 for ob in list(sc.objects):
  if cond(ob):
   for parent in list(ob.users_collection):parent.objects.unlink(ob)
   collection.objects.link(ob)
for m in b.data.materials:
 if m.node_tree and m.node_tree.nodes.get('Principled BSDF'):m.diffuse_color=m.node_tree.nodes.get('Principled BSDF').inputs[0].default_value
b.ops.object.select_all(action='DESELECT');b.context.view_layer.objects.active=o;o.select_set(True);o.active_shape_key_index=1
sc.render.use_persistent_data=True
b.ops.wm.save_as_mainfile(filepath=os.path.join(root,'Qinghe-v6.blend'))
b.ops.render.render(write_still=True)
for p in targets:p.rotation_euler.z=-.291
key.value=0
cam.location=(0,-8,1.105);cam.rotation_euler=(Vector((0,0,.701))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=76
sc.render.filepath=os.path.join(root,'v6-front.png')
b.ops.render.render(write_still=True)

cam.location=(-5.9,-5,1.24);cam.rotation_euler=(Vector((0,-.17,.91))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=91
sc.render.filepath=os.path.join(root,'v6-side.png')
b.ops.render.render(write_still=True)

