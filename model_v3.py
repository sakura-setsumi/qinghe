import bpy as b, numpy as np, os, random
from mathutils import Vector
from math import sin,cos,pi
random.seed(4)
b.ops.wm.read_factory_settings(use_empty=True)
sc=b.context.scene
root=os.path.dirname(os.path.abspath(__file__))
def mat(name,c,r=.5):
 m=b.data.materials.new(name);m.use_nodes=True
 p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*c,1);p.inputs['Roughness'].default_value=r
 return m
skin=mat('Peach',(.78,.412,.307)); lid=mat('Warm',(.48,.193,.131)); lip=mat('Rose',(.62,.151,.132),.4);dark=mat('Shadow',(.136,.025,.023));ink=mat('Lash',(.018,.006,.006));brow=mat('Brow',(.062,.022,.014));white=mat('Ivory',(.94,.86,.81));iris=mat('Umber',(.085,.027,.009),.29);light=mat('Reflection',(2,2,2));jade=mat('Jade',(.042,.225,.193));gold=mat('Rice',(.85,.41,.08));cloth=mat('Cloud',(.83,.75,.59))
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
def profile(rows,z):
 a=np.array(rows);return np.moveaxis(spline(a[:,1:],np.interp(z,a[:,0],np.linspace(0,1,len(a)))), -1,0)
rows=[[0,.003,.538,-.53],[.03,.15,.603,-.37],[.11,.268,.654,-.14],[.26,.433,.674,.27],[.48,.583,.70,.585],[.71,.676,.717,.796],[.93,.694,.694,.893],[1.16,.708,.724,.96],[1.45,.755,.727,.99],[1.71,.696,.618,.918],[1.95,.53,.425,.75],[2.1,.32,.18,.527],[2.18,.001,-.16,.161]]
def G(x,w):return np.exp(-(x/w)**2)
def mouth(a,z):
 u=a/.217;d=z-(.357+.031*u**2+.003*G(u,.21));w=np.maximum(.01,1-u**2)
 return d,w,np.where(d>0,.063-.018*G(u,.19),.068)*w**.72
def detail(x,z):
 a=np.abs(x)
 d,w,l=mouth(a,z)
 lips=w*(-.029*G(d-.024,.032)-.036*G(d+.027,.036)+.019*G(d,.009))+.006*G(d+.092,.03)*G(x,.131)+.008*G(a-.214,.027)*G(z-.397,.023)
 nose=-.023*G(x,.044)*G(z-.565,.044)+.017*G(a-.081,.041)*G(z-.565,.02)+.019*G(a-.151,.021)*G(z-.587,.045)
 return lips+nose+(.066*G(a-.305,.195)*G(z-.97,.14)-.039*G(a-.375,.235)*G(z-.72,.2)-.043*G(a-.29,.23)*G(z-1.15,.11)-.099*G(x,.106)*G(z-.852,.314)-.126*G(x,.105)*G(z-.626,.093)-.064*G(a-.11,.056)*G(z-.586,.058)-.054*G(x,.244)*G(z-.399,.137)-.017*G(x,.196)*G(z-.143,.102))
def face(x,z):
 w,f,k=profile(rows,z);return (k-f)/2-(k+f)/2*np.maximum(0,1-(x/w)**2)**.395+detail(x,z)
def form(n,rows,m,head=False):
 t,z=np.meshgrid(np.linspace(-pi,pi,512 if head else 96,endpoint=False),np.linspace(rows[0][0],rows[-1][0],480 if head else 50));w,f,k=profile(rows,z);x=w*np.sin(t);c=np.cos(t);y=(k-f)/2-(k+f)/2*c
 if head:y=np.where(c>0,(k-f)/2-(k+f)/2*np.maximum(c,0)**.79+detail(x,z)*np.clip(c*3,0,1),y)
 o=grid(n,np.stack([x,y,z],-1),m,True)
 if head:
  m=m.copy();o.data.materials[0]=m;nt=m.node_tree;bs=nt.nodes.get('Principled BSDF')
  a=np.abs(x);d,w,l=mouth(a,z)
  C=np.full((*x.shape,3),[.79,.416,.302])
  def tint(f,rgb):
   u=(f*np.clip(c*3,0,1))[...,None];C[:]=C*(1-u)+u*np.array(rgb)
  tint(.36*G(a-.414,.206)*G(z-.737,.14)+.31*G(x,.133)*G(z-.63,.106),[.92,.156,.135])
  tint(.67*G(a-.312,.203)*G(z-.988,.105),[.326,.085,.052])
  tint(.96/(1+np.exp(np.clip((abs(d)-l)/.007,-40,40)))*np.clip((.235-a)/.041,0,1),[.57,.087,.072])
  tint(.93*G(d,.010)*np.clip((.23-a)/.04,0,1),[.102,.009,.008])
  tint(.89*G(a-.085,.043)*G(z-.566-.123*(a-.085),.009),[.092,.014,.01])
  v=o.data.color_attributes.new(name='Tone',type='FLOAT_COLOR',domain='POINT')
  v.data.foreach_set('color',np.dstack([C,np.ones_like(x)]).astype('f').ravel())
  col=nt.nodes.new('ShaderNodeVertexColor');col.layer_name='Tone';nt.links.new(col.outputs[0],bs.inputs[0])
  noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=220
  bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.13;bump.inputs['Distance'].default_value=.003
  nt.links.new(noise.outputs[0],bump.inputs['Height']);nt.links.new(bump.outputs[0],bs.inputs['Normal'])
  bs.inputs['Subsurface Weight'].default_value=.075;bs.inputs['Subsurface Scale'].default_value=.026
 return o
form('Qinghe',rows,skin,True)
form('Neck',[[-.63,.52,.36,.64],[-.37,.344,.209,.532],[.08,.314,.182,.49],[.55,.385,.242,.555]],skin)
form('Jacket',[[-1.75,1.56,.68,.9],[-.87,1.48,.628,.86],[-.68,1.243,.52,.757],[-.56,.81,.448,.653],[-.422,.483,.354,.59]],cloth)
form('Mandarin collar',[[-.52,.51,.395,.629],[-.39,.471,.355,.593],[-.23,.445,.321,.554],[-.226,.358,.246,.502]],jade)
for s in [-1,1]:
 ball('Ear',(s*.717,.006,.738),(.112,.129,.228),skin);ball('Concha',(s*.757,-.097,.739),(.056,.029,.133),lid)
 ball('Stud',(s*.751,-.095,.586),(.034,.034,.036),gold)
 ball('Clasp',(s*.082,-.362,-.373),(.097,.038,.029),gold)
 def stroke(x,z,off,r,m,n='Detail'):
  line(n,list(zip(x,face(x,z)-off,z)),r,m)
 u=np.linspace(0,1,72);h=np.sin(pi*u)**.82
 def bounds(u):
  h=np.maximum(0,np.sin(pi*u))**.82;z=.926+.032*u
  return z+.066*h*(1.06-.12*u),z-.043*h*(1.23-.46*u)
 x=s*(.139+.321*u);top,bottom=bounds(u)
 def eyeY(x,z):
  q=abs(x)-.299
  sphere=-.466+.31*q-np.sqrt(np.maximum(.001,.206**2-q*q-(z-.953)**2))
  base=face(x,z)-.006
  return base+.46*np.minimum(0,sphere-base)-.013*G(q,.119)
 v=np.linspace(0,1,22)[:,None]
 def patch(n,X,Y,Z,m):
  grid(n,np.stack([X,Y,Z],-1)[::s],m)
 Z=bottom+(top-bottom)*v;X=x+Z*0
 patch('Sclera',X,eyeY(X,Z),Z,mat('Pearl',(.52,.437,.395)))
 for rad,off,m in [(.079,.002,ink),(.069,.004,iris),(.042,.006,ink)]:
  X=.294+rad*(2*u-1);hi,lo=bounds((X-.139)/.321);D=np.sqrt(np.maximum(0,rad**2-(X-.294)**2))
  lo=np.maximum(lo,.958-D);hi=np.minimum(hi,.958+D);Z=lo+v*(hi-lo);X=s*X+Z*0
  patch('Iris',X,eyeY(X,Z)-off,Z,m)
 for j in range(100):
  a=j*pi/50;radius=np.linspace(.043,random.uniform(.054,.068),10)
  X=s*(.294+radius*cos(a));Z=.958+radius*sin(a)
  hi,lo=bounds((abs(X)-.139)/.321);ok=(Z>lo)&(Z<hi)
  if ok.sum()>2:line('Iris fibres',list(zip(X[ok],eyeY(X,Z)[ok]-.005,Z[ok])),.00083,brow if j%2 else dark)
 for xx,zz,rr in [(s*.294-.023,.98,.011),(s*.294+.026,.929,.004)]:ball('Catchlight',(xx,eyeY(xx,zz)-.011,zz),(rr,.004,rr),light)
 for z,sz in [(top,.064),(bottom,-.055)]:
  Z=z+sz*h*v;X=x+0*Z
  Y=face(X,Z)-.001-(face(x,z)-eyeY(x,z)+.009*h)*(1-v)**1.5
  grid('Lids',np.stack([X,Y,Z],-1)[::s if sz>0 else -s],lid if sz>0 else mat('Under eye',(.687,.321,.228)))
 line('Lash',list(zip(x,eyeY(x,top)-.01*h,top)),.001+.009*h*(.52+u),ink)
 stroke(s*(.452+.035*u),.958+.017*u,.013,.004*(1-u),ink)
 for j in range(36):
  i=33+j;line('Lash',list(zip(x[i]+s*u*.026,eyeY(x[i],top[i])-.007-.023*u,top[i]+u**2*random.uniform(.013,.034))),.0017*(1-u),ink)
 Z=top+.041*h
 line('Crease',list(zip(x,face(x,Z)-.001-(face(x,top)-eyeY(x,top)+.009*h)*.216,Z)),.0025*h,lid)
 for j in range(145):
  t=j/161;U=t+u*.095;X=s*(.137+.401*U);Z=1.109+.047*np.sin(pi*U)-.009*U+(.046*(1-t*.72))*(.36*(u-.5)+random.uniform(-.39,.39))
  stroke(X,Z,.003,.0021*(1-t*.56)*np.sin(pi*u)**.45,brow,'Brow')
def lock(nodes,w,seed):
 t=np.linspace(0,1,66);P=spline(nodes,t);D=np.gradient(P,axis=0)
 def norm(a):return a/np.linalg.norm(a,axis=1)[:,None]
 A=norm(np.cross(D,[0,1,0]));B=norm(np.cross(A,D))
 W=(w*(.58+.53*np.sin(t*pi))*(1-t**5)+.001)[:,None]
 a=np.linspace(0,2*pi,26,endpoint=False)[None,:,None]
 grid('Wave',P[:,None,:]+W[:,None,:]*(A[:,None,:]*np.cos(a)+B[:,None,:]*np.sin(a)*.69),hair[seed%3],True)
 for j in range(5):
  a=random.uniform(-1.35,1.35)
  line('Strand',P+W*(1+random.random()*.125)*(A*sin(a)-B*cos(a)*.69),W[:,0]*random.uniform(.008,.022),hair[random.choice([0,2,3,4])])
form('Crown',[[.78,.733,-.06,1.04],[1.22,.812,.48,1.09],[1.51,.805,.61,1.067],[1.82,.674,.55,.965],[2.06,.495,.353,.831],[2.209,.232,.074,.489],[2.25,.001,-.164,.165]],hair[0])
for s in [-1,1]:
 for i in range(15):
  t=i/14;y=.07+.82*t;X=s*(.765-.56*t**2);k=random.uniform(-.12,.1)
  lock([(-.18,.06+t*.36,2.21),(.55*X,y*.88,2.01),(X,y,1.44),(X+.06*s,y,.86),(X+.16*s+k,y,.26),(X+.071*s,y-.09,-.23+k),(X+s*.27,y-.112,-.66+k),(X+.14*s,y-.22,-1.14+k*3)],.19,i)
 p=s>0
 def path(t):
  v=t*.94;k=.053*sin(13*t+s)+.031*sin(23*t);w=sin(9*t+s)
  return [(-.32+.22*t,-.818+v,1.551+.755*t**.68),
   ((.052 if p else -.578)+.04*w,-.897+v,(1.804 if p else 1.629)+(.524 if p else .615)*t**.67+.026*w),
   ((.652 if p else -.805)+.032*w,-.731+v,1.533+.522*t+.068*w),
   (s*(.854+k),(-.187 if p else -.568)+v,1.284+.34*t+.143*w),
   (s*.852+1.2*k,(.09 if p else -.586)+v,.845+.127*w),
   (s*1.014+1.42*k,(-.15 if p else -.58)+v,.332+.22*w),
   (s*.865+1.39*k,(.033 if p else -.422)+v,-.063+.135*w),
   (s*1.08+1.56*k,(-.741 if p else -.804)+v*.86,-.544+.13*w),
   (s*.91+1.2*k,-.956+v*.26,-1.19+3*k)]
 for i in range(22):
  t=i/21;nodes=np.array(path(t));nodes[0,0]-=s*.006;nodes[0,2]+=.028;nodes[0,1]+=.082
  nodes[1:4,1]+=.045
  lock(nodes,.102+.018*sin(21*t),i)
 # Curved ribbons and individual hairs flow from the part over the temple.
 u=np.linspace(0,1,85)
 for i in range(430):
  t=random.random();k=random.uniform(-.067,.067)
  P=spline(path(t),u)
  phase=random.uniform(0,6.28)
  P[:,0]+=k*np.sin(11*u+phase)+s*.029*np.sin(pi*u)
  P[:,1]-=.079+.056*np.cos(5*u+phase)
  P[:,2]+=(.04+.065*sin(phase))*np.exp(-((u-.17)/.212)**2)+k*np.sin(14*u+phase)
  P[:,2]+=.2*sin(phase)*u**3
  line('Sweep',P,random.uniform(.0011,.005)*(1-u**4),hair[random.choice([0,0,1,1,2,3,4])])
 for i in range(75):
  k=random.uniform(-.105,.105)
  P=spline([(-.319+k*.12,-.849,1.574+k*.24),(.165 if p else -.565,-.937,1.722+k if p else 1.589+k*.67),(.602 if p else -.8,-.767+k,1.494+k),(s*.784+k,-.437,1.227+k),(s*.768+k,-.286,.82+k)],u)
  line('Hairline',P,.0031*(1-u**2),hair[i%3])
 for i in range(9):
  k=random.uniform(-.061,.061)
  P=spline([(-.32,-.842,1.59),(.275 if p else -.63,-.898,1.73+k),(s*.668,-.625+k,1.414+k),(s*.69+k,-.41,.989+k),(s*.725+k,-.355,.739+2*k)],u)
  line('Temple',P,.0022*(1-u**3),hair[i%4])
def aim(o,target):o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
sc.world=b.data.worlds.new('Studio');sc.world.color=(.48,.42,.405)
for xyz,w,size in [((-3,-4,5),490,4),((4,-3,2),127,4),((1,2,4),395,3)]:
 b.ops.object.light_add(type='AREA',location=xyz);o=b.context.object;o.data.energy=w;o.data.shape='DISK';o.data.size=size;aim(o,(0,0,1))
b.ops.object.camera_add();cam=sc.camera=b.context.object;cam.data.type='ORTHO';cam.data.ortho_scale=3.74
sc.render.engine='CYCLES';sc.cycles.samples=20;sc.cycles.use_denoising=True
sc.render.resolution_x=800;sc.render.resolution_y=950;sc.render.resolution_percentage=100
for a in b.context.screen.areas:
 if a.type=='VIEW_3D':
  a.spaces.active.region_3d.view_perspective='CAMERA'
  a.spaces.active.overlay.show_overlays=False
  a.spaces.active.shading.color_type='MATERIAL'
for m in b.data.materials:
 if m.use_nodes and m.node_tree.nodes.get('Principled BSDF'):m.diffuse_color=m.node_tree.nodes.get('Principled BSDF').inputs[0].default_value
for i,x in enumerate([0,4.3]):
 cam.location=(x,-7,1.23);aim(cam,(0,0,.66))
 sc.render.filepath=os.path.join(root,'v3-view%d.png'%i)
 if i==0:b.context.preferences.filepaths.save_version=0;b.ops.wm.save_as_mainfile(filepath=os.path.join(root,'Qinghe-v3.blend'))
 b.ops.render.render(write_still=True)

