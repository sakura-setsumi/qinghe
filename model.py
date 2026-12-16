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
skin=mat('Peach',(.78,.412,.307)); lid=mat('Warm',(.61,.247,.185)); lip=mat('Rose',(.62,.151,.132),.4);dark=mat('Shadow',(.136,.025,.023));ink=mat('Lash',(.018,.006,.006));brow=mat('Brow',(.062,.022,.014));white=mat('Ivory',(.94,.86,.81));iris=mat('Umber',(.15,.049,.017),.32);light=mat('Reflection',(2,2,2));jade=mat('Jade',(.042,.225,.193));gold=mat('Rice',(.85,.41,.08));cloth=mat('Cloud',(.83,.75,.59))
hair=[mat('Silk'+str(i),(.011*k,.005*k,.004*k),.52+i*.018) for i,k in enumerate([.65,1,1.6,2.2,3.6])]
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
rows=[[0,.003,.538,-.53],[.03,.15,.603,-.37],[.11,.294,.654,-.14],[.26,.467,.674,.27],[.48,.612,.70,.585],[.71,.71,.717,.796],[.93,.733,.694,.893],[1.16,.736,.724,.96],[1.45,.755,.727,.99],[1.71,.696,.618,.918],[1.95,.53,.425,.75],[2.1,.32,.18,.527],[2.18,.001,-.16,.161]]
def G(x,w):return np.exp(-(x/w)**2)
def detail(x,z):
 a=np.abs(x)
 return (.093*G(a-.305,.195)*G(z-.97,.14)-.047*G(a-.375,.235)*G(z-.72,.2)-.043*G(a-.29,.23)*G(z-1.15,.11)-.124*G(x,.093)*G(z-.852,.314)-.151*G(x,.121)*G(z-.626,.093)-.083*G(a-.116,.065)*G(z-.586,.058)-.054*G(x,.244)*G(z-.399,.137)-.025*G(x,.17)*G(z-.141,.089))
def face(x,z):
 w,f,k=profile(rows,z);return (k-f)/2-(k+f)/2*np.maximum(0,1-(x/w)**2)**.395+detail(x,z)
def form(n,rows,m,head=False):
 t,z=np.meshgrid(np.linspace(-pi,pi,240 if head else 96,endpoint=False),np.linspace(rows[0][0],rows[-1][0],216 if head else 50));w,f,k=profile(rows,z);x=w*np.sin(t);c=np.cos(t);y=(k-f)/2-(k+f)/2*c
 if head:y=np.where(c>0,(k-f)/2-(k+f)/2*np.maximum(c,0)**.79+detail(x,z)*np.clip(c*3,0,1),y)
 return grid(n,np.stack([x,y,z],-1),m,True)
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
 u=np.linspace(0,1,65);h=np.sin(pi*u)**.77
 x=s*(.133+.355*u);base=.922+.034*u;top=base+.083*h;bottom=base-.055*h
 def eyeY(X,Z):
  U=(abs(X)-.133)/.355
  return face(X,Z)-.009-.061*np.maximum(0,1-((U-.5)*2)**2-((Z-.935-.034*U)/.083)**2)
 Z=bottom+(top-bottom)*np.linspace(0,1,18)[:,None];X=x+Z*0
 def patch(n,X,Y,Z,m):
  grid(n,np.stack([X,Y,Z],-1)[::s],m)
 patch('Sclera',X,eyeY(X,Z),Z,white)
 for rad,off,m in [(.083,.003,ink),(.073,.006,iris),(.046,.009,ink)]:
  X,Z=np.meshgrid(np.linspace(.302-rad,.302+rad,42),np.linspace(0,1,18));U=(X-.133)/.355;H=np.sin(pi*U)**.77;B=.922+.034*U;d=np.sqrt(np.maximum(0,rad**2-(X-.302)**2));lo=np.maximum(.951-d,B-.055*H);hi=np.minimum(.951+d,B+.083*H);Z=lo+Z*(hi-lo);X*=s;patch('Iris',X,eyeY(X,Z)-off,Z,m)
 for xx,zz,rr in [(s*.302-.026,.986,.015),(s*.302+.032,.932,.006)]:ball('Catchlight',(xx,eyeY(xx,zz)-.016,zz),(rr,.006,rr),light)
 for z,r,m in [(top,.013+.014*h,lid),(bottom,.007*h,lid),(top+.039*h,.004*h, lid)]:
  line('Lid',list(zip(x,eyeY(x,z)-.002,z)),r,m)
 line('Eyeliner',list(zip(x,eyeY(x,top)-.022,top)),.004+.011*h*(.45+u),ink)
 stroke(s*(.483+.073*u),.958+.029*u,.021,.012*(1-u),ink)
 stroke(s*(.139+.412*u),1.117+.05*np.sin(pi*u)-.008*u,.002,.015*(1-u)+.013*h,brow,'Brow')
 stroke(s*(.047+.086*u),.565+.011*np.sin(pi*u)+.009*u,.004,.009*h,dark)
u=np.linspace(-1,1,101);x=u*.225;H=1-u**2;base=.366+.03*u**2
for sign,m in [(1,lip),(-1,lip)]:
 z=base+sign*H*(.062-.017*G(u,.19) if sign==1 else .066)
 v=np.linspace(0,1,18)[:,None];Z=base+v*(z-base);X=x+Z*0
 grid('Lip',np.stack([X,face(X,Z)-.003-H*(.026*(1-v)+.019*np.sin(pi*v)),Z],-1)[::sign],m)
stroke(x,base,.006+H*.033,.008*H+.002,dark)
def lock(nodes,w,seed):
 t=np.linspace(0,1,66);P=spline(nodes,t);D=np.gradient(P,axis=0)
 def norm(a):return a/np.linalg.norm(a,axis=1)[:,None]
 A=norm(np.cross(D,[0,1,0]));B=norm(np.cross(A,D))
 W=(w*(.58+.53*np.sin(t*pi))*(1-t**5)+.001)[:,None]
 a=np.linspace(0,2*pi,26,endpoint=False)[None,:,None]
 grid('Wave',P[:,None,:]+W[:,None,:]*(A[:,None,:]*np.cos(a)+B[:,None,:]*np.sin(a)*.69),hair[seed%3],True)
 for j in range(12):
  a=random.uniform(-1.35,1.35)
  line('Strand',P+W*(A*sin(a)-B*cos(a)*.69),W[:,0]*.019,hair[random.choice([0,2,3,4])])
form('Crown',[[.78,.733,-.06,1.04],[1.22,.812,.48,1.09],[1.51,.805,.61,1.067],[1.82,.755,.646,.965],[2.06,.59,.478,.831],[2.255,.283,.119,.489],[2.294,.001,-.164,.165]],hair[0])
for s in [-1,1]:
 for i in range(15):
  t=i/14;y=.07+.82*t;X=s*(.765-.56*t**2);k=random.uniform(-.12,.1)
  lock([(-.18,.06+t*.36,2.21),(.55*X,y*.88,2.01),(X,y,1.44),(X+.06*s,y,.86),(X+.16*s+k,y,.26),(X+.071*s,y-.09,-.23+k),(X+s*.27,y-.112,-.66+k),(X+.14*s,y-.22,-1.14+k*3)],.19,i)
 for i in range(9):
  t=i/8;v=t*.63;k=random.uniform(-.08,.09);p=s==1
  lock([(-.244-.075*t,-.719+v,1.548+.68*t**.77),(( .126 if p else -.51),-.764+v,1.685+.56*t**.78+.45*k),((.642 if p else -.75),-.547+v,1.49+.42*t+k),(s*(.812+k),-.212+v,1.218+.14*t),(s*.849+1.7*k,(-.007 if p else -.312)+v,.788),(s*.977+1.9*k,-.135+v,.33),(s*.887+1.9*k,-.252+v,-.059),(s*1.04+1.65*k,-.364+v,-.515),(s*.87+k,-.524+v,-1.25+4*k)],.132,i)
 for i in range(6):
  a=i*.006
  line('Fringe',spline([(-.24,-.743,1.54),(.49*s,-.755+a,1.565+a),(.72*s,-.45-a,1.26),(.70*s,-.4-a,.909),(.788*s,-.31,.623-a*4)],np.linspace(0,1,64)),np.linspace(.009,.0001,64),hair[i%4])
def aim(o,target):o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
sc.world=b.data.worlds.new('Studio');sc.world.color=(.48,.42,.405)
for xyz,w,size in [((-3,-4,5),430,4),((4,-3,2),205,4),((1,2,4),565,3)]:
 b.ops.object.light_add(type='AREA',location=xyz);o=b.context.object;o.data.energy=w;o.data.shape='DISK';o.data.size=size;aim(o,(0,0,1))
b.ops.object.camera_add();cam=sc.camera=b.context.object;cam.data.type='ORTHO';cam.data.ortho_scale=3.74
sc.render.engine='CYCLES';sc.cycles.samples=10;sc.cycles.use_denoising=True
sc.render.resolution_x=640;sc.render.resolution_y=760;sc.render.resolution_percentage=100
for i,x in enumerate([0,4.3]):
 cam.location=(x,-7,1.23);aim(cam,(0,0,.66))
 sc.render.filepath=os.path.join(root,'view%d.png'%i)
 if i==0:b.context.preferences.filepaths.save_version=0;b.ops.wm.save_as_mainfile(filepath=os.path.join(root,'Qinghe.blend'))
 b.ops.render.render(write_still=True)

