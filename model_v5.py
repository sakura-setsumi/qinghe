import bpy as b, numpy as np, os, random
from mathutils import Vector,Quaternion
from math import sin,cos,pi
random.seed(4)
b.ops.wm.read_factory_settings(use_empty=True)
sc=b.context.scene
root=os.path.dirname(os.path.abspath(__file__))
def mat(name,c,r=.5):
 m=b.data.materials.new(name);m.use_nodes=True
 p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*c,1);p.inputs['Roughness'].default_value=r
 return m
skin=mat('Peach',(.78,.412,.307)); lid=mat('Warm',(.404,.152,.112)); lip=mat('Rose',(.62,.151,.132),.4);dark=mat('Shadow',(.136,.025,.023));ink=mat('Lash',(.018,.006,.006));brow=mat('Brow',(.064,.026,.018));white=mat('Ivory',(.94,.86,.81));iris=mat('Umber',(.085,.027,.009),.29);light=mat('Reflection',(2,2,2));jade=mat('Jade',(.042,.225,.193));gold=mat('Rice',(.85,.41,.08));cloth=mat('Cloud',(.83,.75,.59))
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
 if len(rows)<10:
  a=np.array(rows);return np.moveaxis(spline(a[:,1:],np.interp(z,a[:,0],np.linspace(0,1,len(a)))),-1,0)
 a=np.array(rows);x=a[:,0];y=a[:,1:];slopes=np.diff(y,axis=0)/np.diff(x)[:,None]
 m=np.vstack([slopes[0],(slopes[1:]+slopes[:-1])*.5,slopes[-1]])
 i=np.clip(np.searchsorted(x,z)-1,0,len(x)-2);dx=x[i+1]-x[i];u=np.clip((z-x[i])/dx,0,1)[...,None]
 return np.moveaxis(y[i]+u*u*(3-2*u)*(y[i+1]-y[i])+u*(1-u)*np.asarray(dx)[...,None]*((1-u)*m[i]-u*m[i+1]),-1,0)
rows=[[0,.003,.538,-.53],[.012,.072,.569,-.439],[.045,.142,.626,-.305],[.115,.251,.657,-.115],[.26,.402,.674,.27],[.48,.563,.70,.585],[.71,.676,.717,.796],[.93,.694,.694,.893],[1.16,.708,.724,.96],[1.45,.755,.727,.99],[1.71,.696,.618,.918],[1.95,.53,.425,.75],[2.1,.32,.18,.527],[2.18,.001,-.16,.161]]
def G(x,w):return np.exp(-(x/w)**2)
def mouth(a,z):
 u=a/.227;d=z-(.357+.034*u**2+.004*G(u,.21));w=np.maximum(.01,1-u**2)
 return d,w,np.where(d>0,.086-.013*G(u,.19),.087)*w**.72
def detail(x,z):
 a=np.abs(x)
 d,w,l=mouth(a,z)
 lips=w*(-.035*G(d-.044*w,.029)-.039*G(d+.048*w,.031)+.056*np.exp(-((d/(.027*w+.004))**4)))+.006*G(d+.092,.03)*G(x,.131)+.011*G(a-.224,.032)*G(z-.397,.029)
 nose=-.023*G(x,.044)*G(z-.565,.044)+.017*G(a-.081,.041)*G(z-.565,.02)+.009*G(a-.151,.021)*G(z-.587,.045)
 return lips+nose+(.066*G(a-.305,.195)*G(z-.97,.14)-.052*G(a-.377,.223)*G(z-.757,.158)-.032*G(a-.29,.23)*G(z-1.15,.11)-.103*G(x,.096)*G(z-.852,.314)-.132*G(x,.095)*G(z-.632,.102)-.052*G(a-.103,.058)*G(z-.586,.058)-.054*G(x,.244)*G(z-.399,.137)-.017*G(x,.196)*G(z-.138,.10))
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
  tint(.96/(1+np.exp(np.clip((abs(d)-l)/.007,-40,40)))*np.clip((.235-a)/.041,0,1),[.51,.066,.057])
  tint(np.exp(-(d/(.031*w+.004))**6)*np.clip((.23-a)/.032,0,1),[.044,.003,.004])
  tint(.69*G(a-.077,.039)*G(z-.566-.123*(a-.085),.009),[.092,.014,.01])
  tint(.24*G(a-.298,.157)*G(z-.866,.019),[.341,.09,.054])
  tint(.39*G(a-.31,.17)*G(z-1.126,.024),[.164,.068,.041])
  alpha=np.arctan2(z-1.275,.126-y);beta=np.arctan2(x,np.hypot(z-1.275,.126-y))
  fade=np.clip((alpha-.35+.09*G(abs(beta)-.81,.29))/.16,0,1)
  C*=1-.68*fade[...,None]
  v=o.data.color_attributes.new(name='Tone',type='FLOAT_COLOR',domain='POINT')
  v.data.foreach_set('color',np.dstack([C,np.ones_like(x)]).astype('f').ravel())
  col=nt.nodes.new('ShaderNodeVertexColor');col.layer_name='Tone';nt.links.new(col.outputs[0],bs.inputs[0])
  noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=220
  bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.13;bump.inputs['Distance'].default_value=.003
  nt.links.new(noise.outputs[0],bump.inputs['Height']);nt.links.new(bump.outputs[0],bs.inputs['Normal'])
  bs.inputs['Subsurface Weight'].default_value=.075;bs.inputs['Subsurface Scale'].default_value=.026
 return o
head=form('Qinghe',rows,skin,True)
form('Neck',[[-.63,.52,.36,.64],[-.37,.344,.209,.532],[.08,.314,.182,.49],[.55,.385,.242,.555]],skin)
form('Jacket',[[-1.75,1.56,.68,.9],[-.87,1.48,.628,.86],[-.68,1.243,.52,.757],[-.56,.81,.448,.653],[-.422,.483,.354,.59]],cloth)
form('Mandarin collar',[[-.52,.51,.395,.629],[-.39,.471,.355,.593],[-.23,.445,.321,.554],[-.226,.358,.246,.502]],jade)
enamel=mat('Upper incisors',(.53,.433,.347),.33)
X,V=np.meshgrid(np.linspace(-.167,.167,132),np.linspace(0,1,24))
rim=.354+.33*X**2+.003*np.cos(X*76)**12
Z=rim+.057*V
Y=-.729+1.43*X**2+.004*np.cos(X*38)**18+.012*np.exp(-V*16)
grid('Smile',np.stack([X,Y,Z],-1),enamel)
for s in [-1,1]:
 ball('Ear',(s*.717,.006,.738),(.112,.129,.228),skin);ball('Concha',(s*.757,-.097,.739),(.056,.029,.133),lid)
 ball('Stud',(s*.751,-.095,.586),(.034,.034,.036),gold)
 ball('Clasp',(s*.082,-.362,-.373),(.097,.038,.029),gold)
 def stroke(x,z,off,r,m,n='Detail'):
  line(n,list(zip(x,face(x,z)-off,z)),r,m)
 u=np.linspace(0,1,72);h=np.sin(pi*u)**.82
 def bounds(u):
  h=np.maximum(0,np.sin(pi*u))**.82;z=.926+.022*u
  return z+.067*h*(.97+.04*u),z-.037*h*(1.27-.47*u)
 x=s*(.132+.307*u);top,bottom=bounds(u)
 def eyeY(x,z):
  q=abs(x)-.285
  sphere=-.466+.31*q-np.sqrt(np.maximum(.001,.206**2-q*q-(z-.953)**2))
  base=face(x,z)-.006
  return base+.46*np.minimum(0,sphere-base)-.013*G(q,.119)
 v=np.linspace(0,1,22)[:,None]
 def patch(n,X,Y,Z,m):
  grid(n,np.stack([X,Y,Z],-1)[::s],m)
 Z=bottom+(top-bottom)*v;X=x+Z*0
 patch('Sclera',X,eyeY(X,Z),Z,mat('Pearl',(.342,.252,.228)))
 center=.281+s*.049
 for rad,off,m in [(.079,.002,ink),(.069,.004,iris),(.042,.006,ink)]:
  X=center+rad*(2*u-1);hi,lo=bounds((X-.132)/.307);D=np.sqrt(np.maximum(0,rad**2-(X-center)**2))
  lo=np.maximum(lo,.945-D);hi=np.minimum(hi,.945+D);Z=lo+v*(hi-lo);X=s*X+Z*0
  patch('Iris',X,eyeY(X,Z)-off,Z,m)
 for j in range(100):
  a=j*pi/50;radius=np.linspace(.043,random.uniform(.054,.068),10)
  X=s*(center+radius*cos(a));Z=.945+radius*sin(a)
  hi,lo=bounds((abs(X)-.132)/.307);ok=(Z>lo)&(Z<hi)
  if ok.sum()>2:line('Iris fibres',list(zip(X[ok],eyeY(X,Z)[ok]-.005,Z[ok])),.00083,brow if j%2 else dark)
 for xx,zz,rr in [(s*center-.021,.966,.009),(s*center+.026,.923,.003)]:ball('Catchlight',(xx,eyeY(xx,zz)-.011,zz),(rr,.004,rr),light)
 for z,sz in [(top,.064),(bottom,-.055)]:
  Z=z+sz*h*v;X=x+0*Z
  Y=face(X,Z)-.001-(face(x,z)-eyeY(x,z)+.006*h)*(1-v)**2.1
  grid('Lids',np.stack([X,Y,Z],-1)[::s if sz>0 else -s],lid if sz>0 else mat('Under eye',(.675,.324,.229)))
 line('Lash',list(zip(x,eyeY(x,top)-.01*h,top)),.001+.0095*h*(.6+u),ink)
 stroke(s*(.431+.047*u),.948+.015*u,.013,.004*(1-u),ink)
 for j in range(36):
  i=33+j;line('Lash',list(zip(x[i]+s*u*.026,eyeY(x[i],top[i])-.007-.023*u,top[i]+u**2*random.uniform(.013,.034))),.0017*(1-u),ink)
 Z=top+.028*h
 line('Crease',list(zip(x,face(x,Z)-.001-(face(x,top)-eyeY(x,top)+.009*h)*.216,Z)),.00125*h,lid)
 for j in range(228):
  t=j/254;U=t+u*random.uniform(.053,.101);X=s*(.137+.401*U);Z=1.121+.043*np.sin(pi*U)-.027*U+(.057*(1-t*.62))*(.36*(u-.5)+random.uniform(-.39,.39))
  stroke(X,Z,.003,.00174*(1-t*.51)*np.sin(pi*u)**.45,brow,'Brow')

# Sample the actual head surface in sagittal / lateral angular coordinates.
sin,cos=np.sin,np.cos
A,B=np.meshgrid(np.linspace(-1.1,4.1,481),np.linspace(-1.56,1.56,361))
D=np.stack([sin(B),-cos(A)*cos(B),sin(A)*cos(B)],-1)
origin=np.array([0,.126,1.275])
ztable=np.linspace(0,2.18,4000)
dims=profile(rows,ztable)
lo=np.zeros_like(A);hi=lo+1.38
for _ in range(18):
 r=(lo+hi)*.5;X,Y,Z=np.moveaxis(origin+D*r[...,None],-1,0)
 W,F,K=[np.interp(Z,ztable,y) for y in dims]
 c=np.sqrt(np.maximum(0,1-(X/W)**2))
 inside=(abs(X)<W)&(Y>(K-F)*.5-(K+F)*.5*c**.79+detail(X,Z)*np.clip(3*c,0,1))&(Y<(K-F)*.5+(K+F)*.5*c)&(Z<2.18)
 lo=np.where(inside,r,lo);hi=np.where(inside,hi,r)
def scalp(a,q,lift):
 x=np.clip((a+1.1)*480/5.2,0,479.999);y=np.clip((q+1.56)*360/3.12,0,359.999)
 i=x.astype(int);j=y.astype(int);x=x-i;y=y-j
 rad=(1-y)*((1-x)*lo[j,i]+x*lo[j,i+1])+y*((1-x)*lo[j+1,i]+x*lo[j+1,i+1])
 return origin+np.stack([sin(q),-cos(a)*cos(q),sin(a)*cos(q)],-1)*(rad+lift)[...,None]
rng=np.random.default_rng(2026)
def groom(name,P,R,m):
 n,k,_=P.shape
 # Guide long tips around the jacket.
 x,y,z=np.moveaxis(P,-1,0)
 zone=np.clip((-z-.23)/.46,0,1);zone=zone*zone*(3-2*zone)
 side=np.tanh((P[:,int(k*.62),1:2]-.05)*18)
 y+=zone*(np.where(side<0,np.minimum(-.71,y),np.maximum(1.,y))-y)
 d=b.data.hair_curves.new(name);o=b.data.objects.new(name,d);sc.collection.objects.link(o)
 d.add_curves([k]*n);d.attributes['position'].data.foreach_set('vector',np.ascontiguousarray(P,dtype='f').ravel())
 d.attributes.new('radius','FLOAT','POINT').data.foreach_set('value',np.ascontiguousarray(R,dtype='f').ravel())
 d.materials.append(m);d.surface=head;d.update_tag()
def edge(q):
 return np.interp(abs(q),[0,.18,.37,.56,.74,.94,1.08,1.22,1.43],[.385,.4,.39,.347,.302,.168,-.08,-.34,-.77])+.013*sin(18*q)+.009*sin(35*q)
def part(a):
 return -.32+.18*(a-.36)+.009*sin(a*23)+.003*sin(a*57)
def hairmat(name,k):
 m=mat(name,(.014*k,.0068*k,.0048*k),.51)
 p=m.node_tree.nodes.get('Principled BSDF')
 p.inputs['Specular IOR Level'].default_value=.23
 return m
shades=[hairmat('Espresso',.54),hairmat('Chestnut',1.28),hairmat('Fine strands',2.33)]
def grow(s,n,layer,shade):
 def ran(l=0,h=1):return rng.uniform(l,h,(n,1))
 # Each follicle starts just inside the skin. Density tapers towards temples.
 if layer=='Part':
  a=ran(.35,2.17);q=part(a)+s*(-.009+ran()**1.63*.32)
 elif layer=='Hairline':
  q=ran(-.305,1.25) if s==1 else ran(-1.25,-.332)
  a=edge(q)+ran(-.034,.155)
 elif layer=='Down':
  q=ran(-.305,1.26) if s==1 else ran(-1.26,-.332)
  a=edge(q)+ran(-.091,.025)
 else:
  a=ran(.25,3.52);q=part(np.minimum(2.,a))+s*ran(.017,1.17)
  a=np.maximum(a,edge(q)+ran(.0,.048))
 if layer!='Down':a=np.maximum(a,edge(q)-ran(0,.022))
 phase=ran(0,6.28);curl=ran(.75,1.3)
 u=np.linspace(0,1,38)[None,:]
 if layer=='Down':
  f=ran(.04,.31);A=a+f*u*.51+.021*sin(5*u+phase)*u;Q=q+s*f*u*ran(.29,1.42)
  P=scalp(A,Q,-.002+.07*sin(u*2.3)*ran(.18,1))
  groom(layer,P,ran(.00055,.00112)*(1-u**1.4),shades[shade]);return
 # Bend the strands toward the ear or the back of the neck.
 back=np.clip((a-1.24)/1.49,0,1);back=back*back*(3-2*back)
 angle=np.clip(.24+.79*(a-.4)+.3*s*q+.13*sin(5*a)+ran(-.105,.105),-.33,2.9)
 endQ=s*(1.18-.41*back+.065*sin(6*a)+ran(-.081,.081))
 endA=np.maximum(a-.24,angle)+.21+.32*back
 endA=np.where(a<.76,angle+.27,endA)
 bq=(1-u)*q+u*endQ
 ba=a+(endA-a)*u**1.55
 lift=ran(.048,.184)*(.82+.16*sin(11*a+q*2))
 if layer=='Part':lift+=.064+.067*(s>0)*G(a-.66,.33)
 if layer=='Hairline':lift*=.62
 lift*=1-.49*back
 rise=(1-np.exp(-u*6))
 ba+=rise*(.053*sin(4*u+phase)+.085*sin(4*u)*np.exp(-((a-.52)/.36)**2)+.025*sin(13*u+phase))
 bq+=rise*.025*sin(8*u+phase)
 P=scalp(ba,bq,-.0035+rise*(lift+.015*sin(11*u+phase)))
 # Flow into loose clumps with staggered lengths and soft tapered tips.
 T=P[:,-1,:];X,Y,Z=[T[:,j:j+1] for j in range(3)]
 phi=np.arctan2(Y-.126,s*X);r0=np.hypot(Y-.126,X)
 v=np.linspace(0,1,45)[None,1:]
 L=Z+ran(1.35,2.02)+.12*sin(phi*7)
 wave=.134*curl*sin(v*11+.8*sin(phi*5)+.53*sin(phase)+.21*s)
 theta=phi-(.81-.22*s)*v**1.02*np.exp(-((phi-.17)/.62)**2)+.092*sin(9*v+phase)*v
 R=r0+(1-np.exp(-v*7))*(1.013-r0+wave+.037*sin(20*v+phase))+.24*v**2
 Q=np.stack([s*R*cos(theta),.126+R*sin(theta),Z-L*v],-1)
 P=np.concatenate([P,Q],axis=1)
 for _ in range(6):
  P[:,31:45]=.25*P[:,30:44]+.5*P[:,31:45]+.25*P[:,32:46]
 t=np.linspace(0,1,P.shape[1])[None,:]
 radius=ran(.00155,.0031)*(.74 if layer=='Hairline' else 1)*(.74 if shade==2 else 1)
 groom(layer,P,radius*(1-t**4)*(.74+.26*np.minimum(t*21,1)),shades[shade])
for s in [-1,1]:
 for layer,count in [('Mass',4230),('Part',1770),('Hairline',1290),('Down',910)]:
  for j,f in enumerate([.66,.26,.08]):grow(s,int(count*f),layer,j)

# Additional tapered groups are rooted on the temple and front hairline.
for s in (-1,1):
 for j in range(12):
  n=35 if j<6 else 19
  U=np.linspace(0,1,68)
  q=s*(.76+.029*j)+rng.normal(0,.02,n)
  a=edge(q)+rng.normal(.026,.025,n)
  start=scalp(a,q,-.003)
  paths=[]
  for pt in start:
   x,y,z=pt
   k=rng.uniform(-.029,.029)
   t=.024*j
   if j<6:
    nodes=[pt,(x+s*.056,y-.018,z-.043),(s*(.68+t*.49+k),-.44+k,1.056+k),(s*(.691+t*.42+k),-.359+k,.827+t),(s*(.736+k),-.262+k,.497+1.9*t+2*k)]
   else:
    dx=.066*sin(j*2.6)+k
    nodes=[pt,(x+s*.049,y-.055,z-.035),(s*(.769+dx),-.48+k,1.073+k),(s*(.829+dx),-.495+k,.75+dx),(s*(.91+dx),-.45+k,.433),(s*(.827+dx),-.538+k,.112+dx),(s*(.844+dx),-.672+k,-.307+dx),(s*(1.024+dx),-.83+k,-.648+dx),(s*(.904+dx),-.912+k,-1.28+4*dx)]
   paths.append(spline(nodes,U))
  groom('Temple',np.asarray(paths),rng.uniform(.00064,.00188,(n,1))*(1-U**2),shades[j%3])
 for j in range(9):
  n=17;U=np.linspace(0,1,85)
  a=rng.uniform(.37,.58,n);q=part(a)+s*rng.uniform(.006,.156,n);a=np.maximum(a,edge(q)-.011)
  start=scalp(a,q,-.002)
  paths=[]
  for pt in start:
   x,y,z=pt
   k=rng.uniform(-.035,.035)
   depth=.099*sin(3*j)+k+rng.uniform(-.035,.035)
   left=s<0
   nodes=[pt,(x+s*.066,y-.042,z+.088+k),(-.594 if left else .124,-.773+depth*.86,1.62+.021*j+depth*.84),(-.766 if left else .604,-.618+depth,1.341+.031*j+depth*1.2),(s*(.746+depth),-.388+depth,1.034+.023*j),(s*(.819+depth),-.324+depth,.698+depth)]
   if left or j%3==1:
    nodes.extend([(s*(.977+depth),-.394+k,.32+depth),(s*(.809+depth),-.484+k,-.017+depth),(s*(.913+depth),-.76+k,-.444),(s*(1.02+depth),-.883+k,-.775+depth),(s*(.866+depth),-.978+k,-1.24+3*depth)])
   paths.append(spline(nodes,U))
  groom('Sweep',np.asarray(paths),rng.uniform(.00054,.00137,(n,1))*(1-U**3),shades[j%3])
def aim(o,target):o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
sc.world=b.data.worlds.new('Studio');sc.world.color=(.48,.42,.405)
for xyz,w,size in [((-3,-4,5),490,4),((4,-3,2),127,4),((1,2,4),395,3)]:
 b.ops.object.light_add(type='AREA',location=xyz);o=b.context.object;o.data.energy=w;o.data.shape='DISK';o.data.size=size;aim(o,(0,0,1))
b.ops.object.camera_add();cam=sc.camera=b.context.object;cam.data.type='ORTHO';cam.data.ortho_scale=3.74
sc.render.engine='CYCLES';sc.cycles.samples=14;sc.cycles.use_denoising=True
sc.render.resolution_x=800;sc.render.resolution_y=950;sc.render.resolution_percentage=100
for a in b.context.screen.areas:
 if a.type=='VIEW_3D':
  a.spaces.active.region_3d.view_perspective='CAMERA'
  a.spaces.active.overlay.show_overlays=False
  a.spaces.active.shading.color_type='MATERIAL'
for m in b.data.materials:
 if m.use_nodes and m.node_tree.nodes.get('Principled BSDF'):m.diffuse_color=m.node_tree.nodes.get('Principled BSDF').inputs[0].default_value
cam=sc.camera
cam.location=(3.5,-7,1.09)
cam.rotation_euler=((Vector((0,-.35,1.018))-cam.location).to_track_quat('-Z','Y')@Quaternion((0,0,1),-.337)).to_euler()
cam.data.type='PERSP'
cam.data.lens=121
sc.render.resolution_x=600
sc.render.resolution_y=706
sc.cycles.samples=10
sc.render.filepath=os.path.join(root,'v5-portrait.png')
b.context.preferences.filepaths.save_version=0
b.ops.wm.save_as_mainfile(filepath=os.path.join(root,'Qinghe-v5-study.blend'))
b.ops.render.render(write_still=True)
