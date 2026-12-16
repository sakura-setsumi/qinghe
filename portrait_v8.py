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

from mathutils.bvhtree import BVHTree
# Work on the V7 quad cage. Preserve its contour keys and hair.
def attr(me,name,val):
 c=me.color_attributes.get(name) or me.color_attributes.new(name=name,type='FLOAT_COLOR',domain='POINT')
 c.data.foreach_set('color',np.column_stack([val,np.ones(len(val))]).astype('f').ravel())
def colorNode(nt,name):
 c=nt.nodes.new('ShaderNodeVertexColor');c.layer_name=name;return c.outputs[0]
def group(name):
 idx=o.vertex_groups[name].index
 return np.array([next((g.weight for g in v.groups if g.group==idx),0) for v in o.data.vertices])
x,y,z=P.T;a=abs(x)
f=smooth((D-1.06)/.14)
eye=f*G(a-.288,.188)*G(z-.947,.12)
mouth=f*G(z-.353,.131)*G(a,.206)
detail=np.zeros_like(P)
# Taper both canthi, curve lower lid, bring the lid margin forward.
detail[:,2]=f*(.013*G(a-.155,.043)*G(z-.906,.031)-.008*G(a-.159,.053)*G(z-.957,.037)+.010*G(a-.41,.068)*G(z-.911,.04)+.007*G(a-.37,.059)*G(z-.893,.034)-.004*G(a-.25,.079)*G(z-.897,.029)+-.002*G(a-.32,.102)*G(z-.998,.041)+.005*G(a-.278,.091)*G(z-.895,.035))
detail[:,0]=np.sign(x)*eye*(.019*G(a-.423,.047)-.015*G(a-.149,.04))
detail[:,1]=-f*(.003*G(a-.288,.128)*G(z-.878,.03)-.0012*G(a-.291,.133)*G(z-.843,.029))
# Lip tubercle, Cupid's bow, lower lip roll and soft corners.
detail[:,1]+=mouth*(.017*G(z-.424,.051)-.009*G(z-.389,.021)*G(a,.056)-.012*G(z-.31,.032)*G(a,.125))
detail[:,2]+=f*(.0045*G(a-.054,.035)*G(z-.421,.026)-.004*G(x,.028)*G(z-.422,.026)+.009*G(a-.191,.051)*G(z-.351,.043))
neutral=P+detail
smile=S+detail
smile[:,2]+=f*(-.012*G(a-.188,.045)*G(z-.363,.052)+.006*G(a-.251,.045)*G(z-.397,.047)+.009*G(x,.128)*G(z-.32,.036))
smile[:,1]+=f*(-.013*G(a-.199,.047)*G(z-.358,.055)-.007*G(a-.342,.106)*G(z-.784,.091))
smile[:,0]-=.002*np.sign(x)*G(a-.193,.045)*mouth
for k in o.data.shape_keys.key_blocks:
 co=smile if k==key else np.array([pt.co[:] for pt in k.data])+detail
 k.data.foreach_set('co',np.ascontiguousarray(co,dtype='f').ravel())
# Painted masks for skin tone, lip moisture, orbital shading and cheek texture.
old=np.array([v.color[:] for v in o.data.color_attributes['Tone'].data])[:,:3]
C=old.copy()
def paint(w,c):
 u=np.clip(f*w,0,1)[:,None];C[:]=C*(1-u)+u*np.array(c)
paint(.28*G(a-.382,.186)*G(z-.704,.152),(.865,.259,.191))
paint(.11*G(a-.209,.12)*G(z-.842,.057),(.536,.196,.139))
paint(.51*G(a-.29,.148)*G(z-.901,.016),(.303,.072,.061))
paint(.48*G(a-.287,.149)*G(z-1.013,.023),(.222,.064,.045))
paint(.48*G(a-.155,.027)*G(z-.921,.024),(.525,.099,.089))
delta=H-(5.297+.004*G(A-.1,.062))
width=np.sqrt(np.maximum(0,1-(A/.208)**2))
lip=smooth((width*np.where(delta>0,.081,.078)-abs(delta)+.015)/.027)*smooth((.224-A)/.042)
paint(.85*lip,(.512,.092,.089))
paint(.46*lip*G(delta-.037,.041),(.397,.054,.046))
paint(.44*lip*G(delta+.046,.031),(.644,.114,.104))
paint(.83*G(delta,.014)*smooth((.208-A)/.039),(.119,.012,.013))
paint(.55*G(A-.194,.036)*G(delta,.016),(.255,.045,.034))
attr(o.data,'Tone',C)
dewy=np.clip(lip*.51+.34*G(z-.628,.106)*G(x,.149)+.29*G(z-.734,.092)*G(a-.379,.152)+.62*G(z-.9,.012)*G(a-.293,.131),0,1)*f
cheeks=G(z-.731,.138)*(.79*G(a-.379,.222)+.59*G(a,.145))*f
attr(o.data,'Detail',np.stack([dewy,cheeks,lip*f],-1))
skin=o.data.materials[0]
nt=skin.node_tree;link=nt.links.new
bs=nt.nodes.get('Principled BSDF')
for n in list(nt.nodes):
 if n.type not in ['BSDF_PRINCIPLED','OUTPUT_MATERIAL']:nt.nodes.remove(n)
def node(kind,x,y):
 n=nt.nodes.new('ShaderNode'+kind);n.location=x,y;return n
def conn(s,x):
 if isinstance(x,(int,float,tuple)):s.default_value=x
 else:link(x,s)
def calc(op,a,b,x,y):
 n=node('Math',x,y);n.operation=op;conn(n.inputs[0],a);conn(n.inputs[1],b);return n.outputs[0]
def mix(a,b,t,x,y,op='MIX'):
 m=node('MixRGB',x,y);m.blend_type=op;conn(m.inputs[0],t);conn(m.inputs[1],a);conn(m.inputs[2],b);return m.outputs[0]
def noise(scale,y,detail):
 n=node('TexNoise',-1220,y);n.inputs['Scale'].default_value=scale;n.inputs['Detail'].default_value=detail
 link(coords,n.inputs[0]);return n.outputs[0]
def ramp(v,lo,hi,c1,c2,x,y):
 n=node('ValToRGB',x,y);a,b=n.color_ramp.elements;a.position=lo;b.position=hi;a.color=(*c1,1);b.color=(*c2,1);link(v,n.inputs[0]);return n.outputs[0]
coords=node('TexCoord',-1510,150).outputs['Object']
tone=colorNode(nt,'Tone');tone.node.location=(-480,840)
mask=colorNode(nt,'Detail');mask.node.location=(-1220,-270)
sep=node('SeparateColor',-955,-240);link(mask,sep.inputs[0]);wet,blush,rouge=sep.outputs[:3]
cloud=noise(12,815,4);grain=noise(87,470,3);pore=noise(169,-660,2)
mottle=ramp(cloud,.28,.74,(1.05,.929,.91),(.949,1.052,1.064),-930,823)
tint=mix(tone,mottle,.91,-238,779,'MULTIPLY')
dust=ramp(grain,.636,.75,(0,0,0),(1,1,1),-924,470)
amount=calc('MULTIPLY',calc('MULTIPLY',dust,blush,-581,450),.48,-386,421)
baseTint=mix(tint,(.311,.077,.037,1),amount,0,660)
# Subtle diffuse breakup that remains visible when the render is denoised.
variation=ramp(grain,.23,.77,(.89,.84,.82),(1.11,1.117,1.12),-666,1134)
color=mix(baseTint,variation,.43,245,951,'MULTIPLY')
link(color,bs.inputs[0])
rough=calc('ADD',calc('MULTIPLY',grain,.175,-420,120),.393,-168,118)
link(calc('SUBTRACT',rough,calc('MULTIPLY',wet,.192,-424,-174),50,88),bs.inputs['Roughness'])
bs.inputs['Subsurface Weight'].default_value=.138;bs.inputs['Subsurface Scale'].default_value=.032
bs.inputs['Coat Weight'].default_value=.035;bs.inputs['Coat Roughness'].default_value=.36
bump=node('Bump',40,-440);bump.inputs['Distance'].default_value=.005;bump.inputs['Strength'].default_value=.33
link(mix(pore,grain,.23,-280,-470),bump.inputs['Height']);link(bump.outputs[0],bs.inputs['Normal'])
bs.location=(344,430);nt.nodes.get('Material Output').location=(693,430)

b.context.view_layer.update()
for ob in list(sc.objects):
 if ob.name.startswith(('Glint','Limbus','Iris','Pupil','Upper lashes','Eyelash','Incisors')):b.data.objects.remove(ob,do_unlink=True)
enamel=mat('Enamel',(.64,.546,.472),.335)
enamel.node_tree.nodes.get('Principled BSDF').inputs['Subsurface Weight'].default_value=.09
# Rounded, separate upper incisors and canines along a dental arch.
for s in [-1,1]:
 for j,(cx,w,bottom) in enumerate([(.0395,.0392,.354),(.111,.032,.362),(.167,.024,.377)]):
  t,v=np.meshgrid(np.linspace(0,2*pi,44,endpoint=False),np.linspace(-pi/2,pi/2,30))
  def soft(a,p):return np.sign(a)*abs(a)**p
  X=cx*s+w*soft(np.cos(t),.52)*soft(np.cos(v),.5)
  Z=bottom+.039+.039*soft(np.sin(v),.53)+.004*(X-s*cx)*s/w
  Y=-.659+2.25*X**2+.026*soft(np.sin(t),.53)*soft(np.cos(v),.48)
  grid('Enamel '+str(j),np.stack([X,Y,Z],-1),enamel,True)
lash=mat('Brown-black',(.026,.006,.004),.56)
vellus=mat('Fine lashes',(.062,.022,.016),.55)
light=mat('Eye reflection',(1.2,1.12,1.04),.17)
light.node_tree.nodes.get('Principled BSDF').inputs['Emission Color'].default_value=(1,.88,.76,1)
light.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value=.43
def iris(s,pivot):
 eye=next(ch for ch in pivot.children if ch.name.startswith('Eye'))
 m=eye.data.materials[0].node_tree.nodes.get('Principled BSDF')
 m.inputs[0].default_value=(.418,.338,.317,1);m.inputs['Roughness'].default_value=.25
 axis=np.array(Vector((.352-.036*s,-1,.008)).normalized().to_track_quat('Z','Y').to_matrix())
 # Radiating fibres and a gradient from the pupil to a darker limbal ring.
 angle,r=np.meshgrid(np.linspace(0,2*pi,240,endpoint=False),np.linspace(.074,.00001,41))
 bright=np.clip(.56-.43*np.sin(angle),0,1)
 ribs=.17*np.sin(67*angle+56*r)+.18*np.sin(113*angle-64*r)+.14*np.cos(38*angle+96*r)
 f=(1+.59*bright+ribs)*smooth((.072-r)/.014)*smooth((r-.036)/.006)
 C=np.array([.009,.004,.003])+f[...,None]*np.array([.04,.012,.005])
 C+=G(r-.045,.004)[...,None]*np.array([.022,.009,.002])
 C[r<.036]=(.004,.002,.002)
 iris=mat('Amber iris',(.063,.022,.013),.247);nodes=iris.node_tree
 shader=nodes.nodes.get('Principled BSDF')
 nodes.links.new(colorNode(nodes,'Fibres'),shader.inputs[0]);shader.inputs['Coat Weight'].default_value=.23;shader.inputs['Coat Roughness'].default_value=.126
 Z=np.sqrt(.152**2-r**2)+.0024*(1-(r/.074)**2)
 arr=np.stack([r*np.cos(angle),r*np.sin(angle),Z],-1)@axis.T
 ring=grid('Iris',arr,iris,True);ring.parent=pivot;attr(ring.data,'Fibres',C.reshape(-1,3))
 for dx,dz,w in [(-.023,.024,.0066),(-.014,.028,.0023),(.023,-.017,.0021)]:
  spot=ball('Glint',axis@np.array([dx,dz,np.sqrt(.154**2-dx**2-dz**2)]),(w,.0029,w*.86),light);spot.parent=pivot
upper=pairs([6847,6886,6844,6841,6838,6785,6784,6790,6793,6796,6799,6802,6805])
lower=pairs([6853,6856,6837,6834,6831,6828,6825,6820,6817,6814,6811,6808])
def resample(P,u):
 p=spline(P,np.linspace(0,1,161))
 length=np.cumsum(np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1)])
 return np.stack([np.interp(u,length/length[-1],q) for q in p.T],1)
def anim_curve(name,points,r,material,shift):
 ob=line(name,points,r,material)
 ob.shape_key_add(name='Basis');shape=ob.shape_key_add(name='Smile',from_mix=False)
 for v,t in zip(shape.data,points+shift):v.co=t
 dr=shape.driver_add('value').driver;dr.type='AVERAGE'
 var=dr.variables.new();var.name='smile';var.type='SINGLE_PROP';target=var.targets[0];target.id_type='KEY';target.id=o.data.shape_keys;target.data_path='key_blocks["Smile"].value'
for i,s in enumerate([-1,1]):
 pivot=next(p for p in targets if p.location.x*s>0)
 iris(s,pivot)
 u=np.linspace(0,1,96)
 for n,loop in enumerate([upper[i],lower[i]]):
  a=resample(neutral[loop],u);q=resample(smile[loop],u)-a
  a[:,1]-=.004
  if n==0:
   a[:,2]+=.002
   anim_curve('Upper lashes',a,.0095*np.sin(pi*u)**.71*(.42+u),lash,q)
  for t in np.linspace(.123 if not n else .26,.996,53 if not n else 26):
   j=int(t*95);w=np.linspace(0,1,8)
   fac=random.uniform(.63,1.16)*(.7+.42*t)
   d=np.stack([s*w*(.038*t-.009),-.034*w,.011*w+.022*w**2],1)*fac
   if n:d*=np.array([.66,.55,-.47])
   anim_curve('Lower lash' if n else 'Upper lash',a[j]+d,(.00082 if n else .00136)*(1-w**1.4),vellus if n else lash,np.tile(q[j],(8,1)))
for collection in ['Eyes','Brows and lashes']:
 for ob in list(sc.collection.objects):
  if (ob.parent in targets and collection=='Eyes') or (ob.type=='CURVE' and collection!='Eyes'):
   b.data.collections[collection].objects.link(ob);sc.collection.objects.unlink(ob)
b.context.preferences.filepaths.save_version=0
preview='--draft' in sys.argv
if preview:
 sc.render.resolution_percentage=78;sc.cycles.samples=5
else:
 sc.cycles.samples=14
 sc.render.resolution_percentage=100
 sc.render.filepath=os.path.join(root,'v8-portrait.png')
 b.ops.wm.save_as_mainfile(filepath=os.path.join(root,'Qinghe-v8.blend'))
def render(name):
 sc.render.filepath=os.path.join(root,('draft8-' if preview else 'v8-')+name+'.png')
 b.ops.render.render(write_still=True)
render('portrait')
for p in targets:p.rotation_euler.z=-.342
key.value=0
cam.location=(0,-8,1.105);cam.rotation_euler=(Vector((0,0,.701))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=76
render('front')
cam.location=(-5.9,-5,1.24);cam.rotation_euler=(Vector((0,-.17,.91))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=91
render('side')

