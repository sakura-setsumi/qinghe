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
def prepare():
 keys.key_blocks['Smile'].value=0;rig['Look X']=0.;rig['Look Z']=0.;rig.update_tag()
 b.context.view_layer.update()
 evaluated=head.evaluated_get(b.context.evaluated_depsgraph_get());md=evaluated.data
 md.calc_loop_triangles()
 verts=read(md.vertices,'co',3);norm=read(md.vertices,'normal',3)
 loops=read(md.loop_triangles,'loops',3,np.int32)
 tri=read(md.loop_triangles,'vertices',3,np.int32)
 pos=read(md.uv_layers[uvname].data,'uv',2)[loops]*N-.5
 pos[:,:,1]=N-1-pos[:,:,1]
 tree=BVHTree.FromPolygons(verts.tolist(),tri.tolist(),all_triangles=True)
 # Short-range, cosine-weighted hemisphere occlusion for the neutral face.
 ao=np.ones(len(verts),'f');rays=16
 for idx,(co,no) in enumerate(zip(verts,norm)):
  if co[1]>.15 and abs(co[0])<.55:continue
  n=Vector(no);rot=n.to_track_quat('Z','Y');origin=Vector(co)+n*.00145
  total=0.
  for j in range(rays):
   angle=2.39996323*j+(idx%31)*.20268;v=(j+.5)/rays;q=math.sqrt(v)
   dist=tree.ray_cast(origin,rot@Vector((q*math.cos(angle),q*math.sin(angle),math.sqrt(1-v))),.108)[3]
   if dist is not None:total+=1-dist/.108
  ao[idx]=1-.80*total/rays
 props=np.column_stack([verts,read(md.attributes['Tone'].data,'color',4)[:,:3],read(md.attributes['Detail'].data,'color',4)[:,:3],ao])
 print('AO',np.percentile(ao,[0,10,50,100]),flush=True)
 return pos,tri,props
pos,tri,props=prepare()
ymin=pos[:,:,1].min(1);ymax=pos[:,:,1].max(1)
def raster(y0,y1):
 span=y1-y0;buf=np.zeros((span,N,10),'f');valid=np.zeros((span,N),bool)
 selected=np.flatnonzero((ymax>=y0)&(ymin<y1))
 # Vectorised barycentric rasterisation in batches bounded by the size of a tile.
 for part in range(0,len(selected),1200):
  idx=selected[part:part+1200];p=pos[idx]
  start=np.maximum(np.ceil(p.min(1)).astype(int),[0,y0])
  stop=np.minimum(np.floor(p.max(1)).astype(int)+1,[N,y1])
  w,h=np.maximum(stop-start,0).T;count=w*h
  lookup=np.repeat(np.arange(len(idx)),count)
  if not len(lookup):continue
  offset=np.arange(len(lookup))-np.repeat(count.cumsum()-count,count)
  x=start[lookup,0]+offset%w[lookup];y=start[lookup,1]+offset//w[lookup]
  (ax,ay),(bx,by),(cx,cy)=p.transpose(1,2,0)
  det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
  inv=np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1e-9)
  dx=x-cx[lookup];dy=y-cy[lookup]
  u=(((by-cy)*inv)[lookup]*dx+((cx-bx)*inv)[lookup]*dy)
  v=(((cy-ay)*inv)[lookup]*dx+((ax-cx)*inv)[lookup]*dy)
  ok=(u>=-1e-5)&(v>=-1e-5)&(u+v<=1.00001)&(inv[lookup]!=0)
  x=x[ok];y=y[ok]-y0;u=u[ok,None].astype('f');v=v[ok,None].astype('f')
  a,b,c=tri[idx[lookup[ok]]].T
  buf[y,x]=props[a]*u+props[b]*v+props[c]*(1-u-v)
  valid[y,x]=True
 # Propagate skin attributes beyond UV edges before filtering.
 for step in range(pad):
  for axis,d in [(1,1),(1,-1),(0,1),(0,-1)]:
   mask=np.roll(valid,d,axis)&~valid
   if axis==0:mask[0 if d==1 else -1,:]=False
   else:mask[:,0 if d==1 else -1]=False
   iy,ix=mask.nonzero()
   buf[iy,ix]=buf[(iy-(d if axis==0 else 0))%span,(ix-(d if axis==1 else 0))%N]
   valid[iy,ix]=True
 return buf,valid

class Writer:
 def __init__(self,name,channel):
  self.f=open(out/(name+'.png.part'),'wb');self.f.write(b'\x89PNG\r\n\x1a\n');self.enc=zlib.compressobj(3)
  self.chunk(b'IHDR',struct.pack('>IIBBBBB',N,N,8,2 if channel==3 else 0,0,0,0))
 def chunk(self,key,data):
  self.f.write(struct.pack('>I',len(data))+key+data+struct.pack('>I',zlib.crc32(key+data)))
 def rows(self,a):
  p=np.uint8(np.clip(a.reshape(len(a),-1)*255+.5,0,255))
  diff=p.copy();ch=p.shape[1]//N;diff[:,ch:]-=p[:,:-ch]
  data=self.enc.compress(np.column_stack((np.ones(len(p),np.uint8),diff)).tobytes())
  if data:self.chunk(b'IDAT',data)
 def finish(self):
  self.chunk(b'IDAT',self.enc.flush());self.chunk(b'IEND',b'');self.f.close()
  path=Path(self.f.name);path.replace(path.with_suffix(''))
maps={s:Writer(s,c) for s,c in [('BaseColor',3),('Normal',3),('MicroNormal',3),('Roughness',1),('Subsurface',1),('AO',1)]}
rng=np.random.default_rng(83)
lut=rng.random(1048576,dtype='f')
def rand(u,v,k):return lut[(u*3877+v*6271+k*12497)&1048575]
def noise(x,y,k):
 i=np.floor(x).astype('i');j=np.floor(y).astype('i')
 a=x-i.astype('f');b=y-j.astype('f');a*=a*(3-2*a);b*=b*(3-2*b)
 return ((1-a)*rand(i,j,k)+a*rand(i+1,j,k))*(1-b)+((1-a)*rand(i,j+1,k)+a*rand(i+1,j+1,k))*b-.5
def G(t,r):return np.exp(-np.minimum((t/r)**2,32))
def pores(x,y,k):
 i=np.floor(x).astype('i');j=np.floor(y).astype('i')
 dx=x-i.astype('f')-.21-.58*rand(i,j,k)
 dy=y-j.astype('f')-.21-.58*rand(i,j,k+1)
 r=(dx*dx+dy*dy*1.21)/(.008+.021*rand(i,j,k+2))
 return np.exp(-r)*(.21+.79*rand(i,j,k+3))
def normal(height):
 dy,dx=np.gradient(height)
 axis=np.stack([-dx,dy,np.ones_like(dx)],-1)
 return .5+.5*axis/np.sqrt((axis**2).sum(2,keepdims=True))
for start in range(0,N,tile):
 end=min(start+tile,N);y0=max(start-pad-2,0);y1=min(end+pad+2,N)
 data,ok=raster(y0,y1)
 x,y,z,R,B,C,wet,blush,lip,ao=np.moveaxis(data,2,0);a=abs(x)
 row,col=np.indices(x.shape,dtype='f');row+=y0
 front=np.clip((-y-.16)*3,0,1)
 nose=G(x,.145)*G(z-.614,.141)*front
 bridge=G(x,.124)*G(z-.91,.22)*front
 brow=G(x,.515)*G(z-1.32,.174)*front
 eye=G(a-.292,.192)*G(z-.945,.096)*front
 cheek=G(a-.36,.223)*G(z-.729,.153)*front
 ears=G(a-.733,.095)*G(z-.761,.246)
 face=np.maximum(0,1-.76*lip-.7*eye)
 # Use object space for pigmentation to avoid discontinuities along islands.
 u=x+.36*y;v=z-.27*y
 n=noise(13*u,14*v,2);mid=noise(41*u,46*v,4);fine=noise(129*u,127*v,6)
 warp=noise(col/26,row/26,8)
 pit=pores(col/5.6+.42*warp,row/6.2+.56*mid,13)
 relief=(.326+.46*nose+.37*cheek+.245*bridge+.168*brow)*face
 freckle=pores((u+.007*n)*33,(v+.01*n)*33,18)**2*np.maximum(mid+.1,0)*(cheek+.48*nose)
 groove=noise(x*217+.73*noise(62*x,30*z,24),z*29,26)
 pigment=(.041*n+.042*mid+.097*fine)*face+lip*(.092*groove+.032*fine)
 warmth=(.018*nose+.023*cheek+.019*ears+.016*G(a-.29,.175)*G(z-.851,.051)*front)*(1+.55*n)
 albedo=np.stack([R*(1+.6*pigment)+.26*warmth,B*(1+pigment)-.58*warmth,C*(1+pigment)-.42*warmth],-1)
 albedo*=np.maximum(.68,1-.177*pit*relief-.46*freckle)[...,None]
 albedo=np.clip(albedo,0,1)
 albedo=np.where(albedo<.0031308,12.92*albedo,1.055*albedo**(1/2.4)-.055)
 rough=np.clip(.505-.084*nose-.041*brow-.078*bridge-.042*cheek-.049*eye-.157*lip-.048*wet+.042*n+.05*mid+.062*fine+.052*pit*relief,.265,.61)
 sss=np.clip(.32+.33*ears+.26*nose+.18*lip+.152*cheek+.07*brow+.057*mid+.034*n,.12,.94)
 baseH=(.43*n+.195*mid+.06*fine)*face+.27*lip*groove
 microH=relief*(.108*noise(col/2.1,row/2.2,28)-.55*pit+.114*fine)+.13*lip*groove
 values=[albedo,normal(baseH),normal(microH),rough,sss,ao]
 for wr,arr,bg in zip(maps.values(),values,[(.78,.58,.51),(.5,.5,1),(.5,.5,1),.5,.3,1.]):
  arr[~ok]=bg;wr.rows(arr[start-y0:end-y0])
 if start%(tile*4)==0:print('Atlas rows',end,flush=True)
for w in maps.values():w.finish()
print('Maps saved',flush=True)

