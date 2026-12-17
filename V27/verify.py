import bpy as b
from mathutils.bvhtree import BVHTree
from mathutils import Vector
def bite():
 dg=b.context.evaluated_depsgraph_get()
 def mesh(o):
  obj=o.evaluated_get(dg)
  me=obj.data
  return BVHTree.FromPolygons([obj.matrix_world@v.co for v in me.vertices],[p.vertices[:] for p in me.polygons])
 low=[mesh(o) for o in b.data.objects if o.name.startswith('Lower tooth ') and int(o.name[-1])<5]
 high=[mesh(o) for o in b.data.objects if o.name.startswith('Upper tooth ') and int(o.name[-1])<4]
 return sum(len(A.overlap(B)) for A in high for B in low)
import bpy as b
s=b.context.scene
head=b.data.objects['Qinghe HM08']
keys=head.data.shape_keys.key_blocks
mobile=[o.data.shape_keys.key_blocks['V18 smile lids'] for o in b.data.collections['Brows and lashes'].objects if o.type=='CURVE' and o.name.startswith(('Upper','Lower','Waterline'))]
mobile.append(keys['V18 smile lids'])
assert len(mobile)>10
frames=range(1,301) if 'demo' in b.data.filepath else [s.frame_current]
assert len(mobile)==167
aperture=[k.id_data.key_blocks['V20 | Aperture'] for k in mobile]
assert all(keys[n].value==1 for n in ('V20 | Alar contour','V20 | Mouth placement','V20 | Lower cheek'))
assert len([i for i in b.data.images if i.packed_file])>=6
assert keys['V19 | Nasal tip'].value==keys['V19 | Cheeks and chin'].value==1
import numpy as np
from pathlib import Path
new=[k for k in keys if k.name.startswith('V21 |')]
assert len(new)==4 and all(k.value==1 for k in new)
assert all(np.isfinite(np.array([v.co[:] for v in k.data])).all() for k in new)
rig=b.data.objects['Qinghe | Eye controls']
arcs=[k for m in mobile for k in m.id_data.key_blocks if k.name.startswith('V22 |')]
assert len(arcs)==168
depth=keys['V22.1 | Orbital depth']
parts=[o for o in b.data.collections['Eyes'].objects if o.name.startswith(('Gaze','Tear duct'))]+[o for o in b.data.collections['Brows and lashes'].objects if o.type=='CURVE' and o.name.startswith(('Upper','Lower','Waterline'))]
assert len(parts)==170 and depth.value==1
def aligned():
 assert all(abs(o.delta_location.y+.018*depth.value)<.000001 for o in parts)
for val in (0.,.5,1.):
 depth.value=val;b.context.view_layer.update();aligned()
record='demo' in b.data.filepath and '--export' in __import__('sys').argv
if record:
 root=Path(__file__).parent
 head.modifiers[0].levels=1
 ids=np.load(root/'Qinghe-Motion-face.npz')['ids']
 dg=b.context.evaluated_depsgraph_get()
 stream=(root/'truth.bin').open('wb')
import bpy as b, numpy as np,json,sys
from pathlib import Path
root=Path(__file__).parent
obs=s.objects
driven=['Qinghe HM08','Tongue','Upper lash','Upper lash.080','Lower lash','Upper margin','Waterline']
clip={}
for name in driven:
 if name not in obs or not obs[name].data.shape_keys:continue
 groupkeys=obs[name].data.shape_keys.key_blocks

 clip[name]={k.name:[] for k in groupkeys}
trans={name:[] for name in ['Gaze','Gaze.001','Lower jaw | pivot','Tongue','Gingiva','Lower tooth L 1','Upper tooth L 1'] if name in obs}

lids=[m.id_data.key_blocks['V24 | Lid line'] for m in mobile]
assert len(lids)==167
lids.extend([m.id_data.key_blocks['V25 | Lid line'] for m in mobile])
lids.extend([m.id_data.key_blocks['V26 | Lid line'] for m in mobile])
for i in frames:
 s.frame_set(i);aligned()
 if record:
  for name,values in clip.items():
   for k in obs[name].data.shape_keys.key_blocks:values[k.name].append(round(k.value,7))
  for name,matrices in trans.items():matrices.append(np.array(obs[name].matrix_world).round(8).tolist())
  vv=head.evaluated_get(dg).data.vertices
  pp=np.empty((len(vv),3),'f');vv.foreach_get('co',pp.ravel())
  pp=pp[ids][:,[0,2,1]];pp[:,2]*=-1;pp.tofile(stream)
 assert all(abs(k.value+keys['Blink'].value-1)<.0001 for k in lids)
 assert all(abs(m.id_data.key_blocks["V27 | Lid sweep"].value-(1-keys["Blink"].value)*max(0,1-2.38*keys["Reference smile"].value))<.0001 for m in mobile)
 strength=keys['Reference smile'].value
 assert abs(keys['V25 | Smile opening'].value-strength*(2.2-1.95*strength))<1e-5
 assert abs(keys['V23 | Smile contour'].value-strength*min(1,1.60-1.36*strength))<.00001
 assert keys['V22.2 | Inner orbital transition'].value==1
 if i in (1,48,66,154,272,287):
  contacts=bite()
  print('Frame',i,'front tooth intersections',contacts,flush=True)
  assert not contacts
 assert all(abs(k.value+keys['Blink'].value-1)<.0001 for k in aperture)
 for k in arcs:
  direction=1 if k.name.endswith('.L') else -1
  target=(1-keys['Blink'].value)*(1-.7*rig['Squint'])*min(1,max(.25,.56+direction*1.5*rig['Look X']))
  assert abs(k.value-target)<.0001,(i,k.name,k.value,target)
 w=keys['Reference smile'].value*(1-keys['Blink'].value)
 assert all(abs(k.value-w)<.0001 for k in mobile),(i,w,mobile[-1].value)
if record:
 stream.close()
 (root/'motion.json').write_text(json.dumps([clip,trans]))
drivers=[fc for d in [*b.data.shape_keys,*b.data.objects] if d.animation_data for fc in d.animation_data.drivers]
assert len(drivers)>=1206
assert all(fc.is_valid and fc.driver.is_valid for fc in drivers)
print('Verified',len(frames),len(mobile),len(drivers),sum(len(o.data.curves) for o in b.data.collections['V17.1 | Hair'].objects))




def vertices(k):
 p=np.empty((len(k.data),3),'f')
 k.data.foreach_get('co',p.ravel())
 return p

original=Path('D:/Qinghe/V26')/Path(b.data.filepath).name.replace('v27','v26')
with b.data.libraries.load(str(original),link=False) as (src,dest):
 dest.meshes=[head.data.name]
old=dest.meshes[0].shape_keys.key_blocks
assert len(keys)==len(old)+5
for k in old:assert np.array_equal(vertices(k),vertices(keys[k.name])),k.name
delta=vertices(depth)-vertices(keys[0])
assert np.isfinite(delta).all() and not np.any(delta[:,[0,2]])
rim=[2321,2318,2357,2315,2312,2309,2256,2255,2261,2264,2267,2270,2273,2276,2279,2282,3691,2285,2288,2291,2296,2299,2302,2305,3693,2308,2327,2324]
assert np.allclose(delta[rim,1],-.018,atol=1e-6)
print('V22.1 orbital depth verified',len(parts))

base=vertices(keys[0])
d=vertices(keys['V22.2 | Inner orbital transition'])-base
mirror=[np.argmin(np.sum((base-base[i]*[-1,1,1])**2,axis=1)) for i in rim]
assert np.isfinite(d).all() and not np.any(d[:,[0,2]])
assert not np.any(d[rim+mirror]) and not np.any(d[base[:,2]<.82])
assert d[:,1].min()<-.01 and d[:,1].max()==0
print('V22.2 unchanged lid margin both eyes, vertices affected:',np.count_nonzero(d),d.min())

for k in list(keys)[-5:]:
 delta=vertices(k)-base
 assert np.isfinite(delta).all()
 if not k.name.endswith(('Lid sweep','Eye level')):assert not np.any(delta[rim+mirror]),k.name
 if k.name.endswith(('Silhouette',)):
  assert not np.any(delta[base[:,2]<-.126])
  assert not np.any(delta[base[:,1]>0])
 print(k.name,k.value,abs(delta).max(),np.count_nonzero(delta))
assert 'V23.1 vestibule' in head.data.attributes
print("V27 verified")



