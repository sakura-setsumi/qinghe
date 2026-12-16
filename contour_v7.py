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
def ramp(t):
 t=np.clip(t,0,1);return t*t*(3-2*t)
def g(u,w):return np.exp(-(u/w)**2)
x,y,z=P.T
a=np.abs(x)
front=ramp((.02-y)/.37)
# Keep the eye, mouth, nose, hair roots, ears and collar fixed.
upper=ramp((.885-z)/.152)
lateral=ramp((a-.15)/.19)
tissue=ramp((a-.21)/.146)*upper
chin=ramp((.253-z)/.105)*ramp((-.155-y)/.26)
facial=ramp((-.04-y)/.18)
# Independent cheek and mandibular corrections, relative to the unposed cage.
C=np.zeros_like(P)
C[:,0]=np.sign(x)*tissue*facial*(-.023*g(z-.745,.24)+.009*g(z-.346,.176))
C[:,1]=-tissue*front*(.018*g(a-.38,.205)*g(z-.435,.246)-.006*g(a-.497,.147)*g(z-.77,.143))
C[:,2]=.008*tissue*front*g(z-.57,.15)
J=np.zeros_like(P)
side=ramp((.103-y)/.305)*ramp((z+.11)/.135)
jaw=ramp((a-.184)/.164)*side
J[:,0]=-np.sign(x)*(.010*jaw*g(z-.245,.27)+.021*chin*g(a-.216,.146)*ramp(a/.155)*g(z-.062,.141))
J[:,1]=-.021*jaw*g(z-.288,.175)*g(y+.449,.202)+.006*chin*g(a,.137)*g(z-.139,.095)
J[:,2]=.024*jaw*g(z-.143,.169)*g(y+.19,.217)+chin*(.009*g(a-.246,.119)-.007*g(a,.15))*g(z,.11)
# Do not deform inner mouth loops or the jaw-side hair anchors.
lock=np.ones(len(P))
for group in ('Lips','Eyelids','Scalp'):
 idx=o.vertex_groups[group].index
 weights=np.array([next((g.weight for g in v.groups if g.group==idx),0) for v in o.data.vertices])
 lock*=1-ramp((weights-.10)/.24)
C*=lock[:,None];J*=lock[:,None]
def add(label,delta):
 block=o.shape_key_add(name=label,from_mix=False)
 block.relative_key=base
 block.data.foreach_set('co',np.ascontiguousarray(P+delta,'f').ravel())
 block.value=1
 return block
cheek=add('Cheek contour',C)
jawline=add('Jaw and chin',J)
o.active_shape_key_index=3
b.context.view_layer.update()
print('Control points',len(P),'cheeks',np.count_nonzero(np.linalg.norm(C,axis=1)>1e-5),'jaw',np.count_nonzero(np.linalg.norm(J,axis=1)>1e-5))
b.context.preferences.filepaths.save_version=0
preview='--draft' in sys.argv
if preview:
 sc.render.resolution_percentage=58;sc.cycles.samples=3
else:
 b.ops.wm.save_as_mainfile(filepath=os.path.join(root,'Qinghe-v7.blend'))
def render(name):
 sc.render.filepath=os.path.join(root,('draft7-' if preview else 'v7-')+name+'.png')
 b.ops.render.render(write_still=True)
render('portrait')
for p in targets:p.rotation_euler.z=-.291
key.value=0
cam.location=(0,-8,1.105);cam.rotation_euler=(Vector((0,0,.701))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=76
render('front')
cam.location=(-5.9,-5,1.24);cam.rotation_euler=(Vector((0,-.17,.91))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=91
render('side')

