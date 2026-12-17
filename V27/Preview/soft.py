import bpy as b,numpy as np
from pathlib import Path
root=Path(__file__).parent
o=b.data.objects['Qinghe HM08'];K=o.data.shape_keys.key_blocks
def pts(k):
 p=np.empty((len(k.data),3),'f');k.data.foreach_get('co',p.ravel());return p.astype(float)
B=pts(K[0]);P=B+sum((pts(k)-B)*k.value for k in list(K)[1:] if k.name.startswith(('V','Jaw','Cheek')) and k.value==1)
x,y,z=P.T
def G(a,b,c,i,j,k):return np.exp(-(((x-a)/i)**2+((y-b)/j)**2+((z-c)/k)**2))
q=(.014*G(-.497,-.626,.737,.092,.095,.081)
  -.006*G(-.448,-.60,.53,.16,.11,.19)
  +.007*G(-.419,-.575,.319,.118,.121,.118)
  -.018*G(-.314,-.54,.146,.139,.128,.138)
  +.012*G(-.158,-.595,.002,.11,.095,.101))
q*=np.clip((-.05-x)/.095,0,1)*np.clip((.85-z)/.064,0,1)*np.clip((z+.114)/.063,0,1)
q[np.abs(q)<.00001]=0
k=o.shape_key_add(name='V27.1 | Left cheek to chin',from_mix=False)
k.data.foreach_set('co',np.ascontiguousarray(B+q[:,None]*[.76,.72,0],'f').ravel());k.value=1
b.context.view_layer.update()
b.ops.wm.save_as_mainfile(filepath=str(root/'Qinghe-v27.1-preview.blend'),compress=True)

