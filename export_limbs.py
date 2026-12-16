"""Blender -b --factory-startup -P Qinghe/export_limbs.py
Extract the CC0 HM08 hand and knee (see mh/LICENSE.ASSETS.md).
"""
import bpy
from pathlib import Path
import numpy as np
import base64
import re

root = Path(__file__).resolve().parent
src = root / 'mh'
groups = {}
verts = []
for row in (src/'base.obj').read_text().splitlines():
    a = row.split()
    if not a:
        continue
    if a[0] == 'v':
        verts.append(list(map(float,a[1:])))
    elif a[0] == 'g':
        group = groups.setdefault(a[1],[])
    elif a[0] == 'f':
        group.append([int(i.split('/')[0])-1 for i in a[1:]])
v = np.array(verts)
for name, weight in [('asian',.87), ('caucasian',.13)]:
    data = np.loadtxt(src/(name+'-female-young.target'))
    v[data[:,0].astype(int)] += weight*data[:,1:]
body = np.array(groups['body'])
def joint(name):
    return v[np.unique(groups['joint-l-'+name])].mean(axis=0)
wrist = joint('hand')
digits = np.array([[joint(f'finger-{k}-{i}') for i in range(1,5)] for k in range(1,6)])
def unit(a):
    return a/np.linalg.norm(a)
y = unit(wrist-digits[1:,0].mean(0))
x = unit(np.cross(digits[4,0]-digits[1,0],y))
z = np.cross(x,y)
basis = np.stack([x,y,z],axis=1)
hand = (v-wrist)@basis
bones = (digits-wrist)@basis
knee = joint('knee')
leg = v-knee

def section(points, mask, levels):
    faces = body[mask[body].all(axis=1)]
    ids, local = np.unique(faces.ravel(), return_inverse=True)
    mesh = bpy.data.meshes.new('section')
    mesh.from_pydata(points[ids].tolist(), [], local.reshape(-1, 4).tolist())
    obj = bpy.data.objects.new('section', mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.modifiers.new('smooth', 'SUBSURF').levels = levels
    result = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    result.calc_loop_triangles()
    return np.array([p.co[:] for p in result.vertices]), np.array([t.vertices[:] for t in result.loop_triangles])

def smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)

def pack(points, triangles, extra=None):
    arrays = [points] if extra is None else [points, extra]
    assert len(points)<65536 and max(abs(a).max() for a in arrays)<.5
    data = np.array([len(points)], dtype='<u2').tobytes()
    for p in arrays:
        data += np.rint(p*60000).astype('<i2').tobytes()
    data += triangles.astype('<u2').tobytes()
    return base64.b64encode(data)

# Rotate the phalanges around their individual joint centres, distal first.
def relaxed_grip(points):
    curved = points.copy()
    weights = np.zeros((len(points),5))
    for k, finger in enumerate(bones):
        for a,b in zip(finger, finger[1:]):
            d = b-a
            u = np.clip((points-a)@d/(d@d),0,1)
            distance = np.linalg.norm(points-a-u[:,None]*d,axis=1)
            weights[:,k] = np.maximum(weights[:,k],np.exp(-160*distance**2))
    weights /= np.maximum(weights.sum(1,keepdims=True),1e-8)
    for k, finger in enumerate(bones):
        p = points.copy()
        for j in (2,1,0):
            a = finger[j]
            axis = unit(finger[j+1]-a)
            strength = smooth(((points-a)@axis+.105)/.2)
            if k:
                angle = -strength*[.51,.74,.29][j]*(.87+.065*k)
                i,l = 0,1
            else:
                angle = strength*[.27,.21,.09][j]
                i,l = 1,2
            u,w = p[:,i]-a[i],p[:,l]-a[l]
            p[:,i] = a[i]+u*np.cos(angle)-w*np.sin(angle)
            p[:,l] = a[l]+u*np.sin(angle)+w*np.cos(angle)
        curved += (p-points)*weights[:,k,None]
    # Reduce the spread of the source modelling pose around each knuckle.
    for k, finger in enumerate(bones):
        t = smooth((finger[0,1]-points[:,1])/(finger[0,1]-finger[-1,1]))
        closest = weights[:,k]*t
        shift = [-.055,-.103,-.025,.028,.106][k]*closest
        points[:,2] += shift
        curved[:,2] += shift*1.12
    return curved

p, tris = section(hand,(hand[:,1]<.46)&(hand[:,1]>-2)&(abs(hand[:,0])<.9)&(abs(hand[:,2])<.92),1)
# Compensate for the upper sleeve's nonuniform parent scale.
def hand_local(p):
    return p*[.121,.104,-.109]+[.006,-.282,.003]
grip = relaxed_grip(p)
assets = {'qhHand':pack(hand_local(p),tris,hand_local(grip))}

p, tris = section(leg,(leg[:,1]>-2.2)&(leg[:,1]<2.8)&(v[:,0]>.015),2)
# Straighten the rest axis and taper the two ends inside the lining and boot.
x,y,z = p.T.copy()
def axis_curve(knots, offsets):
    return np.mean([np.interp(y+delta,knots,offsets)
                    for delta in np.linspace(-.36,.36,19)],axis=0)

p[:,0] = (x+axis_curve([-2,-1,0,1,2,2.8],[-.197,-.147,.028,.194,.295,.42]))*.094
p[:,1] = y*.115
p[:,2] = -(z+axis_curve([-2,-1.3,-.6,0,1,2,2.8],[.236,.195,.11,.004,-.08,-.08,.075]))*.109
# Soften the inner knee without flattening the kneecap.
edges = np.vstack([tris[:,[0,1]], tris[:,[1,2]], tris[:,[2,0]]])
src_id, dst_id = np.vstack([edges,edges[:,::-1]]).T
count = np.bincount(src_id)[:,None]
influence = (.55*np.exp(-((y+.12)/.45)**2)*smooth((-x+.08)/.42))[:,None]
for _ in range(9):
    neighbours = np.zeros_like(p)
    np.add.at(neighbours,src_id,p[dst_id])
    p += influence*(neighbours/count-p)
p[:,[0,2]] *= (1-.19*smooth((-y-1.2)/.65)-.21*smooth((y-1.7)/.8))[:,None]
assets['qhKnee'] = pack(p,tris)

html = root.parent/'逐风'/'逐风.html'
source = html.read_bytes()
for key, value in assets.items():
    prefix = b'const '+key.encode()+b"='"
    source, n = re.subn(prefix+b"[^']*'", prefix+value+b"'", source)
    assert n == 1
    print(key,len(value))
html.write_bytes(source)

