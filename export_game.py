"""Blender 5.3 -b Qinghe/Qinghe-v11.blend -P Qinghe/export_game.py"""
import base64
import re
from pathlib import Path

import bpy
import numpy as np

scene = bpy.context.scene
vertices, colors, faces = [], [], []


def append(points, rgb, triangles):
    offset = len(vertices)
    vertices.extend(points)
    colors.extend(np.broadcast_to(rgb, (len(points), 3)))
    faces.extend(np.asarray(triangles) + offset)


# Only modify the in-memory copy. The game camera faces the character head-on.
rig = scene.objects['Qinghe | Eye controls']
rig['Look X'] = rig['Look Z'] = rig['Blink'] = rig['Squint'] = 0.
rig.update_tag()
head = scene.objects['Qinghe HM08']
head.data.shape_keys.key_blocks['Smile'].value = 0.
head.modifiers[0].levels = 1
assert head.active_material.name == 'Qinghe | V11 skin'
limits = {'Iris': 1400, 'Sclera': 1150, 'Tear': 120, 'Upper': 210, 'Lower': 190,
          'Gingiva': 220, 'Tongue': 380}
parts = []
for obj in scene.objects:
    name = obj.name.split('.')[0].split()[0]
    if obj.type == 'MESH' and name in limits:
        parts.append(obj)
        obj.modifiers.new('Game', 'DECIMATE').ratio = min(1, limits[name]/(2*len(obj.data.polygons)))

deps = bpy.context.evaluated_depsgraph_get()

def face_mesh():
    mesh = head.evaluated_get(deps).data
    return mesh, np.array([head.matrix_world @ v.co for v in mesh.vertices])

mesh, opened = face_mesh()
mesh.calc_loop_triangles()
# Split UV seams before indexing. Keep identical indices for the eyelid shape.
uv = mesh.uv_layers['Qinghe_Head_4K']
corners = np.array([[mesh.loops[i].vertex_index, *uv.data[i].uv] for t in mesh.loop_triangles for i in t.loops])
unique, inv = np.unique(np.round(corners,6), axis=0, return_inverse=True)
ids = unique[:,0].astype(int)
face_xyz = opened[ids]
face_uv = np.rint(np.clip(unique[:,1:],0,1)*65535).astype('<u2')
face_tri = inv.astype('<u2')
assert len(ids)<65536

for obj in parts:
    mesh = obj.evaluated_get(deps).data
    mesh.calc_loop_triangles()
    points = np.array([obj.matrix_world @ v.co for v in mesh.vertices])
    attr = mesh.color_attributes.get('Color')
    if attr:
        rgb = np.array([v.color[:3] for v in attr.data])
        if obj.name.startswith('Iris'):
            # Small studio catchlight in place of the transparent corneal shell.
            x,y,z = points.T
            rgb *= 1.38
    else:
        shader = obj.active_material.node_tree.nodes['Principled BSDF']
        rgb = shader.inputs[0].default_value[:3]
    triangles = np.array([tuple(t.vertices) for t in mesh.loop_triangles])
    if obj.name.startswith('Lower tooth'):
        triangles = triangles[:,::-1]
    append(points, rgb, triangles)


def locks(paths, radius, sides, rgb):
    # Sweep tapered cross sections along sampled strands with parallel transport.
    tangent = np.gradient(paths, axis=1)
    tangent /= np.maximum(1e-9, np.linalg.norm(tangent, axis=2, keepdims=True))
    normal = np.empty_like(paths)
    axis = np.array([.25, .8, .54])
    for k, direction in enumerate(tangent.transpose(1, 0, 2)):
        axis = np.cross(direction, np.cross(axis, direction))
        axis /= np.maximum(1e-9, np.linalg.norm(axis, axis=1, keepdims=True))
        normal[:, k] = axis
    angle = np.arange(sides)[:, None] * (2*np.pi/sides)
    ring = normal[:, :, None]*np.cos(angle) + np.cross(tangent, normal)[:, :, None]*np.sin(angle)
    pts = paths[:, :, None] + ring * radius[:, :, None, None]
    grid = np.arange(pts.size//3).reshape(pts.shape[:-1])[:, :-1]
    nxt = np.roll(grid, -1, axis=2)
    tris = np.array([[grid, nxt, grid+sides], [nxt, nxt+sides, grid+sides]])
    append(pts.reshape(-1, 3), np.broadcast_to(rgb, pts.shape).reshape(-1, 3),
           tris.transpose(0, 2, 3, 4, 1).reshape(-1, 3))


rng = np.random.default_rng(8)
for obj in scene.objects:
    if obj.type != 'CURVES' or obj.active_material.name != 'Espresso':
        continue
    layer = obj.name.split('.')[0]
    count, width = {'Mass': (85, .096), 'Part': (39, .056), 'Hairline': (23, .03),
                    'Down': (9, .023), 'Temple': (2, .018), 'Sweep': (2, .021)}[layer]
    data = obj.data
    p = np.empty(len(data.points)*3, dtype='f')
    data.attributes['position'].data.foreach_get('vector', p)
    paths = p.reshape(len(data.curves), -1, 3)
    t = np.linspace(0, 1, 17)
    paths = paths[rng.choice(len(paths), count, replace=False)][:, np.rint(t*(paths.shape[1]-1)).astype(int)]
    radius = width * np.minimum(.19+t*10, 1) * (1-t**5) + .001
    shade = rng.uniform(.52, 1.6, (count, 1, 1, 1))
    locks(paths, np.tile(radius, (count, 1)), 5, shade * [.005, .003, .003])

# Fill gaps left by thinning the groom along the back of the head.
t = np.linspace(0, 1, 18)
angle = np.linspace(-1.19, 1.19, 32)[:, None]
z = 2.16 - (3.85+.16*np.sin(9*angle))*t
r = np.sqrt(np.clip(1-((np.maximum(z, 1.23)-1.23)/.98)**2, 0, 1))
r += .15*t + .039*np.sin(10*t+5*angle)
rear = np.stack([.91*r*np.sin(angle), .12+r*np.cos(angle)+.23*t, z], -1)
locks(rear, np.tile(.133*(1-t**6)+.002, (32, 1)), 6,
      rng.uniform(.6, 1.4, (32, 1, 1, 1))*[.021, .012, .01])

for obj in scene.objects:
    if not obj.name.startswith('Brow strands'):
        continue
    data = obj.data
    p = np.array([v.position[:] for v in data.points]).reshape(-1,10,3)
    r = np.array([v.value for v in data.attributes['radius'].data]).reshape(-1,10)
    locks(p[:,::2],r[:,::2]*1.56,3,[.096,.049,.036])

def lashes():
    for obj in scene.objects:
        if obj.type!='CURVE' or obj.name.startswith('Waterline'):
            continue
        spline = obj.data.splines[0]
        step = 3 if obj.name.startswith('Upper margin') else 2
        samples = list(spline.points)[::step]
        keys = obj.data.shape_keys.key_blocks
        def coords(key):
            return np.array([p.co[:3] for p in list(key.data)[::step]])
        basis = coords(keys[0])
        points = basis.copy()
        for key in list(keys)[1:]:
            points += (coords(key)-basis)*key.value
        radius = np.array([p.radius for p in samples])*.8
        locks(points[None],radius[None],3,[.018,.006,.004])

def pack(points, attributes, indices):
    assert len(points)<65536 and np.max(np.abs(points))<4
    return (np.array([len(points)],dtype='<u2').tobytes()
            +np.rint(np.array(points)*8192).astype('<i2').tobytes()
            +np.array(indices,dtype='<u2').tobytes()+attributes.tobytes())

def blink_delta(a,b,offset=0):
    delta = np.rint((np.asarray(b)-np.asarray(a))*8192)
    ids = np.flatnonzero(np.any(delta,axis=1))
    return np.column_stack([ids+offset,delta[ids]]).astype('<i2').tobytes()

lash_start = len(vertices)
lashes()
lash_end = len(vertices)
assets = {'qingheV11':pack(vertices,np.rint(np.sqrt(np.clip(colors,0,1))*255).astype('u1'),faces),
          'qhFace11':pack(face_xyz,face_uv,face_tri)}
rig['Blink'] = 1.
rig.update_tag()
deps.update()
closed = face_mesh()[1][ids]
lashes()
assets['qhLids11'] = blink_delta(face_xyz,closed)
assets['qhLashes11'] = blink_delta(vertices[lash_start:lash_end],vertices[lash_end:],lash_start)
assert assets['qhLids11'] and assets['qhLashes11']

# Bake soft frontal illumination from the V11 studio render onto head vertices.
# Exclude the eyeballs, eyebrows and mouth opening, which have separate geometry.
ref = bpy.data.images.load(str(Path(__file__).with_name('v11-relaxed.png')))
w,h = ref.size
pixels = np.empty(w*h*4,'f')
ref.pixels.foreach_get(pixels)
pixels = pixels.reshape(h,w,4)[:,:,:3]
x,y,z = face_xyz.T
angle = np.arctan2(1.105-.86,8-.55)
depth = (8+y)*np.cos(angle)-(z-1.105)*np.sin(angle)
u = w/2+h*128/36*x/depth
v = h/2+h*128/36*((8+y)*np.sin(angle)+(z-1.105)*np.cos(angle))/depth
a = np.clip(u.astype(int),4,w-5)
b = np.clip(v.astype(int),4,h-5)
natural = np.mean([pixels[b+j,a+i] for i in (-3,0,3) for j in (-3,0,3)],axis=0)
mask = np.clip((.025-y)*4,0,1)*np.clip((z+.18)*6,0,1)
eye = ((abs(x)-.29)/.165)**2+((z-.955)/.063)**2
mask *= np.clip((eye-.52)*1.6,.08,1)
mask *= 1-.87*np.exp(-((z-1.126)/.036)**2)*np.clip((abs(x)-.1)*20,0,1)
mask *= np.clip((abs(z-.361)+abs(x)*.04)*45,.22,1)
natural = np.column_stack([np.clip(natural,0,1),mask])
assets['qhLight11'] = np.rint(natural*255).astype('u1').tobytes()

# Thin camera-facing ribbons follow the original groom and cover the coarse volume.
vertices,colors,faces = [],[],[]
for obj in scene.objects:
    if obj.type!='CURVES' or obj.active_material.name!='Espresso':
        continue
    layer = obj.name.split('.')[0]
    samples = {'Mass':280,'Hairline':185,'Part':170,'Down':38}.get(layer,0)
    if not samples:
        continue
    data=obj.data
    p=np.empty(len(data.points)*3,'f')
    data.attributes['position'].data.foreach_get('vector',p)
    paths=p.reshape(len(data.curves),-1,3)
    t=np.linspace(0,1,22)
    paths=paths[rng.choice(len(paths),samples,replace=False)][:,np.rint(t*(paths.shape[1]-1)).astype(int)]
    normal=paths-[0,.126,1.275]
    normal[:,:,2]=np.maximum(0,normal[:,:,2])
    normal/=np.maximum(1e-5,np.linalg.norm(normal,axis=2,keepdims=True))
    paths=paths+normal*(.099*np.minimum(1,t*9))[None,:,None]
    width=np.cross(np.gradient(paths,axis=1),normal)
    width/=np.maximum(1e-6,np.linalg.norm(width,axis=2,keepdims=True))
    width*=((.0007+.0026*np.minimum(1,t*9))*(1-t**4))[None,:,None]
    grid=np.arange(samples*44).reshape(samples,22,2)[:,:-1,0].ravel()
    tris=np.vstack([np.stack([grid,grid+1,grid+2],1),np.stack([grid+2,grid+1,grid+3],1)])
    shade=rng.uniform(.45,2.3,(samples,1,1))*[.021,.012,.01]
    append(np.stack([paths-width,paths+width],axis=2).reshape(-1,3),
           np.repeat(shade,44,axis=1).reshape(-1,3),tris)
assets['qhStrands11']=pack(vertices,np.rint(np.sqrt(colors)*255).astype('u1'),faces)

# Read packed linear pixels, downsample in Blender and encode compact RGB PNGs.
import struct,zlib
def read_map(name,size=512):
    image = head.active_material.node_tree.nodes[name].image
    image.scale(size,size)
    pixels = np.empty(size*size*4,dtype='f')
    image.pixels.foreach_get(pixels)
    return pixels.reshape(size,size,4)[::-1,:,:3]

def png(pixels):
    def chunk(tag,payload):
        return struct.pack('>I',len(payload))+tag+payload+struct.pack('>I',zlib.crc32(tag+payload))
    h,w,_ = pixels.shape
    rows = np.rint(np.clip(pixels,0,1)*255).astype('u1')
    raw = b''.join(b'\0'+r.tobytes() for r in rows)
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))
            +chunk(b'IDAT',zlib.compress(raw,9))+chunk(b'IEND',b''))

base = read_map('BaseColor')*(.76+.24*read_map('AO'))**(1/2.2)
assets['qhColor11'] = png(base)
normal,micro = read_map('Normal'),read_map('MicroNormal')
overlay = np.where(normal<.5,2*normal*micro,1-2*(1-normal)*(1-micro))
assets['qhNormal11'] = png(.24*normal+.76*overlay)
assets['qhSurface11'] = png(np.stack([read_map('Subsurface')[:,:,0],read_map('Roughness')[:,:,0],np.zeros((512,512))],-1))
html = Path(__file__).resolve().parents[1] / '逐风' / '逐风.html'
source = html.read_bytes()
for key,value in assets.items():
    prefix = b'const '+key.encode()+b"='"
    source,n = re.subn(prefix+b"[^']*'",prefix+base64.b64encode(value)+b"'",source)
    assert n==1,key
    print(key,len(value))
html.write_bytes(source)
