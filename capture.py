import numpy as np,json,sys
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from pxr import Usd,UsdGeom as G,Gf
import moderngl as gl,trimesh,imageio_ffmpeg as ff
from PIL import Image
root=Path(__file__).resolve().parent
cfg=json.loads((root/(sys.argv[sys.argv.index('--config')+1] if '--config' in sys.argv else 'cameras.json')).read_text(encoding='utf-8-sig'))
base=root/(sys.argv[1] if len(sys.argv)>1 else 'retry/100')
data=np.load(base.with_suffix('.npz'))
info=json.loads(base.with_suffix('.json').read_text())
out=root/('previews' if '--preview' in sys.argv else 'episodes')/str(info['seed']);out.mkdir(exist_ok=True,parents=True)
W,H=cfg['size'];fps=cfg['fps']
assert 60%fps==0 and W%2==H%2==0
def mat(v):
 m=np.eye(4);m[:3,3]=v[:3];m[:3,:3]=R.from_quat(v[3:]).as_matrix();return m
def view(eye,target,up):
 z=np.subtract(eye,target);z/=np.linalg.norm(z)
 x=np.cross(up,z);x/=np.linalg.norm(x)
 m=np.eye(4);m[:3,:3]=np.array([x,np.cross(z,x),z]).T;m[:3,3]=eye;return m
def projection(fov):
 t=1/np.tan(np.radians(fov/2))
 return np.array([[t*H/W,0,0,0],[0,t,0,0],[0,0,-1.002002,-.01001001],[0,0,-1,0]])
ctx=gl.create_standalone_context()
fbo=ctx.simple_framebuffer((W,H));fbo.use();ctx.enable(gl.DEPTH_TEST)
prog=ctx.program(vertex_shader="""#version 330
uniform mat4 MVP,model;
in vec3 pos,normal;
out vec3 n;
void main(){gl_Position=MVP*vec4(pos,1);n=mat3(model)*normal;}
""",fragment_shader="""#version 330
in vec3 n; uniform vec3 color; out vec4 frag;
void main(){vec3 a=normalize(n);float k=.42+.48*abs(dot(a,normalize(vec3(.6,-.45,1))))+.13*max(a.z,0);
frag=vec4(pow(color*k,vec3(.60)),1);}
""")
s=Usd.Stage.Open(str(root/'workcell.usda'))
paths=list(data['paths'])
cache=G.XformCache()
world=lambda p:np.array(cache.GetLocalToWorldTransform(p)).T
items=[]
for p in s.Traverse():
 if not p.IsA(G.Gprim) or G.Imageable(p).ComputeVisibility()=='invisible':continue
 g=G.Gprim(p)
 if p.IsA(G.Cube): mesh=trimesh.creation.box();mesh.unmerge_vertices()
 elif p.IsA(G.Mesh):
  a=G.Mesh(p);mesh=trimesh.Trimesh(np.array(a.GetPointsAttr().Get()),np.array(a.GetFaceVertexIndicesAttr().Get()).reshape(-1,3),process=False)
 else:continue
 path=str(p.GetPath())
 idx=next((i for i,n in enumerate(paths) if path.startswith(n+'/')),None)
 m=world(p)
 if idx is not None:m=np.linalg.inv(world(s.GetPrimAtPath(paths[idx])))@m
 mesh.apply_transform(m)
 v=ctx.buffer(np.c_[mesh.vertices,mesh.vertex_normals].astype('f4').tobytes())
 vao=ctx.vertex_array(prog,[(v,'3f 3f','pos','normal')],ctx.buffer(mesh.faces.astype('i4').tobytes()))
 items.append((idx,vao,tuple(g.GetDisplayColorAttr().Get()[0])))
external=view(*cfg['external']);wrist=view(*cfg['wrist'])
def render(camera,fov,poses):
 fbo.clear(.07,.095,.14)
 vp=projection(fov)@np.linalg.inv(camera)
 for idx,vao,color in items:
  m=poses[idx] if idx is not None else np.eye(4)
  for name,val in [('MVP',vp@m),('model',m)]:prog[name].write(val.T.astype('f4').tobytes())
  prog['color'].value=color;vao.render()
 return np.frombuffer(fbo.read(components=3,alignment=1),np.uint8).reshape(H,W,3)[::-1]
ids=np.arange(0,len(data['tick']),60//fps)
if '--preview' in sys.argv:ids=np.array([80,220,480,605])
movie=ff.write_frames(str(out/'dual.mp4'),(2*W,H),fps=fps,codec='libx264',quality=8,macro_block_size=1)
movie.send(None)
rgb=np.lib.format.open_memmap(out/'rgb.npy',mode='w+',dtype='u1',shape=(len(ids),2,H,W,3))
for k,i in enumerate(ids):
 poses=list(map(mat,data['poses'][i]))
 rgb[k]=render(external,cfg['vfov'][0],poses),render(poses[6]@wrist,cfg['vfov'][1],poses)
 pair=np.concatenate(rgb[k],axis=1)
 movie.send(pair.tobytes())
 if k%max(1,fps)==0 or len(ids)==4:Image.fromarray(pair).save(out/f'{i}.png')
movie.close();rgb.flush()
np.savez(out/'samples.npz',index=ids,timestamp=data['tick'][ids]/240,state=data['state'][ids],action=data['action'][ids],episode_id=np.full(len(ids),info['seed']),seed=np.full(len(ids),info['seed']),success=np.full(len(ids),info['success']))
(out/'meta.json').write_text(json.dumps(dict(config=cfg,episode_id=info['seed'],success=info['success'],source=str(base)),indent=2))
print(out,len(ids))

