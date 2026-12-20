from pxr import Usd,UsdGeom as G,Vt
import trimesh,os
from motion import *
os.chdir(root)
s=Usd.Stage.CreateNew('collision.usdc')
for i,l in enumerate(arm.findall('link')):
 for k,c in enumerate(l.findall('collision')):
  m=trimesh.load(c.find('geometry/mesh').get('filename')[10:],force='mesh').convex_hull
  g=G.Mesh.Define(s,'/'+l.get('name')+'/h'+str(k))
  g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((m.vertices*.001).astype('f')))
  g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(m.faces.flatten().astype('i')))
  g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(m.faces),3,'i')))
  g.CreateSubdivisionSchemeAttr('none')
s.GetRootLayer().Save()
