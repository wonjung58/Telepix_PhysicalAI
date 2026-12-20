from pxr import Usd,UsdGeom as G,UsdLux,Gf,Vt
import numpy as np,trimesh,xml.etree.ElementTree as E
from scipy.spatial.transform import Rotation as R
s=Usd.Stage.CreateNew('A0912_2F85.usdc')
G.SetStageUpAxis(s,G.Tokens.z); G.SetStageMetersPerUnit(s,1)
root='/A0912'
s.SetDefaultPrim(G.Xform.Define(s,root).GetPrim())
def vec(e,k,d='0 0 0'):return np.fromstring(e.get(k,d),sep=' ')
def node(path,p,r):
 x=G.Xform.Define(s,path)
 x.AddTranslateOp().Set(Gf.Vec3d(*p))
 a,b,c,w=r.as_quat()
 x.AddOrientOp().Set(Gf.Quatf(float(w),Gf.Vec3f(float(a),float(b),float(c))))
def mesh(path,file,color):
 m=trimesh.load(file,force='mesh')
 g=G.Mesh.Define(s,path)
 g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((m.vertices*.001).astype('f')))
 g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(m.faces.flatten().astype('i')))
 g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(m.faces),3,'i')))
 g.CreateSubdivisionSchemeAttr('none')
 g.CreateDisplayColorAttr([color])
arm=E.parse('arm.urdf')
path=root
for i,angle in enumerate([0,0,-25,80,0,65,0]):
 name='link_'+str(i) if i else 'base_link'
 path+='/'+name
 if i:
  j=arm.find(f"joint[@name='joint_{i}']")
  o=j.find('origin')
  node(path,vec(o,'xyz'),R.from_euler('xyz',vec(o,'rpy'))*R.from_rotvec(vec(j.find('axis'),'xyz')*np.deg2rad(angle)))
 else: G.Xform.Define(s,path)
 for k,v in enumerate(arm.find(f"link[@name='{name}']").findall('visual')):
  mesh(path+'/part'+str(k),v.find('geometry/mesh').get('filename')[10:],[(.78,.82,.86),(.05,.09,.13),(.1,.37,.6)][k])
def grip(b,parent):
 p=parent+'/'+b.get('name')
 node(p,vec(b,'pos'),R.from_quat(np.roll(vec(b,'quat','1 0 0 0'),-1)))
 for g in b.findall("geom[@class='visual']"):
  mesh(p+'/surface','assets/'+g.get('mesh')+'.stl',(.04,.045,.055) if g.get('material')=='black' else (.4,.43,.47))
 for child in b.findall('body'):grip(child,p)
grip(E.parse('grip.xml').find('worldbody/body'),path+'/Robotiq_2F85')
UsdLux.DomeLight.Define(s,'/Light').CreateIntensityAttr(650)
s.GetRootLayer().Save()
s=Usd.Stage.Open('A0912_2F85.usdc')
print(sum(x.IsA(G.Mesh) for x in s.Traverse()),G.BBoxCache(0,['default']).ComputeWorldBound(s.GetDefaultPrim()).ComputeAlignedRange())
