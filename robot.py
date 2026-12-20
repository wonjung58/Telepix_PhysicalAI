from motion import *
from pxr import UsdUtils,Sdf
import json
s=ctx.get_stage()
G.SetStageUpAxis(s,G.Tokens.z);G.SetStageMetersPerUnit(s,1)
scene=P.Scene.Define(s,'/physics')
scene.CreateGravityDirectionAttr((0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
X.PhysxSceneAPI.Apply(scene.GetPrim()).CreateTimeStepsPerSecondAttr(240)
if options.get('cpu'):
 settings=X.PhysxSceneAPI(scene.GetPrim())
 settings.CreateEnableGPUDynamicsAttr(False)
 settings.CreateBroadphaseTypeAttr('MBP')
def V(p):return Gf.Vec3f(*map(float,p))
def Q(r):
 a,b,c,w=r.as_quat()
 return Gf.Quatf(float(w),V([a,b,c]))
mat=UsdShade.Material.Define(s,'/Rubber')
m=P.MaterialAPI.Apply(mat.GetPrim());m.CreateStaticFrictionAttr(1.1);m.CreateDynamicFrictionAttr(.9);m.CreateRestitutionAttr(0)
def collide(p):
 P.CollisionAPI.Apply(p)
 a=X.PhysxCollisionAPI.Apply(p);a.CreateContactOffsetAttr(.0003);a.CreateRestOffsetAttr(0)
 UsdShade.MaterialBindingAPI.Apply(p).Bind(mat,UsdShade.Tokens.strongerThanDescendants,'physics')
def box(path,pos,dims,color=(.3,.4,.5),hidden=False):
 g=G.Cube.Define(s,path);g.CreateSizeAttr(1)
 g.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)));g.AddScaleOp().Set(V(dims))
 g.CreateDisplayColorAttr([color]);collide(g.GetPrim())
 if hidden:g.MakeInvisible()
 return g
def body(path,p,r,mass):
 b=G.Xform.Define(s,path)
 b.AddTranslateOp().Set(Gf.Vec3d(*map(float,p)));b.AddOrientOp().Set(Q(r))
 prim=b.GetPrim();P.RigidBodyAPI.Apply(prim);P.MassAPI.Apply(prim).CreateMassAttr(float(mass))
 a=X.PhysxRigidBodyAPI.Apply(prim);a.CreateSolverPositionIterationCountAttr(32);a.CreateSolverVelocityIterationCountAttr(8)
 return prim
def joint(cls,name,parent,child,v,r):
 j=cls.Define(s,'/Robot/'+name)
 if parent:j.CreateBody0Rel().SetTargets([parent])
 j.CreateBody1Rel().SetTargets([child])
 j.CreateLocalPos0Attr(V(v));j.CreateLocalRot0Attr(Q(r))
 j.CreateLocalPos1Attr(V([0]*3));j.CreateLocalRot1Attr(Q(R.identity()))
 return j
def drive(j,kind,limits,k,d,f,target):
 j.CreateLowerLimitAttr(float(limits[0]));j.CreateUpperLimitAttr(float(limits[1]))
 a=P.DriveAPI.Apply(j.GetPrim(),kind)
 a.CreateStiffnessAttr(float(k));a.CreateDampingAttr(float(d));a.CreateMaxForceAttr(float(f))
 return a.CreateTargetPositionAttr(float(target))
def pose(path):
 t=G.Xformable(s.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
 a=t.ExtractRotationQuat()
 return np.array(t.ExtractTranslation()),R.from_quat([*a.GetImaginary(),a.GetReal()])
src=Usd.Stage.Open(str(root/'A0912_2F85.usdc'))
art=G.Xform.Define(s,'/Robot').GetPrim()
P.ArticulationRootAPI.Apply(art)
a=X.PhysxArticulationAPI.Apply(art);a.CreateEnabledSelfCollisionsAttr(True);a.CreateSolverPositionIterationCountAttr(64);a.CreateSolverVelocityIterationCountAttr(16)
p,r=np.zeros(3),R.identity()
q=ik(np.radians([0,30,80,0,70,180]),[.55,0,.24],0)
drives=[];old='/A0912'
for i in range(7):
 name='link_'+str(i) if i else 'base_link'
 old+='/'+name
 path='/Robot/L'+str(i)
 if i:
  v,b=orig[i-1];p=p+r.apply(v);r=r*b*R.from_rotvec([0,0,q[i-1]])
 m=float(arm.find(f"link[@name='{name}']/inertial/mass").get('value'))
 prim=body(path,p,r,m+(.65 if i==6 else 0))
 for child in src.GetPrimAtPath(old).GetChildren():
  if child.IsA(G.Mesh):
   s.OverridePrim(path+'/'+child.GetName()).GetReferences().AddReference(str(root/'A0912_2F85.usdc'),child.GetPath())
 h=G.Xform.Define(s,path+'/hulls');h.GetPrim().GetReferences().AddReference(str(root/'collision.usdc'),'/'+name);h.MakeInvisible()
 for c in h.GetPrim().GetChildren():
  collide(c);P.MeshCollisionAPI.Apply(c).CreateApproximationAttr('convexHull')
 if not i:joint(P.FixedJoint,'anchor',None,path,p,r)
 else:
  n=i-1
  j=joint(P.RevoluteJoint,'j'+str(i),prev,path,v,b);j.CreateAxisAttr('Z')
  X.PhysxJointAPI.Apply(j.GetPrim()).CreateMaxJointVelocityAttr(float(np.degrees(speed[n])))
  X.JointStateAPI.Apply(j.GetPrim(),'angular').CreatePositionAttr(float(np.degrees(q[n])))
  drives.append(drive(j,'angular',np.degrees([lo[n],hi[n]]),[4000,4000,2500,500,500,200][n],[55,55,35,6,6,2][n],force[n],np.degrees(q[n])))
 prev=path
tool=path+'/Robotiq_2F85'
s.OverridePrim(tool).GetReferences().AddReference(str(root/'A0912_2F85.usdc'),old+'/Robotiq_2F85')
box(path+'/palm',[0,0,.036],[.074,.074,.072],hidden=True)
G.Xform.Define(s,path+'/TCP').AddTranslateOp().Set((0,0,tcp))
pads=[]
for sign,side in [(1,'right'),(-1,'left')]:
 finger='/Robot/'+side
 v=np.array([sign*.0465,0,tcp])
 body(finger,p+r.apply(v),r,.14)
 box(finger+'/contact',[0,0,0],[.008,.022,.0375],(.08,.08,.09))
 for part in ['driver','spring_link']:
  sub='/base_mount/base/'+side+'_'+part
  s.GetPrimAtPath(tool+sub).SetActive(False)
  pivot=G.Xform.Define(s,finger+'/'+part+'Offset')
  pivot.AddTranslateOp().Set(Gf.Vec3d(*(-v)))
  pivot.AddOrientOp().Set(Q(R.from_euler('z',-np.pi/2)))
  pivot.AddTranslateOp(opSuffix='mount').Set((0,0,.0108))
  s.OverridePrim(str(pivot.GetPath())+'/piece').GetReferences().AddReference(str(root/'A0912_2F85.usdc'),old+'/Robotiq_2F85'+sub)
 j=joint(P.PrismaticJoint,side+'Slide',path,finger,v,R.identity());j.CreateAxisAttr('X')
 pads.append(drive(j,'linear',sorted([0,-sign*.0425]),10000,90,30,0))
UsdLux.DomeLight.Define(s,'/Light').CreateIntensityAttr(650)
dt=1/240
sampling=False
from pxr import PhysicsSchemaTools
contacts=set();active=set()
def report(headers,data):
 for h in headers:
  pair=tuple(str(PhysicsSchemaTools.intToSdfPath(a)) for a in (h.actor0,h.actor1))
  if h.num_contact_data:
   contacts.add(pair);active.add(pair)
  else:active.discard(pair)
for prim in s.Traverse():
 if prim.HasAPI(P.RigidBodyAPI):X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0)
sub=sim.subscribe_contact_report_events(report)
def states():
 return np.array([((pose('/Robot/L'+str(i))[1]*b).inv()*pose('/Robot/L'+str(i+1))[1]).as_rotvec()[2] for i,(_,b) in enumerate(orig)])
def start():
 global tick
 tick=0
 sim.attach_stage(UsdUtils.StageCache.Get().GetId(s).ToLongInt())
def advance(n):
 if options.get("trace"):
  for _ in range(n//4):
   snapshot()
   physics(4)
  return
 physics(n)
def physics(n):
 global tick
 for _ in range(n):
  sim.simulate(dt,tick*dt);sim.fetch_results();tick+=1
 if n!=4 or sampling:ph.update_transformations(False,True,True,False)
def measure():
 x,t=pose('/Robot/L6/TCP')
 gap=np.linalg.norm(pose('/Robot/right')[0]-pose('/Robot/left')[0])-.008
 return x,t,gap
def command(z,gap):
 for d,val in zip(drives,np.degrees(z)):d.Set(float(val))
 for sign,d in zip([1,-1],pads):d.Set(float(sign*(gap-.085)/2))


