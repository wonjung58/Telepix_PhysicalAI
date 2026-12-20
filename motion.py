import numpy as np, xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
from pathlib import Path
root=Path(__file__).resolve().parent
arm=ET.parse(root/'arm.urdf')
joints=[arm.find(f"joint[@name='joint_{i}']") for i in range(1,7)]
def vec(o,k):return np.fromstring(o.get(k),sep=' ')
orig=[(vec(o,'xyz'),R.from_euler('xyz',vec(o,'rpy'))) for o in [j.find('origin') for j in joints]]
lo,hi,speed,force=np.array([[float(j.find('limit').get(k)) for k in ('lower','upper','velocity','effort')] for j in joints]).T
tcp=.0108+.0609+.0375+.01352+.01875
def fk(q):
 p,r=np.zeros(3),R.identity()
 for a,(v,b) in zip(q,orig):
  p=p+r.apply(v);r=r*b*R.from_rotvec([0,0,a])
 return p+r.apply([0,0,tcp]),r
def goal(yaw):return R.from_euler('ZYX',[yaw,0,np.pi])
def ik(q,x,yaw):
 def err(z):
  p,r=fk(z)
  return np.r_[p-x,(r*goal(yaw).inv()).as_rotvec()*.3]
 z=least_squares(err,q,bounds=(lo,hi),gtol=1e-11).x
 if np.linalg.norm(err(z))>1e-5: raise ValueError(('IK',x,z,err(z)))
 return z
if __name__=='__main__':
 for q in [[0,30,80,0,70,0],[0,30,80,0,70,180],[0,-30,-80,0,-70,0]]:
  try:
   z=ik(np.radians(q),[.55,-.14,.22],0)
   print(np.degrees(z),fk(z)[0],np.degrees(ik(z,[.55,-.14,.06],0)))
  except Exception as e:print(e)
