from pathlib import Path
import numpy as np,json,sys
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
from motion import fk,tcp
cam=json.loads((base/'cameras.json').read_text(encoding='utf-8-sig'))
eye,look,up=np.array(cam['wrist'])
z=eye-look;z/=np.linalg.norm(z)
x=np.cross(up,z);x/=np.linalg.norm(x)
y=np.cross(z,x)
f=192/np.tan(np.deg2rad(cam['vfov'][1]/2))
def observe(im,q):
 # Top face in the wrist image. Exclude the darker vertical faces.
 v,u=np.where((im[:,:,0]>215)&(im[:,:,1]<160)&(im[:,:,2]<75))
 if len(v)<300:return None
 p,r=fk(q[:6])
 c=p+r.apply(eye-[0,0,tcp])
 rays=r.apply((u[:,None]-319.5)*x+(191.5-v[:,None])*y-f*z)
 pts=c[:2]+rays[:,:2]*((.09-c[2])/rays[:,2:3])
 # Fit the nearest visible edge of the square. Its far edge can be occluded.
 if np.ptp(pts,axis=0).max()>.05:return None
 # Find orientation of the near boundary by least area in XY.
 angles=np.linspace(-.25,.25,101)
 axes=np.stack([np.cos(angles),np.sin(angles)])
 xy=(pts-pts.mean(0))*1000
 a=xy@axes;b=xy@np.stack([-axes[1],axes[0]])
 widths=np.ptp(a,axis=0);heights=np.ptp(b,axis=0)
 k=np.argmin(widths*heights)
 if widths[k]<23:return None
 # camera faces in world +Y during descent
 co,si=axes[:,k]
 center=pts.mean(0)+np.array([[co,-si],[si,co]])@np.array([.5*(a[:,k].max()+a[:,k].min()),b[:,k].min()+13.65])*.001
 return np.r_[center,angles[k]]
def features(pt):
 x,y,t=pt
 a,b=(x-.55)/.04,(y+.14)/.04
 return np.array([1,a,b,a*a,b*b,a*b,a**3,b**3,a*a*b,a*b*b,t])
if __name__=='__main__':
 splits=json.loads((base/'step85/splits.json').read_text(encoding='utf-8-sig'))
 X=[];Y=[]
 for name in ['train','validation']:
  errs=[]
  for seed in splits[name]:
   d=base/'episodes'/str(seed)
   with np.load(d/'samples.npz') as data:q=data['state'];action=data['action']
   im=np.load(d/'rgb.npy',mmap_mode='r')
   for i in [60,70,77,82,86,90]:
    obs=observe(im[i,1],q[i])
    if obs is None:continue
    if name=='train':
     X.append(features(obs));Y.append(action[100,:6])
    else:errs.append(features(obs)@w-action[100,:6])
  if name=='train':
   w=np.linalg.lstsq(X,Y,rcond=None)[0]
   np.save(base/'step85/grasp.npy',w)
   print('train images',len(X))
  else:print('validation images',len(errs),'mae',np.mean(np.abs(errs),axis=0))
