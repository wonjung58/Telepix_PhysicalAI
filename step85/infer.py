import sys,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'step7'))
from policy import Policy
torch.set_num_threads(2)
from wrist import observe,features,base,fk
weights=np.load(base/'step85/grasp.npy')
policy=Policy()
while True:
 data=sys.stdin.buffer.read(56)
 if not data:break
 q=np.frombuffer(data,'<f8')
 rgb=np.frombuffer(sys.stdin.buffer.read(2*384*640*3),np.uint8).reshape(2,384,640,3)
 y=policy(*rgb,q)
 est=np.full(6,np.nan)
 if q[0]<-.16 and q[6]>.07 and .06<fk(q[:6])[0][2]<.19:
  pt=observe(rgb[1],q)
  if pt is not None:est=features(pt)@weights
 sys.stdout.buffer.write(np.r_[y.flatten(),est].astype('<f4').tobytes());sys.stdout.buffer.flush()

