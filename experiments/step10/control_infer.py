from pathlib import Path
import sys,numpy as np
here=Path(__file__).resolve().parent
repo=here.parent/'submission/peg-in-hole'
sys.path[:0]=[str(repo),str(repo/'step85')]
from wrist import observe,features,base,fk
weights=np.load(base/'step85/grasp.npy')
actions=np.load(here/'mean.npy')
assert actions.shape==(385,7)
i=0
while True:
 data=sys.stdin.buffer.read(56)
 if not data:break
 q=np.frombuffer(data,'<f8')
 rgb=np.frombuffer(sys.stdin.buffer.read(2*384*640*3),np.uint8).reshape(2,384,640,3)
 y=actions[np.minimum(i+np.arange(50),384)]
 i=(i+6)%480
 est=np.full(6,np.nan)
 if q[0]<-.16 and q[6]>.07 and .06<fk(q[:6])[0][2]<.19:
  pt=observe(rgb[1],q)
  if pt is not None:est=features(pt)@weights
 sys.stdout.buffer.write(np.r_[y.flatten(),est].astype('<f4').tobytes());sys.stdout.buffer.flush()
assert i==0
