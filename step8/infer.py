import sys,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'step7'))
from policy import Policy
torch.set_num_threads(2)
policy=Policy()
while True:
 data=sys.stdin.buffer.read(56)
 if not data:break
 q=np.frombuffer(data,'<f8')
 rgb=np.frombuffer(sys.stdin.buffer.read(2*384*640*3),np.uint8).reshape(2,384,640,3)
 y=policy(*rgb,q)
 sys.stdout.buffer.write(y.astype('<f4').tobytes());sys.stdout.buffer.flush()

