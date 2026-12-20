from pathlib import Path
import numpy as np
from PIL import Image
p=Path(__file__).resolve().parent
def uv(dx):
 r,g,b=np.asarray(Image.open(p/f'view_{dx}.png')).astype(float).transpose(2,0,1)
 y,x=np.where((b>r*1.7)&(g>r*1.3)&(b>130))
 return [1,x.mean(),y.mean()]
train=[-24,-18,-12,-6,6,12,18,24];test=[-21,-15,-10,10,15,21]
ys=[]
for i in range(8):
 with np.load(p/f'expert/{61000+i}.npz') as z:ys.append(z['action'][::2].flatten())
weights=np.linalg.lstsq(np.array(list(map(uv,train))),ys,rcond=None)[0]
np.savez(p/'linear.npz',linear=(np.array(list(map(uv,test)))@weights).reshape(6,-1,7))

