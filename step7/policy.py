"""Inference for one observation. Returns absolute simulation targets within model limits."""
from model import ACT,root
from torchvision.models import resnet18
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.models._utils import IntermediateLayerGetter
import numpy as np,torch
class Policy:
 def __init__(self):
  ck=torch.load(root/'best.pt',map_location='cpu',weights_only=True)
  self.m=ACT()
  self.m.load_state_dict(ck['model'])
  self.m.cuda().eval()
  self.b=IntermediateLayerGetter(resnet18(weights=None,norm_layer=FrozenBatchNorm2d),return_layers={'layer4':'feature_map'})
  from features import make_backbone
  self.b=make_backbone()
  self.b.cuda().eval()
 def __call__(self,external,wrist,state):
  rgb=np.stack([external,wrist])
  if rgb.shape!=(2,384,640,3) or rgb.dtype!=np.uint8:raise ValueError('Expected 2 RGB uint8 images of size 640x384')
  q=np.array(state,dtype='f')
  if q.shape!=(7,) or not np.isfinite(q).all():raise ValueError('Expected six joint angles (rad) and gap (m)')
  commands=self.m.predict(self.b,torch.from_numpy(rgb[None]).cuda(),torch.from_numpy(q[None]).cuda())[0].cpu().numpy()
  limits=np.array([6.2832,6.2832,2.7925,6.2832,6.2832,6.2832,.085],dtype=np.float32)
  low=-limits.copy();low[6]=0
  if not np.isfinite(commands).all():raise ValueError('Nonfinite ACT output')
  return np.clip(commands,low,limits)
if __name__=='__main__':
 p=Policy()
 d=root.parent/'episodes/20000'
 images=np.load(d/'rgb.npy',mmap_mode='r')
 with np.load(d/'samples.npz') as a:
  for i in (0,90,240,384):
   pred=p(*images[i],a['state'][i])
   assert pred.shape==(50,7) and np.isfinite(pred).all()
   print(i,pred[0])


