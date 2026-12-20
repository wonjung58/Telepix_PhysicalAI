from pathlib import Path
import torch,numpy as np,torchvision as tv,json
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.models._utils import IntermediateLayerGetter
root=Path(__file__).resolve().parent
def make_backbone():
 b=tv.models.resnet18(weights=tv.models.ResNet18_Weights.IMAGENET1K_V1,norm_layer=FrozenBatchNorm2d)
 return IntermediateLayerGetter(b,return_layers={'layer4':'feature_map'}).eval().requires_grad_(False).cuda()
def vision(b,rgb):
 x=rgb.permute(0,3,1,2).float()/255
 x=torch.nn.functional.avg_pool2d(x,2)
 x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
 with torch.autocast('cuda',dtype=torch.float16):
  return b(x)['feature_map'].half()
if __name__=='__main__':
 torch.set_num_threads(2)
 print(torch.cuda.get_device_name(),torch.__version__)
 b=make_backbone()
 groups=json.loads((root.parent/'step6/splits.json').read_text())
 (root/'cache').mkdir(exist_ok=True)
 for split in ['train','validation']:
  for seed in groups[split]:
   dst=root/'cache'/f'{seed}.npy'
   if dst.exists():continue
   src=root.parent/'episodes'/str(seed)
   x=np.load(src/'rgb.npy',mmap_mode='r')
   assert x.shape==(385,2,384,640,3)
   out=[]
   for i in range(0,385,32):
    u=torch.from_numpy(x[i:i+32].copy()).cuda().flatten(0,1)
    out.append(vision(b,u).cpu().numpy())
   y=np.concatenate(out).reshape(385,2,512,6,10)
   assert np.isfinite(y).all()
   tmp=dst.with_suffix('.part.npy');np.save(tmp,y);tmp.replace(dst)
   print(seed,torch.cuda.max_memory_allocated()/2**20,flush=True)

