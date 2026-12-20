from pathlib import Path
import numpy as np,torch,json
from PIL import Image
from torch import nn
p=Path(__file__).resolve().parent
train=[-24,-18,-12,-6,6,12,18,24];test=[-21,-15,-10,10,15,21]
def obs(i):
 im=np.array(Image.open(p/f'view_{i}.png')).astype(float)
 r,g,b=im.transpose(2,0,1);y,x=np.where((b>r*1.7)&(g>r*1.3)&(b>130))
 assert len(x)>100
 return [x.mean(),y.mean()]
x=np.array(list(map(obs,train)));mu=x.mean(0);sd=x.std(0).clip(.01)
def tensor(v):return torch.as_tensor(v,dtype=torch.float32,device='cuda')
X=tensor((x-mu)/sd)
A=[]
for i in range(8):
 assert json.loads((p/f'expert/{61000+i}.json').read_text())['success']
 with np.load(p/f'expert/{61000+i}.npz') as z:A.append(z['action'][::2])
A=np.stack(A);avg=A.mean(0);T=len(avg);scale=np.max(abs(A-avg),axis=(0,1)).clip(.0001)
Y=tensor((A-avg)/scale)
# Conditional variational action chunk model with learned phase queries and a shared mean demonstration.
torch.manual_seed(128);D=32;K=32;L=(T+K-1)//K
class Chunk(nn.Module):
 def __init__(self):
  super().__init__()
  self.phase=nn.Embedding(L,D);self.query=nn.Parameter(torch.randn(K,D)*.2)
  self.visual=nn.Linear(2,D);self.post=nn.Sequential(nn.Linear(7*K+D,64),nn.GELU(),nn.Linear(64,16))
  self.z=nn.Linear(8,D);self.dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(D,4,64,0,batch_first=True),1);self.out=nn.Linear(D,7)
 def forward(self,x,phase,y=None):
  s=self.phase(phase);latent=s.new_zeros((len(s),8));kl=0
  if y is not None:
   m,v=self.post(torch.cat([y.flatten(1),s],1)).chunk(2,1);v=v.clamp(-8,6);latent=m+torch.randn_like(m)*(v*.5).exp();kl=(m.square()+v.exp()-v-1).mean()/2
  memory=torch.stack([self.visual(x),s,self.z(latent)],1)
  return self.out(self.dec(self.query[None]+s[:,None],memory)),kl
net=Chunk().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001)
for n in range(2200):
 i=torch.randint(8,(32,),device='cuda');phase=torch.randint(L,(32,),device='cuda')
 idx=(phase[:,None]*K+torch.arange(K,device='cuda')).clamp_max(T-1);y=Y[i[:,None],idx]
 pred,kl=net(X[i],phase,y);loss=(pred-y).abs().mean()+.02*kl
 opt.zero_grad();loss.backward();opt.step()
 if n==1650:opt.param_groups[0]['lr']=.00025
torch.save(net.state_dict(),p/'chunk.pt')
@torch.no_grad()
def predict(image):
 visual=tensor((np.array(obs(image))-mu)/sd).expand(L,2)
 residual=net(visual,torch.arange(L,device='cuda'))[0].reshape(-1,7)[:T].cpu().numpy()
 return avg+residual*scale
act=np.stack([predict(i) for i in test])
np.savez(p/'commands.npz',act=act,swap=act[::-1],mean=np.repeat(avg[None],6,axis=0))
print(T,x,loss.item(),flush=True)

