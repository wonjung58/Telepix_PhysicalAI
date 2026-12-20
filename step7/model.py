import torch
from torch import nn
from features import root,vision
import json
D=256
K=50
def enc(n):
 return nn.TransformerEncoder(nn.TransformerEncoderLayer(D,8,1024,.05,'gelu',batch_first=True,norm_first=True),n,nn.LayerNorm(D),enable_nested_tensor=False)
class ACT(nn.Module):
 def __init__(self):
  super().__init__()
  self.img=nn.Linear(512,D)
  self.state=nn.Linear(7,D)
  self.pos=nn.Parameter(torch.randn(1,122,D)*.15)
  self.query=nn.Parameter(torch.randn(1,K,D)*.15)
  self.vae_pos=nn.Parameter(torch.randn(1,K+2,D)*.15)
  self.vae_in=nn.Linear(7,D)
  self.vae=enc(2)
  self.dist=nn.Linear(D,64)
  self.z=nn.Linear(32,D)
  self.encoder=enc(3)
  self.decoder=nn.TransformerDecoder(nn.TransformerDecoderLayer(D,8,1024,.05,'gelu',batch_first=True,norm_first=True),1,nn.LayerNorm(D))
  self.out=nn.Linear(D,7)
  stats=json.loads((root/'train_stats.json').read_text())
  for name,k in [('state','observation.state'),('action','action')]:
   for attr in ['mean','std']:
    self.register_buffer(name+'_'+attr,torch.tensor(stats[k][attr],dtype=torch.float32))
 def forward(self,features,state,actions=None,pad=None):
  b=len(state)
  st=self.state((state-self.state_mean)/self.state_std).unsqueeze(1)
  z=state.new_zeros((b,32))
  kl=state.new_zeros(())
  if actions is not None:
   inp=torch.cat([torch.zeros_like(st),st,self.vae_in(actions)],dim=1)+self.vae_pos
   mask=nn.functional.pad(pad,(2,0),value=False)
   mu,lv=self.dist(self.vae(inp,src_key_padding_mask=mask)[:,0]).float().chunk(2,dim=-1)
   lv=lv.clamp(-12,8)
   kl=.5*(mu.square()+lv.exp()-1-lv).sum(-1).mean()
   z=mu+torch.randn_like(mu)*(lv*.5).exp()
  imgs=self.img(features.transpose(2,4).reshape(b,120,512).float())
  memory=self.encoder(torch.cat([self.z(z)[:,None],st,imgs],1)+self.pos)
  return self.out(self.decoder(self.query.expand(b,-1,-1),memory)).float(),kl
 @torch.no_grad()
 def predict(self,backbone,rgb,state):
  # RGB uint8 [batch,2,384,640,3], physical state [batch,7] on CUDA.
  assert not self.training
  feat=vision(backbone,rgb.flatten(0,1)).reshape(-1,2,512,6,10)
  y,_=self(feat,state)
  return y*self.action_std+self.action_mean

