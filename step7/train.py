from model import ACT,K,root
import torch,time,math,json,csv,numpy as np,sys
from pathlib import Path
from torch.nn import functional as F
torch.set_num_threads(2)
torch.manual_seed(817)
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32=True
splits=json.loads((root.parent/'step6/splits.json').read_text())
def load(split,smoke=False):
 assert split in ('train','validation')
 seeds=splits[split][:1] if smoke else splits[split]
 images=torch.empty(len(seeds)*385,2,512,6,10,dtype=torch.float16)
 states=[];actions=[]
 for j,seed in enumerate(seeds):
  path=root/'cache'/f'{seed}.npy'
  limit=time.time()+1200
  while not path.exists():
   if time.time()>limit:raise TimeoutError(seed)
   time.sleep(2)
  images[j*385:(j+1)*385].copy_(torch.from_numpy(np.load(path)))
  with np.load(root.parent/'episodes'/str(seed)/'samples.npz') as f:
   assert np.all(f['seed']==seed) and np.all(f['success']) and len(f['state'])==385
   states.append(f['state']);actions.append(f['action'])
 return images,torch.tensor(np.concatenate(states),device='cuda',dtype=torch.float32),torch.tensor(np.concatenate(actions),device='cuda',dtype=torch.float32)
def batch(m,data,ids):
 images,s,a=data
 x=images.index_select(0,ids).cuda()
 idx=ids.cuda()
 end=idx-idx%385+384
 jj=idx[:,None]+torch.arange(K,device='cuda')
 pad=jj>end[:,None]
 y=(a[jj.minimum(end[:,None])]-m.action_mean)/m.action_std
 return x,s[idx],y,pad
@torch.no_grad()
def evaluate(m,data,ids):
 m.eval()
 sums=torch.zeros(6,device='cuda',dtype=torch.float64)
 for ii in ids.split(64):
  x,s,y,pad=batch(m,data,ii)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   pred,_=m(x,s)
  err=(pred-y).abs().masked_fill(pad[...,None],0)
  units=err*m.action_std
  sums+=torch.stack([err.sum()/7,units[:,:,:6].sum()/6,units[:,:,6].sum()*1000,units[:,0,:6].sum()/6,units[:,0,6].sum()*1000,(~pad).sum()])
 m.train()
 a,b,c,d,e,n=sums.tolist()
 return dict(l1=a/n,arm_rad=b/n,gap_mm=c/n,first_arm_rad=d/len(ids),first_gap_mm=e/len(ids))
def run(smoke):
 name='smoke' if smoke else 'main'
 print(name,torch.__version__,torch.cuda.get_device_name())
 tr=load('train',smoke)
 va=tr if smoke else load('validation')
 m=ACT().cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.0001,weight_decay=1e-4,fused=True)
 fixed=torch.tensor([0,48,91,144,180,216,270,309])
 ids=fixed if smoke else torch.arange(len(va[1]))
 steps=400 if smoke else 20000
 interval=100 if smoke else 1000
 start=time.monotonic()
 pre=evaluate(m,va,ids)
 print('before',pre)
 best=pre['l1']
 cfg=dict(chunk=K,batch=8,steps=steps,seed=817,backbone='resnet18 frozen',lr_max=.0001,kl_weight=1,eval_every=interval)
 with (root/(name+'.jsonl')).open('w') as log:
  print(json.dumps(dict(step=0,**pre)),file=log,flush=True)
  total=torch.zeros(2,device='cuda')
  for step in range(1,steps+1):
   lr=.0001 if smoke else .0001*min(1,step/400)*(.1+.9*(1+math.cos(math.pi*step/steps))/2)
   opt.param_groups[0]['lr']=lr
   idx=fixed if smoke else torch.randint(len(tr[1]),(8,))
   x,s,y,pad=batch(m,tr,idx)
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    pred,kl=m(x,s,y,pad)
    l1=(pred-y).abs().masked_fill(pad[...,None],0).sum()/(7*(~pad).sum())
    loss=l1+kl
   loss.backward()
   torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
   opt.step()
   total+=torch.stack([l1.detach(),kl.detach()])
   if step%interval==0:
    stat=evaluate(m,va,ids)
    row=dict(step=step,lr=lr,train_l1=total[0].item()/interval,kl=total[1].item()/interval,seconds=time.monotonic()-start,peak_MiB=torch.cuda.max_memory_allocated()/2**20,**stat)
    assert all(math.isfinite(v) for v in row.values())
    print(row,flush=True);print(json.dumps(row),file=log,flush=True);total.zero_()
    if not smoke:
     tmp=root/'new.pt'
     torch.save(dict(model=m.state_dict(),config=cfg,metrics=row),tmp)
     tmp.replace(root/('step_%05d.pt'%step))
    best=min(best,stat['l1'])
   elif step%200==0:print('step',step,round(time.monotonic()-start,2))
 if smoke:assert stat['l1']<pre['l1']*.4
 print('COMPLETE',name,best)
if __name__=='__main__':
 run(True)
 if '--smoke' not in sys.argv:run(False)

