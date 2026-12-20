from train import load,batch,splits
from model import ACT,K,root
from features import make_backbone
import numpy as np,torch,json,shutil,sys
sys.path.insert(0,str(root.parent))
from motion import fk

@torch.no_grad()
def test_validation():
 rows=[json.loads(line) for line in (root/'main.jsonl').read_text().splitlines()]
 assert rows[-1]['step']==20000 and len(rows)==21
 best=min(rows[1:],key=lambda r:r['l1'])
 ck=root/('step_%05d.pt'%best['step'])
 state=torch.load(ck,weights_only=True,map_location='cpu')
 assert state['metrics']==best
 m=ACT().cuda().eval()
 m.load_state_dict(state['model'])
 data=load('validation')
 x,s,a=data
 b=make_backbone()
 raw=np.load(root.parent/'episodes'/str(splits['validation'][0])/'rgb.npy',mmap_mode='r')
 ids=torch.tensor([0,50,90,120,240,300])
 img=torch.from_numpy(raw[ids.numpy()].copy()).cuda()
 full=m.predict(b,img,s[ids])
 cached=m(x[ids].cuda(),s[ids])[0]*m.action_std+m.action_mean
 rgb_diff=(cached-full).abs().max().item()
 assert torch.isfinite(full).all() and rgb_diff<.01
 total=0;norm=0;hold=0;shuffled=0;preds=[]
 for i in torch.arange(len(s)).split(64):
  feats,obs,y,pad=batch(m,data,i)
  v=m(feats,obs)[0]
  wrong=m(x[(i+385)%len(s)].cuda(),obs)[0]
  stay=(obs-m.action_mean)/m.action_std
  mask=~pad
  total+=int(mask.sum())*7
  norm+=float((v-y).abs()[mask].sum())
  hold+=float((stay[:,None]-y).abs()[mask].sum())
  shuffled+=float((wrong-y).abs()[mask].sum())
  preds.append((v[:,0]*m.action_std+m.action_mean).cpu().numpy())
 first=np.concatenate(preds)
 target=a.cpu().numpy()
 assert np.isfinite(first).all()
 np.save(root/'validation_first.npy',first)
 error=np.abs(first-target)
 def positions(arr):return np.stack([fk(r[:6])[0] for r in arr])
 mm=np.linalg.norm(positions(first)-positions(target),axis=1)*1000
 stages=json.loads((root.parent/'step6/raw/20000.json').read_text())['steps']
 t=(np.arange(len(s))%385)/30
 start=0
 phases={}
 for row in stages+[dict(step='stability',time=13)]:
  sel=(t>=start)&(t<row['time'])
  phases[row['step']]=dict(tcp_mean_mm=float(mm[sel].mean()),tcp_p95_mm=float(np.percentile(mm[sel],95)),gap_mae_mm=float(error[sel,6].mean()*1000))
  start=row['time']
 report=dict(best=best,validation_frames=len(s),rgb_vs_cache_max_abs=rgb_diff,fp32_l1=norm/total,hold_l1=hold/total,wrong_episode_images_l1=shuffled/total,
  first_arm_mae_rad=float(error[:,:6].mean()),first_gap_mae_mm=float(error[:,6].mean()*1000),tcp_command_mean_mm=float(mm.mean()),phases=phases)
 print(json.dumps(report,indent=2))
 (root/'metrics.json').write_text(json.dumps(report,indent=2))
 shutil.copyfile(ck,root/'best.pt')
 torch.save(b.state_dict(),root/'resnet18.pt')
if __name__=='__main__':test_validation()
