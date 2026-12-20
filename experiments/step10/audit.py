"""Independent checks on 60 Hz Isaac Sim traces, without changing the original grade."""
from pathlib import Path
from itertools import product,combinations
from collections import Counter
from scipy.spatial.transform import Rotation
from scipy.stats import binomtest
import numpy as np,json,csv,sys,hashlib,math
root=Path(__file__).resolve().parent
repo=root.parent/'submission/peg-in-hole'
hole=np.array([.55,.14])
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
protocol=read(root/'protocol.json')
assert protocol['runner']==sha(root/'run.py') and protocol['release']==sha(repo/'release.json')
for f,h in read(repo/'release.json').items():assert sha(repo/f)==h
def save(name,rows):
 with (root/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
corners=np.array(list(product([-14.,14.],[-14.,14.],[-45.,45.])))
edges=np.array([(i,j) for i,j in combinations(range(8),2) if np.count_nonzero(corners[i]!=corners[j])==1])
def geometry(p):
 # The box clipped to z in [0,35] mm has only original corners and edge-plane intersections.
 R=Rotation.from_quat(p[:,3:]).as_matrix()
 yaw=np.rad2deg(np.arctan2(R[:,1,0],R[:,0,0]))
 angle=np.abs((yaw+45)%90-45)
 center=(p[:,:3]-np.r_[hole,0])*1000
 pts=corners@R.transpose(0,2,1)+center[:,None,:]
 a,b=pts[:,edges[:,0]],pts[:,edges[:,1]]
 pool=[np.where(((pts[:,:,2]>=0)&(pts[:,:,2]<=35))[:,:,None],pts[:,:,:2],np.nan)]
 for z in [0.,35.]:
  d=b-a
  t=np.divide(z-a[:,:,2],d[:,:,2],out=np.full(d.shape[:2],np.nan),where=d[:,:,2]!=0)
  xy=a[:,:,:2]+t[:,:,None]*d[:,:,:2]
  pool.append(np.where(((t>=0)&(t<=1))[:,:,None],xy,np.nan))
 extent=np.max(np.nan_to_num(np.abs(np.concatenate(pool,axis=1)),nan=-np.inf),axis=(1,2))
 clearance=16-extent
 # Negative values mean the section exceeds the opening, not necessarily wall penetration.
 return angle,clearance
def events(a):
 both=a[:,6]==2
 masks=[both,both&(a[:,2]>=.14),both&(a[:,2]>=.14)&(a[:,1]>.08),
        both&(a[:,3]<2)&(a[:,5]>=33),(a[:,6]==0)&(a[:,10]>=.08),(a[:,6]==0)&(a[:,10]>=.08)&(a[:,9]>=.16)]
 names=['grasp','lift','transfer','insert','release','retreat']
 times=dict.fromkeys(names,None)
 i=0
 for k,m in zip(names,masks):
  idx=np.flatnonzero(m[i:])
  if not len(idx):break
  i+=int(idx[0])+1
  times[k]=i
 return times
def verify_policy(z,plan):
 # Reconstruct the no-wrist action path from the ACT chunks, incl. temporal average and rate limiting.
 pred=z['predictions'].astype(float)
 cmds=z['action']
 prev=np.r_[[-.07092627174293924,.16643558939139697,1.891849373601137,.00046110342737274774,1.0831041113065698,3.0702466409101192],.085]
 from motion import speed,fk
 for i in range(480):
  j=i%6
  target=np.mean([pred[i//6-k,j+k*6] for k in range(i//6+1) if j+k*6<50],axis=0)
  if plan.get('trim'):target[0]+=plan['trim']*np.clip((-target[0]-.1)/.15,0,1)
  if plan.get('place_trim') and target[0]>.08:
   target[0]+=plan['place_trim']*np.clip((target[0]-.08)/.08,0,1)*np.clip((.17-fk(target[:6])[0][2])/.045,0,1)
  limit=np.r_[speed,.20]/30
  now=prev+np.clip(target-prev,-limit,limit)
  assert np.max(np.abs(cmds[i*2:i*2+2]-[(now+prev)/2,now]))<1e-8,(i,plan)
  prev=now
def audit(folder,seed,plan,ref,archived):
 name=plan['name']
 path=folder/name/str(seed)
 r=read(path.with_suffix('.json'))
 assert r['plan']==plan and r['seed']==seed
 if archived:assert r==archived
 rng=np.random.default_rng(seed)
 assert np.allclose(r['xy'],[.55,-.14]+rng.uniform(-.035,.035,2),rtol=0,atol=1e-10)
 assert abs(r['yaw']-rng.uniform(-.2,.2))<1e-10
 with np.load(path.with_suffix('.npz')) as z:
  z={k:z[k] for k in z.files}
 a=z['metrics'];p=z['poses'][:,-1]
 assert z['paths'][-1]=='/Peg' and a.shape==(960,11) and z['predictions'].shape==(80,50,7)
 assert np.array_equal(z['tick'],4*np.arange(960))
 assert all(np.isfinite(v).all() for k,v in z.items() if k!='paths')
 assert np.allclose(ref.setdefault(seed,z['poses'][0]),z['poses'][0],rtol=0,atol=1e-7)
 if name in ('mean','mean_corrected'):
  expected=np.load(root/'mean.npy')[np.minimum(384,6*np.arange(80)[:,None]+np.arange(50))]
  assert np.array_equal(expected,z['predictions'])
 if not plan.get('radial'):verify_policy(z,plan)
 # Snapshot at tick n precedes metrics at tick n+4. The final post-step quaternion was not saved.
 assert np.allclose(p[1:,:3],a[:-1,:3],rtol=0,atol=1e-7)
 axis=Rotation.from_quat(p[1:,3:]).as_matrix()[:,:,2]
 assert np.max(abs(np.rad2deg(np.arccos(axis[:,2].clip(-1,1)))-a[:-1,4]))<1e-4
 assert np.max(abs(35-a[:-1,2]*1000+45*axis[:,2]-a[:-1,5]))<1e-5
 assert np.max(abs(np.linalg.norm(a[:,:2]-hole,axis=1)*1000-a[:,3]))<1e-6
 tail=a[-61:]
 xy,tilt,depth,drift=tail[:,3].max(),tail[:,4].max(),tail[:,5].min(),1000*np.linalg.norm(tail[:,:3]-tail[0,:3],axis=1).max()
 m=dict(xy_mm=xy,tilt_deg=tilt,depth_mm=depth,drift_mm=drift)
 assert all(abs(v-r['metrics'][k])<1e-6 for k,v in m.items())
 both=a[:,6]==2
 checks=dict(grasp=both.any(),lift=(both&(a[:,2]>=.14)).any(),transfer=(both&(a[:,2]>=.14)&(a[:,1]>.08)).any(),
  insert=(both&(a[:,3]<2)&(a[:,5]>=33)).any(),release=(tail[:,6]==0).all() and (tail[:,10]>=.08).all(),
  retreat=(tail[:,9]>=.16).all(),center=xy<=1.5,axis=tilt<=1,depth=depth>=33,stability=drift<=.3)
 assert all(v==r['checks'][k] for k,v in checks.items())
 assert all(r['checks'].values())==r['success']
 assert next((k for k,v in r['checks'].items() if not v),'')==r['failure']
 times=events(a)
 angle,gap=geometry(p[-60:])
 seated=depth>=33 and tilt<=1 and xy<4
 margin=float(gap.min()) if seated and np.isfinite(gap).all() else None
 held=a[both&(a[:,1]>.08)&(a[:,2]>.087)]
 held_y=abs(1000*(held[-1,1]-held[-1,8])) if len(held) else None
 return dict(seed=seed,variant=name,success=int(r['success']),failure=r['failure'],**m,
  estimates=len(z.get('estimates',[])),ordered=int(times['retreat'] is not None),yaw90_deg=float(angle.max()),min_margin_mm=margin,
  held_abs_y_mm=held_y,**{k+'_tick60':v for k,v in times.items()},
  **{'pass_'+str(t):int(xy<=t and all(v for k,v in r['checks'].items() if k!='center')) for t in [.5,1.,1.5,2.]})
def summarize(rows):
 passed=[r for r in rows if r['success']]
 n=len(rows);p=len(passed)/n;z=1.96
 c=(p+z*z/(2*n))/(1+z*z/n);h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
 def stat(key,fn,group):
  a=[r[key] for r in group if r[key]!=None]
  return float(fn(a)) if a else None
 return dict(n=n,passed=len(passed),wilson95=[max(0.,c-h),min(1.,c+h)],failures=dict(Counter(r['failure'] for r in rows if not r['success'])),
  xy_median_mm=stat('xy_mm',np.median,rows),held_abs_y_median_mm=stat('held_abs_y_mm',np.median,rows),
  held_n=sum(r['held_abs_y_mm'] is not None for r in rows),
  unordered_pass=sum(1-r['ordered'] for r in passed),pass_yaw_max_deg=stat('yaw90_deg',max,passed),
  pass_margin_min_mm=stat('min_margin_mm',min,passed),pass_outside_by_over_10um=sum(r['min_margin_mm'] is not None and r['min_margin_mm']<-.01 for r in passed),
  pass_counts={k:sum(r[k] for r in rows) for k in rows[0] if k.startswith('pass_')})
def main(hist,light=False):
 ref={};groups={};summaries={}
 if light:
  spec=read(root/'lights.json')
  plans=spec['plans'];seeds=spec['seeds'];folder=root
  assert set(seeds).isdisjoint(protocol['seeds'])
  for k,f in [('runner','light.py'),('detector','detector.py'),('stream','light_render.py'),('infer','light_infer.py')]:
   assert spec[k]==sha(root/f)
 elif hist:
  folder=root.parent/'step85'
  plans=list(read(repo/'step85/frozen.json').values())
  seeds=read(repo/'step85/splits.json')['test']
 else:
  controls=read(root/'controls.json')
  assert controls['seeds']==protocol['seeds']
  for k,f in [('runner','control.py'),('mean','mean.npy'),('stream','control_render.py'),('infer','control_infer.py')]:
   assert controls[k]==sha(root/f)
  folder=root;plans=protocol['plans']+controls['plans'];seeds=protocol['seeds']
 for plan in plans:
  k=plan['name']
  ev=read(repo/f'evidence/{k}_episodes.json') if hist else [None]*len(seeds)
  rows=[audit(folder,s,plan,ref,e) for s,e in zip(seeds,ev,strict=True)]
  groups[k]=rows
  summaries[k]=summarize(rows)
  print(k,summaries[k],flush=True)
 pairs=[]
 for a,b in combinations(groups,2):
  d=[y['success']-x['success'] for x,y in zip(groups[a],groups[b],strict=True)]
  g,l=d.count(1),d.count(-1)
  pairs.append(dict(a=a,b=b,gain=g,loss=l,unchanged=d.count(0),delta_pp=100*(g-l)/len(d),
   exact_p=binomtest(g,g+l,.5).pvalue if g+l else 1.))
 tag='lighting' if light else ('historical' if hist else 'ablation')
 save(tag,sum(groups.values(),[]));save(tag+'_pairs',pairs)
 (root/(tag+'.json')).write_text(json.dumps(summaries,indent=2))
if __name__=='__main__':
 sys.path.insert(0,str(repo))
 main('--historical' in sys.argv,'--lighting' in sys.argv)
