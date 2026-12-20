from pathlib import Path
import json,numpy as np,csv,sys,collections
root=Path(__file__).resolve().parent
def read(folder):
 for f in sorted((root/folder).glob('*.json')):
  r=json.loads(f.read_text())
  v=r['seed']
  assert str(v)==f.stem and r['plan']['name']==folder
  rng=np.random.default_rng(v)
  assert np.allclose(r['xy'],[.55,-.14]+rng.uniform(-.035,.035,2)) and np.isclose(r['yaw'],rng.uniform(-.2,.2))
  with np.load(f.with_suffix('.npz')) as z:
   a=z['metrics'];q=z['action'];pred=z['predictions']
   assert np.isfinite(a).all() and np.isfinite(q).all() and np.isfinite(pred).all()
   assert len(a)==2*r['plan'].get('frames',420) and pred.shape[1:]==(50,7)
   assert np.array_equal(z['tick'],4*np.arange(len(a)))
   assert np.all(np.abs(np.diff(q,axis=0))*60<np.array([3.1416]*3+[6.2832]*3+[.2])+1e-5)
  tail=a[-61:]
  m=r['metrics'];c=r['checks']
  assert np.allclose([m['xy_mm'],m['tilt_deg'],m['depth_mm'],m['drift_mm']],[np.linalg.norm(tail[:,:2]-[.55,.14],axis=1).max()*1000,tail[:,4].max(),tail[:,5].min(),np.linalg.norm(tail[:,:3]-tail[0,:3],axis=1).max()*1000])
  settled=m['xy_mm']<=1.5 and m['tilt_deg']<=1 and m['depth_mm']>=33 and m['drift_mm']<=.3
  assert settled==all(c[k] for k in ('center','axis','depth','stability'))
  assert r['success']==all(c.values())
  both=a[:,6]==2
  if r['success']:
   first=0
   for cond in [both,both&(a[:,2]>=.14),both&(a[:,2]>=.14)&(a[:,1]>.08),both&(a[:,3]<2)&(a[:,5]>=33)]:
    first=np.flatnonzero(cond & (np.arange(len(a))>=first))[0]
   assert (tail[:,6]==0).all() and (tail[:,10]>=.08).all() and (tail[:,9]>=.16).all()
  held=a[both&(a[:,1]>.08)&(a[:,2]>.087)]
  yield dict(seed=v,variant=folder,x_m=r['xy'][0],y_m=r['xy'][1],yaw_rad=r['yaw'],success=r['success'],settled=settled,failure=r['failure'],**m,**{k:c[k] for k in ('grasp','lift','transfer','insert','release','retreat')},held_dy_mm=float(1000*(held[-1,1]-held[-1,8])) if len(held) else None,wall_s=r['seconds'])
def summarize(rows):
 passed=[r for r in rows if r['success']]
 data=dict(n=len(rows),passed=len(passed),settled=sum(int(r['settled']) for r in rows),failures=dict(collections.Counter(r['failure'] for r in rows if not r['success'])),stage_counts={k:sum(r[k] for r in rows) for k in ('grasp','lift','transfer','insert','release','retreat')},wall_s=sum(r['wall_s'] for r in rows))
 for group,s in [('all',rows),('success',passed)]:
  if s:data[group]={k:float(np.mean([r[k] for r in s])) for k in ('xy_mm','tilt_deg','depth_mm','drift_mm')}
 return data
def save(name,rows):
 d=summarize(rows);print(name,d)
 with open(root/(name+'.csv'),'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 (root/(name+'.json')).write_text(json.dumps(d,indent=2))
if __name__=='__main__':
 final='final' in sys.argv
 for folder in (['baseline','test'] if final else ['wrist','wrist6']):
  rows=list(read(folder))
  assert [r['seed'] for r in rows]==list(range(40000,40100) if final else range(20000,20020))
  save('results' if folder=='test' else folder,rows)
