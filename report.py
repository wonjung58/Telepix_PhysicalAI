import csv,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from motion import lo,hi
root=Path(__file__).resolve().parent
dest=root/'validation'
records=[]
order='home approach grasp lift transfer align insert release retreat'.split()
thresholds=dict(xy_mm=1.5,tilt_deg=1,depth_mm=33,drift_mm=.3)
def valid(m):
 return all(np.isfinite(m[k]) and (m[k]>=v if k=='depth_mm' else m[k]<=v) for k,v in thresholds.items())
for k,v in thresholds.items():
 assert valid(thresholds) and not valid({**thresholds,k:v+(-.001 if k=='depth_mm' else .001)})
for seed in range(300,400):
 f=dest/f'{seed}.json'
 if not f.exists() and '--partial' in sys.argv:continue
 d=json.loads(f.read_text())
 rng=np.random.default_rng(seed)
 assert d['seed']==seed and np.allclose(d['xy'],[.55,-.14]+rng.uniform(-.035,.035,2))
 assert abs(d['yaw']-rng.uniform(-.2,.2))<1e-9
 steps=[x for x in d['steps'] if 'step' in x]
 m=next((x['metrics'] for x in steps if 'metrics' in x),{})
 if d['success']:
  assert valid(m) and [x['step'] for x in steps]==order
  for i,x in enumerate(steps):
   assert not x['failure'] and x['mm']<=2 and x['deg']<=1
   assert np.all(lo<=x['actual_rad']) and np.all(hi>=x['actual_rad'])
   assert not any(all(n.startswith('/Robot/') for n in pair) for pair in x['contacts'])
   pads=[any(set(pair)=={'/Peg','/Robot/'+side} for pair in x['active']) for side in ['left','right']]
   if 2<=i<=6:assert all(pads)
   if i>=7:assert not any(pads) and x['gap']>=.08
  assert abs(steps[2]['gap']-.028)<.001 and min(steps[i]['peg'][2] for i in (3,4))>=.14
  assert abs(d['sim_s']-steps[-1]['time']-61/60)<1e-8
  assert abs(1000*np.linalg.norm(np.array(steps[-1]['peg'][:2])-[.55,.14])-m['xy_mm'])<.301
 else:assert d['reason'] and d['failed_at']
 records.append(dict(seed=seed,x=d['xy'][0],y=d['xy'][1],yaw_rad=d['yaw'],success=d['success'],**{k:m.get(k) for k in thresholds},**{k:d[k] for k in ('sim_s','wall_s','failed_at','reason')}))
n=len(records);ok=sum(r['success'] for r in records)
failure=Counter(r['failed_at']+' / '+r['reason'] for r in records if not r['success'])
stats={}
for k in (*thresholds,'wall_s','sim_s'):
 vals=[r[k] for r in records if r[k] is not None]
 if vals:stats[k]=dict(mean=np.mean(vals),p95=np.percentile(vals,95),min=min(vals),max=max(vals))
summary=dict(count=n,successes=ok,rate=ok/n,failures=failure,stats=stats,wall_s_sum=sum(r['wall_s'] for r in records))
print(json.dumps(summary,indent=2))
tag='partial' if n<100 else 'report'
(dest/(tag+'.json')).write_text(json.dumps(dict(summary=summary,episodes=records),indent=2))
with (dest/(tag+'.csv')).open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
fig.suptitle(f'A0912   /   Peg-in-hole     •     {n} randomized trials',fontsize=16,weight='bold')
for a in ax:
 a.spines[['top','right']].set_visible(False)
 a.set_axisbelow(True);a.grid(axis='y',alpha=.18)
a=ax[0]
rates=[np.mean([r['success'] for r in records if f(r['seed'])])*100 for f in [lambda i:i<310,lambda i:i>=310,lambda i:True]]
a.bar_label(a.bar(['Pilot','Follow-up','Total'],rates,color=['#70adbe','#308499','#124564']),fmt='%.1f%%')
a.set_ylim(0,118);a.set_title('Success rate')
a=ax[1];a.hist([r['xy_mm'] for r in records if r['xy_mm'] is not None],bins=12,color='#308499',edgecolor='white')
a.set_xlabel('Maximum radial error (mm)');a.set_title('Settling window  /  1 s')
a=ax[2];a.set_title('Failures by stage and cause')
if failure:a.barh(list(failure.keys()),list(failure.values()),color='#be5738')
else:
 a.axis('off');a.text(.5,.48,'0 failures',ha='center',fontsize=19,color='#124564')
fig.savefig(dest/(tag+'.png'),dpi=150)
