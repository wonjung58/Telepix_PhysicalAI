"""Validation-only observation test. No policy rollout. Keep FK and camera calibration frozen."""
from pathlib import Path
import sys,json,csv
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent/'submission/peg-in-hole'
sys.path[:0]=[str(root),str(root/'step85')]
from wrist import observe
paths=['/Robot/L'+str(i) for i in range(7)]+['/Robot/left','/Robot/right','/Peg']
src=(root/'step85/render.py').read_text(encoding='utf-8-sig')
exec(src[src.index('# Use the Step'):src.index('proc=subprocess')])
from detector import normalize
def render_at(x,poses):
 t=wrist.copy();t[:3,3]+=np.array([x*.001,0,0])
 return render(poses[6]@t,cfg['vfov'][1],poses)
rows=[]
for seed in json.loads((root/'step6/splits.json').read_text())['validation']:
 with np.load(here.parent/f'step6/raw/{seed}.npz') as z:
  assert list(z['paths'])==paths
  posevec=z['poses'];state=z['state']
 frames=np.load(here.parent/f'episodes/{seed}/rgb.npy',mmap_mode='r')
 for k in [60,70,77,82,86,90]:
  i=2*k;poses=list(map(mat,posevec[i]))
  gt=posevec[i,-1,:2];q=state[i]
  im=frames[k,1]
  assert np.array_equal(render_at(0,poses),im)
  for case,image in [('original',im),('gain0.8',np.rint(im*.8).astype('u1')),('gain1.2',np.rint(im*1.2).clip(0,255).astype('u1')),('mount+2mm',render_at(2,poses)),('mount-2mm',render_at(-2,poses))]:
   for method,x in [('fixed',image),('relative',normalize(image))]:
    loc=observe(x,q)
    err=None if loc is None else float(np.linalg.norm(loc[:2]-gt)*1000)
    rows.append(dict(seed=seed,frame=k,condition=case,method=method,xy_error_mm=err))
with (here/'perception.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary={}
for a in sorted({r['condition'] for r in rows}):
 summary[a]={}
 for b in ['fixed','relative']:
  data=[r['xy_error_mm'] for r in rows if r['condition']==a and r['method']==b]
  assert len(data)==120
  ok=[e for e in data if e is not None]
  summary[a][b]=dict(total=len(data),located=len(ok),median_mm=float(np.median(ok)) if ok else None,p95_mm=float(np.percentile(ok,95)) if ok else None)
 print(a,summary[a])
(here/'perception.json').write_text(json.dumps(summary,indent=2))
