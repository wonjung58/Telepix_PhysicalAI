from pathlib import Path
import json,csv,sys
import numpy as np
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p.parent/'submission/peg-in-hole'))
from motion import fk
import matplotlib.pyplot as plt
rows=[]
for kind in ['mean','act','swap','linear']:
 for j,dx in enumerate([-21,-15,-10,10,15,21]):
  f=p/kind/str(62000+j)
  r=json.loads(f.with_suffix('.json').read_text())
  with np.load(f.with_suffix('.npz')) as z:
   a=z['metrics'];cmd=z['action'];initial=z['poses'][0]
  if kind=='mean' and j==0:ref=initial
  assert np.allclose(initial,ref)
  assert np.isclose(np.linalg.norm(a[-61:,:2]-[.55+dx/1000,.14],axis=1).max()*1000,r['metrics']['xy_mm'])
  # Fixed command timestamp selected from expert insertion stage prior to gripper release.
  demo=json.loads((p/'expert/61000.json').read_text());sec=next(s['time'] for s in demo['steps'] if s['step']=='insert')
  ix=round(sec*60)-1
  tcp=fk(cmd[ix,:6])[0]
  rows.append(dict(method=kind,hole_x_mm=dx,command_x_mm=(tcp[0]-.55)*1000,actual_tcp_x_mm=(a[ix,7]-.55)*1000,peg_x_mm=(a[-1,0]-.55)*1000,success=int(r['success']),failure=r['failure'],error_mm=r['metrics']['xy_mm']))
with (p/'results.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
fig,ax=plt.subplots(figsize=(6,4))
for k in ['mean','act','swap','linear']:
 a=[r for r in rows if r['method']==k]
 x=[r['hole_x_mm'] for r in a];y=[r['command_x_mm'] for r in a]
 print(k,sum(r['success'] for r in a),np.polyfit(x,y,1),np.round(y,2),[r['failure'] for r in a])
 ax.plot(x,y,'o-',label=k)
ax.plot([-22,22],[-22,22],'k:',label='ideal');ax.set(xlabel='Physical hole displacement (mm)',ylabel='Commanded TCP displacement at insertion (mm)')
ax.legend();fig.tight_layout();fig.savefig(p/'tracking.png',dpi=160)


