from pathlib import Path
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=Path(__file__).resolve().parent
r=[json.loads(x) for x in (p/'main.jsonl').read_text().splitlines()]
m=json.loads((p/'metrics.json').read_text())
with (p/'curve.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(r[-1]));w.writeheader();w.writerows(r)
fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
for ax,key,title,scale in zip(axes,['l1','arm_rad','gap_mm'],['Normalized L1','Joint MAE (degrees)','Pad gap MAE (mm)'],[1,180/np.pi,1]):
 ax.plot([v['step']/1000 for v in r],[v[key]*scale for v in r],color='#117d85',marker='.',lw=2)
 ax.set_yscale('log');ax.set_title(title);ax.grid(alpha=.2);ax.set_xlabel('Training step (thousands)')
 ax.spines[['top','right']].set_visible(False)
 ax.axvline(m['best']['step']/1000,color='#de7228',ls='--')
fig.suptitle('ACT   /   Validation on expert observations   •   20 episodes',weight='bold')
fig.savefig(p/'curve.png',dpi=145)

