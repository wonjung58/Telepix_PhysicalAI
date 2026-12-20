from pathlib import Path
import csv,json,hashlib,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
for name,h in json.loads((root.parent/'release.json').read_text()).items():
 assert hashlib.sha256((root.parent/name).read_bytes()).hexdigest()==h,name
groups=json.loads((root/'splits.json').read_text())
assert len(set(sum(groups.values(),[])))==sum(map(len,groups.values()))
plans=json.loads((root/'frozen.json').read_text())
def columns(name):
 with open(root/name) as f:return list(csv.DictReader(f))
old=columns('baseline.csv');new=columns('results.csv')
assert len(old)==len(new)==100
rows=[]
for u,v in zip(old,new,strict=True):
 assert all(u[k]==v[k] for k in ['seed','x_m','y_m','yaw_rad'])
 seed=int(u['seed'])
 a=dict(seed=seed,x_m=u['x_m'],y_m=u['y_m'],yaw_rad=u['yaw_rad'])
 for row,key in [(u,'baseline'),(v,'test')]:
  p=root/key/str(seed)
  assert json.loads(p.with_suffix('.json').read_text())['plan']==plans[key]
  with np.load(p.with_suffix('.npz')) as z:
   if key=='baseline':initial=z['poses'][0]
   else:
    assert np.allclose(initial,z['poses'][0],atol=1e-7)
    a['observations']=len(z['estimates'])
   assert z['predictions'].shape==(80,50,7)
   m=z['metrics']
   assert np.isclose(np.linalg.norm(m[-61:,:2]-[.55,.14],axis=1).max()*1e3,float(row['xy_mm']))
   a[key+'_fell']=int(m[-1,2]<0)
  a[key+'_pass']=int(row['success']=='True')
  a[key+'_cause']=row['failure']
  a[key+'_xy']=float(row['xy_mm'])
  a[key+'_abs_y']=abs(float(row['held_dy_mm'])) if row['held_dy_mm'] else np.nan
 rows.append(a)
with open(root/'paired.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def col(k):return np.array([r[k] for r in rows])
d=col('test_pass')-col('baseline_pass')
score={'gained':int(sum(d==1)),'lost':int(sum(d==-1)),'unchanged':int(sum(d==0))}
for k in ['baseline','test']:
 p=col(k+'_pass').mean()
 z=1.96
 c=(p+z*z/200)/(1+z*z/100)
 h=z*np.sqrt(p*(1-p)/100+z*z/40000)/(1+z*z/100)
 score[k]=dict(rate=p,wilson95=[c-h,c+h],median_grasp_abs_y_mm=np.nanmedian(col(k+'_abs_y')),p95_grasp_abs_y_mm=np.nanpercentile(col(k+'_abs_y'),95),median_final_xy_mm=np.median(col(k+'_xy')),fell=int(sum(col(k+'_fell'))))
print(score)
(root/'comparison.json').write_text(json.dumps(score,indent=2))
fig,ax=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
colors=['#42648a','#067767']
labels=['Step 8','Step 8.5']
for a in ax:
 a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
for i,k in enumerate(('baseline','test')):
 s=score[k];ci=np.array(s['wilson95'])*100;p=s['rate']*100
 ax[0].bar(i,p,color=colors[i],width=.57)
 ax[0].vlines(i,ci[0],ci[1],color='#172637',lw=2)
 ax[0].text(i,ci[1]+2,f'{p:.0f}%',ha='center',weight='bold')
 for j,(metric,title) in enumerate([('_abs_y','Absolute Y offset before insertion (mm)'),('_xy','Final XY error (mm)')],1):
  x=np.sort(col(k+metric))
  ax[j].step(x,np.arange(1,101),where='post',color=colors[i],lw=2,label=labels[i]);ax[j].set_title(title)
  ax[j].set_ylabel('Cumulative trials');ax[j].legend(loc='lower right')
ax[0].set_xticks([0,1],labels);ax[0].set_ylim(0,112);ax[0].set_title('Success rate / 95% Wilson interval')
ax[2].set_xscale('log');ax[2].axvline(1.5,ls='--',color='#b54a33')
fig.suptitle('ACT vs ACT with wrist correction     /     100 paired initial placements',weight='bold',fontsize=16)
fig.savefig(root/'comparison.png',dpi=140)
