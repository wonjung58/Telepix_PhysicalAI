from export6 import LeRobotDataset,cams,root,groups,prepare
import torch,numpy as np,json,sys,csv
import pyarrow.parquet as pq
torch.set_num_threads(1)
prepare()
def audit(split):
 seeds=groups[split];path=root/'lerobot'/split
 ds=LeRobotDataset(repo_id='local/a0912_'+split,root=path,video_backend='pyav')
 assert ds.fps==30 and len(ds)==385*len(seeds) and ds.num_episodes==len(seeds)
 columns=['index','episode_index','frame_index','timestamp','seed','success','action','observation.state']
 tables=[pq.read_table(p,columns=columns) for p in sorted((path/'data').rglob('*.parquet'))]
 full={k:np.concatenate([np.array(t[k].to_pylist()) for t in tables]) for k in columns}
 assert np.array_equal(full['index'].reshape(-1),np.arange(len(ds)))
 rows=[]
 for j,seed in enumerate(seeds):
  a=slice(385*j,385*(j+1))
  src=root.parent/'episodes'/str(seed)
  log=json.loads((root/'raw'/f'{seed}.json').read_text())
  rng=np.random.default_rng(seed)
  assert np.allclose(log['xy'],np.array([.55,-.14])+rng.uniform(-.035,.035,2)) and abs(log['yaw']-rng.uniform(-.2,.2))<1e-9
  assert log['seed']==seed and log['success'] and len(log['steps'])==9
  for r in log['steps'][2:7]:
   for side in ['right','left']:assert any(set(pair)=={'/Peg','/Robot/'+side} for pair in r['active'])
  for k,v in [('seed',seed),('success',1),('episode_index',j)]:assert np.all(full[k][a]==v)
  assert np.array_equal(full['frame_index'][a].reshape(-1),np.arange(385))
  with np.load(src/'samples.npz') as f:
   dt=np.max(np.abs(full['timestamp'][a].reshape(-1)-f['timestamp']))
   assert dt<1e-6
   for k,v in [('observation.state','state'),('action','action')]:
    assert np.array_equal(full[k][a],f[v].astype('f4'))
  pixels=np.load(src/'rgb.npy',mmap_mode='r')
  for frame in (0,192,384):
   item=ds[j*385+frame]
   assert int(item['seed'].item())==seed and int(item['episode_index'].item())==j
   for c,k in enumerate(cams):
    rgb=(item[k].permute(1,2,0)*255).round().byte().numpy()
    assert np.array_equal(rgb,pixels[frame,c]),(seed,frame,k)
  q=json.loads((src/'audit.json').read_text())
  rows.append(dict(split=split,episode_index=j,seed=seed,x_m=log['xy'][0],y_m=log['xy'][1],yaw_rad=log['yaw'],frames=385,max_time_error_s=float(dt),max_fk_pad_mm=q['max_fk_pad_mm'],**log['steps'][-1]['metrics']))
  if j%10==0:print(split,j,flush=True)
 assert np.allclose(ds.meta.stats['action']['mean'],full['action'].mean(0),atol=1e-5)
 return rows
if __name__=='__main__':
 rows=[]
 for split in ['train','validation']:rows.extend(audit(split))
 assert len(set(r['seed'] for r in rows))==len(rows)==120
 assert not set(groups['test']).intersection(r['seed'] for r in rows)
 assert len({(r['x_m'],r['y_m'],r['yaw_rad']) for r in rows})==120
 with (root/'manifest.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 result=dict(train=100,validation=20,test_used=0,frames=sum(r['frames'] for r in rows),images_compared=120*3*2,
             max_time_error_s=max(r['max_time_error_s'] for r in rows),max_fk_pad_mm=max(r['max_fk_pad_mm'] for r in rows),
             max_xy_mm=max(r['xy_mm'] for r in rows),min_depth_mm=min(r['depth_mm'] for r in rows))
 print(result)
 (root/'audit.json').write_text(json.dumps(result,indent=2))
