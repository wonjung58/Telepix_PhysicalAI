"""Aligned HWC RGB observations and absolute drive targets. Units radians, metres, seconds."""
from pathlib import Path
import numpy as np,json,sys
from motion import fk
from scipy.spatial.transform import Rotation as R
def frames(path):
 path=Path(path)
 images=np.load(path/'rgb.npy',mmap_mode='r')
 with np.load(path/'samples.npz') as f:d=dict(f)
 for k,t in enumerate(d['timestamp']):
  yield {'observation.images.external':images[k,0],'observation.images.wrist':images[k,1],
         'observation.state':d['state'][k].astype('f4'),'action':d['action'][k].astype('f4'),
         'timestamp':float(t),'episode_index':int(d['episode_id'][k]),'frame_index':k,
         'seed':int(d['seed'][k]),'success':bool(d['success'][k])}
def check(path):
 path=Path(path)
 meta=json.loads((path/'meta.json').read_text())
 source=Path(meta['source'])
 cfg=meta['config']
 log=json.loads(source.with_suffix('.json').read_text())
 data=np.load(source.with_suffix('.npz'))
 ids=np.arange(0,len(data['tick']),60//cfg['fps'])
 assert np.array_equal(data['tick'],4*np.arange(len(data['tick'])))
 assert abs(len(data['tick'])/60-log['sim_s'])<1e-8
 assert np.isfinite(data['action']).all() and np.isfinite(data['state']).all()
 for r in log['steps']:
  if 'step' not in r:continue
  # Hold targets are still in effect at the preceding tick.
  i=round(r['time']*60)
  assert np.allclose(data['action'][i-1,:6],r['target_rad'],atol=1e-6)
  if i<len(data['tick']):
   assert np.allclose(data['state'][i,:6],r['actual_rad'],atol=1e-5)
   assert np.allclose(data['poses'][i,-1,:3],r['peg'],atol=1e-5)
 max_mm=0
 n=0
 for row,i in zip(frames(path),ids,strict=True):
  n+=1
  assert row['episode_index']==row['seed']==log['seed'] and row['success']==log['success']
  assert abs(row['timestamp']-i/60)<1e-9
  assert np.allclose(row['action'],data['action'][i]) and np.allclose(row['observation.state'],data['state'][i])
  for cam in ('external','wrist'):
   a=row['observation.images.'+cam]
   assert a.shape==(*cfg['size'][::-1],3) and a.std()>5
  poses=data['poses'][i]
  actual=row['observation.state']
  assert abs(actual[6]-(np.linalg.norm(poses[7,:3]-poses[8,:3])-.008))<1e-6
  max_mm=max(max_mm,1000*np.linalg.norm(fk(actual[:6])[0]-poses[7:9,:3].mean(0)))
 assert max_mm<1
 report=dict(frames=n,controls=len(data['tick']),fps=cfg['fps'],max_fk_pad_mm=float(max_mm),seed=log['seed'],success=log['success'])
 print(report)
 (path/'audit.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':check(sys.argv[1])
