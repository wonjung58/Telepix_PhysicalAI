"""Offline check of the submitted paired trial records. Standard library only."""
import json,csv,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
ev=here/'evidence'
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
for f,h in load(here/'release.json').items():
 assert hashlib.sha256((here/f).read_bytes()).hexdigest()==h,f
g=load(here/'step85/splits.json')
assert len(set(sum(g.values(),[])))==sum(map(len,g.values()))
paired=list(csv.DictReader((ev/'paired.csv').open(encoding='utf-8-sig')))
assert [int(r['seed']) for r in paired]==g['test']
sets={}
for key in ['baseline','test']:
 rows=load(ev/(key+'_episodes.json'))
 assert [r['seed'] for r in rows]==g['test']
 for r,comparison in zip(rows,paired):
  m=r['metrics'];c=r['checks']
  assert c['center']==(m['xy_mm']<=1.5) and c['axis']==(m['tilt_deg']<=1)
  assert c['depth']==(m['depth_mm']>=33) and c['stability']==(m['drift_mm']<=.3)
  assert r['success']==all(c.values())==bool(int(comparison[key+'_pass']))
  assert r['plan']==load(here/'step85/frozen.json')[key]
 sets[key]=rows
 print(key,sum(r['success'] for r in rows),'/',len(rows))
assert all(a['xy']==b['xy'] and a['yaw']==b['yaw'] for a,b in zip(*sets.values()))
gain=[int(b['success'])-int(a['success']) for a,b in zip(*sets.values())]
assert (gain.count(1),gain.count(-1))==(61,0)
print('100 matched pairs verified. Improved: 61. Regressed: 0.')
