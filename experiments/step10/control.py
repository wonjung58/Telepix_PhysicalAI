from pathlib import Path
import hashlib,json,sys,os
here=Path(__file__).resolve().parent
repo=here.parent/'submission/peg-in-hole'
def read(p):return p.read_text(encoding='utf-8-sig')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
plans=[dict(name=k,split='ablation',n=20,frames=480,stride=6,ensemble=True,**v) for k,v in [
 ('mean',{}),('mean_corrected',dict(radial=True,place_trim=-.0019))]]
seeds=list(range(50000,50020))
for f in ['step6/splits.json','step85/splits.json']:
 assert set(seeds).isdisjoint(sum(json.loads(read(repo/f)).values(),[]))
for f,h in json.loads(read(repo/'release.json')).items():assert sha(repo/f)==h,f
spec=dict(plans=plans,seeds=seeds,runner=sha(here/'control.py'),mean=sha(here/'mean.npy'),stream=sha(here/'control_render.py'),infer=sha(here/'control_infer.py'),release=sha(repo/'release.json'),scene=sha(repo/'workcell.usda'))
lock=here/'controls.json'
if not lock.exists():
 with lock.open('x') as f:json.dump(spec,f,indent=2)
assert json.loads(read(lock))==spec
if '--freeze' in sys.argv:sys.exit()
# Keep the released controller, rendering, dynamics and grader intact except the wrist switch.
def patch(src,a,b):
 assert src.count(a)==1,a
 return src.replace(a,b)
loop=patch(read(repo/'step85/loop.py'),'if estimates:',"if estimates and plan.get('radial'):")
src=read(repo/'step85/run.py')
src=src[:src.index('cfgfile=')]+"""config=plans
groups={'ablation':seeds}
"""+src[src.index('original=config'):]
src=src[:src.index("  if plan['split']=='test':")]+"""  assert plan in plans and seeds==spec['seeds']
  folder=here/plan['name'];folder.mkdir(exist_ok=True)
"""+src[src.index('  for seed in seeds:'):]
src=patch(src,"source('step8/loop.py' if original else 'step85/loop.py')","loop")
src=patch(src,"if out.with_suffix('.json').exists():","if out.with_suffix('.json').exists() and out.with_suffix('.npz').exists():")
src=patch(src,"   gc.collect();ctx.new_stage()","   print('RUN',plan['name'],seed,flush=True);gc.collect();ctx.new_stage()")
src=patch(src,"(base/'step8' if original else work)/'render.py'","here/'control_render.py'")
__file__=str(repo/'step85/run.py')
exec(compile(src,__file__,'exec'))
