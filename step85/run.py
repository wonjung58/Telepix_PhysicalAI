import sys,os,time,gc,json,subprocess
from pathlib import Path
base=Path(__file__).resolve().parents[1]
work=base/'step85'
cfgfile=work/sys.argv[1]
config=json.loads(cfgfile.read_text(encoding='utf-8-sig'))
groups=json.loads((work/'splits.json').read_text())
original=config[0]['name']=='baseline'
assert all((p['name']=='baseline')==original for p in config)
env=os.environ.copy()
for key in ['PYTHONPATH','PYTHONHOME','VIRTUAL_ENV']:env.pop(key,None)
env['PATH']=os.environ['ROBOT_PATH']
proc=subprocess.Popen([env['RENDER_PY'],'-u',str((base/'step8' if original else work)/'render.py')],env=env,cwd=base,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
sys.argv=sys.argv[:1]
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'extra_args':['--/physics/updateToUsd=true','--/persistent/physics/numThreads=0','--/physics/cudaDevice=0']})
import omni.usd,omni.physx
os.chdir(base);sys.path.insert(0,str(base))
from pxr import Usd,UsdGeom as G,UsdPhysics as P,PhysxSchema as X,Gf,UsdShade,UsdLux
ph=omni.physx.get_physx_interface()
sim=omni.physx.get_physx_simulation_interface()
ctx=omni.usd.get_context()
def source(f):return (base/f).read_text(encoding='utf-8-sig')
robot=source('robot.py').replace('q=ik(np.radians([0,30,80,0,70,180]),[.55,0,.24],0)','q=np.array([-.07092627174293924,.16643558939139697,1.891849373601137,.00046110342737274774,1.0831041113065698,3.0702466409101192])')
assert 'q=ik' not in robot
try:
 for plan in config:
  seeds=groups[plan['split']][plan.get('start',0):plan['n']]
  if plan['split']=='test':
   import hashlib
   for name,h in json.loads((base/'release.json').read_text()).items():
    assert hashlib.sha256((base/name).read_bytes()).hexdigest()==h,name
   assert plan==json.loads((work/'frozen.json').read_text())[plan['name']]
  else:assert plan['split']=='validation'
  folder=work/plan['name'];folder.mkdir(exist_ok=True)
  for seed in seeds:
   out=folder/str(seed)
   if out.with_suffix('.json').exists():
    assert json.loads(out.with_suffix('.json').read_text())['plan']==plan
    continue
   gc.collect();ctx.new_stage()
   scope=dict(globals(),options=dict(cpu=True,random=True,seed=seed),began=time.perf_counter())
   for src in [robot,source('cell.py'),source('step8/loop.py' if original else 'step85/loop.py')]:exec(src,scope)
   del scope
 print('COMPLETE')
finally:
 proc.stdin.close();proc.wait(timeout=30);app.close()

