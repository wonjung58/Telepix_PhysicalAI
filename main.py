import sys,os,time,gc
from pathlib import Path
live='--gui' in sys.argv
wrist_view='--wrist' in sys.argv
sys.argv=[v for v in sys.argv if v not in ('--gui','--wrist')]
config=Path(__file__).resolve().parent/(sys.argv[1] if len(sys.argv)>1 else 'single.json')
sys.argv=sys.argv[:1]
from isaacsim import SimulationApp
app=SimulationApp({'headless':not live,'extra_args':['--/physics/updateToUsd=true','--/persistent/physics/numThreads=0','--/physics/cudaDevice=0']})
import omni.usd,omni.physx
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,os.getcwd())
from pxr import Usd,UsdGeom as G,UsdPhysics as P,PhysxSchema as X,Gf,UsdShade,UsdLux
ph=omni.physx.get_physx_interface()
sim=omni.physx.get_physx_simulation_interface()
ctx=omni.usd.get_context()
try:
 from pathlib import Path
 import json
 options=json.loads(config.read_text(encoding='utf-8-sig'))
 results=[]
 for opt in options if isinstance(options,list) else [options]:
  gc.collect();ctx.new_stage()
  scope=dict(globals(),options=opt,began=time.perf_counter())
  for module in ['robot','cell',opt.get('mode','expert')]:
   if module not in ('robot','cell','expert','verify'):raise ValueError(module)
   exec(compile(Path(module+'.py').read_text(encoding='utf-8-sig'),module+'.py','exec'),scope)
   if module=='cell' and (live or opt.get('trace')):
    exec(compile(Path('camera_setup.py').read_text(encoding='utf-8-sig'),'camera_setup.py','exec'),scope)
  results.append(scope['passed'])
  del scope
 print('RESULTS',results,flush=True)
 if not all(results):raise SystemExit(1)
finally:
 app.close()

