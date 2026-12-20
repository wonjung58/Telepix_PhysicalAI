from pathlib import Path
import sys,os,json,time,gc
here=Path(__file__).resolve().parent
base=here.parent/'submission/peg-in-hole'
os.chdir(base);sys.path.insert(0,str(base))
mode=sys.argv[1];sys.argv=sys.argv[:1]
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'extra_args':['--/physics/updateToUsd=true']})
import omni.usd,omni.physx
from pxr import Usd,UsdGeom as G,UsdPhysics as P,PhysxSchema as X,Gf,UsdShade,UsdLux
ph=omni.physx.get_physx_interface();sim=omni.physx.get_physx_simulation_interface();ctx=omni.usd.get_context()
def source(name):return (base/name).read_text(encoding='utf-8-sig')
train=[-24,-18,-12,-6,6,12,18,24];tests=[-21,-15,-10,10,15,21]
try:
 for kind in (['expert'] if mode=='train' else ['mean','act','swap']):
  folder=here/kind;folder.mkdir(exist_ok=True)
  for j,dx in enumerate(train if mode=='train' else tests):
   seed=(61000 if mode=='train' else 62000)+j
   ctx.new_stage()
   options=dict(seed=seed,cpu=True,random=False,batch=str(folder),trace=mode=='train')
   scope=dict(globals(),began=time.perf_counter(),out=folder/str(seed),plan=dict(name=kind,frames=480,stride=6,ensemble=False))
   exec(source('robot.py'),scope)
   cell=source('cell.py').split("if not cfg.get('random'):")[0].replace('hole=np.array([.55,.14])','hole=np.array([.55+dx/1000,.14])')
   exec(cell,scope)
   if kind=='expert':exec(source('expert.py'),scope)
   else:
    import numpy as np
    actions=np.load(here/'commands.npz')[kind][j]
    scope['commands12']=actions
    loop=source('step85/loop.py')
    loop=loop[:loop.index('  if i%plan')]+"""  target=commands12[min(i,len(commands12)-1)].copy()
"""+loop[loop.index('  target=last+'):];exec(loop,scope)
   print('DONE',kind,dx,flush=True)
finally:app.close()

