cfg=options
rng=np.random.default_rng(cfg.get('seed',0))
pick=np.array(cfg.get('xy',[.55,-.14]),float)
yaw=np.deg2rad(cfg.get('yaw_deg',0))
if cfg.get('random'):
 pick+=rng.uniform(-.035,.035,2);yaw+=rng.uniform(-.2,.2)
hole=np.array([.55,.14])
box('/Table',[.45,0,-.035],[1.25,.85,.07])
for axis in range(2):
 for sign in [-1,1]:
  c=np.r_[hole,.0175];c[axis]+=sign*.038
  size=[.12 if axis==0 else .032]*2
  size[axis]=.044
  box('/Wall%d%d'%(axis,sign+1),c,[*size,.035],(.16,.38,.65))
body('/Peg',np.r_[pick,.0453],R.from_euler('z',yaw),.07)
box('/Peg/solid',[0,0,0],[.028,.028,.09],(.94,.35,.06))
if not cfg.get('random'):s.GetRootLayer().Export(str(root/'workcell.usda'))

