paths=['/Robot/L'+str(i) for i in range(7)]+['/Robot/left','/Robot/right','/Peg']
frames=[]
def snapshot():
 ph.update_transformations(False,True,True,False)
 target=np.radians([d.Get() for d in drives])
 actual=states();actual+=2*np.pi*np.rint((target-actual)/(2*np.pi))
 transforms=[]
 for name in paths:
  pos,rot=pose(name)
  transforms.append([*pos,*rot.as_quat()])
 frames.append(dict(tick=tick,state=[*actual,measure()[2]],action=[*target,.085+2*pads[0].Get()],poses=transforms))
def save_trace(out,obj):
 np.savez_compressed(out/f"{obj['seed']}.npz",paths=paths,**{k:[f[k] for f in frames] for k in frames[0]})

