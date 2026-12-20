import json
cfg_cam=json.loads((root/'cameras.json').read_text(encoding='utf-8-sig'))
def place_cam(name,values,fov):
 eye,target,up=map(np.array,values)
 z=eye-target;z=z/np.linalg.norm(z)
 x=np.cross(up,z);x/=np.linalg.norm(x)
 rot=R.from_matrix(np.stack([x,np.cross(z,x),z],axis=1))
 c=G.Camera.Define(s,name)
 c.AddTranslateOp().Set(Gf.Vec3d(*map(float,eye)))
 c.AddOrientOp().Set(Q(rot))
 w,h=cfg_cam['size']
 c.CreateHorizontalApertureAttr(24.0)
 c.CreateVerticalApertureAttr(24*h/w)
 c.CreateFocalLengthAttr(12*h/w/np.tan(np.deg2rad(fov/2)))
 c.CreateClippingRangeAttr(Gf.Vec2f(.005,5))
place_cam('/External',cfg_cam['external'],cfg_cam['vfov'][0])
place_cam('/Robot/L6/Wrist',cfg_cam['wrist'],cfg_cam['vfov'][1])
if not options.get('random'):s.GetRootLayer().Export(str(root/'workcell.usda'))
if live:
 from omni.kit.viewport.utility import get_active_viewport
 for _ in range(20):app.update()
 vp=get_active_viewport()
 vp.camera_path='/Robot/L6/Wrist' if wrist_view else '/External'
 for _ in range(30):app.update()
 original_advance=advance
 def advance(n):
  global clock0
  if tick==0:clock0=time.perf_counter()
  for _ in range(n//4):
   original_advance(4)
   ph.update_transformations(False,True,True,False)
   if tick%8==0:
    app.update()
    time.sleep(max(0,clock0+tick*dt-time.perf_counter()))

