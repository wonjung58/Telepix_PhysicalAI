def run():
 global q,sampling
 x=np.array([.55,0,.24]);ang=0.;gap=.085
 rows=[]; phases='home approach grasp lift transfer align insert release retreat stability'.split()
 def move(dest,a,width,seconds):
  nonlocal x,ang,gap
  global q
  count=int(seconds*60)
  for u in np.linspace(0,1,count+1)[1:]:
   w=u*u*(3-2*u)
   z=ik(q,x+(dest-x)*w,ang+(a-ang)*w)
   if np.any(abs(z-q)*60>speed):raise ValueError('velocity')
   command(z,gap+(width-gap)*w);advance(4);q=z
  x,ang,gap=dest,a,width
  advance(48)
 def record(name,reason=''):
  y,b=measure()[:2];p,r=pose('/Peg')
  actual=states();actual+=2*np.pi*np.rint((q-actual)/(2*np.pi))
  err=np.linalg.norm(x-y)*1000
  rot=np.degrees((b*goal(ang).inv()).magnitude())
  if not reason and (err>2 or rot>1):reason='tracking'
  if np.any(actual<lo) or np.any(actual>hi):reason='joint_limit'
  if any(i.startswith('/Robot/') and j.startswith('/Robot/') for i,j in contacts):reason='self_collision'
  if name in ('grasp','lift','transfer','align','insert') and not all(any('/Robot/'+side in pair and '/Peg' in pair for pair in active) for side in ['left','right']):reason=reason or 'missing_pad_contact'
  if name=='align' and np.linalg.norm(p[:2]-hole)>.0015:reason=reason or 'misaligned'
  if name=='insert' and p[2]>.047:reason=reason or 'blocked'
  if name in ('release','retreat') and measure()[2]<.08:reason=reason or 'release'
  rows.append(dict(step=name,time=tick*dt,target=x.tolist(),yaw=ang,target_rad=q.tolist(),actual_rad=actual.tolist(),tcp=y.tolist(),mm=err,deg=rot,gap=measure()[2],peg=p.tolist(),quat_xyzw=r.as_quat().tolist(),contacts=list(contacts),active=list(active),failure=reason))
  print(name,np.round(p,5),round(measure()[2],5),round(err,3),reason,flush=True)
  contacts.clear()
  if reason:raise RuntimeError(reason)
 try:
  advance(120);record('home')
  move(np.r_[pick,.17],yaw,.085,1.3);record('approach')
  move(np.r_[pick,.064],yaw,.085,1.)
  move(x,yaw,.024,.65);record('grasp','gap' if not .027<measure()[2]<.029 else '')
  move(np.r_[pick,.18],yaw,.024,1.2);record('lift','drop' if pose('/Peg')[0][2]<.14 else '')
  move(np.r_[hole,.18],0,.024,2.);record('transfer','drop' if pose('/Peg')[0][2]<.14 else '')
  move(np.r_[hole,.108],0,.024,.8);record('align')
  move(np.r_[hole,.065],0,.024,.85);record('insert')
  move(x,0,.085,.6);record('release')
  move(np.r_[hole,.2],0,.085,1.1);record('retreat')
  sampling=True; samples=[]
  for _ in range(61):
   advance(4);p,r=pose('/Peg');axis=r.apply([0,0,1])
   samples.append([1000*np.linalg.norm(p[:2]-hole),np.degrees(np.arccos(np.clip(axis[2],-1,1))),1000*(.035-p[2]+.045*axis[2]),*p])
  a=np.array(samples)
  metrics=dict(xy_mm=max(a[:,0]),tilt_deg=max(a[:,1]),depth_mm=min(a[:,2]),drift_mm=1000*max(np.linalg.norm(a[:,3:]-a[0,3:],axis=1)))
  print(metrics)
  rows[-1]['metrics']=metrics
  for key,limit in dict(xy_mm=1.5,tilt_deg=1.,depth_mm=33,drift_mm=.3).items():
   if (metrics[key]<limit if key=='depth_mm' else metrics[key]>limit):rows[-1]['failure']=key;raise RuntimeError(key)
  print('PASS');return True
 except Exception as exc:
  print('FAIL',repr(exc));rows.append(dict(failure=str(exc)));return False
 finally:
  if cfg.get('batch'):
   out=root/cfg['batch'];out.mkdir(exist_ok=True)
   reason=rows[-1].get('failure','')
   stage=next((v['step'] for v in rows if v.get('failure') and 'step' in v),phases[min(9,len(rows)-1)]) if reason else ''
   obj=dict(seed=cfg['seed'],xy=pick.tolist(),yaw=float(yaw),sim_s=tick*dt,wall_s=time.perf_counter()-began,success=not reason,failed_at=stage,reason=reason,steps=rows)
   (out/f"{cfg['seed']}.json").write_text(json.dumps(obj,indent=2))
   if cfg.get('trace'):save_trace(out,obj)
  else:Path('trial_'+str(cfg.get('seed','fixed'))+'.json').write_text(json.dumps(rows,indent=2))
if cfg.get("trace"):exec(Path("trace_io.py").read_text(encoding="utf-8-sig"),globals())
start()
try:passed=run()
finally:sub=None;sim.detach_stage()
