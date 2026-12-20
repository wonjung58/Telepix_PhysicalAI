paths=['/Robot/L'+str(i) for i in range(7)]+['/Robot/left','/Robot/right','/Peg']
frames=[];history=[];samples=[]
def observe():
 st=states();st+=2*np.pi*np.rint((last[:6]-st)/(2*np.pi))
 state=np.r_[st,measure()[2]]
 transforms=[]
 for name in paths:
  pos,rot=pose(name)
  transforms.append([*pos,*rot.as_quat()])
 return state,np.array(transforms)
def predict(state,poses):
 proc.stdin.write(np.r_[state,poses.ravel()].astype('<f8').tobytes());proc.stdin.flush()
 buf=np.frombuffer(proc.stdout.read(1424),'<f4').astype(float)
 return buf[:350].reshape(50,7),buf[350:]
def inspect():
 pos,r=pose('/Peg')
 axis=r.apply([0,0,1])
 pads=sum(any(set(pair)=={'/Robot/'+side,'/Peg'} for pair in active) for side in ['left','right'])
 return [*pos,1000*np.linalg.norm(pos[:2]-hole),np.degrees(np.arccos(np.clip(axis[2],-1,1))),1000*(.035-pos[2]+.045*axis[2]),pads,*measure()[0],measure()[2]]
start()
try:
 estimates=[];last=np.r_[q,.085];sampling=True
 for i in range(plan.get('frames',420)):
  st,poses=observe()
  if i%plan['stride']==0:
   pred,est=predict(st,poses)
   if np.isfinite(est).all() and st[6]>.070 and st[0]<-.16:
    estimates.append(est)
   history.append(pred)
  j=i%plan['stride']+plan.get('offset',0)
  target=pred[j].copy()
  if plan.get('ensemble'):
   aligned=[chunk[j+k*plan['stride']] for k,chunk in enumerate(reversed(history)) if j+k*plan['stride']<50]
   target=np.mean(aligned,axis=0)
  if plan.get('trim'):
   # Fixed gain compensation on the negative range of the base joint.
   target[0]+=plan['trim']*np.clip((-target[0]-.1)/.15,0,1)
  if estimates:
   grasp=np.median(estimates[-5:],axis=0)
   zcmd=fk(target[:6])[0][2]
   w=np.clip((.179-zcmd)/.06,0,1)*np.clip((-target[0]-.10)/.1,0,1)
   target[0]+=w*(grasp[0]-target[0])
   target[5]+=w*(grasp[5]-target[5])
   if plan.get('radial'):
    w2=w*np.clip((.096-zcmd)/.027,0,1)
    target[1:5]+=w2*(grasp[1:5]-target[1:5])
  if plan.get('place_trim') and target[0]>.08:
   target[0]+=plan['place_trim']*np.clip((target[0]-.08)/.08,0,1)*np.clip((.17-fk(target[:6])[0][2])/.045,0,1)
  target=last+np.clip(target-last,-np.r_[speed,.20]/30,np.r_[speed,.20]/30)
  for substep in [0,1]:
   if substep:st,poses=observe()
   cmd=last+(target-last)*(substep+1)/2
   frames.append((st,poses,cmd))
   command(cmd[:6],cmd[6]);advance(4)
   samples.append(inspect())
  last=target
  if i%60==59:print(seed,i,np.round(samples[-1],4),flush=True)
 a=np.asarray(samples)
 tail=a[-61:]
 metrics=dict(xy_mm=float(tail[:,3].max()),tilt_deg=float(tail[:,4].max()),depth_mm=float(tail[:,5].min()),drift_mm=float(1000*np.linalg.norm(tail[:,:3]-tail[0,:3],axis=1).max()))
 both=a[:,6]==2
 lift=both & (a[:,2]>=.14)
 transfer=lift & (a[:,1]>.08)
 inserted=both & (a[:,3]<2) & (a[:,5]>=33)
 release=(tail[:,6]==0).all() and (tail[:,10]>=.08).all()
 retreat=(tail[:,9]>=.16).all()
 selfhit=any(all(name.startswith('/Robot/') for name in pair) for pair in contacts)
 checks=dict(self_collision=not selfhit,grasp=both.any(),lift=lift.any(),transfer=transfer.any(),insert=inserted.any(),release=release,retreat=retreat,center=metrics['xy_mm']<=1.5,axis=metrics['tilt_deg']<=1,depth=metrics['depth_mm']>=33,stability=metrics['drift_mm']<=.3)
 failure=next((k for k,v in checks.items() if not v),'')
 row=dict(seed=seed,plan=plan,xy=pick.tolist(),yaw=float(yaw),metrics=metrics,checks={k:bool(v) for k,v in checks.items()},failure=failure,success=not failure,seconds=time.perf_counter()-began,sim_s=tick*dt,max_z=float(a[:,2].max()))
 st,poses,commands=map(np.asarray,zip(*frames))
 np.savez_compressed(out.with_suffix('.npz'),paths=paths,state=st,poses=poses,action=commands,tick=np.arange(len(st))*4,metrics=a,predictions=history,estimates=estimates)
 out.with_suffix('.json').write_text(json.dumps(row,indent=2))
 print(row,flush=True)
finally:sub=None;sim.detach_stage()

