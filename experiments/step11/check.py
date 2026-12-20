from pathlib import Path
import csv,json,sys
import numpy as np
from scipy.spatial.transform import Rotation
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(here/'deps'))
import mujoco as mj
def save(name,rows):
 with (here/name).open('w',newline='') as file:
  writer=csv.DictWriter(file,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def face(model,d,side):
 centers=[]
 for i in [1,2]:
  geom=model.geom(side+'_pad'+str(i)).id
  rot=d.geom_xmat[geom].reshape(3,3)
  centers.append(d.geom_xpos[geom]-rot[:,1]*model.geom_size[geom,1])
 return np.mean(centers,axis=0)
model=mj.MjModel.from_xml_path(str(root/'grip.xml'))
def settle(model,d,n=1000):
 mj.mj_step(model,d,nstep=n);mj.mj_forward(model,d)
def gap(d):
 a,b=[face(model,d,s) for s in ['right','left']]
 return abs(a[0]-b[0])*1000,(a[2]+b[2])*500
sweep=[]
for control in range(0,256,5):
 d=mj.MjData(model);d.ctrl[0]=control;settle(model,d)
 width,z=gap(d)
 sweep.append(dict(control=control,gap_mm=width,pad_z_mm=z))
save('sweep.csv',sweep)
target=min(sweep,key=lambda r:abs(r['gap_mm']-28))
# Hold a freely moving 70 g peg without gravity during closure. Then apply gravity for 2 s.
lo,hi=0.,255.
for _ in range(20):
 control=(lo+hi)/2;d=mj.MjData(model);d.ctrl[0]=control;settle(model,d)
 width,z=gap(d)
 if width>28:lo=control
 else:hi=control
target=dict(control=control,gap_mm=width,pad_z_mm=z)
assert abs(width-28)<.001
import xml.etree.ElementTree as ET
xml=ET.parse(root/'grip.xml');xml.find('compiler').set('meshdir',str(root/'assets'))
p=ET.SubElement(xml.find('worldbody'),'body',name='probe',pos=f"0 0 {target['pad_z_mm']/1000}")
ET.SubElement(p,'freejoint');ET.SubElement(p,'geom',name='probe_box',type='box',size='.014 .014 .045',mass='.07')
loads=[]
for offset in [0,.001,-.001]:
 p.set('pos',f'{offset} 0 {target["pad_z_mm"]/1000}')
 m=mj.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'));d=mj.MjData(m)
 m.opt.gravity[:]=0;d.ctrl[0]=255;settle(m,d)
 probe=m.body('probe').id;start=d.xpos[probe].copy();m.opt.gravity[:]=[0,0,-9.81]
 worst=0;both=0
 for _ in range(1000):
  settle(m,d,1)
  worst=max(worst,np.linalg.norm(d.xpos[probe]-start)*1000)
  pairs=[{m.geom(int(c.geom1)).name,m.geom(int(c.geom2)).name} for c in d.contact]
  both+=all(any('probe_box' in pair and any(side+'_pad'+str(i) in pair for i in (1,2)) for pair in pairs) for side in ['right','left'])
 print('contacts',pairs);loads.append(dict(offset_mm=offset*1000,hold_s=1000*m.opt.timestep,peak_motion_mm=worst,bilateral_steps=both,total_steps=1000))
save('load.csv',loads)
rows=[]
for f in sorted((root/'step85/test').glob('*.npz')):
 with np.load(f) as trace:
  a=trace['metrics'][:-1];poses=trace['poses'][1:]
  mask=(a[:,6]==2)&(a[:,2]>=.14)
  ix=np.flatnonzero(mask)
  # First uninterrupted high lift segment. Center in wrist coordinates from matched post-step transforms.
  breaks=np.flatnonzero(np.diff(ix)>1)
  if len(breaks):ix=ix[:breaks[0]+1]
  assert len(ix)>1
  palm=poses[ix,6];peg=poses[ix,-1]
  rel=Rotation.from_quat(palm[:,3:]).inv().apply(peg[:,:3]-palm[:,:3])
  rows.append(dict(seed=int(f.stem),samples=len(ix),median_gap_mm=1000*np.median(a[ix,10]),peak_relative_motion_mm=1000*np.max(np.linalg.norm(rel-rel[0],axis=1))))
assert len(rows)==100
save('isaac.csv',rows)
print('open',sweep[0],'target',target,'closed',sweep[-1],'load',loads)
for k in ['median_gap_mm','peak_relative_motion_mm','samples']:print(k,np.percentile([r[k] for r in rows],[0,50,95,100]))


