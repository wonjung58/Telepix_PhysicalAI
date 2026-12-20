from audit import *
sys.path.insert(0,str(repo))
# Synthetic geometry unit tests, not simulation results.
def pose(deg,x=0):
 return np.r_[hole+[x*.001,0],.045,Rotation.from_euler('z',deg,degrees=True).as_quat()]
yaw,g=geometry(np.stack([pose(0),pose(90),pose(-90),pose(45),pose(0,2),pose(0,2.01)]))
assert np.allclose(yaw,[0,0,0,45,0,0])
assert np.allclose(g,[2,2,2,16-14*2**.5,0,-.01])
a=np.zeros((10,11));a[:4,6]=2;a[1:3,2]=.15;a[2,1]=.1;a[3,5]=35;a[4:,10]=.085;a[5:,9]=.18
assert list(events(a).values())==[1,2,3,4,5,6]
a[[2,3]]=a[[3,2]]
assert events(a)['retreat']==None
ref={}
for plan in protocol['plans']+read(root/'controls.json')['plans']:
 p=root/plan['name']/'50000.json'
 if p.exists():print(plan['name'],audit(root,50000,plan,ref,None)['success'])
print('geometry, chronology, trace checks passed')
