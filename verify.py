# A clearance probe is added only for the separate self-contact regression.
probe=cfg.get('probe',False)
if probe:
 box('/Robot/right/probe',[-.087,0,0],[.006,.012,.012],hidden=True)
for i in range(6):
 j=P.RevoluteJoint.Get(s,'/Robot/j'+str(i+1))
 assert np.allclose(np.radians([j.GetLowerLimitAttr().Get(),j.GetUpperLimitAttr().Get()]),[lo[i],hi[i]])
assert sum(p.GetName().startswith('h') and p.IsA(G.Mesh) and p.HasAPI(P.CollisionAPI) for p in s.Traverse())==14
start()
checks=[]
try:
 advance(120)
 if probe:
  assert any(set(pair)=={'/Robot/right','/Robot/left'} for pair in contacts),contacts
  checks.append(dict(probe=list(contacts)))
 else:
  for x,width in [([.55,-.14,.22],.025),([.55,-.14,.22],.085)]:
   z=ik(q,x,0)
   initial=measure()[2]
   for u in np.linspace(0,1,241):
    command(q+(z-q)*u,initial+(width-initial)*u);advance(1)
   advance(120);q=z
   y,b,gap=measure()
   pos=float(np.linalg.norm(y-x)*1000);deg=float(np.degrees((b*goal(0).inv()).magnitude()))
   actual=states()
   assert np.all((actual>=lo)&(actual<=hi))
   assert pos<1 and deg<.2 and abs(gap-width)<.0005
   assert not any(all(a.startswith('/Robot/') for a in pair) for pair in contacts)
   checks.append(dict(x=x,xyz=y.tolist(),error_mm=pos,error_deg=deg,width_mm=1000*gap,rad=actual.tolist(),contacts=list(contacts)))
 print('VERIFY',checks)
 Path('probe.json' if probe else 'checks.json').write_text(json.dumps(checks,indent=2))
 passed=True
finally:
 sub=None
 sim.detach_stage()
