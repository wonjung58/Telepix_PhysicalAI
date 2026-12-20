from pathlib import Path
import json
root=Path(__file__).resolve().parent
groups={'development':list(range(1000)),'train':list(range(10000,10100)),'validation':list(range(20000,20020)),'test':list(range(30000,30100))}
def check():
 assert len(set(sum(groups.values(),[])))==sum(map(len,groups.values()))
 for name in ('train','validation','test'):
  assert not set(groups[name]) & set(range(1000))
def prepare():
 check()
 for name,obj in [('splits',groups),('collect',[dict(seed=i,random=True,batch='step6/raw',trace=True,cpu=True) for n in ('train','validation') for i in groups[n]])]:
  p=root/(name+'.json')
  if p.exists():assert json.loads(p.read_text())==obj
  else:p.write_text(json.dumps(obj,indent=2))
if __name__=='__main__':prepare()
