from split6 import *
import sys,time,subprocess
sys.path.insert(0,str(root.parent))
from dataset import check
prepare()
for split in ('train','validation'):
 for seed in groups[split]:
  d=root.parent/'episodes'/str(seed)
  raw=root/'raw'/str(seed)
  if (d/'audit.json').exists():continue
  deadline=time.time()+900
  while not raw.with_suffix('.npz').exists():
   if time.time()>deadline:raise TimeoutError(seed)
   time.sleep(2)
  time.sleep(.3)
  obj=json.loads(raw.with_suffix('.json').read_text())
  assert obj['seed']==seed and obj['success'],obj.get('reason')
  subprocess.run([sys.executable,str(root.parent/'capture.py'),str(raw)],cwd=root.parent,check=True)
  check(d)
print('COMPLETE')
