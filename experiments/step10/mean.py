from pathlib import Path
import json,numpy as np
here=Path(__file__).resolve().parent
ids=json.loads((here.parent/'submission/peg-in-hole/step6/splits.json').read_text())['train']
assert ids==list(range(10000,10100))
a=[]
for seed in ids:
 with np.load(here.parent/f'episodes/{seed}/samples.npz') as z:
  assert np.all(z['seed']==seed)
  a.append(z['action'].astype(float))
assert np.shape(a)==(100,385,7) and np.isfinite(a).all()
np.save(here/'mean.npy',np.mean(a,axis=0).astype('<f4'))

