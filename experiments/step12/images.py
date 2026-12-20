from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent/'submission/peg-in-hole'
src=(root/'capture.py').read_text(encoding='utf-8-sig')
src=src[:src.index('base=root/')]+src[src.index('W,H=cfg'):src.index('ids=np.arange')]
src=src.replace('root=Path(__file__).resolve().parent','').replace("paths=list(data['paths'])","").replace("items.append((idx,vao,tuple(g.GetDisplayColorAttr().Get()[0])))","items.append((idx,vao,tuple(g.GetDisplayColorAttr().Get()[0]),path.startswith('/Wall')))").replace('for idx,vao,color in items:', 'for idx,vao,color,wall in items:').replace("  for name,val", "  if wall:m=m.copy();m[0,3]+=shift/1000\n  for name,val")
with np.load(here/'expert/61000.npz') as z:paths=list(z['paths']);initial=z['poses'][0]
exec(src)
for shift in [-24,-18,-12,-6,6,12,18,24,-21,-15,-10,10,15,21]:
 im=render(external,cfg['vfov'][0],list(map(mat,initial)))
 Image.fromarray(im).save(here/f'view_{shift}.png')

