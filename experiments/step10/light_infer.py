from pathlib import Path
import sys
from detector import normalize
here=Path(__file__).resolve().parent
__file__=str(here.parent/'submission/peg-in-hole/step85/infer.py')
sys.path.insert(0,str(Path(__file__).parent))
src=Path(__file__).read_text(encoding='utf-8-sig')
src=src.replace('data=sys.stdin.buffer.read(56)','mode=sys.stdin.buffer.read(1);data=sys.stdin.buffer.read(56)')
src=src.replace(' y=policy(*rgb,q)',""" assert mode in [bytes([i]) for i in range(3)]
 if mode[0]:
  rgb=rgb.copy()
  rgb[1]=np.rint(rgb[1]*.8).astype('u1')
 y=policy(*rgb,q)""")
src=src.replace('pt=observe(rgb[1],q)','pt=observe(normalize(rgb[1]) if mode[0]==2 else rgb[1],q)')
assert 'normalize(rgb' in src and 'np.rint' in src
exec(src)

