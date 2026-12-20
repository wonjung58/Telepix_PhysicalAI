"""Synchronized re-rendering of a matched pair from the exposure experiment."""
from pathlib import Path
from PIL import ImageDraw,ImageFont
from functools import lru_cache
from detector import normalize
import numpy as np,json
here=Path(__file__).resolve().parent
root=here.parent/'submission/peg-in-hole'
paths=['/Robot/L'+str(i) for i in range(7)]+['/Robot/left','/Robot/right','/Peg']
src=(root/'step85/render.py').read_text(encoding='utf-8-sig')
exec(src[src.index('# Use the Step'):src.index('proc=subprocess')])
def read(k,s):return json.loads((here/k/f'{s}.json').read_text())
seed=next(s for s in range(51000,51010) if (here/'adaptive'/f'{s}.json').exists() and not read('dim',s)['success'] and read('adaptive',s)['success'])
print('First recovered seed',seed,flush=True)
pair=[]
for k in ('dim','adaptive'):
 with np.load(here/k/f'{seed}.npz') as z:
  pair.append((z['poses'],z['metrics'],len(z['estimates']),read(k,seed)))
assert np.allclose(pair[0][0][0],pair[1][0][0],atol=1e-7,rtol=0)
@lru_cache(None)
def font(size):return ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',size)
enc=ff.write_frames(str(here/'exposure.mp4'),(1440,900),fps=30,codec='libx264',quality=8,macro_block_size=1)
enc.send(None)
for i in range(0,960,2):
 canvas=Image.new('RGB',(1440,900),'#0C1F31')
 draw=ImageDraw.Draw(canvas)
 def t(x,y,s,size=20,col='#FFFFFF'):
  assert draw.textlength(s,font=font(size))+x<=1440,s
  draw.text((x,y),s,fill=col,font=font(size),anchor='lt')
 t(38,23,'손목 RGB × 0.8     /     같은 ACT와 초기 배치, 검출 방식만 변경',27)
 t(1100,26,f'SEED  {seed}     •     {i/60:05.2f} s',21,'#93CFD6')
 for j,(poses,a,count,row) in enumerate(pair):
  y=85+j*387
  m=list(map(mat,poses[i]))
  cam=render(external,cfg['vfov'][0],m)
  dim=np.rint(render(m[6]@wrist,cfg['vfov'][1],m)*.8).astype('u1')
  x=normalize(dim) if j else dim
  mask=(x[:,:,0]>215)&(x[:,:,1]<160)&(x[:,:,2]<75)
  overlay=dim.copy();overlay[mask]=[40,250,221]
  canvas.paste(Image.fromarray(np.hstack([cam,overlay])).resize((1080,324)),(38,y))
  color='#6FE0D0' if j else '#FF9988'
  t(1142,y+16,['고정 문턱값','상대 밝기'][j],25,color)
  t(1142,y+76,'최종 성공' if row['success'] else '최종 실패',27,color)
  t(1142,y+130,f'전체 유효 추정   {count}회',19)
  t(1142,y+177,f"최종 오차   {row['metrics']['xy_mm']:.2f} mm",19)
  t(1142,y+233,'현재 삽입 깊이',17,'#B6CDDC')
  t(1142,y+267,f'{max(0,a[max(i-1,0),5]):.1f} mm',27)
  t(38,y+339,'외부 카메라',17,'#B6CDDC')
  t(578,y+339,'손목 카메라     /     청록색은 윗면 후보 픽셀',17,'#B6CDDC')
 draw.rectangle((38,862,1400,867),fill='#26435A')
 draw.rectangle((38,862,38+(i+2)*1362/960,867),fill='#61DFCD')
 enc.send(canvas.tobytes())
 if i==156:canvas.resize((720,450)).save(here/'exposure_preview.png')
enc.close()
rd=ff.read_frames(str(here/'exposure.mp4'))
assert next(rd)['fps']==30 and sum(1 for _ in rd)==480
