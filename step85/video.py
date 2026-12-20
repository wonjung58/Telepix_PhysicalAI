from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
work=Path(__file__).resolve().parent
root=work.parent
paths=['/Robot/L'+str(i) for i in range(7)]+['/Robot/left','/Robot/right','/Peg']
src=(work/'render.py').read_text(encoding='utf-8-sig')
exec(src[src.index('# Use the Step'):src.index('proc=subprocess')])
out=work/'videos';out.mkdir(exist_ok=True)
font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
bold=ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf',20)
import sys
def get(name,seed):
 path=work/name/str(seed)
 return json.loads(path.with_suffix('.json').read_text()),dict(np.load(path.with_suffix('.npz')))
def movie(seed,label):
 pair=[get(name,seed) for name in ('baseline','test')]
 assert pair[0][0]['xy']==pair[1][0]['xy'] and pair[0][0]['yaw']==pair[1][0]['yaw']
 path=out/(label+'.mp4')
 enc=ff.write_frames(str(path),(1280,896),fps=30,macro_block_size=1,codec='libx264',quality=8)
 enc.send(None)
 for i in range(0,960,2):
  pic=Image.new('RGB',(1280,896),'#0d1b29')
  d=ImageDraw.Draw(pic)
  d.text((22,9),'PEG-IN-HOLE     /     A0912 + 2F-85',font=bold,fill='white')
  d.text((630,9),'External + wrist RGB',font=font,fill='#aac1da')
  d.text((980,9),f'Seed {seed}      /      {i/60:05.2f} s',font=bold,fill='white')
  for j,(r,data) in enumerate(pair):
   poses=list(map(mat,data['poses'][i]))
   images=render(external,cfg['vfov'][0],poses),render(poses[6]@wrist,cfg['vfov'][1],poses)
   y=44+424*j
   pic.paste(Image.fromarray(np.hstack(images)),(0,y))
   a=data['metrics'][max(0,i-1)]
   d.text((22,y+390),['01   ACT baseline','02   ACT + wrist correction'][j],font=bold,fill='#85d7dc')
   d.text((412,y+390),f'Gap {a[10]*1000:.1f} mm      |      XY error {a[3]:.2f} mm      |      Tilt {a[4]:.1f} deg',font=font,fill='#f4f6fd')
   d.text((1030,y+390),'Final: PASS' if r['success'] else 'Final: FAIL / '+r['failure'],font=bold,fill='#83e3b7' if r['success'] else '#ffa68a')
  if i==634:pic.save(out/(label+'.png'))
  enc.send(pic.tobytes())
 enc.close()
 reader=ff.read_frames(str(path));meta=next(reader)
 assert meta['fps']==30 and sum(1 for _ in reader)==480
 print(label,seed)
def select():
 found={}
 for f in sorted((work/'test').glob('*.json')):
  b=work/'baseline'/f.name
  if not b.exists():continue
  old=json.loads(b.read_text());new=json.loads(f.read_text())
  if old['failure']=='insert' and new['success']:found.setdefault('improved',new['seed'])
  if not new['success']:found.setdefault('failure',new['seed'])
 for name,seed in found.items():
  if not (out/(name+'.mp4')).exists():movie(seed,name)
 (out/'examples.json').write_text(json.dumps(found))
select()
