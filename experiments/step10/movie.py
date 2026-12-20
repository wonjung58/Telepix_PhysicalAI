"""Combine two measured outcomes with a dimensioned orthographic schematic."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation
import imageio_ffmpeg as ff
import numpy as np,csv
from functools import lru_cache
here=Path(__file__).resolve().parent
archive=here.parent/'submission/peg-in-hole/step85/videos'
@lru_cache(None)
def font(sz,b):
 return ImageFont.truetype('C:/Windows/Fonts/malgun'+('bd' if b else '')+'.ttf',sz)
rows=list(csv.DictReader((here/'historical.csv').open()))
out=here/'assembly_review.mp4'
enc=ff.write_frames(str(out),(1600,900),fps=30,codec='libx264',quality=8,macro_block_size=1)
enc.send(None)
navy='#0C1F31';white='#F5F8FC';muted='#B0C4D4';teal='#63E0CB';red='#FF9B83'
for name,seed in [('improved',40001),('failure',40086)]:
 row=next(r for r in rows if r['variant']=='test' and int(r['seed'])==seed)
 with np.load(here.parent/f'step85/test/{seed}.npz') as z:
  poses=z['poses'][:,-1];measure=z['metrics']
 assert float(row['xy_mm'])==measure[-61:,3].max()
 reader=ff.read_frames(str(archive/(name+'.mp4')))
 meta=next(reader);assert meta['size']==(1280,896)
 ok=int(row['success']);accent=teal if ok else red
 for n,buf in enumerate(reader):
  # Original frame i is a pre-command image. Corresponding metrics are from the previous command.
  i=2*n
  frame=Image.frombytes('RGB',meta['size'],buf)
  canvas=Image.new('RGB',(1600,900),navy);d=ImageDraw.Draw(canvas)
  def t(x,y,s,size=22,c=white,b=False):
   f=font(size,b)
   assert d.textlength(s,font=f)+x<1598,s
   d.text((x,y),s,font=f,fill=c,anchor='lt')
  t(44,32,'A0912     /     PEG-IN-HOLE                                         ACT  +  손목 파지 보정  +  삽입 보정',24,teal,True)
  t(1205,33,f'SEED   {seed}      •     {i/60:05.2f} s',22,muted)
  d.line((40,81,1560,81),fill='#365267',width=2)
  t(44,109,'01    정렬 성공' if ok else '02    끝까지 삽입했지만 중심 오차 초과',38,white,True)
  t(44,188,'외부 카메라',21,muted);t(556,188,'손목 카메라',21,muted)
  canvas.paste(frame.crop((0,468,1280,852)).resize((1024,308)),(44,228))
  t(1124,188,'최종 조립부 평면도   /   실측 자세 재구성',19,muted)
  # Fixed final pose (not a camera). Top view of the center cross-section.
  p=poses[-1];rot=Rotation.from_quat(p[3:])
  c=np.array([1334,426]);scale=10
  off=(p[:2]-[.55,.14])*1000
  corners=rot.apply([[-14,-14,0],[14,-14,0],[14,14,0],[-14,14,0]])[:,:2]+off
  d.rectangle((1154,246,1514,606),fill='#4E7190')
  d.rectangle((1174,266,1494,586),fill='#051323')
  d.polygon([tuple(v) for v in c+corners*[scale,-scale]],fill='#CE7932',outline='#FFD395',width=2)
  d.ellipse((1319,411,1349,441),outline=white,width=2)
  pp=c+off*[scale,-scale]
  d.ellipse((*tuple(pp-5),*tuple(pp+5)),fill=accent)
  t(1120,638,'흰 원    허용 중심 오차 반경 1.5 mm',20,white)
  t(1120,680,'색 점    최종 Peg 중심',20,accent,True)
  t(1120,728,f"최소 벽 여유    {float(row['min_margin_mm']):.3f} mm",22,white,True)
  t(1120,768,'핀 28 mm   /   구멍 32 mm',19,muted)
  a=measure[max(0,i-1)]
  for x,title,value in [(44,'현재 중심 오차',f'{a[3]:.2f} mm'),(388,'현재 삽입 깊이',f'{max(0,a[5]):.2f} mm'),(732,'현재 패드 간격',f'{1000*a[10]:.2f} mm')]:
   t(x,569,title,20,muted);t(x,604,value,30,white,True)
  d.rounded_rectangle((44,668,1068,801),radius=14,fill='#193449')
  t(70,689,'최종 성공' if ok else '최종 실패',28,accent,True)
  t(236,690,f"중심 오차 {float(row['xy_mm']):.4f} mm    /    허용 기준 1.5 mm 이하",25,white,True)
  t(70,747,'마지막 1초 동안 작업 및 품질 기준을 모두 충족했습니다.' if ok else '삽입 깊이 35 mm를 달성했지만 해제 후 정렬 기준을 충족하지 못했습니다.',21,muted)
  d.rectangle((44,842,1556,848),fill='#304A61');d.rectangle((44,842,44+1512*(n+1)/480,848),fill=accent)
  if n==420:canvas.save(here/(name+'_review.png'))
  enc.send(canvas.tobytes())
 assert n==479
enc.close()
reader=ff.read_frames(str(out));meta=next(reader)
assert meta['fps']==30 and sum(1 for _ in reader)==960
print(meta['size'],meta['fps'],out.stat().st_size)
