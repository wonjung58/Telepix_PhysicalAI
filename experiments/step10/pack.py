from pathlib import Path
import sys,hashlib,zipfile,json
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'submission/tools'))
import fitz
from PIL import Image
pdf=root/'REPORT_step10.pdf'
doc=fitz.open(pdf)
assert len(doc)==7
thumb=Image.new('RGB',(1080,510),'#ddd')
for i in range(3):
 page=doc[i+4]
 pix=page.get_pixmap(matrix=fitz.Matrix(.6,.6))
 thumb.paste(Image.frombytes('RGB',(pix.width,pix.height),pix.samples),(i*360,0))
thumb.save(root/'appendix.png')
def pack(name,files):
 path=root/name
 with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
  for f in files:z.write(f,f.relative_to(root))
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None
  for f in files:assert z.read(f.relative_to(root).as_posix())==f.read_bytes()
 print(name,len(files),path.stat().st_size)
pack('TelePIX_Report_Videos_step10.zip',[pdf,root/'assembly_review.mp4',root/'exposure.mp4'])
files=sorted([f for f in root.iterdir() if f.suffix in ['.py','.bat','.csv','.json','.npy','.md'] and f.name!='checksums.json'])
for name in ['protocol','controls','lights']:
 spec=json.loads((root/(name+'.json')).read_text())
 for plan in spec['plans']:
  for seed in spec['seeds']:
   for suffix in ['.npz','.json']:files.append(root/plan['name']/(str(seed)+suffix))
assert len(set(files))==len(files)
(root/'checksums.json').write_text(json.dumps({f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2))
pack('Step10_experiments.zip',files+[root/'checksums.json'])
