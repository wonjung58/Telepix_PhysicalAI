import concurrent.futures,hashlib,json,os,subprocess,sys,time,urllib.request
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
def fetch(item):
 name,(url,expected)=item
 p=Path(name)
 if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==expected:return
 for i in range(3):
  try:
   data=urllib.request.urlopen(url,timeout=60).read()
   if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Asset mismatch: '+name)
   p.parent.mkdir(parents=True,exist_ok=True)
   p.write_bytes(data)
   break
  except Exception:
   if i==2:raise
   time.sleep(2)
with concurrent.futures.ThreadPoolExecutor(5) as pool:
 list(pool.map(fetch,json.loads(Path('assets.json').read_text()).items()))
for module in ['build.py','hulls.py']:subprocess.run([sys.executable,module],check=True)
print('Assets verified and USD built')
