from pathlib import Path
import sys,subprocess,os
root=Path(__file__).resolve().parents[1]
paths=['/Robot/L'+str(i) for i in range(7)]+['/Robot/left','/Robot/right','/Peg']
# Use the Step 5 renderer, omitting capture-specific I/O.
src=(root/'capture.py').read_text(encoding='utf-8-sig')
src=src[:src.index('base=root/')]+src[src.index('W,H=cfg'):src.index('ids=np.arange')]
exec(src.replace('root=Path(__file__).resolve().parent\n','').replace("paths=list(data['paths'])",""))
proc=subprocess.Popen([os.environ['POLICY_PY'],'-u',str(root/'step85/infer.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
try:
 while True:
  buf=sys.stdin.buffer.read(77*8)
  if not buf:break
  poses=list(map(mat,np.frombuffer(buf,'<f8',offset=56).reshape(10,7)))
  proc.stdin.write(buf[:56])
  for image in [render(external,cfg['vfov'][0],poses),render(poses[6]@wrist,cfg['vfov'][1],poses)]:
   proc.stdin.write(image.tobytes())
  proc.stdin.flush()
  result=proc.stdout.read(1424)
  assert len(result)==1424
  sys.stdout.buffer.write(result);sys.stdout.buffer.flush()
finally:
 proc.stdin.close();proc.wait()

