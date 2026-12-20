from split6 import root,groups,prepare
import os,time,sys,json
os.environ.update(HF_HOME=str(root/'hf_cache'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_DATASETS_DISABLE_PROGRESS_BARS='1')
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
task='Pick up the square peg, insert it into the fixture, release it and retreat.'
names=['joint_'+str(i) for i in range(1,7)]+['pad_gap_m']
cams=['observation.images.external','observation.images.wrist']
def export(split,seeds):
 path=root/'lerobot'/split
 features={k:dict(dtype='float32',shape=(7,),names=names) for k in ('action','observation.state')}
 features.update({k:dict(dtype='image',shape=(384,640,3),names=['height','width','channels']) for k in cams})
 features['seed']=dict(dtype='int64',shape=(1,),names=None)
 features['success']=dict(dtype='int64',shape=(1,),names=None)
 ds=LeRobotDataset.create(repo_id='local/a0912_'+split,root=path,robot_type='a0912_2f85',fps=30,features=features,use_videos=False,image_writer_threads=4,metadata_buffer_size=1,video_backend='pyav')
 try:
  for ep,seed in enumerate(seeds):
   folder=root.parent/'episodes'/str(seed)
   deadline=time.time()+900
   while not (folder/'audit.json').exists():
    if time.time()>deadline:raise TimeoutError(seed)
    time.sleep(2)
   img=np.load(folder/'rgb.npy',mmap_mode='r')
   with np.load(folder/'samples.npz') as buf:f=dict(buf)
   assert img.shape==(385,2,384,640,3) and np.all(f['success']) and np.all(f['seed']==seed)
   assert np.allclose(f['timestamp'],np.arange(385)/30)
   for i,t in enumerate(f['timestamp']):
    ds.add_frame({'task':task,'seed':np.array([seed],dtype='int64'),'success':np.array([1],dtype='int64'),
                  'action':f['action'][i].astype('f'),'observation.state':f['state'][i].astype('f'),
                  cams[0]:img[i,0],cams[1]:img[i,1]})
   ds.save_episode()
   print(split,ep,seed,ds.meta.total_frames,flush=True)
 finally:
  ds.finalize()
  ds.stop_image_writer()
if __name__=='__main__':
 prepare()
 for name in sys.argv[1:] or ['train','validation']:
  export(name,groups[name])
 print('COMPLETE')
