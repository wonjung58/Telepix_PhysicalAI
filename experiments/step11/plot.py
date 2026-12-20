from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
a=np.genfromtxt(p/'sweep.csv',delimiter=',',names=True)
b=np.genfromtxt(p/'isaac.csv',delimiter=',',names=True)
fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
ax[0].plot(a['gap_mm'],a['pad_z_mm']-a['pad_z_mm'][0],label='Menagerie linkage')
ax[0].axhline(0,color='gray',label='Isaac parallel sliders')
ax[0].scatter([28],[12.5437],color='#c54831');ax[0].invert_xaxis()
ax[0].set(xlabel='Pad opening (mm)',ylabel='Axial travel from open (mm)',title='Free closure');ax[0].legend()
ax[1].hist(b['peak_relative_motion_mm']*1000,bins=16,color='#16827a')
ax[1].set(xlabel='Peak peg motion in wrist frame (micrometres)',ylabel='Episodes',title='Isaac simulated transport, 100 episodes')
fig.savefig(p/'gripper.png',dpi=160)

