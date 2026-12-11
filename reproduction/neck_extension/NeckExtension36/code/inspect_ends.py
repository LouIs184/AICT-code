from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('/home/zhujingping/AICT-code/runs/NeckExtension36');R.mkdir(exist_ok=True);rows=[]
fig,axs=plt.subplots(2,4,figsize=(12,6),layout='constrained')
for j,h in enumerate(['19','20']):
 files=sorted(Path(f'/home/zhujingping/env/data/ximenzi/{h}').glob('img_*.raw'));n=files[0].stat().st_size//(512*512*4);a=sum(np.memmap(p,mode='r',dtype='<f4',shape=(n,512,512)) for p in files)
 for ax,z in zip(axs[j],[0,10,n//2,n-1]):ax.imshow(a[z],cmap='gray',vmin=0,vmax=1);ax.set_title(f'Head {h}, source index {z}');ax.axis('off')
 rows.append(dict(head=h,slices=n,end0_nonzero_pixels=int((a[0]>1e-6).sum()),end_last_nonzero_pixels=int((a[-1]>1e-6).sum())))
fig.savefig(R/'end_slices.png',dpi=120);(R/'end_slices.json').write_text(json.dumps(rows,indent=2));print(rows)
