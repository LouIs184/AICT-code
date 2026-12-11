from pathlib import Path
import json,numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('/home/zhujingping/AICT-code/runs/NeckUNet39');R.mkdir(exist_ok=True)
fig,axs=plt.subplots(6,6,figsize=(15,15),layout='constrained');records=[]
for j in range(18):
 h=f'{j+1:02d}';cfg=json.loads(Path(f'/home/zhujingping/env/simulation_varNF_18heads/{h}/dose_1e8/config.jsonc').read_text());files=sorted(Path(cfg['InputDir']).glob('img_*.raw'));n=cfg['ImageDimensionZ'];assert len(files)==2
 density=[]
 for k in [0,n-1]:
  planes=[]
  for p in files:
   assert p.stat().st_size==n*512*512*4
   planes.append(np.memmap(p,dtype='<f4',mode='r',shape=(n,512,512))[k].copy())
  density.append(sum(planes))
 for side in range(2):
  ax=axs[(j//3)*1,(j%3)*2+side] if False else axs[j//3,(j%3)*2+side];ax.imshow(density[side],cmap='gray',vmin=0,vmax=1);ax.set_title(h+(' neck/start' if side==0 else ' end'),fontsize=11);ax.axis('off')
 records.append(dict(head=h,n=n,views=cfg['Views'],input_dir=cfg['InputDir'],voxel_height=cfg['VoxelHeight'],a=cfg['DetectorElementWidth'],z_center=cfg.get('ImageCenterZ',0)))
fig.savefig(R/'endpoints.png',dpi=130);(R/'source_inventory.json').write_text(json.dumps(records,indent=2));print(json.dumps(records))
