from pathlib import Path
import json,hashlib
import numpy as np
from scipy import ndimage as nd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('/home/zhujingping/AICT-code/runs/NeckUNet39');length=70;records=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
fig,axs=plt.subplots(6,6,figsize=(18,18),layout='constrained')
for j,h in enumerate([f'{i:02d}' for i in range(1,19)]):
 cfg=json.loads(Path(f'/home/zhujingping/env/simulation_varNF_18heads/{h}/dose_1e8/config.jsonc').read_text())
 src=Path(cfg['InputDir']);files=sorted(src.glob('img_*.raw'));n=files[0].stat().st_size//(512*512*4);dest=R/'phantoms'/h;dest.mkdir(parents=True,exist_ok=True)
 planes=[np.memmap(p,mode='r',dtype='<f4',shape=(n,512,512))[0].copy() for p in files];density=sum(planes);labels,count=nd.label(nd.binary_opening(density>.5,iterations=3));areas=np.bincount(labels.ravel());areas[0]=0;mask=nd.binary_dilation(nd.binary_fill_holes(labels==areas.argmax()),iterations=3);assert mask.sum()>20000
 assert cfg['ImageDimensionZ']==n and cfg.get('ImageCenterZ',0)==0;dz=cfg['VoxelHeight'];center=-length*dz/2
 for p,plane in zip(files,planes):
  a=np.memmap(p,mode='r',dtype='<f4',shape=(n,512,512));out=np.memmap(dest/p.name,mode='w+',dtype='<f4',shape=(n+length,512,512));out[:length]=np.where(mask,plane,0)
  for k in range(n):out[k+length]=a[k]
  out.flush();assert np.array_equal(a,out[length:]);old=(np.arange(n)-(n-1)/2)*dz;new=(np.arange(n)+length-(n+length-1)/2)*dz+center;assert np.max(abs(old-new))<1e-12
 records.append(dict(head=h,original_slices=n,new_slices=n+length,extension_slices=length,voxel_height=dz,extension_length_mm=length*dz,new_ImageCenterZ=center,original_ImageCenterZ=0,original_voxels_bitwise_unchanged=True,max_original_world_z_difference=float(np.max(abs(old-new))),body_mask_pixels=int(mask.sum()),method='constant first-slice body extrusion; two original material channels preserved; outside added body is air',source_files=[dict(file=str(p),sha256=sha(p)) for p in files]))
 for ax,a,title in zip(axs[j//3,(j%3)*2:(j%3)*2+2],[density,sum(np.where(mask,p,0) for p in planes)],['Original neck endpoint','Extruded neck cross-section']):ax.imshow(a,cmap='gray',vmin=0,vmax=1);ax.set_title(f'{h}: {title}');ax.axis('off')
 np.save(dest/'extension_mask.npy',mask)
fig.savefig(R/'neck_extension_preview.png',dpi=130);(R/'phantom_meta.json').write_text(json.dumps(records,indent=2));print(json.dumps(records,indent=2))

