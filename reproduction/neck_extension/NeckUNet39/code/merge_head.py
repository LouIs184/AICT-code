from pathlib import Path
import json,sys,hashlib,shutil,numpy as np
R=Path('/home/zhujingping/AICT-code/runs/NeckUNet39');h=f'{int(sys.argv[1]):02d}';dest=R/f'dataset/{h}/dose_1e8';dest.mkdir(parents=True,exist_ok=True);records=[]
for field in ['proj_pbi_fs_dec_blur_phase','proj_no_pbi','proj_pbi_fs_dec_blur','proj_pbi']:
 out=dest/(field+'_crop.raw')
 with out.open('wb') as f:
  for k in range(0,500,20):
   d=R/f'data/{h}/neck70/chunk{k:03d}';assert 'views=20' in (d/'DONE').read_text();p=d/(field+'_crop.raw');assert p.stat().st_size==20*256*496*4
   a=np.fromfile(p,dtype='<f4');assert np.isfinite(a).all()
   with p.open('rb') as src:shutil.copyfileobj(src,f)
 assert out.stat().st_size==500*256*496*4;hash=hashlib.sha256(out.read_bytes()).hexdigest();records.append(dict(file=out.name,shape=[500,256,496],dtype='<f4',bytes=out.stat().st_size,sha256=hash))
(dest/'manifest.json').write_text(json.dumps(records,indent=2));print('DATA_READY',h,flush=True)
