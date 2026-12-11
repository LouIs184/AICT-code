from pathlib import Path
import sys,shutil
R=Path('/home/zhujingping/AICT-code/runs/NeckExtension36');h=sys.argv[1]
for mode in ['neck70']:
 out=R/f'merged/{h}/{mode}';out.mkdir(parents=True,exist_ok=True)
 for field in ['proj_pbi_fs_dec_blur_phase','proj_no_pbi','proj_pbi_fs_dec_blur','proj_pbi']:
  with (out/(field+'_crop.raw')).open('wb') as f:
   for k in range(0,720,20):
    d=R/f'data/{h}/{mode}/chunk{k:03d}';assert 'views=20' in (d/'DONE').read_text();p=d/(field+'_crop.raw');assert p.stat().st_size==20*256*496*4
    with p.open('rb') as src:shutil.copyfileobj(src,f)
 print('MERGED',h,mode,flush=True)
