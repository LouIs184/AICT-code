from pathlib import Path
import json,yaml,shutil,hashlib
R=Path('/home/zhujingping/AICT-code/runs/NeckUNet39');B=Path('/home/zhujingping/AICT-code');cfg=yaml.safe_load((R/'original_B_config.yaml').read_text())
for split,heads in [('train',range(1,17)),('valid',range(17,19))]:
 lines=[]
 for i in heads:
  h=f'{i:02d}';d=R/f'dataset/{h}/dose_1e8';files=json.loads((d/'manifest.json').read_text());assert len(files)==4
  for r in files:
   p=d/r['file'];assert p.stat().st_size==r['bytes'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
  lines += [f"{d}/proj_pbi_fs_dec_blur_phase_crop.raw {d}/proj_no_pbi_crop.raw {v}\n" for v in range(500)]
 p=R/f'{split}_views.txt';p.write_text(''.join(lines));cfg['data'][split+'_txt']=str(p)
 assert len(lines)==(8000 if split=='train' else 1000)
cfg['experiment']['name']='UNet_varNF_Residual_Neck39';cfg['data'].update(view_shape=[256,496],crop_rows=0,crop_cols=0,num_workers=4);cfg['training'].update(save_dir=str(R/'train'),log_dir=str(R/'tensorboard'),resume=False);cfg['training']['save_interval']=5;cfg['training']['viz_interval']=1;cfg['training']['epochs']=40;cfg['scheduler']['t_max']=40
(R/'train.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False));print('TRAIN_CONFIG_READY')
