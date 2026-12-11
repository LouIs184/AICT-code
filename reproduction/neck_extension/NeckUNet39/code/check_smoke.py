from pathlib import Path
import json,numpy as np,yaml
R=Path('/home/zhujingping/AICT-code/runs/NeckUNet39');records=[]
for h in ['01','17']:
 d=R/f'smoke/{h}/neck70/chunk000';cfg=json.loads((d/'config.jsonc').read_text());assert cfg['Views']==2
 for f in ['proj_pbi_fs_dec_blur_phase','proj_no_pbi','proj_pbi_fs_dec_blur','proj_pbi']:
  p=d/(f+'_crop.raw');assert p.stat().st_size==2*256*496*4;assert np.isfinite(np.fromfile(p,dtype='<f4')).all()
 new=np.fromfile(d/'proj_no_pbi_crop.raw',dtype='<f4').reshape(2,256,496);old=np.fromfile(f'/home/zhujingping/env/simulation_varNF_18heads/{h}/dose_1e8/proj_no_pbi.raw',dtype='<f4',count=2*500*500).reshape(2,500,500)[:,122:378,2:498];rms=float(np.sqrt(np.mean((new.astype(float)-old)**2)));assert rms<1e-4,(h,rms)
 full=np.fromfile(d/'fpj/phase_simu/proj_no_pbi.raw',dtype='<f4').reshape(2,600,500);assert np.max(abs(full[:,:8]))<1e-4 and np.max(abs(full[:,-8:]))<1e-4;records.append(dict(head=h,gt_rms_difference=rms))
cfg=yaml.safe_load((R/'original_B_config.yaml').read_text());d=R/'smoke/01/neck70/chunk000'
for split in ['train','valid']:
 p=R/f'smoke_{split}.txt';p.write_text(''.join(f'{d}/proj_pbi_fs_dec_blur_phase_crop.raw {d}/proj_no_pbi_crop.raw {i}\n' for i in [0,1]));cfg['data'][split+'_txt']=str(p)
cfg['data'].update(view_shape=[256,496],crop_rows=0,crop_cols=0,num_workers=0,batch_size=2,valid_batch_size=2);cfg['training'].update(epochs=1,resume=False,save_dir=str(R/'smoke_train'),log_dir=str(R/'smoke_tensorboard'),save_interval=1);cfg['scheduler']['t_max']=1
(R/'smoke_train.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False));(R/'smoke_check.json').write_text(json.dumps(records,indent=2));print('DATA_SMOKE_PASS',records)
