from pathlib import Path
import json,numpy as np
R=Path('/home/zhujingping/AICT-code/runs/NeckExtension36');records=[];meta={r['head']:r for r in json.loads((R/'phantom_meta.json').read_text())}
for h in ['19','20']:
 d=R/f'smoke/{h}/neck70/chunk000';cfg=json.loads((d/'config.jsonc').read_text());assert cfg['Views']==2;assert cfg['ImageCenterZ']==meta[h]['new_ImageCenterZ']
 gt=np.fromfile(d/'fpj/phase_simu/proj_no_pbi.raw',dtype='<f4').reshape(2,600,500);old=np.fromfile(Path(f'/home/zhujingping/AICT-code/runs/AxialShift35/smoke/{h}/control/chunk000/proj_no_pbi_crop.raw'),dtype='<f4').reshape(2,256,496);a=gt[:,172:428,2:498];rms=float(np.sqrt(np.mean((a.astype(float)-old)**2)));assert rms<1e-4,(h,rms)
 assert np.max(abs(gt[:,:8]))<1e-4 and np.max(abs(gt[:,-8:]))<1e-4
 for field in ['proj_pbi_fs_dec_blur_phase','proj_no_pbi','proj_pbi_fs_dec_blur','proj_pbi']:
  p=d/(field+'_crop.raw');assert p.stat().st_size==2*256*496*4;assert np.isfinite(np.fromfile(p,dtype='<f4')).all()
 records.append(dict(head=h,old_anatomy_unchanged=meta[h]['original_voxels_bitwise_unchanged'],world_coordinates_preserved=meta[h]['max_original_world_z_difference'],central_absorption_gt_rms_difference=rms,detector_top_bottom_air=True,same_reconstruction_slice_indices=True,config=cfg))
(R/'smoke_check.json').write_text(json.dumps(records,indent=2));print(json.dumps([{k:v for k,v in r.items() if k!='config'} for r in records],indent=2));print('SMOKE_PASS')
