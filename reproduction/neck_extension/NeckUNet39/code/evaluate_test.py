from pathlib import Path
import os,sys,json,hashlib,subprocess,struct,zlib,tarfile,time
R=Path('/home/zhujingping/AICT-code/runs/NeckUNet39');sys.path.insert(0,str(R/'code'))
import torch,numpy as np
from src.models import UNet2d
from src.utils.io_utils import load_model
from src.config import load_config
cfg=load_config(str(R/'train.yaml'));m=cfg.model;torch.set_num_threads(4);ck=R/'train/checkpoints/best.dat';checkpoint=torch.load(ck,map_location='cpu');net=load_model(UNet2d(in_chl=m.in_chl,out_chl=m.out_chl,model_chl=m.model_chl,residual_output=m.residual_output,output_activation=m.output_activation,residual_init=m.residual_init),checkpoint).cuda().eval()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
(R/'test_selection.json').write_text(json.dumps(dict(checkpoint=str(ck),sha256=sha(ck),epoch=checkpoint['epoch'],selection='minimum L1 on heads17/18 only;19/20 held out',valid=checkpoint['valid']),indent=2))
for h in ['19','20']:
 src=Path(f'/home/zhujingping/AICT-code/runs/NeckExtension36/merged/{h}/neck70/proj_pbi_fs_dec_blur_phase_crop.raw');assert src.stat().st_size==720*256*496*4;a=np.memmap(src,mode='r',dtype='<f4',shape=(720,256,496));d=R/f'pred/{h}';d.mkdir(parents=True,exist_ok=True);out=np.memmap(d/f'proj_unet_neck39_{h}.raw',mode='w+',dtype='<f4',shape=a.shape)
 with torch.no_grad():
  for k in range(0,720,8):
   x=torch.from_numpy((np.clip(a[k:k+8],0,.16)/.16).astype('float32'))[:,None].cuda();p=net(x);assert torch.isfinite(p).all();out[k:k+8]=(p[:,0].cpu().numpy()*.16).astype('<f4')
 out.flush();print('TEST_PREDICTED',h,flush=True)
del net;torch.cuda.empty_cache();(R/'recon').mkdir(exist_ok=True)
for h in ['19','20']:
 with (R/f'recon_{h}.log').open('w') as f:subprocess.run([sys.executable,str(R/'server_recon/run.py'),str(R/f'server_recon/{h}.json')],stdout=f,stderr=f,check=True)
 p=R/f'recon/rec_unet_neck39_{h}.raw';assert p.stat().st_size==199229440;d=R/f'transfer/{h}';d.mkdir(parents=True,exist_ok=True);pack=d/(p.name+'.shuffle.zlib');a=np.memmap(p,mode='r',dtype='u1',shape=(190,512*512,4))
 with pack.open('wb') as f:
  for z in a:
   b=zlib.compress(z.T.copy().tobytes(),3);f.write(struct.pack('<I',len(b)));f.write(b)
 meta=d/'metadata.tar.gz'
 with tarfile.open(meta,'w:gz') as tar:
  for file in [R/'train.yaml',R/'test_selection.json',R/'train/best.json',R/'train/epoch_metrics.jsonl',R/f'server_recon/{h}.json',R/f'recon_{h}.log']:tar.add(file,arcname=file.name)
 files=[dict(file=p.name,bytes=p.stat().st_size,sha256=sha(p),packed=pack.name,packed_sha256=sha(pack),shape=[190,512,512],dtype='<f4',units='HU')];(d/'manifest.json').write_text(json.dumps(dict(files=files,metadata_sha256=sha(meta)),indent=2));print('CT_READY',h,flush=True)
