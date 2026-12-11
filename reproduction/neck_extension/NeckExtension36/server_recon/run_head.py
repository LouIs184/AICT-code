from pathlib import Path
import json,sys,hashlib,subprocess,struct,zlib,tarfile,time
import numpy as np
R=Path('/home/zhujingping/AICT-code/runs/NeckExtension36');h=sys.argv[1];D=R/'server_recon';out=R/'ct_transfer'/h;out.mkdir(parents=True,exist_ok=True);(R/'ct_recon').mkdir(exist_ok=True)
def sha(p):
 v=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):v.update(b)
 return v.hexdigest()
status=R/f'ct_status_{h}.json'
def state(stage,**kw):status.write_text(json.dumps(dict(head=h,stage=stage,time=time.time(),**kw),indent=2))
try:
 state('waiting_for_generation')
 for attempt in range(3600):
  s=json.loads((R/f'status_{h}.json').read_text())
  if s['stage']=='failed':raise RuntimeError(s)
  if s['stage']=='ready_for_download':break
  time.sleep(5)
 else:raise TimeoutError('Generation not complete')
 state('reconstructing');files=[];sources=[]
 for mode in ['neck70']:
  for kind,field in [('input','proj_pbi_fs_dec_blur_phase'),('gt','proj_no_pbi')]:
   src=R/f'merged/{h}/{mode}/{field}_crop.raw';assert src.stat().st_size==720*256*496*4
   folder=R/f'recon_inputs/{h}/{mode}';folder.mkdir(parents=True,exist_ok=True);projection=folder/f'proj_{kind}_{mode}36_{h}.raw';a=np.memmap(src,mode='r',dtype='<f4',shape=(720,256,496));b=np.memmap(projection,mode='w+',dtype='<f4',shape=a.shape)
   for v in range(720):b[v]=np.clip(a[v],0,.16)
   b.flush();del b,a
   cfg=D/f'{h}_{mode}_{kind}.json'
   with (R/f'ct_{h}_{mode}_{kind}.log').open('w') as f:subprocess.run([sys.executable,str(D/'run.py'),str(cfg)],stdout=f,stderr=f,check=True)
   p=R/f'ct_recon/rec_{kind}_{mode}36_{h}.raw';assert p.stat().st_size==199229440
   packed=out/(p.name+'.shuffle.zlib');a=np.memmap(p,mode='r',dtype='u1',shape=(190,512*512,4))
   with packed.open('wb') as f:
    for z in a:
     data=zlib.compress(z.T.copy().tobytes(),3);f.write(struct.pack('<I',len(data)));f.write(data)
   del a
   files.append(dict(file=p.name,kind=kind,mode=mode,bytes=p.stat().st_size,sha256=sha(p),packed=packed.name,packed_sha256=sha(packed),shape=[190,512,512],dtype='<f4',units='HU',ImageCenterZ=0,input_clip=[0,.16],projection_sha256=sha(projection),projection_source=str(src)))
   print('CT_PACKED',h,mode,kind,flush=True)
 meta=out/'metadata.tar.gz'
 with tarfile.open(meta,'w:gz') as tar:
  for mode in ['neck70']:
   for kind in ['input','gt']:
    tar.add(D/f'{h}_{mode}_{kind}.json',arcname=f'ct_configs/{h}/{mode}_{kind}.json');p=R/f'ct_{h}_{mode}_{kind}.log';tar.add(p,arcname=p.name)
  tar.add(R/'smoke_check.json',arcname='smoke_check.json')
 (out/'manifest.json').write_text(json.dumps(dict(files=files,metadata_sha256=sha(meta)),indent=2));state('ready_for_download',exit_code=0);print('HEAD_CT_READY',h,flush=True)
except Exception as e:state('failed',error=str(e));raise
