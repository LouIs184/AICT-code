import os,sys,subprocess,json,hashlib,zlib,struct,tarfile
from pathlib import Path
import numpy as np
R=Path('/home/zhujingping/AICT-code/runs/NeckBPnP38');D=R/'server_recon'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for head in [sys.argv[1]]:
 files=[];out=R/'transfer'/head;out.mkdir(parents=True,exist_ok=True)
 for mode in ['initial','final']:
  src=R/f'pnp_eval/test/{head}/binit_a100000';assert json.loads((src/'files.json').read_text())
  with (R/f'recon_{head}_{mode}.log').open('w') as log:subprocess.run([sys.executable,str(D/'run.py'),str(D/f'{head}_{mode}.json')],stdout=log,stderr=log,check=True)
  p=R/f'recon/rec_hqs_binit_{mode}_{head}.raw';assert p.stat().st_size==199229440
  a=np.memmap(p,mode='r',dtype='u1',shape=(190,512*512,4));packed=out/(p.name+'.shuffle.zlib')
  with packed.open('wb') as f:
   for row in a:
    b=zlib.compress(row.T.copy().tobytes(),3);f.write(struct.pack('<I',len(b)));f.write(b)
  files.append(dict(file=p.name,bytes=p.stat().st_size,sha256=sha(p),packed=packed.name,packed_sha256=sha(packed),shape=[190,512,512],dtype='<f4',units='HU'))
  print('RECON_PACKED',head,mode,packed.stat().st_size,flush=True)
 meta=out/'metadata.tar.gz'
 with tarfile.open(meta,'w:gz') as tar:
  for mode in ['initial','final']:
   src=R/f'pnp_eval/test/{head}/binit_a100000'
   for p in src.iterdir():
    if p.suffix in ['.json','.csv']:tar.add(p,arcname=f'pnp_eval/{head}/{mode}/{p.name}')
  for p in [R/f'pnp_{head}.log',R/f'recon_{head}_final.log']:tar.add(p,arcname=p.name)
 (out/'manifest.json').write_text(json.dumps(dict(files=files,metadata_sha256=sha(meta)),indent=2))
 print('HEAD_READY',head,flush=True)

