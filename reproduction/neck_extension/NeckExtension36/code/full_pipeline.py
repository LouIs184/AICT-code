from pathlib import Path
import os,subprocess,json,time,sys
from concurrent.futures import ThreadPoolExecutor
R=Path('/home/zhujingping/AICT-code/runs/NeckExtension36')
subprocess.run([sys.executable,str(R/'code/check_smoke.py')],check=True)
def run(head,gpu):
 state=R/f'status_{head}.json'
 def update(stage,**kw):state.write_text(json.dumps(dict(head=head,gpu=gpu,stage=stage,time=time.time(),**kw),indent=2))
 try:
  update('generating')
  with (R/f'generate_{head}.log').open('w') as f:
   subprocess.run(['/home/zhujingping/env/matlab/bin/matlab','-batch',f"addpath('{R}/code');generate_neck({head},false)"],env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,TM_FRESNEL_GPU='1'),stdout=f,stderr=f,stdin=subprocess.DEVNULL,check=True)
  update('merging_and_packing')
  with (R/f'pack_{head}.log').open('w') as f:subprocess.run([sys.executable,str(R/'code/merge_pack.py'),str(head)],stdout=f,stderr=f,check=True)
  update('ready_for_download',exit_code=0)
  with (R/f'recon_{head}.log').open('w') as f:subprocess.run([sys.executable,str(R/'server_recon/run_head.py'),str(head)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=f,stderr=f,check=True)
 except Exception as e:update('failed',error=str(e));raise
with ThreadPoolExecutor(max_workers=2) as pool:
 futures=[pool.submit(run,19,'0'),pool.submit(run,20,'3')]
 for future in futures:future.result()
print('ALL_HEADS_READY',flush=True)
