from pathlib import Path
import subprocess,os,json,time
R=Path('/home/zhujingping/AICT-code/runs/NeckExtension36');jobs=[]
for head,gpu in [(19,'0'),(20,'3')]:
 f=(R/f'smoke_{head}.log').open('w');p=subprocess.Popen(['/home/zhujingping/env/matlab/bin/matlab','-batch',f"addpath('{R}/code');generate_neck({head},true)"],env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,TM_FRESNEL_GPU='1'),stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True);jobs.append(dict(head=head,gpu=gpu,pid=p.pid))
(R/'smoke_jobs.json').write_text(json.dumps(jobs,indent=2));print(jobs,flush=True)
