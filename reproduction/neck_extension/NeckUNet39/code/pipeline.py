from pathlib import Path
import sys,subprocess,json,time,os
R=Path('/home/zhujingping/AICT-code/runs/NeckUNet39');P='/home/zhujingping/env/tengmeng/bin/python';M='/home/zhujingping/env/matlab/bin/matlab';env=dict(os.environ,CUDA_VISIBLE_DEVICES='3',TM_FRESNEL_GPU='1');status=R/'status.json'
def state(stage,**kw):status.write_text(json.dumps(dict(stage=stage,time=time.time(),**kw),indent=2))
def run(cmd,log):
 with (R/log).open('w') as f:subprocess.run(cmd,stdout=f,stderr=f,env=env,cwd=R/'code',check=True)
try:
 assert (R/'SMOKE_PASS').exists()
 for h in [17,18]+list(range(1,17)):
  if (R/f'dataset/{h:02d}/dose_1e8/manifest.json').exists():continue
  state('generating',head=h)
  run([M,'-batch',f"addpath('{R}/code');generate_train_neck({h},false)"],f'generate_{h:02d}.log')
  run([P,str(R/'code/merge_head.py'),str(h)],f'merge_{h:02d}.log')
 state('checking_dataset');run([P,str(R/'code/configure_training.py')],'configure.log')
 state('training',epochs=40);run([P,'-u',str(R/'code/train_neck.py'),'--config',str(R/'train.yaml')],'train.log')
 state('evaluating_test');run([P,'-u',str(R/'code/evaluate_test.py')],'test.log')
 state('complete',exit_code=0)
except Exception as e:state('failed',error=str(e));raise
