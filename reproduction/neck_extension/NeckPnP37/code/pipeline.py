import sys,subprocess,json,time
from pathlib import Path
root=Path('/home/zhujingping/AICT-code/runs/NeckPnP37');head=sys.argv[1];status=root/f'status_{head}.json'
def write(stage,**kw):status.write_text(json.dumps(dict(head=head,stage=stage,time=time.time(),**kw),indent=2))
try:
 write('pnp_running')
 with (root/f'pnp_{head}.log').open('w') as f:subprocess.run([sys.executable,str(root/'code/run_smo.py'),'--head',head],stdout=f,stderr=f,check=True)
 write('server_reconstruction_and_pack')
 with (root/f'finish_{head}.log').open('w') as f:subprocess.run([sys.executable,str(root/'server_recon/finish.py'),head],stdout=f,stderr=f,check=True)
 write('ready_for_download',exit_code=0)
except Exception as e:write('failed',error=str(e));raise
