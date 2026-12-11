from pathlib import Path
import os,sys,json,time,math,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from dataclasses import asdict
from src.config import load_config
from src.trainer import Trainer
class NeckTrainer(Trainer):
 @torch.no_grad()
 def _validate(self,epoch):
  self.model.eval();sums={'l1':0.,'mse':0.,'ssim':0.,'psnr':0.};count=0
  for data in self.valid_loader:
   a=data['ldct'].to(self.device);b=data['rdct'].to(self.device);p=self.model(a)
   if isinstance(p,(tuple,list)):p=p[0] if self.cfg.model.artifact_output else p[-1]
   assert torch.isfinite(p).all();n=len(a);m=float(self.criterion_mse(p,b));sums['l1']+=float((p-b).abs().mean())*n;sums['mse']+=m*n;sums['ssim']+=float(self.criterion_ssim(p,b))*n;sums['psnr']+=-10*math.log10(m+1e-8)*n;count+=n
  r=dict(epoch=epoch+1,**{k:v/count for k,v in sums.items()});r['time']=time.time()
  for k,v in r.items():
   if k not in ['epoch','time']:self.writer.add_scalar('valid/'+k,v,epoch+1)
  self._log_images('valid',a,b,p,epoch);self.writer.flush();print('VALID_METRICS',json.dumps(r),flush=True)
  root=Path(self.cfg.training.save_dir);root.mkdir(parents=True,exist_ok=True)
  with (root/'epoch_metrics.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
  best=getattr(self,'best_valid_l1',float('inf'))
  if r['l1']<best:
   self.best_valid_l1=r['l1'];net=self.model.module if hasattr(self.model,'module') else self.model
   torch.save(dict(state_dict=net.state_dict(),epoch=epoch+1,valid=r,config=asdict(self.cfg),dataset='NeckUNet39; heads01-16 train,17-18 valid;19-20 excluded'),root/'checkpoints/best.dat');(root/'best.json').write_text(json.dumps(r,indent=2));print('BEST',epoch+1,r['l1'],flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();torch.set_num_threads(4);cfg=load_config(a.config);assert not cfg.training.resume;assert cfg.loss.l1_weight==1 and cfg.loss.mse_weight==0 and cfg.model.residual_output;trainer=NeckTrainer(cfg);trainer.fit()
