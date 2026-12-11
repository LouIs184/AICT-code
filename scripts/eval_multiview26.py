"""19/20 forward evaluation and synchronous multi-view PnP, experiment26."""
import argparse,sys,json,hashlib,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as TF
from torch.utils.data import DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train_multiview_forward25 import Net
from diag_iterative_targets import PairDataset
from pnp_common import load_recovery,recovery_forward,build_denoiser,absorption_metrics
from src.models import PhysConsistency,MeasuredPhysics,FocalSpotMTF

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def ids_for(v,n,mode):
 if mode=='repeat' or mode=='none':return v[:,None].expand(-1,5)
 if mode=='shuffle':return (v[:,None]+torch.tensor([137,271,0,409,547],device=v.device))%n
 return (v[:,None]+torch.arange(-2,3,device=v.device)).clamp(0,n-1)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--head',required=True);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--out',required=True);ap.add_argument('--batch',type=int,default=4);ap.add_argument('--eval-only',action='store_true');a=ap.parse_args()
 torch.set_num_threads(4);torch.manual_seed(1234);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 dev='cuda';out=Path(a.out)/a.head;out.mkdir(parents=True,exist_ok=True)
 ds=PairDataset('varNF_list/zero_shot_'+a.head+'_views.txt','proj_pbi_fs_dec_blur.raw',.16,122,2,(500,500),'Options/varNF_heads.json')
 # All neighbors come from the same head, including in smoke tests.
 rec,rcfg=load_recovery('experiments/unet_varNF_residual.yaml','runs/UNet_varNF_Residual/checkpoints/model_at_epoch_040.dat',dev)
 parts={k:[] for k in ['s','gt','y','nf','pixel_size','mag']};xparts=[]
 for b in DataLoader(ds,batch_size=8,num_workers=2):
  for k in parts:parts[k].append(b[k])
  xparts.append(recovery_forward(rec,b['s'].to(dev),rcfg.model).cpu())
 data={k:torch.cat(v).to(dev) for k,v in parts.items()};X0=torch.cat(xparts).to(dev);del rec
 n=len(ds);indices=torch.arange(n,device=dev);active=indices if not a.limit else indices[:a.limit]
 label=ds.rows[0][1];folder=Path(label).parent
 raw=lambda p: np.memmap(p,dtype='<f4',mode='r').reshape(-1,500,500)
 GT=torch.from_numpy(np.array(raw(label)[:,122:-122,2:-2]/.16)).to(dev)[:,None]
 Yclean=torch.from_numpy(np.array(raw(folder/'proj_pbi.raw')[:,122:-122,2:-2]/.16)).to(dev)[:,None]
 phy=PhysConsistency(.16,8).to(dev);fs=FocalSpotMTF('assets/mtf/mtf_h_mps.mat','assets/mtf/mtf_v_mps.mat',ratio=.01).to(dev).double();obs=MeasuredPhysics(.16,8,fs).to(dev)
 models={}; provenance={}
 for mode in ['real','repeat','shuffle']:
  p=Path('runs/MultiAngleForward25_'+mode+'/best.pt');ck=torch.load(p,map_location='cpu');net=Net().to(dev);net.load_state_dict(ck['state_dict']);net.eval().requires_grad_(False);models[mode]=net;provenance[mode]={'path':str(p),'sha256':sha(p),'metrics':ck['metrics']}
 def predict(c,v,mode,measured=False):
  x=c[:,2:3];nf=data['nf'][v];clean=phy(x,nf).float()
  if mode=='none':return obs(x,nf,data['pixel_size'][v],data['mag'][v]) if measured else clean
  corr=models[mode](x,clean,nf,c)
  if not measured:return corr
  # Keep the original padded physical/focal calculation exactly; add correction only inside the crop.
  from src.models.physics_prop import phys_forward
  xp=TF.pad(x*.16,(8,8,8,8),mode='reflect');p=phys_forward(xp,nf)+TF.pad((corr-clean)*.16,(8,8,8,8))
  intensity=fs(torch.exp(-p[:,0]),data['pixel_size'][v],data['mag'][v]);return -torch.log(intensity.clamp_min(1e-8))[:,None,8:-8,8:-8]/.16
 summary={}
 with torch.no_grad():
  for mode in ['none','repeat','real','shuffle']:
   sums=[0.,0.,0.];nn=0
   for v in active.split(a.batch):
    ctx=GT[ids_for(v,n,mode),0];p=predict(ctx,v,mode);y=Yclean[v];d=p-y
    sums[0]+=float(d.square().sum());sums[1]+=float(d.abs().sum());sums[2]+=float((d-TF.avg_pool2d(d,3,1,1)).square().sum());nn+=d.numel()
   summary[mode]={'rms_normalized':(sums[0]/nn)**.5,'rms_physical':.16*(sums[0]/nn)**.5,'l1_normalized':sums[1]/nn,'hp_rms_normalized':(sums[2]/nn)**.5,'views':len(active)}
  for z in summary.values():z['E1_E0']=z['rms_normalized']/summary['none']['rms_normalized']
 (out/'forward.json').write_text(json.dumps(summary,indent=2));print('FORWARD',a.head,summary,flush=True)
 (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
 if a.eval_only:return
 den,_=build_denoiser('runs/Denoiser_varNF_hi/checkpoints/best.dat',dev)
 grid=[0.,.001,.002,.004,.008,.016,.032,.064]
 def objective(X,mode,gradient=False):
  g=torch.zeros_like(X) if gradient else None;val=0.
  for v in active.split(a.batch):
   ii=ids_for(v,n,mode);c=X[ii,0].detach().requires_grad_(gradient)
   with torch.set_grad_enabled(gradient):
    pred=predict(c,v,mode,True);loss=.5*(pred-data['y'][v]).square().sum();val+=float(loss.detach())
    if gradient:
     local=torch.autograd.grad(loss,c)[0];g.index_add_(0,ii.flatten(),local.reshape(-1,1,*X.shape[-2:]))
  return val,g
 metrics={};cfg={'head':a.head,'views':len(active),'sigma_normalized':.001,'rounds':2,'updates_per_round':3,'grid':grid,'initialization':'B epoch40','observation':'same noisy proj_pbi_fs_dec_blur.raw + focal MTF ratio .01','gradient':'full coupled gradient; summed all center data terms','line_search':'global summed objective, per-view direction normalized to same candidate L2 norm; shared step across head','note':'fresh none baseline uses identical global search, historical plain used per-view independent search'}
 (out/'config.json').write_text(json.dumps(cfg,indent=2))
 for mode in ['none','repeat','real','shuffle']:
  X=X0.clone();trace=[]
  for k in range(6):
   start=time.time();d0,g=objective(X,mode,True);direction=-g/g.flatten(1).norm(dim=1).clamp_min(1e-12)[:,None,None,None];best=d0;step=0.
   with torch.no_grad():
    for st in grid[1:]:
     d,_=objective(X+st*direction,mode)
     if d<best:best=d;step=st
    X=X+step*direction
    if k in [2,5]:
     for v in indices.split(8):X[v]=den(X[v],torch.full((len(v),),.001,device=dev))
    mm=absorption_metrics(X[active],GT[active]);row={'step':k+1,'D_before':d0,'D_after':best,'step_size':step,'seconds':time.time()-start,**{q:float(z.mean()) for q,z in mm.items()}};trace.append(row)
   print('UPDATE',a.head,mode,json.dumps(row),flush=True)
   if k in [2,5] and not a.limit:
    path=out/('proj_mv26_'+mode+'_round'+str((k+1)//3)+'_'+a.head+'.raw');(X[:,0].cpu().numpy()*.16).astype('<f4').tofile(path)
  metrics[mode]=trace;(out/'recovery.json').write_text(json.dumps(metrics,indent=2))
  if not a.limit:
   p=out/('proj_mv26_'+mode+'_round2_'+a.head+'.raw');(out/(mode+'_transfer.json')).write_text(json.dumps({'sha256':sha(p),'bytes':p.stat().st_size,'shape':[n,256,496],'dtype':'<f4','units':'physical absorption line integral'},indent=2))
 with torch.no_grad():
  for name,T in [('B',X0),('gt',GT)]:
   metrics[name]={q:float(z.mean()) for q,z in absorption_metrics(T[active],GT[active]).items()}
 (out/'recovery.json').write_text(json.dumps(metrics,indent=2));print('ALL_DONE',a.head,flush=True)
if __name__=='__main__':main()
