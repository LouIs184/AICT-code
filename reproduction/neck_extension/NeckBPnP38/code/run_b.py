import os,sys,json,csv,time,hashlib,argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
R=Path('/home/zhujingping/AICT-code');F=R/'runs/oracle_gradient_residual23/frozen';sys.path[:0]=[str(F/'scripts'),str(F)]
from diag_iterative_targets import PairDataset,_build_model,_forward
from src.config import load_config
from src.utils.io_utils import load_model
from pnp_common import build_observation,build_denoiser
from src.config import load_pnp_config
O=Path(os.environ.get('PNP38_OUTPUT',str(R/'runs/NeckBPnP38/pnp_eval')))
OriginalPairDataset=PairDataset
class PairDataset(OriginalPairDataset):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  from src.data.correction_reader import head_from_path
  self.h=head_from_path(self.rows[0][0]);base=R/f'runs/NeckExtension36/merged/{self.h}/neck70';self.sources={k:base/(v+'_crop.raw') for k,v in [('s','proj_pbi_fs_dec_blur_phase'),('gt','proj_no_pbi'),('y','proj_pbi_fs_dec_blur')]}
  self.arrays={}
  for k,p in self.sources.items():
   assert p.stat().st_size==720*256*496*4
   self.arrays[k]=np.memmap(p,mode='r',dtype='<f4',shape=(720,256,496))
  assert len(self.rows)==720 and [int(r[2]) for r in self.rows]==list(range(720))
 def __getitem__(self,i):
  v=int(self.rows[i][2]);h=self.h;a,z=self.head_az[h]
  out={k:torch.from_numpy((np.clip(m[v],0,.16)/.16 if k!='y' else m[v]/.16).astype(np.float32))[None] for k,m in self.arrays.items()}
  assert all(torch.isfinite(t).all() for t in out.values())
  out.update(nf=torch.tensor(self.head_nf[h],dtype=torch.float32),head=h,view=v,pixel_size=torch.tensor(a,dtype=torch.float32),mag=torch.tensor(1+z/1e6,dtype=torch.float32))
  return out

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def run(head,mode,alpha1,validation,limit=0,outer=10,inner=20):
 tag=f'{mode}_a{alpha1:g}';out=O/('validation' if validation else 'test')/head/tag;out.mkdir(parents=True,exist_ok=True)
 cfg=load_pnp_config(str(R/'runs/oracle_gradient_residual23/config.yaml'))
 ds=PairDataset(str(R/('varNF_list/valid_varNF_views.txt' if validation else f'varNF_list/zero_shot_{head}_views.txt')),cfg.data.y_file,.16,122,2,(500,500),str(F/'Options/varNF_heads.json'))
 if validation:
  ids=json.loads((R/f'runs/endpoint_dn30/validation/{head}/views.json').read_text());pos={v:i for i,v in enumerate(ids)};ds.rows=[r for r in ds.rows if f'/{head}/dose_' in r[0] and r[2] in pos];assert [r[2] for r in ds.rows]==ids
  source=R/f'runs/endpoint_dn30/validation/{head}/proj_matchedgd_step000_{head}.raw';initial=np.memmap(source,mode='r',dtype='<f4',shape=(len(ids),256,496))
 else:
  ids=list(range(720));pos={v:v for v in ids};source=ds.sources['s'];initial=None
 if limit:ds.rows=ds.rows[:limit]
 n=len(ds);obs=build_observation(cfg.observation,.16,'cuda');den,ck=build_denoiser(str(R/'runs/Denoiser_varNF_hi/checkpoints/best.dat'),'cuda')
 sigmas=np.geomspace(.001,.0005,outer)
 model_cfg=F/'experiments/unet_varNF_residual.yaml';mc=load_config(str(model_cfg)).model;model_ck=R/'runs/UNet_varNF_Residual/checkpoints/model_at_epoch_040.dat';net=load_model(_build_model(mc),torch.load(model_ck,map_location='cpu')).cuda().eval();net.requires_grad_(False)
 raw={kind:np.memmap(out/f'proj_hqs_{mode}_{kind}_{head}.raw',mode='w+',dtype='<f4',shape=(n,256,496)) for kind in ['initial','data','final']}
 info=dict(head=head,mode=mode,alpha1=alpha1,sigmas=sigmas.tolist(),alpha_schedule=(alpha1*(.001/sigmas)**2).tolist(),outer_rounds=outer,inner_max_steps=inner,inner_relative_grad_tol=1e-3,armijo_c=1e-4,shrink=.5,max_backtracks=40,BB=True,normalization=.16,compute_dtype='float64',denoiser_dtype='float32',views=[int(r[2]) for r in ds.rows],init_source=str(source),init_sha256=sha(source),target='real observed postlog',initialization='B residual UNet epoch40 on clipped/normalized extended-neck SMO input; no clipping on B output',gt_clip=[0,.16])
 info.update(source_sha256={k:sha(p) for k,p in ds.sources.items()},source_paths={k:str(p) for k,p in ds.sources.items()},denoiser_checkpoint=str(R/'runs/Denoiser_varNF_hi/checkpoints/best.dat'),denoiser_sha256=sha(R/'runs/Denoiser_varNF_hi/checkpoints/best.dat'),B_checkpoint=str(model_ck),B_sha256=sha(model_ck),B_config=str(model_cfg),B_config_sha256=sha(model_cfg),note='Experiment38 extended neck B initial; same PnP37 settings and real target')
 (out/'config.json').write_text(json.dumps(info,indent=2));print('START',head,tag,n,flush=True)
 rr=[];tr=[];t0=time.time();offset=0
 for batch in DataLoader(ds,batch_size=8,num_workers=0):
  views=batch['view'].numpy();b=len(views)
  with torch.no_grad():z=_forward(net,batch['s'].cuda(),mc).double()
  assert bool(torch.isfinite(z).all());raw['initial'][offset:offset+b]=(z[:,0].cpu().numpy()*.16).astype('<f4')
  gt=batch['gt'].cuda().double();nf=batch['nf'].cuda().double();px=batch['pixel_size'].cuda().double();mag=batch['mag'].cuda().double()
  with torch.no_grad():
   target=batch['y'].cuda().double()
   synthetic=obs(gt,nf,px,mag)
   print('TARGET_RMSE',head,mode,offset,float((target-synthetic).square().mean().sqrt()),flush=True)
  for k,sigma in enumerate(sigmas,1):
   anchor=z.detach();x=anchor.clone();mu=float(alpha1*(.001/sigma)**2);eta=torch.ones(b,device='cuda',dtype=torch.float64);prev_x=prev_g=None;active=torch.ones(b,device='cuda',dtype=torch.bool);gfirst=None;counts=torch.zeros(b,device='cuda',dtype=torch.long)
   for it in range(1,inner+1):
    q=x.detach().requires_grad_(True);res=obs(q,nf,px,mag)-target;d=.5*res.square().flatten(1).mean(1);J=d+.5*mu*(q-anchor).square().flatten(1).mean(1);g=torch.autograd.grad(J.sum(),q)[0].detach();J=J.detach();gn=g.flatten(1).square().sum(1)
    if gfirst is None:gfirst=gn.sqrt().clone()
    active &= ~((gn.sqrt()<=gfirst*1e-3)|(gn.sqrt()<=1e-12))
    if not bool(active.any()):break
    if prev_x is not None:
     ss=(x-prev_x).flatten(1);yy=(g-prev_g).flatten(1);sy=(ss*yy).sum(1);eta=torch.where(sy>1e-30,ss.square().sum(1)/sy.clamp_min(1e-30),eta*2).clamp(1e-12,1e6)
    old=x.clone();accepted=~active;candidate=x.clone();newJ=J.clone();trialeta=eta.clone();bt=torch.zeros(b,device='cuda',dtype=torch.long)
    for attempt in range(40):
     pending=~accepted
     if not bool(pending.any()):break
     with torch.no_grad():
      trial=x-trialeta[:,None,None,None]*g;jtrial=.5*(obs(trial,nf,px,mag)-target).square().flatten(1).mean(1)+.5*mu*(trial-anchor).square().flatten(1).mean(1);ok=pending&torch.isfinite(jtrial)&(jtrial<=J-1e-4*trialeta*gn);candidate[ok]=trial[ok];newJ[ok]=jtrial[ok];accepted|=ok;bt[~accepted]+=1;trialeta[~accepted]*=.5
    assert bool((newJ<=J+1e-12).all()) and bool(torch.isfinite(candidate).all())
    for j,v in enumerate(views):tr.append(dict(view=int(v),round=k,inner=it,J_before=float(J[j]),J_after=float(newJ[j]),grad_norm=float(gn[j].sqrt()),eta=float(trialeta[j]),backtracks=int(bt[j]),accepted=int(bool(active[j]&accepted[j]))))
    counts[active&accepted]+=1;active &= accepted;prev_x=old;prev_g=g;eta=trialeta;x=candidate.detach()
   with torch.no_grad():
    z=den(x.float(),torch.full((b,),float(sigma),device='cuda',dtype=torch.float32)).double();assert bool(torch.isfinite(z).all());err=z-gt;edge=.5*(torch.diff(err,dim=-1).square().flatten(1).mean(1)+torch.diff(err,dim=-2).square().flatten(1).mean(1));db=.5*(obs(x,nf,px,mag)-target).square().flatten(1).mean(1);da=.5*(obs(z,nf,px,mag)-target).square().flatten(1).mean(1)
    for j,v in enumerate(views):rr.append(dict(view=int(v),round=k,sigma=float(sigma),alpha=mu,inner_updates=int(counts[j]),D_data=float(db[j]),D_denoised=float(da[j]),l1=float(err[j].abs().mean()),rmse=float(err[j].square().mean().sqrt()),edge=float(edge[j].sqrt()),denoise_delta_rms=float((z[j]-x[j]).square().mean().sqrt())))
  raw['data'][offset:offset+b]=(x[:,0].cpu().numpy()*.16).astype('<f4');raw['final'][offset:offset+b]=(z[:,0].cpu().numpy()*.16).astype('<f4');offset+=b;print('PROGRESS',head,tag,offset,n,round(time.time()-t0,1),flush=True)
 for mm in raw.values():mm.flush()
 for name,records in [('rounds',rr),('inner_trace',tr)]:
  with (out/f'{name}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
 summary=[dict(round=k,**{metric:float(np.mean([r[metric] for r in rr if r['round']==k])) for metric in ['l1','rmse','edge','D_data','D_denoised','inner_updates']}) for k in range(1,outer+1)]
 (out/'summary.json').write_text(json.dumps(summary,indent=2));files=[]
 for kind in raw:
  p=out/f'proj_hqs_{mode}_{kind}_{head}.raw';files.append(dict(file=p.name,shape=[n,256,496],bytes=p.stat().st_size,sha256=sha(p),dtype='<f4',units='physical absorption line integral',stage=('B initial before PnP' if kind=='initial' else ('after final denoise' if kind=='final' else 'before final denoise'))))
 (out/'files.json').write_text(json.dumps(files,indent=2));print('ALL_DONE',head,tag,flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--head',required=True);ap.add_argument('--validation',action='store_true');ap.add_argument('--limit',type=int,default=0);ap.add_argument('--outer',type=int,default=10);ap.add_argument('--inner',type=int,default=20);a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(1234);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 for mode in ['binit']:
  assert not a.validation
  alphas=[100000.]
  for alpha in alphas:run(a.head,mode,alpha,a.validation,a.limit,a.outer,a.inner)
