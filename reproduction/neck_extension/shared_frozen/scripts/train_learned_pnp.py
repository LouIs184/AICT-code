#!/usr/bin/env python3
"""Train complete two-round learned PnP; final absorption L1, detached g."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.data.iterative_reader import IterativeReader
from src.data.correction_reader import sha256_file
from src.models import FocalSpotMTF, MeasuredPhysics
from src.models.iterative import physics_grad
from src.models.learned_pnp import LearnedPnPUpdate, learned_pnp_unroll
from src.losses import SSIM
from pnp_common import build_denoiser, absorption_metrics


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_dataset(cfg, split):
    dc=cfg['data']
    return IterativeReader(dc[split+'_txt'],str(Path(dc['cache_dir'])/('zero_shot_19_20' if split=='test' else split)),
                           dc['clip_max'],dc['crop_rows'],dc['crop_cols'],dc['view_shape'],dc['heads_json'],'full')


def build_parts(cfg, device):
    oc=cfg['observation']
    fs=FocalSpotMTF(oc['mtf_h'],oc['mtf_v'],ratio=oc['focal_ratio']).to(device).double()
    obs=MeasuredPhysics(cfg['data']['clip_max'],oc['pad'],focal_spot=fs).to(device).eval().requires_grad_(False)
    den,_=build_denoiser(cfg['frozen']['denoiser'],device)
    return obs,den


def model_kwargs(cfg):
    return {k:cfg['model'][k] for k in ('channels','max_step','initial_step')}


def state_hash(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def check_provenance(cfg, datasets):
    dc,oc=cfg['data'],cfg['observation']
    frozen_hashes={key:sha256_file(path) for key,path in cfg['frozen'].items()}
    for ds in datasets:
        m=ds.meta
        assert m['recovery_checkpoint_sha256']==frozen_hashes['recovery']
        ob=m['observation']
        assert ob['pad']==oc['pad'] and ob['use_focal_spot']
        assert ob['focal_ratio']==oc['focal_ratio']
        for axis in ('h','v'):
            assert ob['mtf_'+axis+'_sha256']==sha256_file(oc['mtf_'+axis])
    train=datasets[0]
    for ds in datasets[1:]:
        for key in ('nf_log_mean','nf_log_std'):
            assert abs(getattr(ds,key)-getattr(train,key))<1e-9
    assert set(datasets[0].heads)<=set(f'{h:02d}' for h in range(1,17))
    assert set(datasets[1].heads)=={'17','18'}
    return dict(frozen_sha256=frozen_hashes,
                train_meta_sha256=sha256_file(Path(dc['cache_dir'])/'train/meta.json'),
                valid_meta_sha256=sha256_file(Path(dc['cache_dir'])/'valid/meta.json'),
                nf_log_mean=train.nf_log_mean,nf_log_std=train.nf_log_std,
                heads_json_sha256=sha256_file(dc['heads_json']))


def to_device(batch,device):
    return {k:v.to(device,non_blocking=True) if torch.is_tensor(v) else v for k,v in batch.items()}


def rollout(model,den,obs,batch,stats,cfg,mode,trace=False):
    b=batch
    lognf=(b['nf'].reshape(-1).log()-stats['nf_log_mean'])/stats['nf_log_std']
    return learned_pnp_unroll(model,den,obs,b['x0'],b['s'],b['y'],b['nf'],
                              b['pixel_size'],b['mag'],lognf,mode=mode,
                              sigma=cfg['model']['sigma'],g0=b['g0'],return_trace=trace)


def evaluate(model,den,obs,loader,stats,cfg,mode,device,save=None,dataset=None):
    model.eval()
    metric_names=('l1','rmse','psnr','edge','flat_hp','ssim')
    criterion=SSIM(data_range=1.).to(device)
    totals={}
    rows=[];steps=[];seen=0;raw={};positions={}
    if save:
        save=Path(save);save.mkdir(parents=True,exist_ok=True)
        for h in sorted(set(dataset.heads)):
            folder=save/h/'dose_1e8';folder.mkdir(parents=True,exist_ok=True)
            n=dataset.heads.count(h);positions[h]=0
            for label in ('final','round1'):
                raw[(h,label)]=np.memmap(folder/(label+'.raw'),dtype='<f4',mode='w+',shape=(n,*dataset.shape))
    started=time.perf_counter()
    for batch in loader:
        b=to_device(batch,device)
        with torch.no_grad():
            xs,tr=rollout(model,den,obs,b,stats,cfg,mode,True)
            final=absorption_metrics(xs[-1],b['gt'])
            initial=absorption_metrics(xs[0],b['gt'])
            final['ssim']=torch.stack([criterion(xs[-1][j:j+1],b['gt'][j:j+1]) for j in range(xs[-1].size(0))])
            initial['ssim']=torch.stack([criterion(xs[0][j:j+1],b['gt'][j:j+1]) for j in range(xs[-1].size(0))])
            stage_l1=[(x-b['gt']).abs().flatten(1).mean(1) for x in xs]
        for j,h in enumerate(b['head']):
            values={f'final_{k}':float(final[k][j]) for k in metric_names}
            values.update({f'x0_{k}':float(initial[k][j]) for k in metric_names})
            for group in (h,'all'):
                t=totals.setdefault(group,{'views':0,**{k:0. for k in values}})
                t['views']+=1
                for k,v in values.items():t[k]+=v
            row=dict(head=h,index=seen+j,**values)
            if dataset is not None:row['view']=int(dataset.rows[seen+j][2])
            rows.append(row)
            for k,item in enumerate(tr):
                steps.append(dict(head=h,index=seen+j,step=k+1,alpha=float(item['alpha'][j]),
                                  l1=float(stage_l1[k+1][j]),denoised=item['denoised']))
            if raw:
                pos=positions[h]
                for label,tensor in (('final',xs[-1]),('round1',xs[3])):
                    raw[(h,label)][pos]=(tensor[j,0]*cfg['data']['clip_max']).cpu().numpy()
                positions[h]+=1
        seen+=b['x0'].size(0)
        if save and (seen%100==0 or seen==len(dataset)):
            print(f'EVAL {mode} {seen}/{len(dataset)}',flush=True)
    for group,t in totals.items():
        for k in t:
            if k!='views':t[k]/=t['views']
    for m in raw.values():m.flush()
    if save:
        for name,rs in (('per_view.csv',rows),('per_step.csv',steps)):
            with (save.parent/name).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rs[0]));writer.writeheader();writer.writerows(rs)
        for h,n in positions.items():assert n==dataset.heads.count(h)
    return dict(by_head=totals,seconds=time.perf_counter()-started)


def save_checkpoint(path,payload):
    path=Path(path);temp=path.with_suffix('.tmp')
    torch.save(payload,temp);temp.replace(path)


def smoke(cfg,stats,tr,va,obs,den,device,out):
    """Real full-image autograd, cache agreement, zero control and persistence."""
    report={}
    checks=[]
    for ds,idx in ((tr,0),(tr,len(tr)-1),(va,0),(va,len(va)-1)):
        sample=next(iter(DataLoader(Subset(ds,[idx]),batch_size=1)))
        b=to_device(sample,device)
        fresh=physics_grad(b['x0'],obs,b['nf'],b['pixel_size'],b['mag'],b['y'])
        rel=float((fresh-b['g0']).norm()/b['g0'].norm().clamp_min(1e-12))
        cosine=float(F.cosine_similarity(fresh.flatten(1),b['g0'].flatten(1)))
        assert rel<1e-3 and cosine>.9999,(ds.heads[idx],rel,cosine)
        # Verify cached raw channels against the relocated original simulation.
        head=ds.heads[idx];view=int(ds.rows[idx][2])
        folder=Path('/mnt/zhujingping/from17043/env/simulation_varNF_18heads')/head/'dose_1e8'
        errors={}
        for key,name in (('s','proj_pbi_fs_dec_blur_phase.raw'),('y','proj_pbi_fs_dec_blur.raw'),('gt','proj_no_pbi.raw')):
            path=folder/name
            n=path.stat().st_size//(500*500*4)
            image=np.memmap(path,dtype='<f4',mode='r',shape=(n,500,500))[view]
            image=(np.clip(image,0,.16) if key!='y' else image)/.16
            image=image[122:-122,2:-2]
            err=float(np.max(np.abs(image-sample[key][0,0].numpy())))
            assert err<1e-6,(head,key,err)
            errors[key]=err
        checks.append(dict(head=head,view=view,gradient_relative_error=rel,gradient_cosine=cosine,raw_errors=errors))
    report['cache_checks']=checks
    seed_all(cfg['experiment']['seed'])
    a=LearnedPnPUpdate(**model_kwargs(cfg)).to(device)
    seed_all(cfg['experiment']['seed'])
    z=LearnedPnPUpdate(**model_kwargs(cfg)).to(device)
    assert state_hash(a)==state_hash(z)
    report['initial_state_sha256']=state_hash(a)
    sample=next(iter(DataLoader(Subset(tr,[0,len(tr)-1]),batch_size=2)))
    b=to_device(sample,device)
    for mode,model in (('real',a),('zero',z)):
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize();start=time.perf_counter()
        model.train()
        xs,trace=rollout(model,den,obs,b,stats,cfg,mode,True)
        trace[0]['physical_output'].retain_grad()
        loss=F.l1_loss(xs[-1],b['gt'])
        loss.backward()
        assert torch.isfinite(loss)
        assert trace[0]['physical_output'].grad is not None
        assert float(trace[0]['physical_output'].grad.abs().sum())>0
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
        assert all(p.grad is None and not p.requires_grad for p in den.parameters())
        assert [t['step'] for t in trace if t['denoised']]==[3,6]
        assert trace[3]['input'] is trace[2]['output']
        assert all(not t['gradient'].requires_grad for t in trace)
        torch.cuda.synchronize()
        report[mode]=dict(loss=float(loss),batch=2,seconds=time.perf_counter()-start,
                          peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30,
                          first_step_input_gradient_norm=float(trace[0]['physical_output'].grad.norm()))
        if mode=='zero':
            model.eval()
            with torch.no_grad():
                first,_=rollout(model,den,obs,b,stats,cfg,mode)
                perturbed=dict(b,y=b['y']+100)
                second,_=rollout(model,den,obs,perturbed,stats,cfg,mode)
            assert torch.equal(first[-1],second[-1])
            assert all(torch.count_nonzero(t['gradient'])==0 for t in trace)
        del xs,trace
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    ckpt=out/'smoke_state.dat'
    torch.save(a.state_dict(),ckpt)
    recovered=LearnedPnPUpdate(**model_kwargs(cfg)).to(device)
    recovered.load_state_dict(torch.load(ckpt,map_location=device))
    assert state_hash(a)==state_hash(recovered)
    report['all_pass']=True
    (out/'smoke.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',required=True)
    ap.add_argument('--mode',choices=['real','zero'],required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text())
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda')
    seed_all(cfg['experiment']['seed'])
    torch.set_num_threads(4)
    tr,va=make_dataset(cfg,'train'),make_dataset(cfg,'valid')
    stats=check_provenance(cfg,[tr,va])
    obs,den=build_parts(cfg,device)
    if args.smoke:
        smoke(cfg,stats,tr,va,obs,den,device,out);return
    generator=torch.Generator().manual_seed(cfg['experiment']['seed'])
    tc=cfg['training'];batch=tc['micro_batch']
    assert tc['effective_batch']%batch==0
    accumulate=tc['effective_batch']//batch
    loader=DataLoader(tr,batch_size=batch,shuffle=True,generator=generator,
                      num_workers=cfg['data']['num_workers'],pin_memory=True)
    vloader=DataLoader(va,batch_size=batch,shuffle=False,num_workers=cfg['data']['num_workers'],pin_memory=True)
    seed_all(cfg['experiment']['seed'])
    model=LearnedPnPUpdate(**model_kwargs(cfg)).to(device)
    initial_hash=state_hash(model)
    opt=torch.optim.AdamW(model.parameters(),lr=tc['lr'],weight_decay=tc['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=tc['epochs'])
    start_epoch=1;best=math.inf;stale=0;best_epoch=0
    if args.resume:
        state=torch.load(out/'last.dat',map_location='cpu')
        assert state['mode']==args.mode and state['config']==cfg and state['stats']==stats
        model.load_state_dict(state['state_dict']);opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        for values in opt.state.values():
            for k,v in values.items():
                if torch.is_tensor(v):values[k]=v.to(device)
        start_epoch=state['epoch']+1;best=state['best'];stale=state['stale'];best_epoch=state['best_epoch']
        generator.set_state(state['loader_rng']);random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
    elif (out/'last.dat').exists():
        raise FileExistsError('Use --resume to continue this run')
    metadata=dict(config=cfg,mode=args.mode,stats=stats,initial_state_sha256=initial_hash,
                  parameters=sum(p.numel() for p in model.parameters()),first_order_detached_physics=True,
                  trainer_sha256=sha256_file(__file__),model_source_sha256=sha256_file(Path(__file__).parents[1]/'src/models/learned_pnp.py'))
    (out/'run_meta.json').write_text(json.dumps(metadata,indent=2))
    (out/'effective_config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    writer=SummaryWriter(str(out/'tensorboard'))
    print('RUN_META',json.dumps(metadata),flush=True)
    for epoch in range(start_epoch,tc['epochs']+1):
        model.train();opt.zero_grad(set_to_none=True)
        total=0.;seen=0;started=time.perf_counter()
        for index,sample in enumerate(loader):
            b=to_device(sample,device)
            xs,_=rollout(model,den,obs,b,stats,cfg,args.mode)
            loss=F.l1_loss(xs[-1],b['gt'])
            if not torch.isfinite(loss):raise FloatingPointError(f'loss epoch {epoch} batch {index}')
            window_start=(index//accumulate)*accumulate
            window_size=min(accumulate,len(loader)-window_start)
            (loss/window_size).backward()
            if (index+1)%accumulate==0 or index+1==len(loader):
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),tc['gradient_clip'])
                if not torch.isfinite(norm):raise FloatingPointError('nonfinite parameter gradient')
                opt.step();opt.zero_grad(set_to_none=True)
            total+=float(loss.detach())*b['x0'].size(0);seen+=b['x0'].size(0)
            if (index+1)%100==0 or index+1==len(loader):
                print(f'TRAIN {args.mode} epoch={epoch} views={seen}/{len(tr)} l1={total/seen:.8f} sec={time.perf_counter()-started:.1f}',flush=True)
            del xs,loss
        train_seconds=time.perf_counter()-started
        val=evaluate(model,den,obs,vloader,stats,cfg,args.mode,device)
        score=val['by_head']['all']['final_l1']
        improved=score<best-1e-8
        if improved:best=score;best_epoch=epoch;stale=0
        else:stale+=1
        scheduler.step()
        log=dict(epoch=epoch,mode=args.mode,train_l1=total/seen,valid_l1=score,best=best,best_epoch=best_epoch,
                 stale=stale,train_seconds=train_seconds,validation=val,lr=opt.param_groups[0]['lr'])
        with (out/'epochs.jsonl').open('a') as f:f.write(json.dumps(log)+'\n')
        writer.add_scalar('train/l1',total/seen,epoch)
        for key,value in val['by_head']['all'].items():
            if key!='views':writer.add_scalar('valid/'+key,value,epoch)
        writer.flush()
        payload=dict(**metadata,epoch=epoch,state_dict=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                     best=best,best_epoch=best_epoch,stale=stale,validation=val,loader_rng=generator.get_state(),
                     python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
        save_checkpoint(out/'last.dat',payload)
        if improved:save_checkpoint(out/'best.dat',payload)
        if epoch%5==0:save_checkpoint(out/f'epoch_{epoch:03d}.dat',payload)
        print('EPOCH_DONE',json.dumps(log),flush=True)
        if epoch>=tc['min_epochs'] and stale>=tc['patience']:
            print(f'EARLY_STOP epoch={epoch} best_epoch={best_epoch}',flush=True);break
    writer.close()
    (out/'TRAIN_DONE.json').write_text(json.dumps(dict(last_epoch=epoch,best_epoch=best_epoch,best_l1=best,mode=args.mode),indent=2))
    print('TRAIN_DONE',args.mode,flush=True)


if __name__=='__main__':main()
