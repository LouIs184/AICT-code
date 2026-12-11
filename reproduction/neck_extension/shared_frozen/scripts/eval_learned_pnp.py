#!/usr/bin/env python3
"""Evaluate the validation-selected six-step learned update without tuning."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from train_learned_pnp import (build_parts, evaluate, make_dataset,
                               model_kwargs, LearnedPnPUpdate, seed_all,
                               sha256_file)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--disable-cudnn',action='store_true',help='Use native CUDA convolution if cuDNN rejects an inference plan')
    args=ap.parse_args()
    state=torch.load(args.checkpoint,map_location='cpu')
    cfg=state['config'];mode=state['mode'];stats=state['stats']
    seed_all(cfg['experiment']['seed']);torch.set_num_threads(4)
    if args.disable_cudnn:
        torch.backends.cudnn.enabled=False
    device=torch.device('cuda')
    ds=make_dataset(cfg,'test')
    assert set(ds.heads)=={'19','20'} and len(ds)==1440
    for key in ('nf_log_mean','nf_log_std'):
        assert abs(getattr(ds,key)-stats[key])<1e-9
    assert ds.meta['recovery_checkpoint_sha256']==stats['frozen_sha256']['recovery']
    assert sha256_file(cfg['frozen']['denoiser'])==stats['frozen_sha256']['denoiser']
    loader=DataLoader(ds,batch_size=cfg['training']['micro_batch'],shuffle=False,
                      num_workers=cfg['data']['num_workers'],pin_memory=True)
    model=LearnedPnPUpdate(**model_kwargs(cfg)).to(device)
    model.load_state_dict(state['state_dict'])
    obs,den=build_parts(cfg,device)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    result=evaluate(model,den,obs,loader,stats,cfg,mode,device,save=out/'raw',dataset=ds)
    result.update(mode=mode,checkpoint=str(Path(args.checkpoint).resolve()),
                  inference_batch_size=cfg['training']['micro_batch'],cudnn_enabled=torch.backends.cudnn.enabled,
                  checkpoint_sha256=sha256_file(args.checkpoint),best_epoch=state['epoch'],
                  config=cfg,stats=stats,shape=[720,*ds.shape],dtype='little-endian float32',
                  saved_units='physical absorption post-log / line integral; multiplied by 0.16',
                  prediction_files=['raw/<head>/dose_1e8/final.raw','raw/<head>/dose_1e8/round1.raw'])
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    hashes={str(p.relative_to(out)):sha256_file(p) for p in (out/'raw').rglob('*.raw')}
    (out/'raw_sha256.json').write_text(json.dumps(hashes,indent=2))
    print('EVAL_DONE',json.dumps(result),flush=True)


if __name__=='__main__':main()
