import os,sys,json,time,argparse,random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data.correction_reader import CorrectionReader
from src.models.operator_correction import CorrectionUNet2d
from src.models.blocks import ConvBnRelu2d
class Views(Dataset):
 def __init__(self,split,mode):
  self.mode=mode; self.ds=CorrectionReader('varNF_list/'+split+'_varNF_views.txt','cache/varNF_correction/'+split,crop_rows=122,crop_cols=2,heads_json='Options/varNF_heads.json');self.maps={}
 def __len__(self):return len(self.ds)
 def __getitem__(self,i):
  b=self.ds[i];path=self.ds.rows[i][1];v=self.ds.rows[i][2]
  if path not in self.maps:self.maps[path]=np.memmap(path,dtype='<f4',mode='r').reshape(-1,500,500)
  a=self.maps[path]; ids=[min(max(v+j,0),len(a)-1) for j in [-2,-1,0,1,2]]
  if self.mode=='repeat':ids=[v]*5
  if self.mode=='shuffle':ids=[(v+137)%len(a),(v+271)%len(a),v,(v+409)%len(a),(v+547)%len(a)]
  b['context']=torch.from_numpy(np.array(a[ids,122:-122,2:-2]/.16,dtype=np.float32));return b
class Net(CorrectionUNet2d):
 def __init__(self):
  super().__init__(scale_mode='none'); self.begin=ConvBnRelu2d(7,16,kernel_size=3,is_bn=False)
 def forward(self,x,p,nf,context):
  m=((nf.reshape(-1,1,1,1).log()-self.nf_log_mean)/self.nf_log_std).expand(-1,1,*x.shape[-2:]);r=self._net(torch.cat([context,p,m],1));return p+r
@torch.no_grad()
def evaluate(net,loader,dev):
 net.eval();s={}
 for b in loader:
  x,p,y,n,c=[b[k].to(dev) for k in ['x','p_low','p_ref','nf','context']];out=net(x,p,n,c)
  for j,h in enumerate(b['head']):
   z=s.setdefault(h,[0,0.,0.,0.]);z[0]+=1;z[1]+=float((p[j]-y[j]).square().mean());z[2]+=float((out[j]-y[j]).square().mean());z[3]+=float((out[j]-y[j]).abs().mean())
 return {h:{'n':z[0],'rms0':(z[1]/z[0])**.5,'rms1':(z[2]/z[0])**.5,'ratio':(z[2]/z[1])**.5,'l1':z[3]/z[0]} for h,z in s.items()}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['real','repeat','shuffle'],required=True);ap.add_argument('--epochs',type=int,default=30);args=ap.parse_args()
 torch.set_num_threads(4);random.seed(1234);np.random.seed(1234);torch.manual_seed(1234);dev='cuda';out=Path('runs/MultiAngleForward25_'+args.mode);out.mkdir(parents=True,exist_ok=True)
 tr=Views('train',args.mode);va=Views('valid',args.mode);tl=DataLoader(tr,batch_size=8,shuffle=True,num_workers=4,pin_memory=True);vl=DataLoader(va,batch_size=8,num_workers=4)
 net=Net().to(dev);logs=np.log(tr.ds.nfs);net.set_nf_stats(logs.mean(),logs.std());opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-4);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs);best=1e9
 config={'mode':args.mode,'seed':1234,'epochs':args.epochs,'train':len(tr),'valid':len(va),'target':'clean proj_pbi.raw','crop':[256,496],'normalization':.16,'offsets':[-2,-1,0,1,2],'boundary':'clamp, no wrap','note':'diagnostic GT absorption inputs, no reconstruction output'};(out/'config.json').write_text(json.dumps(config,indent=2))
 print('START',config,'parameters',sum(p.numel() for p in net.parameters()),flush=True)
 for ep in range(args.epochs):
  net.train();total=0.;start=time.time()
  for step,b in enumerate(tl):
   x,p,y,n,c=[b[k].to(dev) for k in ['x','p_low','p_ref','nf','context']];opt.zero_grad();pred=net(x,p,n,c);loss=(pred-y).abs().mean();loss.backward();opt.step();total+=loss.item()*len(x)
   if step%100==0:print('step',ep+1,step,float(loss),flush=True)
  stats=evaluate(net,vl,dev);score=np.mean([z['ratio'] for z in stats.values()]);row={'epoch':ep+1,'train_l1':total/len(tr),'valid':stats,'mean_ratio':float(score),'seconds':time.time()-start};print(json.dumps(row),flush=True)
  with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  if score<best:
   best=score;torch.save({'state_dict':net.state_dict(),'config':config,'metrics':row},out/'best.pt')
  sch.step()
 torch.save({'state_dict':net.state_dict(),'config':config},out/'last.pt');print('ALL_DONE',flush=True)
if __name__=='__main__':main()
