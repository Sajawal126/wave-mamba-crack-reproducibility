"""Structure-Preserving WaveMamba: controlled architecture screening.
B0: spatial SSM+BCE/Dice; B1: B0+soft-clDice; B2: B1+4-band Haar high-res path;
B3: B2+global-guided high-res refinement.
No official VMamba claim: reference four-direction selective scan.
"""
import argparse,csv,io,json,math,random,time,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision.models import resnet18

def seed_all(k):
 random.seed(k);np.random.seed(k);torch.manual_seed(k)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(k)
class Data(Dataset):
 def __init__(self,root,split,size):
  self.zip=Path(root)/(split+'crop.zip');self.size=size;self.handle=None
  self.pairs=[l.split() for l in (Path(root)/(split+'.txt')).read_text(encoding='utf-8-sig').splitlines() if l.strip()]
  assert all(len(p)==2 for p in self.pairs)
 def __len__(self):return len(self.pairs)
 def __getitem__(self,i):
  if self.handle is None:self.handle=zipfile.ZipFile(self.zip)
  a,b=self.pairs[i]
  with self.handle.open(a) as f:im=Image.open(io.BytesIO(f.read())).convert('RGB')
  with self.handle.open(b) as f:mask=Image.open(io.BytesIO(f.read())).convert('L')
  if im.size!=mask.size:raise ValueError('Pair dimension mismatch')
  im=im.resize((self.size,self.size),Image.Resampling.BILINEAR)
  mask=mask.resize((self.size,self.size),Image.Resampling.NEAREST)
  x=torch.from_numpy(np.array(im,copy=True).transpose(2,0,1)).float()/255
  y=torch.from_numpy((np.array(mask,copy=True)>127).astype(np.float32))[None]
  return x,y

def haar4(x):
 a,b,c,d=x[...,::2,::2],x[...,::2,1::2],x[...,1::2,::2],x[...,1::2,1::2]
 return torch.cat(((a+b+c+d)/2,(a-b+c-d)/2,(a+b-c-d)/2,(a-b-c+d)/2),1)

class Scan(nn.Module):
 def __init__(self,ch=24,n=4):
  super().__init__()
  self.dt=nn.Linear(ch,ch);self.bp=nn.Linear(ch,n);self.cp=nn.Linear(ch,n)
  self.alog=nn.Parameter(torch.log(torch.arange(1,n+1.).repeat(ch,1)))
  self.D=nn.Parameter(torch.ones(ch));self.bias=nn.Parameter(torch.full((ch,),-2.))
  self.out=nn.Conv2d(ch,ch,1)
 def forward(self,x):
  batch,ch,h,w=x.shape;A=-torch.exp(self.alog);outs=[]
  for inp,rev,trans in ((x,False,False),(x,True,False),(x.transpose(2,3),False,True),(x.transpose(2,3),True,True)):
   u=inp.flatten(2).transpose(1,2)
   if rev:u=u.flip(1)
   dt=F.softplus(self.dt(u)+self.bias)
   B=self.bp(u);C=self.cp(u);state=u.new_zeros(batch,ch,A.size(-1));steps=[]
   for i in range(u.size(1)):
    t=dt[:,i,:,None]
    state=torch.exp(t*A)*state+t*u[:,i,:,None]*B[:,i,None,:]
    steps.append((state*C[:,i,None,:]).sum(-1)+self.D*u[:,i])
   out=torch.stack(steps,1)
   if rev:out=out.flip(1)
   hh,ww=(w,h) if trans else (h,w)
   out=out.transpose(1,2).reshape(batch,ch,hh,ww)
   if trans:out=out.transpose(2,3)
   outs.append(out)
  return self.out(torch.stack(outs).mean(0))

class Net(nn.Module):
 def __init__(self,variant):
  super().__init__();self.variant=variant
  assert variant in ('B0','B1','B2','B3')
  enc=resnet18(weights=None)
  self.stem=nn.Sequential(enc.conv1,enc.bn1,enc.relu,enc.maxpool)
  self.l1=enc.layer1;self.l2=enc.layer2;self.l3=enc.layer3
  self.proj=nn.Conv2d(256,24,1);self.ssm=Scan()
  self.detail=nn.Sequential(nn.Conv2d(12,32,3,padding=1),nn.BatchNorm2d(32),nn.GELU(),
                            nn.Conv2d(32,32,3,padding=1),nn.GELU())
  self.detail_to_skip=nn.Conv2d(32,128,1,bias=False)
  self.global_to_detail=nn.Conv2d(24,32,1,bias=False)
  self.refine=nn.Sequential(nn.Conv2d(32+32,32,3,padding=1),nn.GELU(),
                            nn.Conv2d(32,32,1))
  self.refine_out=nn.Conv2d(32,128,1,bias=False)
  self.decoder=nn.Sequential(nn.Conv2d(152,80,3,padding=1),nn.BatchNorm2d(80),nn.GELU(),
                             nn.Conv2d(80,32,3,padding=1),nn.GELU(),nn.Conv2d(32,1,1))
 def forward(self,x,disable_detail=False,disable_refine=False):
  h,w=x.shape[-2:]
  if h%32 or w%32:raise ValueError('Size must be multiple of 32')
  a=self.l1(self.stem(x));b=self.l2(a);c=self.l3(b)
  z=self.proj(c);z=z+self.ssm(z)
  if self.variant in ('B2','B3') and not disable_detail:
   wave=self.detail(haar4(x)) # input/2; preserve shallow high-frequency map
   wave=F.interpolate(wave,size=b.shape[-2:],mode='bilinear',align_corners=False)
   b=b+self.detail_to_skip(wave)
   if self.variant=='B3' and not disable_refine:
    g=F.interpolate(self.global_to_detail(z),size=wave.shape[-2:],mode='bilinear',align_corners=False)
    conditioned=self.refine(torch.cat((wave,g),1))
    b=b+self.refine_out(conditioned)
  up=F.interpolate(z,size=b.shape[-2:],mode='bilinear',align_corners=False)
  return F.interpolate(self.decoder(torch.cat((up,b),1)),size=(h,w),mode='bilinear',align_corners=False)

def soft_erode(x):
 return torch.minimum(-F.max_pool2d(-x,(3,1),stride=1,padding=(1,0)), -F.max_pool2d(-x,(1,3),stride=1,padding=(0,1)))
def soft_dilate(x):return F.max_pool2d(x,3,stride=1,padding=1)
def soft_skel(x,iters=10):
 result=F.relu(x-soft_dilate(soft_erode(x)))
 for _ in range(iters-1):
  x=soft_erode(x)
  delta=F.relu(x-soft_dilate(soft_erode(x)))
  result=result+F.relu(delta-result*delta)
 return result
def cldice_loss(prob,target,iters=10,eps=1e-6):
 skp=soft_skel(prob,iters);skg=soft_skel(target,iters)
 tprec=(skp*target).sum((1,2,3)).add(eps)/(skp.sum((1,2,3))+eps)
 tsens=(skg*prob).sum((1,2,3)).add(eps)/(skg.sum((1,2,3))+eps)
 return (1-(2*tprec*tsens+eps)/(tprec+tsens+eps)).mean()
def objective(logits,y,topology):
 prob=torch.sigmoid(logits)
 bce=F.binary_cross_entropy_with_logits(logits,y)
 dice=1-(2*(prob*y).sum((1,2,3))+1)/((prob+y).sum((1,2,3))+1)
 loss=bce+dice.mean()
 if topology:loss=loss+.2*cldice_loss(prob,y)
 return loss
@torch.no_grad()
def evaluate(m,loader,device,ablate=None):
 m.eval();c={k:0 for k in ('TP','FP','TN','FN')}
 for x,y in loader:
  x=x.to(device);y=y.to(device)
  kw={} if ablate is None else ({'disable_detail':True} if ablate=='detail' else {'disable_refine':True})
  p=torch.sigmoid(m(x,**kw))>=.5;gt=y>.5
  c['TP']+=int((p&gt).sum());c['FP']+=int((p&~gt).sum())
  c['TN']+=int((~p&~gt).sum());c['FN']+=int((~p&gt).sum())
 t,f,n,miss=(c[k] for k in ('TP','FP','TN','FN'))
 div=lambda a,b: a/b if b else float('nan')
 ci=div(t,t+f+miss);bi=div(n,n+f+miss)
 return {'crack_iou':ci,'miou_2class':(ci+bi)/2,'dice_f1':div(2*t,2*t+f+miss),
         'precision':div(t,t+f),'recall':div(t,t+miss),**c}

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--data',default=r'E:\yolo26\CRACK500')
 ap.add_argument('--out',default=r'E:\yolo26\WaveMamba_Structure_Runs')
 ap.add_argument('--variant',choices=['B0','B1','B2','B3'],default='B3')
 ap.add_argument('--size',type=int,default=256)
 ap.add_argument('--batch',type=int,default=2)
 ap.add_argument('--epochs',type=int,default=16)
 ap.add_argument('--lr',type=float,default=.0003)
 ap.add_argument('--seed',type=int,default=42)
 ap.add_argument('--smoke',action='store_true')
 args=ap.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
 seed_all(args.seed);device='cuda'
 tr=Data(args.data,'train',args.size);va=Data(args.data,'val',args.size)
 m=Net(args.variant).to(device)
 if args.smoke:
  x,y=tr[0];loss=objective(m(x[None].cuda()),y[None].cuda(),args.variant!='B0')
  loss.backward()
  assert torch.isfinite(loss).item()
  print('PASS',args.variant,'CUDA+CRACK500 forward/backward',args.size,'loss',float(loss),flush=True)
  return
 out=Path(args.out)/(args.variant+'_seed'+str(args.seed))
 out.mkdir(parents=True,exist_ok=True)
 cfg=out/'configuration.json';settings=vars(args)
 if cfg.exists():
  old=json.loads(cfg.read_text())
  for key in ('variant','size','batch','lr','seed','data'):
   if old[key]!=settings[key]:raise RuntimeError('Configuration mismatch: '+key)
 else:cfg.write_text(json.dumps(settings,indent=2))
 optim=torch.optim.AdamW(m.parameters(),lr=args.lr,weight_decay=.01)
 latest=out/'latest.pt';best=-1;start=0
 if latest.exists():
  state=torch.load(latest,map_location='cpu',weights_only=True)
  m.load_state_dict(state['model']);optim.load_state_dict(state['optimizer'])
  start=state['epoch'];best=state['best']
  print('Resuming',start,flush=True)
 train=DataLoader(tr,batch_size=args.batch,shuffle=True,num_workers=0,pin_memory=True)
 val=DataLoader(va,batch_size=args.batch,shuffle=False,num_workers=0,pin_memory=True)
 print('START',args.variant,'train',len(tr),'val',len(va),'test UNTOUCHED',flush=True)
 for epoch in range(start,args.epochs):
  m.train();total=0
  for j,(x,y) in enumerate(train):
   x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True)
   optim.zero_grad(set_to_none=True)
   loss=objective(m(x),y,args.variant!='B0')
   if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);optim.step()
   total+=float(loss.detach())
   if j%150==0:print('epoch',epoch+1,'batch',j,'loss',round(float(loss.detach()),5),flush=True)
  score=evaluate(m,val,device)
  record={'epoch':epoch+1,'train_loss':total/len(train),'validation':score}
  with (out/'history.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
  print('VALIDATION',json.dumps(record),flush=True)
  if math.isfinite(score['crack_iou']) and score['crack_iou']>best:
   best=score['crack_iou'];torch.save(m.state_dict(),out/'best_val.pth')
  torch.save({'epoch':epoch+1,'model':m.state_dict(),'optimizer':optim.state_dict(),'best':best},latest)
 print('DONE',args.variant,'best IoU',best,flush=True)
if __name__=='__main__':main()
