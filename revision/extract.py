"""Frozen ViT-S/14 features for tip simulation. No remote code execution or fine-tuning."""
from pathlib import Path
import hashlib, time, sys, csv,json,zlib
import numpy as np
B=Path(__file__).resolve().parents[1]
W=B/'revision-output'
SRC=B/'results/cache'
if __name__=='__main__':W.mkdir(exist_ok=True)
sys.path.insert(0,str(B/'src'))
from afmq.degrade import noise_sigma,dilate_tip,line_level
def rows():
 with open(B/'extension/evidence/noise/features.csv') as f:
  return list(csv.DictReader(f))
def readscan(name):
 with np.load(SRC/(name[:-4]+'.npz')) as raw:
  return raw['trace'],raw['retrace'],json.loads(str(raw['meta']))
def imagery(name,full=False):
 t,r,meta=readscan(name)
 px=meta['pixel_nm']
 sig=noise_sigma(t,r)
 imgs=[]
 for lev in [0,10,40,5,20]:
  a=t if lev==0 else dilate_tip(t,lev,px)
  a=line_level(a)
  for gain in [0.,.5,1.,1.5]:
   if lev in [10,40] and gain in [0.,1.]:continue
   rng=np.random.default_rng(zlib.crc32((name+str(gain)).encode()))
   img=a+sig*gain*line_level(rng.standard_normal(a.shape))
   # Retain the native lateral resolution without leaking a clean normalization.
   u,v=np.array(img.shape)//2
   z=img[u-70:u+70,v-70:v+70] if not full else img.reshape(250,2,250,2).mean((1,3))[13:-13,13:-13]
   imgs.append(((name,lev,gain),np.clip(.5+(z-z.mean())/(5*z.std()),0,1)))
 return imgs
def main():
 import torch,torch.nn.functional as F
 full='--full' in sys.argv
 torch.set_num_threads(1 if full else 3)
 side=16 if full else 10
 count=side**2+1
 ckpt=Path.home()/'.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth'
 h=hashlib.sha256(ckpt.read_bytes()).hexdigest()
 if h!='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9':raise ValueError('Unexpected DINOv2 checkpoint')
 d=torch.load(ckpt,map_location='cpu',weights_only=True)
 print(h,torch.__version__,flush=True)
 def layer(x,n):return F.linear(x,d[n+'.weight'],d[n+'.bias'])
 def norm(x,n):return F.layer_norm(x,(384,),d[n+'.weight'],d[n+'.bias'],eps=1e-6)
 pe=d['pos_embed']
 pos=F.interpolate(pe[:,1:].reshape(1,37,37,384).permute(0,3,1,2),size=(side,side),mode='bicubic',align_corners=False).flatten(2).transpose(1,2)
 pos=torch.cat([pe[:,:1],pos],1)
 @torch.inference_mode()
 def embed(x):
  x=torch.tensor(x,dtype=torch.float32).unsqueeze(1)
  x=(x-torch.tensor([.485,.456,.406]).view(1,3,1,1))/torch.tensor([.229,.224,.225]).view(1,3,1,1)
  b=len(x)
  y=F.conv2d(x,d['patch_embed.proj.weight'],d['patch_embed.proj.bias'],stride=14).flatten(2).transpose(1,2)
  y=torch.cat([d['cls_token'].expand(b,-1,-1),y],1)+pos
  feats=[]
  for i in range(12):
   n='blocks.'+str(i)+'.'
   q,k,v=layer(norm(y,n+'norm1'),n+'attn.qkv').reshape(b,count,3,6,64).permute(2,0,3,1,4)
   z=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,count,384)
   y=y+layer(z,n+'attn.proj')*d[n+'ls1.gamma']
   y=y+layer(F.gelu(layer(norm(y,n+'norm2'),n+'mlp.fc1')),n+'mlp.fc2')*d[n+'ls2.gamma']
   if i in [2,11]:
    u=norm(y,'norm')
    feats.extend([u[:,0],u[:,1:].mean(1),u[:,1:].std(1)])
  return torch.cat(feats,1).numpy()
 data=rows()
 t0=time.time()
 for i,name in enumerate(dict.fromkeys(q['file'] for q in data)):
  path=W/(name[:-4]+('-full.npz' if full else '-vit.npz'))
  if path.exists():continue
  block=imagery(name,full)
  lookup=[(q['file'],int(q['radius']),float(q['noise'])) for q in data if q['file']==name]
  assert [a for a,_ in block]==lookup
  X=embed(np.array([b for _,b in block]));assert np.isfinite(X).all()
  np.savez(path,sha256=h,X=X)
  print(i,name,X.shape,round(time.time()-t0,2),flush=True)
if __name__=='__main__':main()
