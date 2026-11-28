import os,json,hashlib
from pathlib import Path
import numpy as np
EXP=Path(os.environ['TOKEN_REF_EXP']);CFG=json.loads((EXP/'config.json').read_text());D=Path(CFG['data_source'])
def atomic_dump(path,row):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(row,indent=2,default=lambda x:x.tolist()));t.replace(p)
def prepare_position(pos):
 import faiss
 folder=EXP/'labels/sentence';folder.mkdir(parents=True,exist_ok=True)
 meta=folder/f'pos{pos:02d}.json';target=folder/f'pos{pos:02d}.npy'
 if meta.exists():
  d=json.loads(meta.read_text());assert d['position']==pos and d['vocabulary']==CFG['vocabulary'];return
 x=np.load(D/'data_train.npy',mmap_mode='r');f=np.load(D/'tokenfeat_train.npy',mmap_mode='r')
 t=x[:,pos-1];valid=np.flatnonzero((t>=0)&(t<CFG['vocabulary'])&(t!=CFG['pad_id']))
 assert len(valid)>0
 k=min(CFG['position_clusters'],len(valid));rng=np.random.default_rng(CFG['seed']+pos)
 sample=rng.choice(valid,size=min(len(valid),k*256),replace=False)
 feats=np.ascontiguousarray(f[sample,pos-1,:],dtype=np.float32);assert np.isfinite(feats).all()
 km=faiss.Clustering(feats.shape[1],k);km.niter=25;km.nredo=1;km.seed=CFG['seed']+pos
 index=faiss.IndexFlatL2(feats.shape[1]);km.train(feats,index)
 centroids=faiss.vector_float_to_array(km.centroids).reshape(k,-1);index=faiss.IndexFlatL2(feats.shape[1]);index.add(centroids)
 labels=np.lib.format.open_memmap(str(target)+'.tmp.npy',mode='w+',dtype=np.int32,shape=(len(x),));labels[:]=-1
 for start in range(0,len(valid),16384):
  ids=valid[start:start+16384];z=np.ascontiguousarray(f[ids,pos-1,:],dtype=np.float32)
  assert np.isfinite(z).all();_,y=index.search(z,1);labels[ids]=y[:,0]
 labels.flush();counts=np.bincount(labels[valid],minlength=k);assert int(counts.sum())==len(valid)
 del labels
 Path(str(target)+'.tmp.npy').replace(target)
 np.save(folder/f'pos{pos:02d}_centroids.npy',centroids)
 atomic_dump(meta,{'position':pos,'counts':counts.tolist(),'real_training_tokens':len(valid),'vocabulary':CFG['vocabulary'],'teacher':'codefuse-ai/F2LLM-4B','centroid_fit_rows':len(sample),'full_training_assignment':True})
def position_meta(arm,pos):return json.loads((EXP/'labels'/arm/f'pos{pos:02d}.json').read_text())
def position_inputs(arm,pos,cid):
 labels=np.load(EXP/'labels'/arm/f'pos{pos:02d}.npy',mmap_mode='r');idx=np.flatnonzero(labels==cid)
 tokens=np.load(D/'data_train.npy',mmap_mode='r');features=np.load(D/'tokenfeat_train.npy',mmap_mode='r')
 return np.ascontiguousarray(tokens[idx,pos-1:pos],dtype=np.int32),np.ascontiguousarray(features[idx,pos-1,:],dtype=np.float32)
def split_size(arm,split):return len(np.load(EXP/'data'/arm/f'{split}_lengths.npy',mmap_mode='r'))
def open_position_output(arm,pos,split,h):
 folder=EXP/'evidence'/arm/f'pos{pos:02d}';folder.mkdir(parents=True,exist_ok=True)
 return np.lib.format.open_memmap(folder/f'{split}.npy',mode='w+',dtype=np.float32,shape=(split_size(arm,split),h))
def token_block(arm,pos,split,start,stop):
 x=np.load(EXP/'data'/arm/f'{split}_tokens.npy',mmap_mode='r')[int(start):int(stop),pos-1];valid=np.flatnonzero(x>=0)
 return valid.astype(np.int64)+1,np.ascontiguousarray(x[valid,None],dtype=np.int32)
def save_position_block(out,start,stop,valid,ll):
 block=np.zeros((int(stop)-int(start),out.shape[1]),dtype=np.float32);block[np.asarray(valid,dtype=np.int64)-1]=np.asarray(ll,dtype=np.float32);out[int(start):int(stop)]=block
def flush(out):out.flush()
class Evidence:
 def __init__(self,arm):
  self.arrays={s:[] for s in ['train','dev','test']};self.priors=[];self.p=50
  for pos in range(1,51):
   folder=EXP/'evidence'/arm/f'pos{pos:02d}';assert (folder/'READY').exists()
   d=json.loads((folder/'manifest.json').read_text());prior=np.array(d['head_priors']);self.priors.append(prior/prior.sum())
   for s in self.arrays:self.arrays[s].append(np.load(folder/f'{s}.npy',mmap_mode='r'))
  self.hp=np.array([a.shape[1] for a in self.arrays['train']],dtype=np.int64);self.hmax=int(self.hp.max())
 def n(self,split):return split_size('sentence',split)
 def block(self,split,start,stop):
  out=np.zeros((int(stop)-int(start),50,self.hmax),dtype=np.float32)
  for p,a in enumerate(self.arrays[split]):out[:,p,:a.shape[1]]=a[int(start):int(stop)]
  return out
 def initial_probabilities(self,seed,h):
  rng=np.random.default_rng(int(seed));idx=rng.choice(self.n('train'),int(h),replace=False);result=[]
  for p,a in enumerate(self.arrays['train']):
   prior=self.priors[p];z=np.asarray(a[idx],dtype=np.float64)+np.log(np.maximum(prior,1e-12));z-=z.max(1,keepdims=True);post=np.exp(z);post/=post.sum(1,keepdims=True)
   q=0.5*post+0.5*prior[None,:];q*=rng.uniform(0.99,1.01,size=q.shape);q/=q.sum(1,keepdims=True);result.append(q.astype(np.float32))
  return result,idx.tolist()
def smoke_features():return np.ascontiguousarray(np.load(D/'tokenfeat_train.npy',mmap_mode='r')[:64,0,:],dtype=np.float32)
