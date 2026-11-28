"""Small Python I/O boundary for Julia; preserves mmap and original integer IDs."""
import json
from pathlib import Path
import numpy as np
from util import EXP, CFG


def config():return CFG


def position_inputs(arm,pos,cid):
    # pos is one-based; cid is zero-based.
    labels=np.load(EXP/'labels'/arm/f'pos{pos:02d}.npy',mmap_mode='r')
    idx=np.flatnonzero(labels==cid)
    tokens=np.load(EXP/'data'/arm/'train_tokens.npy',mmap_mode='r')
    features=np.load(EXP/'features'/arm/f'pos{pos:02d}.npy',mmap_mode='r')
    return (np.ascontiguousarray(tokens[idx,pos-1:pos],dtype=np.int32),
            np.ascontiguousarray(features[idx],dtype=np.float32))


def position_meta(arm,pos):return json.loads((EXP/'labels'/arm/f'pos{pos:02d}.json').read_text())


def open_position_output(arm,pos,split,h):
    n=np.load(EXP/'data'/arm/f'{split}_tokens.npy',mmap_mode='r').shape[0]
    folder=EXP/'evidence'/arm/f'pos{pos:02d}';folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{split}.npy'
    return np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(n,h))


def token_block(arm,pos,split,start,stop):
    x=np.load(EXP/'data'/arm/f'{split}_tokens.npy',mmap_mode='r')[int(start):int(stop),pos-1]
    valid=np.flatnonzero(x>=0)
    return valid.astype(np.int64)+1,np.ascontiguousarray(x[valid,None],dtype=np.int32)


def save_position_block(out,start,stop,valid,ll):
    # Julia supplies one-based valid indices and a matrix with one column/head.
    block=np.zeros((int(stop)-int(start),out.shape[1]),dtype=np.float32)
    block[np.asarray(valid,dtype=np.int64)-1]=np.asarray(ll,dtype=np.float32)
    out[int(start):int(stop)]=block


def flush(out):out.flush()


def split_size(arm,split):return int(np.load(EXP/'data'/arm/f'{split}_lengths.npy',mmap_mode='r').shape[0])


class Evidence:
    def __init__(self,arm):
        self.arm=arm
        self.arrays={s:[] for s in ['train','dev','test']}
        self.lengths={s:np.load(EXP/'data'/arm/f'{s}_lengths.npy',mmap_mode='r') for s in self.arrays}
        self.docs={s:np.load(EXP/'data'/arm/f'{s}_docids.npy',mmap_mode='r') for s in self.arrays}
        self.tokens={s:np.load(EXP/'data'/arm/f'{s}_tokens.npy',mmap_mode='r') for s in self.arrays}
        self.p=self.tokens['train'].shape[1]
        self.priors=[]
        for pos in range(1,self.p+1):
            folder=EXP/'evidence'/arm/f'pos{pos:02d}'
            assert (folder/'READY').exists(),f'Incomplete evidence: {folder}'
            meta=json.loads((folder/'manifest.json').read_text())
            prior=np.asarray(meta['head_priors'],dtype=np.float64)
            self.priors.append(prior/prior.sum())
            for s in self.arrays:self.arrays[s].append(np.load(folder/f'{s}.npy',mmap_mode='r'))
        self.hp=np.array([a.shape[1] for a in self.arrays['train']],dtype=np.int64)
        self.hmax=int(self.hp.max())
        counts=np.load(EXP/'data/train_unigram_counts.npy').astype(np.float64)
        self.unigram=(counts+CFG['backoff_alpha_total']/len(counts))/(counts.sum()+CFG['backoff_alpha_total'])
        assert np.isfinite(self.unigram).all() and (self.unigram>0).all()

    def n(self,split):return len(self.lengths[split])

    def block(self,split,start,stop):
        start,stop=int(start),int(stop)
        out=np.zeros((stop-start,self.p,self.hmax),dtype=np.float32)
        for p,a in enumerate(self.arrays[split]):out[:,p,:a.shape[1]]=a[start:stop]
        return out

    def indices(self,split,indices):
        ids=np.asarray(indices,dtype=np.int64)
        out=np.zeros((len(ids),self.p,self.hmax),dtype=np.float32)
        for p,a in enumerate(self.arrays[split]):out[:,p,:a.shape[1]]=a[ids]
        return out

    def initial_probabilities(self,seed,h):
        rng=np.random.default_rng(int(seed))
        longest=np.flatnonzero(self.lengths['train']==self.p)
        if not len(longest):longest=np.arange(self.n('train'))
        prototypes=rng.choice(longest,size=int(h),replace=len(longest)<h)
        result=[]
        for pos,a in enumerate(self.arrays['train']):
            prior=self.priors[pos]
            z=np.asarray(a[prototypes],dtype=np.float64)+np.log(np.maximum(prior,1e-12))
            z-=z.max(1,keepdims=True);post=np.exp(z);post/=post.sum(1,keepdims=True)
            probs=0.5*post+0.5*prior[None,:]
            probs*=rng.uniform(0.99,1.01,size=probs.shape)
            probs/=probs.sum(1,keepdims=True)
            result.append(probs.astype(np.float32))
        return result,prototypes.tolist()

    def backoff_ll(self,split,start,stop):
        x=np.asarray(self.tokens[split][int(start):int(stop)])
        valid=x>=0
        lp=np.zeros(x.shape,dtype=np.float64);lp[valid]=np.log(self.unigram[x[valid]])
        return lp.sum(1)


def atomic_dump(path,row):
    from util import atomic_json
    atomic_json(path,row)


def summarize_ll(ll,nt):
    import math
    from decimal import Decimal,localcontext
    total=math.fsum(np.asarray(ll,dtype=np.float64).tolist())
    result={'n_sequences':len(ll),'n_tokens':int(nt),'sum_loglikelihood':total,
        'bpt':-total/(math.log(2)*nt),'ppl':math.exp(-total/nt)}
    with localcontext() as ctx:
        ctx.prec=50
        check=-Decimal.from_float(total)/(Decimal(2).ln()*Decimal(int(nt)))
    assert abs(float(check)-result['bpt'])<1e-10
    return result


def finalize_scores(arm,selected):
    from util import atomic_json
    folder=EXP/'results'/arm
    evidence=Evidence(arm)
    devraw=np.load(folder/'dev_raw.npy')
    devbg=np.load(folder/'dev_backoff.npy')
    trace=[];eps=0;best=float('inf')
    def mix(raw,bg,e):
        if e==0:return raw.copy()
        if e==1:return bg.copy()
        return np.logaddexp(np.log1p(-e)+raw,np.log(e)+bg)
    for e in CFG['backoff_mixture_grid']:
        ll=mix(devraw,devbg,e)
        metric=summarize_ll(ll,CFG['budgets']['dev'])
        trace.append({'epsilon':e,'dev_bpt':metric['bpt']})
        if metric['bpt']<best-1e-8:best=metric['bpt'];eps=e
    result={'arm':arm,'selected_candidate':selected,'backoff_epsilon':eps,'calibration_trace':trace,
        'scope':'exact token model conditional on supplied segmentation/observation length; no generative probability for boundaries or document lengths',
        'splits':{},'native_token_ids':True,'all_position_models_used':True}
    for split in ['train','dev','test']:
        raw=np.load(folder/f'{split}_raw.npy');bg=np.load(folder/f'{split}_backoff.npy')
        assert np.isfinite(raw).all() and np.isfinite(bg).all()
        combined=mix(raw,bg,eps)
        nt=CFG['budgets'][split]
        result['splits'][split]={'raw':summarize_ll(raw,nt),'calibrated':summarize_ll(combined,nt),'unigram':summarize_ll(bg,nt)}
        if split=='test':
            docids=np.asarray(evidence.docs[split]);lengths=np.asarray(evidence.lengths[split])
            ids,inv=np.unique(docids,return_inverse=True)
            counts=np.bincount(inv,weights=lengths).astype(np.int64)
            expected_ids=np.load(EXP/'data/test_document_ids.npy');expected_tokens=np.load(EXP/'data/test_document_tokens.npy')
            assert np.array_equal(ids,expected_ids) and np.array_equal(counts,expected_tokens)
            np.save(folder/'test_doc_ids.npy',ids);np.save(folder/'test_doc_tokens.npy',counts)
            for name,ll in [('raw',raw),('calibrated',combined),('unigram',bg)]:
                np.save(folder/f'test_doc_{name}.npy',np.bincount(inv,weights=ll))
    atomic_json(folder/'final.json',result)
    return result


def raw_token_block(arm,split,start,stop):
    x=np.load(EXP/'data'/arm/f'{split}_tokens.npy',mmap_mode='r')
    return np.array(x[int(start):int(stop)],dtype=np.int32,order="C",copy=True)
