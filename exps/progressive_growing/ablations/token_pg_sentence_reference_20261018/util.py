import hashlib
import json
import os
from pathlib import Path
import numpy as np

EXP=Path(os.environ.get('TOKEN_REF_EXP',Path(__file__).resolve().parent))
CFG=json.loads((EXP/'config.json').read_text())
ARMS=CFG['arms']
SPLITS=['train','dev','test']


def atomic_json(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    def encoder(value):
        if hasattr(value,'tolist'):return value.tolist()
        if isinstance(value,Path):return str(value)
        raise TypeError(f'Unsupported JSON type: {type(value)}')
    temp.write_text(json.dumps(obj,indent=2,default=encoder));temp.replace(path)


def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def chunks(n, size):
    for i in range(0,n,size):yield i,min(n,i+size)


def segment_lengths(n, ends, arm, seed, max_sentence=50):
    if arm=='chunk32':return [min(32,n-i) for i in range(0,n,32)]
    last=0;lengths=[]
    for end in sorted(set([int(x) for x in ends if 0<int(x)<=n]+[n])):
        count=end-last
        while count>max_sentence:
            lengths.append(max_sentence);count-=max_sentence
        if count:lengths.append(count)
        last=end
    assert sum(lengths)==n and min(lengths)>0 and max(lengths)<=max_sentence
    if arm=='length_control':
        lengths=np.random.default_rng(seed).permutation(lengths).tolist()
    return lengths


def allocate_groups(counts, budget):
    counts=np.asarray(counts,dtype=np.int64)
    active=np.flatnonzero(counts)
    assert len(active)<=budget<=counts.sum()
    out=np.zeros(len(counts),dtype=np.int64);out[active]=1
    remaining=budget-len(active)
    quotas=remaining*counts.astype(np.float64)/counts.sum()
    extra=np.minimum(np.floor(quotas).astype(np.int64),counts-out)
    out+=extra
    left=budget-int(out.sum())
    order=np.lexsort((np.arange(len(counts)),-(quotas-extra)))
    while left:
        for p in order:
            if counts[p]>out[p]:
                out[p]+=1;left-=1
                if not left:break
    assert out.sum()==budget and (out<=counts).all()
    return out.tolist()


def task_spec(task_id):
    return ARMS[int(task_id)//50],int(task_id)%50


def verify_split(arm, split):
    d=EXP/'data'/arm
    x=np.load(d/f'{split}_tokens.npy',mmap_mode='r')
    lengths=np.load(d/f'{split}_lengths.npy',mmap_mode='r')
    ids=np.load(d/f'{split}_docids.npy',mmap_mode='r')
    h=hashlib.sha256();nt=0
    for i,j in chunks(len(x),8192):
        block=np.asarray(x[i:j]);valid=block>=0
        assert np.array_equal(valid.sum(1),lengths[i:j])
        h.update(np.ascontiguousarray(block[valid],dtype=np.int32).tobytes());nt+=int(valid.sum())
    return {'n_sequences':len(x),'n_tokens':nt,'token_stream_sha256':h.hexdigest(),
        'tokens_file_sha256':sha_file(d/f'{split}_tokens.npy'),
        'lengths_sha256':sha_file(d/f'{split}_lengths.npy'),'docids_sha256':sha_file(d/f'{split}_docids.npy'),
        'n_documents':int(len(np.unique(ids))),'max_positions':x.shape[1]}
