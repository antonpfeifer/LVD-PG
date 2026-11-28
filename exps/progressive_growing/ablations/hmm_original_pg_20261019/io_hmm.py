"""Data and verified PyTorch HMM boundary for the reused Julia PG engine."""
from decimal import Decimal,localcontext
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'lvd_original_reproduction_20261018'
DATA=SOURCE/'data'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump(path,row):
    path=Path(path)
    temporary=path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def input_identity():
    spec=json.loads((DATA/'manifest.json').read_text())
    identity={'manifest':spec,'streams':{},'features':[]}
    for split in ('train','valid'):
        digest=sha(DATA/f'{split}.npy')
        if digest!=spec['splits'][split]['sha256_ids']:raise ValueError('Changed word stream')
        identity['streams'][split]=digest
    for t in range(32):
        feature=DATA/f'features_pos{t:02}.npy'
        x=np.load(feature,mmap_mode='r')
        if x.shape!=(spec['splits']['train']['windows'],768) or x.dtype!=np.float16:
            raise ValueError('Wrong cached suffix annotation')
        if not (DATA/f'features_pos{t:02}.complete').exists():raise ValueError('Incomplete suffix features')
        identity['features'].append({'path':str(feature),'size':feature.stat().st_size,'mtime_ns':feature.stat().st_mtime_ns})
    identity['labels_h128_sha256']=sha(DATA/'labels_h128.npy')
    identity['baseline_sha256']=sha(SOURCE/'results/lvd_h128_seed20261018/resume.pt')
    return identity


def baseline():
    # Imported lazily: production PG uses Julia CUDA, never a second GPU context
    # for the Python checkpoint reader/reference calculations.
    import torch
    torch.set_num_threads(4)
    saved=torch.load(SOURCE/'results/lvd_h128_seed20261018/resume.pt',map_location='cpu',weights_only=False)
    if saved['epoch']!=25:raise ValueError('Expected completed 128-state LVD baseline')
    weights=saved['model']
    emission=weights['emission'].numpy()
    transition=weights['transition'].numpy()
    initial=weights['initial'].numpy()
    return emission/emission.sum(1,keepdims=True),transition/transition.sum(-1,keepdims=True),initial/initial.sum()


def window_block(split,start,stop):
    if split=='test':
        manifest=json.loads((DATA/'manifest.json').read_text())
        if not (ROOT/'TRAINING_FINISHED').exists():raise ValueError('Test access before model selection')
        if sha(DATA/'test.npy')!=manifest['splits']['test']['sha256_ids']:raise ValueError('Changed test stream')
    stream=np.load(DATA/f'{split}.npy',mmap_mode='r')
    return np.array(stream[np.arange(int(start),int(stop))[:,None]+np.arange(32)[None]],dtype=np.int32)


def train_windows():
    spec=json.loads((DATA/'manifest.json').read_text())
    return window_block('train',0,spec['splits']['train']['windows'])


def initial_labels():
    labels=np.load(DATA/'labels_h128.npy',mmap_mode='r')
    if labels.shape!=(2088597,32) or labels.min()<0 or labels.max()>=128:raise ValueError('Invalid teacher labels')
    return np.array(labels[:,0],dtype=np.int64)+1


def full_suffix_features():
    # The initial HMM used all 32 suffix annotations. Original multihead PG now
    # refines the 128 p(x1:32 | Z1=h) heads, whose teacher scope is suffix 0.
    return np.array(np.load(DATA/'features_pos00.npy',mmap_mode='r'),dtype=np.float32)


def feature_block(start,stop):
    return np.array(np.load(DATA/'features_pos00.npy',mmap_mode='r')[int(start):int(stop)],dtype=np.float32)


def smoke_start():
    stream=np.load(DATA/'train.npy',mmap_mode='r')
    # Dictionary IDs grow in corpus order; the very first windows naturally
    # contain only low IDs. Select real aligned windows covering the wide-ID API.
    return int(np.flatnonzero(stream[:-95]>255)[0])


def reference_scores(words):
    import torch
    sys.path.insert(0,str(SOURCE))
    from hmm import HMM
    e,a,pi=baseline()
    m=HMM(32,128,33278,dtype=torch.float64)
    m.emission.copy_(torch.from_numpy(e))
    m.transition.copy_(torch.from_numpy(a))
    m.initial.copy_(torch.from_numpy(pi))
    m.refresh()
    x=torch.as_tensor(np.array(words,dtype=np.int64))
    return m.forward(x).numpy()


def metric(sum_conditional,sum_joint,n):
    c,j,n=float(sum_conditional),float(sum_joint),int(n)
    with localcontext() as context:
        context.prec=60
        loss=-Decimal(str(c))/Decimal(n)
        ppl=loss.exp()
        bpt=loss/Decimal(2).ln()
    if not math.isclose(float(ppl),math.exp(-c/n),rel_tol=1e-12):raise ValueError('PPL check failed')
    return dict(windows=n,sum_conditional_loglikelihood=c,sum_joint_loglikelihood=j,
                conditional_ppl=float(ppl),decimal_conditional_ppl=str(ppl),conditional_bpt=float(bpt))
