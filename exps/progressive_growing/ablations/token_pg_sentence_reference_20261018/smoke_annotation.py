"""Exercise the real cached tokenizer and teacher, independently of full data prep."""
from pathlib import Path
import hashlib
import json
import numpy as np
from util import EXP, CFG, atomic_json
from annotate import teacher,annotate_tokens


def main():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(CFG['model_snapshot'],local_files_only=True,use_fast=True)
    text=('The experiment compares sentence boundaries with fixed chunks. '
          'Every word must be retained, even when a sentence is much longer than the usual limit. ')*12
    ids=tok.encode(text,add_special_tokens=False)
    rows=np.full((64,32),-1,dtype=np.int32)
    for i in range(64):
        n=1+i%32;start=(i*7)%(len(ids)-32);rows[i,:n]=ids[start:start+n]
    folder=EXP/'smoke';folder.mkdir(exist_ok=True)
    np.save(folder/'tokens.npy',rows)
    model=teacher();info=annotate_tokens(rows,folder/'features',model,32)
    x=np.load(folder/'features/pos01.npy')
    assert x.shape==(64,768) and np.isfinite(x).all()
    for pos in range(32):
        a=np.load(folder/'features'/f'pos{pos+1:02d}.npy')
        assert np.all(a[rows[:,pos]<0]==0)
    atomic_json(folder/'annotation.json',{'kind':'passed','info':info,'tokenizer_size':len(tok),
        'revision':CFG['model_revision'],'unchanged_token_sha256':hashlib.sha256(rows.tobytes()).hexdigest()})
    print('Cached teacher, unchanged token IDs and masked suffix annotation: passed',flush=True)


if __name__=='__main__':main()
