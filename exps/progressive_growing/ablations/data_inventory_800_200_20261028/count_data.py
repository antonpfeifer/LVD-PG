"""Count the exact raw-token splits and reproduced top-level subsets read-only."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os
import numpy as np

ROOT = Path('/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg')
BASE = ROOT/'exps/progressive_growing/ablations'
DATA = ROOT/'exps/LVD_for_wikitext/data/data_wikitext/10M'
OUT = BASE/'data_inventory_800_200_20261028'
FIX = BASE/'f2llm_fixed_hclt_20261022'
TOP = BASE/'f2llm_sent200_tok800_resume_20261022'
metadata = json.loads((DATA/'model_metadata.json').read_text())
V, PAD = metadata['vocab_size'], metadata['pad_token_id']

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2), b''):
            digest.update(block)
    return digest.hexdigest()

def count(array):
    histogram = np.zeros(V, dtype=np.int64)
    token_count = pad_count = invalid_count = 0
    observed = set()
    for start in range(0,len(array),64000):
        block = np.asarray(array[start:start+64000])
        valid = (block>=0)&(block<V)&(block!=PAD)
        values = block[valid]
        histogram += np.bincount(values,minlength=V)
        token_count += int(np.count_nonzero(valid))
        pad_count += int(np.count_nonzero(block==PAD))
        invalid_count += int(np.count_nonzero(~valid & (block!=PAD)))
        observed.update(map(int,np.unique(values)))
    assert token_count == int(histogram.sum())
    assert token_count == int(array.shape[0])*int(array.shape[1])-pad_count-invalid_count
    assert len(observed) == int(np.count_nonzero(histogram))
    return {'sentences':int(array.shape[0]),'nonpadding_tokens':token_count,
        'observed_vocabulary_size':len(observed),'model_vocabulary_size':V,
        'padding_positions':pad_count,'invalid_nonpadding_positions':invalid_count,
        'maximum_positions_per_sentence':int(array.shape[1])}, histogram

inventory = json.loads((FIX/'data_inventory.json').read_text())
result = {'checked_utc':datetime.now(timezone.utc).isoformat(),
    'task':'pos50_token800_indep200_init2_final4_abl_sent200_tok800',
    'top_job':'47427879','metadata':metadata,'splits':{},'source_sha256':{},
    'top_sampling':'Exact Julia MersenneTwister(0): randperm(8M) then randperm(2M), first 20k/5k rows.',
    'definitions':{
        'tokens':'Count positions with 0 <= token_id < vocab_size and token_id != pad_token_id.',
        'observed_vocabulary_size':'Number of distinct valid token IDs actually occurring in the specified split or subset.',
        'model_vocabulary_size':'Fixed full tokenizer alphabet from model_metadata.json; excludes the separate padding ID.',
        'evaluation':'The historical data_test.npy split serves as validation; no untouched test claim.',
        'rounding':'All counts are exact integers; no rounding. Counts describe stored sentence rows, with at most 50 token positions each.',
        'crosschecks':'Token histogram sum and total positions minus padding/invalid agree. Unique-ID set agrees with occupied histogram bins.'}}
with np.load(OUT/'top_indices.npz') as z:
    ids={'train':z['train_indices'],'test':z['validation_indices']}
for split,filename in [('train','data_train.npy'),('test','data_test.npy')]:
    path=DATA/filename
    digest=sha256(path)
    assert digest == inventory['files'][filename]['sha256']
    result['source_sha256'][str(path)]=digest
    data=np.load(path,mmap_mode='r')
    full,hist=count(data)
    expected=206063879 if split=='train' else 51453783
    assert full['nonpadding_tokens']==expected, 'Disagreement with independent earlier full-corpus count'
    full['source_shape']=list(data.shape)
    sample=np.asarray(data[ids[split]])
    top,top_hist=count(sample)
    saved=np.load(FIX/'evidence'/('train_ids.npy' if split=='train' else 'validation_ids.npy'))
    assert np.array_equal(saved,ids[split]), 'Current top sample differs from saved native-LVD sample'
    result['splits']['full_training' if split=='train' else 'full_validation']=full
    result['splits']['top_training' if split=='train' else 'top_validation']=top
    np.savez_compressed(OUT/f'{split}_histograms.npz',full=hist,top=top_hist)
    print(json.dumps({'split':split,'full':full,'top':top}),flush=True)
for path in [DATA/'model_metadata.json',OUT/'top_indices.npz',TOP/'top.jl',TOP/'top.sh']:
    result['source_sha256'][str(path)]=sha256(path)
result['top_indices_match_saved_lvd_indices']=True
temporary=OUT/'counts.json.pending'
temporary.write_text(json.dumps(result,indent=2)+'\n')
temporary.replace(OUT/'counts.json')
print('PASS: full counts, observed vocabularies, exact sampling, and source identities verified',flush=True)
