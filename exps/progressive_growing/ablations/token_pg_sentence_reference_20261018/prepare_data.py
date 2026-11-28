"""Document-disjoint, token-identical segmentation cohorts; no long-sentence dropping."""
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from util import EXP, CFG, ARMS, SPLITS, atomic_json, segment_lengths, allocate_groups, verify_split, sha_file


def documents():
    from datasets import Dataset
    paths=sorted(Path(CFG['arrow_root']).glob('wikipedia-train-*.arrow'))
    if not paths:raise RuntimeError('Cached Wikipedia Arrow files missing')
    rng=np.random.default_rng(CFG['seed'])
    order=rng.permutation(len(paths))
    # Random contiguous blocks across shards, instead of a single corpus prefix.
    # Only one Arrow mapping is open at a time.
    used={};cursor={}
    for round_no in range(100000):
        available=False
        for shard in order:
            path=paths[int(shard)];ds=Dataset.from_file(str(path))
            if int(shard) not in used:
                starts=np.arange(0,len(ds),128);rng.shuffle(starts)
                used[int(shard)]=starts;cursor[int(shard)]=0
            pos=cursor[int(shard)]
            if pos>=len(used[int(shard)]):continue
            available=True;start=int(used[int(shard)][pos]);cursor[int(shard)]+=1
            for row in range(start,min(start+128,len(ds))):
                yield str(path),row,ds[row]
            del ds
        if not available:break


def binary_to_npy(path, dtype, shape):
    source=np.memmap(path,mode='r',dtype=dtype,shape=shape)
    target=np.lib.format.open_memmap(path.with_suffix('.npy'),mode='w+',dtype=dtype,shape=shape)
    for start in range(0,shape[0],65536):target[start:start+65536]=source[start:start+65536]
    target.flush();del target,source
    path.unlink()


def finalize():
    destination=EXP/'data'
    cohort=json.loads((destination/'cohort.json').read_text())
    assert cohort['config']==CFG
    budgets=CFG['budgets']
    manifest={'config':CFG,'metadata':cohort['metadata'],'document_count':cohort['document_count'],'cohort_token_totals':cohort['totals'],
        'document_manifest_sha256':sha_file(destination/'documents.jsonl'),'arms':{}}
    for arm in ARMS:
        records={split:verify_split(arm,split) for split in SPLITS}
        for split,record in records.items():
            assert record['n_tokens']==budgets[split]
            assert record['token_stream_sha256']==cohort['stream_hashes'][split]
        tr=np.load(destination/arm/'train_tokens.npy',mmap_mode='r')
        position_counts=np.count_nonzero(tr>=0,axis=0).tolist()
        groups=allocate_groups(position_counts,CFG['position_group_budget'])
        manifest['arms'][arm]={'splits':records,'train_position_counts':position_counts,'position_groups':groups}
    assert manifest['arms']['sentence']['train_position_counts']==manifest['arms']['length_control']['train_position_counts']
    atomic_json(EXP/'manifest.json',manifest)
    (EXP/'READY_DATA').write_text('verified\n')
    print(json.dumps({'kind':'data_ready','tokens':cohort['totals'],'documents':cohort['document_count']}),flush=True)

def main():
    if (EXP/'READY_DATA').exists():
        print('Immutable data cohort already prepared',flush=True);return
    if (EXP/'data').exists():
        finalize();return
    from transformers import AutoTokenizer
    import nltk
    nltk.data.path.insert(0,'/scratch/tmp/mpfeife3/bachelorarbeit/tokenizer_cache')
    splitter=nltk.tokenize.PunktTokenizer('english')
    tok=AutoTokenizer.from_pretrained(CFG['model_snapshot'],local_files_only=True,use_fast=True)
    assert tok.is_fast
    tok.model_max_length=10**9
    vocab=max(len(tok),tok.vocab_size)
    assert vocab==50368
    temporary=EXP/'data.building'
    if temporary.exists():shutil.rmtree(temporary)
    temporary.mkdir()
    handles={};seq_counts={};budgets=CFG['budgets'];totals={s:0 for s in SPLITS}
    stream_hash={s:hashlib.sha256() for s in SPLITS}
    counts=np.zeros(vocab,dtype=np.int64);seen=set();doc_records=[]
    for arm in ARMS:
        folder=temporary/arm;folder.mkdir()
        for split in SPLITS:
            handles[arm,split]={kind:(folder/f'{split}_{kind}.bin').open('wb') for kind in ['tokens','lengths','docids']}
            seq_counts[arm,split]=0
    for shard,row,example in documents():
        text=example['text']
        digest=hashlib.sha256(text.encode()).hexdigest()
        if digest in seen:continue
        bucket=int(hashlib.sha256((str(CFG['seed'])+digest).encode()).hexdigest()[:16],16)%10
        split='train' if bucket<8 else ('dev' if bucket==8 else 'test')
        if totals[split]>=budgets[split]:continue
        encoded=tok(text,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
        ids=np.asarray(encoded['input_ids'],dtype=np.int32)
        if not len(ids):continue
        assert ids.min()>=0 and ids.max()<vocab
        raw_n=len(ids);remaining=budgets[split]-totals[split]
        ids=ids[:remaining]
        starts=np.asarray(encoded['offset_mapping'],dtype=np.int64)[:len(ids),0]
        boundaries=[int(np.searchsorted(starts,end,side='left')) for _,end in splitter.span_tokenize(text)]
        boundaries=[b for b in boundaries if 0<b<=len(ids)]
        doc_id=len(doc_records);seen.add(digest)
        lengths={arm:segment_lengths(len(ids),boundaries,arm,CFG['seed']+doc_id,CFG['sentence_max']) for arm in ARMS}
        assert sorted(lengths['sentence'])==sorted(lengths['length_control'])
        for arm,lens in lengths.items():
            p=32 if arm=='chunk32' else CFG['sentence_max']
            matrix=np.full((len(lens),p),-1,dtype=np.int32);offset=0
            for k,n in enumerate(lens):matrix[k,:n]=ids[offset:offset+n];offset+=n
            assert np.array_equal(matrix[matrix>=0],ids)
            matrix.tofile(handles[arm,split]['tokens'])
            np.asarray(lens,dtype=np.int32).tofile(handles[arm,split]['lengths'])
            np.full(len(lens),doc_id,dtype=np.int64).tofile(handles[arm,split]['docids'])
            seq_counts[arm,split]+=len(lens)
        stream_hash[split].update(ids.tobytes())
        if split=='train':counts+=np.bincount(ids,minlength=vocab)
        doc_records.append({'doc_id':doc_id,'split':split,'text_sha256':digest,'id':str(example.get('id','')),
            'source_shard':shard,'source_row':row,'n_tokens':len(ids),'full_document_tokens':raw_n,
            'quota_prefix_truncated':len(ids)<raw_n,'token_sha256':hashlib.sha256(ids.tobytes()).hexdigest(),
            'sentence_boundaries':len(lengths['sentence'])})
        totals[split]+=len(ids)
        if len(doc_records)%500==0:print(json.dumps({'documents':len(doc_records),'tokens':totals}),flush=True)
        if totals==budgets:break
    assert totals==budgets,(totals,budgets)
    for key,files in handles.items():
        for f in files.values():f.close()
        arm,split=key;p=32 if arm=='chunk32' else CFG['sentence_max'];n=seq_counts[key]
        for kind,dtype,shape in [('tokens',np.int32,(n,p)),('lengths',np.int32,(n,)),('docids',np.int64,(n,))]:
            binary_to_npy(temporary/arm/f'{split}_{kind}.bin',dtype,shape)
    (temporary/'documents.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in doc_records))
    np.save(temporary/'train_unigram_counts.npy',counts)
    for split in SPLITS:
        selected=[r for r in doc_records if r['split']==split]
        np.save(temporary/f'{split}_document_ids.npy',np.asarray([r['doc_id'] for r in selected],dtype=np.int64))
        np.save(temporary/f'{split}_document_tokens.npy',np.asarray([r['n_tokens'] for r in selected],dtype=np.int64))
    destination=EXP/'data'
    if destination.exists():raise RuntimeError('Refusing to overwrite existing complete data directory')
    metadata={'model_name':'answerdotai/ModernBERT-base','model_revision':CFG['model_revision'],
        'vocab_size':vocab,'pad_token_id':int(tok.pad_token_id),'logical_missing_value':-1,
        'annotation':'last_hidden_state valid-token suffix mean; train only; FP32 compute, FP16 storage',
        'tokenizer_sha256':sha_file(Path(CFG['model_snapshot'])/'tokenizer.json')}
    atomic_json(temporary/'cohort.json',{'metadata':metadata,'config':CFG,'document_count':len(doc_records),
        'totals':totals,'stream_hashes':{split:h.hexdigest() for split,h in stream_hash.items()}})
    temporary.rename(destination)
    finalize()



if __name__=='__main__':main()
