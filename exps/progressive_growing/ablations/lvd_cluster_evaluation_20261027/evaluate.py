"""Read-only cluster-label likelihoods from saved pre-token LVD and PG circuits."""
from pathlib import Path
from decimal import Decimal,localcontext,ROUND_HALF_EVEN
import os,json,math,argparse,time
import numpy as np
from core import Circuit,atomic_json,atomic_npz,sha256,lse

EXP=Path(os.environ.get('LVD_CLUSTER_EXP',Path(__file__).resolve().parent))
ROOT=Path('/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg')
BASE=ROOT/'exps/progressive_growing/ablations'
FIX=BASE/'f2llm_fixed_hclt_20261022'
DIAG=BASE/'f2llm_reconstruction_diagnostics_20261025'
DATA=ROOT/'exps/LVD_for_wikitext/data/data_wikitext/10M'
CACHE=ROOT/'exps/progressive_growing/temp/temp_wikitext/global_indep_cls'
PGTASK='pos50_token800_indep200_init2_final4_abl_sent200_tok800'

def metric(ll,lengths):
    assert len(ll)==len(lengths) and np.isfinite(ll).all()
    n=int(np.sum(lengths))
    assert n>0
    with localcontext() as context:
        context.prec=60
        loss=-sum((Decimal.from_float(float(v)) for v in ll),Decimal(0))
        rate=loss/Decimal(n)
        out={'sentences':len(ll),'nonpad_positions':n,'nll':str(loss),'bpt':str(rate/Decimal(2).ln()),'perplexity':str(rate.exp())}
    assert math.isclose(float(out['nll']),-math.fsum(map(float,ll)),rel_tol=1e-12,abs_tol=1e-7)
    assert math.isclose(float(out['perplexity']),math.exp(-math.fsum(map(float,ll))/n),rel_tol=1e-12)
    return out

def paired_gain(model,baseline,lengths,seed=0):
    delta=np.asarray(model)-np.asarray(baseline)
    estimate=math.fsum(map(float,delta))/int(lengths.sum())/math.log(2)
    rng=np.random.default_rng(seed);samples=[]
    for _ in range(1000):
        take=rng.integers(0,len(delta),size=len(delta))
        samples.append(float(delta[take].sum()/lengths[take].sum()/math.log(2)))
    return {'model_gain_bpt':estimate,'ci95':np.quantile(samples,[.025,.975],method='linear').tolist(),
        'replicates':1000,'unit':'Paired sentences; no article or training-seed independence claim.'}

def prepare():
    EXP.mkdir(exist_ok=True)
    info=json.loads((DIAG/'PREPARED.json').read_text())
    for name,record in info['files'].items():
        p=Path(name);s=p.stat()
        assert s.st_size==record['size'] and s.st_mtime_ns==record['mtime_ns'],p
    primary=np.load(DIAG/'data/test_indices.npy').astype(np.int64)
    native=np.load(FIX/'evidence/validation_ids.npy').astype(np.int64)
    assert len(primary)==20000 and len(native)==5000
    indices=np.unique(np.r_[primary,native])
    raw=np.asarray(np.load(DATA/'data_test.npy',mmap_mode='r')[indices],dtype=np.int32)
    md=json.loads((DATA/'model_metadata.json').read_text())
    outer=np.load(CACHE/'clusters_200_sentence.npz')['sentence_cls_ids_val'][indices]
    valid=(raw>=0)&(raw<md['vocab_size'])&(raw!=md['pad_token_id'])
    lengths=valid.sum(1).astype(np.int64);assert np.all(lengths>0)
    atomic_npz(EXP/'evaluation_rows.npz',indices=indices,outer=outer,valid=valid,lengths=lengths,
               primary_offsets=np.searchsorted(indices,primary),native_offsets=np.searchsorted(indices,native))
    manifest={'source_prepared_sha256':sha256(DIAG/'PREPARED.json'),'source_indices_sha256':sha256(DIAG/'data/test_indices.npy'),
        'native_indices_sha256':sha256(FIX/'evidence/validation_ids.npy'),'evaluation_rows_sha256':sha256(EXP/'evaluation_rows.npz'),
        'evaluation_sentences':len(indices),'primary_sentences':len(primary),'native_sentences':len(native),
        'training_counts':info['train_counts'],'validation_counts':info['validation_counts'],
        'training_offsets':info['train_offsets'],'validation_offsets':info['validation_offsets'],
        'raw_source_files':info['files'],'scope':'Historical validation-pool rows; teacher outer group supplied; padding marginalized; no retraining.'}
    atomic_json(EXP/'PREPARED.json',manifest)
    print(json.dumps({'prepared':True,'union_sentences':len(indices)}),flush=True)

def cluster_model(path,k):
    pc=Circuit(path)
    assert set(pc.leaves)==set(range(50))
    assert all(len(pc.nodes[i][2])==k for nodes in pc.leaves.values() for i in nodes)
    error=float(np.max(np.abs(pc.evaluate(np.full((1,50),-1,dtype=np.int64)))))
    assert error<1e-10
    return pc,error

def component(cid,phase='lvd'):
    start=time.monotonic();info=json.loads((EXP/'PREPARED.json').read_text())
    folder=EXP/phase/str(cid);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'DONE.json').exists():return
    ntr=info['training_counts'][cid];k=min(800,ntr);assert k>0
    with np.load(EXP/'evaluation_rows.npz') as z:
        take=np.flatnonzero(z['outer']==cid);indices=z['indices'][take];valid=z['valid'][take];lengths=z['lengths'][take]
    source=FIX/'lvd'/str(cid)
    with np.load(source/'labels.npz') as z:
        train=z['tokens'].astype(np.int64);heads=z['heads'].astype(np.int64)
    assert train.shape==(ntr,50) and heads.shape==(ntr,)
    order=np.load(DIAG/'data/train_order.npy',mmap_mode='r');a,b=info['training_offsets'][cid:cid+2]
    tr=np.asarray(np.load(DATA/'data_train.npy',mmap_mode='r')[order[a:b]])
    md=json.loads((DATA/'model_metadata.json').read_text())
    keep=(tr>=0)&(tr<md['vocab_size'])&(tr!=md['pad_token_id'])
    valorder=np.load(DIAG/'data/val_order.npy',mmap_mode='r');a,b=info['validation_offsets'][cid:cid+2]
    valrows=np.asarray(valorder[a:b]);offsets=np.searchsorted(valrows,indices)
    assert np.array_equal(valrows[offsets],indices)
    y=np.full((len(take),50),-1,dtype=np.int64);frequency=np.zeros(len(take));provenance={};mismatches=[]
    if phase=='lvd':
        annotation=json.loads((source/'annotation_sources.json').read_text());assert len(annotation)==50
        features=None
        for pos,row in enumerate(annotation):
            if 'path' in row:
                path=Path(row['path']);digest=sha256(path)
                assert digest==row['sha256'],('Annotation identity changed',cid,pos+1,path)
                with np.load(path) as z:
                    assert np.array_equal(z['sentence_cls_ids_trn'].astype(np.int64)-1,train[:,pos])
                    labels=z['sentence_cls_ids_val'][offsets].astype(np.int64)-1
                provenance[str(path)]=digest
            else:
                path=source/f'centers_pos{pos+1}.npy';assert path.exists(),('Missing saved fitted centers',cid,pos+1)
                centers=np.load(path);assert centers.shape[0]==k
                import faiss
                index=faiss.IndexFlatL2(centers.shape[1]);index.add(np.ascontiguousarray(centers,dtype=np.float32))
                if features is None:features=np.load(DATA/'tokenfeat_test.npy',mmap_mode='r')
                labels=np.zeros(len(take),dtype=np.int64)
                if len(take):
                    _,nearest=index.search(np.ascontiguousarray(features[indices,pos,:],dtype=np.float32),1);labels=nearest[:,0]
                provenance[str(path)]=sha256(path)
            seen=valid[:,pos];y[seen,pos]=labels[seen]
            counts=np.bincount(train[keep[:,pos],pos],minlength=k).astype(np.float64)
            q=(counts+0.1)/(counts.sum()+0.1*k)
            frequency[seen]+=np.log(q[labels[seen]])
        path=source/'cluster.jpc.gz'
        if not path.exists():path=source/'cluster.jpc'
        pc,norm_error=cluster_model(path,k)
        assert len(pc.heads)==min(4,ntr)
        logheads=pc.evaluate(y) if len(take) else np.empty((0,len(pc.heads)))
        uniform=lse(logheads,axis=1)-math.log(len(pc.heads))
        counts=np.bincount(heads,minlength=len(pc.heads)+1)[1:len(pc.heads)+1].astype(float)
        weights=(counts+0.1)/(counts.sum()+0.1*len(counts))
        weighted=lse(logheads+np.log(weights)[None,:],axis=1)
        scores={'uniform':uniform,'training_head_frequency':weighted,'independent':frequency,'label_uniform':-lengths*math.log(k)}
    else:
        with np.load(EXP/'lvd'/str(cid)/'scores.npz') as z:own_labels=z['labels'];assert np.array_equal(z['indices'],indices)
        path=ROOT/f'exps/progressive_growing/temp/temp_wikitext/final_pcs/{PGTASK}/{cid}/final_pc_{min(4,ntr)}.jpc'
        assert path.exists()
        for pos in range(50):
            cache=CACHE/f'clusters_{k}_token_pos{pos+1}_cid{cid}_s200.npz'
            assert cache.stat().st_mtime_ns<=path.stat().st_mtime_ns,('Cache newer than fitted PG model',cache,path)
            with np.load(cache) as z:
                tr_labels=z['sentence_cls_ids_trn'].astype(np.int64)-1
                labels=z['sentence_cls_ids_val'][offsets].astype(np.int64)-1
            seen=valid[:,pos];y[seen,pos]=labels[seen]
            if not np.array_equal(tr_labels,train[:,pos]) or not np.array_equal(own_labels[seen,pos],labels[seen]):mismatches.append(pos+1)
            counts=np.bincount(tr_labels[keep[:,pos]],minlength=k).astype(np.float64)
            q=(counts+0.1)/(counts.sum()+0.1*k);frequency[seen]+=np.log(q[labels[seen]])
            provenance[str(cache)]=sha256(cache)
        pc,norm_error=cluster_model(path,k)
        logheads=pc.evaluate(y) if len(take) else np.empty((0,len(pc.heads)))
        scores={'uniform':lse(logheads,axis=1)-math.log(len(pc.heads)),'independent':frequency}
    for value in scores.values():assert value.shape==(len(take),) and np.isfinite(value).all()
    provenance[str(path)]=sha256(path)
    provenance[str(source/'labels.npz')]=sha256(source/'labels.npz')
    atomic_npz(folder/'scores.npz',indices=indices,offsets=take,labels=y,lengths=lengths,**scores)
    atomic_json(folder/'DONE.json',{'cid':cid,'phase':phase,'head_count':len(pc.heads),'k':k,'rows':len(take),'sources':provenance,
        'all_missing_normalization_error':norm_error,'checkpoint_normalization_correction':pc.max_normalization_correction,
        'paired_labels_identical':(not mismatches) if phase=='pg' else None,'mismatched_positions':mismatches,'elapsed_seconds':time.monotonic()-start})
    print(json.dumps({'cid':cid,'phase':phase,'rows':len(take),'seconds':time.monotonic()-start,'paired_labels_identical':not mismatches}),flush=True)

def report(phase='lvd'):
    info=json.loads((EXP/'PREPARED.json').read_text());n=info['evaluation_sentences']
    with np.load(EXP/'evaluation_rows.npz') as z:
        lengths=z['lengths'];cohorts={'matched_20000':z['primary_offsets'],'native_validation_5000':z['native_offsets']}
    names=['uniform','training_head_frequency','independent','label_uniform'] if phase=='lvd' else ['uniform','independent']
    scores={name:np.full(n,np.nan) for name in names};covered=np.zeros(n,bool);paired=np.zeros(n,bool);manifests=[]
    for cid in range(1,201):
        folder=EXP/phase/str(cid);m=json.loads((folder/'DONE.json').read_text());manifests.append(m)
        with np.load(folder/'scores.npz') as z:
            take=z['offsets'];assert not covered[take].any();covered[take]=True;paired[take]=m['paired_labels_identical']
            for name in names:scores[name][take]=z[name]
    assert covered.all() and all(np.isfinite(v).all() for v in scores.values())
    atomic_npz(EXP/f'{phase}_aggregate_scores.npz',lengths=lengths,primary_offsets=cohorts['matched_20000'],native_offsets=cohorts['native_validation_5000'],**scores)
    results={cohort:{name:metric(value[ids],lengths[ids]) for name,value in scores.items()} for cohort,ids in cohorts.items()}
    output={'phase':phase,'stage':'Saved cluster-space checkpoint before token reconstruction and native-token fine-tuning.','scores':results,
        'components':200,'source_indices_sha256':info['source_indices_sha256'],'head_rule':'Uniform mixture over all saved heads; additional LVD weights use training head frequencies plus0.1 pseudocount.',
        'conditioning':'Outer sentence group supplied; padding positions marginalized. Cluster-label PPL is a different target from native-token PPL.',
        'scope':info['scope'],'paired_components':sum(m['paired_labels_identical'] is True for m in manifests) if phase=='pg' else None,
        'formulas':{'ppl':'exp(-sum(loglikelihood)/nonpadding_positions)','bpt':'-sum(loglikelihood)/(nonpadding_positions*ln(2))'},
        'rounding':'Decimal precision60, math.fsum crosscheck; final nearest0.01 PPL and0.0001 BPT, ties to even.'}
    output['gain_vs_independent']={cohort:paired_gain(scores['uniform'][ids],scores['independent'][ids],lengths[ids]) for cohort,ids in cohorts.items()}
    if phase=='pg':
        comparison={}
        lvd_scores=np.full(n,np.nan)
        for cid in range(1,201):
            with np.load(EXP/'lvd'/str(cid)/'scores.npz') as z:lvd_scores[z['offsets']]=z['uniform']
        for cohort,ids in cohorts.items():
            ids=ids[paired[ids]]
            if len(ids):
                comparison[cohort]={'sentences':len(ids),'lvd':metric(lvd_scores[ids],lengths[ids]),'pg':metric(scores['uniform'][ids],lengths[ids]),**paired_gain(scores['uniform'][ids],lvd_scores[ids],lengths[ids])}
        output['strict_same_label_comparison']=comparison
    atomic_json(EXP/f'{phase}_results.json',output)
    display=lambda value,places:str(Decimal(value).quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_EVEN))
    text='# Non-PG LVD cluster-label evaluation\n\n' if phase=='lvd' else '# Matched PG cluster-label comparison\n\n'
    text+=output['stage']+' '+output['conditioning']+'\n\n'
    for cohort,values in results.items():
        text+=cohort+':\n\n| Model | Cluster-label PPL | Bits per nonpadding position |\n|---|---:|---:|\n'
        for name,value in values.items():text+=f'| {name} | {display(value["perplexity"],2)} | {display(value["bpt"],4)} |\n'
        text+='\n'
        gain=output['gain_vs_independent'][cohort]
        text+='Uniform-head model gain over independent label frequencies: '+str(gain['model_gain_bpt'])+' BPT; paired-sentence95% bootstrap interval '+str(gain['ci95'])+'.\n\n'
    text+='The primary sample is the existing20,000 matched diagnostic rows; the secondary sample is the5,000 rows of the reported native-token LVD evaluation. These are historical validation-pool samples. No model or clustering was refitted. All original label hashes or saved centroids are checked. This cluster-space evaluation does not assign cluster IDs to the final raw-token model.\n\n'
    text+='PPL = exp(−Σln p/N); BPT = −Σln p/(N ln2), N=nonpadding positions. Python Decimal60 and math.fsum independently aggregate saved sentence scores; rounding only at display, ties to even.\n'
    if phase=='pg':text+=f'\nStrict paired comparisons cover only identical training/evaluation label mappings ({output["paired_components"]}/200 components). Other mappings are descriptive own-label scores and do not identify a progressive-growing effect. Full matched values are in pg_results.json.\n'
    (EXP/f'{phase}_report.md').write_text(text)
    print(json.dumps({'phase':phase,'metrics':results},indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','component','report']);parser.add_argument('--cid',type=int);parser.add_argument('--phase',choices=['lvd','pg'],default='lvd');a=parser.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='component':component(a.cid,a.phase)
    else:report(a.phase)
