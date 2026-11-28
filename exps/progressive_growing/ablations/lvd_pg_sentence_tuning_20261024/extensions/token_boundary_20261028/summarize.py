from pathlib import Path
import os,json,fcntl,math
import numpy as np
P=Path(os.environ.get('TUNE_ROOT',Path(__file__).resolve().parent))
def lse(x):
    m=np.max(x,axis=1)
    return m+np.log(np.exp(x-m[:,None]).sum(axis=1))
def fit_weights(ll):
    ll=np.asarray(ll,dtype=np.float64)
    w=np.full(ll.shape[1],1/ll.shape[1],dtype=np.float64)
    # Training-only maximum likelihood, with a symmetric numerical floor.
    for epoch in range(500):
        a=ll+np.log(w)
        resp=np.exp(a-lse(a)[:,None])
        nxt=resp.sum(axis=0)+1e-6;nxt/=nxt.sum()
        if np.max(np.abs(w-nxt))<1e-9:
            w=nxt;break
        w=nxt
    assert np.isclose(w.sum(),1) and np.all(w>0)
    return w,epoch+1

def score_run(work,cids):
    values=[];loss=0.;tokens=0
    for cid in cids:
        z=np.load(work/'evidence'/f'{cid}.npz')
        train=np.asarray(z['train_ll'],dtype=np.float64)
        rng=np.random.default_rng(0)
        take=rng.choice(len(train),min(20000,len(train)),replace=False)
        w,epochs=fit_weights(train[take])
        # Do not read or summarize odd rows during screening.
        ll=np.asarray(z['validation_ll'][::2],dtype=np.float64)
        lens=z['validation_lengths'][::2]
        marginal=lse(ll+np.log(w))
        local=-math.fsum(map(float,marginal));n=int(lens.sum())
        assert n>0 and np.all(np.isfinite(marginal))
        loss+=local;tokens+=n
        values.append({'cid':cid,'negative_log_likelihood_nats':local,'tokens':n,
                       'bpt':local/(n*math.log(2)),'head_weights':w.tolist(),'root_em_iterations':epochs})
    # Independent aggregation check, retaining unrounded scores.
    assert math.isclose(loss,math.fsum(x['negative_log_likelihood_nats'] for x in values),rel_tol=1e-13)
    return {'development_bpt':loss/(tokens*math.log(2)), 'development_ppl':math.exp(loss/tokens),
            'negative_log_likelihood_nats':loss,'tokens':tokens,'per_cluster':values}

def main():
    inventory=json.loads((P/'data_inventory.json').read_text());cids=inventory['screen_cids']
    with (P/'summary.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows=[];errors=[]
        for item in json.loads((P/'trials.json').read_text()):
            work=P/'runs'/item['name']
            if not (work/'DONE.json').exists():continue
            try:rows.append({'name':item['name'],'changes':item['changes'],**score_run(work,cids)})
            except Exception as e:errors.append({'name':item['name'],'error':repr(e)})
        baseline=next((r for r in rows if r['name']=='baseline'),None)
        for row in rows:
            row['gain_vs_baseline_bpt']=baseline['development_bpt']-row['development_bpt'] if baseline else None
        rows.sort(key=lambda x:x['development_bpt'])
        out={'metric':'Actual-token likelihood marginalized over inner heads, conditional on the fixed outer cluster. Screening diagnostic only; final comparisons must marginalize outer clusters too.',
             'formula':'BPT = -sum(logsumexp(head_ll + log(training_fitted_head_weights)))/(sum(nonpadding_tokens)*ln(2)); PPL=exp(NLL/N).',
             'rounding':'No intermediate rounding; saved JSON retains double precision. Round display only, ties to even.',
             'confirmation':'Not inspected in this screening summary. Odd within-cid validation rows are reserved for later confirmation; earlier experiments have already used this historical validation set.',
             'expected_trials':len(json.loads((P/'trials.json').read_text())),'completed_trials':len(rows),'errors':errors,'results':rows}
        tmp=P/'screen_results.temporary.json';tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(P/'screen_results.json')
        print(json.dumps({'completed':len(rows),'errors':errors,'leading':rows[0]['name'] if rows else None}))
if __name__=='__main__':main()
