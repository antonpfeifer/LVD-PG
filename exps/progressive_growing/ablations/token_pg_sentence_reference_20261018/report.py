"""Paired document bootstrap; run only after every selected model is verified."""
import json
import math
import itertools
import numpy as np
from util import EXP, CFG, ARMS, atomic_json, sha_file


def paired_bootstrap(ll_a, ll_b, tokens, seed, replicates):
    # Resample whole documents, preserving all within-document token dependence.
    # Positive delta means A has worse bits/token than B.
    delta = -(np.asarray(ll_a)-np.asarray(ll_b))/math.log(2)
    tokens = np.asarray(tokens, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = np.empty(replicates)
    for i in range(replicates):
        idx = rng.integers(0, len(tokens), size=len(tokens))
        samples[i] = delta[idx].sum()/tokens[idx].sum()
    point = float(math.fsum(delta.tolist())/math.fsum(tokens.tolist()))
    return {'delta_bpt_a_minus_b': point,
            'ppl_ratio_a_over_b': math.exp(point*math.log(2)),
            'ci95_percentile_linear': np.quantile(samples,[0.025,0.975],method='linear').tolist(),
            'replicates': replicates, 'resampling_unit': 'document'}


def main():
    rows={}; checks={}
    for arm in ARMS:
        folder=EXP/'results'/arm
        assert (folder/'DONE').exists(),f'Incomplete selected model: {arm}'
        rows[arm]=json.loads((folder/'final.json').read_text())
        checks[arm]=json.loads((folder/'compilation_checks.json').read_text())
        checks[arm]['standalone_model_sha256']=sha_file(folder/'reference_token_ids.jpc')
    ids=np.load(EXP/'results'/ARMS[0]/'test_doc_ids.npy')
    tokens=np.load(EXP/'results'/ARMS[0]/'test_doc_tokens.npy')
    for arm in ARMS:
        assert np.array_equal(ids,np.load(EXP/'results'/arm/'test_doc_ids.npy'))
        assert np.array_equal(tokens,np.load(EXP/'results'/arm/'test_doc_tokens.npy'))
    comparisons=[]
    for a,b in itertools.combinations(ARMS,2):
        for metric in ['raw','calibrated']:
            result=paired_bootstrap(np.load(EXP/'results'/a/f'test_doc_{metric}.npy'),
                np.load(EXP/'results'/b/f'test_doc_{metric}.npy'),tokens,
                CFG['seed'],CFG['bootstrap_replicates'])
            comparisons.append(dict(a=a,b=b,metric=metric,**result))
    manifest=json.loads((EXP/'manifest.json').read_text())
    report={'config':CFG,'cohort':manifest,'models':rows,'compilation_checks':checks,
        'paired_comparisons':comparisons,
        'formulas':{'bpt':'-sum(log p(segment observed tokens | supplied length))/(N_tokens * ln(2))',
            'ppl':'exp(-sum(log p)/N_tokens) = 2**bpt',
            'bootstrap_delta':'sum(document_bits_A-document_bits_B)/sum(document_token_counts)',
            'calibration':'p=(1-epsilon)*p_raw+epsilon*p_train_unigram; epsilon selected only on development'},
        'limitations':[
            'Scores condition on supplied segmentation and observed lengths; no boundary or length coding cost is included.',
            'Sentence versus length_control isolates natural boundaries at identical per-document length multisets.',
            'Sentences longer than 50 tokens are split; no lexical tokens are discarded.',
            'Three top initializations share one low-level progressive-growing fit; they do not estimate full training-seed variance.',
            'Equal total group budget does not guarantee identical realized parameter count; checkpoint statistics are retained.',
            'Confidence intervals concern resampled test documents, not model-training variance.'
        ]}
    atomic_json(EXP/'comparison.json',report)
    text=['# Full token-ID progressive-growing reference','',
        'Identical documents, token streams, tokenizer and token budgets in all arms. '
        'Primary scores marginalize all trained heads and require no BERT at inference.','',
        '| Arm | Test bits/token | Test perplexity | Dev-selected unigram mixture |',
        '|---|---:|---:|---:|']
    for arm,row in rows.items():
        raw=row['splits']['test']['raw']
        text.append(f"| {arm} | {raw['bpt']:.6f} | {raw['ppl']:.2f} | {row['backoff_epsilon']:g} |")
    text+=['','BPT = −Σ ln(p)/(N ln 2); PPL = exp(−Σ ln(p)/N). '
        'Numbers rounded to nearest at the displayed decimal places. Padding is marginalized and excluded from N.','',
        '| Paired raw comparison A − B | Δ bits/token | 95% document-bootstrap interval |',
        '|---|---:|---|']
    for c in comparisons:
        if c['metric']!='raw':continue
        lo,hi=c['ci95_percentile_linear']
        text.append(f"| {c['a']} − {c['b']} | {c['delta_bpt_a_minus_b']:.6f} | [{lo:.6f}, {hi:.6f}] |")
    text+=['','Positive Δ means A is worse. Intervals use 5,000 paired document resamples and linear percentile interpolation.','',
        'These are likelihoods conditional on supplied segment lengths, not a complete code for unsegmented raw text. '
        'The length-matched random-boundary arm is therefore essential for interpreting a sentence benefit.','',
        'The three restarts vary only the top model. Full low-level training-seed variance remains unmeasured.']
    (EXP/'REPORT.md').write_text('\n'.join(text)+'\n')
    (EXP/'DONE').write_text('all models scored, compiled and verified\n')
    print('\n'.join(text),flush=True)


if __name__=='__main__':main()
