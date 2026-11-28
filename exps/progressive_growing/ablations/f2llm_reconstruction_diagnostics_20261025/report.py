from pathlib import Path
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
import argparse
import json
import math
import os
import numpy as np
from core import atomic_json, sha256

EXP = Path(os.environ.get('DIAG_ROOT', Path(__file__).resolve().parent))
CFG = json.loads((EXP / 'config.json').read_text())


def metric(logp, lengths):
    n = int(lengths.sum())
    with localcontext() as ctx:
        ctx.prec = 60
        loss = -sum((Decimal.from_float(float(v)) for v in logp), Decimal(0))
        rate = loss / Decimal(n)
        result = {'nll_nats': str(loss), 'real_tokens': n,
                  'bpt': str(rate / Decimal(2).ln()), 'perplexity_units': str(rate.exp())}
    assert math.isclose(float(loss), -math.fsum(map(float, logp)), rel_tol=1e-12, abs_tol=1e-7)
    return result


def display(value, digits=3):
    return str(Decimal(value).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_EVEN))


def bootstrap(gain_nats, lengths, seed=0):
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(CFG['bootstrap_replicates']):
        ids = rng.integers(0, len(lengths), size=len(lengths))
        values.append(float(gain_nats[ids].sum() / lengths[ids].sum() / math.log(2)))
    return {'gain_bpt_interval': np.quantile(values, [0.025, 0.975]).tolist(),
            'replicates': len(values), 'unit': 'Paired sentences; does not account for article dependence or training-seed variation.'}


def build(scope):
    cids = CFG['pilot_cids'] if scope == 'pilot' else list(range(1, CFG['outer_clusters']+1))
    expected = np.load(EXP / 'data/test_indices.npy')
    all_lengths = np.load(EXP / 'data/test_lengths.npy')
    keys = ['cluster_model', 'cluster_frequency', 'cluster_uniform', 'token_model',
            'direct_token_frequency', 'oracle_assigned', 'reconstruction_assigned_labels']
    buffers = {key: np.full(len(expected), np.nan) for key in keys}
    covered = np.zeros(len(expected), dtype=bool)
    global_bound = np.full(len(expected), -np.inf)
    manifests = []
    for cid in cids:
        folder = EXP / 'components' / str(cid)
        manifest = json.loads((folder / 'DONE.json').read_text())
        assert manifest['config_sha256'] == sha256(EXP / 'config.json')
        manifests.append(manifest)
        with np.load(folder / 'scores.npz') as data:
            idx = data['evaluation_offsets']
            assert np.array_equal(expected[idx], data['indices']) and not covered[idx].any()
            assert np.array_equal(all_lengths[idx], data['lengths'])
            covered[idx] = True
            for key in keys:
                buffers[key][idx] = data[key]
            global_bound = np.maximum(global_bound, data['oracle_global_rows'])
    if scope == 'full':
        assert covered.all(), 'Incomplete component/evaluation coverage'
    assert covered.any()
    selected = np.flatnonzero(covered)
    lengths = all_lengths[selected]
    scores = {key: metric(buffers[key][selected], lengths) for key in keys}
    gains = buffers['cluster_model'][selected] - buffers['cluster_frequency'][selected]
    gain = float(math.fsum(map(float, gains)) / int(lengths.sum()) / math.log(2))
    output = {'scope': scope, 'configuration': CFG, 'components': cids,
              'evaluation_sentences': len(selected), 'evaluation_indices_sha256': sha256(EXP / 'data/test_indices.npy'),
              'scores': scores, 'cluster_gain_vs_independent_bpt': gain,
              'cluster_gain_bootstrap': bootstrap(gains, lengths),
              'head_rule': 'Uniform mixture over all saved inner heads. Outer cluster supplied for paired component diagnostics.',
              'emissions': 'Normalized Float64 count/backoff/floor reference; no reannotation or parameter learning.',
              'limitations': ['Historical validation pool, not untouched test data.',
                  'Pilot is a selected component cohort; it is not a complete model evaluation.',
                  'Oracle values are reconstruction bounds, not probabilities of a normalized language model.',
                  'A good oracle bound does not prove the cluster prior is the sole bottleneck.',
                  'A poor fixed-emission bound does not distinguish compression loss from emission estimation error.',
                  'No causal gain from progressive growing or seed robustness is established.'],
              'formulas': {'oracle': 'U_z(x)=prod_i max_y p(x_i|y,z); U(x)=max_z U_z(x)',
                           'cluster_baseline': 'prod_i (count_i(y|z)+beta)/(N_i(z)+beta*K)',
                           'ppl_units': 'exp(-sum(log_score)/sum(real_tokens))'},
              'rounding': 'Decimal precision 60; independent math.fsum check; only displayed values rounded ties-to-even.'}
    if scope == 'full':
        output['global_oracle_reconstruction_bound'] = metric(global_bound, all_lengths)
        np.save(EXP / 'global_oracle_log_upper.npy', global_bound)
    atomic_json(EXP / f'{scope}_results.json', output)
    text = f'# Reconstruction diagnostics — {scope}\n\n'
    text += f'Evaluated {len(selected)} matched validation-pool sentences from {len(cids)} outer components. '
    text += 'Token and cluster diagnostics use identical sentence indices, native token IDs, and non-padding positions.\n\n'
    text += '| Diagnostic | Bits per real position | Perplexity units |\n|---|---:|---:|\n'
    for key, value in scores.items():
        text += f'| {key} | {display(value["bpt"],4)} | {display(value["perplexity_units"],2)} |\n'
    text += '\nCluster PC and frequency baseline score the same cluster-label target. Token scores are a separate target; their numerical scale cannot be compared directly to cluster scores.\n\n'
    text += f'Cluster-model gain over the independent label-frequency baseline: {gain:.6f} BPT. '
    text += f'Paired sentence-bootstrap interval: {output["cluster_gain_bootstrap"]["gain_bpt_interval"]}.\n\n'
    text += 'The supplied-label reconstruction score uses teacher-derived labels from the complete sentence and is an oracle conditional diagnostic. '
    text += 'The best-label reconstruction bound allows even more favorable labels. Neither is a language-model perplexity.\n\n'
    if scope == 'full':
        value = output['global_oracle_reconstruction_bound']
        text += f'The all-outer-component reconstruction bound is {display(value["perplexity_units"],2)} in perplexity units. '
        text += 'This is a lower bound on attainable token perplexity with these fixed emissions and any normalized prior over the existing latent states.\n\n'
    else:
        text += 'This pilot reports only paired diagnostics within the selected outer components. It makes no claim about a bound for the complete global model.\n\n'
    text += 'The full normalized production-model comparison is saved separately after its existing scoring job completes. '
    text += 'No reference-transformer comparison is inferred from unmatched historical scores.\n'
    (EXP / f'{scope}_report.md').write_text(text)
    print(json.dumps({'scope': scope, 'sentences': len(selected), 'cluster_gain_bpt': gain}), flush=True)


def compare_global():
    base = Path(CFG['matched_benchmark'])
    assert (base / 'scores/PRODUCTION_DONE').exists()
    ours = np.load(EXP / 'data/test_tokens.npy')
    valid = (ours >= 0) & (ours < CFG['vocabulary']) & (ours != CFG['pad_id'])
    assert np.array_equal(np.where(valid, ours, -1), np.load(base / 'data/sentence/test_tokens.npy'))
    assert np.array_equal(np.load(EXP / 'data/test_indices.npy'), np.load(base / 'test_indices.npy'))
    lengths = np.load(EXP / 'data/test_lengths.npy')
    ll = np.load(base / 'scores/production_test_ll.npy').astype(np.float64)
    bound = np.load(EXP / 'global_oracle_log_upper.npy')
    assert ll.shape == bound.shape and np.isfinite(ll).all()
    worst = float(np.max(ll - bound))
    assert worst <= 0.01, ('Global oracle bound violated beyond Float32/Float64 tolerance', worst)
    result = {'production_model': metric(ll, lengths), 'oracle_bound': metric(bound, lengths),
              'max_log_likelihood_minus_bound': worst, 'sequence_log_tolerance_nats': 0.01,
              'exact_matched_indices': True, 'score_source': str(base / 'scores/production_test_ll.npy'),
              'score_sha256': sha256(base / 'scores/production_test_ll.npy'),
              'scope': 'Fully marginalized saved production top model; same original 20,000 benchmark sentences.',
              'interpretation': 'Oracle bound is optimistic and not normalized. A poor bound limits any prior with these emissions; a good bound is inconclusive about cause.'}
    for name in ['sentence_test_ll.npy']:
        path = base / 'scores' / name
        if path.exists():
            ref = np.load(path).astype(np.float64)
            assert ref.shape == ll.shape and np.isfinite(ref).all()
            result['matched_positional_reference'] = metric(ref, lengths)
    atomic_json(EXP / 'global_comparison.json', result)
    (EXP / 'global_comparison.md').write_text('# Global reconstruction comparison\n\n' +
        'Fully marginalized production token perplexity: ' + display(result['production_model']['perplexity_units'],2) +
        '. Oracle reconstruction bound in perplexity units: ' + display(result['oracle_bound']['perplexity_units'],2) +
        '. These use identical original token sequences and real-token counts.\n\n' + result['interpretation'] + '\n')
    print(json.dumps({'global_comparison': 'completed'}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('scope', choices=['pilot', 'full', 'global'])
    a = p.parse_args()
    compare_global() if a.scope == 'global' else build(a.scope)
