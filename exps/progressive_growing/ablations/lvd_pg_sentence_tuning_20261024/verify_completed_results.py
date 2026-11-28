"""Read-only numerical audit of completed development results; never scores confirmation."""
from pathlib import Path
from decimal import Decimal, localcontext
import hashlib
import json
import math
import os
import numpy as np
from scipy.special import logsumexp

root = Path(os.environ.get('TUNE_ROOT', Path(__file__).resolve().parent))
summary = json.loads((root / 'screen_results.json').read_text())
inventory = json.loads((root / 'data_inventory.json').read_text())
smoke = json.loads((root / 'SMOKE_PASS.json').read_text())
assert hashlib.sha256((root / 'engine/pg.jl').read_bytes()).hexdigest() == smoke['source_sha256']
rows = []
reference_lengths = {}
for result in sorted(summary['results'], key=lambda x: x['name'] != 'baseline'):
    work = root / 'runs' / result['name']
    done = json.loads((work / 'DONE.json').read_text())
    manifest = json.loads((work / 'manifest.json').read_text())
    assert done['cids'] == manifest['cids'] == inventory['screen_cids']
    assert done['source_sha256'] == manifest['source_sha256'] == smoke['source_sha256']
    assert done['evidence_sha256'] == hashlib.sha256((root / 'evidence.jl').read_bytes()).hexdigest()
    assert done['data_inventory_sha256'] == hashlib.sha256((root / 'data_inventory.json').read_bytes()).hexdigest()
    losses, counts, groups = [], [], []
    for entry in result['per_cluster']:
        cid = entry['cid']
        with np.load(work / 'evidence' / f'{cid}.npz') as z:
            assert int(z['cid']) == cid
            assert all(np.isfinite(z[k]).all() for k in z.files)
            expected = inventory['screen_counts'][str(cid)]
            assert z['train_ll'].shape[0] == expected['train']
            assert z['validation_ll'].shape[0] == expected['validation']
            lengths = z['validation_lengths'][::2]
            if cid not in reference_lengths:
                reference_lengths[cid] = lengths.copy()
            assert np.array_equal(lengths, reference_lengths[cid])
            weights = np.asarray(entry['head_weights'], dtype=np.float64)
            assert (weights > 0).all() and abs(math.fsum(weights) - 1) < 1e-12
            # Read development likelihoods only. Finiteness above is not a score inspection.
            dev = np.asarray(z['validation_ll'][::2], dtype=np.float64)
            loss = -math.fsum(logsumexp(dev + np.log(weights), axis=1))
            count = int(lengths.sum())
            assert count == entry['tokens']
            assert math.isclose(loss, entry['negative_log_likelihood_nats'], rel_tol=1e-13)
            losses.append(Decimal(str(loss)))
            counts.append(count)
            groups.append({'cid': cid, 'nll_nats': loss, 'tokens': count})
    assert [g['cid'] for g in groups] == inventory['screen_cids']
    with localcontext() as ctx:
        ctx.prec = 60
        total, count = sum(losses), sum(counts)
        bpt = total / (Decimal(count) * Decimal(2).ln())
        assert count == result['tokens']
        assert math.isclose(float(bpt), result['development_bpt'], rel_tol=1e-13)
        rows.append({'name': result['name'], 'bpt_decimal': str(bpt), 'nll_nats_decimal': str(total),
                     'tokens': count, 'per_group': groups})
base = next(r for r in rows if r['name'] == 'baseline')
with localcontext() as ctx:
    ctx.prec = 60
    for row in rows:
        gain = Decimal(base['bpt_decimal']) - Decimal(row['bpt_decimal'])
        row['gain_vs_control_bpt_decimal'] = str(gain)
        row['gain_display_3dp'] = str(gain.quantize(Decimal('0.001')))
out = {
    'formula': 'L=sum(-logsumexp(head_ll+log(training-fitted weights))); BPT=L/(N*ln(2)); gain=BPT_control-BPT_trial.',
    'assumptions': 'Same development rows and nonpadding token counts; fixed outer groups; normalized head weights already fitted on training only. Historical validation exposure. This is conditional screening, not global PPL.',
    'rounding': 'Float64 per-row SciPy likelihoods and math.fsum; independent 60-digit Decimal aggregate. Display only: ROUND_HALF_EVEN to 0.001 BPT.',
    'confirmation_scores_inspected': False,
    'historical_baseline_reproduction_established': False,
    'conclusion_scope': 'Numerical audit of completed seed-0 screening runs only; no optimality, confirmation, or cross-seed claim.',
    'results': rows,
}
print(json.dumps(out, indent=2))
