from pathlib import Path
import argparse
import json
import math
import os
import time
import numpy as np
from core import Circuit, Emission, atomic_json, atomic_npz, lse, metrics, sha256

EXP = Path(os.environ.get('DIAG_ROOT', Path(__file__).resolve().parent))
CFG = json.loads((EXP / 'config.json').read_text())
BASE = Path(CFG['component_base'])
DATA = Path(CFG['data_source'])


def prepare():
    if (EXP / 'PREPARED.json').exists():
        return
    (EXP / 'data').mkdir(exist_ok=True)
    tr = np.load(DATA / 'data_train.npy', mmap_mode='r')
    va = np.load(DATA / 'data_test.npy', mmap_mode='r')
    md = json.loads((DATA / 'model_metadata.json').read_text())
    assert md['vocab_size'] == CFG['vocabulary'] and md['pad_token_id'] == CFG['pad_id']
    source = Path(CFG['indices_source'])
    assert (source.parent / 'READY_DATA').exists()
    test_ids = np.load(source).astype(np.int64)
    assert len(test_ids) == CFG['evaluation_sentences'] and len(np.unique(test_ids)) == len(test_ids)
    assert test_ids.min() >= 0 and test_ids.max() < len(va)
    cache = BASE / f"global_indep_cls/clusters_{CFG['outer_clusters']}_sentence.npz"
    with np.load(cache) as z:
        ct, cv = z['sentence_cls_ids_trn'].astype(np.int64), z['sentence_cls_ids_val'].astype(np.int64)
    assert len(ct) == len(tr) and len(cv) == len(va)
    assert ct.min() >= 1 and ct.max() <= CFG['outer_clusters']
    train_order = np.argsort(ct, kind='stable')
    train_counts = np.bincount(ct, minlength=CFG['outer_clusters'] + 1)
    val_counts = np.bincount(cv, minlength=CFG['outer_clusters'] + 1)
    val_order = np.argsort(cv, kind='stable')
    np.save(EXP / 'data/train_order.npy', train_order)
    np.save(EXP / 'data/val_order.npy', val_order)
    np.save(EXP / 'data/test_indices.npy', test_ids)
    x = np.asarray(va[test_ids], dtype=np.int32)
    valid = (x >= 0) & (x < CFG['vocabulary']) & (x != CFG['pad_id'])
    lengths = valid.sum(axis=1).astype(np.int64)
    assert np.all(lengths > 0)
    np.save(EXP / 'data/test_tokens.npy', x)
    np.save(EXP / 'data/test_lengths.npy', lengths)
    np.save(EXP / 'data/test_outer.npy', cv[test_ids])
    files = {}
    for p in [DATA / 'data_train.npy', DATA / 'data_test.npy', cache, source]:
        st = p.stat()
        files[str(p)] = {'size': st.st_size, 'mtime_ns': st.st_mtime_ns, 'sha256': sha256(p)}
    atomic_json(EXP / 'PREPARED.json', {
        'train_counts': train_counts.tolist(), 'validation_counts': val_counts.tolist(),
        'train_offsets': np.r_[0, np.cumsum(train_counts)].tolist(),
        'validation_offsets': np.r_[0, np.cumsum(val_counts)].tolist(),
        'files': files, 'indices_array_sha256': sha256(EXP / 'data/test_indices.npy'),
        'evaluation_sentences': len(x), 'real_tokens': int(lengths.sum()),
        'scope': 'Existing deduplicated matched-benchmark validation-pool rows; not a new untouched test set.',
    })
    print('Prepared fixed evaluation indices and read-only data inventory', flush=True)


def inputs(cid):
    info = json.loads((EXP / 'PREPARED.json').read_text())
    ntr = info['train_counts'][cid]
    k = min(CFG['token_clusters'], ntr)
    heads = min(CFG['final_heads'], ntr)
    model = BASE / f"final_pcs/{CFG['task']}/{cid}/final_pc_{heads}.jpc"
    assert model.is_file(), f'Missing required component {cid}: {model}'
    tag = f"cid{cid}_s{CFG['outer_clusters']}"
    caches = [BASE / f'global_indep_cls/clusters_{k}_token_pos{pos}_{tag}.npz'
              for pos in range(1, CFG['positions'] + 1)]
    paths = [model] + caches
    provenance = {}
    for p in paths:
        st = p.stat()
        if p != model:
            assert st.st_mtime_ns <= model.stat().st_mtime_ns, f'Unverified cache newer than model: {p}'
        provenance[str(p)] = {'size': st.st_size, 'mtime_ns': st.st_mtime_ns, 'sha256': sha256(p)}
    return info, ntr, k, model, caches, provenance


def component(cid, smoke=False):
    start = time.monotonic()
    info, ntr, k, model, caches, provenance = inputs(cid)
    folder = EXP / ('smoke' if smoke else 'components') / str(cid)
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / 'DONE.json'
    if done.exists():
        old = json.loads(done.read_text())
        assert old['inputs'] == provenance, f'Inputs changed after evaluation for cid {cid}'
        assert old['config_sha256'] == sha256(EXP / 'config.json')
        return old
    train_order = np.load(EXP / 'data/train_order.npy', mmap_mode='r')
    a, b = info['train_offsets'][cid:cid+2]
    xt = np.asarray(np.load(DATA / 'data_train.npy', mmap_mode='r')[train_order[a:b]])
    assert len(xt) == ntr
    tx = np.load(EXP / 'data/test_tokens.npy')
    if smoke:
        tx = tx[:min(32, len(tx))]
    valid = (tx >= 0) & (tx < CFG['vocabulary']) & (tx != CFG['pad_id'])
    lengths = valid.sum(axis=1).astype(np.int64)
    test_ids = np.load(EXP / 'data/test_indices.npy')[:len(tx)]
    assigned = np.load(EXP / 'data/test_outer.npy')[:len(tx)]
    selected = np.flatnonzero(assigned == cid)
    # Smoke additionally evaluates real held-out rows of the selected group.
    if smoke:
        order = np.load(EXP / 'data/val_order.npy', mmap_mode='r')
        a, b = info['validation_offsets'][cid:cid+2]
        test_ids = np.asarray(order[a:min(a+8, b)])
        assert len(test_ids) > 0
        tx = np.asarray(np.load(DATA / 'data_test.npy', mmap_mode='r')[test_ids])
        valid = (tx >= 0) & (tx < CFG['vocabulary']) & (tx != CFG['pad_id'])
        lengths = valid.sum(axis=1).astype(np.int64)
        selected = np.arange(len(tx))
    # Cache validation rows follow ascending original dataset order inside cid.
    vo = np.load(EXP / 'data/val_order.npy', mmap_mode='r')
    a, b = info['validation_offsets'][cid:cid+2]
    group_val_rows = np.asarray(vo[a:b])
    offsets = np.searchsorted(group_val_rows, test_ids[selected])
    assert np.array_equal(group_val_rows[offsets], test_ids[selected])
    real_train = (xt >= 0) & (xt < CFG['vocabulary']) & (xt != CFG['pad_id'])
    backoff = np.bincount(xt[real_train], minlength=CFG['vocabulary']).astype(np.float64)
    assert backoff.sum() > 0
    backoff /= backoff.sum()
    pc = Circuit(model)
    assert set(pc.leaves) == set(range(CFG['positions']))
    for ids in pc.leaves.values():
        assert all(len(pc.nodes[i][2]) == k for i in ids)
    missing = pc.evaluate(np.full((1, CFG['positions']), -1, dtype=np.int64))
    assert np.max(np.abs(missing)) < 1e-10
    yval = np.full((len(selected), CFG['positions']), -1, dtype=np.int64)
    token_leaf = {}
    oracle_log = np.zeros(len(tx), dtype=np.float64)
    assigned_reconstruction = np.zeros(len(selected), dtype=np.float64)
    frequency_log = np.zeros(len(selected), dtype=np.float64)
    uniform_log = np.zeros(len(selected), dtype=np.float64)
    direct_token_log = np.zeros(len(selected), dtype=np.float64)
    checks = []
    for pos, path in enumerate(caches):
        with np.load(path) as z:
            yt = z['sentence_cls_ids_trn'].astype(np.int64) - 1
            yv = z['sentence_cls_ids_val'].astype(np.int64) - 1
        assert len(yt) == ntr and len(yv) == len(group_val_rows)
        assert yt.min() >= 0 and yt.max() < k and yv.min() >= 0 and yv.max() < k
        keep = real_train[:, pos]
        emission = Emission(xt[keep, pos], yt[keep], k, backoff,
                            alpha=CFG['emission_alpha'], floor=CFG['emission_floor'])
        maximum = emission.maximum()
        pv = valid[:, pos]
        oracle_log[pv] += np.log(maximum[tx[pv, pos]])
        # Label and actual-token scores use exactly the same selected sentences.
        seen = valid[selected, pos]
        labels = yv[offsets]
        yval[seen, pos] = labels[seen]
        yc = np.bincount(yt[keep], minlength=k).astype(np.float64)
        beta = CFG['frequency_pseudocount']
        q = (yc + beta) / (yc.sum() + beta * k)
        frequency_log[seen] += np.log(q[labels[seen]])
        uniform_log[seen] -= math.log(k)
        # A directly estimated position-token frequency baseline gives context
        # for the reconstruction diagnostics; it is not the cluster baseline.
        xc = np.bincount(xt[keep, pos], minlength=CFG['vocabulary']).astype(float)
        qx = (xc + beta) / (xc.sum() + beta * CFG['vocabulary'])
        direct_token_log[seen] += np.log(qx[tx[selected[seen], pos]])
        if len(selected):
            tokens, inv = np.unique(tx[selected[seen], pos], return_inverse=True)
            phi = emission.lookup(tokens)
            assigned_reconstruction[seen] += np.log(phi[labels[seen], inv])
            for leaf in pc.leaves[pos]:
                arr = np.zeros(len(selected), dtype=np.float64)
                if len(tokens):
                    p = np.exp(pc.nodes[leaf][2]) @ phi
                    assert np.all(p > 0)
                    arr[seen] = np.log(p[inv])
                token_leaf[leaf] = arr
        if pos in [0, CFG['positions'] - 1]:
            checks.append({'position': pos, **emission.check_dense([0, k-1, int(np.argmax(emission.n))])})
            ids = np.unique(np.r_[tx[pv, pos][:64], [0, CFG['vocabulary']-1]])
            assert np.allclose(maximum[ids], emission.lookup(ids).max(axis=0), rtol=1e-12, atol=1e-15)
        if pos % 10 == 0:
            print(json.dumps({'cid': cid, 'position_finished': pos+1, 'seconds': time.monotonic()-start}), flush=True)
    cluster_ll = pc.evaluate(yval, batch=CFG['batch_size']) if len(selected) else np.empty((0, len(pc.heads)))
    token_ll = pc.evaluate(yval, token_leaf, batch=CFG['batch_size']) if len(selected) else np.empty((0, len(pc.heads)))
    cluster_mix = lse(cluster_ll, axis=1) - math.log(len(pc.heads)) if len(selected) else np.empty(0)
    token_mix = lse(token_ll, axis=1) - math.log(len(pc.heads)) if len(selected) else np.empty(0)
    if len(selected):
        assert np.all(token_ll <= oracle_log[selected, None] + 1e-7), 'Oracle bound violated'
        assert np.all(assigned_reconstruction <= oracle_log[selected] + 1e-7)
    # Scientific input files must remain unchanged throughout this evaluation.
    for p, st in provenance.items():
        assert Path(p).stat().st_mtime_ns == st['mtime_ns'] and Path(p).stat().st_size == st['size']
    atomic_npz(folder / 'scores.npz', indices=test_ids[selected], evaluation_offsets=selected,
               lengths=lengths[selected], oracle_global_rows=oracle_log,
               oracle_assigned=oracle_log[selected], reconstruction_assigned_labels=assigned_reconstruction,
               cluster_model=cluster_mix, cluster_frequency=frequency_log, cluster_uniform=uniform_log,
               token_model=token_mix, direct_token_frequency=direct_token_log,
               token_heads=token_ll, cluster_heads=cluster_ll)
    summary = {'cid': cid, 'training_sentences': ntr, 'matched_evaluation_sentences': len(selected),
               'k': k, 'heads': len(pc.heads), 'nodes': len(pc.nodes), 'inputs': provenance,
               'config_sha256': sha256(EXP / 'config.json'), 'all_missing_max_log_error': float(abs(missing).max()),
               'max_checkpoint_log_normalization_correction': pc.max_normalization_correction,
               'independent_emission_checks': checks, 'elapsed_seconds': time.monotonic()-start,
               'head_rule': 'Uniform normalized mixture over all saved inner heads; outer cluster supplied.',
               'arithmetic': 'Normalized Float64 reference to original alpha=1, floor=1e-9 emissions; checked against Float32 row construction.'}
    if len(selected):
        summary['metrics'] = {name: metrics(value, lengths[selected]) for name, value in [
            ('cluster_pc', cluster_mix), ('cluster_frequency', frequency_log), ('cluster_uniform', uniform_log),
            ('token_pc_conditional', token_mix), ('token_frequency_conditional', direct_token_log),
            ('oracle_reconstruction_bound', oracle_log[selected]), ('supplied_label_reconstruction', assigned_reconstruction)]}
    atomic_json(done, summary)
    print(json.dumps({'cid': cid, 'DONE': True, 'elapsed_seconds': summary['elapsed_seconds']}), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'smoke', 'component'])
    parser.add_argument('--cid', type=int)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare()
    elif args.stage == 'smoke':
        prepare()
        component(CFG['smoke_cid'], smoke=True)
        atomic_json(EXP / 'SMOKE_PASS.json', {'passed': True, 'cid': CFG['smoke_cid'],
                    'unit_tests': 'Separate tests.py is run before this stage by smoke.sh'})
    else:
        assert (EXP / 'SMOKE_PASS.json').exists()
        assert args.cid is not None and 1 <= args.cid <= CFG['outer_clusters']
        component(args.cid)


if __name__ == '__main__':
    main()
