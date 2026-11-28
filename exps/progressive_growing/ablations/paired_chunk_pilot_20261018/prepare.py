"""Training-only preprocessing for a paired, full-token-vocabulary pilot."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np

SEED = 20261018
REPO = Path('/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg')
EXP = Path(__file__).resolve().parent
SOURCE = REPO / 'exps/LVD_for_wikitext/data/data_wikitext/1M_bert_chunk_suffix'


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def unique_rows(a, n, rng, excluded):
    selected = []
    for i in rng.permutation(len(a)):
        key = np.asarray(a[i], dtype=np.int32).tobytes()
        if key in excluded:
            continue
        excluded.add(key)
        selected.append(int(i))
        if len(selected) == n:
            return np.array(sorted(selected), dtype=np.int64)
    raise ValueError('Not enough unique chunks')


def km_fit_predict(train, dev, k, seed):
    import faiss
    train = np.ascontiguousarray(train, dtype=np.float32)
    dev = np.ascontiguousarray(dev, dtype=np.float32)
    model = faiss.Kmeans(train.shape[1], k, niter=25, nredo=1, seed=seed, gpu=False)
    model.train(train)
    tr = model.index.search(train, 1)[1].ravel().astype(np.int32) + 1
    dv = model.index.search(dev, 1)[1].ravel().astype(np.int32) + 1
    assert len(np.unique(tr)) == k
    return tr, dv, model.centroids


def build_sources():
    source = EXP/'upstream/exps/progressive_growing'
    hashes = {}
    for arm in ['old', 'cluster', 'direct']:
        work = EXP/'work'/arm
        (work/'src').mkdir(parents=True, exist_ok=True)
        (work/'model').mkdir(exist_ok=True)
        for f in ['split.jl', 'evaluation_result.jl', 'pg_config.jl']:
            src = source/'model'/f
            if not src.exists():
                src = REPO/'exps/progressive_growing/model'/f
            shutil.copyfile(src, work/'model'/f)
            hashes[f] = hashlib.sha256(src.read_bytes()).hexdigest()
        km = (source/'src/kmeans.py').read_text()
        assert 'kmeans.niter = 25' in km
        km = km.replace('kmeans.niter = 25', f'kmeans.seed = {SEED}\n    kmeans.niter = 25')
        (work/'src/kmeans.py').write_text(km)
        if arm == 'old':
            original = (source/'parallel_PG.jl').read_text()
            patched = original.split('\nstart_cid = parse(Int, ARGS[1])')[0]
            assert 'trn_head_mask_gpu, 50;' in patched
            patched = patched.replace('trn_head_mask_gpu, 50;', 'trn_head_mask_gpu, parse(Int, get(ENV, "PILOT_EPOCHS", "10"));')
        else:
            original = (source/'parallel_PG_sentence.jl').read_text()
            patched = original.split('\nif get(ENV, "PG_NO_MAIN", "0") != "1"')[0]
            line = 'metadata_path = joinpath("..", "LVD_for_wikitext", "data", "data_$(dataset_label)", data_tag, "model_metadata.json")'
            assert line in patched
            patched = patched.replace(line, 'metadata_path = joinpath(ENV["PAIR_EXP"], "data", "model_metadata.json")')
            # Same initial HCLT structure in both chunk arms, learned on the
            # same small cluster alphabet. Raw-token Chow-Liu would allocate
            # a V-by-V table per position pair and is infeasible at V=50368.
            line = '        token_cid_datasets = []'
            assert patched.count(line) == 1
            patched = patched.replace(line, line + '\n        structure_cid_datasets = []')
            line = '            push!(token_cid_datasets, Array(token_cid_dataset))'
            assert patched.count(line) == 1
            patched = patched.replace(line, line + '\n            push!(structure_cid_datasets, Array(trn_token_cids[trn_cls_ids.==cid, :]))')
            line = 'joined_hclt(token_cid_datasets, config.num_hclt_latents; num_cats=obs_cats, input_type=Categorical)'
            assert patched.count(line) == 1
            patched = patched.replace(line, 'joined_hclt(structure_cid_datasets, config.num_hclt_latents; num_cats=config.num_token_clusters, input_type=Categorical)')
            line = '        fresh = fresh[1:num_init_clusters]'
            assert patched.count(line) == 1
            patched = patched.replace(line, line + '\n        if config.use_direct_tokens\n            for pc in fresh\n                foreach(pc) do node\n                    if isinput(node)\n                        node.dist = Categorical(vocab_size)\n                    end\n                end\n            end\n        end')
            line = '    mhbpc_tok = CuMultiHeadBitsProbCircuit(token_pcs)'
            assert patched.count(line) == 1
            patched = patched.replace(line, '    mkpath("token_models")\n    write_mhpc(joinpath("token_models", "$(global_task_id).jpc"), token_pcs)\n' + line)
        (work/'pg.jl').write_text(patched)
        hashes[arm+'_original'] = hashlib.sha256(original.encode()).hexdigest()
        hashes[arm+'_patched'] = hashlib.sha256(patched.encode()).hexdigest()
    (EXP/'source_hashes.json').write_text(json.dumps(hashes, indent=2))


def main():
    build_sources()
    out = EXP/'data'
    if (out/'READY').exists():
        print('Prepared data exists; keeping immutable split', flush=True)
        return
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    raw_train = np.load(SOURCE/'data_train.npy', mmap_mode='r')
    raw_val = np.load(SOURCE/'data_test.npy', mmap_mode='r')
    excluded = set()
    selections = {
        'train': unique_rows(raw_train, 8192, rng, excluded),
        'dev': unique_rows(raw_val, 2048, rng, excluded),
        'test': unique_rows(raw_val, 2048, rng, excluded),
    }
    meta = json.loads((SOURCE/'model_metadata.json').read_text())
    assert meta['chunk_size'] == 32 and meta['annotation'] == 'bert_chunk_suffix'
    manifest = {'seed': SEED, 'source': str(SOURCE), 'metadata': meta, 'splits': {}, 'git_head': subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(), 'tracked_diff_sha256': hashlib.sha256(subprocess.check_output(['git','diff'],cwd=REPO)).hexdigest(),
                'test_policy': 'test tokens only; no test embeddings, cluster labels, fitting or checkpoint selection',
                'caveat': 'exploratory pilot within an already used validation pool; no parameter-budget match'}
    for split, idx in selections.items():
        src = raw_train if split == 'train' else raw_val
        tokens = np.array(src[idx], dtype=np.int32)
        assert tokens.shape == (len(idx), 32)
        assert tokens.min() >= 0 and tokens.max() < meta['vocab_size']
        assert not np.any(tokens == meta['pad_token_id']), 'fixed full chunks must not contain padding'
        np.save(out/f'{split}_tokens.npy', tokens)
        np.save(out/f'{split}_source_indices.npy', idx)
        manifest['splits'][split] = {'n_chunks': len(idx), 'n_tokens': tokens.size,
            'source_split': 'train' if split == 'train' else 'test',
            'tokens_sha256': sha_array(tokens), 'indices_sha256': sha_array(idx)}
        if split != 'test':
            source_split = 'train' if split == 'train' else 'test'
            for kind in ['tokenfeat', 'sentencefeat']:
                a = np.load(SOURCE/f'{kind}_{source_split}.npy', mmap_mode='r')
                a = np.array(a[idx], dtype=np.float32)
                assert np.isfinite(a).all()
                np.save(out/f'{split}_{kind}.npy', a)
                manifest['splits'][split][kind+'_sha256'] = sha_array(a)
        print(f'prepared {split}: {tokens.shape}', flush=True)
    (out/'model_metadata.json').write_text(json.dumps(meta, indent=2))
    train_f = np.load(out/'train_tokenfeat.npy', mmap_mode='r')
    dev_f = np.load(out/'dev_tokenfeat.npy', mmap_mode='r')
    old_tr, old_dv = [], []
    for pos in range(32):
        tr, dv, centroids = km_fit_predict(train_f[:, pos], dev_f[:, pos], 8, SEED+pos)
        old_tr.append(tr); old_dv.append(dv)
        np.save(out/f'old_centroids_pos{pos+1}.npy', centroids)
        print(f'old position clustering {pos+1}/32', flush=True)
    np.save(out/'old_train_labels.npy', np.stack(old_tr, axis=1))
    np.save(out/'old_dev_labels.npy', np.stack(old_dv, axis=1))
    tr, dv, centroids = km_fit_predict(np.load(out/'train_sentencefeat.npy'), np.load(out/'dev_sentencefeat.npy'), 4, SEED)
    np.save(out/'outer_train_labels.npy', tr); np.save(out/'outer_dev_labels.npy', dv)
    np.save(out/'outer_centroids.npy', centroids)
    manifest['outer_train_counts'] = np.bincount(tr, minlength=5)[1:].tolist()
    for cid in range(1, 5):
        ti = np.flatnonzero(tr == cid); di = np.flatnonzero(dv == cid)
        assert len(ti) >= 64 and len(di) > 0
        tlabels, dlabels = [], []
        for pos in range(32):
            t, d, _ = km_fit_predict(train_f[ti, pos], dev_f[di, pos], 16, SEED+1000*cid+pos)
            tlabels.append(t); dlabels.append(d)
        np.save(out/f'cid{cid}_train_token_labels.npy', np.stack(tlabels, axis=1))
        np.save(out/f'cid{cid}_dev_token_labels.npy', np.stack(dlabels, axis=1))
        print(f'new token clustering cid={cid}/4', flush=True)
    (EXP/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (out/'READY').write_text('complete\n')


if __name__ == '__main__':
    main()
