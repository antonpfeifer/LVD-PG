"""Test 1: does the sentence partition carry signal for token prediction?

Compares test cross-entropy (bits/token) of:
  A) global per-position unigram tables (no partition), vs
  B) per-sentence-cid per-position unigram tables (the partition),
both with add-alpha smoothing, on the 10M F2LLM data.

If B is barely better than A, the sentence layer adds no signal.
C also mirrors production more closely: per-(sentence-cid, token-cluster,
position) tables, evaluated with oracle (assigned) token clusters.
"""
import argparse
import json
import os

import numpy as np


def load_cids(path):
    d = np.load(path)
    trn = np.asarray(d["sentence_cls_ids_trn"]).astype(np.int64)
    val = np.asarray(
        d["sentence_cls_ids_val"] if "sentence_cls_ids_val" in d else d["sentence_cls_ids_trn"][:0]
    ).astype(np.int64)
    return trn, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cid-cache", required=True)
    ap.add_argument("--pad-id", type=int, required=True)
    ap.add_argument("--vocab-size", type=int, required=True)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--max-test", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    trn = np.load(os.path.join(args.data_dir, "data_train.npy"), mmap_mode="r")
    tst = np.load(os.path.join(args.data_dir, "data_test.npy"), mmap_mode="r")
    n_pos = trn.shape[1]
    assert tst.shape[1] == n_pos
    cid_trn, cid_val = load_cids(args.cid_cache)
    assert len(cid_trn) == trn.shape[0], (len(cid_trn), trn.shape[0])
    assert len(cid_val) == tst.shape[0], (len(cid_val), tst.shape[0])
    V, PAD, A = args.vocab_size, args.pad_id, args.alpha

    n_test = tst.shape[0] if args.max_test is None else min(args.max_test, tst.shape[0])
    print(f"train {trn.shape} test {tst.shape} positions {n_pos} cids {cid_trn.max()} alpha {A} n_test {n_test}", flush=True)

    # global per-position counts
    glob = np.zeros((n_pos, V), dtype=np.float64)
    for i in range(trn.shape[0]):
        row = trn[i]
        for p in range(n_pos):
            t = int(row[p])
            if t == PAD or t < 0 or t >= V:
                continue
            glob[p, t] += 1.0
    glob_n = glob.sum(axis=1, keepdims=True)
    glob_logp = np.log((glob + A / V) / (glob_n + A) + 1e-300) / np.log(2.0)  # bits, negative

    # per-cid per-position counts, STREAMED one cid at a time (a dense
    # [cids x pos x vocab] float64 would OOM: 400*50*151k*8B = 24GB per map).
    test_cids = np.unique(cid_val[:n_test])
    ce_cid = 0.0
    for c in test_cids:
        c = int(c)
        tmask = cid_trn == c
        cnt = np.zeros((n_pos, V), dtype=np.float64)
        nn = np.zeros((n_pos, 1), dtype=np.float64)
        idx = np.flatnonzero(tmask)
        for i in idx:
            row = trn[i]
            for p in range(n_pos):
                t = int(row[p])
                if t == PAD or t < 0 or t >= V:
                    continue
                cnt[p, t] += 1.0
                nn[p, 0] += 1.0
        lp = np.log((cnt + A / V) / (nn + A) + 1e-300) / np.log(2.0)
        vemask = (cid_val[:n_test] == c)
        for j in np.flatnonzero(vemask):
            row = tst[j]
            for p in range(n_pos):
                t = int(row[p])
                if t == PAD or t < 0 or t >= V:
                    continue
                ce_cid -= float(lp[p, t])
        del cnt, nn, lp

    # evaluate global tables (ce_cid was accumulated in the streaming loop above)
    tot_tok = 0
    ce_glob = 0.0
    for i in range(n_test):
        row = tst[i]
        for p in range(n_pos):
            t = int(row[p])
            if t == PAD or t < 0 or t >= V:
                continue
            tot_tok += 1
            ce_glob -= float(glob_logp[p, t])
    res = {
        "n_test_tokens": tot_tok,
        "global_bits_per_token": ce_glob / tot_tok,
        "percid_bits_per_token": ce_cid / tot_tok,
        "gain_bits": ce_glob / tot_tok - ce_cid / tot_tok,
    }
    print(json.dumps(res, indent=2), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
