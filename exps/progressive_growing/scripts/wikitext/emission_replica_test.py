"""Test 1b: production emission layer, exactly replicated, evaluated assigned.

Replicates fit_token_emissions (alpha smoothing + global-unigram backoff +
1e-9 floor) per (sentence-cid, position, token-cluster) for the given cids,
evaluates test tokens with oracle token clusters from the FAISS caches.

Together with test 1 (global vs per-cid unigrams) and the production
token-eval logs (mixture over HCLT heads), this decomposes:
  global unigram -> per-cid unigram -> per-(cid,tokcluster) assigned
  -> production mixture.
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--cid-cache", required=True)
    ap.add_argument("--cids", default="108,201,212,263,165,172,227,114,235,283")
    ap.add_argument("--token-clusters", type=int, default=200)
    ap.add_argument("--pad-id", type=int, required=True)
    ap.add_argument("--vocab-size", type=int, required=True)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cids = [int(s) for s in args.cids.split(",") if s.strip()]
    V, PAD, A, K = args.vocab_size, args.pad_id, args.alpha, args.token_clusters

    trn = np.load(os.path.join(args.data_dir, "data_train.npy"), mmap_mode="r")
    tst = np.load(os.path.join(args.data_dir, "data_test.npy"), mmap_mode="r")
    n_pos = trn.shape[1]
    d = np.load(args.cid_cache)
    cid_trn = np.asarray(d["sentence_cls_ids_trn"]).astype(np.int64)
    cid_val = np.asarray(d["sentence_cls_ids_val"]).astype(np.int64)

    # global unigram backoff (train, pads excluded)
    glob = np.zeros(V, dtype=np.float64)
    total = 0.0
    for i in range(trn.shape[0]):
        row = trn[i]
        for p in range(n_pos):
            t = int(row[p])
            if t == PAD or t < 0 or t >= V:
                continue
            glob[t] += 1.0
            total += 1.0
    backoff = (glob / total).astype(np.float32) if total > 0 else np.full(V, 1.0 / V, np.float32)

    per_cid = {}
    grand_tok = 0
    grand_ce = 0.0
    for cid in cids:
        tri = np.flatnonzero(cid_trn == cid)
        tei = np.flatnonzero(cid_val == cid)
        tok_ce = 0.0
        tok_n = 0
        for pos in range(1, n_pos + 1):
            fn = os.path.join(args.cache_dir, f"clusters_{K}_token_pos{pos}_cid{cid}.npz")
            if not os.path.isfile(fn):
                # production falls back to fewer clusters for tiny cids; skip
                continue
            dd = np.load(fn)
            ctr = np.asarray(dd["sentence_cls_ids_trn"]).astype(np.int64)  # 1-based
            cte = np.asarray(dd["sentence_cls_ids_val"]).astype(np.int64)
            counts = np.zeros((K, V), dtype=np.float64)
            n_cell = np.zeros(K, dtype=np.float64)
            for ii, i in enumerate(tri):
                t = int(trn[i, pos - 1])
                if t == PAD or t < 0 or t >= V:
                    continue
                c = int(ctr[ii]) - 1
                if 0 <= c < K:
                    counts[c, t] += 1.0
                    n_cell[c] += 1.0
            # replicate julia smoothing exactly (float32-ish, floor, renorm)
            tables = np.empty((K, V), dtype=np.float64)
            for c in range(K):
                n = n_cell[c]
                if n == 0:
                    out = np.maximum(backoff.astype(np.float64), 1e-9)
                else:
                    denom = n + A
                    out = np.maximum((counts[c] + A * backoff) / denom, 1e-9)
                out /= out.sum()
                tables[c] = out
            logt = np.log(tables + 1e-300) / np.log(2.0)
            for jj, j in enumerate(tei):
                t = int(tst[j, pos - 1])
                if t == PAD or t < 0 or t >= V:
                    continue
                c = int(cte[jj]) - 1
                if 0 <= c < K:
                    tok_ce -= float(logt[c, t])
                    tok_n += 1
        per_cid[str(cid)] = {"tokens": tok_n, "bits_per_token": tok_ce / tok_n if tok_n else float("nan")}
        grand_tok += tok_n
        grand_ce += tok_ce
        print(f"cid {cid}: tokens {tok_n} assigned-emission bpt {tok_ce / tok_n if tok_n else float('nan'):.4f}", flush=True)

    res = {
        "cids": cids,
        "total_tokens": grand_tok,
        "assigned_emission_bits_per_token": grand_ce / grand_tok if grand_tok else float("nan"),
        "per_cid": per_cid,
    }
    print(json.dumps(res, indent=2), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
