"""Honest rescoring for restricted-vocab runs.

Replicates per-(cid,pos) support + fallback decisions and the cid-level
unigram backoff, then distributes each OOV test token's shared-bin mass by
backoff proportions:
  honest_bpd = reported_bpd - sum_oov[log2(backoff(tok)) - log2(unseen)] / N
Reads reported tok_val_bpd per cid from a collated TSV.
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cid-cache", required=True)
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--pad-id", type=int, required=True)
    ap.add_argument("--vocab-size", type=int, required=True)
    ap.add_argument("--min-support", type=int, default=8)
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    V, PAD = args.vocab_size, args.pad_id
    trn = np.load(os.path.join(args.data_dir, "data_train.npy"), mmap_mode="r")
    tst = np.load(os.path.join(args.data_dir, "data_test.npy"), mmap_mode="r")
    n_pos = trn.shape[1]
    d = np.load(args.cid_cache)
    cid_trn = np.asarray(d["sentence_cls_ids_trn"]).astype(np.int64)
    cid_val = np.asarray(d["sentence_cls_ids_val"]).astype(np.int64)

    rep = {}
    with open(args.tsv) as f:
        f.readline()
        for line in f:
            p = line.split()
            if len(p) >= 8 and p[7] not in ("", "NaN"):
                try:
                    rep[int(p[0])] = float(p[7])
                except ValueError:
                    pass

    rows = {}
    tot_tok = 0
    tot_hon = 0.0
    for cid, reported in sorted(rep.items()):
        tri = np.flatnonzero(cid_trn == cid)
        tei = np.flatnonzero(cid_val == cid)
        # cid-level backoff unigram (mirrors fit_token_emissions default)
        glob = np.zeros(V, dtype=np.float64)
        for i in tri:
            row = trn[i]
            for p in range(n_pos):
                t = int(row[p])
                if t == PAD or t < 0 or t >= V:
                    continue
                glob[t] += 1.0
        tot = glob.sum()
        backoff = (glob / tot) if tot > 0 else np.full(V, 1.0 / V)
        # per-position support + fallback (mirrors build_pos_vocab_maps)
        support = {}
        restr = np.zeros(n_pos, dtype=bool)
        for p in range(n_pos):
            seen = set()
            n = 0
            for i in tri:
                t = int(trn[i, p])
                if t == PAD or t < 0 or t >= V:
                    continue
                n += 1
                seen.add(t)
            if n >= args.min_count and len(seen) >= args.min_support and len(seen) < V:
                restr[p] = True
                support[p] = seen
        unseen = {}
        for p in np.flatnonzero(restr):
            unseen[p] = max(1.0 - sum(float(backoff[t]) for t in support[p]), 0.0)
        # correction over test OOV tokens
        corr = 0.0
        n_tok = 0
        n_oov = 0
        for j in tei:
            row = tst[j]
            for p in range(n_pos):
                t = int(row[p])
                if t == PAD or t < 0 or t >= V:
                    continue
                n_tok += 1
                if restr[p] and t not in support[p]:
                    b = float(backoff[t])
                    u = float(unseen[p])
                    if b > 0 and u > 0:
                        corr += np.log2(b) - np.log2(u)
                    n_oov += 1
        honest = reported - corr / n_tok if n_tok else float("nan")
        rows[str(cid)] = {
            "tokens": n_tok,
            "reported_bpd": reported,
            "oov_tokens": n_oov,
            "oov_rate": n_oov / n_tok if n_tok else 0.0,
            "honest_bpd": honest,
        }
        tot_tok += n_tok
        tot_hon += honest * n_tok if n_tok else 0.0
        print(
            f"cid {cid}: n={n_tok} reported={reported:.4f} "
            f"oov={n_oov} ({n_oov / n_tok * 100 if n_tok else 0:.1f}%) honest={honest:.4f}",
            flush=True,
        )

    print(f"WEIGHTED honest bpd: {tot_hon / tot_tok:.4f} over {tot_tok} tokens", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"rows": rows, "weighted_honest_bpd": tot_hon / tot_tok}, f, indent=2)


if __name__ == "__main__":
    main()
