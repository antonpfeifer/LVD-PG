"""Canonical word-level WikiText-2 and training-only BERT suffix labels."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import urllib.request
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
STATES = [128, 256, 512, 750, 1024, 1250]
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
# Pin the benchmark text source separately in manifest after checking commit.
TEXT_BASE = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def corpus():
    DATA.mkdir(exist_ok=True)
    manifest = DATA / "manifest.json"
    if manifest.exists():
        print(manifest.read_text(), flush=True)
        return
    texts, vocab, names = {}, {}, []
    for split, filename in [("train", "train"), ("valid", "valid"), ("test", "test")]:
        path = DATA / f"{split}.txt"
        if not path.exists():
            urllib.request.urlretrieve(f"{TEXT_BASE}/{filename}.txt", path)
        words = []
        for line in path.read_text().splitlines():
            words.extend(line.split() + ["<eos>"])
        for word in words:
            if word not in vocab:
                vocab[word] = len(names)
                names.append(word)
        texts[split] = words
    counts = {}
    for split, words in texts.items():
        ids = np.asarray([vocab[w] for w in words], dtype=np.int32)
        np.save(DATA / f"{split}.npy", ids)
        counts[split] = {"words": len(ids), "windows": len(ids) - 31,
                         "sha256_text": sha(DATA / f"{split}.txt"),
                         "sha256_ids": sha(DATA / f"{split}.npy")}
    (DATA / "vocab.json").write_text(json.dumps(names))
    train_vocabulary = set(texts["train"])
    spec = {"text_source": TEXT_BASE, "vocab": len(names),
            "train_only_vocab": len(train_vocabulary), "splits": counts,
            "vocabulary_rule": "Canonical PyTorch benchmark lexicon enumerates train, valid, test words; no held-out frequencies used. One <eos> per line, including empty lines.",
            "window": 32, "stride": 1,
            "bert_model": "google-bert/bert-base-uncased", "bert_revision": BERT_REVISION,
            "annotation": "Each suffix independently encoded; mean of final hidden subword states, excluding BERT specials and padding. Training windows only.",
            "kmeans": {"iterations": 20, "restarts": 1, "max_training_points_per_state": 256,
                       "assignment": "all training windows", "arithmetic": "Float32; TF32 disabled"}}
    # A lexicon mismatch must be investigated before calling this paper-scale.
    if len(names) != 33278:
        raise ValueError(f"Expected paper vocabulary 33278, got {len(names)}")
    for k in STATES:
        labels = np.lib.format.open_memmap(DATA / f"labels_h{k}.npy", mode="w+", dtype=np.int16,
                                          shape=(counts["train"]["windows"], 32))
        labels[:] = -1
        labels.flush()
    manifest.write_text(json.dumps(spec, indent=2) + "\n")
    print(json.dumps(spec, indent=2), flush=True)


def nearest(features, centers, batch=8192):
    out = np.empty(len(features), dtype=np.int16)
    norms = (centers * centers).sum(1)
    for start in range(0, len(features), batch):
        x = torch.as_tensor(np.array(features[start:start + batch], dtype=np.float32), device="cuda")
        distances = (x * x).sum(1, keepdim=True) + norms - 2 * x @ centers.T
        out[start:start + len(x)] = distances.argmin(1).cpu().numpy()
    return out


def cluster(features, k, position, seed):
    rng = np.random.default_rng(seed + position)
    sample = rng.choice(len(features), min(len(features), k * 256), replace=False)
    # A fixed random subset is used only to fit centroids; every row is labelled.
    x = torch.as_tensor(np.array(features[sample], dtype=np.float32), device="cuda")
    init = rng.choice(len(sample), k, replace=False)
    centers = x[torch.as_tensor(init, device="cuda")].clone()
    best_dist = None
    for iteration in range(20):
        sums, counts = torch.zeros_like(centers), torch.zeros(k, device="cuda")
        objective = 0.
        for start in range(0, len(x), 8192):
            b = x[start:start + 8192]
            d = (b * b).sum(1, keepdim=True) + (centers * centers).sum(1) - 2 * b @ centers.T
            values, ids = d.min(1)
            sums.index_add_(0, ids, b)
            counts.index_add_(0, ids, torch.ones_like(values))
            objective += values.sum().item()
        good = counts > 0
        centers[good] = sums[good] / counts[good, None]
        # Empty centers are restarted from a deterministic training sample.
        empty = int((~good).sum().item())
        if empty:
            centers[~good] = x[torch.as_tensor(rng.choice(len(x), empty, replace=False), device="cuda")]
        best_dist = objective / len(x)
    labels = nearest(features, centers)
    np.save(DATA / f"centers_h{k}_pos{position:02}.npy", centers.cpu().numpy())
    return labels, {"fit_points": len(sample), "objective": best_dist,
                    "nonempty_clusters": int(len(np.unique(labels)))}


def tokenize_suffix_batch(tokenizer, texts, diagnostic=None):
    kwargs = dict(padding=True, truncation=False, return_special_tokens_mask=True,
                  return_tensors="pt")
    encoded = tokenizer(texts, **kwargs)
    count = (encoded["attention_mask"] * (1 - encoded["special_tokens_mask"])).sum(1)
    empty = (count == 0).nonzero().flatten().tolist()
    if empty:
        # Some WikiText Unicode-only words disappear in BERT normalization.
        # Preserve the actual HMM word and encode an explicit teacher UNK.
        repaired = list(texts)
        for i in empty:
            repaired[i] = tokenizer.unk_token
        encoded = tokenizer(repaired, **kwargs)
        counts = (encoded["attention_mask"] * (1 - encoded["special_tokens_mask"])).sum(1)
        assert bool((counts > 0).all()), "Teacher UNK must contain a poolable subword"
        if diagnostic is not None:
            event = {**diagnostic, "event": "bert_normalized_empty_suffix_to_teacher_unk",
                     "batch_rows": empty, "original_texts": [texts[i] for i in empty]}
            print(json.dumps(event), flush=True)
            with (DATA / f"empty_suffix_pos{diagnostic['position']:02}.jsonl").open("a") as f:
                f.write(json.dumps(event) + "\n")
    return encoded


def encode_suffix_batch(model, inputs, special, diagnostic=None):
    mask = inputs["attention_mask"] * (1 - special)
    denominator = mask.sum(1, keepdim=True)
    if not bool((denominator > 0).all()):
        raise ValueError("No non-special subwords in suffix; inspect tokenization")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        hidden = model(**inputs).last_hidden_state.float()
        pooled = (hidden * mask[..., None]).sum(1) / denominator
    if not bool(torch.isfinite(pooled).all()):
        # Retry the identical input/model in full precision. Never replace bad
        # vectors with zeros or silently exclude examples from the corpus.
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            hidden = model(**inputs).last_hidden_state.float()
            pooled = (hidden * mask[..., None]).sum(1) / denominator
        if diagnostic is not None:
            event = {**diagnostic, "event": "fp16_nonfinite_retry_float32",
                     "float32_finite": bool(torch.isfinite(pooled).all())}
            print(json.dumps(event), flush=True)
            with (DATA / f"precision_fallback_pos{diagnostic['position']:02}.jsonl").open("a") as f:
                f.write(json.dumps(event) + "\n")
    if not bool(torch.isfinite(pooled).all()):
        raise FloatingPointError("BERT suffix nonfinite even in Float32")
    return pooled


def annotate(args):
    from transformers import AutoTokenizer, AutoModel
    assert torch.cuda.is_available(), "Annotation requires a GPU"
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train = np.load(DATA / "train.npy", mmap_mode="r")
    words = json.loads((DATA / "vocab.json").read_text())
    n = len(train) - 31
    # Requested states share BERT features but have independent position clusters.
    states = args.states
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased", revision=BERT_REVISION)
    model = AutoModel.from_pretrained("google-bert/bert-base-uncased", revision=BERT_REVISION).to("cuda").eval()
    labels = {}
    for k in states:
        path = DATA / f"labels_h{k}.npy"
        assert path.exists(), "Corpus preparation must pre-create label arrays"
        labels[k] = np.lib.format.open_memmap(path, mode="r+", dtype=np.int16, shape=(n, 32))
    for pos in range(args.start_position, args.end_position):
        complete = DATA / f"position_{pos:02}_complete.json"
        if complete.exists() and set(states).issubset(json.loads(complete.read_text())["states"]):
            print(f"Position {pos} already complete", flush=True)
            continue
        started = time.time()
        fpath = DATA / f"features_pos{pos:02}.npy"
        fdone = DATA / f"features_pos{pos:02}.complete"
        if not fdone.exists():
            features = np.lib.format.open_memmap(fpath, mode="w+", dtype=np.float16, shape=(n, 768))
            for start in range(0, n, args.batch_size):
                end = min(start + args.batch_size, n)
                text = [" ".join(words[int(t)] for t in train[s + pos:s + 32]) for s in range(start, end)]
                inputs = tokenize_suffix_batch(tokenizer, text,
                                               {"position": pos, "start": start, "end": end})
                special = inputs.pop("special_tokens_mask").to("cuda")
                if inputs["input_ids"].shape[1] > 512:
                    raise ValueError("Suffix exceeds BERT capacity; no silent truncation allowed")
                inputs = {key: value.to("cuda") for key, value in inputs.items()}
                pooled = encode_suffix_batch(model, inputs, special,
                                             {"position": pos, "start": start, "end": end})
                features[start:end] = pooled.cpu().numpy().astype(np.float16)
                if start % (args.batch_size * 100) == 0:
                    print(json.dumps({"stage": "bert", "position": pos, "through": end, "total": n}), flush=True)
            features.flush()
            fdone.write_text("complete\n")
        features = np.load(fpath, mmap_mode="r")
        info = {"position": pos, "states": states, "clustering": {}}
        for k in states:
            z, stats = cluster(features, k, pos, args.seed)
            labels[k][:, pos] = z
            labels[k].flush()
            info["clustering"][str(k)] = stats
            print(json.dumps({"stage": "cluster", "position": pos, "states": k, **stats}), flush=True)
        info["elapsed_seconds"] = time.time() - started
        complete.write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["corpus", "annotate"])
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--states", nargs="+", type=int, default=STATES)
    p.add_argument("--start-position", type=int, default=0)
    p.add_argument("--end-position", type=int, default=32)
    p.add_argument("--seed", type=int, default=20261018)
    args = p.parse_args()
    if args.stage == "corpus":
        corpus()
    else:
        annotate(args)
        # This entry point is loaded by pending workers even though Slurm has
        # already copied an older shell wrapper into its spool.
        import subprocess
        import sys
        subprocess.run([sys.executable, str(ROOT / "submit.py")], check=True)
