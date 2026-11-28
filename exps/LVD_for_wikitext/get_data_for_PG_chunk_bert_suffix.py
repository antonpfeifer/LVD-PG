"""Chunk-style BERT suffix annotation in sentence-pipeline file format.

Classic recipe (get_data_for_PG.py): contiguous token chunks (no sentence
splitting, no padding), ModernBERT last_hidden_state, suffix-averaged
features feat[i] = mean(h[i:]) -- but written in the 3-file layout of
get_data_for_PG_sentence.py so the sentence PG pipeline reads it unchanged:
  data_{train,test}.npy         int32  (N, chunk_size)
  tokenfeat_{train,test}.npy    float16 (N, chunk_size, hidden)  suffix feats
  sentencefeat_{train,test}.npy float16 (N, hidden)              chunk mean
  model_metadata.json + tokenizer_vocab_size.txt

Chunks are always full, so no pad masking is needed (kept as a guard).
"""

import argparse
import os

import torch

import numpy as np

from huggingface_loader import get_hf_dataloader

device = "cuda"


def require_cuda(allow_cpu: bool) -> str:
    print(
        f"torch={torch.__version__} cuda_build={torch.version.cuda} "
        f"available={torch.cuda.is_available()} "
        f"devices={torch.cuda.device_count() if torch.cuda.is_available() else 0}",
        flush=True,
    )
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
        return "cuda"
    if allow_cpu:
        print("WARNING: running on CPU (--allow-cpu)", flush=True)
        return "cpu"
    raise RuntimeError(
        "torch.cuda.is_available() is False: CPU-only torch build or no GPU visible. "
        "Refusing to annotate on CPU (see --allow-cpu to override)."
    )


def annotate_split(args, model, data_loader, num_samples: int, split: str):
    chunk_size = args.chunk_size
    data_dir = args.output_dir
    os.makedirs(data_dir, exist_ok=True)

    tokens = np.lib.format.open_memmap(
        os.path.join(data_dir, f"data_{split}.npy"),
        mode="w+",
        dtype=np.int32,
        shape=(num_samples, chunk_size),
    )
    token_features = np.lib.format.open_memmap(
        os.path.join(data_dir, f"tokenfeat_{split}.npy"),
        mode="w+",
        dtype=np.float16,
        shape=(num_samples, chunk_size, args.embed_size),
    )
    sentence_features = np.lib.format.open_memmap(
        os.path.join(data_dir, f"sentencefeat_{split}.npy"),
        mode="w+",
        dtype=np.float16,
        shape=(num_samples, args.embed_size),
    )

    with torch.no_grad():
        model.eval()
        chunk_count = 0
        print(
            f"{split}: extracting {num_samples} chunks in {len(data_loader)} batches",
            flush=True,
        )
        for batch_index, chunk_batch in enumerate(data_loader, start=0):
            remaining = num_samples - chunk_count
            if remaining <= 0:
                break
            if chunk_batch.shape[0] > remaining:
                chunk_batch = chunk_batch[:remaining]

            chunk_cpu = chunk_batch.detach().cpu()
            chunk_gpu = chunk_batch.to(device)
            h = model(input_ids=chunk_gpu).last_hidden_state.to(dtype=torch.float32)

            # suffix averages, cf. get_data_for_PG.py (chunks are full, no pads)
            suffix_sums = torch.flip(
                torch.cumsum(torch.flip(h, dims=[1]), dim=1), dims=[1]
            )
            suffix_lengths = torch.arange(
                chunk_size, 0, -1, device=h.device, dtype=h.dtype
            ).view(1, chunk_size, 1)
            suffix_features = suffix_sums / suffix_lengths
            chunk_mean = h.mean(dim=1)

            bs = chunk_cpu.shape[0]
            nxt = chunk_count + bs
            tokens[chunk_count:nxt] = chunk_cpu.numpy().astype(np.int32, copy=False)
            token_features[chunk_count:nxt] = (
                suffix_features.detach().cpu().to(dtype=torch.float16).numpy()
            )
            sentence_features[chunk_count:nxt] = (
                chunk_mean.detach().cpu().to(dtype=torch.float16).numpy()
            )
            chunk_count = nxt
            print(
                f"{split}: batch {batch_index + 1}/{len(data_loader)} "
                f"saved chunks through {chunk_count} "
                f"cuda_alloc={torch.cuda.memory_allocated() / 1e9:.2f}G",
                flush=True,
            )

        if chunk_count != num_samples:
            raise ValueError(f"Expected {num_samples} chunks, wrote {chunk_count}")
        tokens.flush()
        token_features.flush()
        sentence_features.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--embed-size", type=int, default=768)
    parser.add_argument("--dataset", default="wikimedia/wikipedia")
    parser.add_argument("--teacher-model", default="answerdotai/ModernBERT-base")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-chunks", type=int, default=1000000)
    parser.add_argument("--train-split-ratio", type=float, default=0.8)
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    global device
    device = require_cuda(args.allow_cpu)
    os.makedirs(args.output_dir, exist_ok=True)

    from transformers import AutoModel, AutoTokenizer

    import json

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model)
    vocab_size = max(int(getattr(tokenizer, "vocab_size", 0)), int(len(tokenizer)))
    pad_id = tokenizer.pad_token_id
    print(f"Tokenizer {args.teacher_model}: vocab={vocab_size} pad={pad_id}", flush=True)
    with open(os.path.join(args.output_dir, "tokenizer_vocab_size.txt"), "w") as f:
        f.write(f"{vocab_size}\n")
    with open(
        os.path.join(args.output_dir, "model_metadata.json"), "w", encoding="utf-8"
    ) as mf:
        json.dump(
            {
                "model_name": args.teacher_model,
                "pad_token_id": int(pad_id) if pad_id is not None else -1,
                "vocab_size": int(vocab_size),
                "annotation": "bert_chunk_suffix",
                "chunk_size": int(args.chunk_size),
            },
            mf,
        )

    model = AutoModel.from_pretrained(args.teacher_model)
    model.to(device)
    model.eval()

    from huggingface_loader import get_hf_dataloader as _dl

    train_loader, test_loader = _dl(
        tokenizer_name=args.teacher_model,
        chunk_size=args.chunk_size,
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        max_rows=args.max_rows,
        train_split_ratio=args.train_split_ratio,
        max_chunks=args.max_chunks,
    )
    print(train_loader.dataset, flush=True)

    annotate_split(args, model, train_loader, len(train_loader.dataset), split="train")
    annotate_split(args, model, test_loader, len(test_loader.dataset), split="test")


if __name__ == "__main__":
    main()
