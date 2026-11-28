"""BERT suffix-masked token annotation for sentence-level LVD-PG.

Combines:
- teacher: AutoModel (default answerdotai/ModernBERT-base, vocab ~50368)
  instead of SentenceTransformer, to get a smaller vocab;
- data layout: sentences padded to max_sentence_size (like
  get_data_for_PG_sentence.py), output dir e.g. .../data_wikitext/1M_bert_suffix;
- token features: masked suffix averages (like get_data_for_PG.py:91-101),
  i.e. feat[i] = mean(h[j] for j>=i with mask[j]=1), pads -> 0.

Writes data_{train,test}.npy (int32),
tokenfeat_{train,test}.npy (float16, suffix-averaged),
sentencefeat_{train,test}.npy (float16, masked mean pool),
model_metadata.json.
"""

import argparse
import os

import torch

import numpy as np

from huggingface_loader import get_hf_dataloader_sentence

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


def get_data_for_clusters(
    max_sentence_size: int,
    model,
    split: str,
    data_loader,
    output_dir: str,
    pad_token_id: int,
    vocab_size: int,
    model_name: str,
):
    num_sentences = len(data_loader.dataset)
    import json

    with open(
        os.path.join(output_dir, "model_metadata.json"),
        "w",
        encoding="utf-8",
    ) as metadata_file:
        json.dump(
            {
                "model_name": model_name,
                "pad_token_id": int(pad_token_id),
                "vocab_size": int(vocab_size),
                "annotation": "bert_masked_suffix",
            },
            metadata_file,
        )

    tokens = np.lib.format.open_memmap(
        os.path.join(output_dir, f"data_{split}.npy"),
        mode="w+",
        dtype=np.int32,
        shape=(num_sentences, max_sentence_size),
    )
    # store suffix features in fp16 like the sentence pipeline (converted to
    # fp32 on load in parallel_PG_sentence.jl)
    token_features = np.lib.format.open_memmap(
        os.path.join(output_dir, f"tokenfeat_{split}.npy"),
        mode="w+",
        dtype=np.float16,
        shape=(num_sentences, max_sentence_size, model.config.hidden_size),
    )
    sentence_features = np.lib.format.open_memmap(
        os.path.join(output_dir, f"sentencefeat_{split}.npy"),
        mode="w+",
        dtype=np.float16,
        shape=(num_sentences, model.config.hidden_size),
    )

    with torch.no_grad():
        model.eval()
        sentence_count = 0
        print(
            f"{split}: extracting {num_sentences} sentences in "
            f"{len(data_loader)} batches (bert masked suffix)",
            flush=True,
        )
        for batch_index, sentence_batch in enumerate(data_loader, start=0):
            remaining = num_sentences - sentence_count
            if remaining <= 0:
                break
            if sentence_batch.shape[0] > remaining:
                sentence_batch = sentence_batch[:remaining]

            sentence_batch_cpu = sentence_batch.detach().cpu()
            sentence_batch_gpu = sentence_batch.to(device)
            attention_mask = sentence_batch_gpu.ne(pad_token_id)
            mask_f = attention_mask.to(dtype=torch.float32)

            last_hidden = model(
                input_ids=sentence_batch_gpu, attention_mask=attention_mask.long()
            ).last_hidden_state.to(dtype=torch.float32)

            masked_h = last_hidden * mask_f.unsqueeze(-1)
            # masked suffix sums/counts, cf. get_data_for_PG.py:91-101
            suffix_sums = torch.flip(
                torch.cumsum(torch.flip(masked_h, dims=[1]), dim=1), dims=[1]
            )
            suffix_counts = (
                torch.flip(
                    torch.cumsum(torch.flip(mask_f, dims=[1]), dim=1), dims=[1]
                )
                .clamp(min=1)
                .unsqueeze(-1)
            )
            suffix_features = (suffix_sums / suffix_counts) * mask_f.unsqueeze(-1)
            # masked mean pool for the sentence level (pads excluded)
            sent_sum = masked_h.sum(dim=1)
            sent_len = mask_f.sum(dim=1).clamp(min=1).unsqueeze(-1)
            batch_sentence = sent_sum / sent_len

            current_batch_size = sentence_batch_cpu.shape[0]
            next_sentence_count = sentence_count + current_batch_size
            tokens[sentence_count:next_sentence_count] = (
                sentence_batch_cpu.numpy().astype(np.int32, copy=False)
            )
            token_features[sentence_count:next_sentence_count] = (
                suffix_features.detach().cpu().to(dtype=torch.float16).numpy()
            )
            sentence_features[sentence_count:next_sentence_count] = (
                batch_sentence.detach().cpu().to(dtype=torch.float16).numpy()
            )
            sentence_count = next_sentence_count

            print(
                f"{split}: batch {batch_index + 1}/{len(data_loader)} "
                f"saved sentences through {sentence_count} "
                f"cuda_alloc={torch.cuda.memory_allocated() / 1e9:.2f}G "
                f"cuda_reserved={torch.cuda.memory_reserved() / 1e9:.2f}G "
                f"cuda_max_alloc={torch.cuda.max_memory_allocated() / 1e9:.2f}G "
                f"cuda_max_reserved={torch.cuda.max_memory_reserved() / 1e9:.2f}G"
                if torch.cuda.is_available()
                else f"{split}: batch {batch_index + 1}/{len(data_loader)} "
                f"saved sentences through {sentence_count}",
                flush=True,
            )

        if sentence_count != num_sentences:
            raise ValueError(
                f"Expected {num_sentences} sentences, wrote {sentence_count}"
            )

        tokens.flush()
        token_features.flush()
        sentence_features.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-sentence-size", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument(
        "--teacher-model",
        type=str,
        default="answerdotai/ModernBERT-base",
    )
    parser.add_argument("--max-sentences", type=int, default=1000000)
    parser.add_argument("--dataset", default="wikimedia/wikipedia")
    parser.add_argument("--train-split-ratio", type=float, default=0.8)
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow running on CPU (default: require CUDA and fail fast otherwise)",
    )
    args = parser.parse_args()

    global device
    device = require_cuda(args.allow_cpu)

    os.makedirs(args.output_dir, exist_ok=True)

    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model)
    if tokenizer.pad_token_id is None:
        raise ValueError(
            f"Tokenizer {args.teacher_model!r} does not define a pad token"
        )
    pad_token_id = int(tokenizer.pad_token_id)
    vocab_size = int(max(int(getattr(tokenizer, "vocab_size", 0)), int(len(tokenizer))))
    print(f"Tokenizer {args.teacher_model}: vocab={vocab_size} pad={pad_token_id}", flush=True)

    model = AutoModel.from_pretrained(
        args.teacher_model, torch_dtype=torch.bfloat16 if device == "cuda" else None
    )
    model.to(device)
    model.eval()
    print(f"Hidden size: {model.config.hidden_size}", flush=True)

    from huggingface_hub.constants import HF_HUB_CACHE

    print(f"Model will be downloaded to: {HF_HUB_CACHE}", flush=True)

    train_loader, test_loader = get_hf_dataloader_sentence(
        tokenizer_name=args.teacher_model,
        max_sentence_size=args.max_sentence_size,
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        train_split_ratio=args.train_split_ratio,
        max_chunks=args.max_sentences,
    )

    get_data_for_clusters(
        max_sentence_size=args.max_sentence_size,
        model=model,
        split="train",
        data_loader=train_loader,
        output_dir=args.output_dir,
        pad_token_id=pad_token_id,
        vocab_size=vocab_size,
        model_name=args.teacher_model,
    )

    get_data_for_clusters(
        max_sentence_size=args.max_sentence_size,
        model=model,
        split="test",
        data_loader=test_loader,
        output_dir=args.output_dir,
        pad_token_id=pad_token_id,
        vocab_size=vocab_size,
        model_name=args.teacher_model,
    )


if __name__ == "__main__":
    main()
