#!/usr/bin/env python3
"""Causal-transformer baseline on the same 10M Wikipedia-sentence data as LVD-PG.

Fair-comparison design:
  * Same files:  data_train.npy (8M x 50) / data_test.npy (2M x 50), int32 token
    ids produced by get_data_for_PG_sentence.py with the F2LLM-4B tokenizer.
  * Same "vocabulary": model vocab covers the full tokenizer (len(tokenizer)),
    pad id read from model_metadata.json (151643). No retokenization.
  * Same metric as the PC token-level eval in
    exps/progressive_growing/parallel_PG_sentence.jl (evaluate_pcs with lens,
    and log_evaluation):
        pads contribute NOTHING (PC maps them to `missing` -> logprob 0) and are
        excluded from the denominator (count_real_tokens). Hence:
            nll_per_token = -sum(sentence LLs) / (# real tokens)   [nats]
            bpd           = nll_per_token / ln(2)
            perplexity    = exp(nll_per_token) == 2**bpd
    Logged in the same format:  trn: <bpd>(<ppl>) val: <bpd>(<ppl>)
  * One modeling difference, made explicit: the transformer is autoregressive,
    so to score ALL real tokens (including the first of each sentence, which the
    PC scores) we prepend a start token (the pad id, carrying no loss) and shift
    labels right. Input length is 51, loss/labels cover exactly the 50 data
    positions. Without this, the first token of every sentence would be
    unscored and the numbers would not be comparable to the PC's.

No dependency on `accelerate`/Trainer (not installed on Palma): pure torch loop
with a HF Llama model built from config (random init, i.e. trained from
scratch -- a pretrained checkpoint would NOT be a fair baseline).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------

def load_split(data_dir: str, name: str, max_rows: int | None = None) -> np.memmap:
    path = os.path.join(data_dir, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    a = np.load(path, mmap_mode="r")
    if a.ndim != 2 or a.shape[1] != 50:
        raise ValueError(f"Expected (N, 50) int32 memmap, got {a.shape} {a.dtype} for {path}")
    if max_rows is not None:
        a = a[: min(max_rows, a.shape[0])]
    return a


def read_metadata(data_dir: str) -> tuple[int, int]:
    """Return (pad_token_id, vocab_size) with tokenizer-derived vocab as fallback."""
    meta_path = os.path.join(data_dir, "model_metadata.json")
    pad_id, vocab_size = 151643, 151669
    if os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        pad_id = int(meta.get("pad_token_id", pad_id))
        vocab_size = int(meta.get("vocab_size", vocab_size))
    # len(tokenizer) > vocab_size attr (added specials); model embeddings must
    # cover every id the tokenizer can emit. Try the cached tokenizer, else CLI.
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("codefuse-ai/F2LLM-4B", trust_remote_code=True)
        vocab_size = max(vocab_size, len(tok))
        assert tok.pad_token_id is None or int(tok.pad_token_id) == pad_id, (
            f"tokenizer pad {tok.pad_token_id} != metadata pad {pad_id}")
        print(f"[meta] tokenizer ok: len={len(tok)} pad={pad_id}", flush=True)
    except Exception as e:  # offline / no cache: fall back to CLI-provided values
        print(f"[meta] tokenizer load skipped ({e}); using pad={pad_id} vocab={vocab_size}",
              flush=True)
    return pad_id, vocab_size


def make_batch(rows: np.ndarray, pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepend start token (pad id, no loss) so every real token is predicted.

    rows: (B, 50) int32 numpy (copy). Returns input_ids (B, 51), labels (B, 51)
    with labels==−100 on position 0 and on all pads.
    """
    b = rows.shape[0]
    x = torch.from_numpy(rows.astype(np.int64, copy=False))
    input_ids = torch.empty((b, 51), dtype=torch.long)
    input_ids[:, 0] = pad_id
    input_ids[:, 1:] = x
    labels = torch.full((b, 51), -100, dtype=torch.long)
    lab = x.clone()
    lab[x == pad_id] = -100
    labels[:, 1:] = lab
    return input_ids.to(device, non_blocking=True), labels.to(device, non_blocking=True)


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------

def build_model(vocab_size: int, pad_id: int, args) -> torch.nn.Module:
    from transformers import AutoModelForCausalLM, LlamaConfig

    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=args.hidden,
        intermediate_size=args.intermediate,
        num_hidden_layers=args.layers,
        num_attention_heads=args.heads,
        num_key_value_heads=args.heads,
        hidden_act="silu",
        max_position_embeddings=128,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        attention_bias=False,
        tie_word_embeddings=True,
        pad_token_id=pad_id,
        bos_token_id=pad_id,  # used as the prepended start token (no loss on it)
        eos_token_id=151645,  # <|im_end|>; informational only, never in data
    )
    model = AutoModelForCausalLM.from_config(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] Llama-like {args.layers}x{args.hidden} (ffn {args.intermediate}, "
          f"heads {args.heads}), vocab {vocab_size} tied -> {n_params / 1e6:.1f}M params",
          flush=True)
    return model


def sequence_logprobs(model, input_ids: torch.Tensor, labels: torch.Tensor,
                      use_amp: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sequence total logprob (nats, over non-ignored labels) and token counts.

    Causal shift: input_ids = [BOS, x_0..x_49], labels = [-100, y_0..y_49].
    Token y_j (at labels position j+1) is scored with logits from input
    position j, i.e. BEFORE the model has seen y_j:
        logits[:, :-1, :]  vs  labels[:, 1:]
    (Gathering logits[:, j] at labels[:, j] would let the model see the answer
    through input_ids[:, j] == labels[:, j] and learn a trivial copy mapping.)
    """
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        logits = model(input_ids=input_ids).logits.float()  # (B, 51, V) in fp32
    shift_logits, shift_labels = logits[:, :-1, :], labels[:, 1:]  # (B, 50)
    logp = torch.log_softmax(shift_logits, dim=-1)
    tgt = shift_labels.clamp_min(0).unsqueeze(-1)  # -100 -> 0 (gathered then masked out)
    tok_ll = logp.gather(-1, tgt).squeeze(-1)
    mask = shift_labels.ne(-100)
    tok_ll = tok_ll.masked_fill(~mask, 0.0)
    return tok_ll.sum(dim=1), mask.sum(dim=1)  # (B,), (B,)


# ----------------------------------------------------------------------------
# eval (mirrors parallel_PG_sentence.jl evaluate_pcs with lens + log_evaluation)
# ----------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, data: np.memmap, pad_id: int, batch_size: int,
             device: torch.device, use_amp: bool,
             save_row_lls: str | None = None, micro_batch: int = 128) -> dict:
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    total_ll = 0.0
    total_tok = 0
    n = data.shape[0]
    row_lls = np.empty(n, dtype=np.float64) if save_row_lls else None
    row_toks = np.empty(n, dtype=np.int64) if save_row_lls else None
    for s in range(0, n, batch_size):
        rows = np.array(data[s:s + batch_size])  # memmap -> writeable copy
        # Inner chunking: the (B, 51, V) fp32 logit tensor is ~31GB at B=1024,
        # so forward in small micro-batches and only accumulate sums.
        for m in range(0, rows.shape[0], micro_batch):
            input_ids, labels = make_batch(rows[m:m + micro_batch], pad_id, device)
            ll, cnt = sequence_logprobs(model, input_ids, labels, use_amp)
            ll64, cnt64 = ll.double().cpu().numpy(), cnt.cpu().numpy()
            total_ll += float(ll64.sum())
            total_tok += int(cnt64.sum())
            if save_row_lls is not None:
                e = s + m + len(ll64)
                row_lls[s + m:e] = ll64
                row_toks[s + m:e] = cnt64
            del input_ids, labels, ll, cnt
    if save_row_lls is not None:
        np.savez_compressed(save_row_lls, ll=row_lls.astype(np.float32),
                            n_tokens=row_toks, total_ll=np.float64(total_ll),
                            total_tokens=np.int64(total_tok))
    nll = -total_ll / total_tok
    bpd = nll / math.log(2.0)
    return {"nll_per_token": nll, "bpd": bpd, "perplexity": math.exp(nll),
            "avg_ll_per_example": total_ll / n, "total_tokens": total_tok}


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------

def lr_at(step: int, warmup: int, total: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / max(warmup, 1)
    t = (step - warmup) / max(total - warmup, 1)
    return peak * 0.5 * (1.0 + math.cos(math.pi * min(max(t, 0.0), 1.0)))


def save_ckpt(path: str, model, opt, epoch: int, step: int, best_val_bpd: float,
              n_trn: int, perm=None):
    # Atomic write: a SIGTERM/SIGKILL mid-save must never corrupt the previous
    # good checkpoint (Slurm may kill us while handling SIGTERM).
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "epoch": epoch, "step": step, "best_val_bpd": best_val_bpd,
                "n_trn": n_trn, "perm": perm}, tmp)
    os.replace(tmp, path)


interrupted_by_signal = False


def _handle_sigterm(signum, frame):
    global interrupted_by_signal
    interrupted_by_signal = True


def main() -> None:
    ap = argparse.ArgumentParser(description="Causal-transformer baseline (PC-fair eval)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--micro-batch", type=int, default=128)
    ap.add_argument("--accum", type=int, default=8, help="grad-accum steps (effective batch = micro*accum)")
    ap.add_argument("--eval-batch", type=int, default=1024)
    ap.add_argument("--eval-micro", type=int, default=128,
                    help="inner forward chunk size in evaluate (bounds the (B,51,V) logits)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--intermediate", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vocab-size", type=int, default=151669, help="fallback if tokenizer not cached")
    ap.add_argument("--pad-id", type=int, default=151643)
    ap.add_argument("--max-train-rows", type=int, default=None, help="smoke-test subset")
    ap.add_argument("--max-test-rows", type=int, default=None, help="smoke-test subset")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=500,
                    help="save ckpt_latest every N optimizer steps (0 = epoch ends only)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt", default=None, help="checkpoint for --eval-only (default: best in out-dir)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[env] device={device} torch={torch.__version__} "
          f"cuda_build={torch.version.cuda} eff_batch={args.micro_batch * args.accum}", flush=True)

    pad_id, vocab_size = read_metadata(args.data_dir)
    vocab_size = max(vocab_size, args.vocab_size)
    trn = load_split(args.data_dir, "data_train.npy", args.max_train_rows)
    val = load_split(args.data_dir, "data_test.npy", args.max_test_rows)
    print(f"[data] train {trn.shape} test {val.shape} pad={pad_id} vocab={vocab_size}", flush=True)
    assert int(trn.max()) < vocab_size and int(val.max()) < vocab_size, "token id >= model vocab"

    model = build_model(vocab_size, pad_id, args).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            eps=1e-8, weight_decay=args.weight_decay)

    start_epoch, step, best_val_bpd = 0, 0, float("inf")
    resume_perm, resume_s = None, 0
    latest = os.path.join(args.out_dir, "ckpt_latest.pt")
    if args.eval_only:
        ckpt_path = args.ckpt or os.path.join(args.out_dir, "ckpt_best.pt")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"[eval] loaded {ckpt_path}", flush=True)
        res_trn = evaluate(model, trn, pad_id, args.eval_batch, device, use_amp,
                           micro_batch=args.eval_micro)
        res_val = evaluate(model, val, pad_id, args.eval_batch, device, use_amp,
                           micro_batch=args.eval_micro,
                           save_row_lls=os.path.join(args.out_dir, "eval_test_row_lls.npz"))
        print(f"trn: {res_trn['bpd']:.4f}({res_trn['perplexity']:.4f}) "
              f"val: {res_val['bpd']:.4f}({res_val['perplexity']:.4f}) n_heads:1", flush=True)
        print(f"[eval] nll/token trn={res_trn['nll_per_token']:.4f} val={res_val['nll_per_token']:.4f} "
              f"tokens trn={res_trn['total_tokens']} val={res_val['total_tokens']}", flush=True)
        return
    if args.resume and os.path.isfile(latest):
        ckpt = torch.load(latest, map_location=device, weights_only=False)
        assert ckpt.get("n_trn") == trn.shape[0], (
            f"ckpt n_trn={ckpt.get('n_trn')} != data {trn.shape[0]}; refusing resume")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start_epoch, step, best_val_bpd = ckpt["epoch"], ckpt["step"], ckpt["best_val_bpd"]
        resume_perm = ckpt.get("perm")  # None for epoch-boundary ckpts
        if resume_perm is None:
            start_epoch = ckpt["epoch"] + 1  # finished epoch: continue with the next one
        print(f"[resume] epoch={start_epoch} step={step} best_val_bpd={best_val_bpd:.4f} "
              f"mid_epoch={resume_perm is not None}", flush=True)

    n_trn = trn.shape[0]
    steps_per_epoch = math.ceil(n_trn / (args.micro_batch * args.accum))
    total_steps = steps_per_epoch * args.epochs
    if resume_perm is not None:
        assert len(resume_perm) == n_trn, "ckpt permutation does not match data size"
        resume_s = step - start_epoch * steps_per_epoch
        if resume_s >= steps_per_epoch:
            # periodic ckpt coincided with the epoch's last step: epoch is done
            start_epoch += 1
            resume_perm, resume_s = None, 0
        assert resume_perm is None or resume_s > 0, (
            f"ckpt step {step} is not strictly inside epoch {start_epoch}; "
            f"delete {latest} for a fresh start")
    log_path = os.path.join(args.out_dir, "baseline.log")
    print(f"[train] epochs={args.epochs} steps/epoch={steps_per_epoch} total={total_steps}", flush=True)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        if epoch == start_epoch and resume_perm is not None:
            perm, s_start = resume_perm, resume_s
            resume_perm, resume_s = None, 0  # consume exactly once
            print(f"[train] resuming epoch {epoch} at optimizer step {s_start}", flush=True)
        else:
            perm, s_start = torch.randperm(n_trn), 0
        run_loss, run_tok, t0 = 0.0, 0, time.time()
        opt.zero_grad(set_to_none=True)
        for s in range(s_start, steps_per_epoch):
            idx = perm[s * args.micro_batch * args.accum:(s + 1) * args.micro_batch * args.accum]
            if len(idx) == 0:
                break
            # gradient-accumulation micro-batches
            for m in range(0, len(idx), args.micro_batch):
                mb = idx[m:m + args.micro_batch].numpy()
                rows = np.array(trn[mb])  # copy out of the memmap
                input_ids, labels = make_batch(rows, pad_id, device)
                ll, cnt = sequence_logprobs(model, input_ids, labels, use_amp)
                loss = -ll.sum() / cnt.sum().clamp_min(1)
                (loss / args.accum).backward()
                run_loss += float((-ll.sum()).detach().cpu())  # -sum LL in nats
                run_tok += int(cnt.sum().cpu())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, args.warmup_steps, total_steps, args.lr)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                dt = time.time() - t0
                print(f"[train] epoch={epoch} step={step}/{total_steps} "
                      f"nll/token={run_loss / max(run_tok, 1):.4f} "
                      f"tok/s={run_tok / max(dt, 1e-6):.0f} lr={opt.param_groups[0]['lr']:.2e}",
                      flush=True)
                run_loss, run_tok, t0 = 0.0, 0, time.time()
            if args.ckpt_every and step % args.ckpt_every == 0:
                save_ckpt(latest, model, opt, epoch, step, best_val_bpd, n_trn, perm)
                print(f"[train] periodic ckpt at step {step}", flush=True)
            if interrupted_by_signal:
                save_ckpt(latest, model, opt, epoch, step, best_val_bpd, n_trn, perm)
                print(f"[train] SIGTERM: saved ckpt at step {step}, exiting", flush=True)
                sys.exit(143)
        save_ckpt(os.path.join(args.out_dir, f"ckpt_epoch{epoch}.pt"), model, opt, epoch, step, best_val_bpd, n_trn)
        save_ckpt(latest, model, opt, epoch, step, best_val_bpd, n_trn)

        res_trn = evaluate(model, trn, pad_id, args.eval_batch, device, use_amp,
                           micro_batch=args.eval_micro)
        res_val = evaluate(model, val, pad_id, args.eval_batch, device, use_amp,
                           micro_batch=args.eval_micro)
        line = (f"epoch {epoch}: trn: {res_trn['bpd']:.4f}({res_trn['perplexity']:.4f}) "
                f"val: {res_val['bpd']:.4f}({res_val['perplexity']:.4f}) n_heads:1")
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if res_val["bpd"] < best_val_bpd:
            best_val_bpd = res_val["bpd"]
            save_ckpt(os.path.join(args.out_dir, "ckpt_best.pt"), model, opt, epoch, step, best_val_bpd, n_trn)
            print(f"[train] new best val bpd={best_val_bpd:.4f}", flush=True)

    # final eval with per-row LLs for later aggregation/analysis
    res_trn = evaluate(model, trn, pad_id, args.eval_batch, device, use_amp,
                       micro_batch=args.eval_micro,
                       save_row_lls=os.path.join(args.out_dir, "eval_train_row_lls.npz"))
    res_val = evaluate(model, val, pad_id, args.eval_batch, device, use_amp,
                       micro_batch=args.eval_micro,
                       save_row_lls=os.path.join(args.out_dir, "eval_test_row_lls.npz"))
    line = (f"final: trn: {res_trn['bpd']:.4f}({res_trn['perplexity']:.4f}) "
            f"val: {res_val['bpd']:.4f}({res_val['perplexity']:.4f}) n_heads:1")
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
