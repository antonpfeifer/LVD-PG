"""Train the independent NCM VQ teacher, fit a PC, then score untouched test.

All stages are restartable. Test data is first opened by the final score stage.
Epoch budgets are fixed in config.json; no checkpoint is selected on test data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import ChainPC, build_teacher, decoder_table

STOP = False


def request_stop(signum, frame):
    global STOP
    STOP = True


def emit(path, **record):
    line = json.dumps(record, allow_nan=False)
    print(line, flush=True)
    with open(path, "a") as handle:
        handle.write(line + "\n")


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def batches(array, batch_size, indices=None, offset=0):
    n = len(array) if indices is None else len(indices)
    for start in range(offset, n, batch_size):
        rows = array[start:start + batch_size] if indices is None else array[indices[start:start + batch_size]]
        yield start, np.array(rows, copy=True)


def tensor(rows, device):
    return torch.as_tensor(rows.astype(np.int64, copy=False), device=device)


def train_teacher(args, config, train):
    checkpoint = args.output / "teacher.pt"
    model = build_teacher(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0.01)
    epoch, offset, step = 0, 0, 0
    if checkpoint.exists():
        state = load(checkpoint, args.device)
        if state["config"] != config:
            raise ValueError("Teacher checkpoint configuration differs; use a new output directory")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epoch, offset, step = state["epoch"], state["offset"], state["step"]
        torch.set_rng_state(state["rng"].cpu())
        if torch.cuda.is_available() and "cuda_rng" in state:
            torch.cuda.set_rng_state_all([r.cpu() for r in state["cuda_rng"]])
    def snapshot(epoch, offset):
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "epoch": epoch, "offset": offset, "step": step, "rng": torch.get_rng_state(), "config": config}
        if torch.cuda.is_available():
            state["cuda_rng"] = torch.cuda.get_rng_state_all()
        save(checkpoint, state)
    tick = time.monotonic()
    pilot_times = []
    for current_epoch in range(epoch, config["teacher_epochs"]):
        model.train()
        indices = np.random.default_rng(config["seed"] + current_epoch).permutation(len(train))
        for start, rows in batches(train, config["teacher_batch"], indices, offset=offset):
            begin = time.monotonic()
            x = tensor(rows, args.device)
            valid = x != config["pad_id"]
            if not valid.any():
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=args.device.type, dtype=torch.bfloat16, enabled=args.device.type == "cuda"):
                z = model._encode_pre_quant(x)
                quantized, vq_loss, *_ = model.vq(z)
            local_z = quantized[valid]
            targets = x[valid]
            number = len(targets)
            reconstruction = 0.0
            # Chunk output softmax, retaining only the small shared encoder graph.
            for chunk_start in range(0, number, config["logit_chunk"]):
                with torch.autocast(device_type=args.device.type, dtype=torch.bfloat16, enabled=args.device.type == "cuda"):
                    logits = model.decoder(local_z[None, chunk_start:chunk_start + config["logit_chunk"]])[0]
                    loss = F.cross_entropy(logits.float(), targets[chunk_start:chunk_start + config["logit_chunk"]], reduction="sum") / number
                loss.backward(retain_graph=True)
                reconstruction += loss.detach().item()
                del loss, logits
            vq_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            end = min(start + len(rows), len(train))
            if args.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.monotonic() - begin
            if step <= 25:
                pilot_times.append(elapsed)
            if step <= 5 or step % 100 == 0:
                emit(args.output / "training.jsonl", stage="teacher", epoch=current_epoch,
                     offset=end, step=step, reconstruction_nats=reconstruction,
                     vq_loss=vq_loss.item(), batch_seconds=elapsed,
                     real_tokens=number, total_seconds=time.monotonic() - tick)
            if step == 25:
                mean_step = sum(pilot_times[5:]) / len(pilot_times[5:])
                steps = math.ceil(len(train) / config["teacher_batch"]) * config["teacher_epochs"]
                emit(args.output / "training.jsonl", stage="speed_projection",
                     seconds_per_step=mean_step, projected_teacher_seconds=mean_step * steps,
                     formula="mean(measured steps 6..25) * ceil(train_rows/batch) * epochs")
            if step % 1000 == 0 or STOP or (args.max_steps and step >= args.max_steps):
                snapshot(current_epoch, end)
            if STOP or (args.max_steps and step >= args.max_steps):
                return model, False
        offset = 0
        snapshot(current_epoch + 1, 0)
    return model.eval(), True


@torch.no_grad()
def encode_training(args, config, model, train):
    target = args.output / "codes_train.npy"
    marker = args.output / "codes_complete.json"
    if marker.exists():
        return np.load(target, mmap_mode="r")
    codes = np.lib.format.open_memmap(target, mode="w+", dtype=np.uint16,
                                    shape=(len(train), config["positions"] + 1))
    for start, rows in batches(train, config["teacher_batch"]):
        codes[start:start + len(rows)] = model.encode(tensor(rows, args.device)).cpu().numpy()
        if start % 100000 == 0:
            print(json.dumps({"stage": "encode", "rows": start}), flush=True)
        if STOP:
            codes.flush()
            return None
    codes.flush()
    marker.write_text(json.dumps({"rows": len(train), "teacher_sha256": file_hash(args.output / "teacher.pt")}))
    return codes


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def train_pc(args, config, train, codes, phi):
    checkpoint = args.output / "pc.pt"
    pc = ChainPC(config["global_codes"], config["pc_states"], config["local_codes"],
                 device=args.device, seed=config["seed"])
    completed = 0
    if checkpoint.exists():
        state = load(checkpoint, args.device)
        if state["config"] != config:
            raise ValueError("PC checkpoint configuration differs; use a new output directory")
        pc.load_state_dict(state["model"])
        completed = state["completed_epochs"]
    total_epochs = config["hard_em_epochs"] + config["token_em_epochs"]
    for epoch in range(completed, total_epochs):
        hard = epoch < config["hard_em_epochs"]
        emission = pc.code if hard else pc.token_table(phi)
        counts = pc.empty_counts(emission.shape[-1])
        ll_sum, token_count = 0.0, 0
        tick = time.monotonic()
        for start, rows in batches(train, config["pc_batch"]):
            valid = tensor(rows, args.device) != config["pad_id"]
            if hard:
                code_batch = tensor(np.array(codes[start:start + len(rows)], copy=True), args.device)
                observations, assigned_global = code_batch[:, 1:], code_batch[:, 0]
            else:
                observations, assigned_global = tensor(rows, args.device), None
            ll = pc.infer(observations, valid, emission, counts, assigned_global)
            ll_sum += ll.sum().item()
            token_count += valid.sum().item()
            if start % (config["pc_batch"] * 200) == 0:
                emit(args.output / "training.jsonl", stage="pc_progress", objective="codes" if hard else "tokens",
                     epoch=epoch, rows=start + len(rows), seconds=time.monotonic() - tick)
            if STOP:
                # A partial E-step never changes model parameters. Restart epoch.
                return pc, False
        pc.update(counts, None if hard else phi)
        save(checkpoint, {"model": pc.state_dict(), "completed_epochs": epoch + 1, "config": config})
        emit(args.output / "training.jsonl", stage="pc_epoch", objective="codes" if hard else "tokens",
             epoch=epoch, ll_sum=ll_sum, real_tokens=token_count,
             seconds=time.monotonic() - tick)
    return pc, True


@torch.no_grad()
def reference_log_likelihood(pc, observations, valid, phi):
    """Independent CPU float64 log-domain forward algorithm for production QA."""
    state = {key: value.cpu().double() for key, value in pc.state_dict().items()}
    emissions = torch.bmm(state["code"], phi.cpu().double()).log()
    transition = state["transition"].log()
    observations, valid = observations.cpu(), valid.cpu()
    messages = state["initial"].log()[None].expand(len(observations), -1, -1)
    for position in range(observations.shape[1]):
        if position:
            messages = torch.logsumexp(messages[:, :, :, None] + transition[None], dim=2)
        safe = observations[:, position].clamp_min(0)
        term = emissions[:, :, safe].permute(2, 0, 1)
        messages = messages + torch.where(valid[:, position, None, None], term, 0.0)
    return torch.logsumexp(messages.logsumexp(-1) + state["prior"].log()[None], -1)


@torch.no_grad()
def evaluate(args, config, pc, phi):
    # This is the only stage that opens the held-out file.
    source = "data_train.npy" if args.smoke else "data_test.npy"
    test = np.load(args.data / source, mmap_mode="r")
    if not args.smoke and len(test) != 2000000:
        raise ValueError(f"Expected the original 2M held-out sentences, got {test.shape}")
    if args.smoke:
        # Plumbing checks use training rows only, never the real held-out set.
        test = test[args.smoke:2 * args.smoke]
    emission = pc.token_table(phi)
    first = tensor(np.array(test[:16], copy=True), args.device)
    first_valid = first != config["pad_id"]
    fast = pc.infer(first, first_valid, emission).cpu()
    reference = reference_log_likelihood(pc, first, first_valid, phi)
    max_error = (fast - reference).abs().max().item()
    if max_error > 1e-3:
        raise AssertionError(f"Production log-likelihood disagreement: {max_error}")
    absent = torch.zeros_like(first_valid)
    missing_error = pc.infer(first, absent, emission).abs().max().item()
    if missing_error > 1e-4:
        raise AssertionError(f"All-missing normalization failure: {missing_error}")
    sentence_ll = np.lib.format.open_memmap(args.output / "test_sentence_ll.npy", mode="w+", dtype=np.float64, shape=(len(test),))
    sentence_tokens = np.lib.format.open_memmap(args.output / "test_sentence_tokens.npy", mode="w+", dtype=np.int32, shape=(len(test),))
    ll_batches, token_count = [], 0
    for start, rows in batches(test, config["pc_batch"]):
        x = tensor(rows, args.device)
        valid = x != config["pad_id"]
        ll = pc.infer(x, valid, emission)
        lens = valid.sum(1)
        sentence_ll[start:start + len(rows)] = ll.cpu().numpy()
        sentence_tokens[start:start + len(rows)] = lens.cpu().numpy()
        ll_batches.append(ll.sum().item())
        token_count += lens.sum().item()
        if start % (config["pc_batch"] * 200) == 0:
            print(json.dumps({"stage": "test", "rows": start + len(rows)}), flush=True)
        if STOP:
            return False
    sentence_ll.flush()
    sentence_tokens.flush()
    total_ll = math.fsum(ll_batches)
    result = {"sentences": len(test), "nonpad_tokens": token_count, "log_likelihood_sum": total_ll,
              "token_perplexity": math.exp(-total_ll / token_count),
              "bits_per_token": -total_ll / (token_count * math.log(2)),
              "mean_sentence_nll": -total_ll / len(test),
              "formula": "PPL=exp(-sum(sentence_log_likelihood)/sum(nonpad_tokens))",
              "conditioning": "supplied sentence length; pad positions marginalized; all G,H,Y marginalized",
              "float64_reference_max_error_nats": max_error, "all_missing_max_error_nats": missing_error,
              "teacher_sha256": file_hash(args.output / "teacher.pt"),
              "pc_sha256": file_hash(args.output / "pc.pt"), "smoke_only": bool(args.smoke),
              "config": config}
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--stage", choices=["all", "teacher", "pc", "evaluate"], default="all")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    if args.smoke:
        config.update(width=32, global_codes=2, local_codes=8, pc_states=4,
                      teacher_epochs=1, teacher_batch=8, hard_em_epochs=1, token_em_epochs=1, pc_batch=32)
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.backends.cuda.matmul.allow_tf32 = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)
    train = np.load(args.data / "data_train.npy", mmap_mode="r")
    if not args.smoke and train.shape != (8000000, config["positions"]):
        raise ValueError(f"Expected the original 8M training sentences, got {train.shape}")
    if args.smoke:
        train = train[:args.smoke]
    manifest = {"train_path": str((args.data / "data_train.npy").resolve()),
                "test_path": str((args.data / "data_test.npy").resolve()),
                "train_shape": list(train.shape), "config": config,
                "checkpoint_selection": "fixed budgets from config; no test-driven selection",
                "source_sha256": {name: file_hash(Path(__file__).with_name(name))
                                  for name in ["run.py", "model.py", "config.json", "test_model.py"]},
                "upstream": json.loads(Path(__file__).with_name("UPSTREAM.json").read_text())}
    audit_path = Path(__file__).with_name("data_audit.json")
    if not args.smoke:
        if not audit_path.exists():
            raise ValueError("Run audit_data.py on the original arrays before production")
        audit = json.loads(audit_path.read_text())
        for split in ["train", "test"]:
            source = args.data / f"data_{split}.npy"
            record = audit[split]
            if record["path"] != str(source.resolve()) or record["sha256"] != file_hash(source):
                raise ValueError(f"Dataset differs from verified source: {split}")
            if record["real_tokens_after_first_pad"] or record["out_of_range_ids"]:
                raise ValueError(f"Dataset invariant failure: {split}")
        manifest["data_audit"] = audit
    previous_manifest = args.output / "manifest.json"
    if previous_manifest.exists() and json.loads(previous_manifest.read_text())["config"] != config:
        raise ValueError("Output directory belongs to a different configuration")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.stage in ["all", "teacher"]:
        model, complete = train_teacher(args, config, train)
        if not complete:
            return 99 if STOP else 0
        if args.stage == "teacher":
            return 0
    else:
        model = build_teacher(config).to(args.device)
        state = load(args.output / "teacher.pt", args.device)
        if state["epoch"] < config["teacher_epochs"]:
            raise ValueError("Teacher training is incomplete")
        if state["config"] != config:
            raise ValueError("Teacher checkpoint configuration differs")
        model.load_state_dict(state["model"])
    model.eval()
    # Exact PC evaluation uses standard float32 products, not TF32 approximations.
    torch.backends.cuda.matmul.allow_tf32 = False
    phi = decoder_table(model)
    if args.stage in ["all", "pc"]:
        codes = encode_training(args, config, model, train)
        if codes is None:
            return 99
        pc, complete = train_pc(args, config, train, codes, phi)
        if not complete:
            return 99
        if args.stage == "pc":
            return 0
    else:
        pc = ChainPC(config["global_codes"], config["pc_states"], config["local_codes"], device=args.device)
        state = load(args.output / "pc.pt", args.device)
        if state["config"] != config:
            raise ValueError("PC checkpoint configuration differs")
        if state["completed_epochs"] < config["hard_em_epochs"] + config["token_em_epochs"]:
            raise ValueError("PC training is incomplete")
        pc.load_state_dict(state["model"])
    return 0 if evaluate(args, config, pc, phi) else 99


if __name__ == "__main__":
    raise SystemExit(main())
