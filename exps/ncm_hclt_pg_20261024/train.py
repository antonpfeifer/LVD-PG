"""Direct observed-token EM and progressive growing of latent HCLTs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from data import Source, chow_liu, implementation_id, initial_tree, kmeans
from hclt import HCLTGroup


def save(path, value):
    temporary = path.with_suffix(".tmp.pt")
    torch.save(value, temporary)
    temporary.replace(path)


def emit(path, **row):
    text = json.dumps(row, allow_nan=False)
    with path.open("a") as handle:
        handle.write(text + "\n")
    print(text, flush=True)


@torch.no_grad()
def likelihoods(model, source, ids, device, batch):
    result = np.empty((len(ids), len(model.heads)), dtype=np.float64)
    for start in range(0, len(ids), batch):
        rows = ids[start:start + batch]
        x, valid = source.raw_batch(rows, device)
        _, ll = model.infer(x, valid)
        result[start:start + len(rows)] = ll.cpu().numpy()
    return result


def make_model(source, cfg, group, fit, device, strategy):
    features = np.array(source.features[fit], dtype=np.float32)
    assignments, _ = kmeans(features, cfg["initial_heads"], cfg["seed"] + group)
    phi = torch.tensor(np.load(source.root / "prepared" / f"teacher_phi_{group}.npy"), device=device, dtype=torch.float64)
    model = HCLTGroup(phi, seed=cfg["seed"] + group)
    rng = np.random.default_rng(cfg["seed"] + group)
    for hi in range(cfg["initial_heads"]):
        members = fit[assignments == hi]
        ids = rng.choice(members, min(len(members), cfg["structure_rows"]), replace=False)
        codes = np.array(source.codes[ids, 1:], dtype=np.int64)
        valid = np.array(source.train[ids]) != cfg["pad_id"]
        if strategy == "mi":
            parents = chow_liu(codes, valid, cfg["states"])
        else:
            # Rebuilt balanced latent tree, evaluated only if the MI HCLT
            # fails the predeclared training-development comparison.
            parents = [-1] + [(node - 1) // 2 for node in range(1, cfg["positions"])]
        initial, transitions = initial_tree(codes, valid, parents, cfg["states"], device)
        model.add_head(parents, initial, transitions)
    return model, assignments


def fit_group(root, cfg, group, mode, strategy, device):
    source = Source(cfg, root)
    fit, development = source.rows(group, mode)
    out = root / "outputs" / f"{mode}_{strategy}" / f"group{group}"
    out.mkdir(parents=True, exist_ok=True)
    log = out / "progress.jsonl"
    implementation = implementation_id(root)
    checkpoint = out / "resume.pt"
    epoch0 = 0
    state = None
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        if (state["config"] != cfg or state["strategy"] != strategy
                or state["implementation"] != implementation):
            raise ValueError("Incompatible HCLT checkpoint")
        if (out / "DONE").exists():
            return
        model = HCLTGroup.from_state(state["model"], device)
        assignments = state["assignments"]
        epoch0 = state["next_epoch"]
    else:
        model, assignments = make_model(source, cfg, group, fit, device, strategy)
    backoff = torch.tensor(source.backoff, dtype=torch.float32, device=device)
    if mode == "pilot":
        raw = np.array(source.train[fit])
        unigram = np.bincount(raw[raw != cfg["pad_id"]], minlength=cfg["vocab_size"]).astype(np.float64) + 1e-6
        backoff = torch.tensor(unigram / unigram.sum(), dtype=torch.float32, device=device)
    rng = np.random.default_rng(cfg["seed"] + group)
    if state is not None and "rng_state" in state:
        rng.bit_generator.state = state["rng_state"]

    def snapshot(next_epoch, counts=None, rows=0, sum_ll=0.0, tokens=0):
        save(checkpoint, {"config": cfg, "strategy": strategy, "implementation": implementation,
                          "model": model.state_dict(), "assignments": assignments,
                          "next_epoch": next_epoch, "rng_state": rng.bit_generator.state,
                          "epoch_counts": None if counts is None else {key: value.cpu() for key, value in counts.items()},
                          "rows_processed": rows, "sum_ll": sum_ll, "tokens": tokens})

    while len(model.heads) <= cfg["final_heads"]:
        stage = len(model.heads)
        for epoch in range(epoch0, cfg["epochs_per_stage"]):
            tick = time.monotonic()
            resume_partial = state is not None and state.get("epoch_counts") is not None and epoch == epoch0
            counts = ({key: value.to(device) for key, value in state["epoch_counts"].items()}
                      if resume_partial else model.empty_counts())
            offset = state["rows_processed"] if resume_partial else 0
            # Full-batch sufficient statistics are accumulated across ALL rows,
            # including the last partial batch. Every update uses raw token IDs.
            ll_sum = state["sum_ll"] if resume_partial else 0.0
            n_tokens = state["tokens"] if resume_partial else 0
            state = None
            for start in range(offset, len(fit), cfg["batch_size"]):
                rows = fit[start:start + cfg["batch_size"]]
                x, valid = source.raw_batch(rows, device)
                assigned = torch.as_tensor(assignments[start:start + len(rows)], device=device)
                ll, _ = model.infer(x, valid, counts, assignments=assigned)
                ll_sum += ll.sum().item()
                n_tokens += valid.sum().item()
                if start % (cfg["batch_size"] * 200) == 0:
                    emit(log, kind="progress", group=group, mode=mode, strategy=strategy,
                         heads=stage, epoch=epoch, rows=start + len(rows), seconds=time.monotonic() - tick)
                if (start // cfg["batch_size"] + 1) % cfg["checkpoint_batches"] == 0:
                    snapshot(epoch, counts, start + len(rows), ll_sum, n_tokens)
            before = model.phi.clone()
            model.update(counts, backoff, cfg["smoothing_mass"])
            changed = (model.phi - before).abs().max().item()
            if epoch == cfg["epochs_per_stage"] - 1:
                model.prune(counts, cfg["prune_threshold"])
            snapshot(epoch + 1)
            row = {"kind": "epoch", "group": group, "mode": mode, "strategy": strategy,
                   "heads": stage, "epoch": epoch, "training_sentences": len(fit),
                   "tokens": n_tokens, "sum_ll_before_update": ll_sum, "phi_max_change": changed,
                   "seconds": time.monotonic() - tick, "stats": model.stats()}
            if len(development):
                dev_ll = likelihoods(model, source, development, device, cfg["score_batch"])
                logits = dev_ll + model.weights.cpu().double().log().numpy()[None]
                maximum = logits.max(1)
                marginal = maximum + np.log(np.exp(logits - maximum[:, None]).sum(1))
                token_total = int((source.train[development] != cfg["pad_id"]).sum())
                row["development_bpt"] = float(-marginal.sum() / (np.log(2) * token_total))
            emit(log, **row)
        save(out / f"heads{stage}.pt", {"config": cfg, "strategy": strategy, "implementation": implementation,
                                      "model": model.state_dict(), "training_sentences": len(fit),
                                      "completed_stage": stage})
        if stage == cfg["final_heads"]:
            break
        # Step2: reassign using observed-token conditional head likelihood.
        head_ll = likelihoods(model, source, fit, device, cfg["score_batch"])
        assignments = head_ll.argmax(1)
        per_sentence_tokens = (source.train[fit] != cfg["pad_id"]).sum(1)
        difficulty = []
        for hi in range(stage):
            selected = assignments == hi
            difficulty.append(float(head_ll[selected, hi].sum() / per_sentence_tokens[selected].sum())
                              if selected.any() else float("inf"))
        selected_head = int(np.argmin(difficulty))
        members = np.flatnonzero(assignments == selected_head)
        if len(members) < 2:
            raise ValueError("Cannot grow a cluster with fewer than two training rows")
        # Steps3/4: flow-selected row duplication; unselected rows stay shared.
        flow_ids = rng.choice(members, min(len(members), cfg["flow_rows"]), replace=False)
        flows = model.empty_counts()
        for start in range(0, len(flow_ids), cfg["batch_size"]):
            local_ids = flow_ids[start:start + cfg["batch_size"]]
            x, valid = source.raw_batch(fit[local_ids], device)
            labels = torch.full((len(local_ids),), selected_head, device=device, dtype=torch.long)
            model.infer(x, valid, flows, assignments=labels)
        info = model.grow(selected_head, flows, cfg["grow_fraction"])
        # Recluster the selected pool on continuous teacher representations.
        labels, _ = kmeans(np.array(source.features[fit[members]], dtype=np.float32), 2,
                           seed=cfg["seed"] + group + stage)
        assignments[members[labels == 0]] = selected_head
        assignments[members[labels == 1]] = len(model.heads) - 1
        emit(log, kind="grow", group=group, from_heads=stage, to_heads=len(model.heads),
             selected_head=selected_head,
             raw_token_difficulty=[value if np.isfinite(value) else None for value in difficulty], **info)
        epoch0 = 0
        snapshot(0)
    (out / "DONE").write_text("complete\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--mode", choices=["pilot", "full"], required=True)
    parser.add_argument("--strategy", choices=["mi", "balanced"], default="mi")
    parser.add_argument("--group", type=int)
    args = parser.parse_args()
    cfg = json.loads((args.root / "config.json").read_text())
    if args.mode == "full":
        selection = json.loads((args.root / "outputs" / "selection.json").read_text())
        args.strategy = selection["strategy"]
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    source = Source(cfg, args.root)
    groups = [args.group] if args.group is not None else source.prepared["active_groups"]
    for group in groups:
        fit_group(args.root, cfg, int(group), args.mode, args.strategy, device)


if __name__ == "__main__":
    main()
