"""Observed-token HCLT ablations, convergence stopping, and joint soft EM."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from circuit import HCLTGroup
from common import code_id, digest, emit, save, write_json
from structure import chow_liu, initial_tree, kmeans


def identity(root, cfg, variant, source, mode):
    return {"code_id": code_id(root), "config": cfg, "variant": variant, "mode": mode,
            "teacher_features": source.manifest["identity"]}


def make_group(source, cfg, variant, group, ids, device):
    features = source.prequant if variant.get("prequant") else source.reconstructed
    number = min(cfg["initial_heads"], max(1, len(ids) // 32))
    labels, _ = kmeans(np.array(features[ids], dtype=np.float32), number, cfg["seed"] + group)
    model = HCLTGroup(source.phi(group, device), seed=cfg["seed"] + group)
    rng = np.random.default_rng(cfg["seed"] + group)
    for head in range(number):
        members = ids[labels == head]
        selected = rng.choice(members, min(len(members), cfg["structure_rows"]), replace=False)
        codes = np.array(source.codes[selected, 1:], dtype=np.int64)
        valid = np.array(source.train[selected]) != cfg["pad_id"]
        parents = chow_liu(codes, valid, source.states)
        initial, transitions = initial_tree(codes, valid, parents, source.states, device)
        model.add_head(parents, initial, transitions)
    return model, labels


@torch.no_grad()
def head_scores(models, source, ids, cfg, output=None):
    total_heads = sum(len(model.heads) for model in models.values())
    shape = (len(ids), total_heads)
    values = (np.lib.format.open_memmap(output, mode="w+", dtype=np.float64, shape=shape)
              if output is not None else np.empty(shape, dtype=np.float64))
    device = next(iter(models.values())).phi.device
    for start in range(0, len(ids), cfg["score_batch"]):
        rows = ids[start:start + cfg["score_batch"]]
        x, valid = source.batch(rows, device)
        ll = torch.cat([model.infer(x, valid)[1] for model in models.values()], 1)
        if not torch.isfinite(ll).all():
            raise FloatingPointError("Nonfinite head likelihood")
        values[start:start + len(rows)] = ll.cpu().numpy()
    if output is not None:
        values.flush()
    return values


def logsumexp(values):
    maximum = values.max(1)
    return maximum + np.log(np.exp(values - maximum[:, None]).sum(1))


def fit_root(head_ll, iterations):
    weights = np.full(head_ll.shape[1], 1 / head_ll.shape[1], dtype=np.float64)
    for _ in range(iterations):
        counts = np.zeros_like(weights)
        for start in range(0, len(head_ll), 65536):
            joint = head_ll[start:start + 65536] + np.log(weights)[None]
            counts += np.exp(joint - logsumexp(joint)[:, None]).sum(0)
        weights = (counts + 1e-8) / (counts.sum() + len(counts) * 1e-8)
    return weights


def token_total(source, ids):
    return sum(int((source.train[ids[start:start + 65536]] != source.cfg["pad_id"]).sum())
               for start in range(0, len(ids), 65536))


def development(models, weights, source, cfg):
    ll = head_scores(models, source, source.dev, cfg)
    return float(-logsumexp(ll + np.log(weights)[None]).sum() / token_total(source, source.dev))


def bundle_state(models, weights, metadata):
    return {"models": {str(g): model.state_dict() for g, model in models.items()},
            "weights": np.asarray(weights).tolist(), **metadata}


def load_bundle(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    models = {int(g): HCLTGroup.from_state(value, device) for g, value in state["models"].items()}
    return models, np.array(state["weights"], dtype=np.float64), state


def rewire(model, source, ids, cfg, device):
    """Diversify only the new head; changed edges receive fresh parameters."""
    head = model.heads[-1]
    positions = cfg["positions"]
    parents = ([-1] + [(i - 1) // 2 for i in range(1, positions)]
               if len(model.heads) % 2 else [-1] + list(range(positions - 1)))
    chosen = ids[:cfg["structure_rows"]]
    codes = np.array(source.codes[chosen, 1:], dtype=np.int64)
    valid = np.array(source.train[chosen]) != cfg["pad_id"]
    initial, transitions = initial_tree(codes, valid, parents, source.states, device)
    changed = 0
    for node in range(1, positions):
        if parents[node] != head.parents[node]:
            offset = len(model.pool)
            model.pool = torch.cat([model.pool, transitions[node].to(model.phi)])
            model.allowed = torch.cat([model.allowed, torch.ones_like(transitions[node], dtype=torch.bool)])
            head.rows[node] = torch.arange(offset, offset + source.states, device=device)
            changed += 1
    head.parents, head.initial = parents, initial.to(model.phi)
    return changed


def fit_group(root, cfg, variant, source, group, mode, out, device, frozen=None):
    ident = identity(root, cfg, variant, source, mode)
    ids = source.fit[source.groups[source.fit] == group]
    dev = source.dev[source.groups[source.dev] == group]
    cap = cfg["capacity_heads"] if variant.get("capacity") else cfg["base_head_caps"].get(str(group), cfg["default_heads"])
    cap = min(cap, max(1, len(ids) // 2))
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, selected = out / "resume.pt", out / "selected.json"
    if selected.exists():
        meta = json.loads(selected.read_text())
        if meta["identity"] != ident:
            raise ValueError("Student group selection identity changed")
        state = torch.load(out / meta["checkpoint"], map_location="cpu", weights_only=False)
        return HCLTGroup.from_state(state["model"], device), meta
    resume = torch.load(checkpoint, map_location="cpu", weights_only=False) if checkpoint.exists() else None
    rng = np.random.default_rng(cfg["seed"] + group)
    if resume:
        if resume["identity"] != ident:
            raise ValueError("Student checkpoint identity changed")
        model = HCLTGroup.from_state(resume["model"], device)
        labels, epoch0 = resume["labels"], resume["next_epoch"]
        rng.bit_generator.state = resume["rng"]
        budgets, best, best_epoch, stale = resume["budgets"], resume["best"], resume["best_epoch"], resume["stale"]
    else:
        model, labels = make_group(source, cfg, variant, group, ids, device)
        epoch0, budgets, best, best_epoch, stale = 0, {}, None, 0, 0
    backoff = torch.tensor(source.backoff, dtype=torch.float64, device=device)
    def snapshot(epoch, counts=None, rows=0, ll_sum=0.0, tokens=0):
        save(checkpoint, {"identity": ident, "model": model.state_dict(), "labels": labels,
                          "next_epoch": epoch, "rng": rng.bit_generator.state, "budgets": budgets,
                          "best": best, "best_epoch": best_epoch, "stale": stale,
                          "counts": None if counts is None else {k: v.cpu() for k, v in counts.items()},
                          "rows": rows, "ll_sum": ll_sum, "tokens": tokens})
    while len(model.heads) <= cap:
        stage = len(model.heads)
        best_path = out / f"stage{stage}_best.pt"
        maximum = cfg["long_stage_epochs"] if variant.get("long") else cfg["baseline_stage_epochs"]
        if mode == "full":
            maximum = int(frozen.get("budgets", {}).get(str(stage), maximum)) if frozen else maximum
        end_epoch = epoch0
        stopped = variant.get("long") and mode == "screen" and len(dev) and stale >= cfg["patience"]
        for epoch in range(epoch0, epoch0 if stopped else maximum):
            partial = resume is not None and resume.get("counts") is not None and epoch == epoch0
            counts = {k: v.to(device) for k, v in resume["counts"].items()} if partial else model.empty_counts()
            offset = resume["rows"] if partial else 0
            ll_sum, tokens = (resume["ll_sum"], resume["tokens"]) if partial else (0.0, 0)
            resume = None
            tick = time.monotonic()
            for start in range(offset, len(ids), cfg["student_batch"]):
                rows = ids[start:start + cfg["student_batch"]]
                x, valid = source.batch(rows, device)
                assigned = torch.tensor(labels[start:start + len(rows)], device=device)
                ll, _ = model.infer(x, valid, counts, assignments=assigned)
                ll_sum += ll.sum().item()
                tokens += int(valid.sum())
                if (start // cfg["student_batch"] + 1) % cfg["checkpoint_batches"] == 0:
                    snapshot(epoch, counts, start + len(rows), ll_sum, tokens)
                if start % (cfg["student_batch"] * 200) == 0:
                    emit(out / "progress.jsonl", kind="progress", group=group, stage=stage, epoch=epoch, rows=start + len(rows))
            model.update(counts, backoff, cfg["smoothing_mass"])
            end_epoch = epoch + 1
            val = None
            if mode == "screen" and len(dev):
                raw = head_scores({group: model}, source, dev, cfg)
                val = float(-logsumexp(raw + model.weights.cpu().log().numpy()[None]).sum() / token_total(source, dev))
            improvement = val is not None and (best is None or val < best - cfg["min_delta_nats"])
            if improvement or not best_path.exists():
                best, best_epoch, stale = val, epoch + 1, 0
                save(best_path, {"identity": ident, "model": model.state_dict()})
            else:
                stale += 1
            emit(out / "progress.jsonl", kind="epoch", group=group, heads=stage, epoch=epoch + 1,
                 sentences=len(ids), tokens=tokens, sum_ll_before_update=ll_sum, development_nll=val,
                 seconds=time.monotonic() - tick, stats=model.stats())
            snapshot(epoch + 1)
            if variant.get("long") and mode == "screen" and len(dev) and stale >= cfg["patience"]:
                break
        chosen_epoch = best_epoch if variant.get("long") and mode == "screen" and len(dev) else end_epoch
        if variant.get("long") and mode == "screen" and len(dev):
            model = HCLTGroup.from_state(torch.load(best_path, map_location="cpu", weights_only=False)["model"], device)
        # Prune using posterior flows of the selected epoch's model, not stale
        # sufficient statistics from a later, rejected validation checkpoint.
        flows = model.empty_counts()
        sample = rng.choice(len(ids), min(len(ids), cfg["flow_rows"]), replace=False)
        for start in range(0, len(sample), cfg["student_batch"]):
            loc = sample[start:start + cfg["student_batch"]]
            x, valid = source.batch(ids[loc], device)
            model.infer(x, valid, flows, assignments=torch.tensor(labels[loc], device=device))
        model.prune(flows, cfg["prune_threshold"])
        budgets[str(stage)] = chosen_epoch
        save(out / f"heads{stage}.pt", {"identity": ident, "model": model.state_dict(), "sentences": len(ids), "budgets": budgets})
        if stage == cap:
            break
        raw = head_scores({group: model}, source, ids, cfg)
        labels = raw.argmax(1)
        lengths = (source.train[ids] != cfg["pad_id"]).sum(1)
        difficulty = [float(raw[labels == h, h].sum() / lengths[labels == h].sum())
                      if np.any(labels == h) else float("inf") for h in range(stage)]
        eligible = [h for h in range(stage) if np.count_nonzero(labels == h) >= 2]
        if not eligible:
            cap = stage
            break
        target = min(eligible, key=lambda h: difficulty[h])
        members = np.flatnonzero(labels == target)
        flow = model.empty_counts()
        locs = rng.choice(members, min(len(members), cfg["flow_rows"]), replace=False)
        for start in range(0, len(locs), cfg["student_batch"]):
            loc = locs[start:start + cfg["student_batch"]]
            x, valid = source.batch(ids[loc], device)
            model.infer(x, valid, flow, assignments=torch.full((len(loc),), target, device=device, dtype=torch.long))
        info = model.grow(target, flow, cfg["grow_fraction"])
        features = source.prequant if variant.get("prequant") else source.reconstructed
        split, _ = kmeans(np.array(features[ids[members]], dtype=np.float32), 2, cfg["seed"] + group + stage)
        labels[members[split == 0]], labels[members[split == 1]] = target, len(model.heads) - 1
        changed = rewire(model, source, ids[members[split == 1]], cfg, device) if variant.get("diverse") else 0
        emit(out / "progress.jsonl", kind="grow", group=group, from_heads=stage, changed_tree_edges=changed, **info)
        epoch0, best, best_epoch, stale = 0, None, 0, 0
        snapshot(0)
    metadata = {"identity": ident, "checkpoint": f"heads{cap}.pt", "budgets": budgets, "heads": cap, "sentences": len(ids)}
    write_json(selected, metadata)
    return model, metadata


def fit_hard(root, cfg, variant, source, mode, device="cuda", frozen=None):
    out = root / "outputs" / mode / variant["name"]
    result = out / "hard.pt"
    if result.exists():
        models, weights, metadata = load_bundle(result, device)
        if metadata["identity"] != identity(root, cfg, variant, source, mode):
            raise ValueError("Completed hard-fit bundle identity changed")
        return result, models, weights, metadata
    models, selections = {}, {}
    for group in source.active:
        group_frozen = (frozen or {}).get(str(group))
        models[group], selections[str(group)] = fit_group(root, cfg, variant, source, group, mode,
                                                          out / f"group{group}", device, group_frozen)
    ll = head_scores(models, source, source.fit, cfg, out / "root_training_head_ll.npy")
    weights = fit_root(ll, cfg["root_em_iterations"])
    metadata = {"identity": identity(root, cfg, variant, source, mode), "group_selections": selections}
    save(result, bundle_state(models, weights, metadata))
    return result, models, weights, metadata


def fit_soft(root, cfg, variant, source, mode, parent, maximum=None, device="cuda"):
    out = root / "outputs" / mode / variant["name"] / "soft"
    out.mkdir(parents=True, exist_ok=True)
    ident = {**identity(root, cfg, variant, source, mode), "parent_sha256": digest(parent)}
    selected_path = out / "selected.json"
    if selected_path.exists():
        selected = json.loads(selected_path.read_text())
        if selected["identity"] != ident:
            raise ValueError("Joint EM selection identity changed")
        path = out / selected["checkpoint"]
        models, weights, _ = load_bundle(path, device)
        return path, models, weights, selected
    resume_path = out / "resume.pt"
    resume = torch.load(resume_path, map_location="cpu", weights_only=False) if resume_path.exists() else None
    if resume is not None and resume["identity"] != ident:
        raise ValueError("Joint EM checkpoint identity changed")
    models, weights, _ = load_bundle(resume_path if resume else parent, device)
    epoch0 = resume["next_epoch"] if resume else 0
    best, best_epoch, stale = (resume["best"], resume["best_epoch"], resume["stale"]) if resume else (None, 0, 0)
    ids, backoff = source.fit, torch.tensor(source.backoff, dtype=torch.float64, device=device)
    maximum = cfg["soft_epochs"] if maximum is None else maximum
    def snapshot(epoch, counts=None, rows=0, ll_sum=0.0, tokens=0):
        metadata = {"identity": ident, "next_epoch": epoch, "best": best, "best_epoch": best_epoch,
                    "stale": stale, "rows": rows, "ll_sum": ll_sum, "tokens": tokens,
                    "counts": None if counts is None else {str(g): {k: v.cpu() for k, v in c.items()} for g, c in counts.items()}}
        save(resume_path, bundle_state(models, weights, metadata))
    # Epoch zero is a valid development candidate: soft EM may overfit.
    if resume is None:
        best = development(models, weights, source, cfg) if mode == "screen" else None
        save(out / "best.pt", bundle_state(models, weights, {"identity": ident}))
        snapshot(0)
    stopped = mode == "screen" and stale >= cfg["patience"]
    for epoch in range(epoch0, epoch0 if stopped else maximum):
        partial = resume is not None and resume.get("counts") is not None and epoch == epoch0
        counts = ({int(g): {k: v.to(device) for k, v in values.items()} for g, values in resume["counts"].items()}
                  if partial else {g: model.empty_counts() for g, model in models.items()})
        offset = resume["rows"] if partial else 0
        ll_sum, tokens = (resume["ll_sum"], resume["tokens"]) if partial else (0.0, 0)
        resume = None
        for start in range(offset, len(ids), cfg["student_batch"]):
            rows = ids[start:start + cfg["student_batch"]]
            x, valid = source.batch(rows, device)
            raw = torch.cat([model.infer(x, valid)[1] for model in models.values()], 1)
            joint = raw + torch.tensor(weights, dtype=torch.float64, device=device).log()[None]
            marginal = joint.logsumexp(1)
            posterior = (joint - marginal[:, None]).exp()
            column = 0
            for group, model in models.items():
                number = len(model.heads)
                model.infer(x, valid, counts[group], head_responsibilities=posterior[:, column:column + number])
                column += number
            ll_sum += marginal.sum().item()
            tokens += int(valid.sum())
            if start % (cfg["student_batch"] * 200) == 0:
                emit(out / "progress.jsonl", kind="soft_progress", epoch=epoch, rows=start + len(rows))
            if (start // cfg["student_batch"] + 1) % cfg["checkpoint_batches"] == 0:
                snapshot(epoch, counts, start + len(rows), ll_sum, tokens)
        masses = []
        for group, model in models.items():
            model.update(counts[group], backoff, cfg["smoothing_mass"])
            masses.extend(counts[group]["weights"].cpu().numpy())
        masses = np.array(masses, dtype=np.float64)
        weights = (masses + 1e-8) / (masses.sum() + len(masses) * 1e-8)
        column = 0
        for model in models.values():
            local = weights[column:column + len(model.heads)]
            model.weights = torch.tensor(local / local.sum(), device=device, dtype=model.phi.dtype)
            column += len(model.heads)
        value = development(models, weights, source, cfg) if mode == "screen" else None
        if mode == "full" or value < best - cfg["min_delta_nats"]:
            best, best_epoch, stale = value, epoch + 1, 0
            save(out / "best.pt", bundle_state(models, weights, {"identity": ident}))
        else:
            stale += 1
        emit(out / "progress.jsonl", kind="soft_epoch", epoch=epoch + 1, sentences=len(ids), tokens=tokens,
             sum_ll_before_update=ll_sum, development_nll=value)
        snapshot(epoch + 1)
        if mode == "screen" and stale >= cfg["patience"]:
            break
    selected = {"identity": ident, "checkpoint": "best.pt", "selected_epochs": best_epoch,
                "development_nll": best, "maximum_epochs": maximum}
    write_json(selected_path, selected)
    path = out / "best.pt"
    models, weights, _ = load_bundle(path, device)
    return path, models, weights, selected
