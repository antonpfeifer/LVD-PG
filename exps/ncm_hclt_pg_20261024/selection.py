"""Choose HCLT stages on internal training development rows, never the test."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch

from data import Source
from scoring import digest, fit_weights, load_model, marginal, score_heads, token_counts, write_json


def selection_rows(source, cfg):
    fit, dev = [], []
    for group in source.prepared["active_groups"]:
        group_fit, group_dev = source.rows(group, "pilot")
        fit.append(group_fit)
        dev.append(group_dev)
    return np.sort(np.concatenate(fit)), np.sort(np.concatenate(dev))


def compare_strategy(root, cfg, strategy):
    source = Source(cfg, root)
    fit, dev = selection_rows(source, cfg)
    out = root / "outputs" / "selection_cache" / strategy
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "fit_ids.npy", fit)
    np.save(out / "development_ids.npy", dev)
    tables = {}
    groups = source.prepared["active_groups"]
    stages = range(cfg["initial_heads"], cfg["final_heads"] + 1)
    for group in groups:
        for stage in stages:
            path = root / "outputs" / f"pilot_{strategy}" / f"group{group}" / f"heads{stage}.pt"
            model = load_model(path, cfg)
            identity = {"checkpoint_sha256": digest(path), "train_sha256": source.prepared["train_sha256"]}
            tables[group, stage] = tuple(score_heads([model], source.train, cfg,
                                                     out / f"g{group}_h{stage}_{name}.npy", ids=ids,
                                                     identity={**identity, "rows": name,
                                                               "ids_sha256": digest(out / f"{name}_ids.npy")})
                                         for name, ids in [("fit", fit), ("development", dev)])
            del model
    tokens = token_counts(source.train, cfg["pad_id"], dev)
    candidates = []
    for combination in itertools.product(stages, repeat=len(groups)):
        fit_ll = np.concatenate([tables[g, h][0] for g, h in zip(groups, combination)], axis=1)
        dev_ll = np.concatenate([tables[g, h][1] for g, h in zip(groups, combination)], axis=1)
        weights = fit_weights(fit_ll, cfg["root_em_iterations"])
        ll = marginal(dev_ll, weights)
        candidates.append({"strategy": strategy, "heads_by_group": dict(zip(map(str, groups), combination)),
                           "development_nats_per_token": float(-ll.sum() / tokens.sum()),
                           "pilot_fit_sentences": len(fit), "development_sentences": len(dev),
                           "development_tokens": int(tokens.sum()), "pilot_root_weights": weights.tolist()})
    result = {"best": min(candidates, key=lambda x: x["development_nats_per_token"]), "candidates": candidates}
    write_json(out / "comparison.json", result)
    return result


@torch.no_grad()
def previous_baseline(root, cfg):
    """Old completed chain model, evaluated only on the same training dev rows."""
    path = root / "outputs" / "baseline_development.json"
    if path.exists():
        return json.loads(path.read_text())
    source = Source(cfg, root)
    _, dev = selection_rows(source, cfg)
    teacher_root = Path(cfg["teacher_root"])
    sys.path.insert(0, str(teacher_root))
    from model import ChainPC, build_teacher, decoder_table
    old_cfg = json.loads((teacher_root / "config.json").read_text())
    teacher = build_teacher(old_cfg).cuda().eval()
    state = torch.load(teacher_root / "runs/full/teacher.pt", map_location="cpu", weights_only=False)
    teacher.load_state_dict(state["model"])
    phi = decoder_table(teacher)
    del teacher, state
    pc = ChainPC(old_cfg["global_codes"], old_cfg["pc_states"], old_cfg["local_codes"], device="cuda")
    state = torch.load(teacher_root / "runs/full/pc.pt", map_location="cpu", weights_only=False)
    pc.load_state_dict(state["model"])
    emissions = pc.token_table(phi)
    del phi, state
    total, tokens = 0.0, 0
    for start in range(0, len(dev), cfg["score_batch"]):
        x, valid = source.raw_batch(dev[start:start + cfg["score_batch"]], "cuda")
        total += pc.infer(x, valid, emissions).sum().item()
        tokens += valid.sum().item()
    result = {"development_nats_per_token": -total / tokens, "sentences": len(dev), "tokens": tokens,
              "pc_sha256": digest(teacher_root / "runs/full/pc.pt"),
              "limitation": "Existing teacher and baseline were trained on all 8M, including internal development rows."}
    write_json(path, result)
    return result
