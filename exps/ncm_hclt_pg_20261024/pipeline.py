"""Resumable isolated pilot -> selection -> full fit -> complete test workflow."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from data import Source
from scoring import (digest, fit_weights, load_model, marginal, numerical_check,
                     score_heads, token_counts, write_json)
from selection import compare_strategy, previous_baseline


def run(root, *args):
    subprocess.run([sys.executable, *args, "--root", str(root)], cwd=root, check=True)


def choose(root, cfg):
    target = root / "outputs" / "selection.json"
    if target.exists():
        result = json.loads(target.read_text())
        if result["config"] != cfg:
            raise ValueError("Frozen selection configuration differs")
        return result
    run(root, "train.py", "--mode", "pilot", "--strategy", "mi")
    baseline = previous_baseline(root, cfg)
    mi = compare_strategy(root, cfg, "mi")
    options = [mi["best"]]
    # Predeclared fallback trigger: >0.02 nats/token worse than the baseline
    # on internal TRAINING development rows, never original held-out test rows.
    fallback = mi["best"]["development_nats_per_token"] > baseline["development_nats_per_token"] + cfg["fallback_tolerance_nats"]
    if fallback:
        run(root, "train.py", "--mode", "pilot", "--strategy", "balanced")
        options.append(compare_strategy(root, cfg, "balanced")["best"])
    winner = min(options, key=lambda x: x["development_nats_per_token"])
    result = {**winner, "config": cfg, "fallback_triggered": fallback, "baseline": baseline,
              "options": options, "selection_protocol": "Training internal development only; frozen before full fitting and test scoring.",
              "limitation": "The fixed preexisting VQ-VAE teacher has seen all 8M training rows, including internal development rows."}
    write_json(target, result)
    print(json.dumps({"stage": "selection_frozen", **result}), flush=True)
    return result


def evaluate(root, cfg, selection):
    out = root / "outputs" / "full_evaluation"
    out.mkdir(parents=True, exist_ok=True)
    source = Source(cfg, root)
    checkpoints, models = [], []
    for group in source.prepared["active_groups"]:
        stage = selection["heads_by_group"][str(group)]
        path = root / "outputs" / f"full_{selection['strategy']}" / f"group{group}" / f"heads{stage}.pt"
        model = load_model(path, cfg)
        for distribution in [model.phi, model.pool, model.weights, *[h.initial for h in model.heads]]:
            if not torch.isfinite(distribution).all() or (distribution < 0).any():
                raise ValueError("Invalid probability parameters")
            if not torch.allclose(distribution.sum(-1), torch.ones_like(distribution.sum(-1)), atol=2e-5, rtol=0):
                raise ValueError("Unnormalized model parameters")
        checkpoints.append(path)
        models.append(model)
    provenance = {"selection_sha256": digest(root / "outputs/selection.json"),
                  "checkpoints": {str(path.relative_to(root)): digest(path) for path in checkpoints},
                  "source": {path.name: digest(path) for path in sorted(root.glob("*.py"))},
                  "prepared_manifest_sha256": digest(root / "prepared/manifest.json")}
    # Hash source arrays again before scoring; never accept silent dataset changes.
    for key in ["train", "test"]:
        actual = digest(cfg[f"{key}_path"])
        if actual != source.prepared[f"{key}_sha256"]:
            raise ValueError(f"Changed {key} dataset")
        provenance[f"{key}_sha256"] = actual
    if (out / "result.json").exists():
        previous = json.loads((out / "result.json").read_text())
        if previous["provenance"] != provenance or previous["selection"] != selection:
            raise ValueError("Completed result provenance differs; preserve it and use a new experiment")
        for name, expected in previous["artifacts_sha256"].items():
            if digest(out / name) != expected:
                raise ValueError(f"Completed result artifact changed: {name}")
        return
    train_ll = score_heads(models, source.train, cfg, out / "training_head_ll.npy", identity=provenance)
    weights = fit_weights(train_ll, cfg["root_em_iterations"])
    np.save(out / "root_weights.npy", weights)
    check = numerical_check(models, checkpoints, cfg, source.train, weights)
    write_json(out / "numerical_check.json", check)
    # Original 2M test is opened for LOSS evaluation only after selection/full fit.
    test = np.load(cfg["test_path"], mmap_mode="r")
    if test.shape != (2000000, cfg["positions"]):
        raise ValueError("Original held-out sentence count differs")
    head_ll = score_heads(models, test, cfg, out / "test_head_ll.npy", identity=provenance)
    sentence_ll = np.lib.format.open_memmap(out / "sentence_ll.npy", mode="w+", dtype=np.float64, shape=(len(test),))
    for start in range(0, len(test), 65536):
        sentence_ll[start:start + 65536] = marginal(head_ll[start:start + 65536], weights)
    sentence_ll.flush()
    tokens = token_counts(test, cfg["pad_id"])
    np.save(out / "nonpad_tokens.npy", tokens)
    n_tokens = int(tokens.sum(dtype=np.uint64))
    total_ll = math.fsum(map(float, sentence_ll))
    if not np.isfinite(sentence_ll).all() or not np.all(tokens > 0):
        raise ValueError("Invalid complete sentence scoring")
    if n_tokens != 51453783:
        raise ValueError("Unexpected original test token count")
    artifacts = {name: digest(out / name) for name in ["sentence_ll.npy", "nonpad_tokens.npy", "root_weights.npy"]}
    result = {"test_sentences": len(test), "test_nonpad_tokens": n_tokens,
              "training_sentences": len(source.train), "training_tokens": source.prepared["training_tokens"],
              "sum_sentence_ll": total_ll, "nats_per_token": -total_ll / n_tokens,
              "full_model_perplexity": math.exp(-total_ll / n_tokens),
              "formula": "exp(-sum(sentence_ll) / sum(nonpad_tokens))",
              "selection": selection, "root_weights": weights.tolist(), "numerical_check": check,
              "model_stats": [model.stats() for model in models], "provenance": provenance,
              "artifacts_sha256": artifacts, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "protocol_limits": ["Fixed 50-position sentences; padding marginalized, no sentence-length probability.",
                                  "Teacher trained previously on all 8M; internal development is only held out from pilot student fitting.",
                                  "Existing baseline was fitted on all 8M including internal development.",
                                  "Earlier throwaway teacher smoke scored 128 original test rows; no model selection used those scores.",
                                  "Float64 scaled messages with exact log-domain replay for extreme evidence; CPU float64 replay reported separately.",
                                  "Selection fits sampled training sentences; full checkpoints refit all 8M with fixed epoch budgets."]}
    write_json(out / "provenance.json", provenance)
    write_json(out / "result.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    root = args.root
    cfg = json.loads((root / "config.json").read_text())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    run(root, "prepare.py")
    selection = choose(root, cfg)
    if not args.pilot_only:
        run(root, "train.py", "--mode", "full")
        evaluate(root, cfg, selection)


if __name__ == "__main__":
    main()
