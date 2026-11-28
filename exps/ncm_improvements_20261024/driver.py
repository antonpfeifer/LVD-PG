"""Bounded development ablations, interaction check, and frozen production run."""
import argparse
from decimal import Decimal, localcontext
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from circuit import HCLTGroup
from common import Source, code_id, digest, prepare, save, write_json
from features import extract
from student import (bundle_state, development, fit_hard, fit_soft, head_scores,
                     identity, load_bundle, logsumexp, token_total)
from teacher import fit as fit_teacher


def ensure_teacher(root, cfg, kind, mode="screen", epochs=None):
    checkpoint = fit_teacher(root, cfg, kind, mode, epochs)
    extract(root, cfg, kind, mode, checkpoint)
    return checkpoint


def screen(root, cfg, variant):
    out = root / "outputs/screen" / variant["name"]
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "result.json"
    source = Source(root, cfg, variant["teacher"])
    expected = identity(root, cfg, variant, source, "screen")
    if result_path.exists():
        existing = json.loads(result_path.read_text())
        if existing["identity"] != expected or digest(root / existing["checkpoint"]) != existing["checkpoint_sha256"]:
            raise ValueError("Completed development result identity changed")
        return existing
    if variant["name"] == "soft_em":
        parent = root / "outputs/screen/baseline/hard.pt"
        models, weights, hard_metadata = load_bundle(parent, "cuda")
        group_selections = hard_metadata["group_selections"]
    else:
        parent, models, weights, hard_metadata = fit_hard(root, cfg, variant, source, "screen")
        group_selections = hard_metadata["group_selections"]
    soft = None
    if variant.get("soft"):
        path, models, weights, soft = fit_soft(root, cfg, variant, source, "screen", parent)
    else:
        path = parent
    raw = head_scores(models, source, source.dev, cfg)
    ll = logsumexp(raw + np.log(weights)[None])
    counts = np.array([(row != cfg["pad_id"]).sum() for row in source.train[source.dev]], dtype=np.uint16)
    np.save(out / "development_sentence_ll.npy", ll)
    np.save(out / "development_nonpad_tokens.npy", counts)
    result = {"identity": expected, "variant": variant, "checkpoint": str(path.relative_to(root)),
              "checkpoint_sha256": digest(path), "development_sentences": len(source.dev),
              "development_nonpad_tokens": int(counts.sum()),
              "development_nll": float(-math.fsum(map(float, ll)) / int(counts.sum())),
              "screen_fit_sentences": len(source.fit), "group_selections": group_selections,
              "soft_selection": soft,
              "model_stats": {str(g): model.stats() for g, model in models.items()},
              "test_used_for_selection": False, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    write_json(result_path, result)
    print(json.dumps(result), flush=True)
    return result


def combine(root, cfg):
    variants = json.loads((root / "variants.json").read_text())
    results = {v["name"]: json.loads((root / "outputs/screen" / v["name"] / "result.json").read_text()) for v in variants}
    for variant in variants:
        row = results[variant["name"]]
        if (row["identity"]["code_id"] != code_id(root) or row["identity"]["config"] != cfg
                or row["variant"] != variant or digest(root / row["checkpoint"]) != row["checkpoint_sha256"]):
            raise ValueError("Development result provenance changed before combination")
    baseline = results["baseline"]["development_nll"]
    better = lambda name, control="baseline": results[name]["development_nll"] < results[control]["development_nll"] - cfg["min_delta_nats"]
    flags = {"soft": better("soft_em"), "long": better("longer_training"),
             "prequant": better("prequant_features"), "diverse": better("diverse_trees"),
             "capacity": better("more_heads")}
    teacher_names = ["baseline", "continued_teacher_control", "padding_teacher", "larger_codebook"]
    best_teacher_trial = min(teacher_names, key=lambda name: results[name]["development_nll"])
    kind = results[best_teacher_trial]["variant"]["teacher"]
    if better("padding_teacher", "continued_teacher_control") and better("larger_codebook", "continued_teacher_control"):
        kind = "padding_larger"
    variant = {"name": "combined", "teacher": kind, **flags}
    ensure_teacher(root, cfg, kind)
    combined = screen(root, cfg, variant)
    options = list(results.values()) + [combined]
    selected = min(options, key=lambda row: row["development_nll"])
    kind = selected["variant"]["teacher"]
    teacher_selection = None
    if kind != "original":
        teacher_selection = json.loads((root / "teachers/screen" / kind / "selected.json").read_text())
    frozen = {"config": cfg, "code_id": code_id(root), "variant": selected["variant"],
              "group_selections": selected["group_selections"],
              "soft_epochs": selected["soft_selection"]["selected_epochs"] if selected["soft_selection"] else 0,
              "teacher_extra_epochs": teacher_selection["extra_epochs"] if teacher_selection else 0,
              "development_nll": selected["development_nll"],
              "development_results": {row["variant"]["name"]: row["development_nll"] for row in options},
              "proposed_combination": variant, "test_used_for_selection": False,
              "source_split": json.loads((root / "prepared/manifest.json").read_text()),
              "selection_note": "Screen individual changes, test beneficial combination, then choose best individual or combination by full marginal development NLL."}
    path = root / "outputs/frozen.json"
    if path.exists() and json.loads(path.read_text()) != frozen:
        raise ValueError("Refusing to change frozen production settings")
    write_json(path, frozen)
    print(json.dumps(frozen), flush=True)


def original_full_parent(root, cfg, variant, source):
    """Explicit production warm start for the isolated soft-only trial."""
    out = root / "outputs/full" / variant["name"]
    target = out / "hard.pt"
    if target.exists():
        return target
    baseline = Path(cfg["baseline_root"])
    result = json.loads((baseline / "outputs/full_evaluation/result.json").read_text())
    models, parents = {}, {}
    for group, heads in [(6, 4), (7, 3)]:
        path = baseline / f"outputs/full_mi/group{group}/heads{heads}.pt"
        expected = result["provenance"]["checkpoints"][str(path.relative_to(baseline))]
        if digest(path) != expected:
            raise ValueError("Original full-student checkpoint changed")
        state = torch.load(path, map_location="cpu", weights_only=False)
        models[group] = HCLTGroup.from_state(state["model"], "cuda")
        parents[str(path)] = expected
    weights = np.load(baseline / "outputs/full_evaluation/root_weights.npy")
    save(target, bundle_state(models, weights, {"identity": identity(root, cfg, variant, source, "full"),
                                              "initialization": "Explicit warm start from verified original 8M-trained student",
                                              "parent_checkpoints": parents, "training_sentences": cfg["train_sentences"]}))
    return target


@torch.no_grad()
def evaluate(root, cfg, frozen, source, path, models, weights):
    out = root / "outputs/full_evaluation"
    out.mkdir(parents=True, exist_ok=True)
    provenance = {"code_id": code_id(root), "config": cfg, "frozen_sha256": digest(root / "outputs/frozen.json"),
                  "bundle_path": str(path.relative_to(root)), "bundle_sha256": digest(path),
                  "teacher_features": source.manifest, "split": frozen["source_split"],
                  "source_sha256": {p.name: digest(p) for p in sorted(root.glob("*.py"))}}
    target = out / "result.json"
    for name in ["train", "test"]:
        if digest(cfg[f"{name}_path"]) != frozen["source_split"][f"{name}_sha256"]:
            raise ValueError("Original dataset changed")
    if target.exists():
        existing = json.loads(target.read_text())
        if existing["provenance"] != provenance:
            raise ValueError("Completed test result identity differs")
        for name, value in existing["artifacts_sha256"].items():
            if digest(out / name) != value:
                raise ValueError("Completed test evidence changed")
        return
    if not np.isfinite(weights).all() or (weights < 0).any() or abs(weights.sum() - 1) > 1e-10:
        raise ValueError("Invalid full-model root weights")
    for model in models.values():
        for distribution in [model.phi, model.pool, model.weights, *[h.initial for h in model.heads]]:
            if not torch.isfinite(distribution).all() or (distribution < 0).any():
                raise ValueError("Invalid full-model parameter")
            if not torch.allclose(distribution.sum(-1), torch.ones_like(distribution.sum(-1)), atol=1e-10, rtol=0):
                raise ValueError("Unnormalized full-model parameter")
    # Independent log-domain CPU replay on training rows only.
    ids = np.arange(8)
    gpu = head_scores(models, source, ids, cfg)
    x, valid = source.batch(ids, "cpu")
    reference = []
    missing = []
    for model in models.values():
        cpu = HCLTGroup.from_state(model.state_dict(), "cpu", torch.float64)
        potential = cpu.potentials(x, valid)
        reference.append(torch.stack([cpu.forward_log(head, potential)[0] for head in cpu.heads], 1).numpy())
        empty = torch.ones_like(potential)
        missing.append(torch.stack([cpu.forward_log(head, empty)[0] for head in cpu.heads], 1).numpy())
    error = float(np.max(np.abs(gpu - np.concatenate(reference, axis=1))))
    empty_error = float(np.max(np.abs(logsumexp(np.concatenate(missing, axis=1) + np.log(weights)[None]))))
    if error > 1e-6 or empty_error > 1e-9:
        raise ValueError("Independent full-model numerical check failed")
    test = np.load(cfg["test_path"], mmap_mode="r")
    if test.shape != (cfg["test_sentences"], cfg["positions"]):
        raise ValueError("Original test sentence count changed")
    marker = out / "progress.json"
    offset = 0
    if marker.exists():
        progress = json.loads(marker.read_text())
        if progress["provenance"] != provenance:
            raise ValueError("Partial test result identity differs")
        offset = progress["rows"]
    ll = np.lib.format.open_memmap(out / "sentence_ll.npy", mode="r+" if marker.exists() else "w+",
                                  dtype=np.float64, shape=(len(test),))
    counts = np.lib.format.open_memmap(out / "nonpad_tokens.npy", mode="r+" if marker.exists() else "w+",
                                      dtype=np.uint16, shape=(len(test),))
    device = next(iter(models.values())).phi.device
    for start in range(offset, len(test), cfg["score_batch"]):
        end = min(start + cfg["score_batch"], len(test))
        raw = torch.tensor(np.array(test[start:end], dtype=np.int64), device=device)
        valid = raw != cfg["pad_id"]
        heads = torch.cat([model.infer(raw, valid)[1] for model in models.values()], 1).cpu().numpy()
        marginal = logsumexp(heads + np.log(weights)[None])
        if not np.isfinite(marginal).all():
            raise FloatingPointError("Nonfinite complete sentence likelihood")
        ll[start:end] = marginal
        counts[start:end] = valid.sum(1).cpu().numpy()
        if (start // cfg["score_batch"]) % 200 == 0 or end == len(test):
            ll.flush(); counts.flush()
            write_json(marker, {"provenance": provenance, "rows": end})
            print(json.dumps({"stage": "full_test", "rows": end, "total": len(test)}), flush=True)
    total_tokens = int(counts.sum(dtype=np.uint64))
    if total_tokens != cfg["test_tokens"] or not np.all(counts > 0):
        raise ValueError("Original test token count changed")
    total_ll = math.fsum(map(float, ll))
    with localcontext() as ctx:
        ctx.prec = 60
        exact_ll = sum((Decimal.from_float(float(value)) for value in ll), Decimal(0))
        decimal_ppl = (-exact_ll / Decimal(total_tokens)).exp()
    ppl = math.exp(-total_ll / total_tokens)
    if abs(float(decimal_ppl) - ppl) / ppl > 1e-12:
        raise ValueError("Independent aggregate arithmetic disagrees")
    np.save(out / "root_weights.npy", weights)
    result = {"test_sentences": len(test), "test_nonpad_tokens": total_tokens,
              "training_sentences": len(source.fit), "training_nonpad_tokens": token_total(source, source.fit),
              "sum_sentence_ll": total_ll, "full_model_perplexity": ppl,
              "decimal_perplexity": str(decimal_ppl), "decimal_sum_sentence_ll": str(exact_ll),
              "formula": "exp(-sum(sentence_LL)/sum(nonpad_tokens))", "selected": frozen,
              "numerical_check": {"training_rows": 8, "gpu_vs_cpu_log_domain_max_abs_ll": error,
                                  "all_missing_max_abs_ll": empty_error},
              "provenance": provenance, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "artifacts_sha256": {name: digest(out / name) for name in ["sentence_ll.npy", "nonpad_tokens.npy", "root_weights.npy"]},
              "limits": ["Original fixed 50-position, supplied-length tokenizer protocol; padding marginalized.",
                         "Original teacher and original student already saw all 8M training IDs, including internal development, before this suite.",
                         "Teacher continuation screening excludes development but inherits the same pretrained exposure.",
                         "Each individual change was screened on training-derived development; only the selected frozen production model was test-scored.",
                         "Historical throwaway teacher smoke scored 128 original test rows without model selection."]}
    if result["training_nonpad_tokens"] != cfg["train_tokens"]:
        raise ValueError("Incomplete production training token counts")
    write_json(target, result)
    print(json.dumps(result), flush=True)


def production(root, cfg):
    frozen = json.loads((root / "outputs/frozen.json").read_text())
    if frozen["config"] != cfg or frozen["code_id"] != code_id(root):
        raise ValueError("Frozen production implementation changed")
    variant = frozen["variant"]
    ensure_teacher(root, cfg, variant["teacher"], "full", frozen["teacher_extra_epochs"])
    source = Source(root, cfg, variant["teacher"], "full")
    soft_only = variant["name"] == "soft_em"
    if soft_only:
        parent = original_full_parent(root, cfg, variant, source)
        models, weights, _ = load_bundle(parent, "cuda")
    else:
        parent, models, weights, _ = fit_hard(root, cfg, variant, source, "full", frozen=frozen["group_selections"])
    if variant.get("soft"):
        path, models, weights, _ = fit_soft(root, cfg, variant, source, "full", parent, frozen["soft_epochs"])
    else:
        path = parent
    evaluate(root, cfg, frozen, source, path, models, weights)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "teacher", "screen", "combine", "production"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--kind", default="original")
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    cfg = json.loads((root / "suite.json").read_text())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.stage == "prepare":
        prepare(root, cfg)
    elif args.stage == "teacher":
        ensure_teacher(root, cfg, args.kind)
    elif args.stage == "screen":
        variant = json.loads((root / "variants.json").read_text())[args.index]
        screen(root, cfg, variant)
    elif args.stage == "combine":
        combine(root, cfg)
    else:
        production(root, cfg)


if __name__ == "__main__":
    main()
