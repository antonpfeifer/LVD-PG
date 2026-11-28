"""Complete-sentence marginal scoring, streaming root EM, and provenance."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from hclt import HCLTGroup
from data import implementation_id


def digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_model(path, cfg, device="cuda", dtype=None):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["config"] != cfg or state["implementation"] != implementation_id(Path(path).resolve().parents[3]):
        raise ValueError(f"Configuration mismatch: {path}")
    return HCLTGroup.from_state(state["model"], device=device, dtype=dtype)


def logsumexp(values):
    maximum = values.max(1)
    return maximum + np.log(np.exp(values - maximum[:, None]).sum(1))


def marginal(head_ll, weights):
    return logsumexp(head_ll + np.log(weights)[None])


def fit_weights(head_ll, iterations=20, chunk=65536):
    """Fit one flat root over ALL G/head components using training rows only."""
    weights = np.full(head_ll.shape[1], 1 / head_ll.shape[1], dtype=np.float64)
    for _ in range(iterations):
        counts = np.zeros_like(weights)
        for start in range(0, len(head_ll), chunk):
            joint = np.asarray(head_ll[start:start + chunk]) + np.log(weights)[None]
            counts += np.exp(joint - logsumexp(joint)[:, None]).sum(0)
        weights = (counts + 1e-8) / (counts.sum() + len(counts) * 1e-8)
    return weights


@torch.no_grad()
def score_heads(models, array, cfg, output, ids=None, identity=None):
    """Atomic progress markers make interrupted scoring safe to resume."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    n = len(array) if ids is None else len(ids)
    shape = (n, sum(len(model.heads) for model in models))
    marker = output.with_suffix(".progress.json")
    identity = {"input": identity, "config": cfg, "shape": list(shape)}
    offset = 0
    if marker.exists():
        state = json.loads(marker.read_text())
        if state["identity"] != identity:
            raise ValueError(f"Incompatible likelihood cache: {output}")
        offset = state["rows"]
        result = np.load(output, mmap_mode="r+")
    else:
        result = np.lib.format.open_memmap(output, mode="w+", dtype=np.float64, shape=shape)
        write_json(marker, {"identity": identity, "rows": 0})
    batch = cfg["score_batch"]
    device = models[0].phi.device
    for start in range(offset, n, batch):
        end = min(start + batch, n)
        rows = array[start:end] if ids is None else array[ids[start:end]]
        x = torch.as_tensor(np.array(rows, dtype=np.int64), device=device)
        valid = x != cfg["pad_id"]
        values = torch.cat([model.infer(x, valid)[1] for model in models], dim=1).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Nonfinite sentence likelihoods at row {start}")
        result[start:end] = values
        if (start // batch) % 200 == 0 or end == n:
            result.flush()
            write_json(marker, {"identity": identity, "rows": end})
            print(json.dumps({"stage": "score", "file": output.name, "rows": end, "total": n}), flush=True)
    return result


def token_counts(array, pad_id, ids=None):
    n = len(array) if ids is None else len(ids)
    result = np.empty(n, dtype=np.uint16)
    for start in range(0, n, 65536):
        end = min(n, start + 65536)
        rows = array[start:end] if ids is None else array[ids[start:end]]
        result[start:end] = (rows != pad_id).sum(1)
    return result


@torch.no_grad()
def numerical_check(models, checkpoint_paths, cfg, array, weights):
    """Independent float64 CPU replay plus all-missing normalization."""
    x_cpu = torch.tensor(np.array(array[:8], dtype=np.int64))
    valid_cpu = x_cpu != cfg["pad_id"]
    gpu = torch.cat([model.infer(x_cpu.to(model.phi.device), valid_cpu.to(model.phi.device))[1]
                     for model in models], 1).cpu().numpy()
    cpu_models = [load_model(path, cfg, device="cpu", dtype=torch.float64) for path in checkpoint_paths]
    cpu = torch.cat([model.infer(x_cpu, valid_cpu)[1] for model in cpu_models], 1).numpy()
    error = float(np.max(np.abs(cpu - gpu)))
    if error > 0.002:
        raise AssertionError(f"CPU float64 likelihood disagreement: {error}")
    missing = torch.zeros_like(valid_cpu)
    empty = torch.cat([model.infer(x_cpu, missing)[1] for model in cpu_models], 1).numpy()
    empty_ll = marginal(empty, weights)
    if np.max(np.abs(empty_ll)) > 1e-5:
        raise AssertionError("Missing-value marginal does not normalize to one")
    return {"rows": len(x_cpu), "max_abs_gpu_cpu64_sentence_ll": error,
            "max_abs_empty_sentence_ll": float(np.max(np.abs(empty_ll)))}
