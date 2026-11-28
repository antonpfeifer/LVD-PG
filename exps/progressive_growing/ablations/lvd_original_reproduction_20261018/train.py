import argparse
import gc
from decimal import Decimal, localcontext
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from hmm import HMM

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def log(path, value):
    with path.open("a") as f:
        f.write(json.dumps(value) + "\n")
    print(json.dumps(value), flush=True)


def batch(stream, starts, device):
    indices = starts[:, None] + np.arange(32)[None, :]
    return torch.as_tensor(np.asarray(stream[indices], dtype=np.int64), device=device)


def metrics(sum_conditional, sum_joint, windows):
    # Decimal independently checks the final Float64 aggregation and exponential.
    with localcontext() as ctx:
        ctx.prec = 50
        loss = -Decimal(str(sum_conditional)) / Decimal(windows)
        ppl = loss.exp()
        bpt = loss / Decimal(2).ln()
    out = {"windows": windows, "sum_conditional_loglikelihood": sum_conditional,
           "conditional_bpt": -sum_conditional / (windows * math.log(2)),
           "conditional_ppl": math.exp(-sum_conditional / windows),
           "joint_bpt": -sum_joint / (windows * 32 * math.log(2)),
           "sum_joint_loglikelihood": sum_joint,
           "decimal_conditional_ppl": str(ppl), "decimal_conditional_bpt": str(bpt)}
    assert math.isclose(float(ppl), out["conditional_ppl"], rel_tol=1e-12)
    return out


@torch.no_grad()
def evaluate(model, stream, batch_size):
    n = len(stream) - 31
    cond, joint = [], []
    for start in range(0, n, batch_size):
        x = batch(stream, np.arange(start, min(start + batch_size, n)), model.initial.device)
        values = model.forward(x).double()
        cond.append(values[:, -1].sum().item())
        joint.append(values.sum().item())
    return metrics(math.fsum(cond), math.fsum(joint), n)


def atomic_save(payload, target):
    tmp = target.with_suffix(".tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(target)
    finally:
        # torch.save's pickler can retain CPU storage through reference cycles.
        # GC counts Python objects, not the multi-GB buffers held by a cycle.
        # Reclaim those cycles after each save, before the next CPU snapshot.
        gc.collect()


def main(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    assert torch.cuda.is_available(), "Training requires a GPU"
    run = ROOT / "results" / f"{args.arm}_h{args.states}_seed{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    if (run / "final.json").exists():
        print("Final results exist; refusing duplicate training", flush=True)
        return
    train, valid = [np.load(DATA / f"{s}.npy", mmap_mode="r") for s in ("train", "valid")]
    spec = json.loads((DATA / "manifest.json").read_text())
    n = len(train) - 31
    rng = np.random.default_rng(args.seed)
    m = HMM(32, args.states, spec["vocab"], "cuda", args.smoothing)
    epochs = (20 if args.states < 750 else 30) + 5
    progress = run / "progress.jsonl"
    best, begin = float("inf"), 0
    if (run / "resume.pt").exists():
        ckpt = torch.load(run / "resume.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(ckpt["model"])
        begin, best = ckpt["epoch"], ckpt["best"]
        rng.bit_generator.state = ckpt["rng"]
        del ckpt
        gc.collect()
    else:
        labels = None
        if args.arm == "lvd":
            for pos in range(32):
                done = json.loads((DATA / f"position_{pos:02}_complete.json").read_text())
                assert args.states in done["states"]
            labels = np.load(DATA / f"labels_h{args.states}.npy", mmap_mode="r")
            assert labels.shape == (n, 32)
            assert labels.min() >= 0 and labels.max() < args.states
        if labels is not None:
            for start in range(0, n, args.batch_size):
                ids = np.arange(start, min(start + args.batch_size, n))
                x = batch(train, ids, "cuda")
                z = torch.as_tensor(np.array(labels[ids], dtype=np.int64), device="cuda")
                m.initialize_batch(x, z)
            m.normalize()
        else:
            m.random_initialize()
        m.check()
        validation = evaluate(m, valid, args.eval_batch_size)
        best = validation["conditional_ppl"]
        log(progress, {"epoch": 0, "validation": validation, "arm": args.arm,
                       "states": args.states, "seed": args.seed})
        atomic_save({"model": m.state_dict(), "epoch": 0}, run / "best.pt")
        atomic_save({"model": m.state_dict(), "epoch": 0, "best": best,
                     "rng": rng.bit_generator.state}, run / "resume.pt")
    for epoch in range(begin + 1, epochs + 1):
        started = time.time()
        rate = .1 if epoch <= epochs - 5 else .01
        order = rng.permutation(n)
        values = []
        for offset in range(0, n, args.batch_size):
            ids = order[offset:offset + args.batch_size]
            values.append(m.em_batch(batch(train, ids, "cuda"), rate, n))
            if offset % (args.batch_size * 200) == 0:
                print(json.dumps({"epoch": epoch, "through": offset + len(ids), "total": n,
                                  "seconds": time.time() - started}), flush=True)
        m.check()
        validation = evaluate(m, valid, args.eval_batch_size)
        log(progress, {"epoch": epoch, "rate": rate, "seconds": time.time() - started,
                       "training_joint_ll_during_updates": math.fsum(values), "validation": validation})
        if validation["conditional_ppl"] < best:
            best = validation["conditional_ppl"]
            atomic_save({"model": m.state_dict(), "epoch": epoch}, run / "best.pt")
        atomic_save({"model": m.state_dict(), "epoch": epoch, "best": best,
                     "rng": rng.bit_generator.state}, run / "resume.pt")
    # Test is first read only after all training and validation selection finish.
    test = np.load(DATA / "test.npy", mmap_mode="r")
    final = {"arm": args.arm, "states": args.states, "seed": args.seed,
             "configuration": vars(args), "epochs": epochs, "data": spec,
             "primary_final_schedule": {"validation": evaluate(m, valid, args.eval_batch_size),
                                         "test": evaluate(m, test, args.eval_batch_size)}}
    chosen = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    m.load_state_dict(chosen["model"])
    final["secondary_validation_selected"] = {"epoch": chosen["epoch"],
        "validation": evaluate(m, valid, args.eval_batch_size),
        "test": evaluate(m, test, args.eval_batch_size)}
    final["sources_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in ROOT.glob("*.py")}
    (run / "final.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["lvd", "random"], required=True)
    p.add_argument("--states", type=int, required=True)
    p.add_argument("--seed", type=int, default=20261018)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--eval-batch-size", type=int, default=1024)
    p.add_argument("--smoothing", type=float, default=.001)
    main(p.parse_args())
