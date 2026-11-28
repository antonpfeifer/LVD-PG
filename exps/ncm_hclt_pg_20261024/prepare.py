"""Freeze teacher evidence and create a development set from training only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def digest(path):
    out = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            out.update(chunk)
    return out.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root
    cfg = json.loads((root / "config.json").read_text())
    out = root / "prepared"
    out.mkdir(exist_ok=True)
    if (out / "DONE").exists():
        return
    teacher_root = Path(cfg["teacher_root"])
    sys.path.insert(0, str(teacher_root))
    from model import build_teacher, decoder_table
    teacher_cfg = json.loads((teacher_root / "config.json").read_text())
    checkpoint = teacher_root / "runs/full/teacher.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["epoch"] == teacher_cfg["teacher_epochs"]
    teacher = build_teacher(teacher_cfg).cuda().eval()
    teacher.load_state_dict(state["model"])
    del state
    train = np.load(cfg["train_path"], mmap_mode="r")
    codes = np.load(cfg["codes_path"], mmap_mode="r")
    assert train.shape == (8000000, cfg["positions"])
    assert codes.shape == (len(train), cfg["positions"] + 1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        encoded = teacher.encode(torch.tensor(np.array(train[:16], dtype=np.int64), device="cuda"))
        assert np.array_equal(encoded.cpu().numpy(), codes[:16])
        phi = decoder_table(teacher)
    groups = np.asarray(codes[:, 0]).astype(np.int16)
    active = np.unique(groups)
    counts = np.bincount(groups, minlength=teacher_cfg["global_codes"])
    np.save(out / "groups.npy", groups)
    for group in active:
        np.save(out / f"teacher_phi_{group}.npy", phi[int(group)].cpu().numpy())
    del phi
    rng = np.random.default_rng(cfg["seed"])
    development = np.sort(rng.choice(len(train), cfg["development_rows"], replace=False))
    np.save(out / "development.npy", development)
    features = np.lib.format.open_memmap(out / "features.npy", mode="w+", dtype=np.float16,
                                        shape=(len(train), teacher_cfg["width"]))
    unigram = np.zeros(cfg["vocab_size"], dtype=np.int64)
    with torch.no_grad():
        for start in range(0, len(train), 4096):
            raw = np.array(train[start:start + 4096], dtype=np.int64)
            valid = torch.as_tensor(raw != cfg["pad_id"], device="cuda")
            row_codes = torch.tensor(np.array(codes[start:start + 4096], dtype=np.int64), device="cuda")
            local = teacher.vq.embeddings[1](row_codes[:, 1:])
            global_vector = teacher.vq.embeddings[0](row_codes[:, 0])
            reconstructed_mean = (local * valid[:, :, None]).sum(1) / valid.sum(1)[:, None]
            features[start:start + len(raw)] = (reconstructed_mean + global_vector).cpu().half().numpy()
            unigram += np.bincount(raw[raw != cfg["pad_id"]], minlength=cfg["vocab_size"])
            if start % (4096 * 200) == 0:
                print(json.dumps({"stage": "prepare", "rows": start}), flush=True)
    features.flush()
    backoff = (unigram.astype(np.float64) + 1e-6) / (unigram.sum() + 1e-6 * len(unigram))
    np.save(out / "backoff.npy", backoff)
    manifest = {"config": cfg, "active_groups": active.tolist(), "global_counts": counts.tolist(),
                "teacher_sha256": digest(checkpoint), "codes_sha256": digest(cfg["codes_path"]),
                "train_sha256": digest(cfg["train_path"]), "test_sha256": digest(cfg["test_path"]),
                "training_tokens": int(unigram.sum()), "teacher_code_check": "first16rows exact match",
                "features": "mean reconstructed teacher code embeddings over nonpad tokens",
                "development": "100000 fixed training rows; no original test rows"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "DONE").write_text("complete\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
