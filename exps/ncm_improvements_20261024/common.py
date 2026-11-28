"""Experiment identities, atomic checkpoints, and immutable source split."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def code_id(root):
    value = hashlib.sha256()
    for name in ["common.py", "circuit.py", "structure.py", "teacher.py", "features.py", "student.py", "driver.py"]:
        value.update(name.encode())
        value.update((Path(root) / name).read_bytes())
    return value.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.pt")
    torch.save(value, tmp)
    tmp.replace(path)


def emit(path, **row):
    text = json.dumps(row, allow_nan=False)
    with Path(path).open("a") as handle:
        handle.write(text + "\n")
    print(text, flush=True)


def prepare(root, cfg):
    out = root / "prepared"
    out.mkdir(exist_ok=True)
    if (out / "manifest.json").exists():
        manifest = json.loads((out / "manifest.json").read_text())
        if manifest["config"] != cfg:
            raise ValueError("Source split configuration changed")
        return manifest
    train = np.load(cfg["train_path"], mmap_mode="r")
    test = np.load(cfg["test_path"], mmap_mode="r")
    assert train.shape == (cfg["train_sentences"], cfg["positions"])
    assert test.shape == (cfg["test_sentences"], cfg["positions"])
    rng = np.random.default_rng(cfg["seed"])
    picked = rng.choice(len(train), cfg["development_rows"] + cfg["screen_rows"], replace=False)
    dev = np.sort(picked[:cfg["development_rows"]])
    fit = np.sort(picked[cfg["development_rows"]:])
    np.save(out / "development.npy", dev)
    np.save(out / "screen_fit.npy", fit)
    teacher_fit = np.setdiff1d(np.arange(len(train)), dev, assume_unique=True)
    np.save(out / "teacher_fit.npy", teacher_fit)
    manifest = {"config": cfg, "train_sha256": digest(cfg["train_path"]),
                "test_sha256": digest(cfg["test_path"]),
                "initial_teacher_sha256": digest(Path(cfg["teacher_root"]) / "runs/full/teacher.pt"),
                "development_sha256": digest(out / "development.npy"),
                "screen_fit_sha256": digest(out / "screen_fit.npy"),
                "teacher_fit_sha256": digest(out / "teacher_fit.npy"),
                "historical_teacher_exposure": "Frozen original teacher was fitted to all original 8M, including current internal development IDs."}
    write_json(out / "manifest.json", manifest)
    return manifest


class Source:
    def __init__(self, root, cfg, teacher, mode="screen"):
        self.root, self.cfg, self.teacher = root, cfg, teacher
        split = json.loads((root / "prepared/manifest.json").read_text())
        if split["config"] != cfg:
            raise ValueError("Source split configuration differs")
        for name, key in [("development.npy", "development_sha256"), ("screen_fit.npy", "screen_fit_sha256")]:
            if digest(root / "prepared" / name) != split[key]:
                raise ValueError("Source split IDs changed")
        if digest(cfg["train_path"]) != split["train_sha256"]:
            raise ValueError("Source training array changed")
        self.train = np.load(cfg["train_path"], mmap_mode="r")
        self.dev = np.load(root / "prepared/development.npy")
        self.fit = np.load(root / "prepared/screen_fit.npy") if mode == "screen" else np.arange(len(self.train))
        folder = root / "teachers" / ("screen" if teacher == "original" else mode) / teacher / "features"
        self.manifest = json.loads((folder / "manifest.json").read_text())
        if (self.manifest["identity"]["config"] != cfg
                or self.manifest["identity"]["code_id"] != code_id(root)):
            raise ValueError("Teacher feature implementation differs")
        for name, expected in self.manifest["sha256"].items():
            if digest(folder / name) != expected:
                raise ValueError("Teacher code/features changed")
        self.codes = np.load(folder / "codes.npy", mmap_mode="r")
        self.groups = np.asarray(self.codes[:, 0])
        self.reconstructed = np.load(folder / "reconstructed.npy", mmap_mode="r")
        self.prequant = np.load(folder / "prequant.npy", mmap_mode="r")
        self.folder = folder
        self.states = self.manifest["local_codes"]
        self.active = np.unique(self.groups[self.fit]).tolist()
        counts = np.zeros(cfg["vocab_size"], dtype=np.float64)
        for start in range(0, len(self.fit), 65536):
            raw = np.array(self.train[self.fit[start:start + 65536]])
            counts += np.bincount(raw[raw != cfg["pad_id"]], minlength=len(counts))
        self.backoff = (counts + 1e-6) / (counts.sum() + len(counts) * 1e-6)

    def batch(self, ids, device):
        x = torch.as_tensor(np.array(self.train[ids], dtype=np.int64), device=device)
        return x, x != self.cfg["pad_id"]

    def phi(self, group, device):
        return torch.tensor(np.load(self.folder / f"phi_{group}.npy"), dtype=torch.float64, device=device)
