"""Size-matched storage regression and saved-statistic verification; no model changes."""
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch

from common import code_id, digest, save, write_json


def same(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for left, right in zip(a, b):
            same(left, right)
    else:
        assert a == b


def main():
    root = Path(__file__).resolve().parent
    path = root / "outputs/full/combined/soft/resume.pt"
    prior = digest(path)
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["identity"]["code_id"] == code_id(root) == "e902df3e84a2efee7cbd9fcc189ed28626e77cd5fc1cb12239b0d0372f8d0db5"
    assert state["identity"]["parent_sha256"] == digest(root / "outputs/full/combined/hard.pt")
    assert state["next_epoch"] == 0 and state["counts"] is not None
    mass = sum(float(counts["weights"].sum()) for counts in state["counts"].values())
    assert abs(mass - state["rows"]) < 1e-6
    failed = path.with_suffix(".tmp.pt")
    evidence = path.parent / "failed-47466003-resume.tmp.pt"
    if failed.exists() and not evidence.exists():
        assert failed.stat().st_size == 64
        evidence.write_bytes(failed.read_bytes())
    probe = path.parent / "storage_replay.pt"
    try:
        save(probe, state)
        reloaded = torch.load(probe, map_location="cpu", weights_only=False)
        same(state, reloaded)
        assert digest(path) == prior
        result = {"verified_utc": datetime.now(timezone.utc).isoformat(),
                  "recovered_resume_sha256": prior, "next_epoch": state["next_epoch"],
                  "rows": state["rows"], "tokens": state["tokens"],
                  "joint_responsibility_mass": mass, "core_code_id": code_id(root),
                  "full_size_checkpoint_write_and_reload": "PASS", "original_resume_unchanged": True}
        write_json(root / "outputs/storage_recovery.json", result)
        print(json.dumps(result), flush=True)
    finally:
        for file in [probe, probe.with_suffix(".tmp.pt")]:
            if file.exists():
                file.unlink()


if __name__ == "__main__":
    main()
