"""Gate training on complete, in-range labels for every training window."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def validate():
    data = ROOT / "data"
    spec = json.loads((data / "manifest.json").read_text())
    n = spec["splits"]["train"]["windows"]
    states = [128, 256, 512, 750, 1024, 1250]
    for pos in range(32):
        marker = json.loads((data / f"position_{pos:02}_complete.json").read_text())
        assert marker["position"] == pos and set(states).issubset(marker["states"])
        for h in states:
            c = np.load(data / f"centers_h{h}_pos{pos:02}.npy", mmap_mode="r")
            assert c.shape == (h, 768) and np.isfinite(c).all()
    arrays = {}
    for h in states:
        path = data / f"labels_h{h}.npy"
        labels = np.load(path, mmap_mode="r")
        assert labels.shape == (n, 32) and labels.dtype == np.int16
        low, high = h, -1
        for start in range(0, n, 100000):
            part = labels[start:start + 100000]
            low, high = min(low, int(part.min())), max(high, int(part.max()))
        assert low >= 0 and high < h, (h, low, high)
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                digest.update(block)
        arrays[str(h)] = {"shape": list(labels.shape), "min": low, "max": high,
                          "sha256": digest.hexdigest()}
    report = {"status": "passed", "labels": arrays,
              "empty_suffix_events": [p.name for p in sorted(data.glob("empty_suffix_pos*.jsonl"))],
              "all_training_windows_labelled": True}
    (ROOT / "annotation_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    validate()
