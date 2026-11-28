"""Detect tensor/storage retention by the real checkpoint writer without huge IO."""
import gc
import argparse
import json
from pathlib import Path
import tempfile
import weakref
import torch
from train import atomic_save

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--expect-release", action="store_true")
args = parser.parse_args()
refs, storages, trace = [], [], []
gc.disable()
with tempfile.TemporaryDirectory(dir=root) as tmp:
    for i in range(40):
        tensor = torch.ones(1024, 1024)
        refs.append(weakref.ref(tensor))
        storage = tensor.untyped_storage()
        storages.append(weakref.ref(storage))
        atomic_save({"model": {"emission": tensor}, "epoch": i}, Path(tmp) / "probe.pt")
        del tensor, storage
        if i in [0, 9, 19, 39]:
            trace.append({"saves": i + 1, "live_tensors": sum(r() is not None for r in refs),
                          "live_storages": sum(r() is not None for r in storages)})
    collected = gc.collect()
    after = {"live_tensors": sum(r() is not None for r in refs),
             "live_storages": sum(r() is not None for r in storages)}
    saved = torch.load(Path(tmp) / "probe.pt", weights_only=False)
    assert saved["epoch"] == 39
    torch.testing.assert_close(saved["model"]["emission"], torch.ones(1024, 1024))
gc.enable()
result = {"trace_without_automatic_gc": trace, "after_explicit_gc": after,
          "gc_objects_collected": collected}
(root / "checkpoint_memory_probe.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2), flush=True)
if args.expect_release:
    assert all(t["live_storages"] == 0 and t["live_tensors"] == 0 for t in trace), trace
    assert after["live_storages"] == 0
