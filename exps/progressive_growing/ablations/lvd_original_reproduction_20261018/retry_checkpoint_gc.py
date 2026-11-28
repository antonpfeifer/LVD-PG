"""Resume verified OOMs only after the checkpoint memory regression passes."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
proof = json.loads((root / "checkpoint_memory_probe.json").read_text())
assert all(row["live_storages"] == 0 for row in proof["trace_without_automatic_gc"])
before = json.loads((root / "checkpoint_memory_probe_before.json").read_text())
assert before["trace_without_automatic_gc"][-1]["live_storages"] == 40
with (root / "submission.lock").open("w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    record = root / "jobs.json"
    jobs = json.loads(record.read_text())
    for j in jobs:
        if j["job_id"] not in ("47344909", "47344910") or j.get("superseded"):
            continue
        state = subprocess.check_output(["sacct", "-j", j["job_id"], "-X", "-n", "-P",
                                         "--format=State,ExitCode"], text=True).strip()
        assert state == "OUT_OF_MEMORY|0:125", state
        run = root / "results" / f"{j['arm']}_h750_seed20261018"
        assert (run / "resume.pt").is_file()
        j["superseded"] = True
        j["failure"] = "Checkpoint torch.save pickler reference cycles retained old CPU storages until GC; independently reproduced and fixed by explicit collection after every atomic save. Resume h750; h128/h256/h512 already complete."
    record.write_text(json.dumps(jobs, indent=2) + "\n")
subprocess.run([sys.executable, str(root / "submit.py")], check=True)
