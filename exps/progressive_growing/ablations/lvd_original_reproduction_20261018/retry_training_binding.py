"""Retry the verified pre-training Slurm CPU-binding failures, once."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
with (root / "submission.lock").open("w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    record = root / "jobs.json"
    jobs = json.loads(record.read_text())
    for j in jobs:
        if j["job_id"] not in ("47343887", "47343888") or j.get("superseded"):
            continue
        state = subprocess.check_output(["sacct", "-j", j["job_id"], "-X", "-n", "-P",
                                         "--format=State,ExitCode"], text=True).strip()
        assert state == "FAILED|192:0", state
        logs = list((root / "logs").glob(f"train_{j['arm']}_{j['job_id']}_*.log"))
        assert len(logs) == 1 and "Unable to satisfy cpu bind request" in logs[0].read_text()
        j["superseded"] = True
        j["failure"] = "Nested srun failed before train.py with CPU binding outside job step allocation; run single Python process directly inside batch allocation."
    record.write_text(json.dumps(jobs, indent=2) + "\n")
subprocess.run([sys.executable, str(root / "submit.py")], check=True)
