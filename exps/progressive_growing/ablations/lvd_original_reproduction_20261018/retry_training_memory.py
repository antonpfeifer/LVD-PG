"""Resume the verified host-memory failures with a larger batch allocation."""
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
        if j["job_id"] not in ("47344215", "47344216") or j.get("superseded"):
            continue
        state = subprocess.check_output(["sacct", "-j", j["job_id"], "-X", "-n", "-P",
                                         "--format=State,ExitCode"], text=True).strip()
        assert state == "OUT_OF_MEMORY|0:125", state
        run = root / "results" / f"{j['arm']}_h512_seed20261018"
        assert (run / "resume.pt").is_file()
        assert json.loads((run / "progress.jsonl").read_text().splitlines()[-1])["epoch"] == 21
        j["superseded"] = True
        j["failure"] = "32 GB host-memory limit reached during h512 after epoch21; request96GB, retain completed h128/h256 and resume h512 from saved checkpoint."
    record.write_text(json.dumps(jobs, indent=2) + "\n")
subprocess.run([sys.executable, str(root / "submit.py")], check=True)
