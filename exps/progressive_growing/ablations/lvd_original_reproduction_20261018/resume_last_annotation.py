"""Submit only the failed final suffix after reproducing and repairing it."""
import fcntl
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent
with (root / "submission.lock").open("w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    jobs = json.loads((root / "jobs.json").read_text())
    assert json.loads((root / "precision_probe.json").read_text())["status"] == "failure_reproduced_and_empty_token_repair_passed"
    assert not (root / "data" / "position_31_complete.json").exists()
    assert not any(j["stage"] == "annotate_repair" and not j.get("superseded") for j in jobs)
    states = subprocess.check_output(["sacct", "-j", "47342260_3", "-X", "-n", "-P", "--format=State"], text=True)
    assert "FAILED" in states and "RUNNING" not in states, states
    cmd = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1", "--cpus-per-task=8",
           "--mem=32G", "--partition=gpuexpress-zen4,gpuh200mini,gpua100,gpuh200,gpu4090",
           "--gres=gpu:1", "--time=02:00:00", "--job-name=lvdwt2_suffix31_repair",
           f"--chdir={root}", f"--output={root}/logs/suffix31_repair_%j.log",
           str(root / "run.sh"), "annotate_range", "31", "32"]
    job = subprocess.check_output(cmd, text=True).strip().split(";")[0]
    assert job.isdigit()
    jobs.append({"job_id": job, "stage": "annotate_repair", "arm": None, "positions": [31],
                 "repairs": "47342260_3", "reason": "BERT normalizes Unicode-only suffix to empty; use explicit teacher UNK, retaining original HMM word", "command": cmd})
    (root / "jobs.json").write_text(json.dumps(jobs, indent=2) + "\n")
    print(json.dumps(jobs[-1]), flush=True)
