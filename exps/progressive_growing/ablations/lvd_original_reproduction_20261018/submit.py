"""Submit once on Palma. No modification of existing jobs or models."""
import json
import fcntl
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
record = root / "jobs.json"
lock = (root / "submission.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX)
jobs = json.loads(record.read_text()) if record.exists() else []


def submit(stage, arm=None, dependency=None):
    prior = [j for j in jobs if j["stage"] == stage and j["arm"] == arm and not j.get("superseded")]
    if prior:
        return prior[-1]["job_id"]
    # Use several suitable partitions; a job runs on a single allocated GPU.
    # Annotation and training each use a capped array, limiting concurrency.
    cmd = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1", "--cpus-per-task=8",
           "--mem=96G", "--partition=gpuh200mini,gpua100,gpuh200,gpu4090", "--gres=gpu:1",
           "--time=12:00:00",
           f"--job-name=lvdwt2_{stage}_{arm or 'bert'}", f"--chdir={root}",
           f"--output={root}/logs/{stage}_{arm or 'bert'}_%A_%a.log"]
    if stage == "annotate":
        cmd.append("--array=0-3%2")
    if dependency:
        cmd.append(f"--dependency=afterok:{dependency}")
    cmd.extend([str(root / "run.sh"), stage])
    if arm:
        cmd.append(arm)
    job = subprocess.check_output(cmd, text=True).strip().split(";")[0]
    assert job.isdigit(), job
    item = {"job_id": job, "stage": stage, "arm": arm, "afterok": dependency, "command": cmd}
    jobs.append(item)
    record.write_text(json.dumps(jobs, indent=2) + "\n")
    print(json.dumps(item), flush=True)
    return job


(root / "logs").mkdir(exist_ok=True)
annotation = submit("annotate")
# Palma's per-user submission limit can be filled by existing user work plus
# the annotation array. Defer both model jobs until the annotation frees slots.
# Every annotation worker calls this idempotent submitter on completion.
complete = all((root / "data" / f"position_{pos:02}_complete.json").exists() for pos in range(32))
if complete:
    from validate_annotations import validate
    validate()
    for arm in ("random", "lvd"):
        try:
            submit("train", arm)
        except subprocess.CalledProcessError as e:
            print(f"Training submission deferred by scheduler: {e}", flush=True)
else:
    print("Training jobs deferred until all 32 annotations complete and submission slots free", flush=True)
