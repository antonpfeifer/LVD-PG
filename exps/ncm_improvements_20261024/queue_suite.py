"""Submit this isolated, bounded Slurm DAG, recording every accepted job ID."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent
CORE = ["common.py", "circuit.py", "structure.py", "teacher.py", "features.py", "student.py", "driver.py"]
PLAN = [
    ("prepare", "prepare", [], ["--partition=express", "--gres=none", "--cpus-per-task=2", "--mem=8G", "--time=00:20:00"]),
    ("original_features", "original", ["prepare"], ["--partition=gpu4090"]),
    ("student_screens", "screens", ["original_features"], ["--partition=gpu4090", "--array=0,2-5%2"]),
    ("soft_screen", "soft", ["student_screens"], ["--partition=gpu4090"]),
    ("teacher_continuations", "teachers", ["soft_screen"], ["--partition=gpu4090", "--array=0-2%2"]),
    ("teacher_screens", "screens", ["teacher_continuations"], ["--partition=gpu4090", "--array=6-8%2"]),
    ("combination_screen", "combine", ["teacher_screens"], ["--partition=gpu4090"]),
    ("production", "production", ["combination_screen"], ["--partition=gpu4090", "--time=24:00:00", "--mem=64G"]),
]


def code_id():
    value = hashlib.sha256()
    for name in CORE:
        value.update(name.encode())
        value.update((ROOT / name).read_bytes())
    return value.hexdigest()


def persist(manifest):
    temporary = ROOT / "jobs.tmp.json"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(ROOT / "jobs.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(PLAN, indent=2))
        return
    smoke_path = ROOT / "outputs/smoke.json"
    smoke = json.loads(smoke_path.read_text())
    if {row["teacher"] for row in smoke["tests"]} != {"control", "padding", "larger", "padding_larger"}:
        raise ValueError("Missing required GPU smoke variants")
    smoke_job = "47465815"
    accounting = subprocess.check_output(
        ["sacct", "-j", smoke_job, "--format=JobID,State,ExitCode", "--parsable2", "--noheader"], text=True)
    records = [line.split("|")[:3] for line in accounting.splitlines() if line.strip()]
    if not any(row == [smoke_job, "COMPLETED", "0:0"] for row in records):
        raise ValueError("GPU smoke job has not completed successfully")
    if any(row[1:] != ["COMPLETED", "0:0"] for row in records):
        raise ValueError("GPU smoke accounting contains an unsuccessful step")
    manifest_path = ROOT / "jobs.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["code_id"] != code_id():
            raise ValueError("Refusing to resume a DAG with changed core implementation")
        if manifest.get("submission_pending"):
            raise ValueError("Interrupted submission: reconcile that named job in Slurm before retrying")
    else:
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "remote_root": str(ROOT), "code_id": code_id(),
            "reviewed_implementation_commit": "32f1d66",
            "policy": "Nine separate development trials plus one combination; phase arrays capped at two GPUs; only frozen winner receives full 8M/2M run.",
            "smoke": {"job_id": smoke_job, "state": "COMPLETED", "exit_code": "0:0", "log": "outputs/logs/smoke-47465815.log",
                      "sha256": hashlib.sha256(smoke_path.read_bytes()).hexdigest()},
            "jobs": {}, "replacements": [],
        }
        persist(manifest)
    (ROOT / "outputs/logs").mkdir(parents=True, exist_ok=True)
    for name, stage, dependencies, options in PLAN:
        if name in manifest["jobs"]:
            continue
        parents = [manifest["jobs"][key]["job_id"] for key in dependencies]
        job_name = "ncmimp_" + name
        command = ["sbatch", "--parsable", f"--job-name={job_name}",
                   f"--output=outputs/logs/{name}-%A_%a.log", *options]
        if parents:
            command.append("--dependency=afterok:" + ":".join(parents))
        command.extend(["submit.sh", stage])
        manifest["submission_pending"] = {"name": name, "command": command}
        persist(manifest)
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        if result.returncode:
            manifest.pop("submission_pending")
            persist(manifest)
            raise RuntimeError(result.stderr.strip())
        job_id = result.stdout.strip().split(";")[0]
        if not job_id.isdigit():
            raise ValueError("Reconcile unrecognized successful submission output: " + result.stdout)
        manifest["jobs"][name] = {"job_id": job_id, "stage": stage, "depends_on": dependencies,
                                   "dependency_job_ids": parents, "options": options, "command": command,
                                   "log": f"outputs/logs/{name}-{job_id}_*.log"}
        manifest.pop("submission_pending")
        persist(manifest)
        print(json.dumps({"submitted": name, "job_id": job_id, "afterok": parents}), flush=True)
    print(json.dumps({"queued": True, "jobs": {name: value["job_id"] for name, value in manifest["jobs"].items()}}))


if __name__ == "__main__":
    main()
