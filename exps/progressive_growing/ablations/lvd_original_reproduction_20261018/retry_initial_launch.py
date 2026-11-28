"""One-time record repair for the independently verified failed shell launch."""
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent
record = root / "jobs.json"
rows = subprocess.check_output(["sacct", "-j", "47342200", "-X", "-n", "-P", "--format=JobID,State"], text=True)
states = [line.split("|")[1] for line in rows.splitlines() if line.strip()]
assert len(states) == 4 and all(s == "FAILED" for s in states), rows
jobs = json.loads(record.read_text())
for j in jobs:
    if j["job_id"] == "47342200":
        j["superseded"] = True
        j["failure"] = "Shell wrapper used Slurm spool dirname; failed before opening test_hmm.py. Fixed absolute experiment cwd."
record.write_text(json.dumps(jobs, indent=2) + "\n")
