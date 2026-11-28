"""Idempotent smoke-gated submission, preserving every successful submission ID."""
from pathlib import Path
from datetime import datetime, timezone
import json, os, subprocess
import control
from core import atomic_json, sha256

p = control.EXP
file = p / 'jobs.json'
receipt = json.loads(file.read_text()) if file.exists() else {
    'submitted_utc': datetime.now(timezone.utc).isoformat(), 'jobs': {},
    'source_sha256': {x.name: sha256(x) for x in sorted(p.iterdir()) if x.suffix in ['.py','.jl','.sh','.md']},
    'manifest_sha256': sha256(p/'PREPARED.json')}
assert receipt['manifest_sha256'] == sha256(p/'PREPARED.json')
(p/'logs').mkdir(exist_ok=True)

def submit(key, args, script):
    if key in receipt['jobs']:
        return receipt['jobs'][key]
    command = ['sbatch','--parsable','--export=NONE', '--nice=2000',
        '--output='+str(p/'logs/%x-%A_%a.log'), *args, str(p/script)]
    job = subprocess.check_output(command,text=True).strip().split(';')[0]
    receipt['jobs'][key] = job
    atomic_json(file,receipt)
    return job

smoke = submit('smoke',['--job-name=random_cluster_smoke'],'smoke.sh')
train = submit('train',['--job-name=random_cluster_control','--array=0-59%2','--requeue',
    '--dependency=afterok:'+smoke],'train.sh')
report = submit('report',['--job-name=random_cluster_report','--dependency=afterok:'+train],'report.sh')
print(json.dumps(receipt,indent=2))
