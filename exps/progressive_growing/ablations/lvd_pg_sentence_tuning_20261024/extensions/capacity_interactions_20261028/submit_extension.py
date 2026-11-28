from pathlib import Path
import hashlib
import json
import os
import subprocess
import run

root = Path(os.environ['TUNE_ROOT'])
parent = root.parents[1]
expected = json.loads((root/'source_snapshot.json').read_text())
for name, digest in expected['files_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, name
assert run.digest(parent/'engine/pg.jl') == expected['parent_engine_smoke_sha256']
assert run.digest(parent/'evidence.jl') == run.digest(root/'evidence.jl')
assert run.digest(parent/'engine/src/kmeans.py') == run.digest(root/'engine/src/kmeans.py')
run.require_storage_headroom()
run.prepare()
parent_jobs = json.loads((parent/'jobs.json').read_text())
receipt = root/'jobs.json'
jobs = json.loads(receipt.read_text()) if receipt.exists() else {}

def submit(key, script, dependency, *extra):
    if key not in jobs:
        job = subprocess.check_output([
            'sbatch','--parsable','--export=NONE',
            '--job-name=lvd_tune_capacity_'+key,
            '--dependency=afterok:'+dependency, *extra, str(root/script)
        ], text=True).strip().split(';')[0]
        assert job.isdigit()
        jobs[key] = job
        run.atomic_json(receipt, jobs)
    return jobs[key]

predecessor = parent_jobs['extensions']['token_boundary_20261028']['screen']
smoke = submit('smoke','smoke.sh',predecessor)
trial = submit('screen','gpu.sh',smoke,'--array=0-1%2')
parent_jobs.setdefault('extensions',{})['capacity_interactions_20261028'] = {
    'root':str(root), 'smoke':smoke,'screen':trial,
    'depends_on_boundary_trial':predecessor,
    'trials':['hclt_latents_64','token1200_latents32'], 'note':'New namespace and real GPU smoke gate; parent model sources and active configurations unchanged.'
}
run.atomic_json(parent/'jobs.json',parent_jobs)
print(json.dumps(jobs,indent=2))
