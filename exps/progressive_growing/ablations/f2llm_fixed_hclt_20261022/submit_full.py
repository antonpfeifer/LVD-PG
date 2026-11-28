"""Submit once. A failed prerequisite blocks all dependent training/evaluation."""
import json
from pathlib import Path
import subprocess

exp = Path('/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_fixed_hclt_20261022')
path = exp / 'jobs.json'
jobs = json.loads(path.read_text())


def submit(key, script, *options):
    if key not in jobs:
        job = subprocess.check_output(['sbatch','--parsable','--export=NONE',*options,str(exp/script)], text=True).strip().split(';')[0]
        jobs[key] = job
        path.write_text(json.dumps(jobs, indent=2))
    return jobs[key]


# A CPU-only preparation learns topology from raw training tokens. Random
# restarts read the resulting frozen tree; no cache races or teacher inputs.
header = (exp / 'report.sh').read_text().split('python report.py')[0]
header = header.replace('#SBATCH --partition=gpuh200', '#SBATCH --partition=normal')
header = header.replace('#SBATCH --gres=gpu:1\n', '').replace('--mem=128G','--mem=32G').replace('--mem=16G','--mem=32G').replace('--time=2-00:00:00','--time=01:00:00')
(exp/'structure.sh').write_text(header + 'python -c "import data; data.raw_tree()"\n')
smoke = jobs['smoke']
state = subprocess.check_output(['sacct','-j',smoke,'-X','-n','-P','-o','State'], text=True).strip().splitlines()[0].split('|')[0]
if state == 'COMPLETED':
    smoke_dep = []  # Completed jobs may already be purged from the controller.
    jobs['smoke_verified_state'] = state
elif state in ('RUNNING','PENDING','CONFIGURING'):
    smoke_dep = [f'--dependency=afterok:{smoke}']
else:
    raise RuntimeError(f'Smoke job {smoke} has not passed: {state}')
structure = submit('raw_structure','structure.sh','--job-name=fixed_hclt_rawtree',*smoke_dep)
low = submit('lvd_low','lvd.sh','--job-name=f2llm_lvd_nopg','--array=0-19%2',*smoke_dep)
random = submit('random_restarts','random.sh','--job-name=f2llm_random_hclt','--array=0-2%2',f'--dependency=afterok:{structure}')
ev = submit('lvd_evidence','evidence.sh','--job-name=f2llm_lvd_global','--array=0-19%2',f'--dependency=afterok:{low}')
submit('report','report.sh','--job-name=fixed_hclt_report',f'--dependency=afterok:{ev}:{random}')
print(json.dumps(jobs, indent=2))
