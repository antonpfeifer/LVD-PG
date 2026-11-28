"""One-shot PALMA transition, scoped strictly to pending isolated search jobs."""
from pathlib import Path
from decimal import Decimal, localcontext
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time

P = Path(__file__).resolve().parent
PROBE = P / 'audits/cache_first_v2_20261029'
ENGINE = '6d5412a1d630903868af47de124c806e59fc27d06eacebc3884dc6a648d4d920'
OLD_ENGINE = 'cf7b74e62346881b020b879c9254e6468207bc55339e836682d1f65b1e1a8875'

def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def command(*args):
    return subprocess.run(args, text=True, capture_output=True, check=True).stdout
def write(p, x):
    with tempfile.NamedTemporaryFile(mode='w', dir=p.parent, delete=False) as f:
        json.dump(x, f, indent=2, allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(f.name, p)
def pending(job):
    rows = command('squeue', '-h', '-r', '-j', job, '-o', '%i|%T').splitlines()
    assert rows and all(s.split('|')[1] == 'PENDING' for s in rows), (job, rows)
    return rows
def quota():
    raw = command('/usr/lpp/mmfs/bin/mmlsquota', '-u', 'mpfeife3', 'scratch')
    row = next(x.split() for x in raw.splitlines() if x.split()[:2] == ['scratch', 'USR'])
    used, soft, hard, doubt = map(int, row[2:6])
    available = hard - used - doubt
    assert available >= 32 * 1024**2 and row[6].lower() not in {'expired', 'none*'}, raw
    with localcontext() as ctx:
        ctx.prec = 60
        exact = Decimal(hard) - Decimal(used) - Decimal(doubt)
        assert exact == available
        return {'raw': raw, 'available_KiB': available, 'available_GiB_decimal': str(exact / Decimal(1024)**2),
                'formula': '(hard-used-in_doubt)/1024^2 GiB; 32 GiB operational reserve, not a size bound',
                'rounding': 'None; exact integers independently checked with Decimal60', 'checked_unix': time.time()}

jobs = read(P / 'jobs.json')
old_screen = jobs['repairs']['atomic_status_v2_20261029']
old_capacity = jobs['extensions']['capacity_interactions_20261028']
assert old_screen['screen'] == '47572332' and old_capacity['screen'] == '47572334'
old_jobs = [old_screen['screen'], old_capacity['smoke'], old_capacity['screen']]
transition_dir = P / 'supersessions/cache_stages_v1_20261029'
transition_dir.mkdir(exist_ok=False)
write(transition_dir / 'jobs.before.json', jobs)
receipt = {'created_unix': time.time(), 'quota_before': quota(), 'old_pending': {}, 'new_jobs': {}}
for job in old_jobs:
    receipt['old_pending'][job] = pending(job)

# Validate both numerical hit-path and ordinary fallback receipts; inspect no
# development or confirmation likelihood scores here.
probe_manifest = read(PROBE / 'runs/smoke_6d5412a1/manifest.json')
probe_done = read(PROBE / 'runs/smoke_6d5412a1/DONE.json')
assert {k:v for k,v in probe_done.items() if k != 'completed_unix'} == probe_manifest
assert probe_manifest['source_sha256'] == sha(PROBE / 'engine/pg.jl') == ENGINE
probe_pass = read(PROBE / 'SMOKE_PASS.json')
assert 0 <= probe_pass['cpu_max_error'] < 0.005
assert read(PROBE / 'CPU_CACHE_PASS.json')['exact_label_arrays_match']
assert read(PROBE / 'source_snapshot.json')['exact_source_reversal_to_parent']
log = (PROBE / 'logs/smoke-47590770.log').read_text()
assert log.count('Token cache hit before feature access: cid 57, position ') == 50
assert '> Growing the multi-head PC...done' in log
accounting = command('sacct', '-j', '47590770,47572331', '-X', '-n', '-P', '--format=JobID,State,ExitCode')
assert '47590770|COMPLETED|0:0' in accounting and '47572331|COMPLETED|0:0' in accounting
receipt['validation_accounting'] = accounting
proof_files = ['SMOKE_PASS.json', 'CPU_CACHE_PASS.json', 'source_snapshot.json',
               'runs/smoke_6d5412a1/manifest.json', 'runs/smoke_6d5412a1/DONE.json', 'logs/smoke-47590770.log']
proof = {'source_sha256': ENGINE, 'old_engine_sha256': OLD_ENGINE,
         'hit_path_real_gpu_passed': True, 'all_missing_normalization_asserted_by_evidence_source': True,
         'receipts': [{'path': str(PROBE / f), 'sha256': sha(PROBE / f)} for f in proof_files],
         'scope': 'I/O-only source change, exact source reversal, 200 exact cached label checks and 8 edge fixtures; real full-group EM/growth/atomic checkpoints/CPU-GPU native token likelihood. No parameter ranking or confirmation.'}

stages = [(Path(old_screen['root']), P/'repairs/cache_screen_v1_20261029'),
          (Path(old_capacity['root']), P/'repairs/cache_capacity_v1_20261029')]
for old, new in stages:
    snap = read(new / 'source_snapshot.json')
    assert snap['parent_engine_sha256'] == sha(old/'engine/pg.jl') == OLD_ENGINE
    assert read(old/'trials.json') == read(new/'trials.json')
    assert sha(new/'engine/pg.jl') == ENGINE
    for f, h in snap['files_sha256'].items(): assert sha(new/f) == h, str(new/f)
    assert not (new/'runs').exists()
    # Only smoke was started in old roots. Preserve it, migrate no checkpoints.
    assert all(not (old/'runs'/t['name']/'manifest.json').exists() for t in read(old/'trials.json'))
    (new/'logs').mkdir(exist_ok=False)
    write(new/'cache_validation.json', proof)
    cache = new/'caches/25_1_1234'; cache.mkdir(parents=True)
    source = P/'caches/25_1_1234'
    names = ['clusters_200_sentence.npz']
    ks = {t['env']['PG_TOKEN_CLUSTERS'] for t in read(new/'trials.json') if t['env']['PG_ADAPTIVE_K']=='0' and t['env']['PG_KM_ITER']=='25' and t['env']['PG_KM_RESTARTS']=='1'}
    for k in sorted(ks):
        for cid in read(new/'data_inventory.json')['screen_cids']:
            names += [f'clusters_{k}_token_pos{pos}_cid{cid}_s200.npz' for pos in range(1,51)]
    copied = []
    for name in names:
        src=source/name
        if not src.exists(): continue  # New optimizer/adaptive arms retain legacy miss path.
        dst=cache/name; shutil.copy2(src,dst)
        h=sha(src); assert sha(dst)==h
        copied.append({'source':str(src),'destination':str(dst),'sha256':h})
    write(new/'cache_provenance.json', {'files':copied,'source':'Own experiment caches only; byte equality checked, no checkpoint copied.'})
    command('/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python','-m','py_compile',str(new/'run.py'))
    write(new/'storage_submission.json',quota())

# Holds close the scheduling race; after a hold only pending jobs are cancelled.
for job in old_jobs:
    command('scontrol', 'hold', job)
    pending(job)
receipt['held_pending'] = {job: pending(job) for job in old_jobs}
write(transition_dir/'transition.in_progress.json',receipt)

def submit(root, kind, dependency=None, array=None):
    quota()
    args=['sbatch','--parsable','--hold','--export=NONE','--job-name=lvd_tune_cache_'+kind]
    if dependency: args += ['--dependency=afterok:'+dependency]
    if array: args += ['--array='+array,'--partition=gpuh200mini,gpuh200','--nice=1000']
    return command(*args,str(root/('smoke.sh' if kind=='smoke' else 'gpu.sh'))).strip().split(';')[0]

screenroot, caproot = stages[0][1], stages[1][1]
smoke=submit(screenroot,'smoke')
screen=submit(screenroot,'screen',smoke,'0-14%2')
capsmoke=submit(caproot,'smoke',jobs['extensions']['token_boundary_20261028']['screen'])
capscreen=submit(caproot,'screen',capsmoke,'0-1%2')
receipt['new_jobs']={'screen_smoke':smoke,'screen':screen,'capacity_smoke':capsmoke,'capacity_screen':capscreen}
write(transition_dir/'transition.in_progress.json',receipt)
command('scontrol','update','JobId='+jobs['extensions']['token_boundary_20261028']['smoke'],'Dependency=afterok:'+screen)
current_screen=dict(old_screen,root=str(screenroot),smoke=smoke,screen=screen,superseded=[old_screen],transition_receipt=str(transition_dir/'transition.json'))
jobs['repairs']['cache_screen_v1_20261029']=current_screen
jobs['screen']=screen
jobs['extensions']['token_boundary_20261028']['superseded_dependencies'].append(old_screen['screen'])
jobs['extensions']['token_boundary_20261028']['depends_on_repaired_screen']=screen
current_cap=dict(old_capacity,root=str(caproot),smoke=capsmoke,screen=capscreen,superseded=[old_capacity],note='Fresh cache-first engine namespace, GPU hit-path validated; own capped fallback smoke gates fitting.')
jobs['extensions']['capacity_interactions_20261028']=current_cap
jobs['audits']['cache_first_20261029']['note']='COMPLETED real GPU cache-hit probe; verified exact source reversal and cached IDs; unfinished trials migrated with their own fallback smoke gate.'
write(screenroot/'jobs.json',current_screen)
write(caproot/'jobs.json',current_cap)
write(P/'jobs.json',jobs)
for job in old_jobs:
    pending(job)
    command('scancel',job)
receipt['scheduler_verified_before_release']={job:command('scontrol','show','job',job,'-o') for job in [smoke,screen,capsmoke,capscreen,jobs['extensions']['token_boundary_20261028']['smoke']]}
receipt['scope']='All 15 prior repaired first-wave tasks and 2 capacity tasks were pending without manifests; all completed/active original work preserved. Concurrency two; numerical settings, data, scoring and seed unchanged.'
receipt['quota_after']=quota()
write(transition_dir/'transition.json',receipt)
for job in [smoke,screen,capsmoke,capscreen]:command('scontrol','release',job)
print(json.dumps(receipt['new_jobs']))
