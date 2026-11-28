"""Migrate only this experiment's unstarted jobs to immutable repaired roots."""
from pathlib import Path
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess

P = Path(__file__).resolve().parent
FIRST = P/'repairs/atomic_status_v2_20261029'
CAP = P/'repairs/capacity_atomic_v2_20261029'
protected = {'47460093','47427879'}
assert P.name == 'lvd_pg_sentence_tuning_20261024'
os.environ['TUNE_ROOT'] = str(FIRST)
os.environ.setdefault('BASE_PATH','/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg')
spec = importlib.util.spec_from_file_location('repaired_runtime', FIRST/'run.py')
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)
atomic = runtime.atomic_json

def call(*args):
    return subprocess.check_output(list(args),text=True).strip()

def queue(job):
    text = call('squeue','-r','-h','-j',job,'-o','%i|%T')
    return dict(line.split('|',1) for line in text.splitlines() if line.strip())

jobs = json.loads((P/'jobs.json').read_text())
original = jobs.get('initial_screen',jobs['screen'])
assert original == '47465173' and original not in protected
baseline_engine = json.loads((P/'SMOKE_PASS.json').read_text())['source_sha256']
for root in [FIRST,CAP]:
    snapshot = json.loads((root/'source_snapshot.json').read_text())
    for name,digest in snapshot['files_sha256'].items():
        assert runtime.digest(root/name) == digest, str(root/name)
    assert runtime.digest(root/'engine/pg.jl') == baseline_engine
    runtime.P = root
    runtime.require_storage_headroom()
    runtime.prepare()
runtime.P = FIRST
assert runtime.digest(FIRST/'run.py') == runtime.digest(CAP/'run.py')
check = json.loads((P/'atomic_status_concurrency_palma_20261029.json').read_text())
assert check['repair_verified'] and check['new']['writer_errors']==check['new']['reader_errors']==0
assert not (P/'runs/init_clusters_1/manifest.json').exists(), 'Do not overwrite any model manifest'
# Preserve the original control's experiment-owned annotation snapshots instead
# of recopying potentially changed caches from the unrelated shared run.
source_cache=P/'caches/25_1_1234'
for root,ks in [(FIRST,[800]),(CAP,[800,1200])]:
    destination=root/'caches/25_1_1234'
    destination.mkdir(parents=True,exist_ok=True)
    names=['clusters_200_sentence.npz']
    names += [f'clusters_{k}_token_pos{pos}_cid{cid}_s200.npz'
              for k in ks for cid in [57,18,130,4] for pos in range(1,51)]
    provenance={}
    with (source_cache/'COPY_LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH)
        for name in names:
            src=source_cache/name;dst=destination/name
            assert src.exists(),str(src)
            digest=runtime.digest(src)
            if dst.exists():assert runtime.digest(dst)==digest,str(dst)
            else:shutil.copy2(src,dst)
            assert runtime.digest(dst)==digest==runtime.digest(src)
            provenance[name]={'source':str(src),'sha256':digest,'bytes':src.stat().st_size}
    assert provenance['clusters_200_sentence.npz']['sha256']==json.loads((root/'data_inventory.json').read_text())['sentence_assignment_sha256']
    atomic(root/'cache_provenance.json',{'source_root':str(source_cache),'files':provenance})

record_dir=P/'supersessions/atomic_status_v2_20261029'
record_dir.mkdir(parents=True,exist_ok=True)
receipt=record_dir/'transition.json'
transition=json.loads(receipt.read_text()) if receipt.exists() else {}

if not transition.get('pending_migration_done'):
    before = queue(original)
    details = call('scontrol','show','job',original,'-o')
    assert 'UserId=mpfeife3(' in details and 'JobName=lvd_tune_screen ' in details
    assert 'Command='+str(P/'gpu.sh') in details
    pending = sorted(job for job,state in before.items() if state=='PENDING' and int(job.split('_')[-1])>=8)
    assert all(job.startswith(original+'_') for job in pending)
    transition.update(reason='Shared temporary JSON filename race before training. Unique temporary files in fresh namespaces; engine/config/scoring unchanged.',
        original_screen=original, failed_task=original+'_5', queue_before=before,
        pending_cancel_requested=pending, original_scheduler_details=details,
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    atomic(receipt,transition)
    shutil.copy2(P/'logs/screen-47465173_5.log',record_dir/'screen-47465173_5.log')
    if pending:
        subprocess.run(['scancel','--state=PENDING',*pending],check=True)
    after = queue(original)
    assert not any(after.get(job)=='PENDING' for job in pending)
    preserved = sorted(job for job,state in after.items() if state in {'RUNNING','COMPLETING','CONFIGURING'})
    migrated = [int(job.split('_')[-1]) for job in pending if job not in after]
    selected = [5]+sorted(migrated)
    assert selected and len(selected)==len(set(selected))
    all_trials=json.loads((P/'trials.json').read_text())
    shutil.copy2(FIRST/'trials.json',FIRST/'trials.staged_before_queue_selection.json')
    atomic(FIRST/'trials.json',[all_trials[i] for i in selected])
    plan=json.loads((FIRST/'plan.json').read_text())
    plan.update(original_trial_indices=selected,selected_trials=[all_trials[i]['name'] for i in selected],preserved_original_jobs=preserved)
    atomic(FIRST/'plan.json',plan)
    snap=json.loads((FIRST/'source_snapshot.json').read_text())
    shutil.copy2(FIRST/'source_snapshot.json',FIRST/'source_snapshot.before_queue_selection.json')
    snap['files_sha256']['trials.json']=runtime.digest(FIRST/'trials.json')
    atomic(FIRST/'source_snapshot.json',snap)
    transition.update(queue_after=after,preserved_original_jobs=preserved,migrated_original_indices=selected,pending_migration_done=True)
    atomic(receipt,transition)


def submit(root,key,script,dependency=None,*extra):
    path=root/'jobs.json'
    data=json.loads(path.read_text()) if path.exists() else {}
    if key not in data:
        args=['sbatch','--parsable','--export=NONE','--job-name=lvd_tune_atomic_v2_'+key]
        if dependency: args+=['--dependency=afterok:'+dependency]
        args+=list(extra)+[str(root/script)]
        result=call(*args).split(';')[0]
        assert result.isdigit() and result not in protected
        data[key]=result;atomic(path,data)
    return data[key]

preserved=transition['preserved_original_jobs']
smoke=submit(FIRST,'smoke','smoke.sh',':'.join(preserved) or None)
count=len(json.loads((FIRST/'trials.json').read_text()))
profile=transition['original_scheduler_details']
partition=re.search(r'(?:^| )Partition=(\S+)',profile).group(1)
nice=re.search(r'(?:^| )Nice=(\S+)',profile).group(1)
new_screen=submit(FIRST,'screen','gpu.sh',smoke,'--array=0-'+str(count-1)+'%2','--partition='+partition,'--nice='+nice)
boundary=jobs['extensions']['token_boundary_20261028']
subprocess.run(['scontrol','update','JobId='+boundary['smoke'],'Dependency=afterok:'+new_screen],check=True)

# The other queued two-worker extension contains the same old writer. Migrate
# it before any model manifest exists; preserve its cancelled receipts.
old_cap=jobs['extensions']['capacity_interactions_20261028']
if not transition.get('capacity_migration_done'):
    old_states={**queue(old_cap['smoke']),**queue(old_cap['screen'])}
    assert old_states and all(state=='PENDING' for state in old_states.values())
    assert not list((Path(old_cap['root'])/'runs').glob('*/manifest.json'))
    transition['superseded_capacity']=dict(old_cap)
    atomic(receipt,transition)
    subprocess.run(['scancel','--state=PENDING',old_cap['smoke'],old_cap['screen']],check=True)
    transition['capacity_migration_done']=True
    atomic(receipt,transition)
cap_smoke=submit(CAP,'smoke','smoke.sh',boundary['screen'])
cap_screen=submit(CAP,'screen','gpu.sh',cap_smoke,'--array=0-1%2')
old_cap_record=transition['superseded_capacity']
jobs['initial_screen']=original
jobs['screen']=new_screen
jobs.setdefault('superseded_screen',[])
if not any(x.get('job')==original for x in jobs['superseded_screen']):
    jobs['superseded_screen'].append({'job':original,'scope':'Only failed task 5 and cancelled unstarted tasks migrated; completed and active original tasks preserved.',
        'migrated_original_indices':transition['migrated_original_indices'],'preserved_original_jobs':preserved,'reason':transition['reason']})
jobs.setdefault('repairs',{})['atomic_status_v2_20261029']={
    'root':str(FIRST),'smoke':smoke,'screen':new_screen,
    'original_screen':original,'migrated_original_indices':transition['migrated_original_indices'],
    'preserved_original_jobs':preserved,'transition_receipt':str(receipt)}
boundary.setdefault('superseded_dependencies',[])
if original not in boundary['superseded_dependencies']:boundary['superseded_dependencies'].append(original)
boundary['depends_on_repaired_screen']=new_screen
jobs['extensions']['capacity_interactions_20261028']={
    'root':str(CAP),'smoke':cap_smoke,'screen':cap_screen,'depends_on_boundary_trial':boundary['screen'],
    'trials':['hclt_latents_64','token1200_latents32'],'superseded':[old_cap_record],
    'note':'Fresh namespace with repaired concurrent JSON writer; original queued extension superseded before fitting.'}
atomic(P/'jobs.json',jobs)
transition.update(repaired_screen=new_screen,repaired_smoke=smoke,repaired_capacity_smoke=cap_smoke,repaired_capacity_screen=cap_screen,
    boundary_smoke_dependency='afterok:'+new_screen,transition_complete=True)
atomic(receipt,transition)
print(json.dumps({'repair_smoke':smoke,'repair_screen':new_screen,'preserved_original_jobs':preserved,
                  'migrated_original_indices':transition['migrated_original_indices'],
                  'capacity_smoke':cap_smoke,'capacity_screen':cap_screen,'boundary_smoke':boundary['smoke']},indent=2))
