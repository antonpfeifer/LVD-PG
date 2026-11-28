"""Recover only failed experiment stages; preserve the two held WikiText jobs."""
from pathlib import Path
from datetime import datetime, timezone
import json, re, subprocess, zipfile, shutil

ROOT = Path('/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg')
PG = ROOT/'exps/progressive_growing'
BASE = PG/'ablations'
OUT = BASE/'recovery_20261024'
OUT.mkdir(exist_ok=True)
RECEIPT = OUT/'receipt.json'
record = json.loads(RECEIPT.read_text()) if RECEIPT.exists() else {
    'started_utc': datetime.now(timezone.utc).isoformat(), 'jobs':{}, 'quarantined':[],
    'protected_jobs':['47189959','47188675'], 'dependencies':{}}

def save():
    temporary = RECEIPT.with_suffix('.tmp')
    temporary.write_text(json.dumps(record,indent=2));temporary.replace(RECEIPT)

def run(args):
    return subprocess.check_output(args,text=True).strip()

def quarantine(path, reason):
    target = path.with_name(path.name+'.interrupted_20261024')
    assert not target.exists(),target
    path.rename(target)
    record['quarantined'].append({'path':str(path),'backup':str(target),'reason':reason});save()

def valid_checkpoint(path):
    if not path.exists() or not path.stat().st_size:return False
    with path.open('rb') as stream:
        header=stream.read(4096);stream.seek(max(0,path.stat().st_size-65536));tail=stream.read()
    count=re.search(rb'^jpc (\d+)$',header,re.M)
    tokens=tail.splitlines()[-1].split() if tail else []
    return bool(count and tail.endswith(b'\n') and len(tokens)>=4 and tokens[0]==b'S'
        and int(tokens[1])==int(count[1])-1 and len(tokens)==4+2*int(tokens[3]))

def patch_writer(path):
    source=path.read_text()
    if 'recovery_write_mhpc(' in source:return
    backup=path.with_name(path.name+'.before_recovery_20261024')
    shutil.copy2(path,backup)
    patched='include("'+str(OUT/'checkpoint_io.jl')+'")\n'+source.replace('write_mhpc(', 'recovery_write_mhpc(')
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(patched);temporary.replace(path)
    record.setdefault('patched_sources',[]).append({'path':str(path),'backup':str(backup)});save()

def submit(key, script, *options, args=()):
    if key not in record['jobs']:
        record['jobs'][key]=run(['sbatch','--parsable','--export=NONE',*options,str(script),*args]).split(';')[0]
        save();print(key,record['jobs'][key],flush=True)
    return record['jobs'][key]

def reconnect(job, parents):
    assert job not in record['protected_jobs']
    dependency='afterok:'+':'.join(parents)
    subprocess.run(['scontrol','update','JobId='+job,'Dependency='+dependency],check=True)
    record['dependencies'][job]=dependency;save()

POS=BASE/'f2llm_positional_benchmark_20261023'
REF=BASE/'token_pg_sentence_reference_20261018'
MODERN=BASE/'bert_sentence_full_20261018'
record['held_job_states_before']={j:run(['scontrol','show','job',j,'-o']) for j in record['protected_jobs']}
quota=run(['/usr/lpp/mmfs/bin/mmlsquota','-u','mpfeife3','scratch'])
row=next(l.split() for l in quota.splitlines() if l.startswith('scratch'))
record['available_bytes']=(int(row[4])-int(row[2]))*1024
assert record['available_bytes']>100*1024**3
save()

# Regression: detect the exact checkpoint that failed in the real Julia reader.
broken=POS/'models/sentence/pos01/temp/temp_wikitext/final_pcs/ref/8/final_pc_4.jpc'
if broken.exists():assert not valid_checkpoint(broken)
good=POS/'models/sentence/pos01/temp/temp_wikitext/final_pcs/ref/7/final_pc_4.jpc'
assert valid_checkpoint(good)
for experiment in [POS,REF]:
    checked=0
    for path in (experiment/'models').glob('*/pos*/temp/temp_wikitext/*/ref/*/*.jpc'):
        checked+=1
        if not valid_checkpoint(path):quarantine(path,'Incomplete JPC node table/root; prevented restart from reading an interrupted file')
    record.setdefault('checkpoint_scans',{})[experiment.name]=checked
    patch_writer(experiment/'engine/pg.jl')

task='d1M_bert_suffix_pos50_token800_indep200_init2_final4_abl_fullbest_20261018'
temp=PG/'temp/temp_wikitext'
modern_done=[];modern_missing=[]
for cid in range(1,201):
    checkpoint=temp/f'final_pcs/{task}/{cid}/final_pc_4.jpc'
    log=temp/f'logs/{task}/tokens/{cid}.log'
    if valid_checkpoint(checkpoint) and log.exists() and log.stat().st_size:
        modern_done.append(cid)
    else:
        modern_missing.append(cid)
        for kind in ['init_pcs','final_pcs']:
            for f in (temp/f'{kind}/{task}/{cid}').glob('*.jpc'):
                if not valid_checkpoint(f):quarantine(f,'Interrupted ModernBERT checkpoint')
        for f in (temp/'global_indep_cls').glob(f'*_cid{cid}_s200_d1M_bert_suffix.npz'):
            try:
                with zipfile.ZipFile(f) as archive:assert archive.testzip() is None
            except (OSError,ValueError,EOFError,zipfile.BadZipFile,AssertionError) as error:
                quarantine(f,'Unreadable ModernBERT cache: '+str(error))
record['modern_completed']=modern_done;record['modern_missing']=modern_missing
patch_writer(MODERN/'repair/low_fixed.jl')
for name in ['repair/low_fixed.sh','top.sh']:
    path=MODERN/name;source=path.read_text()
    backup=path.with_name(path.name+'.before_launcher_recovery_20261024')
    if not backup.exists():backup.write_text(source)
    source=source.replace('srun julia ', 'srun --export=ALL "$CONDA_PREFIX/bin/julia" ')
    path.write_text(source)
    subprocess.run(['bash','-n',str(path)],check=True)
path=MODERN/'env.sh';source=path.read_text()
if 'export SLURM_EXPORT_ENV=ALL' not in source:
    backup=path.with_name(path.name+'.before_launcher_recovery_20261024')
    if not backup.exists():backup.write_text(source)
    path.write_text(source+'\nexport SLURM_EXPORT_ENV=ALL\n')

# Compile and run the interruption regression using the actual checkpoint library.
env=dict(__import__('os').environ)
env['LD_LIBRARY_PATH']=str(ROOT.parent/'miniconda/envs/lvd-pg/lib')+':'+str(ROOT.parent/'miniconda/envs/lvd-pg/lib/julia')
julia=ROOT.parent/'miniconda/envs/lvd-pg/bin/julia'
sources=[POS/'engine/pg.jl',REF/'engine/pg.jl',MODERN/'repair/low_fixed.jl',OUT/'smoke_repair.jl']
parse=subprocess.check_output([str(julia),'-e','for path in ARGS; Meta.parseall(read(path,String)); end; println("Julia source syntax PASS")',*map(str,sources)],env=env,text=True)
test=subprocess.check_output([str(julia),'--project='+str(ROOT),str(OUT/'test_checkpoint_io.jl')],env=env,text=True)
record['regression']=parse+test;save();print(record['regression'],flush=True)

# Gate complete workflows on real GPU train/save/reload/likelihood checks.
smoke=OUT/'smoke.sh'
smoke.write_text('#!/bin/bash\nset -eo pipefail\n'
    +'source '+str(POS/'env.sh')+'\n"$JULIA" --project="$REF_PROJECT" '+str(OUT/'smoke_repair.jl')+' sentence 1 8\n'
    +'source '+str(REF/'env.sh')+'\n"$JULIA" --project="$REF_PROJECT" '+str(OUT/'smoke_repair.jl')+' length_control 4 126\n')
subprocess.run(['bash','-n',str(smoke)],check=True)
canary=submit('gpu_smoke',smoke,'--job-name=repair_checkpoint_smoke','--partition=gpuh200mini','--gres=gpu:1',
    '--cpus-per-task=4','--mem=64G','--time=00:30:00','--output='+str(OUT/'smoke-%j.log'))
dependency='--dependency=afterok:'+canary

# Replace the failed positional array, keeping all existing per-component models.
old='47460096'
state=run(['squeue','-h','-j',old,'-o','%T'])
assert not any(s in state for s in ['RUNNING','COMPLETING','CONFIGURING']),state
if state:subprocess.run(['scancel',old],check=True)
pos=submit('positional_low',POS/'gpu.sh','--job-name=f2pos_repaired','--array=0-49%2',dependency,args=('low',))
reconnect('47432179',[pos])
reconnect('47432180',['47432179'])
reconnect('47432182',['47432180','47432181'])

missing_positions=[i for i in list(range(32))+list(range(50,150))
    if not (REF/'models'/['chunk32','sentence','length_control'][i//50]/f'pos{i%50+1:02d}'/'READY').exists()]
assert missing_positions
ref=submit('token_reference_low',REF/'gpu.sh','--job-name=tref_low_repaired',
    '--array='+','.join(map(str,missing_positions))+'%3',dependency,args=('low',))
reconnect('47342362',[ref])
reconnect('47342363',['47342362'])
reconnect('47342364',['47342363'])
reconnect('47342365',['47342364'])

assert modern_missing
# The existing later ModernBERT stages remain scheduled in their original order.
first=[cid for cid in modern_missing if cid<=100]
assert first
modern=submit('modernbert_low_resume',MODERN/'repair/low_fixed.sh','--job-name=bsent_modernbert_repaired',
    '--partition=requeue-gpu','--gres=gpu:1','--cpus-per-task=8','--mem=130G','--time=1-00:00:00',
    '--chdir='+str(MODERN),'--output='+str(MODERN/'logs/recovery_20261024-%j.log'),dependency,
    args=('1M_bert_suffix',str(min(first)),'100'))
reconnect('47373594',[modern])
reconnect('47373595',['47373594'])
reconnect('47373596',['47373595'])

for experiment,key in [(POS,'positional_low'),(REF,'token_reference_low')]:
    jobs=json.loads((experiment/'jobs.json').read_text())
    jobs['recovery_20261024']={'receipt':str(RECEIPT),'low_job':record['jobs'][key],'gpu_smoke':canary}
    if 'stages' in jobs:jobs['stages']['low']=record['jobs'][key]
    (experiment/'jobs.json').write_text(json.dumps(jobs,indent=2))
record['submitted_utc']=datetime.now(timezone.utc).isoformat();save()
print(json.dumps({k:record[k] for k in ['jobs','dependencies','regression','quarantined']},indent=2),flush=True)
