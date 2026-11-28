from pathlib import Path
from datetime import datetime,timezone
import subprocess,json,hashlib
EXP=Path(__file__).resolve().parent
assert (EXP/'PREPARED.json').exists()
assert (EXP/'lvd/61/DONE.json').exists() and (EXP/'pg/61/DONE.json').exists()
path=EXP/'jobs.json'
r=json.loads(path.read_text()) if path.exists() else {'started_utc':datetime.now(timezone.utc).isoformat(),'jobs':{},'source_sha256':{}}
def save():path.write_text(json.dumps(r,indent=2))
for name in ['evaluate.py','core.py','tests.py','env.sh','component.sh','report.sh','README.md']:
    r['source_sha256'][name]=hashlib.sha256((EXP/name).read_bytes()).hexdigest()
save()
def submit(key,script,*options,args=()):
    if key not in r['jobs']:
        r['jobs'][key]=subprocess.check_output(['sbatch','--parsable','--export=NONE',*options,str(EXP/script),*args],text=True).strip().split(';')[0]
        save()
    return r['jobs'][key]
lvd=submit('lvd_components','component.sh','--job-name=lvd_cluster_labels','--array=1-200%8',args=('lvd',))
report=submit('lvd_report','report.sh','--job-name=lvd_cluster_report','--dependency=afterok:'+lvd,args=('lvd',))
pg=submit('pg_components','component.sh','--job-name=pg_cluster_pair','--array=1-200%8','--dependency=afterok:'+lvd+':47488973',args=('pg',))
paired=submit('paired_report','report.sh','--job-name=lvd_pg_cluster_report','--dependency=afterok:'+pg,args=('pg',))
for key,job in r['jobs'].items():
    subprocess.run(['scontrol','write','batch_script',job,str(EXP/(key+'_stored.sh'))],check=True)
r['submitted_utc']=datetime.now(timezone.utc).isoformat();save();print(json.dumps(r,indent=2))
